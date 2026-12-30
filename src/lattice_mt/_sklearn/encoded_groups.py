"""Prediction-local, target-independent encoded groups."""

import numpy as np
import torch

from lattice_mt._model.kv_cache import KVCache
from lattice_mt._model_multioutput.row import ColumnSelection


def eligible(model):
    col = model.col_embedder
    return (
        not col.target_aware
        and col.feature_group in (True, "same")
        and col.feature_group_size == 3
        and col.reserve_cls_tokens == model.row_interactor.num_cls
        and len(model.row_interactor.col_blocks) > 1
    )


class Grid:
    """For one support, query and feature layout. Never attached to a fitted model."""

    MAX_BYTES = 16 * 1024**3

    def __init__(self, arrays):
        self.arrays = arrays
        self.train = self.test = None

    def encode(self, model, config, device, step):
        if self.train is not None:
            return
        if not eligible(model) or model.training or torch.is_grad_enabled():
            raise ValueError("This model cannot share feature groups")
        x, q, mask = self.arrays
        col, row = model.col_embedder, model.row_interactor
        n, d = x.shape
        size = (n + len(q)) * (d + row.num_cls) * row.embed_dim * 4
        if device.type == "cuda":
            free = torch.cuda.mem_get_info(device)[0]
            free += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            if size > min(self.MAX_BYTES, free // 2):
                raise torch.cuda.OutOfMemoryError("Column grid exceeds prediction budget")
        cache = KVCache()
        cat = torch.as_tensor(mask, device=device).unsqueeze(0)

        def first(data, train):
            batch = torch.as_tensor(data, device=device, dtype=torch.float32).unsqueeze(0)
            emb = col.forward_with_cache(
                batch,
                col_cache=cache,
                y_train=batch.new_zeros(1, n) if train else None,
                use_cache=not train,
                store_cache=train,
                mgr_config=config.COL_CONFIG,
                cat_mask=cat,
            )
            tokens = emb[:, :, row.num_cls:, :]
            if tokens.shape[2] != d:
                raise ValueError("Feature grouping changed the token count")
            return row._column_pass(
                tokens, n if train else None, 0, col_cache=cache,
                use_cache=not train, store_cache=train,
            )

        # Each group attends to all support rows, and never to another group.
        # Query chunks use only the support statistics and inducing points.
        self.train = first(x, True)
        self.test = self.train.new_empty((1, len(q), d, row.embed_dim))
        step = max(1, min(step, config.COL_CONFIG.max_batch_cells // (d + row.num_cls)))
        for start in range(0, len(q), step):
            self.test[:, start:start + step].copy_(first(q[start:start + step], False))


class AdaptiveFallback:
    """A complete unshared plan for a grid known to exceed the hard limit."""

    def __init__(self, views):
        self.views = views


def oversized(width, indices, stride, limit):
    """Check the exact number of anchors and cyclic padding for each grid."""
    for start in range(0, len(indices), stride):
        if start + 1 == len(indices):
            break
        usage = np.zeros(width, dtype=np.int64)
        for bit, columns in enumerate(indices[start:start + stride]):
            usage[columns] |= 1 << bit
        occupied = usage[usage != 0]
        if occupied.size + 3 * np.unique(occupied).size > limit:
            return True
    return False


class Pick:
    """A member's feature-group positions within a shared encoding."""

    def __init__(self, grid, ids):
        self.grid = grid
        self.ids = np.asarray(ids, dtype=np.int64)
        width = len(grid.arrays[2])
        if (self.ids.ndim != 1 or not len(self.ids) or len(self.ids) > width
                or self.ids.min() < 0 or self.ids.max() >= width):
            raise ValueError("Invalid feature-group indices")
        self.identity = np.array_equal(self.ids, np.arange(len(grid.arrays[2])))

    def __iter__(self):
        # The estimator uses the width for scheduling. The neural input is
        # always supplied by BatchSelection; these slices are never encoded.
        x, q, mask = self.grid.arrays
        w = len(self.ids)
        return iter((x[:, :w], q[:, :w], mask[:w]))


class BatchSelection:
    """A fresh read cursor per batch, even when several batches use one grid."""

    ready = True

    def __init__(self, picks, model, config, device, step):
        if not picks or picks[0] is None:
            raise ValueError("No feature groups requested")
        grid = picks[0].grid
        if any(p is None or p.grid is not grid for p in picks):
            raise ValueError("Incompatible columns in a single batch")
        grid.encode(model, config, device, step)
        self.grid = grid
        self.ids = None
        if not all(p.identity for p in picks):
            self.ids = torch.as_tensor(np.stack([p.ids for p in picks]), device=device)
        self.offset = None

    def segment(self, embeddings, size, num_cls, *, support):
        if embeddings is not None:
            raise RuntimeError("Expected a precomputed group encoding")
        if support:
            if self.offset is not None or size != self.grid.train.size(1):
                raise RuntimeError("Incorrect support segment")
            self.offset = 0
            rows = self.grid.train
        else:
            if self.offset is None:
                raise RuntimeError("Query received before support was encoded")
            start = self.offset
            self.offset += size
            rows = self.grid.test[:, start:self.offset]
            if rows.size(1) != size:
                raise RuntimeError("Incorrect query segment")
        return rows if self.ids is None else ColumnSelection(rows, self.ids)

    def finish(self):
        if self.offset != self.grid.test.size(1):
            raise RuntimeError("Incomplete query selection")


def rotated_views(layouts, stride, members):
    """Preserve circular groups exactly while varying row-token positions."""
    for start, arrays in zip(range(0, members, stride), layouts, strict=True):
        if start + 1 == members:
            yield arrays
            continue
        grid = Grid(arrays)
        width = len(arrays[2])
        slots = np.arange(width)
        for i in range(stride):
            yield Pick(grid, np.roll(slots, i * width // stride))


def _group_by_members(arrays, subset, shuffle):
    """All inputs to a token have identical member usage, including the halo."""
    from .lattice_preprocessing.adaptive_features import _select

    memberships = np.zeros(len(arrays[2]), dtype=np.int64)
    for i, chosen in enumerate(subset):
        memberships[chosen] |= 1 << i
    used = np.flatnonzero(memberships)
    position = np.empty_like(memberships)
    # In this checkpoint a slot j reads columns j+1, j+2, j+4 modulo
    # the pool width. Append three wraparound inputs to each block so
    # that even the last anchor has both of its neighbours in that block.
    # A block of one or two inputs uses repeated neighbours.
    chunks = []
    start = 0
    labels = memberships[used]
    for label in np.unique(labels):
        part = shuffle.permutation(used[labels == label])
        position[part] = start + np.arange(len(part)) - 1
        chunks.extend((part, np.resize(part, 3)))
        start += len(part) + 3
    pooled = np.concatenate(chunks)
    position[used] %= len(pooled)
    grid = Grid(_select(arrays, pooled))
    for chosen in subset:
        yield Pick(grid, position[chosen])


def wide_views(arrays, indices, stride):
    """Use the same anchor sets as adaptive, with a shared encoding per block of members."""
    shuffle = np.random.default_rng(91217)
    from itertools import islice
    from .lattice_preprocessing.adaptive_features import _select

    stream = iter(indices)
    while subset := list(islice(stream, stride)):
        if len(subset) == 1:
            yield _select(arrays, subset[0])
        else:
            yield from _group_by_members(arrays, subset, shuffle)
