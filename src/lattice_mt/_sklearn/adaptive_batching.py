"""Batch compatible target groups and retain their support K/V during each query."""
from dataclasses import dataclass, field, replace
from itertools import islice

import numpy as np
import torch

from lattice_mt._model_multioutput.model import BatchOptions, ColumnPrefix
from .encoded_groups import BatchSelection, Pick
from .inference_context import cached_inference
from .multi_output_inference import inverse_regression


# The feature-cell limit alone misses the per-row K/V cost of long, narrow inputs.
_MAX_CROSS_MEMBER_ROWS = 4096


@dataclass
class InferenceStats:
    """Execution settings of successful batches in a single prediction."""

    mixed_precision: bool = False
    fp16_rows: bool = False
    chunk_sizes: set[int] = field(default_factory=set)
    column_reuse: str = "none"

    def record(self, options: BatchOptions | None, rows: int, step: int):
        if options is not None:
            self.mixed_precision |= options.mixed_precision
            self.fp16_rows |= options.fp16_rows
        self.chunk_sizes.add(min(rows, step))
        if rows % step:
            self.chunk_sizes.add(rows % step)


@dataclass
class Job:
    engine: object
    query: object
    order: tuple
    codes: dict
    prefix: ColumnPrefix | None = None
    mixed_precision: bool = False
    selection: Pick | None = None
    group_positions: np.ndarray | None = None


def _compatible(j):
    e = j.engine
    return (id(e.model_), tuple(e.X_support_.shape), tuple(j.query.shape), len(j.order),
            tuple(sorted(j.codes)), str(e.device_), j.mixed_precision,
            id(j.selection.grid) if j.selection is not None else None)


def _batch_limit(job, batch_size):
    rows, columns = job.engine.X_support_.shape
    return min(batch_size, max(1, 2**20 // max(1, rows * columns)))


def predict_members(members, *, fast, batch_size, **kwargs):
    """Yield each member's groups in their original order, with bounded lookahead."""
    kwargs.update(batch_size=batch_size, fast=fast)
    members = iter(members)
    for member, jobs in members:
        across = fast and jobs[0].engine.X_support_.shape[0] <= _MAX_CROSS_MEMBER_ROWS
        limit = _batch_limit(jobs[0], batch_size) if across else 1
        if limit == 1:
            for result in predict_jobs(jobs, **kwargs):
                yield member, result
            continue

        window = [(member, jobs), *islice(members, limit - 1)]
        yield from _predict_window(window, **kwargs)


def _predict_window(window, **kwargs):
    # Balanced splits have at most two widths. Each lazy iterator holds at
    # most one batch of results and predict_jobs still checks compatibility.
    by_width = {}
    for _, jobs in window:
        for job in jobs:
            by_width.setdefault(len(job.order), []).append(job)
    results = {width: predict_jobs(group, **kwargs) for width, group in by_width.items()}

    # Consume each width in insertion order to undo the scheduling change
    # before class alignment and floating-point accumulation.
    for member, jobs in window:
        for job in jobs:
            yield member, next(results[len(job.order)])


def predict_jobs(jobs, *, fallback, batch_size=4, query_chunk_size=256,
                 support_chunk_size=256, max_batch_cells=262144, fast=False, points_only=False, stats=None):
    """Yield results in the original target-group order."""
    settings = (query_chunk_size, support_chunk_size, max_batch_cells, fast, points_only, stats)

    def run(group):
        try:
            return _run(group, *settings)
        except torch.cuda.OutOfMemoryError:
            if group[0].selection is not None:
                # An unencoded slice cannot stand in for a member's token indices.
                # Restart the request with the same anchors, one member at a time.
                raise
            # Leave the exception handler so the traceback releases the
            # failed batch's tensors before we retry with fewer lanes.
            pass
        prefix = group[0].prefix
        if prefix is not None and not prefix.disabled:
            retry = prefix.grid is not None
            prefix.discard()
            if retry:
                torch.cuda.empty_cache()
                return run(group)
        torch.cuda.empty_cache()
        if len(group) == 1:
            job = group[0]
            options = None
            if fast:
                kinds = job.engine.target_types_[list(job.order)]
                options = _batch_options(group, kinds, points_only)
            return [fallback(
                job.engine, job.query, job.order, job.codes,
                query_chunk_size=query_chunk_size,
                support_chunk_size=support_chunk_size,
                max_batch_cells=max_batch_cells,
                options=options,
                stats=stats,
            )]
        middle = len(group) // 2
        return run(group[:middle]) + run(group[middle:])

    i = 0
    while i < len(jobs):
        limit = _batch_limit(jobs[i], batch_size)
        end = i + 1
        while end < min(len(jobs), i + limit) and _compatible(jobs[end]) == _compatible(jobs[i]):
            end += 1
        yield from run(jobs[i:end])
        i = end


def _batch_options(jobs, kinds, points_only):
    first = jobs[0]
    e = first.engine
    can_share = len(jobs) > 1 or first.prefix is not None
    identical = can_share and not e.model_.col_embedder.target_aware and all(
        job.engine.X_support_ is e.X_support_
        and job.query is first.query
        and job.engine.categorical_mask_ is e.categorical_mask_
        for job in jobs[1:]
    )
    prefix = first.prefix
    if prefix is not None and not (
        identical and prefix.matches(e.model_, e.X_support_, first.query, e.categorical_mask_)
    ):
        prefix = None
    rows, columns = e.X_support_.shape
    positions = None
    if first.group_positions is not None:
        if len(jobs) != 1:
            raise RuntimeError("Recomputed group positions require a single lane")
        positions = torch.as_tensor(first.group_positions, device=e.device_)
        columns = len(first.group_positions)
    # Row attention is most useful on wide, large classification inputs.
    fp16_rows = (first.mixed_precision and rows >= 4096 and columns >= 128
                 and bool((e.target_types_ == 1).any()))
    return BatchOptions(
        mixed_precision=first.mixed_precision,
        fp16_rows=fp16_rows,
        group_positions=positions,
        # Both batch and fallback construct all-true target masks.
        unpadded=True,
        prefix=prefix,
        share_features=len(jobs) > 1 and identical,
        classification=bool((kinds == 1).any()),
        regression=bool((kinds == 2).any()),
        points_only=points_only,
    )


def _run(jobs, query_chunk_size, support_chunk_size, max_batch_cells, fast=False, points_only=False, stats=None):
    e, model = jobs[0].engine, jobs[0].engine.model_
    if model.training or next(model.parameters()).dtype != torch.float32 or next(model.parameters()).device != e.device_:
        raise ValueError('Batch inference requires an eval-mode FP32 model on the support device')
    B, T = len(jobs), len(jobs[0].order)
    for j in jobs:
        if not j.order or len(set(j.order)) != len(j.order) or any(t < 0 or t >= j.engine.n_targets_ for t in j.order):
            raise ValueError('Invalid target order')
        if any(v.shape[:2] != (1, j.engine.n_targets_) for v in j.codes.values()):
            raise ValueError('Codes must cover the full logical target domain')
    device = e.device_
    tensor = lambda a: torch.as_tensor(np.asarray(a), device=device)
    codes = {k: torch.cat([j.codes[k][:, list(j.order)] for j in jobs]).to(device) for k in jobs[0].codes}
    kinds = np.stack([j.engine.target_types_[list(j.order)] for j in jobs])
    options = _batch_options(jobs, kinds, points_only) if fast else None
    kinds = tensor(kinds)
    counts = tensor(np.stack([j.engine.target_num_classes_[list(j.order)] for j in jobs]))

    selection = jobs[0].selection
    if selection is not None:
        if not fast or options.prefix is not None:
            raise RuntimeError("Encoded selections require CUDA batching")
        rows, width = e.X_support_.shape
        if rows > _MAX_CROSS_MEMBER_ROWS and width <= 64:
            # The existing cell and kernel limits still apply to each row block.
            support_chunk_size = max(support_chunk_size, 1024)

    reused_prefix = options is not None and options.prefix is not None and options.prefix.ready

    def features(arrays):
        if selection is not None:
            # The first column pass is supplied by BatchSelection. Only the
            # input shape is needed by subsequent model calls.
            return torch.zeros((), device=device, dtype=torch.float32).expand(B, *arrays[0].shape)
        if options is not None and options.share_features:
            return tensor(arrays[0]).unsqueeze(0).expand(B, *arrays[0].shape)
        return tensor(np.stack(arrays))

    cats = features([j.engine.categorical_mask_ for j in jobs])
    mask = torch.ones((B, T), dtype=torch.bool, device=device)
    values = [{t: [] for t in j.order} for j in jobs]
    quantiles = [{t: [] for t in j.order if j.engine.target_types_[t] == 2} for j in jobs]
    with cached_inference(e, B, T, query_chunk_size, support_chunk_size, max_batch_cells) as (cfg, step):
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            if selection is not None:
                mapped = BatchSelection([j.selection for j in jobs], model, cfg, device, step)
                options = replace(options, prefix=mapped)
            X = features([j.engine.X_support_ for j in jobs]).float()
            Y = tensor(np.stack([j.engine.Y_support_[:, list(j.order)] for j in jobs])).float()
            model.forward_with_cache(
                X_train=X, Y_train=Y, target_mask=mask,
                target_types=kinds, target_num_classes=counts, cat_mask=cats,
                use_cache=False, store_cache=True, inference_config=cfg, options=options, **codes
            )
            del X, Y
            for start in range(0, len(jobs[0].query), step):
                X = features([j.query[start:start + step] for j in jobs]).float()
                raw = model.forward_with_cache(X_test=X, cat_mask=cats, inference_config=cfg,
                    use_cache=True, store_cache=False, options=options, **codes)
                for lane, job in enumerate(jobs):
                    engine = job.engine
                    for slot, target in enumerate(job.order):
                        if engine.target_types_[target] == 1:
                            v = raw['classification_logits'][lane, :, slot].softmax(-1)
                            v = v[:, :engine.target_num_classes_[target]].float().cpu().numpy()
                        elif "regression_mean" in raw:
                            mean = raw["regression_mean"][lane, :, slot].float().cpu().numpy()
                            v = inverse_regression(engine.target_encoders_[target], mean)
                        else:
                            q = raw['regression_quantiles'][lane, :, slot].float().cpu().numpy()
                            if not fast:
                                q = np.sort(q, axis=-1)
                            encoder = engine.target_encoders_[target]
                            v = inverse_regression(encoder, q.mean(-1)[:, None])
                            quantiles[lane][target].append(inverse_regression(encoder, q))
                        if not np.isfinite(v).all():
                            raise ValueError('Non-finite prediction')
                        values[lane][target].append(v)
                del raw, X
            if options is not None and options.prefix is not None:
                options.prefix.finish()
    if stats is not None:
        stats.record(options, len(jobs[0].query), step)
        if selection is not None:
            stats.column_reuse = "members"
        elif stats.column_reuse == "none" and (reused_prefix or (options is not None and options.share_features)):
            stats.column_reuse = "targets"
    return [
        (
            {target: np.concatenate(blocks) for target, blocks in group_values.items()},
            {target: np.concatenate(blocks) for target, blocks in group_quantiles.items() if blocks},
        )
        for group_values, group_quantiles in zip(values, quantiles, strict=True)
    ]
