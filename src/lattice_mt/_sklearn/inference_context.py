"""Shared cache ownership, precision and chunk limits for both execution paths."""

import math
import threading
from contextlib import contextmanager

import torch

from lattice_mt._model.inference_config import InferenceConfig


# Keep synchronization outside the estimator so it remains pickleable.
_state_lock = threading.Lock()
_active_models: set[int] = set()
_cuda_users = 0
_saved_precision = None


@contextmanager
def _claim_cache(model, device):
    """Reject overlapping cache writers without serializing independent models."""
    global _cuda_users, _saved_precision
    cuda = device.type == "cuda"
    with _state_lock:
        if id(model) in _active_models:
            raise RuntimeError("Concurrent inference on one estimator is unsupported")
        if cuda:
            # CUDA matmul precision is process-wide. Restore it only after
            # the last active model leaves, even if calls finish out of order.
            if _cuda_users == 0:
                backend = torch.backends.cuda.matmul
                if hasattr(backend, "fp32_precision"):
                    _saved_precision = backend.fp32_precision
                    backend.fp32_precision = "ieee"
                else:
                    _saved_precision = torch.get_float32_matmul_precision()
                    torch.set_float32_matmul_precision("highest")
            _cuda_users += 1
        _active_models.add(id(model))
    try:
        yield
    finally:
        with _state_lock:
            _active_models.remove(id(model))
            if cuda:
                _cuda_users -= 1
                if _cuda_users == 0:
                    backend = torch.backends.cuda.matmul
                    if hasattr(backend, "fp32_precision"):
                        backend.fp32_precision = _saved_precision
                    else:
                        torch.set_float32_matmul_precision(_saved_precision)


@contextmanager
def cached_inference(engine, batch_size, targets, query_chunk_size, support_chunk_size, max_batch_cells):
    """Configure a single batch and release all cache state before any OOM retry."""
    model, device = engine.model_, engine.device_
    cfg = InferenceConfig()
    for stage in (cfg.COL_CONFIG, cfg.ROW_CONFIG, cfg.ICL_CONFIG):
        stage.use_amp, stage.offload, stage.device = False, False, device
    cfg.COL_CONFIG.max_batch_cells = cfg.ROW_CONFIG.max_batch_cells = max_batch_cells
    group = getattr(model.col_embedder, "feature_group_size", 1)
    group = group if isinstance(group, int) else 1
    tokens = math.ceil(engine.X_support_.shape[1] / group) + model.row_interactor.num_cls + targets
    limit = max(1, 65535 // (batch_size * tokens))
    step = min(query_chunk_size, max(1, max_batch_cells // (batch_size * tokens)), limit)

    with _claim_cache(model, device):
        model.inference_query_chunk_size = step
        model.inference_support_chunk_size = min(support_chunk_size, limit)
        model.row_interactor.inference_max_batch_cells = max_batch_cells
        try:
            model.clear_cache()
            yield cfg, step
        finally:
            model.clear_cache()
