"""Full-context member execution with private, exception-safe inference caches."""

import numpy as np
import torch

from .inference_context import cached_inference
from .inference_inputs import host_outputs
from .multi_output_inference import inverse_regression


def predict_member(estimator, query, order, codes, *, query_chunk_size=256,
                   support_chunk_size=256, max_batch_cells=262144, options=None, stats=None):
    """Return predictions and quantiles in logical target order.

    ``query`` has already undergone this member's train-fitted preprocessing.
    IDs are generated over all logical targets by the caller, then selected here.
    Only query chunks inside this call may share a cache.
    """
    e, model = estimator, estimator.model_
    if model.training or next(model.parameters()).dtype != torch.float32:
        raise ValueError("Inference requires an eval-mode FP32 model")
    if next(model.parameters()).device != e.device_:
        raise ValueError("Model and support devices differ")
    if not len(query):
        raise ValueError("X must contain at least one query row")
    if not order or len(set(order)) != len(order) or any(j < 0 or j >= e.n_targets_ for j in order):
        raise ValueError("Invalid target group")
    for name, value in codes.items():
        if value.shape[:2] != (1, e.n_targets_):
            raise ValueError(f"{name} must cover all logical targets")
    # OOM recovery must never stage every logical target on the GPU.
    idx = list(order)
    selected = {k: v[:, idx].to(e.device_) for k, v in codes.items()}
    y = torch.as_tensor(e.Y_support_[:, idx][None], device=e.device_)
    mask = torch.ones(1, len(order), dtype=torch.bool, device=e.device_)
    kinds = torch.as_tensor(e.target_types_[idx][None], device=e.device_)
    counts = torch.as_tensor(e.target_num_classes_[idx][None], device=e.device_)
    cats = torch.as_tensor(e.categorical_mask_[None], device=e.device_)
    blocks = {j: [] for j in order}
    quantiles = {j: [] for j in order if e.target_types_[j] == 2}
    with cached_inference(e, 1, len(order), query_chunk_size, support_chunk_size, max_batch_cells) as (cfg, step):
        with torch.inference_mode(), torch.autocast(device_type=e.device_.type, enabled=False):
            support = torch.from_numpy(e.X_support_[None]).to(e.device_)
            model.forward_with_cache(X_train=support, Y_train=y, target_mask=mask,
                target_types=kinds, target_num_classes=counts, cat_mask=cats,
                inference_config=cfg, use_cache=False, store_cache=True, options=options, **selected)
            del support
            for start in range(0, len(query), step):
                x = torch.from_numpy(np.asarray(query[None, start:start + step], dtype=np.float32)).to(e.device_)
                raw = model.forward_with_cache(X_test=x, cat_mask=cats, inference_config=cfg,
                    use_cache=True, store_cache=False, options=options, **selected)
                host = host_outputs(raw)
                for slot, j in enumerate(order):
                    if e.target_types_[j] == 1:
                        if host is not None:
                            value = host["classification_logits"][:, slot, :e.target_num_classes_[j]]
                        else:
                            value = raw["classification_logits"][0, :, slot].softmax(-1)
                            value = value[:, :e.target_num_classes_[j]].float().cpu().numpy()
                    elif "regression_mean" in raw:
                        mean = raw["regression_mean"][0, :, slot].float().cpu().numpy()
                        value = inverse_regression(e.target_encoders_[j], mean)
                    else:
                        quant = np.sort(host["regression_quantiles"][:, slot] if host is not None else
                            raw["regression_quantiles"][0, :, slot].float().cpu().numpy(), axis=-1)
                        encoder = e.target_encoders_[j]
                        value = inverse_regression(encoder, quant.mean(-1)[:, None])
                        quantiles[j].append(inverse_regression(encoder, quant))
                    if not np.isfinite(value).all():
                        raise ValueError("Non-finite model prediction")
                    blocks[j].append(value)
                del raw, x
    if stats is not None:
        stats.record(options, len(query), step)
    return (
        {target: np.concatenate(values) for target, values in blocks.items()},
        {target: np.concatenate(values) for target, values in quantiles.items() if values},
    )
