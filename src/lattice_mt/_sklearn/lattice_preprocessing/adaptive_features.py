"""Support-fitted feature views for variable ensemble sizes and target caps."""

import numpy as np


def _balanced_indices(n_features, width, members, core):
    """Use distinct columns within each member and spread free slots evenly."""
    pool = np.setdiff1d(np.arange(n_features), core, assume_unique=True)
    used = np.zeros(n_features, dtype=np.int32)
    select = np.random.default_rng(1)
    order = np.random.default_rng(31027)
    for _ in range(members):
        if width == n_features:
            yield order.permutation(n_features)
            continue
        candidates = select.permutation(pool)
        candidates = candidates[np.argsort(used[candidates], kind="stable")]
        chosen = candidates[:width - len(core)]
        used[chosen] += 1
        # Decouple column grouping from both selection priority and source order.
        yield order.permutation(np.sort(np.concatenate((core, chosen))))


def _informative_columns(x, y, is_classification, count, categorical_mask=None):
    """Mean squared correlation, giving each nonconstant target equal weight."""
    if count == 0:
        return np.empty(0, dtype=np.intp)

    def normalize(a):
        a = np.asarray(a, dtype=np.float64)
        a = a - a.mean(axis=0, keepdims=True)
        norm = np.sqrt((a * a).sum(axis=0, keepdims=True))
        return a / np.maximum(norm, 1e-12)

    blocks = []
    for j, categorical in enumerate(is_classification):
        v = y[:, j]
        if not np.any(v != v[:1]):
            continue
        if categorical:
            # Treat class IDs as unordered, with equal weight across contrasts.
            block = v[:, None] == np.unique(v)[None, :]
        else:
            block = v[:, None]
        blocks.append(normalize(block) / np.sqrt(block.shape[1]))
    if not blocks:
        return np.empty(0, dtype=np.intp)

    target = np.column_stack(blocks)
    scores = np.zeros(x.shape[1])
    step = max(1, 4_194_304 // len(x))
    for start in range(0, x.shape[1], step):
        sl = slice(start, start + step)
        z = normalize(x[:, sl])
        for j in range(0, target.shape[1], 128):
            corr = z.T @ target[:, j:j + 128]
            scores[sl] += (corr ** 2).sum(axis=1)
    if categorical_mask is not None:
        # Do not rank ordinal feature codes by their arbitrary numeric order.
        scores[categorical_mask] = -np.inf
    order = np.argsort(-scores, kind="stable")[:count]
    return order[scores[order] > 0]


def _ordered_signal(x):
    """Detect smooth, tightly correlated sequences on the support rows only."""
    if len(x) < 32:
        return False
    sample = np.random.default_rng(42).permutation(len(x))[:512]
    z = x[sample].astype(np.float64)
    z -= z.mean(0)
    z /= np.maximum(np.sqrt((z * z).sum(0)), 1e-12)
    adjacent = (z[:, 1:] * z[:, :-1]).sum(0)
    return np.median(adjacent) >= 0.99


def _derivative_view(support, query, threshold, cap):
    from scipy.signal import savgol_filter

    from .member_features import MemberFeatures
    from .views import fill_pair

    def as_float(table):
        if hasattr(table, "to_numpy"):
            return table.to_numpy(dtype=np.float64, na_value=np.nan)
        return np.asarray(table, dtype=np.float64)

    train, test = fill_pair(as_float(support), as_float(query))

    def derivative(a):
        return savgol_filter(a, 31, polyorder=2, deriv=2, axis=1, mode="interp")

    return MemberFeatures(
        derivative(train), derivative(test), [], threshold=threshold, width=cap
    )


def _columns(features, missing=False):
    """Keep the preset count and missing-value channels before sampling."""
    counts = [(a, b) for n, a, b in features.extras[0] if n > 20]
    if missing:
        counts.extend(features.extras[1])
    if not counts:
        return features.x, features.q, features.mask
    train = np.column_stack([features.x] + [a for a, _ in counts]).astype(np.float32)
    test = np.column_stack([features.q] + [b for _, b in counts]).astype(np.float32)
    return train, test, np.r_[features.mask, np.zeros(len(counts), bool)]


def _select(arrays, ids):
    x, q, mask = arrays
    return np.ascontiguousarray(x[:, ids]), np.ascontiguousarray(q[:, ids]), mask[ids]


def _signal_views(arrays, filtered, width, members):
    """Alternate original and second-derivative columns in one ensemble."""
    empty = np.empty(0, dtype=np.intp)
    indices = _balanced_indices(len(arrays[2]), width, members, empty)
    for i, ids in enumerate(indices):
        yield _select(filtered if i % 2 else arrays, ids)


def _robust_view(arrays, numeric):
    """Compress tails using support medians, MAD and moments only."""
    x, q, mask = arrays
    if len(x) < 8 or not len(numeric):
        return arrays
    train, test = x.copy(), q.copy()
    for j in numeric:
        v = x[:, j]
        center = np.median(v)
        scale = max(0.1, 1.4826 * np.median(np.abs(v - center)))
        a = np.arcsinh((v - center) / scale)
        b = np.arcsinh((q[:, j] - center) / scale)
        mean, std = a.mean(), a.std() + 1e-6
        train[:, j] = (a - mean) / std
        test[:, j] = (b - mean) / std
    return train, test, mask


def _narrow_views(arrays, continuous, members, robust_scale, *, stride=1):
    numeric = np.flatnonzero(continuous)
    d = len(arrays[2])
    robust = _robust_view(arrays, numeric) if robust_scale else arrays
    order = np.random.default_rng(31027)
    plain = (members + 1) // 2
    for i in range(members):
        ids = order.permutation(d)
        # Always advance the RNG. Retained layouts match the same member
        # IDs in the unshared recipe without materializing skipped arrays.
        if i % stride:
            continue
        train, test, mask = _select(arrays if i < plain else robust, ids)
        signs = np.ones(d, dtype=np.float32)
        signs[numeric] = np.random.default_rng([31991, i]).choice(
            [-1.0, 1.0], size=len(numeric)
        )
        train *= signs[ids]
        test *= signs[ids]
        yield train, test, mask


def adaptive_views(
    features, support, query, y, is_classification, members, threshold, *,
    share=False, grid_limit=None, missing=False,
):
    """Return a reproducible view iterator and name or keep the published recipe."""
    d = len(features.mask) + sum(n > 20 for n, _, _ in features.extras[0])
    if missing:
        d += len(features.extras[1])
    mixed = is_classification.any() and not is_classification.all()
    if d <= features.cap and mixed:
        return None, None

    arrays = _columns(features, missing)
    share = share and members > 1
    if (
        not is_classification.any()
        and d >= 96
        and d == np.shape(support)[1]
        and features.continuous.all()
        and len(features.mask) == d
        and _ordered_signal(features.x)
    ):
        filtered = _columns(_derivative_view(support, query, threshold, features.cap))
        # Derivatives must stay aligned with the original wavelength positions.
        if len(filtered[2]) == d:
            width = min(features.cap, max(96, (d + members - 1) // members))
            views = _signal_views(arrays, filtered, width, members)
            return views, f"signal-sg2w31-{width}-seqmix"

    if d <= features.cap:
        robust = is_classification.all()
        label = "shuffle-sign-mixasinh" if robust else "shuffle-sign"
        if share:
            from ..adaptive_batching import _MAX_CROSS_MEMBER_ROWS
            from ..encoded_groups import rotated_views

            # Short inputs can already batch different member layouts.
            if d > 1 and len(arrays[0]) > _MAX_CROSS_MEMBER_ROWS and (not robust or members > 2):
                stride = 2
                layouts = _narrow_views(arrays, features.continuous, members, robust, stride=stride)
                return rotated_views(layouts, stride, members), f"{label}-rotate{(members + 1) // stride}"
        return _narrow_views(arrays, features.continuous, members, robust), label

    width = features.cap
    count = min(64, width)
    if members > 1 and d <= members * width:
        # Keep every column at least once when the total capacity permits it.
        count = min(count, (members * width - d) // (members - 1))
    core = _informative_columns(arrays[0], y, is_classification, count, arrays[2])
    indices = _balanced_indices(d, width, members, core)
    label = f"balanced-{width}-core{len(core)}"
    if share:
        from ..encoded_groups import StreamingFallback, oversized, wide_views

        stride = min(4, members)
        shared_label = f"{label}-group{(members + stride - 1) // stride}"
        # No check is needed when even a grid with the maximum number of
        # distinct member buckets fits. Do not repeat feature ranking on retry.
        if grid_limit is not None and stride * width + 3 * (2**stride - 1) > grid_limit:
            indices = list(indices)
            if oversized(d, indices, stride, grid_limit):
                return StreamingFallback(wide_views(arrays, indices, stride)), shared_label
        return wide_views(arrays, indices, stride), shared_label
    return (_select(arrays, ids) for ids in indices), label
