"""Multi-target inference with fixed checkpoint and group-specific recipes."""

import copy
import math
import warnings
from itertools import repeat
from numbers import Integral

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from lattice_mt._model_multioutput.model import ColumnPrefix
from . import encoded_groups
from .adaptive_batching import InferenceStats, Job, predict_members
from .lattice_preprocessing.adaptive_features import adaptive_views
from .lattice_preprocessing.catalog import load_checkpoint_path, resolve_recipe
from .lattice_preprocessing.member_features import MemberFeatures
from .member_inference import predict_member
from .multi_output_inference import assemble_prediction
from .support import CLASSIFICATION_TARGET, REGRESSION_TARGET, SupportEstimator


def _class_views(support, members):
    """Reproduce the frozen cyclic permutations of aligned target labels."""
    labels = [support.Y_support_.copy() for _ in range(members)]
    mappings = [{} for _ in range(members)]
    for target, kind in enumerate(support.target_types_):
        if kind != CLASSIFICATION_TARGET:
            continue
        codes = support.Y_support_[:, target].astype(np.int64)
        count = support.target_num_classes_[target]
        seed = int(np.random.SeedSequence([1, target, 137]).generate_state(1)[0])
        generator = torch.Generator(device="cpu").manual_seed(seed)
        # LabelEncoder already aligns codes by value and observes every code.
        # Draw a new cycle only when ShuffleCategories runs out of offsets.
        offsets = ()
        for member in range(members):
            if member % count == 0:
                offsets = torch.randperm(count, generator=generator).tolist() if count > 1 else [0]
            permutation = (np.arange(count) - offsets[member % count]) % count
            labels[member][:, target] = permutation[codes]
            mappings[member][target] = permutation
    return labels, mappings


def _mixed_precision_allowed(support):
    """Use one decision for all members, targets and chunks of the same fit."""
    labels = support.Y_support_
    rows = len(labels)
    if rows < 128:
        return False
    classification = support.target_types_ == CLASSIFICATION_TARGET
    if not classification.any():
        return True
    binary = classification & (support.target_num_classes_ <= 2)
    if rows < 2048 or (binary.any() and rows < 4096):
        return False
    for target in np.flatnonzero(binary):
        positives = np.count_nonzero(labels[:, target])
        if min(positives, rows - positives) < 128:
            return False
    return True


class LatticeMT(BaseEstimator):
    """Predict tabular classification and regression targets jointly in context.

    Each member covers every target. ensemble_members sets the number
    of rounds (default 8). group_size caps the targets in each group.

    New estimators use support-fitted feature views and share the first
    column encoding where possible on CUDA. Set preprocessing="adaptive"
    for independent views or "selected" for the original checkpoint recipe.
    These choices can change predictions and peak memory.

    CUDA inference with group_size=8 uses batched FP32 execution by default.
    Set mixed_precision=True to allow selective FP16 where eligible.
    Rounding can change probabilities, labels, regression estimates and quantiles.
    Predicting points can differ slightly from averaging the full quantiles.
    """

    def __init__(
        self,
        *,
        target_types,
        group_size=8,
        target_names=None,
        categorical_indices=None,
        device=None,
        model_path=None,
        repo_id=None,
        revision=None,
        mixed_precision=False,
        preprocessing="shared",
        ensemble_members=8,
    ):
        self.target_types = target_types
        self.group_size = group_size
        self.target_names = target_names
        self.categorical_indices = categorical_indices
        self.device = device
        self.model_path = model_path
        self.repo_id = repo_id
        self.revision = revision
        self.mixed_precision = mixed_precision
        self.preprocessing = preprocessing
        self.ensemble_members = ensemble_members

    def __setstate__(self, state):
        # Models saved before CUDA batching always used FP32.
        state.setdefault("mixed_precision", False)
        state.setdefault("preprocessing", "selected")
        state.setdefault("ensemble_members", 8)
        super().__setstate__(state)

    def _use_g8_path(self, spec):
        count = self.ensemble_members
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
            raise ValueError("ensemble_members must be a positive integer")
        if not isinstance(self.mixed_precision, bool):
            raise ValueError("mixed_precision must be a boolean")
        if not isinstance(self.preprocessing, str) or self.preprocessing not in ("selected", "adaptive", "shared"):
            raise ValueError("preprocessing must be 'selected', 'adaptive' or 'shared'")
        return spec["group"] == "g8"

    def fit(self, X, y):
        """Prepare a labeled context. Targets follow the column order of y."""
        if np.ndim(X) != 2 or not np.shape(X)[1]:
            raise ValueError("X must be a nonempty 2D feature table")
        recipe = resolve_recipe(self.group_size)
        fast_load = self._use_g8_path(recipe)
        path = load_checkpoint_path(
            recipe, model_path=self.model_path, repo_id=self.repo_id, revision=self.revision
        )
        X_fit = copy.deepcopy(X)
        Y_fit = SupportEstimator._as_target_matrix(y).copy()
        support = SupportEstimator(
            path,
            target_types=self.target_types,
            target_names=self.target_names,
            device=self.device,
            categorical_indices=self.categorical_indices,
            fast_load=fast_load,
        ).fit(X_fit, Y_fit)

        self._recipe_ = recipe
        self._support_ = support
        self._X_fit_ = X_fit
        self._Y_fit_ = Y_fit
        self._input_columns_ = tuple(X_fit.columns) if hasattr(X_fit, "columns") else None
        self.n_features_in_ = np.shape(X_fit)[1]
        return self

    def predict_multi_target(self, X, *, group_size=None, query_chunk_size=None):
        """Return predictions, per-target matrices and full regression quantiles."""
        return self._predict(X, group_size, query_chunk_size, points_only=False)

    def _predict(self, X, group_size, query_chunk_size, *, points_only):
        check_is_fitted(self, "_support_")
        if np.ndim(X) != 2 or np.shape(X)[1] != self.n_features_in_ or not len(X):
            raise ValueError("Expected one or more query rows matching the fitted feature width")
        if self._input_columns_ is not None and tuple(getattr(X, "columns", ())) != self._input_columns_:
            raise ValueError("Query feature names and order must match fit")

        spec = self._recipe_ if group_size is None else resolve_recipe(group_size)
        if query_chunk_size is not None:
            if isinstance(query_chunk_size, bool) or not isinstance(query_chunk_size, Integral) or query_chunk_size <= 0:
                raise ValueError("query_chunk_size must be a positive integer")
            query_chunk_size = int(query_chunk_size)
        support = self._support_
        fast = self._use_g8_path(spec) and support.device_.type == "cuda"
        mixed = fast and self.mixed_precision and _mixed_precision_allowed(support)
        share = (
            self.preprocessing == "shared" and support.device_.type == "cuda"
            and encoded_groups.eligible(support.model_)
        )
        try:
            return self._predict_views(X, spec, query_chunk_size, points_only, fast, mixed, share)
        except torch.cuda.OutOfMemoryError:
            if not share:
                raise
        # Drop the failed call's traceback and grids before retrying.
        warnings.warn(
            "Insufficient column memory, restarting with the same feature groups one member at a time",
            RuntimeWarning, stacklevel=2,
        )
        torch.cuda.empty_cache()
        return self._predict_views(X, spec, query_chunk_size, points_only, fast, mixed, share, stream=True)

    def _predict_views(self, X, spec, query_chunk_size, points_only, fast, mixed, share, *, stream=False):
        support = self._support_
        recipe, settings = spec["second"], spec["common"]
        members = int(self.ensemble_members)
        features = MemberFeatures(
            self._X_fit_, X, support.categorical_indices, threshold=recipe["threshold"], width=recipe["width"]
        )
        custom, view_name = None, None
        if self.preprocessing != "selected":
            grid_limit = None
            if share and not stream:
                row = support.model_.row_interactor
                per_column = (len(self._X_fit_) + len(X)) * row.embed_dim * 4
                grid_limit = encoded_groups.Grid.MAX_BYTES // per_column - row.num_cls
            custom, view_name = adaptive_views(
                # Use the fitted class IDs, including any missing category.
                # Regression standardization preserves squared correlations.
                features, self._X_fit_, X, support.Y_support_,
                support.target_types_ == CLASSIFICATION_TARGET, members, recipe["threshold"],
                share=share, grid_limit=grid_limit, missing=spec["third"]["numeric_missing_flags"],
            )
            if isinstance(custom, encoded_groups.StreamingFallback):
                warnings.warn(
                    "Column grid exceeds prediction budget, recomputing the same feature groups",
                    RuntimeWarning, stacklevel=2,
                )
                custom, stream = custom.views, True
        # Shared picks need the batched reader even for a non-G8 target cap.
        # Keep the published precision gate and the original selected path.
        fast = fast or (custom is not None and share)
        target_views = (
            _class_views(support, members)
            if recipe["target"] == 2 and CLASSIFICATION_TARGET in support.target_types_
            else None
        )
        cap = spec["max_targets_per_group"] or support.n_targets_
        group_count = math.ceil(support.n_targets_ / cap)
        group_rng = np.random.default_rng(settings["group_seed"])
        order_rng = np.random.default_rng(settings["within_group_seed"])
        totals, quantiles = {}, {}

        def member_jobs():
            views = custom if custom is not None else features.prepare(spec["third_id"], members=members)
            prefix = None
            if fast and custom is None and spec["third_id"] == "c20m0s0p0":
                # Fixed columns, no member-dependent signs. Reuse the very
                # same arrays so the batcher can verify identity before sharing.
                fixed = next(iter(views))
                views = repeat(fixed, members)
                model = support.model_
                if not model.col_embedder.target_aware and len(model.row_interactor.col_blocks) > 1:
                    prefix = ColumnPrefix(model, *fixed)
            for member, triple in zip(range(members), views, strict=True):
                X_support, query, mask = triple
                selection = triple if isinstance(triple, encoded_groups.Pick) else None
                positions = None
                if stream and selection is not None:
                    # Slice group anchors, never raw columns. Neighbours wrap
                    # around the pooled width, even for a single member.
                    X_support, query, mask = selection.grid.arrays
                    positions, selection = selection.ids, None
                if share and not stream and custom is not None and selection is None and group_count > 1:
                    prefix = ColumnPrefix(support.model_, X_support, query, mask)
                view = copy.copy(support)
                view.X_support_, view.categorical_mask_ = X_support, mask
                if target_views is not None:
                    view.Y_support_ = target_views[0][member]
                groups = np.array_split(group_rng.permutation(support.n_targets_), group_count)
                orders = [tuple(map(int, order_rng.permutation(sorted(group)))) for group in groups]
                codes = support._random_code_kwargs(member)
                orders.sort(key=lambda o: (len(o), o))
                yield member, [Job(view, query, order, codes, prefix, mixed, selection, positions) for order in orders]

        stats = InferenceStats()
        results = predict_members(
            member_jobs(),
            stats=stats,
            fast=fast,
            points_only=fast and points_only,
            fallback=predict_member,
            batch_size=1 if stream else settings["member_batch_size"],
            query_chunk_size=query_chunk_size or len(X),
            support_chunk_size=settings["support_chunk_size"],
            max_batch_cells=settings["max_batch_cells"],
        )
        for member, (values, member_quantiles) in results:
            for target, value in values.items():
                if target_views is not None and target in target_views[1][member]:
                    value = value[:, target_views[1][member][target]]
                if member == 0:
                    totals[target] = value.astype(np.float64)
                else:
                    totals[target] += value
            for target, value in member_quantiles.items():
                if member == 0:
                    quantiles[target] = value.astype(np.float64)
                else:
                    quantiles[target] += value

        values = [totals[target] / members for target in range(support.n_targets_)]
        quantiles = {target: value / members for target, value in quantiles.items()}
        for target, kind in enumerate(support.target_types_):
            labels = self._Y_fit_[:, target]
            if kind == REGRESSION_TARGET and np.unique(labels).size == 1:
                values[target].fill(float(labels[0]))
                if target in quantiles:
                    quantiles[target].fill(float(labels[0]))
        return assemble_prediction(
            support,
            values,
            quantiles,
            dict(
                model=spec["model"],
                group=spec["group"],
                second=spec["second_id"],
                third=view_name or spec["third_id"],
                inference_ensemble_size=members,
                checkpoint_sha256=spec["checkpoint"]["sha256"],
                preprocessing=("shared" if share else "adaptive") if view_name is not None else "selected",
                **({"column_reuse": stats.column_reuse} if share and view_name is not None else {}),
                mixed_precision_requested=self.mixed_precision,
                mixed_precision=stats.mixed_precision,
                row_attention_precision="float16" if stats.fp16_rows else "float32",
                query_chunk_size=query_chunk_size,
                effective_query_chunk_sizes=sorted(stats.chunk_sizes),
            ),
        )

    def predict(self, X, *, group_size=None, query_chunk_size=None):
        """Return a matrix of labels and point predictions."""
        return self._predict(X, group_size, query_chunk_size, points_only=True).prediction
