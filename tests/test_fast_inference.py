import os
import pickle
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from sklearn.base import clone

from lattice_mt import LatticeMT
from lattice_mt._model.inference import InferenceManager
from lattice_mt._model.kv_cache import KVCache
from lattice_mt._model_multioutput.learning import MultiOutputICLearning
from lattice_mt._sklearn import adaptive_batching as batching
from lattice_mt._sklearn.support import SupportEstimator, _SkipParameterInit


class MemberBatchingTest(unittest.TestCase):
    def members(self, targets, *, rows=16, count=8):
        model = object()
        for member in range(count):
            engine = SimpleNamespace(
                model_=model, X_support_=np.empty((rows, 2)), device_=torch.device("cpu"),
                target_types_=np.full(targets, 2),
            )
            groups = np.array_split(np.roll(np.arange(targets), member), (targets + 7) // 8)
            yield member, [
                batching.Job(engine, np.empty((3, 2)), tuple(group), {"id": member})
                for group in sorted(groups, key=len)
            ]

    def run_jobs(self, members, *, enabled=True, batch_size=4, fallback=None):
        return batching.predict_members(
            members, fast=enabled, batch_size=batch_size, fallback=fallback
        )

    def test_widths_and_member_order(self):
        for targets in (1, 8, 9, 16, 20, 134):
            with self.subTest(targets=targets):
                members = list(self.members(targets))
                expected = [(i, job) for i, jobs in members for job in jobs]
                with patch.object(batching, "_run", side_effect=lambda jobs, *_: jobs) as run:
                    actual = list(self.run_jobs(members))
                self.assertEqual(actual, expected)
                self.assertEqual(run.call_count, len(expected) // 4)
                for args, _ in run.call_args_list:
                    jobs = args[0]
                    self.assertEqual(len({len(job.order) for job in jobs}), 1)
                    self.assertEqual(len(jobs), 4)

    def test_lookahead_and_partial_window(self):
        prepared = []

        def members():
            for i, jobs in self.members(8):
                prepared.append(i)
                yield i, jobs

        with patch.object(batching, "_run", side_effect=lambda jobs, *_: jobs) as run:
            results = self.run_jobs(members(), batch_size=3)
            self.assertEqual(next(results)[0], 0)
            self.assertEqual(prepared, [0, 1, 2])
            self.assertEqual([i for i, _ in results], list(range(1, 8)))
            self.assertEqual([len(args[0]) for args, _ in run.call_args_list], [3, 3, 2])

    def test_opt_out_and_cell_limit(self):
        for enabled, rows in ((False, 16), (True, 2**19)):
            with patch.object(batching, "_run", side_effect=lambda jobs, *_: jobs) as run:
                list(self.run_jobs(self.members(1, rows=rows), enabled=enabled))
                self.assertEqual(run.call_count, 8)

    def test_long_support_preserves_within_member_batches(self):
        for rows, targets, expected in ((4096, 8, [4, 4]), (4097, 8, [1] * 8), (4097, 16, [2] * 8)):
            with self.subTest(rows=rows, targets=targets):
                members = list(self.members(targets, rows=rows))
                with patch.object(batching, "_run", side_effect=lambda jobs, *_: jobs) as run:
                    actual = list(self.run_jobs(members))
                self.assertEqual(actual, [(i, job) for i, jobs in members for job in jobs])
                self.assertEqual([len(args[0]) for args, _ in run.call_args_list], expected)
                if rows > 4096:
                    for args, _ in run.call_args_list:
                        self.assertEqual(len({j.codes["id"] for j in args[0]}), 1)

    def test_different_models_never_share_a_batch(self):
        members = list(self.members(1, count=4))
        members[2][1][0].engine.model_ = object()
        with patch.object(batching, "_run", side_effect=lambda jobs, *_: jobs) as run:
            list(self.run_jobs(members))
        self.assertEqual([len(args[0]) for args, _ in run.call_args_list], [2, 1, 1])

    def test_oom_splits_and_falls_back_in_order(self):
        failed = []

        def run(jobs, *_):
            if failed:
                self.assertIsNone(failed[-1]())
            if len(jobs) > 1 or jobs[0].codes["id"] == 2:
                tensor = torch.empty(1)
                failed.append(weakref.ref(tensor))
                raise torch.cuda.OutOfMemoryError()
            return [jobs[0].codes["id"]]

        fallback = Mock(return_value=2)
        with patch.object(batching, "_run", run), patch("torch.cuda.empty_cache"):
            results = list(self.run_jobs(self.members(1), fallback=fallback))
        self.assertEqual(results, [(i, i) for i in range(8)])
        fallback.assert_called_once()
        self.assertFalse(fallback.call_args.kwargs["options"].share_features)
        self.assertEqual(fallback.call_args.args[3]["id"], 2)

    def test_prefix_identity_budget_and_completion(self):
        views = (object(), np.empty((3, 2)), np.empty((2, 2)), object())
        prefix = batching.ColumnPrefix(*views)
        self.assertTrue(prefix.matches(*views))
        self.assertFalse(prefix.matches(views[0], views[1], views[2].copy(), views[3]))
        x = torch.empty(1, 3, 3, 4)
        with (
            patch("torch.cuda.mem_get_info", return_value=(320, 320)),
            patch("torch.cuda.memory_reserved", return_value=0),
            patch("torch.cuda.memory_allocated", return_value=0),
        ):
            prefix.segment(x, 3, 1, support=True).fill_(1)
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                prefix.finish()
            prefix.segment(x, 2, 1, support=False).fill_(2)
            prefix.finish()
            self.assertTrue(prefix.ready)
            self.assertEqual(prefix.grid.nbytes, 160)
            self.assertTrue((prefix.segment(None, 3, 1, support=True) == 1).all())
            self.assertTrue((prefix.segment(None, 1, 1, support=False) == 2).all())
            prefix.discard()
            self.assertIsNone(prefix.grid)
            small = batching.ColumnPrefix(*views)
            small.MAX_BYTES = 159
            self.assertIsNone(small.segment(x, 3, 1, support=True))
            self.assertFalse(small.matches(*views))

    def test_oom_discards_prefix_before_retrying_same_batch(self):
        members = list(self.members(1, count=2))
        prefix = batching.ColumnPrefix(object(), [0], [1], None)
        for _, jobs in members:
            jobs[0].prefix = prefix
        sizes = []

        def run(jobs, *_):
            sizes.append(len(jobs))
            if len(sizes) == 1:
                prefix.grid = torch.empty(1)
                raise torch.cuda.OutOfMemoryError()
            self.assertIsNone(prefix.grid)
            self.assertTrue(prefix.disabled)
            return jobs

        with patch.object(batching, "_run", run), patch("torch.cuda.empty_cache"):
            list(self.run_jobs(members))
        self.assertEqual(sizes, [2, 2])

    def test_inner_retry_keeps_support_statistics_and_propagates_oom(self):
        manager = InferenceManager("tf_col", out_dim=1)
        manager.configure(device="cuda:0", offload=False, use_amp=False)
        features = torch.arange(4.0).view(4, 1, 1)
        stats = {"support": features}
        cache = KVCache(ecdf=stats)
        inputs = dict(features=features, col_cache=cache)

        def forward(features, col_cache):
            if len(features) > 1:
                raise torch.cuda.OutOfMemoryError()
            return features

        # Exercise the CUDA batching loop with CPU buffers, including on CPU-only CI.
        with (
            patch.object(manager, "estimate_safe_batch_size", return_value=(4096, 2)),
            patch.object(manager, "_allocate_output_buffer", return_value=(torch.empty_like(features), None)),
            patch.object(manager, "_to_exe_device", side_effect=lambda value: value),
            patch("torch.cuda.empty_cache"),
        ):
            torch.testing.assert_close(manager(forward, inputs), features)
            self.assertIs(cache.ecdf, stats)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                manager(Mock(side_effect=torch.cuda.OutOfMemoryError()), inputs)

    def test_only_identical_feature_views_can_share(self):
        engine = SimpleNamespace(
            model_=SimpleNamespace(col_embedder=SimpleNamespace(target_aware=False)),
            X_support_=np.ones((2, 1)),
            categorical_mask_=np.zeros(1, dtype=bool),
        )
        job = batching.Job(engine, np.ones((3, 1)), (0,), {})
        other = batching.Job(SimpleNamespace(**vars(engine)), job.query, (1,), {})

        def shared():
            return batching._batch_options([job, other], np.array([[1], [2]]), True).share_features

        self.assertTrue(shared())
        other.query = job.query.copy()
        self.assertFalse(shared())
        other.query = job.query
        other.engine.categorical_mask_ = engine.categorical_mask_.copy()
        self.assertFalse(shared())
        other.engine.categorical_mask_ = engine.categorical_mask_
        other.engine.X_support_ = engine.X_support_.copy()
        self.assertFalse(shared())
        other.engine.X_support_ = engine.X_support_
        engine.model_.col_embedder.target_aware = True
        self.assertFalse(shared())


class FastInferenceTest(unittest.TestCase):
    def test_mixed_precision_uses_joint_support_only(self):
        from lattice_mt._sklearn.multi_output import _mixed_precision_allowed

        def allowed(n, classes=0, minority=128):
            y = np.zeros((n, 2))
            y[:minority, 1] = 1
            return _mixed_precision_allowed(SimpleNamespace(
                Y_support_=y, target_types_=np.array([2, 1 if classes else 2]),
                target_num_classes_=np.array([0, classes]),
            ))

        self.assertFalse(allowed(127))
        self.assertTrue(allowed(128))
        self.assertFalse(allowed(2047, 3))
        self.assertTrue(allowed(2048, 3))
        self.assertFalse(allowed(4095, 2))
        self.assertFalse(allowed(4096, 2, 127))
        self.assertTrue(allowed(4096, 2))

    def test_option_is_cloneable_and_validated_before_loading(self):
        estimator = LatticeMT(target_types="regression")
        self.assertTrue(estimator.mixed_precision)
        self.assertTrue(clone(estimator).mixed_precision)
        self.assertFalse(clone(estimator.set_params(mixed_precision=False)).mixed_precision)
        with self.assertRaisesRegex(ValueError, "mixed_precision"):
            estimator.set_params(mixed_precision="false").fit([[1.0]], [[1.0]])

    def test_pickle_loads_missing_options_and_preserves_explicit_options(self):
        model = LatticeMT(target_types="regression", mixed_precision=True)
        model._support_ = SupportEstimator(
            __file__, target_types="regression", target_names=None,
            device="cpu", categorical_indices=None, fast_load=True,
        )
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                if legacy:
                    del model.mixed_precision
                    del model._support_.fast_load
                restored = pickle.loads(pickle.dumps(model))
                self.assertEqual(restored.get_params()["mixed_precision"], not legacy)
                self.assertEqual(restored._support_.get_params()["fast_load"], not legacy)
                self.assertTrue(restored.set_params(mixed_precision=True).mixed_precision)

    def test_skipping_init_is_scoped_to_parameters(self):
        with torch.random.fork_rng(devices=[]):
            value = torch.empty(3)
            weight = torch.nn.Parameter(torch.zeros(3))
            with _SkipParameterInit():
                torch.nn.init.uniform_(weight, 1.0, 2.0)
                torch.nn.init.uniform_(value, 1.0, 2.0)
            self.assertTrue(torch.all(value >= 1.0))
            self.assertTrue(torch.all(weight == 0.0))
            torch.nn.init.uniform_(weight, 1.0, 2.0)
            self.assertTrue(torch.all(weight >= 1.0))

    def test_fast_load_rejects_a_missing_parameter(self):
        # Check the strict load before any device transfer, including on CPU-only CI.
        support = SupportEstimator(
            __file__, target_types="regression", target_names=None,
            device="cuda", categorical_indices=None, fast_load=True,
        )
        support.device_ = torch.device("cuda:0")
        checkpoint = {"config": {}, "state_dict": {"weight": torch.ones(2, 2)}}
        with (
            patch("torch.load", return_value=checkpoint) as load,
            patch("lattice_mt._sklearn.support.LatticeNetwork", return_value=torch.nn.Linear(2, 2)),
            self.assertRaisesRegex(RuntimeError, "bias"),
        ):
            support._load_model()
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertTrue(load.call_args.kwargs["mmap"])
        self.assertFalse(hasattr(support, "model_"))

    @torch.inference_mode()
    def test_last_support_layer_and_mean_decoder(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(18)
            icl = MultiOutputICLearning(
                max_classes=3, num_quantiles=19, d_model=16, num_blocks=3, nhead=2,
                dim_feedforward=32, dropout=0.0, activation="gelu", norm_first=True,
                bias_free_ln=False, ssmax=False, zero_init=False, attn_res_block_size=1,
                attn_res_softmax=True, ffn_impl="mlp", sandwich_post_norm=False, qk_norm=True,
            ).eval()
            h, z = torch.randn(2, 7, 16), torch.randn(2, 7, 3, 16)
        mask = torch.ones(2, 3, dtype=torch.bool)
        full, fast = KVCache(), KVCache()
        output = icl.forward_with_cache(h, z, mask, full, train_size=7)
        with patch.object(icl.local_blocks[-1], "forward", side_effect=AssertionError):
            result = icl.forward_with_cache(h, z, mask, fast, train_size=7, cache_only=True)
        self.assertIsNone(result)
        self.assertEqual(set(full.kv), set(fast.kv))
        for index in full.kv:
            torch.testing.assert_close(fast.kv[index].key, full.kv[index].key)
            torch.testing.assert_close(fast.kv[index].value, full.kv[index].value)
        quantiles = icl.regression_decoder(output).sort(dim=-1).values
        torch.testing.assert_close(icl.regression_mean(output), quantiles.mean(dim=-1, keepdim=True))
        with self.assertRaisesRegex(ValueError, "support-only"):
            icl.forward_with_cache(h, z, mask, fast, train_size=6, cache_only=True)

    @unittest.skipUnless(os.environ.get("LATTICE_MT_TEST_CHECKPOINT"), "Requires the Lattice-MT checkpoint")
    def test_mixed_predictions_and_full_quantiles(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(36, 4))
        y = np.column_stack([np.where(X[:32, 0] > 0, 9, -3), X[:32, 1:3], np.full(32, 4.0)])
        model = LatticeMT(
            target_types=["classification"] + ["regression"] * 3,
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        fast = clone(model).fit(X[:32], y)
        with patch.object(model, "_use_g8_path", return_value=False):
            model.fit(X[:32], y)
            expected = model.predict_multi_target(X[32:], query_chunk_size=3)
        net = fast._support_.model_
        self.assertIsNot(net, model._support_.model_)
        actual_state = net.state_dict()
        for name, tensor in model._support_.model_.state_dict().items():
            torch.testing.assert_close(actual_state[name], tensor, atol=0, rtol=0)
        query = X[32:]
        with patch.object(batching, "_run", wraps=batching._run) as run:
            actual = fast.predict_multi_target(query, query_chunk_size=3)
            on_cuda = fast._support_.device_.type == "cuda"
            self.assertEqual(run.call_count, 2 if on_cuda else 8)
            run.reset_mock()
            icl = net.icl_predictor
            with patch.object(icl, "regression_mean", wraps=icl.regression_mean) as mean:
                points = fast.predict(query, query_chunk_size=3)
                self.assertEqual(mean.called, on_cuda)
            self.assertEqual(run.call_count, 2 if on_cuda else 8)
            run.reset_mock()
            fast.predict(query, group_size=4)
            self.assertEqual(run.call_count, 8)
        self.assertEqual(actual.metadata, expected.metadata)
        self.assertTrue(actual.metadata["mixed_precision_requested"])
        self.assertFalse(actual.metadata["mixed_precision"])
        self.assertEqual(actual.metadata["row_attention_precision"], "float32")
        self.assertEqual(actual.metadata["query_chunk_size"], 3)
        self.assertEqual(actual.metadata["effective_query_chunk_sizes"], [1, 3])
        protected = fast.set_params(mixed_precision=True).predict_multi_target(query)
        self.assertTrue(protected.metadata["mixed_precision_requested"])
        self.assertFalse(protected.metadata["mixed_precision"])
        self.assertIsNone(protected.metadata["query_chunk_size"])
        self.assertEqual(protected.metadata["effective_query_chunk_sizes"], [4])
        np.testing.assert_allclose(points, expected.prediction, atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(actual.prediction[:, 0], expected.prediction[:, 0])
        for left, right in zip(actual.target_matrices, expected.target_matrices, strict=True):
            self.assertEqual((left.name, left.kind, left.classes), (right.name, right.kind, right.classes))
            np.testing.assert_allclose(left.values, right.values, atol=1e-5, rtol=1e-5)
        self.assertEqual(list(actual.quantiles), list(expected.quantiles))
        for name in expected.quantiles:
            np.testing.assert_allclose(actual.quantiles[name], expected.quantiles[name], atol=1e-5, rtol=1e-5)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("LATTICE_MT_TEST_CHECKPOINT"),
        "Requires CUDA and the Lattice-MT checkpoint",
    )
    def test_fp16_cache_is_scoped_to_one_prediction(self):
        rng = np.random.default_rng(321)
        X = rng.normal(size=(144, 6))
        model = LatticeMT(
            target_types=["regression"] * 2,
            device="cuda:0", model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(X[:128], X[:128, :2])
        net = model._support_.model_
        seen = set()

        def observe(module, args, kwargs):
            kv = kwargs.get("cached_kv")
            if kv is not None:
                seen.add((kv.key.dtype, kv.value.dtype))

        with net.icl_predictor.cross_row.blocks[-1].attn.register_forward_pre_hook(observe, with_kwargs=True):
            automatic = model.predict_multi_target(X[128:])
            self.assertTrue(automatic.metadata["mixed_precision_requested"])
            self.assertTrue(automatic.metadata["mixed_precision"])
            self.assertEqual(seen, {(torch.float16, torch.float16)})
            seen.clear()
            baseline = model.set_params(mixed_precision=False).predict_multi_target(X[128:])
            self.assertFalse(baseline.metadata["mixed_precision_requested"])
            self.assertFalse(baseline.metadata["mixed_precision"])
            self.assertEqual(seen, {(torch.float32, torch.float32)})
            seen.clear()
            model.set_params(mixed_precision=True)
            full = model.predict_multi_target(X[128:], query_chunk_size=5)
            self.assertTrue(full.metadata["mixed_precision"])
            self.assertEqual(full.metadata["row_attention_precision"], "float32")
            self.assertEqual(full.metadata["effective_query_chunk_sizes"], [1, 5])
            pred = model.predict(X[128:])
            self.assertEqual(seen, {(torch.float16, torch.float16)})
            seen.clear()
            explicit = model.set_params(mixed_precision=False).predict(X[128:])
            np.testing.assert_allclose(explicit, baseline.prediction, atol=1e-5, rtol=1e-5)
            self.assertEqual(seen, {(torch.float32, torch.float32)})
            seen.clear()
            repeated = model.set_params(mixed_precision=True).predict(X[128:])
            self.assertEqual(seen, {(torch.float16, torch.float16)})
            np.testing.assert_array_equal(pred, repeated)
        self.assertEqual(next(net.parameters()).dtype, torch.float32)
        np.testing.assert_allclose(pred, full.prediction, atol=0.01, rtol=0.01)
        np.testing.assert_allclose(pred, baseline.prediction, atol=0.01, rtol=0.01)

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("LATTICE_MT_TEST_CHECKPOINT"),
        "Requires CUDA and the Lattice-MT checkpoint",
    )
    def test_fallback_records_successful_chunks_and_precision(self):
        x = np.random.default_rng(11).normal(size=(135, 3))
        model = LatticeMT(
            target_types="regression", mixed_precision=True,
            device="cuda:0", model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x[:128], x[:128, 0])
        with patch.object(batching, "_run", side_effect=torch.cuda.OutOfMemoryError):
            result = model.predict_multi_target(x[128:], query_chunk_size=3)
        self.assertEqual(result.metadata["effective_query_chunk_sizes"], [1, 3])
        self.assertTrue(result.metadata["mixed_precision"])
        self.assertEqual(result.metadata["row_attention_precision"], "float32")
        self.assertTrue(np.isfinite(result.prediction).all())

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("LATTICE_MT_TEST_CHECKPOINT"),
        "Requires CUDA and the Lattice-MT checkpoint",
    )
    def test_wide_classification_default_and_fp32_across_chunks(self):
        rng = np.random.default_rng(2727)
        x = rng.normal(size=(4096 + 17, 128))
        y = (x[:4096, 0] > 0).astype(int)
        model = LatticeMT(
            target_types="classification", device="cuda:0",
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x[:4096], y)
        query = x[4096:]
        mixed = model.predict_multi_target(query, query_chunk_size=8)
        self.assertTrue(mixed.metadata["mixed_precision_requested"])
        fp32 = model.set_params(mixed_precision=False).predict_multi_target(query)
        chunked = model.predict_multi_target(query, query_chunk_size=8)
        self.assertFalse(fp32.metadata["mixed_precision"])
        self.assertEqual(fp32.metadata["row_attention_precision"], "float32")
        self.assertEqual(chunked.metadata["effective_query_chunk_sizes"], [1, 8])
        np.testing.assert_array_equal(fp32.prediction, chunked.prediction)
        np.testing.assert_allclose(
            fp32.target_matrices[0].values, chunked.target_matrices[0].values, atol=1e-4, rtol=1e-4,
        )
        self.assertTrue(mixed.metadata["mixed_precision"])
        self.assertEqual(mixed.metadata["row_attention_precision"], "float16")
        np.testing.assert_allclose(
            fp32.target_matrices[0].values, mixed.target_matrices[0].values, atol=0.01, rtol=0.01,
        )

    @unittest.skipUnless(
        torch.cuda.is_available() and os.environ.get("LATTICE_MT_TEST_CHECKPOINT"),
        "Requires CUDA and the Lattice-MT checkpoint",
    )
    def test_single_lane_prefix_is_local_to_one_prediction(self):
        rng = np.random.default_rng(105)
        X = rng.normal(size=(80, 5))
        y = np.column_stack([X[:72, 0] > 0, X[:72, 1]])
        model = LatticeMT(
            target_types=["classification", "regression"],
            device="cuda:0", model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(X[:72], y)
        embed = model._support_.model_.col_embedder
        with (
            patch.object(batching, "_batch_limit", return_value=1),
            patch.object(embed, "forward_with_cache", wraps=embed.forward_with_cache) as call,
        ):
            for query in (X[72:], X[72:] + 1):
                call.reset_mock()
                cached = model.predict_multi_target(query, query_chunk_size=3)
                self.assertEqual(call.call_count, 4)
                with patch.object(batching.ColumnPrefix, "MAX_BYTES", 0):
                    ref = model.predict_multi_target(query, query_chunk_size=3)
                np.testing.assert_array_equal(cached.prediction, ref.prediction)
                for name, values in ref.quantiles.items():
                    np.testing.assert_array_equal(cached.quantiles[name], values)
                np.testing.assert_array_equal(cached.target_matrices[0].values, ref.target_matrices[0].values)
