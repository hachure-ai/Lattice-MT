import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from lattice_mt import LatticeMT
from lattice_mt._sklearn import adaptive_batching, inference_context
from lattice_mt._sklearn.multi_output_inference import assemble_prediction, inverse_regression


class InferenceStateTest(unittest.TestCase):
    def test_cache_claim_is_exclusive_and_exception_safe(self):
        model = Mock()
        model.col_embedder.feature_group_size = 1
        model.row_interactor.num_cls = 1
        engine = SimpleNamespace(model_=model, device_=torch.device("cpu"), X_support_=np.zeros((8, 2)))

        def run(chunk_size):
            with inference_context.cached_inference(engine, 1, 1, chunk_size, 3, 256):
                return model.inference_query_chunk_size

        with ThreadPoolExecutor(max_workers=1) as pool:
            with self.assertRaisesRegex(ValueError, "interrupted"):
                with inference_context.cached_inference(engine, 1, 1, 7, 3, 256):
                    with self.assertRaisesRegex(RuntimeError, "Concurrent inference"):
                        pool.submit(run, 2).result(timeout=5)
                    self.assertEqual(model.inference_query_chunk_size, 7)
                    model.clear_cache.assert_called_once()
                    raise ValueError("interrupted")
            self.assertEqual(model.clear_cache.call_count, 2)
            self.assertEqual(pool.submit(run, 2).result(timeout=5), 2)

    def test_overlapping_cuda_calls_restore_precision_after_last_exit(self):
        # Simulate two independent estimators sharing the process-wide setting.
        backend = SimpleNamespace(fp32_precision="tf32")
        cuda = torch.device("cuda")
        with patch.object(inference_context, "torch") as api:
            api.backends.cuda.matmul = backend
            with ExitStack() as later:
                with inference_context._claim_cache(object(), cuda):
                    later.enter_context(inference_context._claim_cache(object(), cuda))
                self.assertEqual(backend.fp32_precision, "ieee")
            self.assertEqual(backend.fp32_precision, "tf32")

    def test_legacy_cuda_precision_restored_after_failure(self):
        with patch.object(inference_context, "torch") as api:
            api.backends.cuda.matmul = SimpleNamespace()
            api.get_float32_matmul_precision.return_value = "medium"
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                with inference_context._claim_cache(object(), torch.device("cuda")):
                    api.set_float32_matmul_precision.assert_called_once_with("highest")
                    raise torch.cuda.OutOfMemoryError()
            api.set_float32_matmul_precision.assert_called_with("medium")

    def test_inverse_regression_preserves_normal_rounding_and_extreme_tails(self):
        q = np.array([[-2., 0., 2.]], dtype=np.float32)
        normal = StandardScaler().fit([[1.], [2.], [4.]])
        values = inverse_regression(normal, q)
        self.assertEqual(values.dtype, np.float32)
        np.testing.assert_array_equal(values, normal.inverse_transform(q.T).T)
        extreme = StandardScaler().fit([[-3e38], [3e38]])
        tails = inverse_regression(extreme, q)
        self.assertEqual(tails.shape, q.shape)
        np.testing.assert_allclose(tails, [[-6e38, 0., 6e38]])

    def test_nonfinite_quantiles_cannot_hide_behind_a_finite_point(self):
        support = SimpleNamespace(target_types_=[2], target_names_=["value"])
        with self.assertRaisesRegex(ValueError, "quantiles"):
            assemble_prediction(support, [np.zeros((1, 1))], {0: np.array([[0., np.inf]])}, {})

    @unittest.skipUnless(os.environ.get("LATTICE_MT_TEST_CHECKPOINT"), "Requires the Lattice-MT checkpoint")
    def test_default_dtype_and_real_multi_group_fallback(self):
        x = np.random.default_rng(7).normal(size=(36, 4))
        # Nine targets force unequal group widths and non-contiguous target indices.
        y = np.column_stack([x[:32, 0] > 0, *[x[:32, j % 4] + j for j in range(8)]])
        model = LatticeMT(
            target_types=["classification"] + ["regression"] * 8,
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        )
        original = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            model.fit(x[:32], y)
            normal = model.predict_multi_target(x[32:], query_chunk_size=3)
            self.assertEqual(torch.get_default_dtype(), torch.float64)
        finally:
            torch.set_default_dtype(original)
        with patch.object(adaptive_batching, "_run", side_effect=torch.cuda.OutOfMemoryError):
            recovered = model.predict_multi_target(x[32:], query_chunk_size=3)
        self.assertEqual(normal.metadata, recovered.metadata)
        np.testing.assert_array_equal(normal.prediction[:, 0], recovered.prediction[:, 0])
        np.testing.assert_allclose(normal.prediction, recovered.prediction, atol=1e-5, rtol=1e-5)
        for name, values in normal.quantiles.items():
            np.testing.assert_allclose(values, recovered.quantiles[name], atol=1e-5, rtol=1e-5)
        self.assertIsNone(model._support_.model_._cache)
