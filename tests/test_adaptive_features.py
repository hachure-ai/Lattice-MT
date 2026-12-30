"""Support-only preprocessing tests. No checkpoint download is required."""

import unittest

import numpy as np
from sklearn.base import clone

from lattice_mt import LatticeMT
from lattice_mt._sklearn.lattice_preprocessing.adaptive_features import (
    _balanced_indices,
    _informative_columns,
    _ordered_signal,
    adaptive_views,
)
from lattice_mt._sklearn.lattice_preprocessing.member_features import MemberFeatures


class AdaptiveFeatureTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(810)

    def views(self, x, q, y, kinds, cat=()):
        fitted = MemberFeatures(x, q, list(cat), threshold=4, width=500)
        views, label = adaptive_views(fitted, x, q, y, np.array(kinds), 8, 4)
        if views is None:
            return [], label
        return list(views), label

    def test_estimator_default_and_clone(self):
        model = LatticeMT(target_types="regression")
        self.assertEqual(model.preprocessing, "shared")
        model.set_params(preprocessing="adaptive")
        self.assertEqual(clone(model).preprocessing, "adaptive")
        model.set_params(preprocessing="bad")
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            model.fit(np.ones((5, 2)), np.ones((5, 2)))

    def test_balanced_without_replacement(self):
        for d, w, n in [(501, 500, 64), (1536, 384, 64), (1024, 256, 0), (6000, 500, 64)]:
            core = np.arange(n, dtype=np.intp)
            selected = list(_balanced_indices(d, w, 8, core))
            self.assertEqual(len(selected), 8)
            self.assertGreater(len({tuple(sorted(row)) for row in selected}), 1)
            for row in selected:
                self.assertEqual(len(np.unique(row)), w)
                self.assertTrue(np.isin(core, row).all())
            counts = np.bincount(np.concatenate(selected), minlength=d)
            self.assertTrue((counts[:n] == 8).all())
            self.assertLessEqual(np.ptp(counts[n:]), 1)
            self.assertEqual(np.count_nonzero(counts), min(d, n + 8 * (w - n)))

    def test_relevance_treats_codes_as_unordered(self):
        x = self.rng.normal(size=(128, 700))
        labels = np.digitize(x[:, 6], [-0.4, 0.4])
        y = np.column_stack([x[:, 4], labels])
        a = _informative_columns(x, y, [False, True], 12)
        y[:, 1] = np.array([100, -5, 7])[labels]
        b = _informative_columns(x, y, [False, True], 12)
        self.assertEqual(set(a), set(b))
        self.assertTrue({4, 6}.issubset(set(a)))
        self.assertEqual(_informative_columns(x, y * 0, [False, True], 12).size, 0)

    def test_support_query_alignment_and_query_independence(self):
        for smooth in (False, True):
            x = self.rng.normal(size=(60, 800))
            if smooth:
                x = x.cumsum(axis=1)
            y = self.rng.normal(size=(len(x), 2))
            original = x.copy()
            short, label = self.views(x, x[:4].copy(), y, [False, False])
            long, other = self.views(x, np.vstack([x[:4], x[5:10] * 50]), y, [False, False])
            self.assertEqual(label, other)
            self.assertEqual(len(short), 8)
            self.assertEqual(label.startswith("signal-"), smooth)
            self.assertEqual(short[0][0].shape[1], 100 if smooth else 500)
            signatures = set()
            for (a, b, mask), (c, d, mask2) in zip(short, long):
                np.testing.assert_allclose(a, c, atol=1e-6)
                np.testing.assert_allclose(b, d[:4], atol=1e-6)
                np.testing.assert_allclose(b, a[:4], atol=1e-5)
                np.testing.assert_array_equal(mask, mask2)
                self.assertEqual(mask.shape, (a.shape[1],))
                self.assertEqual(a.dtype, np.float32)
                self.assertTrue(a.flags.c_contiguous)
                signatures.add(a.tobytes())
            self.assertEqual(len(signatures), 8)
            np.testing.assert_array_equal(x, original)

    def test_small_sample_and_constant_support_are_safe(self):
        x = self.rng.normal(size=(16, 800)).cumsum(axis=1)
        self.assertFalse(_ordered_signal(x))
        self.assertFalse(_ordered_signal(np.zeros((64, 700))))
        x[:, :600] = np.nan
        x[:, 600:] = 1
        views, _ = self.views(x, x[:1], x[:, -2:], [False, False])
        for train, test, mask in views:
            self.assertTrue(np.isfinite(train).all() and np.isfinite(test).all())
            self.assertEqual(mask.shape, (1,))

    def test_narrow_boundary_and_mixed_fallback(self):
        x = self.rng.normal(size=(48, 500))
        y = self.rng.normal(size=(48, 2))
        y[:, 0] = (y[:, 0] > 0)
        mixed, label = self.views(x, x[:7], y, [True, False])
        self.assertIsNone(label)
        self.assertEqual(mixed, [])
        for d in (1, 13, 500):
            a, name = self.views(x[:, :d], x[:7, :d], y, [False, False])
            self.assertEqual(len(a), 8)
            for train, test, mask in a:
                self.assertEqual(train.shape, (48, d))
                np.testing.assert_allclose(train[:7], test, atol=2e-6)

    def test_tail_compression_only_in_second_half_for_classification(self):
        x = self.rng.normal(size=(80, 13))
        x[0, 0] = 30
        y = x[:, :2] > 0
        reg, _ = self.views(x, x[:7], y, [False, False])
        cls, label = self.views(x, x[:7], y, [True, True])
        self.assertEqual(label, "shuffle-sign-mixasinh")
        for i, (a, b, _) in enumerate(cls):
            np.testing.assert_allclose(a[:7], b, atol=1e-5)
            self.assertEqual(np.array_equal(a, reg[i][0]), i < 4)

    def test_ordered_numeric_regression_only(self):
        t = np.linspace(0, 1, 110)
        x = self.rng.normal(size=(80, 4)) @ np.array([np.ones_like(t), t, t**2, t**3])
        y = x[:, [20, 70]]
        views, label = self.views(x, x[:3], y, [False, False])
        self.assertEqual(label, "signal-sg2w31-96-seqmix")
        self.assertEqual(len(views), 8)
        for a, b, _ in views:
            self.assertEqual(a.shape[1], 96)
            np.testing.assert_allclose(a[:3], b, atol=1e-5)
        _, other = self.views(x, x[:3], y > 0, [True, True])
        self.assertFalse((other or "").startswith("signal-"))
        noise = self.rng.normal(size=x.shape)
        weak = self.rng.normal(size=(len(x), 1)) + 0.3 * noise
        self.assertFalse(_ordered_signal(weak))

    def test_relax_core_for_large_tables(self):
        for d, count in [(3995, 0), (3979, 3), (4500, 64)]:
            x = self.rng.normal(size=(48, d))
            views, label = self.views(x, x[:3], x[:, :2], [False, False])
            self.assertEqual(label, f"balanced-500-core{count}")
            distinct = {row.tobytes() for a, _, _ in views for row in a.T}
            self.assertEqual(len(distinct), min(d, count + 8 * (500 - count)))

    def test_core_skips_categorical_codes(self):
        x = self.rng.normal(size=(48, 15))
        mask = np.ones(x.shape[1], dtype=bool)
        mask[4] = False
        ids = _informative_columns(x, x[:, :2], [False, False], 8, mask)
        self.assertEqual(list(ids), [4])

    def test_categorical_mask_and_unknowns(self):
        x = self.rng.normal(size=(110, 520))
        x[:, 0] = self.rng.integers(0, 4, len(x))
        x[:, 1] = self.rng.integers(0, 28, len(x))
        x[::7, 2] = np.nan
        q = np.vstack([x[:3], x[4:6]])
        q[-2:, :2] = 100
        y = np.column_stack([x[:, 3], x[:, 4] > 0])
        views, label = self.views(x, q, y, [False, True], (0, 1))
        self.assertTrue(label.startswith("balanced-"))
        self.assertEqual(len(views), 8)
        self.assertTrue(any(m.any() for _, _, m in views))
        for train, test, mask in views:
            self.assertEqual(len(mask), 500)
            np.testing.assert_array_equal(test[:3], train[:3])
            self.assertTrue(np.isfinite(test).all())
            self.assertTrue(np.isin(train[:, mask], np.arange(-1, 28)).all())


if __name__ == "__main__":
    unittest.main()
