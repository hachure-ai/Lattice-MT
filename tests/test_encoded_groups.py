"""Check the default mode and prediction-local group indexing."""

import os
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sklearn.base import clone

from lattice_mt import LatticeMT
from lattice_mt._model_multioutput.row import ColumnSelection
from lattice_mt._sklearn.encoded_groups import BatchSelection, Grid, Pick
from lattice_mt._sklearn.lattice_preprocessing.adaptive_features import adaptive_views
from lattice_mt._sklearn.lattice_preprocessing.member_features import MemberFeatures


class EncodedGroupsTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(574)

    def test_estimator_parameter(self):
        m = LatticeMT(target_types=["regression"])
        self.assertEqual(m.preprocessing, "shared")
        m.set_params(preprocessing="shared")
        self.assertEqual(clone(m).preprocessing, "shared")
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            m.set_params(preprocessing="unknown").fit(np.ones((5, 2)), np.arange(5)[:, None])

    def test_legacy_estimator_uses_the_checkpoint_recipe(self):
        original = LatticeMT(target_types="regression")
        state = original.__getstate__()
        del state["preprocessing"]
        del state["ensemble_members"]
        restored = LatticeMT.__new__(LatticeMT)
        restored.__setstate__(state)
        self.assertEqual(restored.get_params()["preprocessing"], "selected")
        self.assertEqual(restored.ensemble_members, 8)

    def test_ensemble_size_and_clone(self):
        model = LatticeMT(target_types="regression")
        self.assertEqual((model.ensemble_members, model.group_size), (8, 8))
        model.set_params(ensemble_members=np.int64(5))
        self.assertEqual(clone(model).ensemble_members, 5)
        for invalid in (True, False, 0, -3, 1.5, "8", None):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "ensemble_members"):
                model.set_params(ensemble_members=invalid).fit(np.ones((4, 1)), np.arange(4))

    def test_variable_member_counts_and_tails(self):
        for rows, cols, cap, stride in ((4097, 7, 500, 2), (40, 601, 500, 4), (40, 1061, 1000, 4)):
            x = self.rng.normal(size=(rows, cols))
            fitted = MemberFeatures(x, x[:2], [], threshold=4, width=cap)
            for count in (1, 2, 3, 4, 5, 7, 8, 9, 12, 17):
                with self.subTest(rows=rows, cols=cols, count=count):
                    args = fitted, x, x[:2], x[:, :1], np.array([False]), count, 4
                    views = list(adaptive_views(*args, share=True)[0])
                    refs = list(adaptive_views(*args)[0])
                    self.assertEqual(len(views), count)
                    grids = [v.grid for v in views if isinstance(v, Pick)]
                    self.assertEqual(len(grids), count - int(count % stride == 1))
                    for grid in set(grids):
                        self.assertIn(grids.count(grid), range(2, stride + 1))
                    for view, ref in zip(views, refs, strict=True):
                        if isinstance(view, Pick):
                            self.assertEqual(len(view.ids), min(cols, cap))
                            if cols > cap:
                                pooled = view.grid.arrays[0]
                                ids = (view.ids + 1) % pooled.shape[1]
                                np.testing.assert_array_equal(pooled[:, ids], ref[0])
                        else:
                            for a, b in zip(view, ref):
                                np.testing.assert_array_equal(a, b)

    def test_missing_channels_survive_the_group_recipe(self):
        x = self.rng.normal(size=(60, 4))
        x[::5, 2] = np.nan
        fitted = MemberFeatures(x, x[:3], [], threshold=3, width=1000)
        for enabled in (True, False):
            views, _ = adaptive_views(
                fitted, x, x[:3], x[:, :1], np.array([False]), 3, 3, share=True, missing=enabled,
            )
            for train, _, _ in views:
                self.assertEqual(train.shape[1], 4 + int(enabled))
                if enabled:
                    self.assertTrue(any(np.array_equal(v, np.isnan(x[:, 2])) for v in train.T))

    def test_long_narrow_boundary(self):
        x = self.rng.normal(size=(4097, 9))
        for n, expected in ((4096, 0), (4097, 4)):
            views, _ = self.views(x[:n], x[:3], x[:n, :2], [False, False])
            grids = [p.grid for p in views if isinstance(p, Pick)]
            self.assertEqual(len(set(grids)), expected)
            if expected:
                self.assertTrue(all(grids.count(g) == 2 for g in set(grids)))

    def test_independent_lanes_and_row_chunks(self):
        data = torch.arange(1 * 9 * 11 * 3).reshape(1, 9, 11, 3)[:, :, 2:]
        saved = data.clone()
        ids = torch.tensor([[4, 1, 3], [3, 0, 8]])
        seg = ColumnSelection(data, ids)
        ref = torch.stack([data[0].index_select(1, lane) for lane in ids])
        self.assertTrue(torch.equal(seg.gather(), ref))
        parts = [seg.gather(0, 4), seg.gather(4, 7), seg.gather(7, 9)]
        self.assertTrue(torch.equal(torch.cat(parts, dim=1), ref))
        seg.gather().zero_()
        self.assertTrue(torch.equal(data, saved))

    def test_incomplete_or_mixed_input(self):
        arrays = np.ones((7, 5)), np.zeros((4, 5)), np.zeros(5, bool)
        a, b = Grid(arrays), Grid(arrays)
        a.train = torch.ones((1, 7, 5, 3))
        a.test = torch.zeros((1, 4, 5, 3))
        args = (None, None, torch.device("cpu"), 3)
        p = Pick(a, [3, 0])
        with self.assertRaises(ValueError):
            BatchSelection([p, Pick(b, [3, 0])], *args)
        view = BatchSelection([p], *args)
        with self.assertRaises(RuntimeError):
            view.segment(None, 2, 0, support=False)
        view.segment(None, 7, 0, support=True)
        with self.assertRaises(RuntimeError):
            view.segment(None, 7, 0, support=True)
        view.segment(None, 3, 0, support=False)
        with self.assertRaises(RuntimeError):
            view.finish()
        view.segment(None, 1, 0, support=False)
        view.finish()
        with self.assertRaises(RuntimeError):
            view.segment(None, 1, 0, support=False)

    def views(self, x, q, y, kinds, cats=(), shared=True):
        features = MemberFeatures(x, q, list(cats), threshold=4, width=500)
        items, name = adaptive_views(features, x, q, y, np.array(kinds), 8, 4, share=shared)
        return list(items or []), name

    def test_no_query_dependent_layout_or_fit(self):
        x = self.rng.normal(size=(87, 632))
        x[:, 0] = self.rng.integers(0, 30, len(x))
        x[::9, 3] = np.nan
        y = np.column_stack([x[:, 12], x[:, 20] < 0])
        q = x[:6].copy()
        q[0, 0] = 500
        a, name = self.views(x, q, y, [False, True], [0])
        b, other = self.views(x, np.vstack([q, x[-5:] * 2]), y, [False, True], [0])
        self.assertEqual(name, other)
        self.assertEqual(len(a), 8)
        self.assertEqual(len({id(p.grid) for p in a}), 2)
        for p, r in zip(a, b):
            self.assertIsNot(p.grid, r.grid)
            self.assertEqual(len(np.unique(p.ids)), 500)
            np.testing.assert_array_equal(p.ids, r.ids)
            x1, q1, cat1 = p.grid.arrays
            x2, q2, cat2 = r.grid.arrays
            np.testing.assert_array_equal(x1, x2)
            np.testing.assert_array_equal(cat1, cat2)
            np.testing.assert_allclose(q1, q2[:len(q)], atol=1e-6)

    def test_wide_groups_only_contain_the_original_member_columns(self):
        from lattice_mt._sklearn.encoded_groups import wide_views
        from lattice_mt._sklearn.lattice_preprocessing.adaptive_features import _balanced_indices

        for d in (501, 677, 1209, 3989, 4501):
            x = np.arange(d)[None, :]
            mask = x[0] % 3 == 0
            core = np.arange(min(64, (4000 - d) // 7 if d <= 4000 else 64))
            ids = list(_balanced_indices(d, 500, 8, core))
            picks = list(wide_views((x, x + 1, mask), ids, stride=4))
            self.assertEqual(len(picks), 8)
            for pick, chosen in zip(picks, ids):
                train, test, cat = pick.grid.arrays
                np.testing.assert_array_equal(train + 1, test)
                np.testing.assert_array_equal(cat, train[0] % 3 == 0)
                raw = train[0, (pick.ids[:, None] + [1, 2, 4]) % train.shape[1]]
                np.testing.assert_array_equal(raw[:, 0], chosen)
                np.testing.assert_array_equal(np.unique(raw), np.sort(chosen))

    def test_invalid_positions_are_rejected(self):
        x = np.ones((8, 7))
        grid = Grid((x, x, np.ones(7, bool)))
        for ids in ([], [-1], [7], [[0, 1]]):
            with self.assertRaises(ValueError):
                Pick(grid, ids)

    def test_short_narrow_inputs_keep_adaptive_layouts(self):
        x = self.rng.normal(size=(100, 32))
        y = x[:, [1, 2]]
        a, name = self.views(x, x[:6], y, [False, False])
        b, old = self.views(x, x[:6], y, [False, False], shared=False)
        self.assertEqual(name, old)
        self.assertEqual(len(a), 8)
        for left, right in zip(a, b):
            self.assertNotIsInstance(left, Pick)
            for array, reference in zip(left, right):
                np.testing.assert_array_equal(array, reference)

    def test_rotation_keeps_raw_neighbours_and_signs(self):
        x = self.rng.normal(size=(4100, 23))
        y = (x[:, [1, 2]] > 0).astype(int)
        picks, _ = self.views(x, x[:7], y, [True, True])
        refs, _ = self.views(x, x[:7], y, [True, True], shared=False)
        self.assertEqual(len(picks), 8)
        self.assertTrue(all(isinstance(p, Pick) for p in picks))
        self.assertEqual(len({id(p.grid) for p in picks}), 4)
        for i, p in enumerate(picks):
            if p.identity:
                for a, b in zip(p.grid.arrays, refs[i]):
                    np.testing.assert_array_equal(a, b)
            triple = (p.ids[:, None] + [1, 2, 4]) % len(p.ids)
            expected = p.ids[(np.arange(len(p.ids))[:, None] + [1, 2, 4]) % len(p.ids)]
            np.testing.assert_array_equal(triple, expected)

    def test_budget_counts_even_the_final_halo(self):
        from lattice_mt._sklearn.encoded_groups import oversized

        ids = [np.array([0, 1]), np.array([1, 2]), np.array([3, 4]), np.array([3, 5])]
        self.assertFalse(oversized(6, ids, 2, 12))
        self.assertTrue(oversized(6, ids, 2, 11))
        self.assertFalse(oversized(6, ids, 4, 24))
        self.assertTrue(oversized(6, ids, 4, 23))

    @unittest.skipUnless(os.getenv("LATTICE_MT_TEST_CHECKPOINT"), "Requires checkpoint")
    def test_wide_ranking_uses_fitted_class_ids(self):
        x = self.rng.normal(size=(40, 501))
        y = np.array(["a", "b"] * 20, dtype=object)
        y[0] = np.nan
        model = LatticeMT(
            target_types="classification", ensemble_members=1, device="cpu",
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x, y)
        result = model.predict_multi_target(x[:2])
        classes = result.target_matrices[0].classes
        self.assertEqual(classes[:2], ("a", "b"))
        self.assertTrue(np.isnan(classes[2]))
        ref = model.fit(x, model._support_.Y_support_).predict_multi_target(x[:2])
        np.testing.assert_array_equal(result.target_matrices[0].values, ref.target_matrices[0].values)

    def test_narrow_mixed_stays_selected(self):
        x = self.rng.normal(size=(120, 26))
        y = np.column_stack([x[:, 1], x[:, 2] < 0])
        self.assertEqual(self.views(x, x[:5], y, [False, True]), ([], None))


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("LATTICE_MT_TEST_CHECKPOINT"),
    "Needs CUDA and LATTICE_MT_TEST_CHECKPOINT",
)
class SharedPredictionTests(unittest.TestCase):
    def test_group_override_and_default_on_the_same_fit(self):
        x = np.random.default_rng(461).normal(size=(180, 18))
        m = LatticeMT(
            target_types="regression", model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
            device="cuda:0",
        ).fit(x[:160], x[:160, :2])
        q = x[160:]
        original = m.predict_multi_target(q, group_size=4)
        m.set_params(preprocessing="shared")
        other = m.predict_multi_target(q, group_size=4)
        self.assertEqual(original.metadata["preprocessing"], "shared")
        self.assertTrue(original.metadata["mixed_precision_requested"])
        self.assertFalse(original.metadata["mixed_precision"])
        self.assertTrue(m.predict_multi_target(q).metadata["mixed_precision"])
        self.assertEqual(original.metadata, other.metadata)
        np.testing.assert_array_equal(original.prediction, other.prediction)
        self.assertEqual(m.predict_multi_target(q).metadata["column_reuse"], "none")
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            m.set_params(preprocessing="invalid").predict(q)

    def test_member_schedule_and_target_coverage(self):
        from lattice_mt._sklearn import multi_output

        rng = np.random.default_rng(323)
        x = rng.normal(size=(53, 13))
        model = LatticeMT(
            target_types="regression", device="cuda:0", group_size=2,
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x[:48], x[:48, :9])
        run = multi_output.predict_members

        def checked(stream, **kwargs):
            def jobs():
                for member, groups in stream:
                    seen.append(member)
                    self.assertEqual(sorted(t for g in groups for t in g.order), list(range(9)))
                    self.assertLessEqual(max(len(g.order) for g in groups), cap if cap != "all" else 9)
                    yield member, groups
            yield from run(jobs(), **kwargs)

        with patch.object(multi_output, "predict_members", checked):
            for count, cap in ((1, 1), (3, 2), (5, 4), (8, 8), (9, "all")):
                seen = []
                model.set_params(ensemble_members=count)
                result = model.predict_multi_target(x[48:], group_size=cap, query_chunk_size=3)
                self.assertEqual(seen, list(range(count)))
                self.assertEqual(result.metadata["group"], f"g{cap}")
                self.assertEqual(result.metadata["inference_ensemble_size"], count)
                self.assertEqual(result.prediction.shape, (5, 9))
                self.assertEqual(len(result.quantiles), 9)
                self.assertTrue(np.isfinite(result.prediction).all())
                self.assertIsNone(model._support_.model_._cache)
        self.assertEqual(model.predict_multi_target(x[48:]).metadata["group"], "g2")
        with self.assertRaisesRegex(ValueError, "ensemble_members"):
            model.set_params(ensemble_members=0).predict(x[48:])

    def test_within_batch_target_reuse(self):
        x = np.random.default_rng(8123).normal(size=(80, 12))
        model = LatticeMT(
            target_types="regression", group_size=2, ensemble_members=1, device="cuda:0",
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x[:72], x[:72, :4])
        embed = model._support_.model_.col_embedder
        with patch.object(embed, "forward_with_cache", wraps=embed.forward_with_cache) as call:
            result = model.predict_multi_target(x[72:])
            self.assertEqual(result.metadata["column_reuse"], "targets")
            self.assertEqual([c.args[0].shape[0] for c in call.call_args_list], [1, 1])
        self.assertEqual(model.predict_multi_target(x[72:], group_size=4).metadata["column_reuse"], "none")

    def test_rotated_layout_survives_grid_oom(self):
        x = np.random.default_rng(332).normal(size=(4102, 7))
        model = LatticeMT(
            target_types="regression", ensemble_members=3, group_size=2, device="cuda:0",
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"],
        ).fit(x[:4097], x[:4097, :2])
        ref = model.predict_multi_target(x[4097:])
        with patch.object(Grid, "MAX_BYTES", 0), self.assertWarnsRegex(RuntimeWarning, "restarting"):
            actual = model.predict_multi_target(x[4097:], query_chunk_size=3)
        self.assertEqual(ref.metadata["third"], actual.metadata["third"])
        self.assertEqual(actual.metadata["column_reuse"], "none")
        np.testing.assert_allclose(actual.prediction, ref.prediction, atol=1e-4, rtol=1e-4)

    def test_predict_and_retry_from_scratch(self):
        rng = np.random.default_rng(451)
        x = rng.normal(size=(101, 550))
        x[:, 0] = np.arange(len(x)) % 24
        y = np.column_stack([x[:, 22], x[:, 15] > 0])
        model = LatticeMT(
            target_types=["regression", "classification"], group_size=8,
            model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"], device="cuda:0",
            preprocessing="shared", mixed_precision=False, categorical_indices=[0],
        ).fit(x[:86], y[:86])
        q = x[86:]

        def compare(a, b, atol):
            for x1, x2 in zip(a.target_matrices, b.target_matrices):
                np.testing.assert_allclose(x1.values, x2.values, atol=atol, rtol=0)

        a = model.predict_multi_target(q, query_chunk_size=6)
        self.assertEqual(a.metadata["preprocessing"], "shared")
        self.assertEqual(a.metadata["column_reuse"], "members")
        self.assertEqual(a.metadata["effective_query_chunk_sizes"], [3, 6])
        self.assertFalse(a.metadata["mixed_precision"])
        self.assertIsNone(model._support_.model_._cache)
        b = model.predict_multi_target(q, query_chunk_size=11)
        compare(a, b, 1e-4)
        with patch.object(Grid, "MAX_BYTES", 0), self.assertWarnsRegex(RuntimeWarning, "budget"):
            with patch.object(Grid, "encode", side_effect=AssertionError("Unexpected grid allocation")):
                planned = model.predict_multi_target(q, query_chunk_size=6)
        self.assertEqual(planned.metadata["preprocessing"], "shared")
        self.assertEqual(planned.metadata["column_reuse"], "none")
        self.assertEqual(planned.metadata["third"], a.metadata["third"])
        compare(a, planned, 1e-4)
        np.testing.assert_array_equal(a.prediction[:, 1], planned.prediction[:, 1])
        for name, values in a.quantiles.items():
            np.testing.assert_allclose(values, planned.quantiles[name], atol=1e-4, rtol=1e-4)
        with patch.object(Grid, "encode", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertWarnsRegex(RuntimeWarning, "restarting"):
                retried = model.predict_multi_target(q, query_chunk_size=6)
        compare(planned, retried, 0)
        self.assertEqual(retried.metadata["preprocessing"], "shared")
        compare(a, model.predict_multi_target(q, query_chunk_size=6), 0)
        model.set_params(preprocessing="adaptive")
        self.assertEqual(model.predict_multi_target(q).metadata["preprocessing"], "adaptive")


if __name__ == "__main__":
    unittest.main()
