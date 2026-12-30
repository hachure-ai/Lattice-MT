"""Compare preprocessing on four public datasets on one CUDA GPU.

Install the checkout with pip install -e . and set LATTICE_MT_TEST_CHECKPOINT.
Run python benchmarks/preprocessing.py --download to fetch the pinned files.
Subsequent runs can use the local cache without network access.
"""

import argparse
import bz2
import gc
import hashlib
import io
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from lattice_mt import LatticeMT


CASES = ("bike", "mfeat", "tos", "wine")
MODES = ("selected", "adaptive", "shared")
SOURCES = {
    "bike.zip": (
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
        279992, "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
    ),
    "wine.zip": (
        "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        91353, "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4",
    ),
    "mfeat.zip": (
        "https://archive.ics.uci.edu/static/public/72/multiple+features.zip",
        5498711, "898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd",
    ),
    "tos-train.bz2": (
        "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel/unfair_tos_lexglue_tfidf_train.svm.bz2",
        1630282, "c5bfe1a6376d5eccc57a055fa3aeec0a4edaaed8edc81a1facfd92d7c9785124",
    ),
    "tos-test.bz2": (
        "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel/unfair_tos_lexglue_tfidf_test.svm.bz2",
        321822, "415f81dc02c4376d87d0eeab7169ea0d8ef2ad812fa4406fba1a817afe51b761",
    ),
}


def read(name, cache, download):
    url, size, digest = SOURCES[name]
    path = cache / name
    if path.is_file():
        raw = path.read_bytes()
    elif download:
        with urlopen(url, timeout=90) as response:
            raw = response.read(size + 1)
    else:
        raise FileNotFoundError(f"Use --download to fetch {name}")
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected contents of {name}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def terms(raw):
    # Blank label fields represent all-zero labels. Feature IDs start at 1.
    lines = bz2.decompress(raw).decode("ascii").splitlines()
    x = np.zeros((len(lines), 6290), np.float32)
    y = np.zeros((len(lines), 8), np.int64)
    for i, line in enumerate(lines):
        fields = line.split()
        if fields and ":" not in fields[0]:
            y[i, list(map(int, fields.pop(0).split(",")))] = 1
        for field in fields:
            index, value = field.split(":")
            x[i, int(index) - 1] = float(value)
    return x, y


def data(case, cache, download):
    def fetch(name):
        return read(name, cache, download)

    if case == "tos":
        x, y = terms(fetch("tos-train.bz2"))
        q, truth = terms(fetch("tos-test.bz2"))
        idx = np.random.default_rng(42).choice(len(x), 2048, replace=False)
        x, y = x[idx], y[idx]
        kinds = ["classification"] * 8
    else:
        with ZipFile(io.BytesIO(fetch(case + ".zip"))) as z:
            if case == "bike":
                # Chronological. Exclude ID, date and the sum of the two rental counts.
                x = np.loadtxt(z.open("hour.csv"), delimiter=",", skiprows=1, usecols=range(2, 16))
                x, y = x[:, :-2], x[:, -2:]
                train, test = slice(0, 5000), slice(5000, 6000)
                kinds = ["regression"] * 2
            elif case == "mfeat":
                # UCI Multiple Features contains 200 samples per digit in label order.
                blocks = ("fac", "fou", "kar", "mor", "pix", "zer")
                x = np.column_stack([np.loadtxt(z.open("mfeat-" + b)) for b in blocks])
                y = np.repeat(np.arange(10), 200)[:, None]
                train, test = train_test_split(np.arange(len(x)), test_size=0.2, stratify=y[:, 0], random_state=42)
                kinds = ["classification"]
            else:
                # Joint task: regress the quality rating and classify wine color.
                tables = [np.loadtxt(z.open(f"winequality-{c}.csv"), delimiter=";", skiprows=1)
                          for c in ("red", "white")]
                a = np.vstack(tables)
                x = a[:, :-1]
                y = np.column_stack([a[:, -1], np.repeat([0, 1], list(map(len, tables)))])
                groups = np.unique(x, axis=0, return_inverse=True)[1].ravel()
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
                train, test = next(splitter.split(x, groups=groups))
                kinds = ["regression", "classification"]
        x, y, q, truth = x[train], y[train], x[test], y[test]
    seen = {row.tobytes() for row in x}
    keep = np.array([row.tobytes() not in seen for row in q])
    return x, y, q[keep], truth[keep], kinds


def scores(truth, kinds, values):
    metrics, auc = {}, []
    for j, (kind, v) in enumerate(zip(kinds, values, strict=True)):
        labels = truth[:, j]
        if kind == "regression":
            metrics[f"rmse{j+1}"] = float(np.sqrt(np.mean((v - labels) ** 2)))
        else:
            np.testing.assert_allclose(v.sum(axis=1), 1, atol=2e-5)
            if v.shape[1] == 2:
                auc.append(roc_auc_score(labels, v[:, 1]))
            else:
                metrics["log_loss"] = float(log_loss(labels, v, labels=np.arange(v.shape[1])))
    if auc:
        metrics["auc"] = float(np.mean(auc))
    if not np.isfinite(list(metrics.values())).all():
        raise ValueError("Non-finite metric")
    return metrics


def measure(inputs, mode, args):
    x, y, q, truth, kinds = inputs
    # Hold precision fixed to isolate the effect of feature preprocessing.
    options = {} if mode == "shared" else {"preprocessing": mode}
    if args.members != 8:
        options["ensemble_members"] = args.members
    if args.group_size != "8":
        options["group_size"] = "all" if args.group_size == "all" else int(args.group_size)
    model = LatticeMT(target_types=kinds, device="cuda:0",
                      model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"], mixed_precision=False, **options)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model.fit(x, y)
    torch.cuda.synchronize()
    middle = perf_counter()
    result = model.predict_multi_target(q)
    torch.cuda.synchronize()
    end = perf_counter()
    peak = torch.cuda.max_memory_allocated() / 2**20
    meta = result.metadata
    if meta["mixed_precision"] or meta["group"] != "g" + args.group_size:
        raise RuntimeError(f"Unexpected precision or grouping: {meta}")
    if meta["inference_ensemble_size"] != args.members:
        raise RuntimeError("Unexpected ensemble size")
    values = []
    for j, kind in enumerate(kinds):
        if kind == "regression":
            values.append(result.prediction[:, j].astype(float))
        else:
            matrix = result.target_matrices[j]
            np.testing.assert_array_equal(matrix.classes, np.arange(matrix.values.shape[1]))
            values.append(matrix.values)
    return dict(mode=mode, effective=meta["preprocessing"], reuse=meta.get("column_reuse", "none"),
                fit_ms=1000 * (middle - start), predict_ms=1000 * (end - middle),
                ms=1000 * (end - start), peak_mib=peak, scores=scores(truth, kinds, values)), values


def run(case, args):
    inputs = data(case, args.cache, args.download)
    x, y, q, truth, kinds = inputs
    print(case, x.shape, q.shape, kinds, flush=True)
    trials = {mode: [] for mode in MODES}
    for mode in MODES:
        measure(inputs, mode, args)
    for i in range(3):
        for mode in MODES[i:] + MODES[:i]:
            row, values = measure(inputs, mode, args)
            trials[mode].append(row)
            if args.output:
                np.savez(args.output / f"{case}-{mode}-{i}.npz", *values, truth=truth)
    for mode, rows in trials.items():
        effective = {r["effective"] for r in rows}
        reuse = {r["reuse"] for r in rows}
        if len(effective) != 1 or len(reuse) != 1:
            raise RuntimeError("Inconsistent execution path across runs")
        metrics = {k: median(r["scores"][k] for r in rows) for k in rows[0]["scores"]}
        print(case, mode, rows[0]["effective"], rows[0]["reuse"],
              f'{median(r["ms"] for r in rows):.2f} ms', f'{max(r["peak_mib"] for r in rows):.1f} MiB',
              " ".join(f"{k}={v:.6f}" for k, v in metrics.items()), flush=True)
    if args.output:
        record = dict(case=case, train=len(x), test=len(q), width=x.shape[1], kinds=kinds,
                      members=args.members, group=args.group_size, trials=trials)
        (args.output / f"{case}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing public files and check SHA-256")
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "lattice-mt-public")
    parser.add_argument("--output", type=Path, help="Save timings and per-target predictions for rescoring")
    parser.add_argument("--case", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--members", type=int, default=8)
    parser.add_argument("--group-size", choices=["1", "2", "4", "8", "all"], default="8")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not os.getenv("LATTICE_MT_TEST_CHECKPOINT"):
        parser.error("Set LATTICE_MT_TEST_CHECKPOINT and run on a CUDA device")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(0), torch.__version__, "FP32", args.members, args.group_size)
    print("case requested effective reuse median_fit+predict peak_allocated metrics")
    for case in args.case:
        run(case, args)


if __name__ == "__main__":
    main()
