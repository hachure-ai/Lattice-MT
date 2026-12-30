"""Reproduce CUDA timings and prediction changes from the repository root.

Use the same GPU, dependencies and checkpoint for both source trees (bash):
    export LATTICE_MT_TEST_CHECKPOINT=/path/to/lattice-mt.pt
    export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
    git worktree add --detach ../lattice-base 23c435797cf8b9614943dafae5182ae26f342a3e
    PYTHONPATH=../lattice-base/src python benchmarks/inference.py upstream
    PYTHONPATH=src python benchmarks/inference.py fp32
    PYTHONPATH=src python benchmarks/inference.py default
    PYTHONPATH=src python benchmarks/inference.py mixed
    PYTHONPATH=src python benchmarks/inference.py sensitivity

Append --case digits to time one workload. Divide upstream median fit+predict
time by the corresponding CUDA median with the original recipe to obtain each speedup.
"""

import argparse
import gc
import os
import statistics
import time

import numpy as np
import torch

from lattice_mt import LatticeMT


# Fixed seeds keep the generated inputs independent of case order.
# Values are support rows, query rows, features, targets, task and seed.
SYNTHETIC = {
    "regression-8": (1536, 256, 64, 8, "regression", 2721),
    "wide-mixed": (1152, 64, 480, 8, "mixed", 2722),
    "wide-classification": (4608, 768, 240, 16, "classification", 2727),
    "mixed-4": (4608, 768, 8, 4, "mixed", 2728),
    "regression-16": (4096, 1024, 12, 16, "regression", 2729),
}
CASES = ("linnerud", "diabetes", "digits", "wine", *SYNTHETIC)
SPLIT_SEED = 2713


def public_data(name):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split

    x, y = getattr(datasets, "load_" + name)(return_X_y=True)
    labels = y if name in ("digits", "wine") else None
    if name == "wine":
        y = np.column_stack([y, x[:, 0]])  # class and alcohol
        x = x[:, 1:]
        types = ["classification", "regression"]
    elif name == "digits":
        y = y[:, None]
        types = ["classification"]
    else:
        y = y.reshape(len(x), -1)
        types = ["regression"] * y.shape[1]
    train, query = train_test_split(np.arange(len(x)), test_size=0.25,
                                    random_state=SPLIT_SEED, stratify=labels)
    return x[train], x[query], y[train], types


def data(name):
    if name not in SYNTHETIC:
        return public_data(name)
    n, q, f, t, kind, seed = SYNTHETIC[name]
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n + q, f))
    y = rng.normal(size=(n, t))
    types = ["regression"] * t
    for j in range(t):
        if kind == "classification" or (kind == "mixed" and j % 2 == 0):
            types[j] = "classification"
            y[:, j] = rng.integers(0, 2 + j % 4, size=n) * 5 - 7
    return x[:n], x[n:], y, types


def estimator(types, **options):
    # Hold preprocessing fixed for the CUDA-only comparison with older releases.
    if "preprocessing" in LatticeMT(target_types=types).get_params():
        options["preprocessing"] = "selected"
    return LatticeMT(
        target_types=types, device="cuda:0",
        model_path=os.environ["LATTICE_MT_TEST_CHECKPOINT"], **options,
    )


def measure(inputs, mode, method):
    x, query, y, types = inputs
    options = {"mixed_precision": mode == "mixed"} if mode in ("fp32", "mixed") else {}
    model = estimator(types, **options)
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model.fit(x, y)
    torch.cuda.synchronize()
    result = getattr(model, method)(query)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    points = result if method == "predict" else result.prediction
    if points.shape != (len(query), len(types)) or not np.isfinite(points).all():
        raise ValueError("Invalid predictions")
    return elapsed * 1000


def sensitivity():
    """Compare accelerated FP32 and optional mixed precision on identical inputs."""
    x, query, y, types = data("wide-classification")
    model = estimator(types).fit(x, y)
    fp32 = model.predict_multi_target(query)
    mixed = model.set_params(mixed_precision=True).predict_multi_target(query)
    if fp32.metadata["mixed_precision"] or not mixed.metadata["mixed_precision"]:
        raise RuntimeError("Expected FP32 by default and mixed precision when enabled")
    changed = fp32.prediction != mixed.prediction
    close = 0
    max_delta = 0.0
    for j, (a, b) in enumerate(zip(fp32.target_matrices, mixed.target_matrices, strict=True)):
        np.testing.assert_array_equal(a.classes, b.classes)
        top = np.sort(a.values, axis=1)[:, -2:]
        close += np.count_nonzero(changed[:, j] & (top[:, 1] - top[:, 0] <= 0.005))
        max_delta = max(max_delta, float(np.abs(a.values - b.values).max()))
    print(f"Changed labels {changed.sum()}/{changed.size}, FP32 margin <= 0.005 among changes {close}")
    print(f"Maximum absolute probability change {max_delta:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("upstream", "fp32", "default", "mixed", "sensitivity"))
    parser.add_argument("--case", choices=CASES, help="Time just this workload")
    args = parser.parse_args()
    if not os.environ.get("LATTICE_MT_TEST_CHECKPOINT") or not torch.cuda.is_available():
        parser.error("Set LATTICE_MT_TEST_CHECKPOINT and select a CUDA device")
    patched = "mixed_precision" in LatticeMT(target_types=["regression"]).get_params()
    if patched != (args.mode != "upstream"):
        parser.error("Check PYTHONPATH against the selected mode")
    torch.set_num_threads(2)
    if args.mode == "sensitivity":
        if args.case:
            parser.error("sensitivity always uses wide-classification")
        return sensitivity()
    print("mode,workload,method,median_fit_predict_ms")
    names = (args.case,) if args.case else CASES
    for name in names:
        inputs = data(name)
        for method in ("predict", "predict_multi_target"):
            measure(inputs, args.mode, method)
            runs = [measure(inputs, args.mode, method) for _ in range(3)]
            print(f"{args.mode},{name},{method},{statistics.median(runs):.2f}", flush=True)


if __name__ == "__main__":
    main()
