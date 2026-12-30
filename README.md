<p align="center">
  <a href="https://huggingface.co/hachure-ai/Lattice-MT">
    <img src="https://raw.githubusercontent.com/hachure-ai/Lattice-MT/main/docs/lattice-mt-banner.svg" width="100%" alt="Lattice-MT — Joint multi-target prediction">
  </a>
</p>

<p align="center">
  <strong>From Tabular Foundation Models to General-Purpose Predictive Systems</strong><br>
  Nanjing University &amp; Lattice Team
</p>

<p align="center">
  <a href="https://colab.research.google.com/github/hachure-ai/Lattice-MT/blob/main/examples/quickstart.ipynb"><img src="https://img.shields.io/badge/Try_in_Colab-374151?logo=googlecolab&amp;logoColor=F9AB00" alt="Try in Colab"></a>
</p>

<p align="center">
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp; · &nbsp;
  <a href="https://huggingface.co/hachure-ai/Lattice-MT">Hugging Face</a> &nbsp; · &nbsp;
  <a href="https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-mt">ModelScope</a> &nbsp; · &nbsp;
  <a href="#api">API</a> &nbsp; · &nbsp;
  <a href="#target-groups">Target groups</a> &nbsp; · &nbsp;
  <a href="#examples">Examples</a> &nbsp; · &nbsp;
  <a href="https://arxiv.org/abs/2612.02229">Paper</a> &nbsp; · &nbsp;
  <a href="#citation">Cite</a>
</p>

**Lattice-MT** predicts several columns from the same feature table. You can mix classification and regression targets in one call. Each group of targets shares computation, and the pretrained weights stay fixed.

For example, given 32 labeled rows, predict both a level and an amount for eight new rows.

| Target | Task | Prediction per row | Additional output |
| --- | --- | --- | --- |
| `level` | Classification | `high` or `low` | Probability of each class |
| `amount` | Regression | A numeric estimate | Quantiles on the original scale |

For one target, see [Lattice](https://github.com/hachure-ai/Lattice) and its [interactive demo](https://huggingface.co/spaces/hachure-ai/lattice-tabular-prediction).

## Quick start

### Requirements

Use **Python 3.11+** and **PyTorch 2.7+**. Install the PyTorch build for your CPU or CUDA device first.

### Installation

```bash
python -m pip install hachure-lattice-mt
```

The Python import remains `from lattice_mt import LatticeMT`. If you installed
the former `lattice-mt` distribution from source, uninstall it before switching
to `hachure-lattice-mt` because both provide the same module.

To install from source instead, run the following commands.

```bash
git clone https://github.com/hachure-ai/Lattice-MT.git
cd Lattice-MT
python -m pip install .
```

### Predict two targets in one call

The first 32 rows supply the context. The remaining eight contain only the features needed for prediction.

```python
import numpy as np
from lattice_mt import LatticeMT

rng = np.random.default_rng(7)
X = rng.normal(size=(40, 5))
X_context, X_query = X[:32], X[32:]

y_context = np.empty((len(X_context), 2), dtype=object)
y_context[:, 0] = np.where(X_context[:, 0] > 0, "high", "low")
y_context[:, 1] = X_context[:, 1] - X_context[:, 2]

model = LatticeMT(
    target_types=["classification", "regression"],
    target_names=["level", "amount"],
    group_size=2,
).fit(X_context, y_context)

result = model.predict_multi_target(X_query)

print(result.prediction.shape)          # (8, 2)
print(result.prediction[:3])            # level and amount for the first three rows
print(result.target_matrices[0].classes)
print(result.target_matrices[0].values[:3])
print(result.quantiles["amount"].shape)
```

The first `fit` downloads and caches the [checkpoint](#checkpoint) from Hugging Face by default.
For a restricted Hugging Face mirror, sign in with `hf auth login` or set `HF_TOKEN` with read access.

## Input and output contract

Match the feature columns and their order across `fit` and prediction. For NumPy arrays, mark categorical features with `categorical_indices`. For mixed targets, use a pandas DataFrame or a NumPy object array. List `target_types` in target order, or pass a single string when every target has the same type.

Use `model.predict(X_query)` for just the prediction matrix. Use `predict_multi_target` to inspect the full result.

| Field in the example | Shape | Contents |
| --- | --- | --- |
| `result.prediction` | `(8, 2)` | Labels and point predictions in the original target order |
| `result.target_matrices[0].classes` | Two labels | Class order for the probability columns |
| `result.target_matrices[0].values` | `(8, 2)` | Probabilities for each level |
| `result.target_matrices[1].values` | `(8, 1)` | Point estimates for each amount |
| `result.quantiles["amount"]` | `(8, n_quantiles)` | Quantiles on the original scale |

Record `result.metadata` to reproduce a run. It includes the selected recipe,
ensemble size (`inference_ensemble_size`), checkpoint SHA-256 and the following settings for this call.

| Field | Meaning |
| --- | --- |
| `preprocessing` | Effective recipe, `"selected"`, `"adaptive"` or `"shared"` |
| `column_reuse` | For `"shared"`, reuse across members (`"members"`), target groups (`"targets"`) or neither (`"none"`) |
| `mixed_precision_requested` | Value of the estimator's `mixed_precision` option |
| `mixed_precision` | Whether the model actually used selective FP16 |
| `row_attention_precision` | Dtype used for row attention, `"float32"` or `"float16"` |
| `query_chunk_size` | Requested row limit, or `None` for automatic sizing |
| `effective_query_chunk_sizes` | Sorted distinct row counts of completed query chunks, including any smaller final chunks |

## API

### `LatticeMT(...)`

| Argument | Default | Description |
| --- | --- | --- |
| `target_types` | required | `"classification"`, `"regression"`, or one entry per target |
| `target_names` | `None` | Names used to key `result.quantiles`; defaults to `target_0`, `target_1`, ... |
| `group_size` | `8` | Targets predicted together: `1`, `2`, `4`, `8` or `"all"` |
| `categorical_indices` | `None` | Categorical feature columns for NumPy input |
| `device` | `None` | `"cpu"`, `"cuda:0"`, or CUDA when available and CPU otherwise |
| `ensemble_members` | `8` | Positive integer. Each member covers all targets. |
| `preprocessing` | `"shared"` | Support-fitted views with CUDA reuse where possible. Use `"adaptive"` for independent views or `"selected"` for the original recipe. |
| `mixed_precision` | `True` | Eligible CUDA batches with `group_size=8` use selective FP16. Set to `False` for FP32. |
| `model_path` | `None` | Local checkpoint; skips the Hub download |
| `repo_id`, `revision` | `None` | Hub mirror and pinned commit; set both together |

### Methods

| Method | Returns |
| --- | --- |
| `fit(X, y)` | `self`, with the labeled context prepared and the checkpoint loaded |
| `predict(X, *, group_size=None, query_chunk_size=None)` | `(n_query, n_targets)` matrix of labels and point predictions |
| `predict_multi_target(X, *, group_size=None, query_chunk_size=None)` | `MultiTargetPrediction` with `prediction`, `target_matrices`, `quantiles` and `metadata` |

`group_size` can be overridden per prediction, for example
`model.predict(X_query, group_size=4)`, without fitting again.

By default, both methods process all query rows together when the existing
batch limits permit. To cap the number of query rows per chunk for one call,
pass a positive integer, e.g. `model.predict(X_query, query_chunk_size=256)`.

### Automatic CUDA acceleration

```python
model = LatticeMT(
    target_types=["classification", "regression"], device="cuda"
)
model.fit(X_context, y_context)
points = model.predict(X_query)
result = model.predict_multi_target(X_query)  # includes all regression quantiles
```

On CUDA with `group_size=8`, LatticeMT loads the verified checkpoint into a fresh
network and skips redundant random initialization. This consumes fewer
random numbers from PyTorch's default generator. Compatible target
groups share a batch, identical feature views share the first column pass,
and the final support layer computes only the keys and values needed by the
query. All requested ensemble members are retained.

New estimators use selective FP16 by default on eligible CUDA inputs with
`group_size=8`. To force FP32, pass `mixed_precision=False` at construction
or call `model.set_params(mixed_precision=False)` before prediction.
CPU and other group sizes use FP32. Saved estimators retain their original
setting. Eligible batches use FP16 for cross-row attention and its K/V cache,
local feed-forward layers and, for wide classification inputs (at least
4,096 training rows and 128 transformed features), row attention.
Weights, normalization, output heads and the public output dtypes stay
unchanged. Probabilities, labels, regression values and quantiles can change.
Changing the query chunk size can also affect rounding and flip near-tied
labels, especially in FP16. Check the effective precision in `result.metadata`.

When enabled, eligibility depends on training data only. Inference stays in FP32 below 128
training rows. With classification targets, the minimum is 2,048 rows,
or 4,096 if any target is binary. Both classes of every binary target
must have at least 128 training examples. A single protected target keeps
the entire joint prediction in FP32.

`predict` evaluates the mean of the regression head directly. Use
`predict_multi_target` for the full quantiles and the point predictions
derived from them. Floating-point rounding can change either method's
results slightly, including labels when class probabilities are nearly tied.

Within one prediction, fixed feature views can reuse the first column
output across batches, even when each batch holds just one target group.
The optional buffer is limited to 16 GiB and half the estimated space
including this batch's embeddings. It also leaves at least a quarter of the
currently available space for other work. This is not a limit on total memory.
If the buffer does not fit, inference continues without it. Row attention,
target interactions and subsequent layers still run separately for each
group. No features are cached between predictions. For groups with
all targets present and no padded features, row and target attention skip
the empty padding mask.

Larger batches or retaining the column output may use more
memory or be slower. With more than 4,096 support rows, each member
keeps its original batches to limit the extra memory used by the K/V cache.
The other optimizations, chunk limits and smaller-batch retries still apply.
The group size at fit controls loading. The group size at prediction controls
inference. Other target caps can also batch shared views on CUDA in FP32.

Use a separate fitted estimator for each concurrent prediction. Overlapping
access to one model's cache raises `RuntimeError`. CUDA inference temporarily
disables TF32 matrix multiplication for the process and restores the previous
setting when the last active batch finishes. Other CUDA work in the same
process can observe this temporary setting.

See the [CUDA benchmark](benchmarks/inference.py) for timing and prediction sensitivity checks with the original recipe.

### Feature preprocessing and ensemble size

New estimators default to `preprocessing="shared"`, `ensemble_members=8`
and `group_size=8`. **This changes predictions and can increase peak memory.**
Use `preprocessing="selected", mixed_precision=False` with eight members
to reproduce the original FP32 recipe. Older saved estimators without this option keep that recipe.

```python
model = LatticeMT(target_types="regression", ensemble_members=5, group_size=2)
model.fit(X_train, y_train)
result = model.predict_multi_target(X_query)
model.set_params(ensemble_members=8, preprocessing="selected", mixed_precision=False)
original = model.predict_multi_target(X_query)
```

The feature views depend on support data. Target grouping and ensemble
size are independent. Each member covers all targets once per prediction.

- **Wide tables** exceed the encoded column limit (1,000 for target caps
  1 and 2, otherwise 500). Members select up to the limit, retaining up
  to 64 informative numeric columns in common and favoring less-used
  columns for the remaining slots. On CUDA, blocks of up to four members
  share one encoding. Each member reads only its own selected groups.
- **Narrow tables** use shuffled columns and sign changes on continuous
  features. Classification also uses robust scaling and an inverse
  hyperbolic sine transform for a subset of views. Above 4,096 support
  rows, eligible CUDA inputs use pairs of cyclic orders per layout.
  Singletons use independent views. Narrow mixed tasks keep the original
  recipe.
- **Smooth numeric regression** can alternate between the original signal
  and its second derivative in place of the above rules.

Sharing ends after the first column pass. Use `preprocessing="adaptive"`
to encode views independently. CPU and unsupported models also use that
path for the new transformations. When a CUDA grid exceeds its budget or
runs out of memory, the estimator recomputes the same feature groups one
member at a time. The layout stays fixed, though rounding may vary with
batch size. In this case `preprocessing` remains `"shared"` and
`column_reuse` is `"none"`. The value `"targets"` includes reuse within
a batch and across batches. Changing layouts can affect scores.
Check `result.metadata` for the effective settings and validate on your data.

### Reproduce the public comparison

Install the checkout with `python -m pip install -e .`, set
`LATTICE_MT_TEST_CHECKPOINT` to the [checkpoint](#checkpoint) path and
run the [benchmark](benchmarks/preprocessing.py) on CUDA. The first run
downloads five public files, checks their SHA-256 hashes and caches them.
Later runs can omit `--download`.

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
python benchmarks/preprocessing.py --download
```

Each case uses the same split and explicit FP32 across modes. After one warm-up per mode,
the script rotates their order over three trials. Times include a fresh
fit and one complete prediction. Scores and times are medians. Memory
is the largest peak allocation. Exact input matches in the support set
are removed from the test set. These are example splits, not leaderboard
scores.

| Source | Task and split | Metric |
| --- | --- | --- |
| [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | First 5,000 hourly records, then 1,000. Exclude ID, date and total rentals. | RMSE for casual and registered users |
| [Multiple Features](https://archive.ics.uci.edu/dataset/72/multiple+features) | All six feature sets, stratified 80/20 split | Multiclass log loss |
| [UNFAIR-ToS](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multilabel.html) | Sample 2,048 rows from the LIBSVM training file, evaluate on the test file | Mean ROC AUC over eight labels |
| [Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) | Combine red and white wines, split identical input groups 80/20 | Quality RMSE and color ROC AUC |

Random splits and sampling use seed 42. Use `--case bike` for one task,
`--members 5 --group-size 2` for another configuration, or `--output DIR`
to save per-run timings, test labels and predictions. Check the effective
mode and reuse columns in the output. The narrow mixed task keeps the
original preprocessing in all three modes.

### `resolve_recipe(group_size)`

Returns the preset selected by `group_size`, including the checkpoint filename,
expected SHA-256 and the grouping seeds used by the ensemble.
The preset does not include estimator overrides.
The preset's `common.precision` describes the FP32 weights. Check
`result.metadata` for the precision used by a particular prediction.

## Target groups

`group_size` caps the number of targets predicted together. The same checkpoint
supports every setting. The grouping and preprocessing recipe change with the cap.

| `group_size` | Targets per group | Effect |
| --- | --- | --- |
| `1` | one | Each target gets its own group and forward pass |
| `2`, `4` | up to the cap | Intermediate sharing between targets |
| `8` (default) | up to eight | Fewer, fuller groups |
| `"all"` | every target | A single group covering all targets |

Each ensemble member covers every target and partitions the
targets into balanced groups up to the cap. Classification probabilities are
aligned to the original class order before averaging, and regression outputs are
averaged on the original target scales, so every output stays aligned with the
target order you passed to `fit`.

### Benchmark results

[Table 8 of the technical report](https://arxiv.org/html/2612.02229v1#S4.SS3) reports the following results with `group_size=2`. These scores use the original recipe. For that configuration set `group_size=2`, `ensemble_members=8` and `preprocessing="selected"`.

| Task | Datasets | Metric | Score |
| --- | ---: | --- | ---: |
| Multi-dimensional classification | 25 | Hamming score ↑ | 83.36% |
| Multi-dimensional classification | 25 | Macro-F1 ↑ | 65.87% |
| Multi-target regression | 18 | aRRMSE ↓ | 0.5004 |

## Checkpoint

[Hugging Face](https://huggingface.co/hachure-ai/Lattice-MT/tree/main) and
[ModelScope](https://modelscope.cn/models/hachure-ai/Lattice/tree/master/v1-mt) host the same
`lattice-mt.pt` checkpoint used in the technical report (18.0M parameters, FP32, 72.08 MB).
`config.json` records its filename and SHA-256. The loader verifies the checkpoint's
SHA-256 before loading.

- To use a local copy, pass `model_path="v1-mt/lattice-mt.pt"` to `LatticeMT`, adjusting the path to match where you saved the file.
- Pass `revision` to pin a Hub commit or tag. Supply both `repo_id` and
  `revision` to use a mirror with the same checkpoint.
- Use `resolve_recipe(group_size)` to inspect the preset and expected checksum.

## Examples

In the [interactive notebook](examples/quickstart.ipynb), predict iris species and petal
width together, inspect one flower and compare two target group sizes on the same test set.

```bash
python examples/01_quickstart.py --checkpoint /path/to/lattice-mt.pt
python examples/02_target_groups.py
```

[`01_quickstart.py`](https://github.com/hachure-ai/Lattice-MT/blob/main/examples/01_quickstart.py) predicts two different target
types from the same table and accepts `--device` and `--group-size`.
[`02_target_groups.py`](https://github.com/hachure-ai/Lattice-MT/blob/main/examples/02_target_groups.py) prints the preset and
checkpoint used by each `group_size`.

## Development

Install the package in editable mode and run the unit tests.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Set `LATTICE_MT_TEST_CHECKPOINT` to an absolute path to `lattice-mt.pt` to
include the real-weight tests. The fast inference test uses CUDA when
available and checks the CPU fallback otherwise.

## Repository layout

```text
src/lattice_mt/    inference package: model, preprocessing, recipes
examples/         runnable examples for quick start and target groups
tests/            unit tests, including an optional real-weight CPU test
docs/             brand assets
```

## Citation

If you use Lattice-MT, cite the Lattice technical report.

[arXiv:2612.02229](https://arxiv.org/abs/2612.02229)

```bibtex
@misc{liu2026lattice,
  title         = {Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems},
  author        = {Si-Yang Liu and Hao-Run Cai and Yi-Chen Zhu and Wei-Xiang Mao
                   and Guo Yu and Zhen Xu and Heng-Zhuang Li and Guannan Lai
                   and Di-Fei Song and Yu-Sheng Li and Zi-Rong Li and Hong-Lin Ren
                   and Jin-Hao Sheng and Shao-De Dong and Zhanli Li and An-Yang Ji
                   and De-Chuan Zhan and Lan-Zhe Guo and Jun-Peng Jiang and Han-Jia Ye},
  year          = {2026},
  eprint        = {2612.02229},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.02229}
}
```

## License and acknowledgements

- The Lattice-MT code is licensed under Apache 2.0. Component licenses and
  attribution are listed in the repository.
  [License](https://github.com/hachure-ai/Lattice-MT/blob/main/LICENSE) · [Third-party notices](https://github.com/hachure-ai/Lattice-MT/blob/main/THIRD_PARTY_NOTICES.md)
- The pretrained checkpoint is distributed under CC BY-NC 4.0.
  [Hugging Face model card](https://huggingface.co/hachure-ai/Lattice-MT)

Questions and bug reports are welcome in
[GitHub Issues](https://github.com/hachure-ai/Lattice-MT/issues).
