# Backend and hardware notes

See [the release review](releases.md) for package versions, release activity and
software license sources. Core support covers CPython 3.12 through 3.14.
Optional backend compatibility varies. In particular scikit-learn 1.8 or later supports
the elastic-net logistic API used here. The upper bounds are compatibility
boundaries, not a promise that all combinations were tested. Use a separate
virtual environment for each materially different backend stack.

| Extra | Use and constraints |
| --- | --- |
| Core installation | Preprocessing including MissForest and MICE, linear models, GP, HDBSCAN, sklearn MLP, BVAR, EVT, Ledoit–Wolf, optimization of portfolios, Monte Carlo, scipy tests and metrics. |
| features | Boruta and UMAP. JIT compilation can make first use slow. Seeded UMAP uses one job and fixes the layout compatibility option. |
| extraction | Featuretools and tsfresh. The tested Woodwork version imports pkg_resources. This extra retains setuptools 77–80 for runtime compatibility. Featuretools, Boruta and hmmlearn have older releases. Recheck compatibility before upgrading their dependencies. |
| trees | LightGBM, CatBoost, XGBoost. CPU by default. The CatBoost GPU option uses Torch for device discovery and needs a compatible NVIDIA build. Native GPU support of other tree libraries is outside this wrapper. |
| gam | pyGAM requires SciPy below 1.17 for this release. Install in the project environment. |
| timeseries, finance | AutoARIMA, LightGBM, STL, Gaussian HMM and PELT (Python 3.12–3.13), and arch GJR-GARCH. Observations must be finite and strictly ordered. |
| causal, survival | DoubleML PLR and lifelines CoxPH. Read the identification and censoring assumptions. |
| optimisation, automl | Optuna and CPU AutoGluon Tabular. GP search also requires Torch. AutoGluon writes a separate predictor directory for each fit. Clean it up when finished. |
| explainability, counterfactual | SHAP and InterpretML, or DiCE. DiCE pulls XGBoost. Its random search resets global RNG state internally. Foldscope restores Python and NumPy RNGs afterward. Avoid simultaneous DiCE calls in threads. KernelSHAP sampling and third-party parallel code may vary between runs. |
| monitoring, validation | River ADWIN and SALib Sobol analysis. |
| deep-learning | CPU or CUDA Torch for LightGCN, continuous TabDDPM and Integrated Gradients. Synthcity 0.2.12 required NumPy below 2 and Torch below 2.3. Its dependency constraints conflict with this project, motivating the limited local diffusion implementation. |
| tabm | Local supervised TabM training with PyTorch. |
| reporting | Matplotlib charts and ReportLab PDF export. |
| foundation, tabdpt, chronos | Lazy tabular and temporal pretrained models. See below. |
| dev | pytest, Ruff, mypy and build. |

## Python 3.14 and time-series diagnostics

Foldscope uses Python version markers on two optional requirements.
The `timeseries` extra still installs AutoARIMA, statsmodels and LightGBM
on 3.14, including 3.14.2. The following packages are excluded there.

* [hmmlearn 0.3.3](https://pypi.org/project/hmmlearn/0.3.3/#files) provides no
  CPython 3.14 wheel for Windows AMD64 or Linux x86-64.
* [ruptures 1.1.10](https://pypi.org/project/ruptures/1.1.10/#files) also
  has no such wheels and declares Python below 3.14.

Both publish wheels for CPython 3.12 and 3.13 on those platforms. Use one of
these interpreters for `regimes` and `breaks`. AutoGluon Tabular 1.6.4 also
requires Python below 3.14. In notebooks, check `sys.executable` to confirm the
selected interpreter and restart the kernel after changing packages.

## XGBoost numerical precision

The weighted classifier checks for finite values outside the float32 range
during fit and inference. During training it also warns when distinct supplied
values would merge after conversion to float32. Previously rounded inputs cannot
be recovered. For high-offset features, subtract a training-derived reference in
higher precision before conversion and reuse it unchanged on evaluation data.

Weighted XGBoost probabilities, classification metrics and binary calibration
validate probabilities in float64. Rows within an absolute sum error of 1e-6 are
normalised. Non-finite, out-of-bounds or materially inconsistent probabilities
raise a contract error. This corrects roundoff at the probability interface.
XGBoost retains its internal training precision.

## CPU setup and budgets

For a CPU-only PyTorch build, install it first in the activated environment,
then install the needed extras from the standard package index.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install '.[deep-learning,foundation,chronos]'
```

A typical starting point for a 16 GB laptop is `Budget(jobs=1, batch_size=32,
memory_mb=2048, device="cpu")`. Use `resolve_device()` to inspect an explicit
request. `"auto"` permits automatic CPU/CUDA choice. Explicit `"cuda"` requires
a CUDA-capable Torch installation. Check the driver and wheel against
[PyTorch installation guidance](https://pytorch.org/get-started/locally/).
The 4 GB RTX 3050 Laptop GPU was not tested. Prefer small CPU smoke tests.
Set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 for predictable laptop
experiments. A chosen seed controls Foldscope defaults. Backend options may
override seeds. GPU kernels and concurrent trials can be nondeterministic.

Search consumes seed, trials, seconds and jobs. Timeouts are cooperative between
trials. AutoGluon receives time, CPU count and memory guidance. The generator and
recommender use batch size and device. Their memory checks, and those for MMD,
benchmark inputs and simulation, are estimates. They cannot bound native
allocations or prevent every out-of-memory failure. Benchmark candidates execute
sequentially. Choose estimator-specific options for tree count, model size or
thread count. Large GP and full-graph fits, SHAP and MMD may exhaust laptop RAM.
There is no automatic substitution of a different algorithm.

## Pretrained weights and consent

Weights are excluded from Foldscope. Inference runs locally. Pinned repository
revisions, filenames, advertised byte counts and SHA-256 values are stored in
[checkpoints.json](../src/foldscope/checkpoints.json). Check the linked model
terms before acquiring any files. The manager never sends training data.
Only its explicit download operation uses the network.

| Key | Model source | Checkpoint licence | Approximate size |
| --- | --- | --- | --- |
| tabicl_classification | [TabICL classifier v2](https://huggingface.co/jingang/TabICL) | BSD-3-Clause | 110 MB |
| tabicl_regression | [TabICL regressor v2](https://huggingface.co/jingang/TabICL) | BSD-3-Clause | 114 MB |
| tabdpt | [Layer 6 TabDPT](https://huggingface.co/Layer6/TabDPT) | Apache-2.0 | 252 MB |
| chronos | [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) | Apache-2.0 | 35 MB |

```python
from foldscope import Checkpoints, Model, configure

cache = Checkpoints()
print(cache.inspect())
print(cache.describe("tabdpt"))
# Only after reviewing licence and size, explicitly opt in to acquisition.
with configure(offline=False):
    local = cache.download("tabdpt", consent=True)
cache.verify("tabdpt")
model = Model("tabdpt", "regression", options={"model_path": str(local)})
```

Pass a directory to Checkpoints or set cache_dir inside configure before constructing the manager.
A model with no explicit local path looks under the configured cache. Use
`cache.remove("tabdpt", confirm=True)` to delete the known files of this
revision only. To import a trusted file acquired elsewhere, pass its local
path in model_path or use Forecast("chronos", checkpoint=directory). Chronos
needs config.json and model.safetensors. Only files matching the reviewed
revision are accepted. Select another revision through a reviewed catalogue
change with new digests. Integrity checks cannot certify that a model is safe
or appropriate. Keep the catalogue and checkpoint directories trusted.

The default offline policy covers Foldscope model loading and acquisition.
External code, data fetching in example notebooks and third-party plugins are
outside its control. Use operating-system network isolation in restricted
environments. No tokens, automatic login, licence acceptance or weight downloads
are needed for core modelling.

### Experimental neural models

Use numeric DataFrames with matching feature names. Each model supports both
classification and regression. The wrappers default to CPU. Use a separate
virtual environment for TabDPT. The tested TabDPT package requires
huggingface-hub below 2, while the tested Transformers installation for Chronos
requires at least 2.4. Check transitive conflicts with pip check.

- **TabICL** uses one estimator by default. The published pretraining ranges
  of 300 to 48,000 rows and 2 to 100 columns are guidance, not hard limits.
  Evaluate context and seed sensitivity on each dataset.
- **TabDPT** uses the official inference package with compilation and Flash
  Attention disabled by default. Set context_size and n_ensembles to control
  retrieval and ensembling. Regression predict_quantiles returns a frame of
  increasing requested levels. Check empirical calibration and possible
  pretraining overlap. No conformal guarantee applies.
- **TabM** uses the [upstream architecture](https://github.com/yandex-research/tabm)
  with a local training loop. Input and regression target scaling use training
  rows only. Defaults are 20 epochs, learning rate 0.002, eight members and two
  blocks of width 64. Training minimises per-member cross-entropy or squared
  error. Predictions average probabilities or inverse-scaled member means.
  Optimise epochs inside development folds. There is no automatic early stopping.
- **Chronos** uses a single series and the Bolt Tiny context. The native
  forecast length is 64 and context is 2,048 observations. Longer horizons and
  shortened histories require separate validation.

Device and time controls are cooperative. The preflight estimate counts four
input copies and one checkpoint on the host and a single input plus checkpoint
on CUDA. It excludes optimizer state, hidden activations, backend workspace and
attention caches. A successful check cannot guarantee that the job will fit.
TabM checks elapsed time between batches. Other supervised fits and predictions
check it at backend return. Neither approach preempts a native kernel.
