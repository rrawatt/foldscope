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
| foundation, chronos | Lazy tabular and temporal pretrained models. See below. |
| dev | pytest, Ruff, mypy and build. |

## Python 3.14 and time-series diagnostics

The version 1.0.0 package metadata excluded Python 3.14. The updated checkout
allows 3.14 and uses Python version markers on two optional requirements.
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

Foldscope supplies no checkpoints or access tokens. Review model terms and trusted
provenance before using model files. Use `options={"model_path": "..."}` with
tabular models or pass a local directory as `Forecast(..., checkpoint=...)`.
The default may contact Hugging Face at first fit. Use `HF_HUB_OFFLINE=1` with
local files if appropriate for your environment. Backend-specific authentication
and caches remain under the user's control.

* [TabPFN](https://pypi.org/project/tabpfn/10.5.0/) exposes classifier and regressor
  constructors. The wrapper defaults to one estimator, low-memory fit and a CPU
  training cap of 1,000 rows. It caps all fits at 10,000 rows, 500 features and
  10 classes. These are conservative wrapper limits. The inspected distribution
  documents CPU limits up to 5,000 samples for newer versions and recommends
  about 8 GB of VRAM or more for practical GPU use. Model-specific limits still
  apply. The Apache-2.0 software license is separate from checkpoint terms.
  The package describes 2.5, 2.6, 3, 3.5 and 3.5-Fast weights as non-commercial.
  See the [3.5 license](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE).
  Earlier version 2 has separate attribution requirements. Confirm the exact
  checkpoint and authorization before fit. A read-only home may require setting
  SKB_DATA_DIRECTORY to a writable absolute path for skrub.
* [TabICL](https://huggingface.co/jingang/TabICL) 2.2.1 has classifier and regressor
  APIs. Both v2 checkpoints dated 20260212 appear on the BSD-3-Clause model card.
  The package documents pretraining on 300–48,000 rows and 2–100 columns. Those
  are training ranges, not hard limits or performance guarantees. The wrapper
  defaults to one estimator. Allow for memory and CPU latency as row counts grow.
* [Chronos-Bolt Tiny](https://huggingface.co/amazon/chronos-bolt-tiny) has an
  Apache-2.0 model card. Its config specifies a 2,048-step context and native
  prediction length 64. Longer histories are truncated by the backend. Longer
  forecasts can require iterative extrapolation. Foldscope requests the backend
  point output of predict_quantiles for one series.

The project license covers Foldscope source only. Recheck the terms for your
specific checkpoint and intended use. Software metadata cannot resolve rights
to data, generated samples or hosted services.
