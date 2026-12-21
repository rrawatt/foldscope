# Verification record for 1.0.0

Linux x86-64, CPython 3.12.14, CPU only. The commands below use a shell with
the corresponding environment activated. Examples and tests are synthetic.
They check contracts, numerical identities and interoperability. They do not
establish generalization, adequate capital, privacy or regulatory compliance.

## Executed checks

| Environment | Check | Outcome |
| --- | --- | --- |
| Fresh virtual environment | Local installation from extracted source, pip check, isolated import, classification example | Successful |
| Fresh virtual environment | `python -m pytest -q -m 'not optional'` | 36 passed, 40 deselected |
| Expanded environment | Full pytest with three local checkpoints | 73 passed, 3 skipped |
| Development tools | Ruff check and formatting, mypy on 42 package files | Passed |
| Distribution tools | Source distribution and wheel built with setuptools | Successful |

The core run used NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn
1.9.1 and joblib 1.6.0. The expanded CPU environment used the versions in
[the package review](releases.md). Local packaging used installed build tools
with `python -m build --no-isolation` and
`python -m pip install --no-build-isolation --no-index .` after provisioning
dependencies. Ordinary network-connected installations should follow the README.
The build and checks excluded generated files and checkpoints from the source ZIP.

The expanded run contains the core tests. Do not add the two pass counts.
Three cases were skipped, covering TabPFN classification and regression inference
without licensed local checkpoints, and a CUDA diffusion test without CUDA.
TabPFN's installed classifier and regressor constructors and methods were checked.
The other checkpoint tests ran on CPU using TabICL v2 classifier and regressor
files from 20260212 and the Chronos-Bolt Tiny checkpoint. All 16 example
programs ran, including the TabICL classification example with a local checkpoint.

No tests were run on Pop!_OS specifically, on Python 3.13, or on the requested
physical laptop GPU. A smoke test of short diffusion and graph training checks
functionality only. Numerical checks include a Black–Scholes reference for
European pricing, an analytical Kalman update, Sobol indices of an additive
function, comparisons to sklearn AUC, SHAP additivity and conformal order statistics.
A fold observer checks that feature selection sees exactly the training IDs
for each split. Tests cover serialization, missing optional dependencies, rejected
index overlap, ordered encoding, no future effects in lags and random seed replay.

## Repeating extended checks

Use the appropriate extras in an isolated environment. Python packages can
change after release. Confirm actual resolution with `python -m pip check`.
The tested examples use CPU threads limited through OMP_NUM_THREADS,
OPENBLAS_NUM_THREADS and NUMBA_NUM_THREADS. Featuretools may emit a pandas
aggregation deprecation warning. Hardware, JIT caches and first imports affect
elapsed time.

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,trees,gam,features,extraction,finance,timeseries,causal,survival,monitoring,validation,explainability,counterfactual,optimisation,automl,deep-learning,foundation,chronos]'
python -m pytest -q -rs
```

Missing optional backends and unavailable devices are reported as skips.
To use approved local checkpoints, set FOLDSCOPE_TABICL_CLASSIFICATION,
FOLDSCOPE_TABICL_REGRESSION, FOLDSCOPE_TABPFN_CLASSIFICATION,
FOLDSCOPE_TABPFN_REGRESSION or FOLDSCOPE_CHRONOS_FORECAST to absolute paths.
Chronos expects a directory. Use HF_HUB_OFFLINE=1 for local tests. Alternatively,
after reviewing all applicable terms, FOLDSCOPE_NETWORK=1 allows checkpoint
tests to load default models over the network. An ordinary core install requires
no such setting.
