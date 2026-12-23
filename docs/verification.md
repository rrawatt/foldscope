# Verification and limitations

Tests use Linux x86-64 and CPU execution. The working tree was based on GitHub
merge commit 457f463. The user-facing development cycle is unnumbered. The local
PEP 440 build label distinguishes its wheel from earlier installations.

## Installation checks

The suite was run against the installed wheel with the source directory removed
from PYTHONPATH. Each environment passed pip check. The configurations differ,
so do not add the pass counts or compare them as a quality score.

| Environment | Passed | Skipped | Scope |
| --- | ---: | ---: | --- |
| Python 3.12.14 expanded | 118 | 4 | CPU integration suite, including offline TabICL and Chronos, TabM training, PDF and plots |
| Python 3.12.14 core | 75 | 47 | Core, pytest and Hypothesis |
| Python 3.13.5 | 83 | 39 | Core plus time-series integrations including Gaussian HMM and PELT |
| Python 3.14.2 | 85 | 37 | Core, compatible forecasting libraries and XGBoost CPU |

The expanded run recorded 91% statement coverage (3,366 statements, 306 missed). The four skips were the two TabDPT inference cases, its signature test in this environment and CUDA. The signature test passed separately as described below. Ruff, its formatting check and mypy passed.

Tests in the smaller environments skip unavailable optional libraries. Python
3.13 emitted upstream hmmlearn NumPy deprecation warnings. Featuretools emitted
pandas future warnings on the expanded installation. Experimental warnings are
deliberate. All 19 notebook sources compiled. The independent review notebook
ran with and without reporting dependencies. The core classification notebook
and README Python examples were also executed. Other notebooks were not all
executed and some obtain datasets over the network.

A separate compatibility check imported TabDPT 1.3.2 with FAISS CPU 1.12.0
and huggingface-hub 1.33.0 using an isolated dependency directory. The installed
constructor and prediction signature test passed. Both weight tests were
skipped. No TabDPT weights were downloaded. The expanded installation uses
Transformers 5.27.1 with huggingface-hub 2.8.0. Keep these configurations
separate. For the isolated test the inherited pytest plugins were disabled
to avoid loading the Hub 2 plugin against Hub 1.

Use `python -m pytest -q -rs` from a checkout with the dev extra. To exercise
pretrained inference, set the following environment variables to reviewed local
files or directories. Tests prohibit socket connections during these fits and
predictions.

| Environment variable | Expected input |
| --- | --- |
| FOLDSCOPE_TABICL_CLASSIFICATION | Pinned v2 classifier file |
| FOLDSCOPE_TABICL_REGRESSION | Pinned v2 regression file |
| FOLDSCOPE_TABDPT | Pinned safetensors file for both tasks |
| FOLDSCOPE_CHRONOS_FORECAST | Local Bolt Tiny directory |

The Windows and Linux workflow is defined in .github/workflows/quality.yml.
A workflow definition is not a passing Windows run. No Windows desktop,
CUDA, RTX 3050, memory exhaustion or network transfer of a real checkpoint
was tested locally. A bounded in-memory stream exercised staged acquisition,
integrity failure and explicit removal without contacting a model provider.

## Small paired integration exercise

The scikit-learn breast cancer and diabetes datasets were split with
`train_test_split(test_size=0.2, random_state=42)`, stratified only for
classification. The final fifth was reserved. On the development sample,
`Benchmark(cv=3, seeds=(7,42))` used identical partitions across candidates.
These are unweighted means and sample standard deviations across six dependent
development folds. Lower is better in each column. The two metrics have
different units and should only be compared within a column.

| Model and options | Breast cancer Brier | Diabetes MAE |
| --- | ---: | ---: |
| TabICL, one estimator, local v2 weights | 0.019107 ± 0.006604 | 45.2680 ± 2.0574 |
| TabM, 10 epochs | 0.022226 ± 0.006618 | 45.4801 ± 3.1005 |
| LightGBM, 50 trees | 0.028485 ± 0.008837 | 47.1441 ± 3.9097 |
| CatBoost, 50 iterations | 0.025378 ± 0.009912 | 48.9539 ± 4.7033 |
| Weighted XGBoost, 50 trees | 0.031730 ± 0.010430 | Outside wrapper scope |

The run used scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, CPU Torch 2.16.0,
TabICL 2.2.1, TabM 0.0.3, LightGBM 4.7.0, CatBoost 1.2.10 and XGBoost 3.4.1.
This is an integration exercise. Compute budgets were not optimised or equalised.
Pretraining overlap was not audited. Two public datasets cannot establish
generalisation, independent industry adoption or production readiness.
