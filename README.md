# Foldscope 1.0

Foldscope is a Python library for building and comparing machine learning workflows. Its
central experiment is a controlled change to one component, evaluated on the same rows
and random seeds. You can use individual estimators, tests and financial functions
without creating a pipeline.

[API and algorithms](docs/api.md) · [Statistical conventions](docs/statistics.md) ·
[Dependencies and licenses](docs/backends.md) · [Verification](docs/verification.md)

## Installation

Use CPython 3.12 on 64-bit Linux for the tested configuration. From the extracted
project root on Pop!_OS or another Linux distribution, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python examples/01_classification.py
```

The core installs NumPy, pandas, SciPy, scikit-learn and joblib. It includes preprocessing,
classical models, metrics, paired benchmarking, conformal intervals, statistical tests
and several financial methods. Install selected extras in the same environment.

```bash
python -m pip install '.[timeseries,finance,optimisation]'
python -m pip install '.[trees,features]'
```

For an ordinary laptop, start with CPU, one job and small batches. A 16 GB machine
does not have to install all extras. Tree libraries may require the OpenMP runtime
(`libgomp1` on Ubuntu). XGBoost and default Linux PyTorch wheels may pull large
accelerator packages even on CPU machines. See [backend notes](docs/backends.md)
before installing neural or foundation extras. Importing Foldscope loads no weights.
Calling `fit` on a foundation model can download separately licensed weights.

## First experiment

```python
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from foldscope import MLPipeline, Model, Benchmark
from foldscope.preprocessing.numeric import NumericTransform
from foldscope.validation import validate

X, y = load_breast_cancer(as_frame=True, return_X_y=True)
X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
base = MLPipeline(
    [
        ("scale", NumericTransform("robust")),
        ("predictor", Model("logistic")),
    ]
)
weighted = base.clone().set_params(predictor__class_weight="balanced")
report = Benchmark({"base": base, "weighted": weighted}, cv=3, seeds=(7, 42)).run(X_dev, y_dev)
print(report.paired("weighted", "base", "brier"))
print(report.sensitivity("roc_auc"))
# Prespecify the decision rule before looking at the test sample.
winner = report.to_frame().groupby("candidate").brier.mean().idxmin()
model = {"base": base, "weighted": weighted}[winner].fit(X_dev, y_dev)
print(validate(model, X_dev, X_test, y_test).to_frame())
```

All features in this example are numeric. Retain stable unique row IDs. A pandas
target must match the feature index exactly. A NumPy target is positional. Use
`report.to_csv()` or `report.to_json()` for strings suitable for saving to files.
The signed difference is first candidate minus second. Smaller Brier is better.
Scores on a final holdout are for assessment only.

## Composition and configuration

```python
import json
from pathlib import Path
from foldscope import MLPipeline, default_registry

registry = default_registry()
print([entry.name for entry in registry.list("classification")])
print(registry.describe("tabicl_regression"))
spec = json.loads(Path("configs/classification.json").read_text())
pipeline = MLPipeline.from_config(spec, registry)
pipeline.enable("scale", False)
pipeline.set_params(fill__indicators=False, model=registry.create("logistic"))
pipeline.enable("scale")
```

Replace whole steps by name, set a nested parameter with two underscores, or use
`remove(name)`. The registry belongs to the caller. A new extension implements the
contract, registers a factory and provides documentation and tests. See
[example 16](examples/16_register.py). Configuration uses registered names and JSON
values. Keep the original specification with your experiment.

## Architecture and scope

| Area | V1 entry points |
| --- | --- |
| Contracts and configuration | `core` provides protocols, abstract transformations, budgets, schema guards, structured results and errors. `catalog` holds factories. |
| Data and features | `preprocessing` flags anomalies, imputes, scales and encodes. `features` selects, projects and extracts. |
| Estimation | `models` wraps tabular estimators and separates survival, causal, clustering, generation and ranking workflows. |
| Temporal analysis | `timeseries` and `finance` handle lags, direct forecasts, state estimation, risk and pricing. |
| Selection | `pipelines` composes supervised steps. `optimisation` separates folds, stacking, search and AutoGluon. |
| Interpretation | `explainability` and `uncertainty` provide attributions, calibration, predictive distributions and intervals. |
| Assessment | `evaluation`, `benchmarking`, `monitoring` and `validation` support paired trials and review of already fitted models. |

Design the split first. Fit feature selection and target-dependent transformations
inside the fold. Supply only development rows to search. For time series use
chronological validation with a gap covering label overlap. No API can detect a
future observation already embedded in a user feature or an evaluation sample
captured by an external callback.

## Examples

Run each file from the repository root with `python examples/FILE.py`.
The scripts create deterministic synthetic inputs. Several fit stochastic models.

| File | Requirements |
| --- | --- |
| [01 Classification](examples/01_classification.py) | Core |
| [02 Regression](examples/02_regression.py) | Core |
| [03 Anomaly flags](examples/03_anomalies.py) | Core |
| [04 Imputation](examples/04_imputation.py) | Core |
| [05 Selection](examples/05_selection.py) | Core |
| [06 Foundation prediction](examples/06_foundation.py) | `foundation`, review checkpoint terms, then pass `--run --backend tabicl` |
| [07 Financial forecast](examples/07_financial_forecast.py) | `timeseries` |
| [08 Volatility and risk](examples/08_volatility_risk.py) | `finance` |
| [09 Search](examples/09_optimisation.py) | `optimisation` |
| [10 Explanation](examples/10_explain.py) | Core |
| [11 Calibration](examples/11_calibration.py) | Core |
| [12 Intervals](examples/12_conformal.py) | Core |
| [13 Drift](examples/13_drift.py) | Core |
| [14 Independent validation](examples/14_validation.py) | Core |
| [15 Paired benchmarking](examples/15_benchmark.py) | Core |
| [16 Registration](examples/16_register.py) | Core |

## Development and release checks

```bash
python -m pip install -e '.[dev]'
python -m pytest -q -m 'not optional'
python -m pytest -q -rs
ruff check .
ruff format --check .
mypy
python -m build
```

The second test command discovers optional integrations and reports skips. Heavy
tests include JIT compilation and training. Exclude them with `-m 'not heavy'`.
Weights require explicit opt-in. The [verification record](docs/verification.md)
separates core tests, optional checks and limitations.

## Boundaries and roadmap

V1 benchmarks single-output classification and regression. Specialized tasks have
their own metrics and entry points. Statistical results require checking the sampling
assumptions in [the methods guide](docs/statistics.md). Resource settings are
component-specific, with no operating-system memory isolation. Saved models require
trusted inputs and matching backend versions. No validation result constitutes
regulatory approval, investment advice or a guarantee of future performance.

Future work includes cross-task experiment runners with task-specific comparison
rules, categorical diffusion, event-endpoint purging for irregular labels, broader
accelerator testing, checkpoint version qualification, and portable model artifacts.
Additional competing algorithms can enter via the registry after validation.

MIT license for Foldscope source. Third-party code and pretrained models retain
their own terms.
