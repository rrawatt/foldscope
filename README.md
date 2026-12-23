# Foldscope

Foldscope is a Python library for building and comparing machine learning workflows. Its
central experiment is a controlled change to one component, evaluated on the same rows
and random seeds. You can use individual estimators, tests and financial functions
without creating a pipeline.

[API and algorithms](docs/api.md) · [Statistical conventions](docs/statistics.md) ·
[Dependencies and licenses](docs/backends.md) · [Verification](docs/verification.md)

[Guided review](docs/working-guide.md) · [Offline model policy](docs/backends.md#pretrained-weights-and-consent) · [Evidence catalogue](docs/catalogue.md)

## What you can inspect before fitting

- View the component catalogue with `default_registry().catalogue()`.
- Check dependencies and resources with `environment()`, `hardware()` and `preflight()`.
- Profile development data with `diagnose`. Review proposed treatments and caveats before choosing them.
- Inspect enabled steps using `pipeline.preview()` and transformed evaluation frames with `pipeline.intermediate(X)`.
- Freeze evaluation rules with `IndependentValidation` and record results with `Experiment.run`.

See the [end-to-end review notebook](examples/independent_review.ipynb). The
core path needs no external datasets, cloud credentials or model weights.

## Installation

Use CPython 3.12 or 3.13 for the full time-series extra. Python 3.14 supports
the core library and forecasting. Gaussian HMM regime detection and PELT break
detection require 3.12 or 3.13. From the project root on Linux, run

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -c "import foldscope; print(foldscope.__version__)"
```

The core uses NumPy, pandas, SciPy, scikit-learn, joblib, packaging, psutil and threadpoolctl. It includes preprocessing,
classical models, metrics, paired benchmarking, conformal intervals, statistical tests
and several financial methods. Install selected extras in the same environment.

```bash
python -m pip install '.[timeseries,finance,optimisation]'
python -m pip install '.[trees,features]'
```

On Windows with Python 3.14, use a separate environment if you need both
time-series diagnostics. After installing 64-bit Python 3.13, run these commands
from the checkout in PowerShell and select that interpreter in your notebook.

```powershell
py -3.13 -m venv .venv313
.\.venv313\Scripts\python.exe -m pip install --upgrade pip
.\.venv313\Scripts\python.exe -m pip install --only-binary=hmmlearn,ruptures ".[timeseries]"
```

To check optional imports before fitting, run the following in the environment
you use for testing. The check returns an empty dictionary when imports succeed.
It never installs packages or downloads model weights.

```python
from foldscope import check_dependencies

for message in check_dependencies("timeseries").values():
    print(message)
```

Replace `timeseries` with `trees`, `deep-learning` or another runtime extra.
For a direct call that needs an unavailable library, catch
`foldscope.DependencyError` and print it to show the installation guidance.
See [backend compatibility](docs/backends.md) for version-specific details.

For an ordinary laptop, start with CPU, one job and small batches. A 16 GB machine
does not have to install all extras. Tree libraries may require the OpenMP runtime
(`libgomp1` on Ubuntu). XGBoost and default Linux PyTorch wheels may pull large
accelerator packages even on CPU machines. See [backend notes](docs/backends.md)
before installing neural or foundation extras. Importing Foldscope loads no weights.
Fitting uses local, verified checkpoints only. Missing files produce instructions.
The optional `foundation` extra installs TabICL. Use `tabm` for local neural
training or `tabdpt` in a separate environment. The `reporting` extra provides
charts and PDF export. All three tabular neural integrations and Chronos are
experimental. The earlier restricted checkpoint integration has been removed.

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
contract, registers a factory and provides documentation and tests. Configuration uses registered names and JSON
values. Keep the original specification with your experiment.

## Architecture and scope

| Area | Entry points |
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

Open the [example notebooks](examples/) using a kernel in your Foldscope
environment. Start with [classification](examples/classification.ipynb) for
core estimators and optional tree comparisons, or [forecasting](examples/forecasting.ipynb)
with the `timeseries` extra. Some notebooks retrieve public datasets.
The classification notebook lists skipped tree models and their installation
commands. The forecasting notebook reports each unavailable diagnostic separately.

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

Foldscope benchmarks single-output classification and regression. Specialized tasks have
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
