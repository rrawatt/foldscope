# Guided modelling and independent review

Use [the runnable notebook](../examples/independent_review.ipynb) to reproduce the
workflow on a built-in dataset. Nothing in that notebook needs a model download.

## Inspect the environment

Run `environment("foundation", "timeseries")` for installed package versions,
constraints, missing components, dependency conflicts and platform information.
The check reads installed distribution metadata. Install the checkout first.
Pass `probe=True` to import the selected modules and detect native library
problems. This can be expensive. `check_dependencies(extra)` checks imports alone.
`hardware()` reports host RAM and disk space in bytes. `gpu=True` also queries
CUDA through Torch. Containers and shared GPUs may have tighter limits.

## Control a run

A new session starts with CPU, one worker, seed 42, an offline checkpoint policy,
and standard warnings. Use the outermost `configure` context as the application
policy. Nest contexts for experiments. A pipeline's `policy` dictionary overrides
that context. An explicit model budget or device takes precedence. Dictionaries
merge named budget fields. Passing a Budget replaces the entire budget.

```python
from foldscope import Budget, Model, MLPipeline, configure, settings, preflight

with configure(budget=Budget(jobs=2, memory_mb=2048), strict_numeric=True):
    with configure(budget={"batch_size": 16}):
        print(settings())
        print(preflight(input_bytes=500_000))
        pipeline = MLPipeline(
            [("predictor", Model("logistic", seed=17))],
            policy={"budget": {"jobs": 1}},
        )
        print(pipeline.preview().to_frame())
```

After fitting, inspect `pipeline.model_.backend_`, `resources_`, `resolved_seed_`
and `checkpoint_`. The latter three attributes belong to the fitted Model.
`pipeline.intermediate(X)` returns independent frame copies at each preprocessing
step. These are inference transformations. Ordered training encodings can differ.
Do not use intermediate holdout values to choose a model.

Standard warnings consolidate common widget and symlink messages. Verbose mode
requests all warnings. Strict mode promotes numerical, convergence, leakage,
precision and statistical warnings to errors. For example, use
`configure(warnings_mode="strict")`. Classes in `foldscope.core.policy` can be
selected using `rules=((ExperimentalWarning, "error"),)`. An experimental fit
warns before loading its weights or beginning training. The warning concerns
integration readiness. An out-of-memory condition can terminate the process
before Python can catch it.

Settings are context-local. Warning hooks and native thread pools may be shared
between threads. Use isolated processes for concurrent experiments with
different policies. The supervised model and pipeline contexts implement these
controls. Standalone third-party functions can have their own settings.
`strict_numeric` checks NumPy overflow, invalid operations and division by zero
inside those contexts. It cannot change native kernels or recover lost digits.

## Profile only development observations

Call `diagnose(X_train, y_train, task="classification")` or use regression.
Use `temporal=True` for ordered samples. The function returns schema information,
an input memory estimate and separate recommendations. It never fits a model.
It screens missingness, duplicates, constants, target copies, suspicious proxies,
class shares, high cardinality, skew, robust tail deviations, lag-one association,
and strong pairwise correlations. To bound quadratic work the last check stops
above 200 numerical features by default. Set `correlation_limit` explicitly.

The cutoffs are screening heuristics. A target copy requires investigation,
and strong associations can be legitimate. A profile cannot prove that data are
missing at random, certify causal ordering or rule out leakage. Include as-of
timestamps and stable entity IDs in the source-data review. Do not automatically
delete flagged observations, particularly in risk models.

## Evaluate on a locked holdout

Choose the thresholds and decision procedures before unblinding evaluation data.
The following inputs are a fitted supervised predictor, a reference frame, an
independent evaluation frame and its labels. The two frames share names and type
families. Row IDs must remain unique and stable across all stages.

```python
from foldscope import IndependentValidation, Rule

reviewer = IndependentValidation(
    rules=(
        Rule("roc_auc", 0.70, "min", warning=0.75),
        Rule("brier", 0.20, section="calibration"),
    ),
    checks=("quality", "covariate", "uncertainty", "repeatability"),
    min_group=30,
    seed=17,
)
report = reviewer.validate(
    fitted,
    reference,
    evaluation,
    labels,
    groups=segment,
    challenger=alternative,
    evidence={"reviewer": "Independent reviewer", "limitations": "One vintage"},
)
print(report.summary())
report.report("findings.html")
```

The example limits are illustrative. A rule checks one metric in one section,
applying to every matching row. Limits are inclusive. Use `min` to require at
least the limit and `max` to cap the measure. Missing measurements are
inconclusive. Unknown rule targets are rejected to prevent misspelled controls
from silently disappearing. Rules never create an overall deployment approval.
An unassessed observation is labelled observed. Manually supplied evidence is
labelled documented. Its adequacy remains a reviewer decision.

| Input or check | Interpretation |
| --- | --- |
| Quality | Exact row matches across samples and feature missingness rates. Matching values alone cannot establish leakage. |
| `entity` | Column common to both frames. Rejects missing or shared IDs. Check the same boundaries in the actual training and calibration data. |
| `temporal=True` | Ordered reference before evaluation, including training and calibration cutoffs. Use comparable chronological row IDs. Suppresses IID marginal p-values. |
| Covariate checks | KS on observed numerical values, chi-square on categorical levels and descriptive PSI. Sparse categories give inconclusive tests. Bonferroni correction covers reference columns. Reject flags without the adjusted prefix use raw p-values. |
| `reference_y` | Independent assessment of the label marginal. Neither a marginal change nor feature drift establishes concept drift. |
| `baseline` | Previously approved metrics from a comparable independent window. Differences are current minus baseline. Verify prevalence, cohorts and target definitions. |
| `metrics` | Mapping of names to scalar callables on copies of actual and predicted labels. Built-in metrics cannot be replaced. |
| `groups` | Subgroup measures and ranges. Small samples are inconclusive. Selection rates refer to the second binary class. These diagnostics cannot establish fairness. |
| `challenger` | Scores of another frozen fit on identical rows. Paired DeLong compares binary AUCs under IID sampling and nondegenerate variance. |
| `replicas` | Compare already fitted replicas on one probe. Standard deviation measures instability, not prediction error. |
| `radius` | Additive numerical shocks in input units. Report the increase in worst tested loss, using log loss or absolute error. |
| `cases` | Named historical or hypothetical frames. Reports probability or regression response summaries. |
| `importance` | Holdout permutation decrease in estimator score. Correlated features and impossible permutations can distort interpretation. |
| `repeatability` | Repeated prediction agreement. Independent implementation replication is a separate review task. |
| Uncertainty | Percentile bootstrap of mean absolute error or classification error conditional on this fitted model. Set block length above one for time series. Circular blocks assume approximate stationarity and short dependence. |
| `conformal` | Split conformal intervals from this same regressor with separate calibration IDs. Marginal guarantees need exchangeability. Infinite calibration quantiles are inconclusive. |
| `evidence` | Review fields include conceptual_soundness, representativeness, implementation_review, limitations, monitoring and reviewer. |

For stress design, global sensitivity, concept monitoring and specialist metrics
use the [separate workflow APIs](api.md). The automated reviewer handles
classification and regression. It cannot verify provenance of arbitrary external
estimators, perform human governance decisions or certify regulatory compliance.

## Export and reproduce

`Experiment.run(prototype, train, y_train, evaluation, y, validator=reviewer)`
clones the prototype before fitting. Pass `split` to record your reproducible
split recipe and `repo=Path.cwd()` to record the current Git commit and dirty
flag if running in a checkout. Use `run.save(new_directory)` to create
manifest.json, metrics.json and review.html. The output includes ordered
fingerprints for both datasets, schema, configuration, installed versions,
checkpoint revision, execution time, warnings, and process memory snapshots.
RSS before and after a run cannot measure peak usage. Benchmarks report traced
Python peaks separately. A fingerprint detects changes but cannot recover your
data. Keep the data, exact split and custom metric source in your own controlled
storage. Inspect paths, warning text, group labels and metadata before sharing.

Use `diagnostic_plot(fitted, evaluation, labels)` for ROC, precision-recall,
reliability and confusion plots or regression residuals. Reports provide
`to_frame`, `summary`, `describe`, `to_dict`, `to_json`, `to_csv` and `report`.
Use `select` for a section. `compare` needs matching unique pairing keys and
comparable tasks. `plot` accepts explicit axes and filters. Compare like units.
HTML is self-contained. PDF and plotting use the reporting extra. The PDF uses
standard ReportLab fonts and may need a Unicode font for non-Latin labels.
