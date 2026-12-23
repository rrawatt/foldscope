# API and algorithms

See the [working guide](working-guide.md) for configuration, environment diagnosis, evidence and independent validation.

## Shared contracts

Public import paths start with `foldscope.`. Supervised components take an in-memory
pandas DataFrame with unique string columns and stable unique row IDs. Numeric
integer and floating dtypes are compatible. Reordered, missing or new columns fail
schema checks. One-dimensional arrays follow row order. Series targets require
identical indexes. Standalone metrics and tests use positional vectors. Align them
before calling. Infinite inputs are invalid. Most algorithms require complete data.

* `fit(X, y)` learns state and returns the instance. Trailing underscores indicate
  fitted attributes. `predict` returns a one-dimensional array in input order.
  Classifier probabilities have one column per `classes_` entry. Default scoring
  uses accuracy or R². Use explicit scorers for specialized targets.
* A transformer returns an indexed frame from `fit_transform` or `transform`.
  Inspect `schema_`, `output_columns_` and `get_feature_names_out()`. A transform
  may change columns. The pipeline checks row alignment after each step.
* `get_params` and `set_params` follow sklearn conventions. Supply a whole
  `options` dictionary to change native hyperparameters. Change configuration
  through setters. Direct edits to mutable dictionaries and steps bypass invalidation.
* `MLPipeline.fit` clones every enabled prototype and uses the training-specific
  transform path. Inspect `fitted_steps_`, `output_schema_` and `model_`. Calling
  `clone()` discards learned state. Inference calls `transform` only. A JSON
  specification contains an ordered `steps` list of name, algorithm and optional
  params, with an optional `disabled` list. Use `from_config(spec, registry)`.
* `save(path)` and `MLPipeline.load(path)` use joblib. Loading a malicious pickle
  can execute code. Accept only trusted files in matching Python and library
  environments. Disk-backed and GPU-dependent artifacts can require external files
  and compatible devices. Keep such files separate from experiment metadata.
* `core.base.Transform` is the abstract extension interface. `Predictor` and
  `Forecaster` are structural protocols. Supervised extensions for benchmarks
  additionally expose `task`, support sklearn cloning and scoring, and expose
  `classes_` and `predict_proba` for classification. Calibration needs
  `training_index_`. Components can use `core.base.Component` for fitted-state
  invalidation. A joblib artifact needs importable class definitions.
* `default_registry()` returns a fresh catalogue with `list(task)`, `describe(name)`,
  `register(Capability(...), factory)` and `create(name, **params)`. Factories for
  functional workflows return configured callables. For example,
  `default_registry().create("ks", alpha=.01)(before, after)`. Metadata describes
  the registered defaults. Some optional dependencies expose broader capabilities.
  `check_dependencies(extra)` explicitly imports the requested runtime backends
  and returns a dictionary of import paths and instructions for unavailable
  modules. It checks imports only. Calling a component directly can raise
  `DependencyError` with the package, import name and extra. Print the exception
  for installation guidance. Backend failures retain the original cause.
  Use a standard
  logging handler on `foldscope.pipelines` for `fit_step` records with `step`,
  `rows` and `features` fields.

## Data and features

| Import path or constructor | Contract |
| --- | --- |
| `core.data.audit(X, bounds)` | Column types, duplicate-row mask, column missing rates and invalid-cell mask. Bounds are inclusive pairs. `Schema.infer(X).validate(new)` checks structural compatibility. |
| `preprocessing.anomaly.Detector(method)` | `mad` takes the maximum absolute robust z-score. `isolation` uses Isolation Forest. `lof` uses training densities on training rows and novelty mode for new rows. `detect` returns score and flag. Configure treatment as flag, score or inspect. No row deletion. |
| `preprocessing.anomaly.stl_mad(series, period)` | Retrospective robust STL residual flags. Supply at least two periods. |
| `preprocessing.numeric.MedianImputer` | Training median, optional indicators for every column, even columns complete at fit time. Rejects entirely missing features. |
| `preprocessing.forest.MissForest` | Numeric regression forests and categorical classification forests. Iterates in increasing missingness order. Encodes predictors with observed one-hot levels. Stores accepted sweeps for inductive replay. Unseen levels have zero indicators. |
| `preprocessing.numeric.ChainedImputer` | MICE with Bayesian ridge posterior sampling. `transform_multiple` returns separate completed frames. `transform` averages draws for point preprocessing. |
| `preprocessing.numeric.NumericTransform` | `robust` uses median and IQR. `yeo_johnson` estimates a power transform and standardizes. |
| `preprocessing.categories.OrderedEncoder(columns)` | CatBoost-style ordered encoding for numeric or binary targets, fixed prior and positive smoothing. Training uses strictly earlier labels. Inference uses training maps. Unknown categories receive the prior. |
| `features.Selector(method, task, k)` | `elastic_net`, `boruta`, `mutual_info`. Importance is coefficient norm, confirmed-feature flag, or estimated MI. Without k, select positive scores. Explicit k can select zero-score features. Inspect `importance_`. |
| `features.Projection(method, dimensions)` | `pca` exposes `explained_variance_ratio_`. `umap` embeds numeric data. `autoencoder` learns one undercomplete ReLU layer and linear decoder with sklearn. Its `detect` flags reconstruction MSE above a training quantile. Scale training features first when appropriate. |
| `features.extraction.relational` and `time_features` | Featuretools one-level aggregates from one event table and tsfresh minimal summaries on long data. Both require an inclusive cutoff. Rebuild each snapshot for its own forecast date. |

## Prediction and specialist models

Use `Model(algorithm, task, options, seed, device, class_weight, budget)`. The default
classifier is logistic regression. No universal cleanup or scaling is applied.
Class weights, including `"balanced"`, become training-fold sample weights. Avoid
also weighting the backend through options.

| Task | Algorithm keys and scope |
| --- | --- |
| classification | `majority`, `logistic` including binary credit default, `weighted_xgb` with balanced default and labels 0 through K−1, `lightgbm`, `catboost`, `tabicl`, `tabdpt`, `tabm` |
| regression | `mean` for the historical average, `ols`, `ridge` for collinearity, `gam` for an additive Gaussian response, `gp` with posterior mean and standard deviation, `quantile` for LightGBM with alpha in options, `lightgbm`, `catboost`, `tabicl`, `tabdpt`, `tabm` |

CatBoost infers nonnumeric features as categorical. Supply nonmissing string levels
or specify integer-coded category names via `cat_features`. `interactions()` yields
feature pairs and strengths. Tree backends allow numeric NaNs. To use the registry
for a model with two tasks, append `_classification` or `_regression` to its key.

* `models.CoxPH.fit(X, duration, event).predict(X_new)` returns partial hazards.
* `models.DensityClusters.fit_predict(X)` returns HDBSCAN labels indexed by row.
  There is no inductive prediction method. Noise has label −1.
* `models.causal.double_ml(X, treatment, outcome)` returns the fitted DoubleML
  partially linear summary. Its default nuisance regressor is ridge. Supply
  a compatible regression learner to the `learner` argument.
* `models.generative.TabDDPM.fit(X).generate(n, seed)` produces continuous samples
  with the original column names. The unconditional Gaussian branch uses empirical
  normal scores, a cosine variance schedule, a time-conditioned MLP and a reverse
  Gaussian chain. The seed defaults to training seed plus one. Assess utility,
  disclosure risk and dependence before releasing generated data.
* `models.recommendation.LightGCN.fit(events).recommend(user, k)` returns ranked
  scores excluding observed items. Events contain user and item columns.
  Sparse normalized bipartite propagation averages layer embeddings and optimizes
  a pairwise ranking loss with randomly sampled unobserved negatives. Duplicate
  interactions collapse. Cold-start entities are unsupported.

## Time, search and risk

`timeseries.Forecast(method).fit(history).forecast(horizon)` returns a Series
indexed by lead starting at one. AutoARIMA and Chronos accept one Series.
For `"lightgbm"` specify `column` and pass the entire historical frame. A separate
model is fitted per lead at forecast time. `timeseries.lags` retains warm-up NaNs.
`timeseries.bvar.BayesianVAR` returns multivariate predictive means.
`timeseries.state` contains `regimes`, `breaks` and `kalman`. See the
[statistical guide](statistics.md) for units and assumptions behind `finance`.

`optimisation.splits.folds` returns positional train and validation pairs. Integers
select shuffled stratified or regular K-fold according to task. For ordered data
pass `WalkForward(initial, horizon, purge, window)`. Supply a matching temporal
inner splitter to `optimisation.Search` when using `nested(X, y, outer)`.

`Search(model, space, cv, budget, scorer, direction, method).fit(X_dev, y_dev)`
exposes `best_params_`, `best_model_` and `study_`. A search space maps a trial to
parameters accepted by the complete estimator. A scorer receives the fitted
candidate and the held-out features and target. `optimisation.optimise` accepts
black-box objective callbacks and returns the study. Methods are TPE (`tpe`),
Gaussian process (`gp`), asynchronous successive halving (`asha`) and NSGA-II
(`nsga2`). GP uses initial random trials. Use more than ten trials. Multi-objective
callbacks return tuples matching the direction sequence. For epoch-level ASHA
call `trial.report(value, epoch)` and raise Optuna's TrialPruned when
`trial.should_prune()` is true. Search itself uses completed folds as the resource.
`optimisation.automl.AutoML` stores AutoGluon artifacts in a caller-selected
directory. Its CPU default is GBM. Optional CAT and XGB require the trees extra.
`optimisation.stack.Stacking` fits an OOF logistic or OLS combiner on IID data.
Supply complete pipelines as base learners.

## Explanations, uncertainty and independent review

`explainability` functions return `Explanation(method, values, baseline)`.
`permutation` measures held-out score decrease. `ale` returns centered bin
effects. `shap_values` without background uses TreeSHAP on a fitted tree Model.
With a numeric background it uses KernelSHAP for regression or positive-class
probability. Tree output may be a raw margin. `integrated_gradients` needs a
differentiable PyTorch network in evaluation mode. `surrogate` fits a main-effects
EBM to model responses and returns importances. `counterfactuals` uses DiCE on
one numeric query and a 0/1 classifier. Review feasibility manually.

`uncertainty.Calibration` supports platt, isotonic and temperature.
`uncertainty.Conformal` provides split regression intervals. Both take
`calibrate(fitted_model, X_cal, y_cal)`. The model must stay frozen afterward.
`uncertainty.holdout.CalibratedClassifier` wraps an entire classifier or pipeline
for paired IID calibration experiments. `AdaptiveConformal` alternates interval
and update. `uncertainty.ensemble.DeepEnsemble` and the GP model expose
`posterior(X)`.

`monitoring` provides `ks`, `categorical`, `psi` and `shift` with MMD or classifier
methods. See `monitoring.streams.LossMonitor` and `monitoring.outcomes` for
labeled windows and instability. `validation.validate` checks disjoint IDs and
summarizes marginal drift and held-out quality. Supply clean comparable frames.
`scenarios` summarizes responses on named historical and hypothetical frames.
`adversarial` searches independent coordinate shocks. `sobol` computes first and
total effects. `validation.statistics` includes paired tests, bootstrap and VaR
backtesting. The evaluation functions are in `evaluation` and `evaluation.special`.
