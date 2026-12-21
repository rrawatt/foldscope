# Statistical and financial conventions

## Before fitting

1. Define the observation, decision timestamp, target and label availability.
   Reserve the final evaluation set before fitting any learned transformation.
   Use stable IDs across all splits. Index checks cannot identify a duplicated
   subject with a new ID. Use a grouped splitter when subjects repeat.
2. Run all adaptive choices inside training folds. A held-out calibration subset
   must be independent of training and selection. Nested CV estimates selection
   performance under the stated split assumptions. Repeated reuse of outer scores
   to redesign candidates introduces additional selection bias.
3. For chronological folds, order rows before calling WalkForward. Training ends
   before the purge gap. Validation uses the next complete horizon. A fixed
   window rolls and an omitted window expands. The final incomplete fold is
   dropped. Choose the gap in rows to remove overlapping target windows. Supply
   a custom splitter for irregular event endpoints. This is a forward-only split.
4. For each origin, construct data as it was known at that time. Shift delayed
   releases by their publication delay. Calendar revisions and revised economic
   vintages are the caller's responsibility. Avoid shuffled CV, IID stacking,
   internal random calibration and AutoGluon's IID split on ordered targets.

## Data decisions

The MAD detector estimates scale as median absolute deviation divided by
0.67448975. With zero MAD any deviation from the center gets a finite positive
flag score. This is a flagging convention. It is not a comparable z-score.
LOF's novelty scores for fitted rows can differ from its training density scores.
The autoencoder uses a quantile of training reconstruction errors, with no
false-alarm guarantee. A financial tail observation might be the object of study.

For MissForest the starting values are training means and categorical modes.
Numeric change is the squared Frobenius distance divided by the squared norm of
the new numeric matrix. Categorical change is the fraction of missing categorical
cells whose imputed level changed. Stop when no tracked change improves and
retain the preceding sweep, on exact convergence, or at the iteration limit.
Training also learns forests for complete columns to handle future missing cells.
For MICE, a defensible missing-at-random mechanism, appropriate conditionals and
convergence checks are essential. Preserve separate completions for inference
and pool estimates and variances externally. Averages of completed matrices
discard between-imputation uncertainty. The ordered encoder uses
`(earlier sum + strength × prior)/(earlier count + strength)`. Its default
prior is 0.5. Choose it independently of all labels to be encoded. For delayed
outcomes, earlier rows can still lack observed labels. Use only matured outcomes.

## Prediction, calibration and uncertainty

* Binary scores and effects use the second sorted class. ECE uses equal-width
  bins of positive-class probability and empirical event rates. Multiclass ECE
  compares maximum confidence to top-class correctness. Multiclass Brier sums
  squared errors over classes. Binary Brier uses the positive probability.
  Multiclass AUC and average precision are macro one-vs-rest. Metrics with
  missing class support can be NaN. Gini is twice binary AUC minus one.
  Binary KS is the maximum empirical score separation between classes.
* Platt scaling fits a weakly penalized logistic model to clipped log odds.
  Isotonic fitting estimates a nondecreasing curve and clips beyond observed
  support. Temperature scaling fits one positive divisor of binary logits by
  log loss. Calibration requires a representative holdout. Small bins, score
  concentration and population shift can make apparent improvement misleading.
* For an independent calibration sample of size n, split conformal uses the
  k-th smallest absolute residual with k = ceil((n+1)(1−alpha)). An unattainable
  rank gives an infinite band. The regular interval metrics require finite
  bounds. Exchangeability gives marginal coverage at least 1−alpha, without
  conditional or time-series guarantees. The interval score adds width and
  2/alpha times the distance outside. Coverage deviation is signed.
* Adaptive conformal uses a rolling residual quantile and the update
  `level += gamma × (alpha − miss)`. Issue one interval before observing each
  outcome. A level at or below zero gives the full line. A level at or above
  one gives an empty interval. Adaptation targets long-run error frequency.
  Abrupt shifts can still cause locally poor coverage.
* GP posterior standard deviation is conditional on model and kernel assumptions.
  The default sklearn kernel is fixed. Deep ensemble sample standard deviation
  measures disagreement between initialized networks and excludes observation
  noise. Neither quantity alone is a calibrated prediction interval.
* Cox PH assumes proportional hazards and suitably independent censoring.
  Concordance uses negative hazard as predicted survival ordering. DoubleML PLR
  assumes conditional exogeneity, adequate residual treatment variation, a
  constant treatment coefficient and adequate nuisance fits. Cross-fitting does
  not repair unmeasured confounding. PEHE and ATE error need known effects.
* Recommendation precision divides by requested k and NDCG uses binary relevance.
  Evaluate on future held-out interactions. HDBSCAN noise is treated as a label
  in cluster metrics unless removed explicitly. Synthetic marginal Wasserstein
  distances do not test joint fidelity or privacy.

## Forecasting and finance

All horizons, lags, gaps and windows count observations. Use a consistent
sampling frequency. Return inputs are **simple decimal period returns**.
A 1% gain is 0.01. Loss is negative return. No automatic log-return conversion,
dividend adjustment, FX conversion or accounting for trading costs is performed.

| Function | Interpretation and assumptions |
| --- | --- |
| `lags`, `Forecast` | Features at t contain lags t−i for i at least one and optional means ending at t−1. Direct LightGBM fits lead h with target t+h−1. Forecasting from the last history date uses no future exogenous rows. AutoARIMA needs suitable differencing and residual diagnostics. Chronos assumes the chosen context is informative. |
| Forecast metrics | MASE divides MAE by the in-sample seasonal naive MAE. sMAPE uses twice absolute error over the absolute sum of magnitudes with zero pairs contributing zero, on a 0 to 2 scale. Bias is forecast minus realization. Direction compares forecast and realization to the previous observed level. OOS R² uses a supplied forecast vector or the fixed historical training mean. Zero denominators yield NaN. Use aligned rolling forecasts for directional comparisons. |
| HMM, PELT and Kalman | Gaussian HMM decoding and L2 PELT segment the full series retrospectively. Breaks mark the first row of the next segment. Never use these retrospective labels as live features. Scalar Kalman filtering uses a random walk with independent Gaussian innovations. Variances are squared observation units per step. |
| Bayesian VAR | Includes an intercept. Given innovation covariance Σ, the coefficient matrix has a zero-mean matrix normal prior with row covariance I/precision and column covariance Σ. The inverse-Wishart prior on Σ has scale × I and p+2 degrees of freedom for p variables. Predictive means average simulated paths. Scale and difference inputs appropriately. Stability is not imposed. |
| GJR-GARCH | Zero conditional mean. Conditional variance equals omega plus alpha times lagged squared shock, gamma times its negative-shock contribution and beta times lagged variance. The arch fit uses percentages internally with Gaussian innovations. Forecasts return per-period decimal standard deviations at each lead. Inspect convergence, stationarity and residual diagnostics. |
| Filtered historical simulation | One-step VaR equals forecast volatility times the empirical confidence quantile of negative standardized residuals. Assumes stable filtered innovations. Refit at every origin. |
| EVT | Fit a generalized Pareto to excess losses over the empirical threshold quantile using maximum likelihood and fixed zero location. At least 20 nonconstant exceedances are required. Check threshold stability and declustering. Expected shortfall is infinite for shape at least one. |
| VaR backtesting | Pass realized **losses** and precomputed loss limits with the same horizon. A hit means loss strictly exceeds the limit. Kupiec tests frequency against 1−confidence. Christoffersen uses first-order hit transitions and combines independence and coverage. Undefined transition tests are omitted. Sparse or overlapping observations impair asymptotic inference. |
| Financial metrics | Empirical ES uses quantile plus mean positive excess divided by tail probability. Drawdown is positive peak-to-trough loss, including initial wealth one. Risk-free input is a decimal return per observation. Sharpe uses sample standard deviation. Sortino uses RMS negative excess over all observations. Ratios multiply by the square root of periods per year. |
| Covariance and portfolio | Ledoit–Wolf covariance scales by the specified number of periods, one by default. Portfolio maximizes historical arithmetic mean times periods, subject to nonnegative weights summing to one and volatility no greater than max_vol. Default 252-day annualization requires an annual decimal cap. Square-root scaling assumes stable, uncorrelated increments. No guarantee applies to realized risk. |
| `european` | Risk-neutral geometric Brownian motion with constant annualized volatility and continuously compounded annual risk-free rate. Maturity in years. Positive spot and strike in the same currency. No dividends. Use put=True for a put. Outputs discounted price and Monte Carlo standard error in that currency. |

## Drift and model risk

| Evidence | Interpretation |
| --- | --- |
| Feature KS, chi-square, PSI, RBF MMD, cross-validated classifier AUC | Marginal or joint changes in input distribution. Classifier and MMD p-values use label permutations with a plus-one correction. Exchangeable rows are required. MMD takes quadratic memory. |
| Label marginal test | A change in observed prevalence. Pure label shift additionally assumes stable feature conditionals given labels. |
| ADWIN on delayed bounded losses | A change in monitored stream mean. Investigate possible concept drift with labeled conditional analyses. Neither a feature test nor an error alarm establishes a change in the conditional law of the target. |
| One-sided CUSUM | Accumulation above a baseline loss and allowance. Resets after crossing the threshold. Choose controls with representative in-control data. |
| Fixed-probe dispersion | Instability across different fits on the same observations. Perturbation sensitivity instead changes the observations for a fixed model. |
| ECE and proper scoring losses | Monitor calibration with observed outcomes. Log loss and Brier also respond to discrimination and prevalence. |

Tests return statistic, p-value if defined, assumptions, optional effect, alpha and
a strict p < alpha decision. PSI uses reference quantile bins, infinite outer
edges and smoothed counts. It is descriptive. Chi-square rejects sparse expected
counts as unsupported. Choose a multiplicity correction before reviewing many
features. Repeated testing and serial dependence need separate treatment.

DeLong uses correlated AUC placements with half credit for ties. Degenerate
variance raises an error. Diebold–Mariano uses paired loss differences, a
Bartlett long-run variance through lag horizon−1, and a two-sided normal
approximation. Prefer sufficiently long stationary sequences. Percentile bootstrap
uses IID draws or circular blocks. Select block length for the dependence scale.
Sobol indices assume independent uniform inputs and a square-integrable scalar
response. Coordinate stress tests search a finite set of single-feature shocks.
They do not certify robustness to joint or unrestricted adversaries.

## Interpreting experiments

The benchmark uses the same folds and perturbations within a seed. The standard
deviation across seeds includes changes in IID split membership. Fold-level
loss intervals resample held-out zero-one loss or absolute error, conditional on
the fitted model. They are not confidence intervals for a CV winner. Subsets
repeat parent fold resource measurements. Perturbation size is a fraction of the
training standard deviation per numeric column. Restrict experiments to meaningful
inputs and use explicit scenarios for constrained or discrete populations.

Fit and inference durations use wall time. Classification inference includes both
labels and probabilities. Memory is peak Python-traced allocation during fit and
prediction. Native allocations, external data files, and process RSS can differ.
GPU peaks cover the current Torch CUDA allocator for known Torch-backed tabular
models only. Unmeasured fields are null. Model size approximates serialized
pickle bytes. First use can include imports or downloads. Warm backends before
timing if that cost is outside the experiment.
