# Component evidence and validation catalogue

Each entry lists the built-in wrapper name, its research or implementation reference and a first validation check. The compact citations point to the underlying method. Adaptations can differ from the original paper. Research maturity and Foldscope integration maturity are separate reviewer judgements. They carry no certification or guarantee of adoption.

Use `default_registry().describe(name)` to inspect the task, input, dependencies, wrapper limits and licence notes. See the [methods guide](statistics.md), [backend terms](backends.md) and [selected bibliography](references.bib). Cost and memory depend on implementation, hardware, data size and options.

| Wrapper | Reference | Independent check |
| --- | --- | --- |
| `mad` | Iglewicz & Hoaglin 1993 | Inspect zero MAD and tail flags against known events. |
| `isolation` | Liu et al. 2008 | Vary contamination and seed. Check alert precision. |
| `lof` | Breunig et al. 2000 | Check local density, feature scaling and neighbourhood sensitivity. |
| `median` | Little & Rubin 2019 | Mask observed cells by subgroup and check distribution distortion. |
| `mice` | van Buuren & Groothuis-Oudshoorn 2011 | Assess chain stability and sensitivity to missingness assumptions. |
| `missforest` | Stekhoven & Bühlmann 2012 | Measure held-out imputation error by data type. |
| `ordered` | Prokhorenkova et al. 2018 | Verify time order, singleton levels and unseen category treatment. |
| `robust` | Huber 1981 | Check training median, interquartile range and constant columns. |
| `yeo_johnson` | Yeo & Johnson 2000 | Check residual skew and train-only estimation of powers. |
| `elastic_net` | Zou & Hastie 2005 | Check selection frequency across folds and correlated features. |
| `mutual_info` | Kraskov et al. 2004 | Compare to permuted targets and vary neighbours. |
| `boruta` | Kursa & Rudnicki 2010 | Repeat shadow tests across seeds. Check correlated predictors. |
| `pca` | Pearson 1901 | Review retained variance and out-of-sample reconstruction. |
| `autoencoder` | Hinton & Salakhutdinov 2006 | Validate reconstruction on clean holdout rows and anomalies separately. |
| `umap` | McInnes et al. 2018 | Vary neighbours and seed. Check local trustworthiness. |
| `logistic` | Cox 1958 | Review log-odds linearity, separation and calibration. |
| `majority` | scikit-learn DummyClassifier | Compute mode on each training fold only. |
| `weighted_xgb` | Chen & Guestrin 2016 | Check cost weights, precision loss and post-weight calibration. |
| `lightgbm_classification` | Ke et al. 2017 | Check split support and leaf size on held-out data. |
| `catboost_classification` | Prokhorenkova et al. 2018 | Audit ordered statistics and unseen categories. |
| `tabicl_classification` | https://github.com/soda-inria/tabicl | Vary context, record weight hash and review calibration. |
| `tabdpt_classification` | https://arxiv.org/abs/2410.18164 | Review pretraining overlap, context sensitivity and empirical coverage. |
| `tabm_classification` | https://github.com/yandex-research/tabm | Check training curves, multiple seeds and ensemble width. |
| `ols` | Gauss 1809 | Check rank, residual dependence and heteroscedasticity. |
| `mean` | scikit-learn DummyRegressor | Compute the reference mean on training rows only. |
| `ridge` | Hoerl & Kennard 1970 | Compare shrinkage levels and conditioning within folds. |
| `gam` | Hastie & Tibshirani 1990 | Check smoothness, concurvity and extrapolation. |
| `gp` | Rasmussen & Williams 2006 | Review kernel assumptions and predictive interval calibration. |
| `quantile` | Koenker & Bassett 1978 | Check pinball loss, quantile crossings and empirical exceedances. |
| `lightgbm_regression` | Ke et al. 2017 | Check split support and leaf size on held-out data. |
| `catboost_regression` | Prokhorenkova et al. 2018 | Audit ordered statistics and unseen categories. |
| `tabicl_regression` | https://github.com/soda-inria/tabicl | Vary context, record weight hash and review calibration. |
| `tabdpt_regression` | https://arxiv.org/abs/2410.18164 | Review pretraining overlap, context sensitivity and empirical coverage. |
| `tabm_regression` | https://github.com/yandex-research/tabm | Check training curves, multiple seeds and ensemble width. |
| `cox` | Cox 1972 | Check proportional hazards, censoring and concordance. |
| `hdbscan` | Campello et al. 2013 | Assess noise fraction and stability under resampling. |
| `lightgcn` | He et al. 2020 | Check cold start and rank held-out interactions. |
| `lightgbm_forecast` | Ke et al. 2017 | Check split support and leaf size on held-out data. |
| `autoarima_forecast` | Hyndman & Khandakar 2008 | Check residual autocorrelation and rolling forecast error. |
| `chronos_forecast` | https://huggingface.co/amazon/chronos-bolt-tiny | Check cutoff, long horizons and pretraining overlap. |
| `bvar` | Litterman 1986 | Check stability and prior sensitivity. |
| `gjr` | Glosten, Jagannathan & Runkle 1993 | Inspect standardised residuals and tail exceedances. |
| `platt` | Platt 1999 | Check sigmoid fit and holdout log loss. |
| `isotonic` | Zadrozny & Elkan 2002 | Review calibration sample size and tied scores. |
| `temperature` | Guo et al. 2017 | Evaluate log loss on a second holdout. |
| `conformal` | Lei et al. 2018 | Assess exchangeability and marginal coverage. |
| `adaptive` | Gibbs & Candès 2021 | Track sequential misses and step size under drift. |
| `ensemble` | Lakshminarayanan et al. 2017 | Check member diversity and empirical calibration. |
| `loss` | Bifet & Gavaldà 2007, Page 1954 | Review boundedness and false alarm frequency. |
| `outcomes` | Guo et al. 2017 | Separate prevalence, proper loss and reliability changes. |
| `instability` | Breiman 1996 | Use identical probe rows across independent fits. |
| `ks` | Massey 1951 | Review independence, ties and familywise error. |
| `chi_square` | Pearson 1900 | Check minimum expected counts and population overlap. |
| `psi` | Siddiqi 2006 | Vary binning and smoothing. Descriptive statistic only. |
| `shift` | Gretton et al. 2012 | Check kernel bandwidth or classifier power and exchangeability. |
| `double_ml` | Chernozhukov et al. 2018 | Audit confounding, identification, overlap and cross-fitting. |
| `stl` | Cleveland et al. 1990 | Inspect season and edge effects. Retrospective use only. |
| `featuretools` | Kanter & Veeramachaneni 2015 | Check join cardinality and entity cutoffs. |
| `tsfresh` | Christ et al. 2018 | Check per-entity cutoffs and nested selection. |
| `permutation` | Breiman 2001 | Vary seeds and examine correlated feature groups. |
| `ale` | Apley & Zhu 2020 | Inspect bin support and stability. |
| `shap` | Lundberg & Lee 2017 | Review background distribution and attribution additivity. |
| `ig` | Sundararajan et al. 2017 | Check baseline sensitivity and completeness. |
| `ebm` | Lou et al. 2013 | Measure surrogate fidelity on disjoint samples. |
| `dice` | Mothilal et al. 2020 | Check feasibility, immutable features and valid ranges. |
| `tabddpm` | Kotelnikov et al. 2023 | Evaluate utility, fidelity and disclosure risk separately. |
| `autogluon` | Erickson et al. 2020 | Benchmark on an external holdout and track wall time. |
