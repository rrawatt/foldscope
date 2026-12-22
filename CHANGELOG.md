# Changelog

## Unreleased

- Added optional import checks and actionable pip guidance for missing backends.
- Enabled CPython 3.14 core and forecasting installs while reserving hmmlearn
  and ruptures for Python 3.12–3.13.
- Normalised small probability roundoff in float64, stabilised binary calibration,
  and added XGBoost feature precision diagnostics.

## 1.0.0

First source release. Introduces the component registry, cloneable supervised pipelines,
forecasting and financial workflows, paired experiments, model risk diagnostics and
optional integrations. See [verification](docs/verification.md) for release checks
and [backend notes](docs/backends.md) for the supported subsets.
