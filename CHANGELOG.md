# Changelog

## Unreleased

- Added local experiment records, review policies, dataset diagnostics, holdout charts and HTML/PDF reports.
- Added configuration scopes, resource estimates, warning controls, pipeline inspection, environment diagnostics and technical references.
- Retired the restricted tabular backend. New TabM and TabDPT wrappers join TabICL and Chronos as experimental integrations.
- Changed pretrained fitting to require locally verified files and disabled implicit downloads.
- Refit previously serialized pipelines from trusted specifications and review renamed backend options before migrating. Older pickles do not contain the new resource metadata.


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
