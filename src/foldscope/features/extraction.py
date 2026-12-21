"""Feature extraction on explicitly bounded histories."""

from typing import Any

import pandas as pd

from ..core.base import ContractError, require


def time_features(
    history: pd.DataFrame, entity: str, time: str, value: str, cutoff: Any
) -> pd.DataFrame:
    ts = require("tsfresh", "extraction")
    sample = history.loc[history[time] <= cutoff, [entity, time, value]]
    if sample.empty or sample.duplicated([entity, time]).any():
        raise ContractError("Need unique entity timestamps up to cutoff")
    return ts.extract_features(
        sample,
        column_id=entity,
        column_sort=time,
        column_value=value,
        default_fc_parameters=ts.feature_extraction.MinimalFCParameters(),
        n_jobs=0,
        disable_progressbar=True,
    )


def relational(
    entities: pd.DataFrame, events: pd.DataFrame, key: str, time: str, cutoff: Any
) -> tuple[pd.DataFrame, list[str]]:
    """Depth-one aggregations from a timestamped child table to a static parent."""
    ft = require("featuretools", "extraction")
    if "_row" in events or entities[key].duplicated().any():
        raise ContractError("Check key and reserved _row")
    sample = events.loc[events[time] <= cutoff].drop(columns=time).copy()
    if sample.empty:
        raise ContractError("No events before cutoff")
    es = ft.EntitySet(id="history")
    es = es.add_dataframe(dataframe_name="entities", dataframe=entities.copy(), index=key)
    es = es.add_dataframe(dataframe_name="events", dataframe=sample, index="_row", make_index=True)
    es = es.add_relationship("entities", key, "events", key)
    values, definitions = ft.dfs(
        entityset=es,
        target_dataframe_name="entities",
        agg_primitives=["mean", "count", "sum"],
        trans_primitives=[],
        max_depth=1,
        n_jobs=1,
    )
    return values, [d.get_name() for d in definitions]
