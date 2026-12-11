"""Study-level helpers used by the Colab notebook."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .table1 import table1


def one_episode_per_patient(df: pd.DataFrame, patient_col: str, order_col: str, keep: str = "first") -> pd.DataFrame:
    """Keep one row per patient: the lowest ('first') or highest ('last') value of order_col."""
    d = df.sort_values(order_col, ascending=(keep == "first"))
    return d.drop_duplicates(patient_col, keep="first").sort_values(order_col).reset_index(drop=True)


def pick_variables(df: pd.DataFrame, group: str, skip: list[str] = (), max_missing: float = 0.6) -> tuple[list[str], list[str]]:
    """Variables usable for a group comparison; returns (kept, [reasons for the skipped])."""
    kept, why = [], []
    for c in df.columns:
        if c == group or c in skip:
            continue
        if df[c].nunique(dropna=True) < 2:
            why.append(f"{c}: constant/empty")
        elif df[c].isna().mean() > max_missing:
            why.append(f"{c}: {df[c].isna().mean():.0%} missing")
        else:
            kept.append(c)
    return kept, why


def table1_fdr(df: pd.DataFrame, group: str, variables: list[str]) -> pd.DataFrame:
    """Table 1 plus a Benjamini-Hochberg adjusted p-value column."""
    t = table1(df, group, variables)
    p = pd.to_numeric(t["p-value"].replace("<0.001", "0.0005"), errors="coerce")
    adj = pd.Series(np.nan, index=t.index)
    ok = p.notna()
    if ok.sum():
        adj[ok] = multipletests(p[ok], method="fdr_bh")[1]
    t["p (FDR-adjusted)"] = adj.map(lambda x: "" if pd.isna(x) else ("<0.001" if x < 0.001 else f"{x:.3f}"))
    return t


def events_per_predictor(n_events: int, n_nonevents: int, n_predictors: int) -> str:
    epv = min(n_events, n_nonevents) / max(n_predictors, 1)
    if epv < 10:
        return f"WARNING: only {epv:.1f} events per predictor (10+ recommended). Treat as exploratory."
    return f"{epv:.1f} events per predictor."
