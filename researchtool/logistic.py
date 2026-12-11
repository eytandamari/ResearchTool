"""Logistic regression helpers for small clinical samples."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _design(df: pd.DataFrame, predictors: list[str], ref: dict[str, str] | None = None) -> pd.DataFrame:
    X = pd.DataFrame(index=df.index)
    for p in predictors:
        s = df[p]
        if pd.api.types.is_numeric_dtype(s):
            X[p] = s.astype(float)
        else:
            levels = sorted(s.dropna().unique())
            base = (ref or {}).get(p, "No" if "No" in levels else levels[0])
            for l in levels:
                if l != base:
                    X[f"{p}[{l}]"] = (s == l).astype(float).where(s.notna())
    return X


def logit_or(df: pd.DataFrame, outcome_col: str, event: str, predictors: list[str],
             ref: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict]:
    """Fit logit(outcome==event) ~ predictors on complete cases. Returns (OR table, fit info).
    Uses a Haldane-Anscombe 0.5 correction for 2x2 predictors with a zero cell (complete separation)."""
    y = (df[outcome_col] == event).astype(float).where(df[outcome_col].notna())
    X = _design(df, predictors, ref)
    d = pd.concat([y.rename("_y"), X], axis=1).dropna()
    info = {"n": len(d), "events": int(d["_y"].sum()), "predictors": list(X.columns)}
    rows = []
    # zero-cell guard for a single binary predictor
    if X.shape[1] == 1 and set(d[X.columns[0]].unique()) <= {0.0, 1.0}:
        ct = pd.crosstab(d[X.columns[0]], d["_y"]).reindex(index=[0.0, 1.0], columns=[0.0, 1.0], fill_value=0)
        if (ct.values == 0).any():
            a, b, c, e = (ct.values + 0.5).ravel()  # exposed-event=d, ...
            or_ = (ct.loc[1.0, 1.0] + .5) * (ct.loc[0.0, 0.0] + .5) / ((ct.loc[1.0, 0.0] + .5) * (ct.loc[0.0, 1.0] + .5))
            se = np.sqrt((1 / (ct.values + .5)).sum())
            lo, hi = np.exp(np.log(or_) + np.array([-1.96, 1.96]) * se)
            from scipy.stats import fisher_exact
            p = fisher_exact(ct.values)[1]
            info["note"] = "zero cell: Haldane-Anscombe corrected OR; p = Fisher exact"
            return pd.DataFrame([{"term": X.columns[0], "OR": or_, "CI low": lo, "CI high": hi, "p": p}]), info
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.Logit(d["_y"], sm.add_constant(d[X.columns])).fit(disp=0, maxiter=200)
    bad = (not fit.mle_retvals.get("converged", True)) or not np.isfinite(fit.bse).all() or (fit.bse > 20).any()
    if bad:
        info["note"] = "did not converge: predictor (nearly) separates the groups; no valid odds ratio"
        return pd.DataFrame([{"term": t, "OR": np.nan, "CI low": np.nan, "CI high": np.nan, "p": np.nan} for t in X.columns]), info
    ci = np.exp(fit.conf_int())
    for t in X.columns:
        rows.append({"term": t, "OR": float(np.exp(fit.params[t])), "CI low": float(ci.loc[t, 0]),
                     "CI high": float(ci.loc[t, 1]), "p": float(fit.pvalues[t])})
    info["aic"] = float(fit.aic)
    info["pseudo_r2"] = float(fit.prsquared)
    return pd.DataFrame(rows), info
