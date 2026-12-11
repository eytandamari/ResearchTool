"""Table 1: descriptive statistics by group with automatically chosen tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _fmt_p(p: float) -> str:
    if p is None or np.isnan(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _continuous_test(groups: list[pd.Series]) -> tuple[float, str]:
    groups = [g.dropna() for g in groups]
    if any(len(g) < 2 for g in groups):
        return np.nan, "n/a"
    normal = all(len(g) >= 3 and (len(g) > 50 or stats.shapiro(g).pvalue >= 0.05) for g in groups)
    if len(groups) == 2:
        if normal:
            return stats.ttest_ind(*groups, equal_var=False).pvalue, "Welch t-test"
        return stats.mannwhitneyu(*groups).pvalue, "Mann-Whitney U"
    if normal:
        return stats.f_oneway(*groups).pvalue, "ANOVA"
    return stats.kruskal(*groups).pvalue, "Kruskal-Wallis"


def _categorical_test(x: pd.Series, g: pd.Series) -> tuple[float, str]:
    ct = pd.crosstab(x, g)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, "n/a"
    if ct.shape == (2, 2):
        exp = stats.contingency.expected_freq(ct.values)
        if (exp < 5).any():
            return stats.fisher_exact(ct.values)[1], "Fisher exact"
        return stats.chi2_contingency(ct.values, correction=False)[1], "Chi-square"
    chi2, p, _, exp = stats.chi2_contingency(ct.values)
    return p, "Chi-square" + (" (some expected <5)" if (exp < 5).any() else "")


def table1(df: pd.DataFrame, group: str, variables: list[str] | None = None,
           types: dict[str, str] | None = None) -> pd.DataFrame:
    """Build Table 1. `types` maps column -> 'continuous'|'binary'|'categorical' (auto if omitted)."""
    variables = variables or [c for c in df.columns if c != group]
    levels = [l for l in df[group].dropna().unique()]
    try:
        levels = sorted(levels)
    except TypeError:
        pass
    rows = []
    hdr = {"Variable": "N", "Overall": str(len(df))}
    for l in levels:
        hdr[f"{group}={l}"] = str(int((df[group] == l).sum()))
    hdr.update({"p-value": "", "Test": "", "Missing": ""})
    rows.append(hdr)

    for v in variables:
        s = df[v]
        t = (types or {}).get(v)
        if t is None:
            t = "continuous" if pd.api.types.is_numeric_dtype(s) and s.nunique() > 5 else "categorical"
        miss = int(s.isna().sum())
        missing = f"{miss} ({miss / len(s):.0%})" if miss else ""
        if t == "continuous":
            parts = [s[df[group] == l] for l in levels]
            p, test = _continuous_test(parts)
            normal_like = test in ("Welch t-test", "ANOVA")

            def summ(x: pd.Series) -> str:
                x = x.dropna()
                if not len(x):
                    return ""
                if normal_like:
                    return f"{x.mean():.1f} ± {x.std():.1f}"
                return f"{x.median():.1f} [{x.quantile(.25):.1f}–{x.quantile(.75):.1f}]"
            label = f"{v}, " + ("mean ± SD" if normal_like else "median [IQR]")
            row = {"Variable": label, "Overall": summ(s)}
            row.update({f"{group}={l}": summ(pt) for l, pt in zip(levels, parts)})
            row.update({"p-value": _fmt_p(p), "Test": test, "Missing": missing})
            rows.append(row)
        else:
            p, test = _categorical_test(s, df[group])
            cats = [c for c in s.dropna().unique()]
            try:
                cats = sorted(cats)
            except TypeError:
                pass
            if t == "binary" and len(cats) == 2:
                # show the "positive" level only
                pos = "Yes" if "Yes" in cats else cats[-1]
                cats_show = [pos]
            else:
                cats_show = cats
            first = True
            for c in cats_show:
                def cnt(mask: pd.Series) -> str:
                    sub = s[mask]
                    n = sub.notna().sum()
                    return f"{int((sub == c).sum())} ({(sub == c).sum() / n:.1%})" if n else ""
                label = f"{v}, n (%)" if t == "binary" else (f"{v}, n (%)" if first else "")
                row = {"Variable": label if t == "binary" else f"  {c}", "Overall": cnt(pd.Series(True, index=s.index))}
                if t != "binary" and first:
                    rows.append({"Variable": f"{v}, n (%)", "Overall": "", **{f"{group}={l}": "" for l in levels},
                                 "p-value": _fmt_p(p), "Test": test, "Missing": missing})
                    p = np.nan; test = ""; missing = ""
                    row["Variable"] = f"  {c}"
                row.update({f"{group}={l}": cnt(df[group] == l) for l in levels})
                if t == "binary":
                    row.update({"p-value": _fmt_p(p), "Test": test, "Missing": missing})
                else:
                    row.update({"p-value": "", "Test": "", "Missing": ""})
                rows.append(row)
                first = False
    return pd.DataFrame(rows).fillna("")
