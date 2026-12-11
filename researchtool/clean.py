"""Organize messy tabular data and record every change in a cleaning log."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "missing", "unknown", "-", "--", "?"}
YES = {"yes", "y", "true", "t", "1", "positive", "pos", "present"}
NO = {"no", "n", "false", "f", "0", "negative", "neg", "absent"}
SEX_MAP = {"m": "Male", "male": "Male", "man": "Male", "f": "Female", "female": "Female", "woman": "Female"}

# Plausibility ranges, matched against normalized column names. Flagged, never deleted.
RANGES = {
    "age": (0, 120),
    "weight": (0.3, 400),
    "height": (20, 250),
    "bmi": (8, 80),
}


@dataclass
class CleaningReport:
    log: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    types: dict[str, str] = field(default_factory=dict)

    def add(self, msg: str) -> None:
        self.log.append(msg)

    def flag(self, msg: str) -> None:
        self.flags.append(msg)

    def __str__(self) -> str:
        out = ["CLEANING LOG"] + [f"  - {m}" for m in self.log]
        if self.flags:
            out += ["REVIEW THESE (not changed)"] + [f"  ! {m}" for m in self.flags]
        out += ["VARIABLE TYPES"] + [f"  {k}: {v}" for k, v in self.types.items()]
        return "\n".join(out)


def normalize_name(name: object) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    if not s:
        s = "unnamed"
    return "v_" + s if s[0].isdigit() else s


def _norm_strings(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)


def _to_numeric_if_mostly(s: pd.Series, thresh: float = 0.9) -> pd.Series | None:
    txt = _norm_strings(s).str.replace(",", ".", regex=False)  # decimal comma
    txt = txt.str.replace(r"^([<>]=?)\s*", "", regex=True)  # "<5" -> 5
    num = pd.to_numeric(txt, errors="coerce")
    present = s.notna().sum()
    if present and num.notna().sum() / present >= thresh:
        return num
    return None


def clean_data(df: pd.DataFrame, id_col: str | None = None, cluster_col: str | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    """Return (tidy dataframe, report). Never drops rows except exact duplicates (logged)."""
    rep = CleaningReport()
    df = df.copy()

    # drop fully empty rows/cols
    n0 = len(df)
    df = df.dropna(how="all")
    if len(df) < n0:
        rep.add(f"Removed {n0 - len(df)} completely empty row(s)")
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        df = df.drop(columns=empty_cols)
        rep.add(f"Removed {len(empty_cols)} completely empty column(s): {empty_cols}")

    # column names
    new = [normalize_name(c) for c in df.columns]
    seen: dict[str, int] = {}
    uniq = []
    for n in new:
        seen[n] = seen.get(n, 0) + 1
        uniq.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    renamed = {o: n for o, n in zip(df.columns, uniq) if o != n}
    if renamed:
        rep.add(f"Renamed {len(renamed)} column(s): " + ", ".join(f"{o!r}->{n}" for o, n in renamed.items()))
    df.columns = uniq
    if id_col:
        id_col = normalize_name(id_col)

    # exact duplicate rows
    dups = df.duplicated().sum()
    if dups:
        df = df.drop_duplicates()
        rep.add(f"Removed {dups} exact duplicate row(s)")
    if id_col and id_col in df.columns:
        d = df[id_col].dropna().duplicated().sum()
        if d:
            rep.flag(f"{d} repeated value(s) in ID column '{id_col}'")

    # per-column cleanup
    for col in df.columns:
        s = df[col]
        if s.dtype == object or pd.api.types.is_string_dtype(s):
            was_text = df[col].map(lambda v: isinstance(v, str)).any()
            s = _norm_strings(s)
            miss = s.str.lower().isin(MISSING_TOKENS)
            if miss.any():
                rep.add(f"'{col}': {int(miss.sum())} placeholder value(s) (NA, '-', ...) set to missing")
            s = s.mask(miss)
            if col != id_col:
                num = _to_numeric_if_mostly(s)
                if num is not None:
                    bad = s.notna() & num.isna()
                    if bad.any():
                        rep.flag(f"'{col}': non-numeric entries set to missing: {sorted(set(s[bad]))[:5]}")
                    if was_text:
                        rep.add(f"'{col}': converted text to numbers")
                    s = num
                else:
                    low = s.str.lower()
                    vals = set(low.dropna().unique())
                    if vals and vals <= (YES | NO) and not vals <= {"0", "1"}:
                        s = low.map(lambda v: pd.NA if pd.isna(v) else ("Yes" if v in YES else "No")).astype("string")
                        rep.add(f"'{col}': standardized to Yes/No")
                    elif vals and vals <= set(SEX_MAP):
                        s = low.map(lambda v: pd.NA if pd.isna(v) else SEX_MAP[v]).astype("string")
                        rep.add(f"'{col}': standardized to Male/Female")
                    else:
                        # unify case variants of the same category ("urban","Urban ")
                        canon = s.dropna().groupby(s.dropna().str.lower()).agg(lambda x: x.value_counts().index[0])
                        mapped = s.str.lower().map(canon)
                        if (mapped.dropna() != s.dropna()).any():
                            rep.add(f"'{col}': merged case/spacing variants of categories")
                            s = mapped.astype("string")
        df[col] = s

    # plausibility flags and type inference
    for col in df.columns:
        s = df[col]
        for key, (lo, hi) in RANGES.items():
            if (col == key or col.startswith(key + "_") or col.endswith("_" + key)) and not re.search(r"percentile|zscore|z_score|_pct", col) and pd.api.types.is_numeric_dtype(s):
                out = s[(s < lo) | (s > hi)]
                if len(out):
                    rep.flag(f"'{col}': {len(out)} value(s) outside {lo}-{hi} (rows {list(out.index[:5])})")
        if col == id_col:
            rep.types[col] = "id"
        elif pd.api.types.is_numeric_dtype(s):
            nun = s.nunique(dropna=True)
            rep.types[col] = "binary" if nun == 2 else ("categorical" if nun <= 5 and nun <= len(s.dropna()) / 2 and (s.dropna() % 1 == 0).all() else "continuous")
        else:
            nun = s.nunique(dropna=True)
            rep.types[col] = "binary" if nun == 2 else ("categorical" if nun <= 10 else "text")

    if cluster_col and normalize_name(cluster_col) in df.columns:
        c = df[normalize_name(cluster_col)]
        rep.flag(f"{len(df)} rows come from {c.nunique()} unique '{normalize_name(cluster_col)}' values: repeated "
                 f"episodes per patient are NOT independent; use patient-level data or clustered methods")
    for col in df.columns:
        s = df[col]
        if col != id_col and pd.api.types.is_numeric_dtype(s) and s.notna().any() and set(s.dropna().unique()) == {1}:
            rep.flag(f"'{col}': only the value 1 appears and the rest is blank; blanks may mean No/not done (confirm before filling)")

    for col in df.columns:
        if col != id_col and df[col].notna().any() and df[col].nunique(dropna=True) == 1 and not (
                pd.api.types.is_numeric_dtype(df[col]) and set(df[col].dropna().unique()) == {1}):
            rep.flag(f"'{col}': constant (always {df[col].dropna().iloc[0]!s}); cannot be analysed as a comparison")

    # missingness summary
    miss = df.isna().mean()
    for col, frac in miss[miss > 0.2].items():
        rep.flag(f"'{col}': {frac:.0%} missing")

    return df, rep
