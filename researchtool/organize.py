"""Turn a human-formatted Excel sheet (description rows, sub-headers, coding notes) into an analysis-ready table.

Typical messy layout handled here:
    row 1: long descriptions / group banners ("Demographics", "Lab results at admission")
    row 2: more description or coding notes ("1=male, 0=female", "yes/no")
    row 3: real column names
    row 4+: data
The detector only *proposes*; every decision can be overridden by the caller (the organizer agent does this
after looking at `inspect_sheet`).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from .clean import normalize_name

_YESNO = {"yes", "no", "y", "n", "true", "false"}


@dataclass
class Layout:
    header_rows: list[int]          # 0-based row indexes (in the raw sheet) used to build column names
    note_rows: list[int]            # rows that hold descriptions/coding notes (searched for codebook hints)
    data_start: int                 # first data row (0-based)
    codebook: dict[str, dict] = field(default_factory=dict)  # column -> {code: label}
    columns: list[str] = field(default_factory=list)
    log: list[str] = field(default_factory=list)


def read_raw(path: str, sheet: int | str = 0) -> pd.DataFrame:
    if str(path).lower().endswith((".csv", ".txt")):
        return pd.read_csv(path, header=None, dtype=object)
    return pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)


def _is_num(v: object) -> bool:
    try:
        float(str(v).replace(",", "."))
        return True
    except ValueError:
        return False


def _row_is_dataish(row: pd.Series) -> float:
    """Share of non-empty cells that look like data values (numbers, dates, short codes), not prose."""
    vals = [v for v in row if pd.notna(v) and str(v).strip() != ""]
    if not vals:
        return 0.0
    ok = 0
    for v in vals:
        s = str(v).strip()
        if _is_num(s) or isinstance(v, (pd.Timestamp,)) or re.fullmatch(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}.*", s):
            ok += 1
        elif len(s) <= 12 and "=" not in s and "/" not in s and " " not in s.strip():
            ok += 0.5  # short single token, e.g. 'M', 'Yes' — ambiguous, half credit
    return ok / len(vals)


def _looks_like_note(v: object) -> bool:
    if pd.isna(v):
        return False
    s = str(v).strip().lower()
    return bool(re.search(r"\d\s*[=:]\s*\w|\w\s*=\s*\d|\b(yes|no)\b\s*/|0\s*/\s*1|1\s*/\s*0|\bcode|\bcoded|\bunits?\b|\(", s))


def detect_layout(raw: pd.DataFrame, max_scan: int = 12) -> Layout:
    """Propose where headers, notes and data live."""
    n = min(max_scan, len(raw))
    # data starts at the first row from which the next few rows are all data-like
    data_start = 0
    for r in range(n):
        window = [_row_is_dataish(raw.iloc[i]) for i in range(r, min(r + 3, len(raw)))]
        if window and min(window) >= 0.6 and (r == 0 or _row_is_dataish(raw.iloc[r - 1]) < 0.6):
            data_start = r
            break
    else:
        data_start = 1
    above = list(range(data_start))
    lay = Layout(header_rows=[], note_rows=[], data_start=data_start)
    if not above:
        lay.header_rows = []  # no header at all
        lay.log.append("No header rows found; columns will be named col_1, col_2, ...")
        return lay
    # the row directly above data is the column-name row; earlier rows are descriptions/notes
    lay.header_rows = [above[-1]]
    for r in above[:-1]:
        cells = raw.iloc[r]
        nonempty = cells.notna().sum()
        note_share = sum(_looks_like_note(v) for v in cells) / max(nonempty, 1)
        # a banner row (few cells, spanning groups) is context for names; a note row has coding hints
        (lay.note_rows if note_share >= 0.2 else lay.header_rows).append(r)
    lay.header_rows.sort()
    lay.note_rows.sort()
    lay.log.append(f"Detected header row(s) {lay.header_rows}, note row(s) {lay.note_rows}, data from row {data_start}")
    return lay


# ---- codebook parsing ---------------------------------------------------------------------------------

_PAIR_CODE_FIRST = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*[=:\-–]\s*([A-Za-z][A-Za-z _/]*?)(?=\s*[,;/)\n]|\s+-?\d+\s*[=:\-–]|$)")
_PAIR_LABEL_FIRST = re.compile(r"([A-Za-z][A-Za-z _]*?)\s*[=:]\s*(-?\d+(?:\.\d+)?)(?![\d.])")
_POSITIONAL = re.compile(r"(\d+(?:\s*/\s*\d+)+)\s*(?:=|:|for|-|–|means?|is|are)?\s*([A-Za-z][A-Za-z ]*(?:\s*/\s*[A-Za-z][A-Za-z ]*)+)", re.I)


def parse_codebook_text(text: str) -> dict[str, str]:
    """'1=male, 0=female' | 'male=1 female=0' | '0/1 for female/male' | 'yes/no' -> {code: label}."""
    if not text or pd.isna(text):
        return {}
    t = str(text)
    m = _POSITIONAL.search(t)
    if m:
        codes = [c.strip() for c in m.group(1).split("/")]
        labels = [l.strip().title() for l in m.group(2).split("/")]
        if len(codes) == len(labels):
            return dict(zip(codes, labels))
    pairs = {c.strip(): l.strip().title() for c, l in _PAIR_CODE_FIRST.findall(t)}
    if len(pairs) >= 2:
        return pairs
    pairs = {c.strip(): l.strip().title() for l, c in _PAIR_LABEL_FIRST.findall(t)}
    if len(pairs) >= 2:
        return pairs
    return {}


def _build_names(raw: pd.DataFrame, rows: list[int]) -> list[str]:
    if not rows:
        return [f"col_{i + 1}" for i in range(raw.shape[1])]
    grid = raw.iloc[rows].copy()
    grid = grid.ffill(axis=1) if len(rows) > 1 else grid  # merged banner cells span columns to the right
    names = []
    for j in range(raw.shape[1]):
        parts = []
        for r in range(len(rows)):
            v = grid.iloc[r, j]
            if pd.notna(v) and str(v).strip():
                s = str(v).strip()
                if not parts or parts[-1].lower() != s.lower():
                    parts.append(s)
        # when several rows exist, the last (column-name) row is what we want; banners only disambiguate dupes
        names.append(parts[-1] if parts else f"col_{j + 1}")
    return names


def organize(raw: pd.DataFrame, layout: Layout | None = None, codebook: dict[str, dict] | None = None,
             drop_cols: list[str] | None = None) -> tuple[pd.DataFrame, Layout]:
    """Apply a layout (detected or overridden) and decode value labels. Returns (tidy df, layout with log).

    `codebook` overrides/extends hints found in note rows: {column_name: {code: label}}.
    """
    lay = layout or detect_layout(raw)
    names = _build_names(raw, lay.header_rows)
    # make names unique using the banner (first header row) as a prefix, else numeric suffix
    norm = [normalize_name(n) for n in names]
    seen: dict[str, int] = {}
    final = []
    for n in norm:
        seen[n] = seen.get(n, 0) + 1
        final.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    lay.columns = final

    df = raw.iloc[lay.data_start:].reset_index(drop=True).copy()
    df.columns = final
    df = df.dropna(how="all").dropna(axis=1, how="all")
    lay.log.append(f"Built {len(final)} column names; {len(df)} data rows")

    # codebook: note rows + column-name text itself ("Sex (1=male, 0=female)")
    book: dict[str, dict] = {}
    for j, col in enumerate(final):
        texts = [raw.iloc[r, j] for r in lay.note_rows] + [raw.iloc[r, j] for r in lay.header_rows]
        for t in texts:
            cb = parse_codebook_text(t)
            if cb:
                book[col] = cb
                break
    for col, cb in (codebook or {}).items():
        book[normalize_name(col)] = {str(k): v for k, v in cb.items()}

    for col, cb in book.items():
        if col not in df.columns:
            continue
        s = df[col]
        keys = {str(k).strip().lower(): v for k, v in cb.items()}
        def decode(v):
            if pd.isna(v):
                return v
            k = str(v).strip().lower()
            if _is_num(k) and float(k.replace(",", ".")) == int(float(k.replace(",", "."))):
                k = str(int(float(k.replace(",", "."))))
            return keys.get(k, v)
        before = s.astype("string").str.strip().str.lower().dropna().unique()
        out = s.map(decode)
        changed = int((out.astype("string") != s.astype("string")).fillna(False).sum())
        lay.codebook[col] = cb
        if changed:
            df[col] = out
            lay.log.append(f"'{col}': decoded {changed} value(s) using {cb}")
        else:
            lay.log.append(f"'{col}': codebook {cb} found but values already labelled")
    if drop_cols:
        df = df.drop(columns=[normalize_name(c) for c in drop_cols if normalize_name(c) in df.columns])
    return df, lay


def inspect_sheet(raw: pd.DataFrame, rows: int = 12, width: int = 14) -> str:
    """Compact text preview for the agent: first rows with 0-based indexes, plus the proposed layout."""
    lay = detect_layout(raw)
    lines = [f"shape={raw.shape}", f"proposed: header_rows={lay.header_rows} note_rows={lay.note_rows} data_start={lay.data_start}", ""]
    for i in range(min(rows, len(raw))):
        cells = [("" if pd.isna(v) else str(v))[:28] for v in raw.iloc[i, :width]]
        lines.append(f"[{i:>2}] " + " | ".join(cells))
    return "\n".join(lines)
