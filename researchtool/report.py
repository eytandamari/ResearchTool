"""Before/after workbook: shows exactly how a sheet was reorganized."""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .clean import CleaningReport
from .organize import Layout

HDR = PatternFill("solid", fgColor="FFE699")    # header / banner rows
NOTE = PatternFill("solid", fgColor="F4B183")   # coding-note rows
DATA = PatternFill("solid", fgColor="E2EFDA")
CHG = PatternFill("solid", fgColor="BDD7EE")
BOLD = Font(bold=True)


def _put(ws, r, c, v, fill=None, bold=False):
    cell = ws.cell(row=r, column=c, value=None if (v is None or (not isinstance(v, str) and pd.isna(v))) else v)
    if fill:
        cell.fill = fill
    if bold:
        cell.font = BOLD
    return cell


def write_change_report(path: str, raw: pd.DataFrame, lay: Layout, organized: pd.DataFrame, final: pd.DataFrame,
                        rep: CleaningReport, blank_means: str = "not done", preview_rows: int = 25) -> None:
    wb = Workbook()

    # 1. Original, colour-coded
    ws = wb.active
    ws.title = "1_Original_colour_coded"
    ws["A1"] = "Legend:"; ws["A1"].font = BOLD
    _put(ws, 1, 2, "yellow = header/banner row (merged into the column name)", HDR)
    _put(ws, 1, 6, "orange = coding-note row (turned into labels, removed from data)", NOTE)
    _put(ws, 1, 11, "green = patient data", DATA)
    off = 2
    for i in range(min(preview_rows, len(raw))):
        fill = HDR if i in lay.header_rows else NOTE if i in lay.note_rows else DATA if i >= lay.data_start else None
        _put(ws, off + i, 1, f"row {i + 1}", bold=True)
        for j in range(raw.shape[1]):
            _put(ws, off + i, j + 2, raw.iloc[i, j], fill)
    ws.freeze_panes = "B3"

    # 2. Column map
    ws = wb.create_sheet("2_Column_map")
    heads = ["#", "Original header (banner)", "Original sub-header", "Original coding note", "New name", "Type",
             "Decoded as", "Missing %", "Comment"]
    for c, h in enumerate(heads, 1):
        _put(ws, 1, c, h, HDR, True)
    r = 2
    for j, name in enumerate(lay.columns):
        cells = [raw.iloc[i, j] if i < len(raw) else None for i in range(lay.data_start)]
        banner = raw.iloc[lay.header_rows[0], j] if lay.header_rows else None
        sub = raw.iloc[lay.header_rows[1], j] if len(lay.header_rows) > 1 else None
        note = raw.iloc[lay.note_rows[0], j] if lay.note_rows else None
        if name not in final.columns:
            _put(ws, r, 1, j + 1); _put(ws, r, 2, banner); _put(ws, r, 3, sub); _put(ws, r, 4, note)
            _put(ws, r, 5, name); _put(ws, r, 9, "REMOVED: column is completely empty")
            r += 1
            continue
        cb = lay.codebook.get(name)
        comment = ""
        if name in final.columns and "findings" in name:
            comment = f"blank = {blank_means} (left empty, not filled with No)"
        if isinstance(note, str) and not cb and note.strip():
            comment = "NOT decoded: ambiguous note, please confirm"
        for c, v in enumerate([j + 1, banner, sub, note, name, rep.types.get(name, ""),
                               "; ".join(f"{k}={v}" for k, v in cb.items()) if cb else "",
                               round(float(final[name].isna().mean()) * 100, 1), comment], 1):
            _put(ws, r, c, v, CHG if c == 5 else None)
        r += 1
    for c, w in enumerate([5, 24, 22, 40, 44, 12, 50, 10, 48], 1):
        ws.column_dimensions[get_column_letter(c)].width = w
    ws.freeze_panes = "A2"

    # 3. Before vs after for changed columns (first 12 patients)
    ws = wb.create_sheet("3_Before_vs_After")
    shown = [c for c in final.columns if c in lay.codebook][:12]
    c0 = 1
    for name in shown:
        j = lay.columns.index(name)
        _put(ws, 1, c0, f"{name} (before)", HDR, True)
        _put(ws, 1, c0 + 1, f"{name} (after)", CHG, True)
        for i in range(12):
            _put(ws, 2 + i, c0, raw.iloc[lay.data_start + i, j])
            _put(ws, 2 + i, c0 + 1, final[name].iloc[i])
        ws.column_dimensions[get_column_letter(c0)].width = 16
        ws.column_dimensions[get_column_letter(c0 + 1)].width = 16
        c0 += 3
    ws.freeze_panes = "A2"

    # 4. Tidy data
    ws = wb.create_sheet("4_Tidy_data")
    for c, name in enumerate(final.columns, 1):
        _put(ws, 1, c, name, CHG, True)
    for i in range(len(final)):
        for c, name in enumerate(final.columns, 1):
            _put(ws, 2 + i, c, final[name].iloc[i])
    ws.freeze_panes = "C2"

    # 5. Log
    ws = wb.create_sheet("5_Log_and_review")
    _put(ws, 1, 1, "What was done", HDR, True); _put(ws, 1, 2, "Please review", HDR, True)
    for i, m in enumerate(lay.log + rep.log):
        _put(ws, 2 + i, 1, m)
    for i, m in enumerate(rep.flags):
        _put(ws, 2 + i, 2, m)
    ws.column_dimensions["A"].width = 90; ws.column_dimensions["B"].width = 110
    wb.save(path)
