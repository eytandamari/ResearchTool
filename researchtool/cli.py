import argparse
import json
from pathlib import Path

import nbformat as nbf
import pandas as pd

from .clean import clean_data
from .report import write_change_report
from .organize import detect_layout, inspect_sheet, organize, read_raw
from .notebook import build_notebook


def main() -> None:
    p = argparse.ArgumentParser(prog="researchtool", description="Organize data and build a Colab notebook")
    p.add_argument("data", help="CSV or Excel file")
    p.add_argument("--group", required=not any(x in __import__("sys").argv for x in ("--inspect", "--tidy-out", "--report-out")))
    p.add_argument("--outcome")
    p.add_argument("--id")
    p.add_argument("--patient-col", help="column identifying the patient when rows are episodes")
    p.add_argument("--question", default="")
    p.add_argument("--design", default="cohort")
    p.add_argument("--title", default="Study analysis")
    p.add_argument("-o", "--out", default="analysis.ipynb")
    p.add_argument("--inspect", action="store_true", help="only print the raw-sheet preview and proposed layout")
    p.add_argument("--sheet", default=0)
    p.add_argument("--header-rows", help="override, 0-based, e.g. 0,2")
    p.add_argument("--note-rows", help="override, 0-based, e.g. 1")
    p.add_argument("--data-start", type=int, help="override, 0-based first data row")
    p.add_argument("--codebook", help='JSON {"Sex": {"1": "Male", "0": "Female"}} (overrides/extends detected)')
    p.add_argument("--report-out", help="write a before/after workbook showing how the sheet was fixed")
    p.add_argument("--tidy-out", help="write the organized+cleaned table and codebook to this .xlsx and stop")
    a = p.parse_args()
    path = Path(a.data)
    sheet = int(a.sheet) if str(a.sheet).isdigit() else a.sheet
    raw_sheet = read_raw(str(path), sheet)
    if a.inspect:
        print(inspect_sheet(raw_sheet))
        return
    lay = detect_layout(raw_sheet)
    ints = lambda v: [int(x) for x in v.split(",") if x != ""]
    if a.header_rows is not None:
        lay.header_rows = ints(a.header_rows)
    if a.note_rows is not None:
        lay.note_rows = ints(a.note_rows)
    if a.data_start is not None:
        lay.data_start = a.data_start
    tidy, lay = organize(raw_sheet, lay, json.loads(a.codebook) if a.codebook else None)
    print("ORGANIZER\n  " + "\n  ".join(lay.log) + "\n")
    df, rep = clean_data(tidy, id_col=a.id, cluster_col=a.patient_col)
    print(rep)
    if a.report_out:
        write_change_report(a.report_out, raw_sheet, lay, tidy, df, rep)
        print(f"Wrote {a.report_out}")
    if a.tidy_out:
        with pd.ExcelWriter(a.tidy_out) as xw:
            df.to_excel(xw, sheet_name="data", index=False)
            pd.DataFrame([(c, k, v) for c, cb in lay.codebook.items() for k, v in cb.items()],
                         columns=["column", "code", "label"]).to_excel(xw, sheet_name="codebook", index=False)
            pd.DataFrame({"log": lay.log + rep.log, "review": rep.flags + [""] * max(0, len(lay.log + rep.log) - len(rep.flags))}
                         ).to_excel(xw, sheet_name="log", index=False)
        print(f"\nWrote {a.tidy_out}")
        return
    nb = build_notebook(df, rep, title=a.title, question=a.question, design=a.design,
                        group=a.group.lower().replace(" ", "_"), outcome=a.outcome)
    nbf.write(nb, a.out)
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
