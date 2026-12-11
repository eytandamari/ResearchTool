import argparse
from pathlib import Path

import nbformat as nbf
import pandas as pd

from .clean import clean_data
from .notebook import build_notebook


def main() -> None:
    p = argparse.ArgumentParser(prog="researchtool", description="Organize data and build a Colab notebook")
    p.add_argument("data", help="CSV or Excel file")
    p.add_argument("--group", required=True)
    p.add_argument("--outcome")
    p.add_argument("--id")
    p.add_argument("--question", default="")
    p.add_argument("--design", default="cohort")
    p.add_argument("--title", default="Study analysis")
    p.add_argument("-o", "--out", default="analysis.ipynb")
    a = p.parse_args()
    path = Path(a.data)
    raw = pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)
    df, rep = clean_data(raw, id_col=a.id)
    print(rep)
    nb = build_notebook(df, rep, title=a.title, question=a.question, design=a.design,
                        group=a.group.lower().replace(" ", "_"), outcome=a.outcome)
    nbf.write(nb, a.out)
    print(f"\nWrote {a.out}")


if __name__ == "__main__":
    main()
