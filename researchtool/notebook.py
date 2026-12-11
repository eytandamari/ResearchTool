"""Generate a self-contained Colab notebook: cleaned data embedded, analysis cells ready to run."""
from __future__ import annotations

import base64
import zlib

import nbformat as nbf
import pandas as pd

from .clean import CleaningReport

REPO = "git+https://github.com/eytandamari/ResearchTool.git"


def build_notebook(df: pd.DataFrame, report: CleaningReport, *, title: str, question: str,
                   design: str, group: str, outcome: str | None = None,
                   variables: list[str] | None = None) -> nbf.NotebookNode:
    payload = base64.b64encode(zlib.compress(df.to_csv(index=False).encode())).decode()
    types = {k: v for k, v in report.types.items()}
    variables = variables or [c for c in df.columns if c not in (group, outcome) and types.get(c) not in ("id", "text")]
    cells = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n**Research question:** {question}\n\n**Design:** {design}  \n"
                                 f"**Group variable:** `{group}`" + (f"  \n**Outcome:** `{outcome}`" if outcome else "")),
        nbf.v4.new_code_cell(f"!pip install -q {REPO}"),
        nbf.v4.new_code_cell(
            "import base64, io, zlib\nimport pandas as pd\nfrom researchtool import table1\n"
            f"DATA = '{payload}'\n"
            "df = pd.read_csv(io.StringIO(zlib.decompress(base64.b64decode(DATA)).decode()))\n"
            f"GROUP = {group!r}\nOUTCOME = {outcome!r}\nVARIABLES = {variables!r}\nTYPES = {types!r}\n"
            "print(df.shape); df.head()"),
        nbf.v4.new_markdown_cell("## Data cleaning log\n```\n" + str(report) + "\n```"),
        nbf.v4.new_markdown_cell("## Table 1 and demographics"),
        nbf.v4.new_code_cell("t1 = table1(df, GROUP, VARIABLES, TYPES)\nt1"),
        nbf.v4.new_code_cell("t1.to_excel('table1.xlsx', index=False)\n"
                             "from google.colab import files; files.download('table1.xlsx')"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["colab"] = {"provenance": []}
    return nb
