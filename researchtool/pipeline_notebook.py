"""Build the full-pipeline Colab notebook: organize -> clean -> 1 episode/patient -> Table 1 -> logistic regression.

The library source is embedded so the notebook runs in Colab with no GitHub access.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

PKG_FILES = ["__init__.py", "clean.py", "organize.py", "report.py", "table1.py", "logistic.py", "workflow.py"]


def _embedded_package() -> str:
    here = Path(__file__).parent
    files = {n: (here / n).read_text() for n in PKG_FILES}
    return (
        "# Embedded analysis library (no installation needed). Collapse this cell.\n"
        "import os, sys\n"
        "os.makedirs('researchtool', exist_ok=True)\n"
        f"_FILES = {files!r}\n"
        "for _n, _s in _FILES.items():\n"
        "    open(os.path.join('researchtool', _n), 'w').write(_s)\n"
        "sys.path.insert(0, os.getcwd())\n"
        "print('library ready:', ', '.join(_FILES))\n"
    )


def build_pipeline_notebook() -> nbf.NotebookNode:
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    cells = [
        md("# Clinical study analysis: organize, compare groups, logistic regression\n\n"
           "Run the cells from top to bottom. **Step 1** is the only place you must edit.\n\n"
           "1. Organize the Excel file (multi-row headers, coding notes → labels) and show exactly what changed\n"
           "2. Keep one episode per patient\n"
           "3. Table 1 by group, with tests chosen automatically and FDR-adjusted p-values\n"
           "4. Logistic regression (with a warning when the sample is too small)"),
        code(_embedded_package()),
        md("## Step 1 · Settings (edit here)"),
        code(
            "#@title Settings\n"
            "ID_COL        = 'Episode_number'   #@param {type:'string'}\n"
            "PATIENT_COL   = 'Patient_number'   #@param {type:'string'}  # leave empty if one row = one patient\n"
            "ORDER_COL     = 'Episode_number'   #@param {type:'string'}  # decides which episode is kept\n"
            "KEEP_EPISODE  = 'first'            #@param ['first','last']\n"
            "GROUP_COL     = 'Severity'         #@param {type:'string'}  # column to compare\n"
            "EVENT_LEVEL   = 'Moderate-Severe'  #@param {type:'string'}  # the 'outcome = yes' level of the group column\n"
            "\n"
            "# Predictors for logistic regression. Choose BEFORE looking at results; keep to ~1 per 10 events.\n"
            "PREDICTORS    = ['Age_(years)', 'Gender']\n"
            "REFERENCE     = {'Gender': 'Female'}   # reference level for categorical predictors\n"
            "\n"
            "# One-at-a-time models: admission-time variables only (NOT treatments/tests done because of severity)\n"
            "UNIVARIABLE_VARS = ['Age_(years)', 'Gender', 'Relevant_PMHx_Any', 'Relevant_PMHx_IBD', 'Relevant_FHx_Any',\n"
            "                    'weight_percentiles_(CDC)', 'WBC_(10e3/µl)', 'Glucose_(mg/dL)', 'Total_bilirubin_(mg/dL)',\n"
            "                    'Albumin_(g/L)', 'Time_from_Sx_to_ER_(days)']   # odds ratios are per 1 unit for numbers\n"
            "\n"
            "# Columns to leave out of Table 1 (identifiers, things that are consequences of the group, ...)\n"
            "EXCLUDE       = ['Episode_number', 'Patient_number', 'First_episode']\n"
            "MAX_MISSING   = 0.6                # skip columns with more missing than this\n"
            "\n"
            "# Layout overrides (0-based row numbers). Leave None to auto-detect, then check Step 2.\n"
            "HEADER_ROWS, NOTE_ROWS, DATA_START = None, None, None\n"
            "CODEBOOK_EXTRA = {   # codes the parser could not read from the sheet itself\n"
            "    'Total_No._of_episodes': {'0': '0', '1': '1', '2': '2', '3': '3', '4': '4 or more'},   # note in file: '3< = 4'\n"
            "}\n"
            "TOTAL_EPISODES_COL = 'Total_No._of_episodes'   # optional consistency check (leave '' to skip)\n"),
        md("## Step 2 · Upload and organize the Excel file"),
        code(
            "import pandas as pd, numpy as np\n"
            "from researchtool.organize import read_raw, detect_layout, organize, inspect_sheet\n"
            "from researchtool.clean import clean_data, normalize_name\n"
            "\n"
            "try:\n"
            "    from google.colab import files\n"
            "    up = files.upload(); DATA_PATH = next(iter(up))\n"
            "except ImportError:\n"
            "    assert 'DATA_PATH' in globals(), 'set DATA_PATH to your file when running outside Colab'\n"
            "raw = read_raw(DATA_PATH)\n"
            "print(inspect_sheet(raw))"),
        code(
            "lay = detect_layout(raw)\n"
            "if HEADER_ROWS is not None: lay.header_rows = HEADER_ROWS\n"
            "if NOTE_ROWS is not None:   lay.note_rows = NOTE_ROWS\n"
            "if DATA_START is not None:  lay.data_start = DATA_START\n"
            "tidy, lay = organize(raw, lay, CODEBOOK_EXTRA)\n"
            "df, rep = clean_data(tidy, id_col=ID_COL, cluster_col=PATIENT_COL or None)\n"
            "print('\\n'.join(lay.log)); print(); print(rep)"),
        code(
            "# Data consistency check: stated total episodes vs episodes actually recorded per patient\n"
            "if TOTAL_EPISODES_COL and PATIENT_COL:\n"
            "    tc, pc0 = normalize_name(TOTAL_EPISODES_COL), normalize_name(PATIENT_COL)\n"
            "    num = df[tc].map(lambda v: np.nan if pd.isna(v) else float(str(v).split()[0]))\n"
            "    or_more = df[tc].astype(str).str.contains('or more', case=False)\n"
            "    g = pd.DataFrame({'patient': df[pc0], 'stated_total': num, 'or_more': or_more}).groupby('patient').agg(\n"
            "        stated_total=('stated_total', 'max'), or_more=('or_more', 'max'), recorded=('stated_total', 'size'))\n"
            "    bad = g[(g.stated_total < 1) | ((g.recorded > g.stated_total) & ~g.or_more)]\n"
            "    print(f'{len(bad)} patient(s) with an inconsistent total (check these in the source file):')\n"
            "    print(bad.to_string() if len(bad) else '  none')"),
        md("### What was fixed\n"
           "Download the before/after workbook: your original rows colour-coded, a map of every column, "
           "before/after values, and the log. **Check the 'REVIEW THESE' items above before trusting any result.**"),
        code(
            "from researchtool.report import write_change_report\n"
            "write_change_report('how_it_was_fixed.xlsx', raw, lay, tidy, df, rep)\n"
            "with pd.ExcelWriter('tidy_data.xlsx') as xw: df.to_excel(xw, sheet_name='data', index=False)\n"
            "try: files.download('how_it_was_fixed.xlsx'); files.download('tidy_data.xlsx')\n"
            "except NameError: pass\n"
            "df.head()"),
        md("## Step 3 · One episode per patient"),
        code(
            "from researchtool.workflow import one_episode_per_patient\n"
            "pc, oc, gc = normalize_name(PATIENT_COL), normalize_name(ORDER_COL), normalize_name(GROUP_COL)\n"
            "d = one_episode_per_patient(df, pc, oc, KEEP_EPISODE) if PATIENT_COL else df.copy()\n"
            "print(f'{len(df)} rows -> {len(d)} patients ({KEEP_EPISODE} episode kept)')\n"
            "print(d[gc].value_counts(dropna=False).to_string())"),
        md("## Step 4 · Table 1 by group"),
        code(
            "from researchtool.workflow import pick_variables, table1_fdr\n"
            "skip = [normalize_name(c) for c in EXCLUDE]\n"
            "variables, why = pick_variables(d, gc, skip, MAX_MISSING)\n"
            "print(f'{len(variables)} variables compared; left out:'); print('\\n'.join('  - ' + w for w in why))\n"
            "t1 = table1_fdr(d, gc, variables)\n"
            "pd.set_option('display.width', 250, 'display.max_colwidth', 60, 'display.max_rows', 400)\n"
            "t1"),
        md("**Reading Table 1:** the p-value is per variable; with many variables some will look significant by "
           "chance, so also read the FDR-adjusted column. Things done to sicker patients (imaging, ICU, TPN, ...) "
           "are consequences of severity, not risk factors."),
        md("## Step 5 · Logistic regression"),
        code(
            "from researchtool.logistic import logit_or\n"
            "from researchtool.workflow import events_per_predictor\n"
            "preds = [normalize_name(p) for p in PREDICTORS]\n"
            "ref = {normalize_name(k): v for k, v in REFERENCE.items()}\n"
            "mv, info = logit_or(d, gc, EVENT_LEVEL, preds, ref)\n"
            "n_ev = info['events']\n"
            "print(f\"n = {info['n']}, events = {n_ev}\")\n"
            "print(events_per_predictor(n_ev, info['n'] - n_ev, len(info['predictors'])))\n"
            "mv.round(3)"),
        md("### One predictor at a time (unadjusted)\nUseful when events are few. Add admission-time variables only; "
           "each p-value is one of many looks, so be cautious about values near 0.05."),
        code(
            "UNIVARIABLE = [normalize_name(c) for c in UNIVARIABLE_VARS if normalize_name(c) in d.columns]\n"
            "missing = [c for c in UNIVARIABLE_VARS if normalize_name(c) not in d.columns]\n"
            "if missing: print('not found (check spelling):', missing)\n"
            "rows = []\n"
            "for v in UNIVARIABLE:\n"
            "    try:\n"
            "        r, i = logit_or(d, gc, EVENT_LEVEL, [v], ref)\n"
            "        r['n'], r['events'], r['note'] = i['n'], i['events'], i.get('note', '')\n"
            "        rows.append(r)\n"
            "    except Exception as e:\n"
            "        print(f'{v}: skipped ({type(e).__name__})')\n"
            "uv = pd.concat(rows).reset_index(drop=True)  # in the order you listed them, not sorted by p\n"
            "uv.round(3)"),
        md("## Step 6 · Download the results"),
        code(
            "with pd.ExcelWriter('results.xlsx') as xw:\n"
            "    t1.to_excel(xw, sheet_name='Table1', index=False)\n"
            "    mv.round(4).to_excel(xw, sheet_name='Logistic_multivariable', index=False)\n"
            "    uv.round(4).to_excel(xw, sheet_name='Logistic_univariable', index=False)\n"
            "    d.to_excel(xw, sheet_name='data_used', index=False)\n"
            "try: files.download('results.xlsx')\n"
            "except NameError: print('saved results.xlsx')"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["colab"] = {"name": "Clinical study analysis", "provenance": []}
    return nb


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "analysis_pipeline.ipynb"
    nbf.write(build_pipeline_notebook(), out)
    print("wrote", out)
