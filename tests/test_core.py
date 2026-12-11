import numpy as np
import pandas as pd

from researchtool import clean_data, table1


def messy():
    return pd.DataFrame({
        "Patient ID": [1, 2, 3, 4, 5, 6, 6, None],
        " Age (years) ": ["34", "45", "NA", "52", "61", "29", "29", None],
        "Sex": ["M", "female", "F ", "m", "Male", "f", "f", None],
        "Smoker": ["yes", "No", "Y", "n", "-", "yes", "yes", None],
        "Group": ["A", "a", "B", "B", "A ", "b", "b", None],
        "Weight": ["70,5", "82", "64", "900", "75", "58", "58", None],
    })


def test_clean_names_types_and_flags():
    df, rep = clean_data(messy(), id_col="Patient ID")
    assert "age_years" in df.columns and "patient_id" in df.columns
    assert len(df) == 6  # empty row and exact duplicate removed
    assert set(df["sex"].dropna()) == {"Male", "Female"}
    assert set(df["smoker"].dropna()) == {"Yes", "No"}
    assert set(df["group"].dropna()) == {"A", "B"}
    assert df["weight"].iloc[0] == 70.5
    assert pd.isna(df["age_years"].iloc[2])
    assert any("weight" in f and "outside" in f for f in rep.flags)  # 900 flagged, not dropped
    assert 900 in df["weight"].values
    assert rep.types["sex"] == "binary"


def test_table1_runs_and_picks_tests():
    rng = np.random.default_rng(0)
    n = 120
    g = rng.choice(["Control", "Treated"], n)
    df = pd.DataFrame({
        "group": g,
        "age": rng.normal(50, 10, n) + (g == "Treated") * 8,
        "sex": rng.choice(["Male", "Female"], n),
        "smoker": rng.choice(["Yes", "No"], n, p=[.2, .8]),
        "stage": rng.choice(["I", "II", "III"], n),
    })
    t = table1(df, "group", types={"age": "continuous", "sex": "binary", "smoker": "binary", "stage": "categorical"})
    assert t.iloc[0]["Variable"] == "N" and t.iloc[0]["Overall"] == str(n)
    age = t[t["Variable"].str.startswith("age")].iloc[0]
    assert age["Test"] in ("Welch t-test", "Mann-Whitney U")
    assert age["p-value"] != ""
    assert (t["Variable"] == "  II").any()


def test_notebook_roundtrip(tmp_path):
    import base64, io, zlib
    from researchtool.notebook import build_notebook
    df, rep = clean_data(messy(), id_col="Patient ID")
    nb = build_notebook(df, rep, title="T", question="Q", design="cohort", group="group")
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    payload = code.split("DATA = '")[1].split("'")[0]
    back = pd.read_csv(io.StringIO(zlib.decompress(base64.b64decode(payload)).decode()))
    assert list(back.columns) == list(df.columns) and len(back) == len(df)


def _messy_sheet():
    # row0 banner, row1 coding notes, row2 column names, row3+ data
    return pd.DataFrame([
        ["Demographics", None, None, "Clinical", None, None],
        [None, "Patient number", "1=male, 0=female", "0/1 for no/yes", "Systolic BP in mmHg", "Group"],
        ["ID", "Age", "Sex", "Smoker", "SBP", "Group"],
        [101, 34, 1, 0, 120, "A"],
        [102, 51, 0, 1, 135, "B"],
        [103, 47, 1, 1, 128, "A"],
        [104, 62, 0, 0, 141, "B"],
        [None, None, None, None, None, None],
    ], dtype=object)


def test_organize_multirow_header_and_codebook():
    from researchtool.organize import organize, detect_layout
    raw = _messy_sheet()
    lay = detect_layout(raw)
    assert lay.data_start == 3 and lay.header_rows[-1] == 2
    df, lay = organize(raw)
    assert list(df.columns) == ["id", "age", "sex", "smoker", "sbp", "group"]
    assert len(df) == 4
    assert list(df["sex"]) == ["Male", "Female", "Male", "Female"]
    assert list(df["smoker"]) == ["No", "Yes", "Yes", "No"]
    tidy, rep = clean_data(df, id_col="id")
    assert rep.types["age"] == "continuous" and rep.types["sex"] == "binary"
