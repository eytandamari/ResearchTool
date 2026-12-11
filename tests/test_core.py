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
    assert lay.data_start == 3 and lay.note_rows == [1]
    lay.header_rows = [2]  # ignore the group banner for this sheet
    df, lay = organize(raw, lay)
    assert list(df.columns) == ["id", "age", "sex", "smoker", "sbp", "group"]
    assert len(df) == 4
    assert list(df["sex"]) == ["Male", "Female", "Male", "Female"]
    assert list(df["smoker"]) == ["No", "Yes", "Yes", "No"]
    tidy, rep = clean_data(df, id_col="id")
    assert rep.types["age"] == "continuous" and rep.types["sex"] == "binary"


def test_real_layout_banners_spans_and_semicolon_codes():
    from researchtool.organize import organize, parse_codebook_text
    raw = pd.DataFrame([
        ["Patient_number", "Gender", "Relevant_PMHx", None, "Total_No._of_episodes", "Severity", "Analgesic"],
        [None, None, "Any", "IBD", None, None, None],
        [None, "0=M, 1=F", "0=No, 1=Yes", "0=No, 1=Yes", "3< = 4", "1=Mild, 2=Moderate-Severe",
         "1=Mild (Paracetamol, NSAIDs); 2=Moderate (Tramadol)"],
        [1, 1, 1, 0, 4, 1, 2],
        [1, 0, 0, 0, 2, 2, 1],
        [2, 0, 1, 1, 3, 1, 1],
    ], dtype=object)
    df, lay = organize(raw)
    assert list(df.columns) == ["patient_number", "gender", "relevant_pmhx_any", "relevant_pmhx_ibd",
                                "total_no_of_episodes", "severity", "analgesic"]
    assert list(df["gender"]) == ["Female", "Male", "Male"]
    assert list(df["relevant_pmhx_ibd"]) == ["No", "No", "Yes"]
    assert list(df["severity"]) == ["Mild", "Moderate-Severe", "Mild"]
    assert list(df["analgesic"]) == ["Moderate", "Mild", "Mild"]
    assert "total_no_of_episodes" not in lay.codebook  # ambiguous '3< = 4' is not guessed
    assert df["total_no_of_episodes"].tolist() == [4, 2, 3]
    assert parse_codebook_text("3< = 4") == {}


def test_logit_or_recovers_effect_and_handles_zero_cell():
    from researchtool.logistic import logit_or
    rng = np.random.default_rng(3)
    n = 400
    x = rng.normal(0, 1, n)
    y = rng.random(n) < 1 / (1 + np.exp(-(0.7 * x - 1)))
    df = pd.DataFrame({"x": x, "sev": np.where(y, "Hi", "Lo")})
    t, info = logit_or(df, "sev", "Hi", ["x"])
    assert 1.5 < t.iloc[0]["OR"] < 2.6 and info["n"] == n
    df2 = pd.DataFrame({"flag": ["Yes"] * 5 + ["No"] * 20, "sev": ["Lo"] * 5 + ["Hi"] * 6 + ["Lo"] * 14})
    t2, i2 = logit_or(df2, "sev", "Hi", ["flag"])
    assert "Haldane" in i2["note"] and np.isfinite(t2.iloc[0]["OR"])


def test_workflow_helpers():
    from researchtool.workflow import one_episode_per_patient, table1_fdr, pick_variables
    df = pd.DataFrame({"ep": [3, 1, 2, 4, 5, 6], "pt": [1, 1, 2, 3, 3, 4],
                       "g": ["A", "A", "B", "B", "A", "B"], "x": [1.0, 2, 3, 4, 5, 9], "c": ["u"] * 6})
    f = one_episode_per_patient(df, "pt", "ep")
    assert list(f["ep"]) == [1, 2, 4, 6] and f["pt"].is_unique
    assert list(one_episode_per_patient(df, "pt", "ep", keep="last")["ep"]) == [2, 3, 5, 6]
    kept, why = pick_variables(f, "g", skip=["ep", "pt"])
    assert kept == ["x"] and any("c: constant" in w for w in why)
    t = table1_fdr(f, "g", ["x"])
    assert "p (FDR-adjusted)" in t.columns
