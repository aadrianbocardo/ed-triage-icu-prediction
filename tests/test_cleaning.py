"""All rows below are invented."""

import pandas as pd
import pytest

from src.cleaning import admissions, edstays, icustays, patients, triage
from src.cleaning.table_cleaner import convert


def variants(base, *changes):
    return [{**base, **c} for c in changes]


ED = dict(subject_id=900001, hadm_id="", stay_id=1, intime="2150-01-01 10:00:00",
          outtime="2150-01-01 15:00:00", gender="F", race="X",
          arrival_transport="WALK IN", disposition="HOME")


def test_edstays(run_clean):
    rows, log = run_clean(edstays, "edstays", variants(
        ED, {}, {},                                     # exact duplicate
        dict(stay_id=2, outtime="2149-12-31 10:00:00"),  # leaves before arriving
        dict(stay_id=3, intime=""),                     # no arrival time
        dict(stay_id=4), dict(stay_id=4, gender="M"),   # conflicting duplicate
        dict(stay_id=5, gender="f", hadm_id="abc"),
    ))
    by_id = {r["stay_id"]: r for r in rows}
    assert list(by_id) == [1, 2, 5]
    assert by_id[2]["outtime"] is None
    assert by_id[5]["gender"] == "F" and by_id[5]["hadm_id"] is None
    assert "race" not in rows[0]
    assert "before 7 rows, 1 patients | removed 1, 0 | after 6, 1" in log
    assert "hadm_id (integer), unreadable values set to missing: 1" in log
    assert "900001" not in log


TRIAGE = dict(subject_id=900001, stay_id=1, temperature=98.6, heartrate=80, resprate=16, o2sat=98,
              sbp=120, dbp=80, pain="5", acuity="3.0", chiefcomplaint="Chest pain")


def test_triage(run_clean):
    rows, log = run_clean(triage, "triage", variants(
        TRIAGE, {},
        dict(stay_id=2, temperature=37, heartrate=0, o2sat=101, sbp=80, dbp=120),
        dict(stay_id=3, pain="unable", acuity=7, chiefcomplaint="  ZEBRAWORD ___\n Fever "),
        dict(stay_id=4, pain="13", temperature=986, chiefcomplaint="___", acuity=""),
        dict(stay_id=5, pain="", heartrate="fast", sbp=300, dbp=""),
    ))
    a, b, c, d, e = rows
    assert (a["temperature"], a["pain_score"], a["acuity"]) == (98.6, 5, 3)
    assert a["chiefcomplaint"] == "chest pain" and a["pain_not_scored"] is False
    assert b["temperature"] == pytest.approx(98.6)
    assert [b[k] for k in ("heartrate", "o2sat", "sbp", "dbp")] == [None] * 4
    assert c["pain_not_scored"] is True and c["acuity"] is None
    assert c["chiefcomplaint"] == "zebraword fever"
    assert d["pain_score"] is None and d["pain_not_scored"] is True
    assert d["temperature"] is None and d["chiefcomplaint"] is None
    assert e["pain_not_scored"] is False and e["heartrate"] is None and e["sbp"] == 300
    assert not {"pain", "bp_invalid"} & set(a)
    assert "zebraword" not in log.lower() and "900001" not in log


def test_patients(run_clean):
    base = dict(subject_id=900001, gender="F", anchor_age=50, anchor_year=2150,
                anchor_year_group="2011 - 2013", dod="2151-01-01")
    rows, log = run_clean(patients, "patients", variants(
        base, {}, dict(subject_id=900002, anchor_age=150, gender="?"),
        dict(subject_id=900003, anchor_age=91, anchor_year_group="2011"),
        dict(subject_id=""),
    ))
    assert [r["anchor_age"] for r in rows] == [50, None, 91]
    assert rows[1]["gender"] is None and rows[2]["anchor_year_group"] is None
    assert "dod" not in rows[0]
    assert "90000" not in log


def test_admissions(run_clean):
    base = dict(subject_id=900001, hadm_id=800001, admittime="2150-01-01 10:00:00",
                dischtime="2150-01-03 10:00:00", deathtime="")
    rows, log = run_clean(admissions, "admissions", variants(
        base, {}, dict(hadm_id=800002, dischtime="2149-01-01 00:00:00"),
        dict(hadm_id=800003, deathtime="2150-01-01 09:00:00"), dict(hadm_id=800004, admittime=""),
    ))
    assert [r["hadm_id"] for r in rows] == [800001, 800002, 800003]
    assert rows[1]["dischtime"] is None and rows[2]["deathtime"] is not None
    assert "death before admission time (kept): 1 rows" in log
    assert "80000" not in log and "900001" not in log


def test_icustays(run_clean):
    base = dict(subject_id=900001, hadm_id=800001, stay_id=700001, first_careunit="Fake ICU",
                last_careunit="Fake ICU", intime="2150-01-01 10:00:00", outtime="2150-01-02 10:00:00")
    rows, log = run_clean(icustays, "icustays", variants(
        base, {}, dict(stay_id=700002, first_careunit="Neuro Stepdown"),
        dict(stay_id=700003, first_careunit="Neuro Stepdown", last_careunit="Neuro Stepdown",
             outtime="2149-01-01 00:00:00"),
        dict(stay_id=700004, intime="not a date"),
    ))
    assert len(rows) == 3 and rows[2]["outtime"] is None
    assert "starts in another unit: 2 rows" in log
    assert "starts in another unit, ends in an ICU: 1 rows" in log
    assert "70000" not in log


def test_missing_column_is_named(run_clean, caplog):
    row = {k: v for k, v in ED.items() if k != "intime"}
    with pytest.raises(ValueError):
        run_clean(edstays, "edstays", [row])
    assert "expected columns missing: intime" in caplog.text


def test_convert_integer_rejects_impossible_numbers():
    values = pd.Series(["20000001", "1e30", "-1e30", "inf", "5.5", "abc", None], dtype="str")
    result = convert(values, "integer")
    assert result[0] == 20000001
    assert result[1:].isna().all()
