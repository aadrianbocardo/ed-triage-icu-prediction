"""All patients below are invented."""

import logging

import pandas as pd
import pytest

from src.cohort.build import build_cohort

ARRIVAL = pd.Timestamp("2150-01-10 10:00:00")


def after(hours):
    return ARRIVAL + pd.Timedelta(hours=hours)


@pytest.fixture
def run_cohort(tmp_path, caplog):
    """Each visit is (stay_id, subject_id, changes)."""
    def run(visits, icu=(), deaths=(), ages=None):
        ages = ages or {}
        subjects = sorted({v[1] for v in visits})
        tables = {
            "edstays": pd.DataFrame([{
                "stay_id": stay, "subject_id": subject, "hadm_id": None, "intime": ARRIVAL,
                "outtime": after(5), "gender": "F", "arrival_transport": "WALK IN",
                "disposition": "HOME", **changes} for stay, subject, changes in visits]),
            "patients": pd.DataFrame({
                "subject_id": subjects, "anchor_age": [ages.get(s, 50) for s in subjects],
                "anchor_year": 2150, "anchor_year_group": "2011 - 2013"}),
            "admissions": pd.DataFrame(
                [{"subject_id": s, "hadm_id": 800000 + i, "deathtime": time}
                 for i, (s, time) in enumerate(deaths)],
                columns=["subject_id", "hadm_id", "deathtime"]),
            "icustays": pd.DataFrame(
                [{"subject_id": s, "stay_id": 700000 + i, "first_careunit": unit, "intime": time,
                  "outtime": time + pd.Timedelta(days=2)} for i, (s, time, unit) in enumerate(icu)],
                columns=["subject_id", "stay_id", "first_careunit", "intime", "outtime"]),
        }
        tables["patients"] = tables["patients"][tables["patients"]["anchor_age"] >= 0]
        for name, columns in (("edstays", ["subject_id", "stay_id", "hadm_id"]),
                              ("patients", ["subject_id", "anchor_age", "anchor_year"]),
                              ("admissions", ["subject_id", "hadm_id"]),
                              ("icustays", ["subject_id", "stay_id"])):
            tables[name] = tables[name].astype({c: "Int64" for c in columns})
        tables["admissions"]["deathtime"] = pd.to_datetime(tables["admissions"]["deathtime"])
        for c in ("intime", "outtime"):
            tables["icustays"][c] = pd.to_datetime(tables["icustays"][c])
        (tmp_path / "clean").mkdir()
        for name, df in tables.items():
            df.to_parquet(tmp_path / "clean" / f"{name}.parquet")
        config = {"paths": {"output_dir": tmp_path}, "cohort": {
            "min_age": 18, "outcome_window_hours": 24, "icu_units": ["Fake ICU"]}}
        with caplog.at_level(logging.INFO):
            build_cohort(config, logging.getLogger("test"))
        return (pd.read_parquet(tmp_path / "cohort.parquet").set_index("stay_id"),
                pd.read_parquet(tmp_path / "cohort_with_transfers.parquet").set_index("stay_id"),
                caplog.text)
    return run


def test_icu_window_and_units(run_cohort):
    cases = {  # subject: (ICU start, unit, expected outcome)
        1: (after(0), "Fake ICU", True),
        2: (after(24), "Fake ICU", True),
        3: (after(24.01), "Fake ICU", False),
        4: (after(-1), "Fake ICU", False),
        5: (after(3), "Neuro Stepdown", False),
    }
    cohort, _, log = run_cohort([(s, s, {}) for s in cases],
                                icu=[(s, time, unit) for s, (time, unit, _) in cases.items()])
    assert cohort["icu_24h"].to_dict() == {s: expected for s, (_, _, expected) in cases.items()}
    assert "visits that start during an existing ICU stay: 1 of 5" in log


def test_another_patients_icu_stay_does_not_count(run_cohort):
    cohort, _, _ = run_cohort([(1, 1, {}), (2, 2, {})], icu=[(2, after(1), "Fake ICU")])
    assert cohort["icu_24h"].to_dict() == {1: False, 2: True}


def test_two_visits_before_one_icu_stay_are_both_positive(run_cohort):
    cohort, _, log = run_cohort([(1, 1, {}), (2, 1, {"intime": after(10), "outtime": after(12)})],
                                icu=[(1, after(12), "Fake ICU")])
    assert cohort["icu_24h"].tolist() == [True, True]
    assert "ICU stays shared by more than one visit: 1 of 1" in log


def test_age(run_cohort):
    later = {"intime": ARRIVAL + pd.DateOffset(years=1), "outtime": None}
    cohort, _, log = run_cohort(
        [(1, 1, {}), (2, 1, later), (3, 2, {}), (4, 3, later), (5, 4, {})],
        ages={1: 17, 2: 91, 3: 89, 4: -1})  # -1: patient left out of the patients table
    assert cohort["age"].to_dict() == {2: 18, 3: 91, 4: 91}
    assert "age unknown (patient not in MIMIC-IV) | before 5 visits, 4 patients | removed 1, 1" in log
    assert "younger than 18 | before 4 visits, 3 patients | removed 1, 0" in log


def test_deaths(run_cohort):
    cohort, _, _ = run_cohort(
        [(1, 1, {}), (2, 2, {}), (3, 3, {"disposition": "EXPIRED"}),
         (4, 4, {"disposition": "EXPIRED", "outtime": after(30)}), (5, 5, {})],
        deaths=[(1, after(20)), (2, after(40))])
    assert not cohort["icu_24h"].any()
    assert cohort["icu_or_death_24h"].to_dict() == {1: True, 2: False, 3: True, 4: False, 5: False}


def test_transfers_only_in_sensitivity_file(run_cohort):
    cohort, with_transfers, _ = run_cohort([(1, 1, {"disposition": "TRANSFER"}), (2, 2, {})])
    assert cohort.index.tolist() == [2]
    assert with_transfers["ed_transfer"].to_dict() == {1: True, 2: False}


def test_unlinked_admission_is_counted_and_no_ids_logged(run_cohort):
    _, _, log = run_cohort([(600001, 900001, {"hadm_id": 899999})], icu=[(900001, after(1), "Fake ICU")])
    assert "outcome may be missed): 1 of 1" in log
    assert not any(secret in log for secret in ("600001", "900001", "899999", "700000"))
