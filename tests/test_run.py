"""End-to-end run on invented files."""

import logging

import pandas as pd
import pytest

import run

FILES = {
    "edstays": "subject_id,hadm_id,stay_id,intime,outtime,gender,race,arrival_transport,disposition\n"
               "900001,,600001,2150-01-01 10:00:00,2150-01-01 12:00:00,F,X,WALK IN,HOME\n",
    "triage": "subject_id,stay_id,temperature,heartrate,resprate,o2sat,sbp,dbp,pain,acuity,chiefcomplaint\n"
              "900001,600001,98,80,16,99,120,80,3,3,ZEBRAWORD\n",
    "patients": "subject_id,gender,anchor_age,anchor_year,anchor_year_group,dod\n"
                "900001,F,50,2150,2011 - 2013,\n",
    "admissions": "subject_id,hadm_id,admittime,dischtime,deathtime\n"
                  "900001,800001,2150-01-01 10:00:00,2150-01-02 10:00:00,\n",
    "icustays": "subject_id,hadm_id,stay_id,first_careunit,last_careunit,intime,outtime\n"
                "900001,800001,700001,Fake ICU,Fake ICU,2150-01-01 11:00:00,2150-01-02 10:00:00\n",
}


@pytest.fixture
def fake_project(tmp_path, monkeypatch):
    for table, text in FILES.items():
        (tmp_path / f"{table}.csv").write_text(text)
    config = {
        "paths": {"raw_dir": tmp_path, "output_dir": tmp_path / "out",
                  "log_dir": tmp_path / "logs", "temp_dir": tmp_path / "tmp"},
        "tables": {t: f"{t}.csv" for t in FILES},
        "resources": {"threads": 2},
        "cohort": {"icu_units": ["Fake ICU"], "min_age": 18, "outcome_window_hours": 24},
        "seed": 42,
        "splits": {"train": 1.0, "validation": 0.0, "temporal": {"train": ["2011 - 2013"]}},
    }
    monkeypatch.setattr(run, "load_config", lambda: config)
    # One fake patient cannot train a model; test_models.py covers that step.
    monkeypatch.setattr("sys.argv", ["run.py"] + [
        s for s in run.STEPS if not s.startswith(("train_", "describe_", "evaluate"))])
    logging.getLogger("icu_predictor").handlers.clear()
    yield tmp_path
    logging.getLogger("icu_predictor").handlers.clear()


def assert_no_leak(text):
    for secret in ("900001", "800001", "700001", "600001", "zebraword"):
        assert secret not in text.lower()


def test_full_run(fake_project, capfd):
    run.main()
    assert {p.stem for p in (fake_project / "out" / "clean").iterdir()} == set(FILES)
    log = (fake_project / "logs" / "pipeline.log").read_text()
    assert "Step build_cohort: done" in log
    features = pd.read_parquet(fake_project / "out" / "features.parquet")
    assert len(features) == 1 and features.loc[0, "acuity"] == "3"
    # The only ED visit, admission and ICU stay are the current ones.
    assert features.filter(like="previous_").sum().sum() == 0
    assert "acuity = 3: 1 visits, ICU 100.0%" in log
    assert_no_leak(log + "".join(capfd.readouterr()))


def test_broken_file_does_not_leak(fake_project, capfd):
    broken = FILES["triage"] + '900001,600001,98,"ZEBRAWORD unclosed\n'
    (fake_project / "triage.csv").write_text(broken)
    with pytest.raises(SystemExit):
        run.main()
    output = "".join(capfd.readouterr())
    assert "Step clean_triage failed" in output
    assert_no_leak(output)


def test_missing_file_stops_run(fake_project, capfd):
    (fake_project / "patients.csv").unlink()
    with pytest.raises(SystemExit):
        run.main()
    assert "patients: MISSING" in "".join(capfd.readouterr())


@pytest.mark.parametrize("bad_row", [
    "900001,,600002,2150-01-01 10:00:00,2150-01-01 12:00:00,F,X,WALK IN,HOME,EXTRA\n",
    "900001,,600002\n",
])
def test_wrong_number_of_fields_stops_run(fake_project, capfd, bad_row):
    (fake_project / "edstays.csv").write_text(FILES["edstays"] + bad_row)
    with pytest.raises(SystemExit):
        run.main()
    output = "".join(capfd.readouterr())
    assert "wrong number of fields: 1 (first at line 3)" in output
    assert_no_leak(output)
