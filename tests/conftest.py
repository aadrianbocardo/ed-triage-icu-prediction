"""Helper that runs a cleaning script on fake rows."""

import csv
import gzip
import logging

import pandas as pd
import pytest


@pytest.fixture
def run_clean(tmp_path, caplog):
    def run(module, table, rows):
        raw = tmp_path / "raw"
        raw.mkdir(exist_ok=True)
        with gzip.open(raw / f"{table}.csv.gz", "wt", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config = {
            "paths": {"raw_dir": raw, "output_dir": tmp_path / "out", "temp_dir": tmp_path / "tmp"},
            "tables": {table: f"{table}.csv.gz"},
            "resources": {"threads": 2},
            "cohort": {"icu_units": ["Fake ICU"]},
        }
        with caplog.at_level(logging.INFO):
            module.clean(config, logging.getLogger("test"))
        df = pd.read_parquet(tmp_path / "out" / "clean" / f"{table}.parquet")
        df = df.astype(object).where(df.notna(), None)
        return df.to_dict("records"), caplog.text
    return run
