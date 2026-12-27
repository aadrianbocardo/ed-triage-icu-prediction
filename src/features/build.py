"""Build the features known at triage. No outcome is stored in this file."""

from pathlib import Path

import pandas as pd

VITALS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp"]
HISTORY = ["ed_visits", "admissions", "icu_stays"]
NUMERIC = (["age", "pain_score"] + VITALS + [f"previous_{h}" for h in HISTORY]
           + [f"days_since_{h}" for h in HISTORY])
CATEGORICAL = ["gender", "arrival_transport", "acuity", "pain_not_scored"]
TEXT = ["chiefcomplaint"]


def add_history(visits, events, end_column, name):
    """Count a patient's earlier events and the days since the last one ended.

    Only events that ended strictly before this arrival are used, so the
    current visit and anything after it can never be included.
    """
    ended = events.loc[events[end_column].notna(), ["subject_id", end_column]]
    ended = ended.sort_values(end_column).rename(columns={end_column: "last_end"})
    ended["count"] = ended.groupby("subject_id").cumcount() + 1

    # merge_asof finds, for each visit, the patient's latest event before it.
    # The running count on that event is the number of earlier events.
    visits = pd.merge_asof(visits.sort_values("intime"), ended, left_on="intime", right_on="last_end",
                           by="subject_id", allow_exact_matches=False)
    visits[f"previous_{name}"] = visits["count"].fillna(0).astype(int)
    visits[f"days_since_{name}"] = (visits["intime"] - visits["last_end"]) / pd.Timedelta(days=1)
    return visits.drop(columns=["count", "last_end"])


def build_features(config, logger):
    output_dir = Path(config["paths"]["output_dir"])
    clean = output_dir / "clean"
    visits = pd.read_parquet(output_dir / "cohort_with_transfers.parquet")
    outcome = visits.loc[~visits["ed_transfer"], ["stay_id", "icu_24h"]]
    visits = visits[["subject_id", "stay_id", "intime", "age", "gender", "arrival_transport"]]

    triage = pd.read_parquet(clean / "triage.parquet").drop(columns="subject_id")
    logger.info("features: visits without a triage record: %d of %d",
                (~visits["stay_id"].isin(triage["stay_id"])).sum(), len(visits))
    df = visits.merge(triage, on="stay_id", how="left", validate="one_to_one")

    # Missing acuity is its own category, so no visit is dropped.
    df["acuity"] = df["acuity"].astype("Int64").astype("string").fillna("missing").astype(str)
    df["pain_not_scored"] = df["pain_not_scored"].fillna(False).astype(bool)
    df["chiefcomplaint"] = df["chiefcomplaint"].fillna("")

    edstays = pd.read_parquet(clean / "edstays.parquet", columns=["subject_id", "outtime"])
    admissions = pd.read_parquet(clean / "admissions.parquet", columns=["subject_id", "dischtime"])
    icustays = pd.read_parquet(clean / "icustays.parquet",
                               columns=["subject_id", "first_careunit", "outtime"])
    icustays = icustays[icustays["first_careunit"].isin(config["cohort"]["icu_units"])]
    df = add_history(df, edstays, "outtime", "ed_visits")
    df = add_history(df, admissions, "dischtime", "admissions")
    df = add_history(df, icustays, "outtime", "icu_stays")

    df = df[["subject_id", "stay_id"] + NUMERIC + CATEGORICAL + TEXT].sort_values("stay_id")
    if len(df) != len(visits):
        raise ValueError("feature table does not match the cohort")
    df.to_parquet(output_dir / "features.parquet", index=False)
    logger.info("features: saved %d visits, %d features", len(df), len(NUMERIC + CATEGORICAL + TEXT))

    # Describe the training patients only, so the test set stays unseen.
    splits = pd.read_parquet(output_dir / "splits.parquet")
    train = splits.loc[splits["main_split"] == "train", "subject_id"]
    df = df[df["subject_id"].isin(train)].merge(outcome, on="stay_id")
    for column in NUMERIC:
        values = df[column].astype("float64")
        q25, median, q75 = values.quantile([0.25, 0.5, 0.75])
        logger.info("features (train): %s median %.1f (middle half %.1f to %.1f), missing %.1f%%",
                    column, median, q25, q75, 100 * values.isna().mean())
    for column in CATEGORICAL:
        for value, group in df.groupby(column):
            logger.info("features (train): %s = %s: %d visits, ICU %.1f%%",
                        column, value, len(group), 100 * group["icu_24h"].mean())
