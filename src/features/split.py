"""Assign each patient to training, validation or test."""

from pathlib import Path

import numpy as np
import pandas as pd


def assign_splits(patients, settings, seed):
    """Return one row per patient with a random split and a temporal split.

    `patients` needs one row per subject_id, with its anchor_year_group.
    """
    # Sort first, so the same seed always gives the same split.
    patients = patients.sort_values("subject_id").reset_index(drop=True)
    n = len(patients)
    n_train = round(n * settings["train"])
    n_validation = round(n * settings["validation"])
    labels = np.repeat(["train", "validation", "test"],
                       [n_train, n_validation, n - n_train - n_validation])
    patients["main_split"] = np.random.default_rng(seed).permutation(labels)

    group_to_split = {g: name for name, groups in settings["temporal"].items() for g in groups}
    patients["temporal_split"] = patients["anchor_year_group"].map(group_to_split)
    return patients[["subject_id", "main_split", "temporal_split"]]


def build_splits(config, logger):
    output_dir = Path(config["paths"]["output_dir"])
    # Includes transfers, so the sensitivity analysis uses the same split.
    visits = pd.read_parquet(output_dir / "cohort_with_transfers.parquet")
    patients = visits[["subject_id", "anchor_year_group"]].drop_duplicates()
    if patients["subject_id"].duplicated().any():
        raise ValueError("a patient has more than one anchor_year_group")

    splits = assign_splits(patients, config["splits"], config["seed"])
    splits.to_parquet(output_dir / "splits.parquet", index=False)

    main = visits[~visits["ed_transfer"]].merge(splits, on="subject_id", validate="many_to_one")
    for column in ("main_split", "temporal_split"):
        for name in ("train", "validation", "test"):
            part = main[main[column] == name]
            rate = 100 * part["icu_24h"].mean() if len(part) else 0
            logger.info("splits: %s %s: %d visits, %d patients, %d ICU (%.1f%%)", column, name,
                        len(part), part["subject_id"].nunique(), part["icu_24h"].sum(), rate)
        logger.info("splits: %s not assigned: %d visits", column, main[column].isna().sum())
