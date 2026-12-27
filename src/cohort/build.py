"""Build the cohort: adult ED visits and their outcome."""

from pathlib import Path

import pandas as pd

COLUMNS = ["subject_id", "stay_id", "intime", "age", "gender", "arrival_transport",
           "anchor_year_group", "ed_transfer", "icu_24h", "icu_or_death_24h"]


def add_age(visits, patients):
    """Add age at each visit. MIMIC gives age only in one reference year."""
    patients = patients[["subject_id", "anchor_age", "anchor_year", "anchor_year_group"]]
    visits = visits.merge(patients, on="subject_id", how="left", validate="many_to_one")
    age = visits["anchor_age"] + visits["intime"].dt.year - visits["anchor_year"]
    # MIMIC records ages above 89 as 91, so we do the same.
    # fillna(False) keeps unknown ages unknown.
    visits["age"] = age.mask((age > 89).fillna(False), 91)
    return visits


def events_in_window(visits, events, time_column, hours):
    """Pair each visit with the same patient's events 0 to `hours` after arrival."""
    pairs = visits[["subject_id", "stay_id", "intime"]].merge(events, on="subject_id")
    delay = pairs[time_column] - pairs["intime"]
    return pairs[(delay >= pd.Timedelta(0)) & (delay <= pd.Timedelta(hours=hours))]


def add_outcomes(visits, icu, admissions, hours):
    """Add the main outcome and the "ICU or death" outcome."""
    icu_pairs = events_in_window(visits, icu, "icu_intime", hours)
    visits["icu_24h"] = visits["stay_id"].isin(icu_pairs["stay_id"])

    deaths = admissions.loc[admissions["deathtime"].notna(), ["subject_id", "deathtime"]]
    hospital_death = visits["stay_id"].isin(
        events_in_window(visits, deaths, "deathtime", hours)["stay_id"])
    # Deaths in the ED may have no admission. The departure time stands in for
    # the time of death; if it is missing, we assume it was within the window.
    late = visits["outtime"] - visits["intime"] > pd.Timedelta(hours=hours)
    ed_death = (visits["disposition"] == "EXPIRED") & ~late
    visits["icu_or_death_24h"] = visits["icu_24h"] | hospital_death | ed_death
    return visits, icu_pairs


def build_cohort(config, logger):
    output_dir = Path(config["paths"]["output_dir"])
    settings = config["cohort"]
    hours = settings["outcome_window_hours"]
    visits, patients, admissions, icustays = (
        pd.read_parquet(output_dir / "clean" / f"{name}.parquet")
        for name in ("edstays", "patients", "admissions", "icustays"))

    def log(label, count, total):
        percent = 100 * count / total if total else 0
        logger.info("cohort: %s: %d of %d (%.1f%%)", label, count, total, percent)

    def keep(df, label, mask):
        mask = mask.fillna(False).astype(bool)
        kept = df[mask].reset_index(drop=True)
        logger.info(
            "cohort: %s | before %d visits, %d patients | removed %d, %d | after %d, %d",
            label, len(df), df["subject_id"].nunique(), len(df) - len(kept),
            df["subject_id"].nunique() - kept["subject_id"].nunique(),
            len(kept), kept["subject_id"].nunique())
        return kept

    # How well do MIMIC-IV-ED 2.2 and MIMIC-IV 3.1 link?
    log("visits whose patient is in MIMIC-IV",
        visits["subject_id"].isin(patients["subject_id"]).sum(), len(visits))
    linked = visits.loc[visits["hadm_id"].notna(), ["subject_id", "hadm_id"]]
    found = linked.merge(admissions[["subject_id", "hadm_id"]], on=["subject_id", "hadm_id"])
    log("visits with hadm_id whose admission is in MIMIC-IV", len(found), len(linked))

    visits = add_age(visits, patients)
    visits = keep(visits, "age unknown (patient not in MIMIC-IV)", visits["age"].notna())
    visits = keep(visits, f"younger than {settings['min_age']}", visits["age"] >= settings["min_age"])

    icu = icustays[icustays["first_careunit"].isin(settings["icu_units"])]
    icu = icu[["subject_id", "stay_id", "intime", "outtime"]].rename(
        columns={"stay_id": "icu_stay_id", "intime": "icu_intime", "outtime": "icu_outtime"})
    visits, _ = add_outcomes(visits, icu, admissions, hours)
    visits["ed_transfer"] = visits["disposition"] == "TRANSFER"

    with_transfers = visits
    log("transfers with an ICU stay in the window", (visits["ed_transfer"] & visits["icu_24h"]).sum(),
        visits["ed_transfer"].sum())
    cohort = keep(visits, "transferred to another hospital", ~visits["ed_transfer"])

    # Outcome summary
    total = len(cohort)
    log(f"ICU within {hours} h", cohort["icu_24h"].sum(), total)
    log(f"ICU or death within {hours} h", cohort["icu_or_death_24h"].sum(), total)
    for column in ("anchor_year_group", "disposition"):
        for value, group in cohort.groupby(column):
            log(f"ICU within {hours} h, {column} {value}", group["icu_24h"].sum(), len(group))

    # Cases that need attention
    pairs = events_in_window(cohort, icu, "icu_intime", hours)
    log("ICU stays shared by more than one visit",
        (pairs.groupby("icu_stay_id")["stay_id"].nunique() > 1).sum(), pairs["icu_stay_id"].nunique())
    overlap = cohort[["subject_id", "stay_id", "intime"]].merge(icu, on="subject_id")
    overlap = overlap[(overlap["icu_intime"] < overlap["intime"])
                      & (overlap["icu_outtime"] > overlap["intime"])]
    log("visits that start during an existing ICU stay", overlap["stay_id"].nunique(), total)
    unlinked = cohort["hadm_id"].notna() & ~cohort["hadm_id"].isin(admissions["hadm_id"])
    log("visits whose admission is not in MIMIC-IV (outcome may be missed)", unlinked.sum(), total)

    for name, df in (("cohort", cohort), ("cohort_with_transfers", with_transfers)):
        df[COLUMNS].sort_values("stay_id").to_parquet(output_dir / f"{name}.parquet", index=False)
        logger.info("cohort: saved %s, %d visits, %d patients", name, len(df), df["subject_id"].nunique())
