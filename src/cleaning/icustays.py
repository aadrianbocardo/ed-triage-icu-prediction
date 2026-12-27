"""Clean icustays: one row per ICU stay."""

from src.cleaning.table_cleaner import TableCleaner

COLUMNS = {
    "subject_id": "integer", "hadm_id": "integer", "stay_id": "integer",
    "first_careunit": "text", "last_careunit": "text",
    "intime": "datetime", "outtime": "datetime",
}


def clean(config, logger):
    t = TableCleaner("icustays", COLUMNS, config, logger)
    t.drop_missing("missing patient, stay or start time", ["subject_id", "stay_id", "intime"])
    t.drop_duplicates("stay_id")
    t.set_missing("end before start set to missing", "outtime", t.df["outtime"] < t.df["intime"])
    t.log_categories("first_careunit")

    # Other units are kept here; the cohort step decides what counts as ICU.
    icu_units = config["cohort"]["icu_units"]
    for unit in icu_units:
        if unit not in set(t.df["first_careunit"]):
            logger.warning("icustays: configured ICU unit not found in the data: %s", unit)
    starts = t.df["first_careunit"].isin(icu_units)
    ends = t.df["last_careunit"].isin(icu_units)
    t.log_count("starts in an ICU", starts)
    t.log_count("starts in another unit", ~starts)
    t.log_count("starts in another unit, ends in an ICU", ~starts & ends)
    t.save("stay_id")
