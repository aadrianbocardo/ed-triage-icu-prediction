"""Clean admissions: one row per hospital stay."""

from src.cleaning.table_cleaner import TableCleaner

# deathtime is only for the outcome sensitivity analysis, never a feature.
COLUMNS = {
    "subject_id": "integer", "hadm_id": "integer",
    "admittime": "datetime", "dischtime": "datetime", "deathtime": "datetime",
}


def clean(config, logger):
    t = TableCleaner("admissions", COLUMNS, config, logger)
    t.drop_missing("missing patient, admission or admission time",
                   ["subject_id", "hadm_id", "admittime"])
    t.drop_duplicates("hadm_id")
    t.set_missing("discharge before admission set to missing", "dischtime",
                  t.df["dischtime"] < t.df["admittime"])
    # A death can come before admittime if the patient died in the ED, so keep it.
    t.log_count("death before admission time (kept)", t.df["deathtime"] < t.df["admittime"])
    t.save("hadm_id")
