"""Clean edstays: one row per ED visit."""

from src.cleaning.table_cleaner import TableCleaner

COLUMNS = {
    "subject_id": "integer", "hadm_id": "integer", "stay_id": "integer",
    "intime": "datetime", "outtime": "datetime",
    "gender": "text", "arrival_transport": "text", "disposition": "text",
}


def clean(config, logger):
    t = TableCleaner("edstays", COLUMNS, config, logger)
    t.drop_missing("missing patient, visit or arrival time", ["subject_id", "stay_id", "intime"])
    t.drop_duplicates("stay_id")
    # Keep the visit: only the departure time is unreliable.
    t.set_missing("departure before arrival set to missing", "outtime",
                  t.df["outtime"] < t.df["intime"])
    for column in ("gender", "arrival_transport", "disposition"):
        t.upper_case(column)
    t.keep_categories("gender", ["M", "F"])
    t.log_categories("arrival_transport")
    t.log_categories("disposition")
    t.save("stay_id")
