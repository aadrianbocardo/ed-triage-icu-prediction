"""Clean patients: one row per patient."""

from src.cleaning.table_cleaner import TableCleaner

# dod (date of death) is left out: it is future information.
COLUMNS = {
    "subject_id": "integer", "gender": "text",
    "anchor_age": "integer", "anchor_year": "integer", "anchor_year_group": "text",
}


def clean(config, logger):
    t = TableCleaner("patients", COLUMNS, config, logger)
    t.drop_missing("missing patient", ["subject_id"])
    t.drop_duplicates("subject_id")
    t.upper_case("gender")
    t.keep_categories("gender", ["M", "F"])
    # MIMIC records every age above 89 as 91.
    t.limit_range("anchor_age", 0, 91)
    valid = t.df["anchor_year_group"].str.fullmatch(r"\d{4} - \d{4}", na=False)
    t.set_missing("anchor_year_group with unexpected format set to missing",
                  "anchor_year_group", ~valid)
    t.log_categories("anchor_year_group")
    t.save("subject_id")
