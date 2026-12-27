"""Clean triage: vital signs, pain, acuity and chief complaint at arrival."""

from src.cleaning.table_cleaner import TableCleaner, convert

COLUMNS = {
    "subject_id": "integer", "stay_id": "integer",
    "temperature": "number", "heartrate": "number", "resprate": "number",
    "o2sat": "number", "sbp": "number", "dbp": "number",
    "pain": "text", "acuity": "number", "chiefcomplaint": "text",
}

# Wide on purpose: remove impossible values, keep very sick patients.
RANGES = {
    "temperature": (86, 113),  # Fahrenheit (30-45 Celsius)
    "heartrate": (20, 300),    # beats per minute
    "resprate": (4, 80),       # breaths per minute
    "o2sat": (50, 100),        # percent
    "sbp": (40, 300),          # mmHg
    "dbp": (20, 200),          # mmHg
}


def clean(config, logger):
    t = TableCleaner("triage", COLUMNS, config, logger)
    t.drop_missing("missing patient or visit", ["subject_id", "stay_id"])
    t.drop_duplicates("stay_id")

    celsius = t.df["temperature"].between(30, 45)
    t.log_count("temperature in Celsius converted to Fahrenheit", celsius)
    t.df["temperature"] = t.df["temperature"].mask(celsius, t.df["temperature"] * 9 / 5 + 32)
    for column, (low, high) in RANGES.items():
        t.limit_range(column, low, high)

    # We cannot tell which of the two is wrong, so both become missing.
    bp_invalid = t.df["dbp"] >= t.df["sbp"]
    for column in ("sbp", "dbp"):
        t.set_missing(f"{column} set to missing where dbp >= sbp", column, bp_invalid)

    t.keep_categories("acuity", [1, 2, 3, 4, 5])

    # Pain is typed by hand. A note such as "unable" can mean the patient could
    # not answer, so we keep that as its own flag.
    t.df["pain_score"] = convert(t.df["pain"], "number")
    t.limit_range("pain_score", 0, 10)
    t.df["pain_not_scored"] = t.df["pain"].notna() & t.df["pain_score"].isna()
    t.log_count("pain recorded but not a 0-10 score", t.df["pain_not_scored"])
    t.df = t.df.drop(columns="pain")

    # "___" marks text removed by MIMIC to protect privacy.
    text = t.df["chiefcomplaint"].str.lower()
    text = text.str.replace(r"(?:_{2,}|\s)+", " ", regex=True).str.strip()
    t.df["chiefcomplaint"] = text.mask(text == "")

    t.log_categories("acuity")
    t.save("stay_id")
