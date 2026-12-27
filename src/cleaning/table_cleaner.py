"""Shared cleaning tool: applies rules to one table and logs aggregate counts."""

import csv
import gzip
from pathlib import Path

import pandas as pd


def find_broken_rows(source):
    """Count rows whose number of fields differs from the header.

    pandas can skip this check when it loads only some columns.
    Returns the count and the line number where the first one ends.
    """
    opener = gzip.open if source.suffix == ".gz" else open
    count, first_line = 0, None
    with opener(source, "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.reader(f)
        width = len(next(reader))
        for row in reader:
            if row and len(row) != width:
                count += 1
                first_line = first_line or reader.line_num
    return count, first_line


def convert(values, kind):
    """Convert text to a type. Unreadable values become missing."""
    if kind == "text":
        return values
    if kind == "datetime":
        return pd.to_datetime(values, format="ISO8601", errors="coerce")
    numbers = pd.to_numeric(values, errors="coerce").astype("float64")
    if kind == "integer":
        # Int64 (capital I) is the pandas integer type that allows missing values.
        # Decimals and numbers too large to store exactly (2**53) become missing.
        valid = (numbers % 1 == 0) & (numbers.abs() < 2**53)
        return numbers.where(valid).astype("Int64")
    return numbers


class TableCleaner:
    """Load one CSV, apply cleaning rules, save one parquet file.

    The table is a pandas DataFrame in self.df. A "mask" is a True/False
    column that marks the rows a rule applies to. Logs contain counts only.
    """

    def __init__(self, table, columns, config, logger):
        self.table = table
        self.logger = logger
        self.output = Path(config["paths"]["output_dir"]) / "clean" / f"{table}.parquet"
        self._load(Path(config["paths"]["raw_dir"]) / config["tables"][table], columns)

    def _load(self, source, columns):
        header = pd.read_csv(source, nrows=0).columns
        missing = [c for c in columns if c not in header]
        if missing:
            self.logger.error("%s: expected columns missing: %s", self.table, ", ".join(missing))
            raise ValueError("missing columns")

        broken, first_line = find_broken_rows(source)
        if broken:
            self.logger.error("%s: the file looks damaged. Rows with the wrong number of fields: %d "
                              "(first at line %d)", self.table, broken, first_line)
            raise ValueError("damaged file")

        # Load only the needed columns. Read them as text first, so a bad value
        # becomes a counted missing value instead of an error that quotes it.
        raw = pd.read_csv(source, usecols=list(columns), dtype=str,
                          keep_default_na=False, na_values=[""])
        raw = raw.apply(lambda col: col.str.strip()).replace("", pd.NA)

        self.df = pd.DataFrame({c: convert(raw[c], kind) for c, kind in columns.items()})
        self.logger.info("%s: loaded %d rows, %d patients", self.table, *self._counts())
        for c, kind in columns.items():
            if kind != "text":
                bad = (raw[c].notna() & self.df[c].isna()).sum()
                self.logger.info("%s: %s (%s), unreadable values set to missing: %d",
                                 self.table, c, kind, bad)

    def _counts(self):
        return len(self.df), self.df["subject_id"].nunique()

    def _keep(self, label, mask):
        """Keep the rows where mask is True and log the change."""
        rows, patients = self._counts()
        self.df = self.df[mask].reset_index(drop=True)
        new_rows, new_patients = self._counts()
        self.logger.info(
            "%s: %s | before %d rows, %d patients | removed %d, %d | after %d, %d",
            self.table, label, rows, patients, rows - new_rows, patients - new_patients,
            new_rows, new_patients,
        )

    def drop(self, label, mask):
        """Remove rows where mask is True."""
        self._keep(label, ~mask.fillna(False).astype(bool))

    def drop_missing(self, label, columns):
        """Remove rows where any of these columns is missing."""
        self.drop(label, self.df[columns].isna().any(axis=1))

    def drop_duplicates(self, key):
        """Remove exact copies, then every row of a key that still repeats.

        If two rows share a key but disagree, we cannot know which is right.
        """
        self._keep("exact duplicate rows", ~self.df.duplicated())
        self._keep(f"conflicting rows with the same {key}", ~self.df.duplicated(key, keep=False))

    def set_missing(self, label, column, mask):
        """Set a column to missing where mask is True."""
        mask = mask.fillna(False).astype(bool) & self.df[column].notna()
        self.df[column] = self.df[column].mask(mask)
        self.logger.info("%s: %s | %d values changed", self.table, label, mask.sum())

    def limit_range(self, column, low, high):
        """Set values outside the plausible range to missing."""
        self.set_missing(f"{column} outside {low}-{high} set to missing", column,
                         ~self.df[column].between(low, high))

    def keep_categories(self, column, allowed):
        """Set values that are not in the allowed list to missing."""
        self.set_missing(f"{column} other than {'/'.join(map(str, allowed))} set to missing",
                         column, ~self.df[column].isin(allowed))

    def upper_case(self, column):
        self.df[column] = self.df[column].str.upper()

    def log_count(self, label, mask):
        self.logger.info("%s: %s: %d rows", self.table, label, mask.fillna(False).sum())

    def log_categories(self, column):
        """Log how often each category occurs. Never use on free text or IDs."""
        for value, n in self.df[column].value_counts(dropna=False).items():
            self.logger.info("%s: %s = %s: %d", self.table, column, value, n)

    def save(self, key):
        """Log missing values, then write the parquet file sorted by key."""
        rows = len(self.df)
        for column in self.df.columns:
            n = self.df[column].isna().sum()
            self.logger.info("%s: %s missing: %d (%.1f%%)",
                             self.table, column, n, 100 * n / rows if rows else 0)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.df.sort_values(key).to_parquet(self.output, index=False)
        self.logger.info("%s: saved %d rows, %d patients", self.table, *self._counts())
