"""All patients below are invented."""

import pandas as pd

from src.features.build import CATEGORICAL, NUMERIC, TEXT, add_history
from src.features.split import assign_splits

SETTINGS = {"train": 0.7, "validation": 0.15,
            "temporal": {"train": ["A", "B"], "validation": ["C"], "test": ["D"]}}


def fake_patients(n):
    return pd.DataFrame({"subject_id": range(n), "anchor_year_group": ["A", "B", "C", "D"] * (n // 4)})


def test_split_sizes_and_repeatability():
    patients = fake_patients(1000)
    first = assign_splits(patients, SETTINGS, seed=42)
    assert first["main_split"].value_counts().to_dict() == {"train": 700, "validation": 150, "test": 150}
    assert first["subject_id"].is_unique
    # Same seed: same split, even if the rows arrive in another order.
    shuffled = assign_splits(patients.sample(frac=1, random_state=1), SETTINGS, seed=42)
    pd.testing.assert_frame_equal(first, shuffled)
    assert not first.equals(assign_splits(patients, SETTINGS, seed=1))


def test_temporal_split():
    result = assign_splits(fake_patients(4), SETTINGS, seed=42)
    assert result["temporal_split"].tolist() == ["train", "train", "validation", "test"]


def test_history_uses_only_the_past():
    day = pd.Timestamp("2150-01-01")
    visits = pd.DataFrame({
        "stay_id": [1, 2, 3, 4, 5], "subject_id": pd.array([1, 1, 1, 2, 3], dtype="Int64"),
        "intime": [day, day + pd.Timedelta(days=10), day + pd.Timedelta(days=30), day, day]})
    events = pd.DataFrame({
        "subject_id": pd.array([1, 1, 1, 1, 2, 3], dtype="Int64"),
        "end": [day + pd.Timedelta(days=1), day + pd.Timedelta(days=20), day + pd.Timedelta(days=20),
                pd.NaT, day + pd.Timedelta(days=5), day]})
    result = add_history(visits, events, "end", "x").set_index("stay_id")
    # Patient 2's event ends later; patient 3's ends exactly at arrival.
    assert result["previous_x"].sort_index().tolist() == [0, 1, 3, 0, 0]
    assert result.loc[2, "days_since_x"] == 9 and result.loc[3, "days_since_x"] == 10
    assert result.loc[[1, 4, 5], "days_since_x"].isna().all()


def test_no_future_information_in_feature_list():
    forbidden = {"outtime", "disposition", "hadm_id", "icu_24h", "icu_or_death_24h", "ed_transfer",
                 "anchor_year_group", "dischtime", "deathtime", "intime"}
    assert not forbidden & set(NUMERIC + CATEGORICAL + TEXT)
