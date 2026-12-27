"""Invented visits with a known pattern, for testing the models."""

import numpy as np
import pandas as pd

from src.features.build import NUMERIC


def make_visits(n, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(50, 10, n) for c in NUMERIC})
    df.insert(0, "stay_id", np.arange(n) + seed * 10_000_000)
    df.insert(0, "subject_id", df["stay_id"] // 2)
    df["gender"] = rng.choice(["F", "M"], n)
    df["arrival_transport"] = rng.choice(["WALK IN", "AMBULANCE"], n)
    df["acuity"] = rng.choice(["1", "2", "3", "missing"], n, p=[0.1, 0.3, 0.55, 0.05])
    df["pain_not_scored"] = rng.random(n) < 0.1
    df["chiefcomplaint"] = rng.choice(["chest pain", "n/v, fever", "overdose", ""], n)
    risk = (-5 + 2.5 * (df["acuity"] == "1") + 2 * (df["chiefcomplaint"] == "overdose")
            + 1.5 * (df["heartrate"] > 60))
    df["icu_24h"] = rng.random(n) < 1 / (1 + np.exp(-risk))
    df.loc[rng.random(n) < 0.1, "heartrate"] = np.nan
    df.loc[rng.random(n) < 0.8, "days_since_icu_stays"] = np.nan
    return df
