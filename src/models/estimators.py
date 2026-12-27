"""The model types. Each one learns its preprocessing from training data only."""

import re

import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.build import CATEGORICAL, NUMERIC

TEXT_COLUMN = "chiefcomplaint"
WORD = r"[a-z]+(?:/[a-z]+)*"  # keeps abbreviations such as "n/v"

# Counts and days have a few very large values. A log scale tames them.
SKEWED = [c for c in NUMERIC if c.startswith(("previous_", "days_since_"))]
REGULAR = [c for c in NUMERIC if c not in SKEWED]


def common_words(train, min_patients):
    """Words used by at least `min_patients` different training patients."""
    per_patient = train.groupby("subject_id")[TEXT_COLUMN].agg(" ".join)
    counter = CountVectorizer(token_pattern=WORD, binary=True)
    patients = np.asarray(counter.fit_transform(per_patient).sum(axis=0)).ravel()
    return sorted(counter.get_feature_names_out()[patients >= min_patients])


def prepare(df):
    """Give every model the same simple column types."""
    df = df.copy()
    df[NUMERIC] = df[NUMERIC].astype("float64")
    for column in CATEGORICAL:
        df[column] = df[column].astype(object).where(df[column].notna(), "missing").astype(str)
    return df


class LogisticModel:
    """Logistic regression. Set acuity_only=True for the baseline."""

    def __init__(self, use_acuity=True, acuity_only=False, alpha=1.0, min_patients=50):
        self.categorical = [c for c in CATEGORICAL if use_acuity or c != "acuity"]
        self.acuity_only = acuity_only
        self.alpha = alpha  # higher values keep the weights smaller
        self.min_patients = min_patients

    def _preprocessing(self, train):
        one_hot = OneHotEncoder(handle_unknown="ignore")
        if self.acuity_only:
            return ColumnTransformer([("acuity", one_hot, ["acuity"])])
        # Fill gaps with the training median and add a "was missing" column.
        def fill():
            return SimpleImputer(strategy="median", add_indicator=True)

        steps = [
            ("numeric", make_pipeline(fill(), StandardScaler()), REGULAR),
            ("skewed", make_pipeline(FunctionTransformer(np.log1p), fill(), StandardScaler()), SKEWED),
            ("categorical", one_hot, self.categorical),
        ]
        words = common_words(train, self.min_patients)
        if words:
            steps.append(("words", TfidfVectorizer(vocabulary=words, token_pattern=WORD), TEXT_COLUMN))
        return ColumnTransformer(steps)

    def fit(self, train, validation, target):
        train = prepare(train)
        self.pipeline = make_pipeline(
            self._preprocessing(train), LogisticRegression(alpha=self.alpha, max_iter=2000))
        self.pipeline.fit(train, train[target])
        return self

    def predict(self, df):
        return self.pipeline.predict_proba(prepare(df))[:, 1]


class CatBoostModel:
    """Gradient-boosted trees. Handles missing numbers and categories itself."""

    def __init__(self, use_acuity=True, depth=6, learning_rate=0.05, iterations=3000,
                 patience=50, min_patients=50, threads=4, seed=42):
        self.categorical = [c for c in CATEGORICAL if use_acuity or c != "acuity"]
        self.min_patients = min_patients
        self.settings = {
            "depth": depth, "learning_rate": learning_rate, "iterations": iterations,
            "early_stopping_rounds": patience, "thread_count": threads, "random_seed": seed,
            "loss_function": "Logloss", "allow_writing_files": False, "verbose": False,
        }

    def _pool(self, df, target=None):
        df = prepare(df)
        # Rare words are removed before the model sees the text.
        df[TEXT_COLUMN] = [" ".join(w for w in re.findall(WORD, text) if w in self.words) or "none"
                           for text in df[TEXT_COLUMN]]
        columns = NUMERIC + self.categorical + [TEXT_COLUMN]
        return Pool(df[columns], None if target is None else df[target].astype(int),
                    cat_features=self.categorical, text_features=[TEXT_COLUMN])

    def fit(self, train, validation, target):
        self.words = set(common_words(train, self.min_patients))
        self.model = CatBoostClassifier(**self.settings)
        # Stops adding trees when the validation loss stops improving.
        self.model.fit(self._pool(train, target), eval_set=self._pool(validation, target))
        return self

    def predict(self, df):
        return self.model.predict_proba(self._pool(df))[:, 1]
