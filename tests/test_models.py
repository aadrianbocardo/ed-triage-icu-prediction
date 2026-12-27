"""Models are tested on invented visits only."""

import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.models import train as training
from src.models.estimators import CatBoostModel, LogisticModel, common_words
from tests.fake_visits import make_visits

TARGET = "icu_24h"


@pytest.fixture(scope="module")
def data():
    return make_visits(6000, seed=1), make_visits(3000, seed=2)


def test_common_words_counts_patients_not_visits():
    df = pd.DataFrame({"subject_id": [1, 1, 1, 2, 3], "chiefcomplaint": [
        "rareword n/v", "rareword", "rareword", "n/v, pain", "pain"]})
    assert common_words(df, 2) == ["n/v", "pain"]


@pytest.mark.parametrize("model", [
    LogisticModel(), LogisticModel(use_acuity=False), CatBoostModel(iterations=200),
    CatBoostModel(use_acuity=False, iterations=200)])
def test_models_learn_and_beat_acuity(data, model):
    train, validation = data
    baseline = LogisticModel(acuity_only=True).fit(train, validation, TARGET).predict(validation)
    predicted = model.fit(train, validation, TARGET).predict(validation)
    assert ((predicted >= 0) & (predicted <= 1)).all()
    assert roc_auc_score(validation[TARGET], predicted) > roc_auc_score(validation[TARGET], baseline)


@pytest.mark.parametrize("model_type", [LogisticModel, CatBoostModel])
def test_acuity_is_really_left_out(data, model_type):
    train, validation = data
    model = model_type(use_acuity=False).fit(train, validation, TARGET)
    np.testing.assert_array_equal(model.predict(validation), model.predict(validation.assign(acuity="1")))


@pytest.mark.parametrize("model_type", [LogisticModel, CatBoostModel])
def test_unseen_words_and_categories_do_not_fail(data, model_type):
    train, validation = data
    model = model_type().fit(train, validation, TARGET)
    odd = validation.head(3).assign(chiefcomplaint="zebraword", arrival_transport="BOAT", gender=None)
    assert np.isfinite(model.predict(odd)).all()


def test_train_step_never_loads_test_set(tmp_path, monkeypatch, caplog):
    df = pd.concat([make_visits(3000, seed=s) for s in (1, 2, 3)], ignore_index=True)
    df.drop(columns=TARGET).to_parquet(tmp_path / "features.parquet")
    df[["stay_id", TARGET]].to_parquet(tmp_path / "cohort.parquet")
    part = pd.Series(["train", "validation", "test"]).repeat(3000).to_numpy()
    splits = pd.DataFrame({"subject_id": df["subject_id"], "main_split": part, "temporal_split": part})
    splits.drop_duplicates().to_parquet(tmp_path / "splits.parquet")

    loaded, original = [], training.load_part
    monkeypatch.setattr(training, "load_part",
                        lambda *args: loaded.append(args[2]) or original(*args))
    config = {"paths": {"output_dir": tmp_path}, "seed": 42, "resources": {"threads": 4},
              "features": {"chief_complaint_min_patients": 50},
              "models": {"logistic_alpha": [1, 10], "catboost_depth": [4], "catboost_learning_rate": 0.1,
                         "catboost_iterations": 50}}
    with caplog.at_level(logging.INFO):
        training.train_logistic(config, logging.getLogger("test"))
        training.train_catboost(config, logging.getLogger("test"))
        training.describe_models(config, logging.getLogger("test"))
    assert set(loaded) == {"train", "validation"}
    models = {p.stem for p in (tmp_path / "models" / "main_split").iterdir()}
    assert models == {"acuity_alone", "logistic_without_acuity", "logistic_with_acuity",
                      "catboost_without_acuity", "catboost_with_acuity"}
    saved = joblib.load(tmp_path / "models" / "main_split" / "catboost_with_acuity.joblib")
    assert len(saved.predict(df.head())) == 5
    assert "overdose" not in caplog.text
    assert f"trees={saved.model.tree_count_} (maximum 50)" in caplog.text
    assert caplog.text.count("chosen (main_split)") == 5
