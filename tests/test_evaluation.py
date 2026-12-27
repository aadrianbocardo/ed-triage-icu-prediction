"""Evaluation is tested on invented visits only."""

import logging

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.evaluation import evaluate as evaluation
from src.evaluation.metrics import RankedScores, bootstrap, calibration_slope, calibration_table
from src.models.estimators import CatBoostModel, LogisticModel
from tests.fake_visits import make_visits


@pytest.mark.parametrize("decimals", [1, 6])  # 1 decimal creates many ties
def test_measures_match_scikit_learn(decimals):
    rng = np.random.default_rng(0)
    truth = rng.random(2000) < 0.1
    risk = np.round(np.clip(rng.random(2000) * 0.6 + 0.3 * truth, 0, 1), decimals)
    weights = rng.integers(0, 3, 2000).astype(float)
    for w in (None, weights):
        ours = RankedScores(truth, risk).measure(w)
        assert ours["auroc"] == pytest.approx(roc_auc_score(truth, risk, sample_weight=w))
        assert ours["auprc"] == pytest.approx(average_precision_score(truth, risk, sample_weight=w))
        assert ours["brier"] == pytest.approx(brier_score_loss(truth, risk, sample_weight=w))


def test_caught():
    truth = [1, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    perfect = RankedScores(truth, truth)
    assert perfect.caught([0.1, 0.2, 1]).tolist() == [0.5, 1, 1]


def test_bootstrap_resamples_patients():
    rng = np.random.default_rng(0)
    truth, risk = rng.random(300) < 0.3, rng.random(300)
    single = bootstrap(truth, {"m": risk}, np.arange(300), 300, 1)[1]["m"]["auroc"].std()
    # The same visits copied 4 times per patient add no information.
    copied = bootstrap(np.repeat(truth, 4), {"m": np.repeat(risk, 4)},
                       np.repeat(np.arange(300), 4), 300, 1)[1]["m"]["auroc"].std()
    assert copied == pytest.approx(single)


def test_calibration():
    rng = np.random.default_rng(0)
    risk = rng.uniform(0.02, 0.6, 40_000)
    truth = rng.random(40_000) < risk
    assert calibration_slope(truth, risk) == pytest.approx(1, abs=0.05)
    logit = np.log(risk / (1 - risk))
    assert calibration_slope(truth, 1 / (1 + np.exp(-2 * logit))) == pytest.approx(0.5, abs=0.05)
    table = calibration_table(truth, risk)
    assert len(table) == 10 and np.allclose(table["predicted"], table["observed"], atol=0.03)


def test_full_evaluation(tmp_path, caplog):
    sizes = {"train": 6000, "validation": 3000, "test": 6000}
    parts = {p: make_visits(n, seed=i + 1) for i, (p, n) in enumerate(sizes.items())}
    df = pd.concat(parts.values(), ignore_index=True)
    df["age"] = np.random.default_rng(0).integers(18, 92, len(df))
    part = np.repeat(list(sizes), list(sizes.values()))
    df.drop(columns="icu_24h").to_parquet(tmp_path / "features.parquet")
    df[["stay_id", "icu_24h"]].assign(
        ed_transfer=np.arange(len(df)) % 50 == 0, icu_or_death_24h=df["icu_24h"]
    ).to_parquet(tmp_path / "cohort_with_transfers.parquet")
    pd.DataFrame({"subject_id": df["subject_id"], "main_split": part, "temporal_split": part}
                 ).drop_duplicates().to_parquet(tmp_path / "splits.parquet")
    models = {"acuity_alone": LogisticModel(acuity_only=True),
              "logistic_without_acuity": LogisticModel(use_acuity=False),
              "logistic_with_acuity": LogisticModel(),
              "catboost_without_acuity": CatBoostModel(use_acuity=False, iterations=100),
              "catboost_with_acuity": CatBoostModel(iterations=100)}
    for split in ("main_split", "temporal_split"):
        (tmp_path / "models" / split).mkdir(parents=True)
    for name, model in models.items():
        model.fit(parts["train"], parts["validation"], "icu_24h")
        for split in ("main_split", "temporal_split"):
            joblib.dump(model, tmp_path / "models" / split / f"{name}.joblib")

    config = {"paths": {"output_dir": tmp_path}, "seed": 42,
              "evaluation": {"bootstrap_samples": 30, "flagged_shares": [0.05, 0.1]}}
    with caplog.at_level(logging.INFO):
        evaluation.evaluate(config, logging.getLogger("test"), figure_dir=tmp_path / "figures")
    results = pd.read_csv(tmp_path / "evaluation" / "results.csv").set_index(["analysis", "model"])
    main = results.loc["main test"]
    assert main.loc["catboost_with_acuity", "auroc"] > main.loc["acuity_alone", "auroc"]
    assert (main["auroc_low"] < main["auroc"]).all() and (main["auroc"] < main["auroc_high"]).all()
    assert {"women", "age 80+", "acuity recorded", "ICU or death", "transfers included",
            "temporal test"} <= set(results.index.get_level_values(0))
    assert "main test]: 5880 visits" in caplog.text and "transfers included]: 6000 visits" in caplog.text
    assert "already used" not in caplog.text
    assert len(list((tmp_path / "figures").glob("*.png"))) == 5
