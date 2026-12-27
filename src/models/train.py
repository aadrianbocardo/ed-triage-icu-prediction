"""Train the models and choose their settings on the validation set."""

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.models.estimators import CatBoostModel, LogisticModel

TARGET = "icu_24h"


def load_part(output_dir, split_column, part):
    """Load one part of the main cohort, with features and outcome."""
    splits = pd.read_parquet(output_dir / "splits.parquet")
    subjects = splits.loc[splits[split_column] == part, "subject_id"]
    cohort = pd.read_parquet(output_dir / "cohort.parquet", columns=["stay_id", TARGET])
    features = pd.read_parquet(output_dir / "features.parquet")
    features = features[features["subject_id"].isin(subjects)]
    return features.merge(cohort, on="stay_id", validate="one_to_one").reset_index(drop=True)


def candidates(config):
    """For each model name, the versions to compare on the validation set."""
    m = config["models"]
    words = {"min_patients": config["features"]["chief_complaint_min_patients"]}
    trees = {**words, "learning_rate": m["catboost_learning_rate"], "iterations": m["catboost_iterations"],
             "threads": config["resources"]["threads"], "seed": config["seed"]}
    result = {"acuity_alone": [("default", LogisticModel(acuity_only=True))]}
    for suffix, use_acuity in (("without_acuity", False), ("with_acuity", True)):
        result[f"logistic_{suffix}"] = [
            (f"alpha={a}", LogisticModel(use_acuity, alpha=a, **words)) for a in m["logistic_alpha"]]
        result[f"catboost_{suffix}"] = [
            (f"depth={d}", CatBoostModel(use_acuity, depth=d, **trees)) for d in m["catboost_depth"]]
    return result


def train_logistic(config, logger):
    """Train acuity alone and the logistic models (fast)."""
    train_models(config, logger, ("acuity", "logistic"))


def train_catboost(config, logger):
    """Train the CatBoost models (slow)."""
    train_models(config, logger, ("catboost",))


def train_models(config, logger, families):
    output_dir = Path(config["paths"]["output_dir"])
    for split_column in ("main_split", "temporal_split"):
        # The test set is never loaded here.
        train = load_part(output_dir, split_column, "train")
        validation = load_part(output_dir, split_column, "validation")
        truth = validation[TARGET]
        logger.info("models (%s): train %d visits, validation %d visits",
                    split_column, len(train), len(validation))
        folder = output_dir / "models" / split_column
        folder.mkdir(parents=True, exist_ok=True)

        for name, versions in candidates(config).items():
            if not name.startswith(families):
                continue
            best = None
            for label, model in versions:
                start = time.perf_counter()
                predicted = model.fit(train, validation, TARGET).predict(validation)
                loss = log_loss(truth, predicted)
                logger.info("models (%s): %s %s: validation log loss %.4f (%.0f s)",
                            split_column, name, label, loss, time.perf_counter() - start)
                # Log loss rewards accurate risks, not only a good ranking.
                if best is None or loss < best[0]:
                    best = (loss, label, model, predicted)
            _, label, model, predicted = best
            logger.info(
                "models (%s): %s chosen %s | validation AUROC %.3f, AUPRC %.3f, Brier %.4f",
                split_column, name, label, roc_auc_score(truth, predicted),
                average_precision_score(truth, predicted), brier_score_loss(truth, predicted))
            joblib.dump(model, folder / f"{name}.joblib")


def describe_models(config, logger):
    """Log the chosen settings of every saved model. Loads no patient data."""
    folder = Path(config["paths"]["output_dir"]) / "models"
    for path in sorted(folder.glob("*/*.joblib")):
        model = joblib.load(path)
        if isinstance(model, CatBoostModel):
            settings = (f"depth={model.settings['depth']}, trees={model.model.tree_count_} "
                        f"(maximum {model.settings['iterations']})")
        else:
            settings = f"alpha={model.alpha}"
        logger.info("chosen (%s): %s: %s", path.parent.name, path.stem, settings)
