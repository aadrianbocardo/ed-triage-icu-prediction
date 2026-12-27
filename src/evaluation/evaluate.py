"""Final evaluation. This is the only step that loads the test set."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common import PROJECT_DIR
from src.evaluation import figures
from src.evaluation.metrics import (
    RankedScores,
    bootstrap,
    calibration_slope,
    calibration_table,
    interval,
)
from src.features.build import HISTORY
from src.models.estimators import prepare

MODEL_NAMES = ["acuity_alone", "logistic_without_acuity", "logistic_with_acuity",
               "catboost_without_acuity", "catboost_with_acuity"]
KEY_MODELS = ["acuity_alone", "logistic_with_acuity", "catboost_with_acuity"]
COMPARISONS = [("logistic_with_acuity", "acuity_alone"), ("catboost_with_acuity", "acuity_alone"),
               ("catboost_with_acuity", "logistic_with_acuity"),
               ("catboost_with_acuity", "catboost_without_acuity")]
FEATURE_GROUPS = {
    "Age": ["age"], "Sex": ["gender"], "Arrival transport": ["arrival_transport"], "Acuity": ["acuity"],
    "Chief complaint": ["chiefcomplaint"], "Heart rate": ["heartrate"], "Breathing rate": ["resprate"],
    "Oxygen level": ["o2sat"], "Temperature": ["temperature"], "Blood pressure": ["sbp", "dbp"],
    "Pain": ["pain_score", "pain_not_scored"],
    "History": [f"{prefix}_{h}" for prefix in ("previous", "days_since") for h in HISTORY],
}


def load_visits(output_dir, split_column, part):
    """Load one part, with transfers, both outcomes and all features."""
    splits = pd.read_parquet(output_dir / "splits.parquet")
    subjects = splits.loc[splits[split_column] == part, "subject_id"]
    outcomes = pd.read_parquet(output_dir / "cohort_with_transfers.parquet",
                               columns=["stay_id", "ed_transfer", "icu_24h", "icu_or_death_24h"])
    features = pd.read_parquet(output_dir / "features.parquet")
    features = features[features["subject_id"].isin(subjects)]
    return features.merge(outcomes, on="stay_id", validate="one_to_one").reset_index(drop=True)


def subgroups(visits):
    """Name -> True/False mask for each group of visits."""
    age = pd.cut(visits["age"].astype(float), [17, 39, 64, 79, 200],
                 labels=["18-39", "40-64", "65-79", "80+"])
    groups = {f"age {band}": age == band for band in age.cat.categories}
    groups |= {"women": visits["gender"] == "F", "men": visits["gender"] == "M",
               "acuity recorded": visits["acuity"] != "missing",
               "acuity missing": visits["acuity"] == "missing"}
    return {name: mask.to_numpy(dtype=bool) for name, mask in groups.items()}


def permutation_importance(model, visits, target, seed, repeats=3):
    """How much worse the model gets when one feature group is shuffled."""
    rng = np.random.default_rng(seed)
    visits = prepare(visits)
    truth = visits[target]
    base = RankedScores(truth, model.predict(visits)).measure()["auprc"]
    rows = []
    for name, columns in FEATURE_GROUPS.items():
        drops = []
        for _ in range(repeats):
            shuffled = visits.copy()
            shuffled[columns] = visits[columns].to_numpy()[rng.permutation(len(visits))]
            drops.append(base - RankedScores(truth, model.predict(shuffled)).measure()["auprc"])
        rows.append({"feature": name, "auprc_drop": np.mean(drops)})
    return pd.DataFrame(rows).sort_values("auprc_drop", ascending=False)


def evaluate(config, logger, figure_dir=PROJECT_DIR / "docs" / "figures"):
    output_dir = Path(config["paths"]["output_dir"])
    results_dir = output_dir / "evaluation"
    results_dir.mkdir(parents=True, exist_ok=True)
    samples, seed = config["evaluation"]["bootstrap_samples"], config["seed"]
    shares = config["evaluation"]["flagged_shares"]
    rows = []

    if (results_dir / "results.csv").exists():
        logger.warning("evaluation: the test set was already used before. "
                       "Do not change the models because of these results.")

    def report(analysis, visits, risks, names, target="icu_24h", compare=False):
        """Log and store results for a set of visits."""
        truth = visits[target].to_numpy(dtype=float)
        logger.info("evaluation [%s]: %d visits, %d patients, %d cases (%.1f%%)", analysis, len(visits),
                    visits["subject_id"].nunique(), truth.sum(), 100 * truth.mean() if len(truth) else 0)
        if truth.sum() < 20 or truth.sum() == len(truth):
            logger.info("evaluation [%s]: too few cases to evaluate", analysis)
            return
        estimates, draws = bootstrap(truth, {n: risks[n] for n in names}, visits["subject_id"], samples, seed)
        for name in names:
            row = {"analysis": analysis, "model": name}
            text = []
            for metric, value in estimates[name].items():
                low, high = interval(draws[name][metric])
                row |= {metric: value, f"{metric}_low": low, f"{metric}_high": high}
                text.append(f"{metric.upper()} {value:.4f} ({low:.4f} to {high:.4f})")
            row["observed_to_predicted"] = truth.mean() / risks[name].mean()
            rows.append(row)
            logger.info("evaluation [%s]: %s | %s | observed/predicted %.2f", analysis, name,
                        ", ".join(text), row["observed_to_predicted"])
        for first, second in COMPARISONS if compare else []:
            for metric in ("auroc", "auprc"):
                low, high = interval(draws[first][metric] - draws[second][metric])
                logger.info("evaluation [%s]: %s minus %s, %s: %+.4f (%+.4f to %+.4f)", analysis, first,
                            second, metric.upper(),
                            estimates[first][metric] - estimates[second][metric], low, high)

    def predict(visits, split_column):
        return {name: joblib.load(output_dir / "models" / split_column / f"{name}.joblib").predict(visits)
                for name in MODEL_NAMES}

    # Main test set
    everyone = load_visits(output_dir, "main_split", "test")
    all_risks = predict(everyone, "main_split")
    main = ~everyone["ed_transfer"].to_numpy(dtype=bool)
    test = everyone[main].reset_index(drop=True)
    risks = {name: risk[main] for name, risk in all_risks.items()}
    truth = test["icu_24h"].to_numpy(dtype=float)
    report("main test", test, risks, MODEL_NAMES, compare=True)

    # How many ICU patients are found for the same number of flags?
    scores = {name: RankedScores(truth, risk) for name, risk in risks.items()}
    for name in MODEL_NAMES:
        for share, found in zip(shares, scores[name].caught(shares), strict=True):
            logger.info("evaluation: flag top %.0f%%: %s finds %.1f%% of ICU cases, precision %.1f%%",
                        100 * share, name, 100 * found, 100 * found * truth.mean() / share)

    # Calibration
    tables = {}
    for name in KEY_MODELS:
        tables[name] = calibration_table(truth, risks[name])
        logger.info("evaluation: %s calibration slope %.2f", name, calibration_slope(truth, risks[name]))
        for row in tables[name].itertuples():
            logger.info("evaluation: %s calibration: %d visits, predicted %.2f%%, observed %.2f%%",
                        name, row.visits, 100 * row.predicted, 100 * row.observed)

    # Subgroups, including one shared cutoff: the riskiest 10% of all visits
    best = "catboost_with_acuity"
    flagged = risks[best] >= np.quantile(risks[best], 0.9)
    for name, mask in subgroups(test).items():
        report(name, test[mask], {n: r[mask] for n, r in risks.items()}, KEY_MODELS)
        cases = mask & (truth == 1)
        if cases.sum() >= 20:
            logger.info("evaluation [%s]: %s at the overall top-10%% cutoff flags %.1f%% of visits "
                        "and finds %.1f%% of ICU cases", name, best,
                        100 * flagged[mask].mean(), 100 * flagged[cases].mean())

    # Sensitivity analyses and the temporal test
    report("ICU or death", test, risks, KEY_MODELS, target="icu_or_death_24h")
    report("transfers included", everyone, all_risks, KEY_MODELS)
    later = load_visits(output_dir, "temporal_split", "test")
    later = later[~later["ed_transfer"].astype(bool)].reset_index(drop=True)
    report("temporal test", later, predict(later, "temporal_split"), MODEL_NAMES, compare=True)

    # Feature importance uses the validation set: it explains, it does not grade.
    validation = load_visits(output_dir, "main_split", "validation")
    validation = validation[~validation["ed_transfer"].astype(bool)].reset_index(drop=True)
    model = joblib.load(output_dir / "models" / "main_split" / f"{best}.joblib")
    ranking = permutation_importance(model, validation, "icu_24h", seed)
    for row in ranking.itertuples():
        logger.info("evaluation: importance of %s: AUPRC drop %.4f", row.feature, row.auprc_drop)

    aurocs = {name: scores[name].measure()["auroc"] for name in KEY_MODELS}
    figures.roc(truth, risks, aurocs, figure_dir / "roc_curve.png")
    figures.precision_recall(truth, risks, figure_dir / "precision_recall.png")
    figures.calibration(tables, figure_dir / "calibration.png")
    figures.caught(scores, figure_dir / "icu_cases_found.png")
    figures.importance(ranking, figure_dir / "feature_importance.png")
    pd.DataFrame(rows).to_csv(results_dir / "results.csv", index=False)
    logger.info("evaluation: saved results and 5 figures")
