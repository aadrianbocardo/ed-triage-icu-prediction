"""Performance measures and patient-level confidence intervals."""

import numpy as np
import pandas as pd


class RankedScores:
    """Sort the predictions once, so thousands of resamples stay fast.

    Results match scikit-learn (checked in tests/test_evaluation.py).
    """

    def __init__(self, truth, risk):
        truth, risk = np.asarray(truth, dtype=float), np.asarray(risk, dtype=float)
        self.order = np.argsort(-risk, kind="stable")
        self.truth, risk = truth[self.order], risk[self.order]
        self.squared_error = (risk - self.truth) ** 2
        # Visits with the same risk must be treated as one step.
        self.ends = np.append(np.flatnonzero(np.diff(risk)), len(risk) - 1)

    def measure(self, weights=None):
        w = np.ones(len(self.truth)) if weights is None else weights[self.order]
        tp = np.append(0, np.cumsum(w * self.truth)[self.ends])
        fp = np.append(0, np.cumsum(w * (1 - self.truth))[self.ends])
        if tp[-1] == 0 or fp[-1] == 0:
            return {"auroc": np.nan, "auprc": np.nan, "brier": np.nan}
        flagged = tp + fp
        precision = np.divide(tp, flagged, out=np.zeros_like(tp), where=flagged > 0)
        return {"auroc": np.trapezoid(tp, fp) / (tp[-1] * fp[-1]),
                "auprc": float(np.sum(np.diff(tp) * precision[1:]) / tp[-1]),
                "brier": float(np.sum(w * self.squared_error) / w.sum())}

    def caught(self, shares):
        """Share of ICU cases found when flagging the riskiest `shares` of visits."""
        flagged = np.append(0, self.ends + 1) / len(self.truth)
        found = np.append(0, np.cumsum(self.truth)[self.ends]) / self.truth.sum()
        return np.interp(shares, flagged, found)


def bootstrap(truth, risks, patients, samples, seed):
    """Measure each model, with intervals from resampling whole patients.

    A patient's visits are related, so resampling single visits would make the
    intervals too narrow. All models share each resample, so their differences
    can be compared fairly.
    Returns (estimates, resampled values), both keyed by model name.
    """
    ranked = {name: RankedScores(truth, risk) for name, risk in risks.items()}
    codes, unique = pd.factorize(np.asarray(patients))
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in risks}
    for _ in range(samples):
        times_drawn = np.bincount(rng.integers(0, len(unique), len(unique)), minlength=len(unique))
        weights = times_drawn[codes].astype(float)
        for name, scores in ranked.items():
            draws[name].append(scores.measure(weights))
    estimates = {name: scores.measure() for name, scores in ranked.items()}
    return estimates, {name: pd.DataFrame(d) for name, d in draws.items()}


def interval(values):
    """95% confidence interval from resampled values."""
    return tuple(np.nanpercentile(values, [2.5, 97.5]))


def calibration_slope(truth, risk, steps=25):
    """1 is ideal. Below 1, high risks are too high and low risks too low."""
    truth, risk = np.asarray(truth, dtype=float), np.clip(np.asarray(risk, dtype=float), 1e-6, 1 - 1e-6)
    x = np.column_stack([np.ones(len(risk)), np.log(risk / (1 - risk))])
    beta = np.array([0.0, 1.0])
    for _ in range(steps):  # logistic regression by Newton's method
        p = 1 / (1 + np.exp(-x @ beta))
        beta += np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x, x.T @ (truth - p))
    return beta[1]


def calibration_table(truth, risk, groups=10):
    """Average predicted risk and observed ICU rate, from low to high risk."""
    df = pd.DataFrame({"truth": np.asarray(truth, dtype=float), "risk": np.asarray(risk)})
    bins = pd.qcut(df["risk"], groups, duplicates="drop")
    return df.groupby(bins, observed=True).agg(
        visits=("truth", "size"), predicted=("risk", "mean"), observed=("truth", "mean")
    ).reset_index(drop=True)
