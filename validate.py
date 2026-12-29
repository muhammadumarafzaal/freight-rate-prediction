"""Forward-in-time backtests, unseen-city test and ablations.

Usage: python validate.py            (writes reports/backtest.csv)
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from freight.features import COORDS, build, daily_market, load
from freight.model import CALENDAR, RateModel

ROOT = Path(__file__).parent
CUTOFFS = [4, 6, 7, 8]  # train on months <= cutoff, test on the following two months


def metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    error = predicted - actual.to_numpy()
    ape = np.abs(error) / actual.to_numpy()
    clean = np.abs(np.log(predicted / actual.to_numpy())) < 0.5  # corrupted labels are off by more than 2x
    return {
        "n": len(actual),
        "MAE": np.abs(error).mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "MAPE_%": 100 * ape.mean(),
        "median_APE_%": 100 * np.median(ape),
        "MAE_clean": np.abs(error[clean]).mean(),
        "MAPE_clean_%": 100 * ape[clean].mean(),
        "WAPE_%": 100 * np.abs(error).sum() / actual.sum(),
    }


class LightGBM:
    """Tree baseline on the same target, L1 loss so corrupted labels do not dominate."""

    def __init__(self, quote_signal=False):
        self.cols = ["log_distance", "weight", "market_index", "trend", "dow", "month"] + COORDS + ["eq"]
        self.cols += ["quote_signal"] if quote_signal else []

    def fit(self, X, y):
        self.m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.08, num_leaves=31,
                                   n_jobs=1, random_state=0, verbose=-1).fit(X[self.cols], y)
        return self

    def predict_rate(self, X):
        return np.exp(self.m.predict(X[self.cols]) + X["log_distance"])


MODELS = {
    "Final model": lambda: RateModel(),
    "- lane offset": lambda: RateModel(lane_shrinkage=None),
    "- regime flag": lambda: RateModel([c for c in CALENDAR if c != "regime"]),
    "- quarter-end ramp": lambda: RateModel(["trend", "regime"]),
    "- trend": lambda: RateModel([c for c in CALENDAR if c != "trend"]),
    "LightGBM": lambda: LightGBM(),
    "LightGBM + quote_signal": lambda: LightGBM(quote_signal=True),
}


def main() -> None:
    train, final = load(ROOT / "data/train_test.csv"), load(ROOT / "data/validation.csv")
    X = build(train, daily_market(train, final))
    X["dow"], X["month"] = train["date"].dt.dayofweek, train["date"].dt.month
    X["eq"], X["quote_signal"] = X["equipment"].astype("category"), train["quote_signal"]
    rate, month = train["posted_rate"], train["date"].dt.month
    y = np.log(rate / train["distance"])

    jobs = []
    for cutoff in CUTOFFS:
        fit, test = month <= cutoff, (month > cutoff) & (month <= cutoff + 2)
        jobs += [(name, f"months 1-{cutoff} -> {cutoff + 1}-{cutoff + 2}", fit, test) for name in MODELS]
    rng = np.random.default_rng(0)
    shuffled = rng.integers(0, 5, len(train)) == 0
    jobs += [(n, "random 80/20 (misleading)", pd.Series(~shuffled), pd.Series(shuffled))
             for n in ("Final model", "LightGBM", "LightGBM + quote_signal")]
    cities = rng.permutation(sorted(train["pickup"].unique()))
    for i in range(3):  # hide 8 cities, as in the final set, AND test forward in time
        hidden = cities[i * 8 : i * 8 + 8]
        touches = train["pickup"].isin(hidden) | train["delivery"].isin(hidden)
        jobs.append(("Final model", f"unseen cities {i + 1}, 1-8 -> 9-10", (month <= 8) & ~touches, (month > 8) & touches))

    def run(job):
        name, split, fit, test = job
        predicted = np.asarray(MODELS[name]().fit(X[fit], y[fit]).predict_rate(X[test]))
        return {"split": split, "model": name, **metrics(rate[test], predicted)}

    table = pd.DataFrame(Parallel(n_jobs=4)(delayed(run)(job) for job in jobs))
    (ROOT / "reports").mkdir(exist_ok=True)
    table.round(3).to_csv(ROOT / "reports/backtest.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
