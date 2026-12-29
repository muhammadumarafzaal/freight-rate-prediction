"""Robust additive model for log(rate per mile)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

from .features import COORDS

CALENDAR = ["trend", "regime", "quarter_end", "quarter_end_flatbed", "quarter_end_reefer"]
OUTLIER_LOG_ERROR = 0.20  # corrupted labels are off by >2x; normal noise is about 0.02


class RateModel:
    """Ridge on spline/one-hot features, plus a shrunken per-lane offset.

    Training labels further than OUTLIER_LOG_ERROR from the fit are dropped and the model
    is refitted. This only ever happens inside `fit`, never on evaluation rows.
    """

    def __init__(self, calendar=CALENDAR, city=True, lane_shrinkage: float | None = 4.0, alpha=1.0):
        self.calendar, self.city = list(calendar), city
        self.lane_shrinkage, self.alpha = lane_shrinkage, alpha

    def _pipeline(self):
        spline = lambda knots: SplineTransformer(n_knots=knots, degree=3, extrapolation="linear")
        steps = [
            ("equipment", OneHotEncoder(handle_unknown="ignore"), ["equipment"]),
            ("distance", spline(10), ["log_distance"]),
            ("weight", make_pipeline(SimpleImputer(strategy="median"), spline(5)), ["weight"]),
            ("time", "passthrough", ["market_index"] + self.calendar),
            ("geo", spline(5), COORDS),  # smooth, so it carries over to unseen cities
        ]
        if self.city:
            steps.append(("city", OneHotEncoder(handle_unknown="ignore"), ["pickup", "delivery"]))
        return make_pipeline(ColumnTransformer(steps), Ridge(self.alpha))

    def fit(self, X: pd.DataFrame, log_rpm: pd.Series) -> "RateModel":
        keep = np.ones(len(X), bool)
        for _ in range(3):
            self.pipe_ = self._pipeline().fit(X[keep], log_rpm[keep])
            residual = log_rpm - self.pipe_.predict(X)
            keep = (residual.abs() < OUTLIER_LOG_ERROR).to_numpy()
        self.kept_ = keep
        self.lane_ = pd.Series(dtype=float)
        if self.lane_shrinkage is not None:
            by_lane = residual[keep].groupby(X["lane"][keep])
            self.lane_ = by_lane.sum() / (by_lane.count() + self.lane_shrinkage)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predicted log rate per mile. Unseen lanes get a zero lane offset."""
        return self.pipe_.predict(X) + X["lane"].map(self.lane_).fillna(0.0).to_numpy()

    def predict_rate(self, X: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict(X) + X["log_distance"].to_numpy())
