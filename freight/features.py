"""Cleaning and feature engineering. Nothing in this module reads the target."""
from __future__ import annotations

import numpy as np
import pandas as pd

COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
STEP_THRESHOLD = 0.08  # week-on-week move in the daily market index that counts as a level shift


def load(path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"])


def daily_market(*frames: pd.DataFrame) -> pd.Series:
    """Median market index per calendar day, across every load quoted that day."""
    stacked = pd.concat([f[["date", "market_index"]] for f in frames])
    return stacked.groupby("date")["market_index"].median().sort_index()


def market_regime(market: pd.Series) -> pd.Series:
    """1 while the market index sits on an elevated plateau, else 0.

    Comparing each day with the same weekday a week earlier cancels the weekly cycle,
    so a level shift shows up as a run of large same-sign differences. Only current and
    past index values are used.
    """
    change = market.diff(7)
    state, previous, out = 0, 0, []
    for value in change.fillna(0.0):
        sign = int(np.sign(value)) if abs(value) > STEP_THRESHOLD else 0
        if sign != 0 and sign != previous:
            state = 1 if sign > 0 else 0
        previous = sign
        out.append(state)
    return pd.Series(out, index=market.index, dtype=float)


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    parts = [
        f[[s, f"{s}_lat", f"{s}_lon"]].set_axis(["city", "lat", "lon"], axis=1)
        for f in frames
        for s in ("pickup", "delivery")
    ]
    return pd.concat(parts).drop_duplicates("city").set_index("city")


def build(frame: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Model matrix. `quote_signal` is deliberately not used (see README)."""
    out = pd.DataFrame(index=frame.index)
    out[["pickup", "delivery", "equipment"]] = frame[["pickup", "delivery", "equipment"]]
    out["lane"] = frame["pickup"] + " > " + frame["delivery"]
    out[COORDS] = frame[COORDS]
    out["log_distance"] = np.log(frame["distance"])

    # Negative weights are sign errors: their magnitudes price like any other load.
    # NaN is imputed inside the model with the training median.
    out["weight"] = frame["weight"].abs()

    day_level = frame["date"].map(market)
    out["market_index"] = frame["market_index"].fillna(day_level)

    date = frame["date"].dt
    out["trend"] = (frame["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.0
    out["regime"] = frame["date"].map(market_regime(market))
    # Rates climb through the last month of each quarter, then reset on the 1st.
    ramp = np.where(date.month % 3 == 0, date.day / date.days_in_month, 0.0)
    out["quarter_end"] = ramp
    out["quarter_end_flatbed"] = ramp * (frame["equipment"] == "Flatbed")
    out["quarter_end_reefer"] = ramp * (frame["equipment"] == "Reefer")
    return out
