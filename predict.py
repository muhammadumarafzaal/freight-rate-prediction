"""Fit on all labelled data, then fill validation_predictions.csv and the December inputs.

Usage: python predict.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from freight.features import build, city_coordinates, daily_market, load
from freight.model import RateModel

DATA = Path(__file__).parent / "data"


def main() -> None:
    train, final = load(DATA / "train_test.csv"), load(DATA / "validation.csv")
    market = daily_market(train, final)
    model = RateModel().fit(build(train, market), np.log(train["posted_rate"] / train["distance"]))
    print(f"Trained on {model.kept_.sum():,} loads; dropped {(~model.kept_).sum()} corrupted labels.")

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    rates = pd.Series(model.predict_rate(build(final, market)), index=final["load_id"])
    template["predicted_rate"] = template["load_id"].map(rates).round(2)
    template.to_csv(DATA.parent / "validation_predictions.csv", index=False)

    # The December rows carry no coordinates or market index: look both up.
    path = DATA / "december_chart_inputs.csv"
    december = pd.read_csv(path)
    rows = december.assign(date=pd.to_datetime(december["date"]), market_index=np.nan)
    cities = city_coordinates(train, final)
    for side in ("pickup", "delivery"):
        rows[f"{side}_lat"] = rows[side].map(cities["lat"])
        rows[f"{side}_lon"] = rows[side].map(cities["lon"])
    december["predicted_rate"] = model.predict_rate(build(rows, market)).round(2)
    december.to_csv(path, index=False)
    print(f"Wrote {len(template):,} validation and {len(december)} December predictions.")


if __name__ == "__main__":
    main()
