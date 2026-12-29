# Freight Rate Prediction

Predicts the posted rate of a truckload from lane, distance, equipment, weight, date and market conditions.
Trained on January–October 2025; predicts November–December 2025.

## Run

Python 3.10+. The supplied datasets are not redistributed here, so first copy `train_test.csv` and
`validation.csv` into `data/`.

```bash
python -m pip install -r requirements.txt
python validate.py    # backtests and ablations -> reports/backtest.csv
python predict.py     # validation_predictions.csv + data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python figures.py     # optional: figures used in the report
```

## Results

Trained on January–August, tested on September–October:

| Model | MAE | MAPE | Median APE | MAE, clean labels |
|---|---|---|---|---|
| **Final model** | **$84** | **3.8%** | **1.0%** | **$28** |
| LightGBM (untuned) | $111 | 4.8% | 2.1% | $56 |
| LightGBM + `quote_signal` | $112 | 4.8% | 2.0% | $56 |

About 1.4% of posted rates are corrupted (off by more than 2x). They cannot be predicted and account for most
of the overall MAE. "Clean labels" leaves out rows whose error exceeds a factor of about 1.6.
All splits and ablations are in [reports/backtest.csv](reports/backtest.csv).

## What the data showed

- **`quote_signal` is a trap, so it is not used.** It almost equals the true rate per mile in Jan–Mar, Jun and Sep,
  is inverted in Apr, May, Jul and Oct, and is noise in August. In November and December it is uncorrelated with distance
  and equipment, which real rates never are, so it carries no usable signal there. A random split hides this.
- **Quarter-end ramp.** Rates climb about 4% through March, June and September, then reset. Flatbed climbs more.
  December is also a quarter end.
- **Market level shifts.** `market_index` steps up on Apr 16, down on Jul 25 and up on Oct 3, and rates move with it.
- **Data quality.** Negative weights (sign errors) become absolute values; missing weights get the training median;
  missing market values get that day's median; corrupted labels are dropped from training only.
- **Eight cities appear only in the final set** (12% of its loads), so location is modelled with smooth functions of coordinates.

## Model

Ridge regression on log(rate per mile): splines for distance, weight and coordinates; one-hot equipment and cities;
market index, linear trend, regime flag and quarter-end ramp; plus a shrunken offset per lane.
An additive model can extend a trend past October. Trees cannot.

## Limitations

- With only ten months of labels, annual seasonality cannot be separated from trend. A holiday effect in
  late December would be missed.
- The ramp and regime features were found by exploring all ten months, so the later backtests are slightly optimistic.
- Predictions use the `market_index` supplied for November and December. Real forecasting would need a forecast of it.

## Layout

| Path | Purpose |
|---|---|
| `freight/features.py` | Cleaning and features |
| `freight/model.py` | Model |
| `validate.py` | Backtests, unseen-city test, ablations |
| `predict.py` | Final predictions |
| `score.py` | Scorer supplied with the assessment |
