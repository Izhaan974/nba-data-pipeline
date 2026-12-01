# NBA Data Pipeline

An end-to-end data pipeline that collects NBA game data from public APIs, engineers predictive features from raw box scores, and trains models to estimate game outcomes and score differentials.

Built in Python with pandas, scikit-learn, and NumPy.

## What it does

The pipeline turns raw game records into a modelling dataset and evaluates two models against a held-out time slice:

- **Outcome classification** — logistic regression estimating the probability that the home team wins, scored on log loss
- **Score differential** — Ridge regression estimating the final point margin, scored on mean absolute error

The dataset covers roughly 12,600 team-game records across 11 seasons, assembled from three external JSON API endpoints.

## How it works

```
run_all.py
  |
  +-- update_data.py        collect and refresh game records
  +-- train_model_v3.py     engineer features, train, evaluate
  +-- predict_game_v3.py    generate predictions for a matchup
```

Running `python run_all.py` executes all three in order.

### Data collection

`get_data.py` pulls game logs from the NBA stats API and writes `raw_games.csv`. Each game appears twice, once per team.

`prepare_data.py` reshapes this into one row per game by splitting rows on the `MATCHUP` field, then merging the home and away halves on game ID and date. It derives `HOME_WIN` and `POINT_DIFF` as the two prediction targets, and writes `games_clean.csv`.

`update_injuries.py` parses the league's published daily injury report, which is distributed as a PDF rather than through an API. It uses `pdfplumber` to extract the table, scores each parse for completeness, and rejects reports that come back malformed rather than writing partial data downstream.

### Feature engineering

Features are built from each team's recent history rather than from the current game:

- Rolling 10-game averages of points scored and points allowed
- Days of rest since the previous game
- Schedule density (games played in a recent window)
- Home and away splits

### Preventing target leakage

A rolling average that includes the current game leaks the outcome into the feature. Every rolling window is lagged by one game before it is computed:

```python
teamlog["AVG_FOR_L10"] = (
    teamlog.groupby("TEAM")["PTS_FOR"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)
```

The `.shift(1)` is what makes the feature legitimate. Without it, the model would be told part of the answer.

### Evaluation

The train/test split is strictly time-ordered, not random:

```python
split = int(len(g) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
```

A random split would let the model train on future games and predict past ones, which inflates the score and would not survive contact with real use. The earliest 80 percent of games train the model; the most recent 20 percent test it.

Classification is scored on log loss rather than accuracy alone, because a model that says 51 percent and a model that says 95 percent can both be "correct" while being very different models. Log loss penalizes confident wrong answers. Regression is scored on mean absolute error, reported in points.

## Files

| File | Purpose |
|---|---|
| `run_all.py` | Entry point; runs the pipeline in order |
| `get_data.py` | Pulls raw game logs from the API |
| `prepare_data.py` | Reshapes to one row per game, derives targets |
| `update_data.py` | Refreshes the dataset with new games |
| `update_injuries.py` | Parses the daily injury report PDF |
| `train_model_v3.py` | Feature engineering, training, evaluation (current) |
| `predict_game_v3.py` | Predictions for a single matchup (current) |
| `train_model.py`, `train_model_v2.py` | Earlier training iterations |
| `predict_game.py`, `predict_game_v2.py` | Earlier prediction iterations |
| `train_margin_model.py` | Standalone margin model |
| `train_win_model_calibrated.py` | Experiment in probability calibration |

The `v3` files are the current versions. Earlier numbered versions are kept to show how the approach changed.

## Running it

```bash
pip install pandas scikit-learn numpy nba_api pdfplumber
python run_all.py
```

Data collection hits a public API with no key required, but it rate-limits, so a full historical pull takes a few minutes.

## Known limitations

Documented honestly rather than left for a reader to find:

- **Team identity is encoded as a raw integer ID.** The model therefore treats team 1610612747 as numerically greater than team 1610612738, which is meaningless. These should be one-hot encoded.
- **Probability calibration is not wired into the main pipeline.** `train_win_model_calibrated.py` applies sigmoid calibration, but `run_all.py` does not call it, so the probabilities the pipeline outputs are uncalibrated logistic regression scores.
- **Models are not persisted.** Each run retrains from scratch rather than loading a saved model, which is fine at this dataset size but would not scale.
- **No cross-validation.** Evaluation is a single time-ordered holdout. Rolling-origin cross-validation would give a more stable estimate.

## Next steps

One-hot encode team identity, move calibration into the main pipeline, add model persistence, and replace the single holdout with rolling-origin cross-validation.
