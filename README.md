# NBA Data Pipeline

An end-to-end data pipeline that collects NBA game data from public APIs, engineers predictive features from raw box scores, and trains models to estimate game outcomes and score differentials.

Built in Python with pandas, scikit-learn, and NumPy.

## What it does

The pipeline turns raw game records into a modelling dataset and evaluates two models against a held-out time slice:

- **Outcome classification** — logistic regression estimating the probability that the home team wins, scored on log loss
- **Score differential** — Ridge regression estimating the final point margin, scored on mean absolute error

The dataset covers 12,666 games across 11 seasons (October 2015 to January 2026), assembled from external JSON API endpoints.

## Results

Trained on the earliest 10,095 games (Nov 2015 to Jan 2024), evaluated on the most recent 2,524 games (Jan 2024 to Jan 2026), which the model never sees during training.

| Metric | Model | Baseline | Baseline method |
|---|---|---|---|
| Accuracy | 64.0% | 53.7% | Always pick the home team |
| Log loss | 0.632 | 0.693 | Always predict the base rate |
| Margin MAE | 11.38 pts | 12.55 pts | Always predict the mean margin |

Baselines are reported because an accuracy figure on its own says nothing. Home teams win more often than away teams, so any model has to beat "always pick home" before it has demonstrated anything at all.

These figures reproduce exactly from `games_clean.csv` as committed in this repository.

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

`prepare_data.py` reshapes this into one row per game by splitting rows on the `MATCHUP` field, which contains `vs.` for home games and `@` for away games, then merging the two halves on game ID and date. It derives `HOME_WIN` and `POINT_DIFF` as the two prediction targets and writes `games_clean.csv`.

`update_injuries.py` parses the league's published daily injury report, which is distributed as a PDF rather than through an API. It uses `pdfplumber` to extract the table, scores each parse for completeness, and rejects reports that come back malformed rather than writing partial data downstream.

### Feature engineering

Features describe each team's recent history, never the current game:

- Rolling 10-game averages of points scored and points allowed, taken as a home-minus-away difference
- Days of rest since the previous game, as a difference
- Back-to-back flags for each side

### Preventing target leakage

A rolling average that includes the current game leaks the outcome into the feature. Every rolling window is lagged by one game before it is computed:

```python
teamlog["AVG_FOR_L10"] = (
    teamlog.groupby("TEAM")["PTS_FOR"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)
```

The `.shift(1)` is what makes the feature legitimate. Without it the model would be told part of the answer, and the reported scores would be meaningless.

### Evaluation

The train/test split is strictly time-ordered, not random:

```python
split = int(len(g) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
```

A random split would let the model train on future games and predict past ones, which inflates the score and would not survive real use. The earliest 80 percent of games train the model; the most recent 20 percent test it.

Classification is scored on log loss rather than accuracy alone, because a model that says 51 percent and a model that says 95 percent can both be "correct" while being very different models. Log loss penalizes confident wrong answers.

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

These were measured, not assumed.

**Team identity contributes nothing and should be dropped.** Teams are currently encoded as integers 0 to 29 by order of appearance, which implies an ordering that does not exist. Three encodings were compared on the same holdout:

| Team encoding | Log loss | Accuracy |
|---|---|---|
| As-is, integer 0–29 | 0.6324 | 64.0% |
| Columns removed entirely | 0.6311 | 64.3% |
| One-hot encoded | 0.6361 | 63.6% |

Removing the columns is a small improvement; one-hot encoding is worse, because it adds 60 parameters with nothing new to explain. The rolling form features already capture team strength, so team name adds noise rather than signal. The fitted coefficients agree: the model assigned `HOME_TEAM_ID` a weight of `+0.008`.

**Rolling windows carry across the offseason.** The window groups by team and date but not by season, so a team's first game of a new year averages over games played the previous April, before trades and roster changes. Resetting the window per season improves log loss to 0.6300 and accuracy to 64.6%.

**Predicted probabilities are overconfident.** When the model predicts 65%, home teams actually win 60.5% of the time; at 55% they win 52.4%. The cause is a genuine shift in the data: home teams won 57.2% of games across the training period and 53.7% across the test period. The model carries the older home advantage forward. `train_win_model_calibrated.py` applies sigmoid calibration, but `run_all.py` does not call it, so the pipeline's output is uncalibrated.

**Features are not scaled.** Coefficient magnitudes are therefore not comparable across features, since a points-differential feature and a 0/1 flag are on different scales.

**Models are not persisted and there is no cross-validation.** Each run retrains from scratch, and evaluation is a single time-ordered holdout rather than rolling-origin cross-validation.

## Next steps

Drop the team ID columns, reset rolling windows at season boundaries, standardize features before fitting, move calibration into the main pipeline, and replace the single holdout with rolling-origin cross-validation.
