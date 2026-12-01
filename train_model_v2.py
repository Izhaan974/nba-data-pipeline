import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, accuracy_score, mean_absolute_error

# ----------------------------
# Load clean games (one row per game)
# ----------------------------
games = pd.read_csv("games_clean.csv")
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
games = games.sort_values("GAME_DATE").reset_index(drop=True)

# ----------------------------
# Build a "team game log" so we can compute last-10 stats
# Each real game becomes 2 rows: one for home team, one for away team
# ----------------------------
home_rows = games[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS"]].copy()
home_rows = home_rows.rename(columns={
    "HOME_TEAM": "TEAM",
    "AWAY_TEAM": "OPP",
    "HOME_PTS": "PTS_FOR",
    "AWAY_PTS": "PTS_AGAINST"
})

away_rows = games[["GAME_DATE", "AWAY_TEAM", "HOME_TEAM", "AWAY_PTS", "HOME_PTS"]].copy()
away_rows = away_rows.rename(columns={
    "AWAY_TEAM": "TEAM",
    "HOME_TEAM": "OPP",
    "AWAY_PTS": "PTS_FOR",
    "HOME_PTS": "PTS_AGAINST"
})

teamlog = pd.concat([home_rows, away_rows], ignore_index=True)
teamlog = teamlog.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)

# ----------------------------
# Rolling last-10 averages (IMPORTANT: shift(1) so we only use past games)
# ----------------------------
teamlog["AVG_PTS_FOR_L10"] = (
    teamlog.groupby("TEAM")["PTS_FOR"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)

teamlog["AVG_PTS_AGAINST_L10"] = (
    teamlog.groupby("TEAM")["PTS_AGAINST"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)

# Keep only what we need to merge back
team_feats = teamlog[["TEAM", "GAME_DATE", "AVG_PTS_FOR_L10", "AVG_PTS_AGAINST_L10"]].copy()

# ----------------------------
# Merge features back onto games (home side)
# ----------------------------
games = games.merge(
    team_feats.rename(columns={
        "TEAM": "HOME_TEAM",
        "AVG_PTS_FOR_L10": "HOME_AVG_FOR_L10",
        "AVG_PTS_AGAINST_L10": "HOME_AVG_AGAINST_L10"
    }),
    on=["HOME_TEAM", "GAME_DATE"],
    how="left"
)

# Merge features back onto games (away side)
games = games.merge(
    team_feats.rename(columns={
        "TEAM": "AWAY_TEAM",
        "AVG_PTS_FOR_L10": "AWAY_AVG_FOR_L10",
        "AVG_PTS_AGAINST_L10": "AWAY_AVG_AGAINST_L10"
    }),
    on=["AWAY_TEAM", "GAME_DATE"],
    how="left"
)

# Drop early-season games where rolling stats aren't available yet
games_v2 = games.dropna(subset=[
    "HOME_AVG_FOR_L10", "HOME_AVG_AGAINST_L10",
    "AWAY_AVG_FOR_L10", "AWAY_AVG_AGAINST_L10"
]).copy()

# ----------------------------
# Build simple numeric team IDs (still helpful as baseline strength)
# ----------------------------
teams = pd.concat([games_v2["HOME_TEAM"], games_v2["AWAY_TEAM"]]).unique()
team_to_id = {team: i for i, team in enumerate(teams)}
games_v2["HOME_TEAM_ID"] = games_v2["HOME_TEAM"].map(team_to_id)
games_v2["AWAY_TEAM_ID"] = games_v2["AWAY_TEAM"].map(team_to_id)

# Feature engineering: use differences
games_v2["DIFF_AVG_FOR_L10"] = games_v2["HOME_AVG_FOR_L10"] - games_v2["AWAY_AVG_FOR_L10"]
games_v2["DIFF_AVG_AGAINST_L10"] = games_v2["HOME_AVG_AGAINST_L10"] - games_v2["AWAY_AVG_AGAINST_L10"]

X = games_v2[[
    "HOME_TEAM_ID", "AWAY_TEAM_ID",
    "DIFF_AVG_FOR_L10", "DIFF_AVG_AGAINST_L10"
]]

y_win = games_v2["HOME_WIN"]
y_margin = games_v2["POINT_DIFF"]

# Time-based split
split_index = int(len(games_v2) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_win_train, y_win_test = y_win.iloc[:split_index], y_win.iloc[split_index:]
y_m_train, y_m_test = y_margin.iloc[:split_index], y_margin.iloc[split_index:]

# Train models
win_model = LogisticRegression(max_iter=4000)
win_model.fit(X_train, y_win_train)

margin_model = Ridge(alpha=1.0)
margin_model.fit(X_train, y_m_train)

# Evaluate
probs = win_model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

marg_pred = margin_model.predict(X_test)

print("✅ V2 models trained with last-10 form features")
print("Win Log Loss:", round(log_loss(y_win_test, probs), 4))
print("Win Accuracy:", round(accuracy_score(y_win_test, preds), 4))
print("Margin MAE:", round(mean_absolute_error(y_m_test, marg_pred), 3))

# Save mapping + average total (used later for score conversion)
avg_total = (games_v2["HOME_PTS"] + games_v2["AWAY_PTS"]).mean()
print("Avg total points:", round(avg_total, 1))

# Show sample predictions
sample = games_v2.iloc[split_index:split_index+8].copy()
sample["P_HOME_WIN"] = probs[:8]
sample["MARGIN_PRED"] = marg_pred[:8]
print("\nExample predictions (test set):")
print(sample[["GAME_DATE","HOME_TEAM","AWAY_TEAM","HOME_WIN","P_HOME_WIN","POINT_DIFF","MARGIN_PRED"]])
