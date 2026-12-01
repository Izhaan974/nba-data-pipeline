import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, accuracy_score, mean_absolute_error

# ----------------------------
# Load games
# ----------------------------
games = pd.read_csv("games_clean.csv")
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
games = games.sort_values("GAME_DATE").reset_index(drop=True)

# ----------------------------
# Build team game log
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
# Rolling last-10 form (shifted)
# ----------------------------
teamlog["AVG_FOR_L10"] = (
    teamlog.groupby("TEAM")["PTS_FOR"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)

teamlog["AVG_AGAINST_L10"] = (
    teamlog.groupby("TEAM")["PTS_AGAINST"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)

# ----------------------------
# Rest days & back-to-back
# ----------------------------
teamlog["LAST_GAME_DATE"] = teamlog.groupby("TEAM")["GAME_DATE"].shift(1)
teamlog["REST_DAYS"] = (teamlog["GAME_DATE"] - teamlog["LAST_GAME_DATE"]).dt.days - 1
teamlog["REST_DAYS"] = teamlog["REST_DAYS"].clip(lower=0)
teamlog["B2B"] = (teamlog["REST_DAYS"] == 0).astype(int)

team_feats = teamlog[[
    "TEAM", "GAME_DATE",
    "AVG_FOR_L10", "AVG_AGAINST_L10",
    "REST_DAYS", "B2B"
]].copy()

# ----------------------------
# Merge features back to games
# ----------------------------
g = games.merge(
    team_feats.rename(columns={
        "TEAM": "HOME_TEAM",
        "AVG_FOR_L10": "HOME_AVG_FOR_L10",
        "AVG_AGAINST_L10": "HOME_AVG_AGAINST_L10",
        "REST_DAYS": "HOME_REST_DAYS",
        "B2B": "HOME_B2B"
    }),
    on=["HOME_TEAM", "GAME_DATE"],
    how="left"
).merge(
    team_feats.rename(columns={
        "TEAM": "AWAY_TEAM",
        "AVG_FOR_L10": "AWAY_AVG_FOR_L10",
        "AVG_AGAINST_L10": "AWAY_AVG_AGAINST_L10",
        "REST_DAYS": "AWAY_REST_DAYS",
        "B2B": "AWAY_B2B"
    }),
    on=["AWAY_TEAM", "GAME_DATE"],
    how="left"
)

# Drop early games without enough history
g = g.dropna().copy()

# ----------------------------
# Team IDs
# ----------------------------
teams = pd.concat([g["HOME_TEAM"], g["AWAY_TEAM"]]).unique()
team_to_id = {t: i for i, t in enumerate(teams)}
g["HOME_TEAM_ID"] = g["HOME_TEAM"].map(team_to_id)
g["AWAY_TEAM_ID"] = g["AWAY_TEAM"].map(team_to_id)

# ----------------------------
# Feature engineering
# ----------------------------
g["DIFF_AVG_FOR_L10"] = g["HOME_AVG_FOR_L10"] - g["AWAY_AVG_FOR_L10"]
g["DIFF_AVG_AGAINST_L10"] = g["HOME_AVG_AGAINST_L10"] - g["AWAY_AVG_AGAINST_L10"]
g["REST_DIFF"] = g["HOME_REST_DAYS"] - g["AWAY_REST_DAYS"]

X = g[[
    "HOME_TEAM_ID", "AWAY_TEAM_ID",
    "DIFF_AVG_FOR_L10", "DIFF_AVG_AGAINST_L10",
    "REST_DIFF", "HOME_B2B", "AWAY_B2B"
]]

y_win = g["HOME_WIN"]
y_margin = g["POINT_DIFF"]

# ----------------------------
# Time split
# ----------------------------
split = int(len(g) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_win_train, y_win_test = y_win.iloc[:split], y_win.iloc[split:]
y_m_train, y_m_test = y_margin.iloc[:split], y_margin.iloc[split:]

# ----------------------------
# Train models
# ----------------------------
win_model = LogisticRegression(max_iter=5000)
win_model.fit(X_train, y_win_train)

margin_model = Ridge(alpha=1.0)
margin_model.fit(X_train, y_m_train)

# ----------------------------
# Evaluate
# ----------------------------
probs = win_model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)
marg_preds = margin_model.predict(X_test)

print("✅ V3 model trained (form + rest + B2B)")
print("Win Log Loss:", round(log_loss(y_win_test, probs), 4))
print("Win Accuracy:", round(accuracy_score(y_win_test, preds), 4))
print("Margin MAE:", round(mean_absolute_error(y_m_test, marg_preds), 3))
