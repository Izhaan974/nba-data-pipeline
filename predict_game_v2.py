import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

# ----------------------------
# Helper: map probability to a simple confidence label
# ----------------------------
def confidence_label(p: float) -> str:
    if p >= 0.65:
        return "High"
    if p >= 0.55:
        return "Medium"
    return "Low"

# ----------------------------
# Load clean games
# ----------------------------
games = pd.read_csv("games_clean.csv")
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
games = games.sort_values("GAME_DATE").reset_index(drop=True)

# ----------------------------
# Build a team game log to compute rolling last-10 stats
# Each game becomes 2 rows: one for home team, one for away team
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

# Rolling last-10 (shift so we only use prior games)
teamlog["AVG_PTS_FOR_L10"] = (
    teamlog.groupby("TEAM")["PTS_FOR"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)
teamlog["AVG_PTS_AGAINST_L10"] = (
    teamlog.groupby("TEAM")["PTS_AGAINST"]
    .transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
)

# Latest available pre-game form per team (from your dataset)
latest_form = (
    teamlog.dropna(subset=["AVG_PTS_FOR_L10", "AVG_PTS_AGAINST_L10"])
    .sort_values(["TEAM", "GAME_DATE"])
    .groupby("TEAM", as_index=False)
    .tail(1)
    [["TEAM", "GAME_DATE", "AVG_PTS_FOR_L10", "AVG_PTS_AGAINST_L10"]]
)

# ----------------------------
# Build training set with form features merged onto each game
# ----------------------------
team_feats = teamlog[["TEAM", "GAME_DATE", "AVG_PTS_FOR_L10", "AVG_PTS_AGAINST_L10"]].copy()

g = games.merge(
    team_feats.rename(columns={
        "TEAM": "HOME_TEAM",
        "AVG_PTS_FOR_L10": "HOME_AVG_FOR_L10",
        "AVG_PTS_AGAINST_L10": "HOME_AVG_AGAINST_L10"
    }),
    on=["HOME_TEAM", "GAME_DATE"],
    how="left"
).merge(
    team_feats.rename(columns={
        "TEAM": "AWAY_TEAM",
        "AVG_PTS_FOR_L10": "AWAY_AVG_FOR_L10",
        "AVG_PTS_AGAINST_L10": "AWAY_AVG_AGAINST_L10"
    }),
    on=["AWAY_TEAM", "GAME_DATE"],
    how="left"
)

g = g.dropna(subset=[
    "HOME_AVG_FOR_L10", "HOME_AVG_AGAINST_L10",
    "AWAY_AVG_FOR_L10", "AWAY_AVG_AGAINST_L10"
]).copy()

# Team IDs (baseline strength signal)
teams = pd.concat([g["HOME_TEAM"], g["AWAY_TEAM"]]).unique()
team_to_id = {team: i for i, team in enumerate(teams)}
g["HOME_TEAM_ID"] = g["HOME_TEAM"].map(team_to_id)
g["AWAY_TEAM_ID"] = g["AWAY_TEAM"].map(team_to_id)

# Differences (home - away)
g["DIFF_AVG_FOR_L10"] = g["HOME_AVG_FOR_L10"] - g["AWAY_AVG_FOR_L10"]
g["DIFF_AVG_AGAINST_L10"] = g["HOME_AVG_AGAINST_L10"] - g["AWAY_AVG_AGAINST_L10"]

feature_cols = ["HOME_TEAM_ID", "AWAY_TEAM_ID", "DIFF_AVG_FOR_L10", "DIFF_AVG_AGAINST_L10"]
X = g[feature_cols]
y_win = g["HOME_WIN"]
y_margin = g["POINT_DIFF"]

# Train models on ALL available history (for live usage)
win_model = LogisticRegression(max_iter=4000)
win_model.fit(X, y_win)

margin_model = Ridge(alpha=1.0)
margin_model.fit(X, y_margin)

# Average total points for score conversion
avg_total = (g["HOME_PTS"] + g["AWAY_PTS"]).mean()

# ----------------------------
# CHOOSE MATCHUP (EDIT THESE)
# ----------------------------
home_team = "Cleveland Cavaliers"
away_team = "Oklahoma City Thunder"

# ----------------------------
# Validate teams exist
# ----------------------------
if home_team not in team_to_id or away_team not in team_to_id:
    print("❌ Team not found in training data.")
    print("\nTeams available:")
    for t in sorted(team_to_id.keys()):
        print("-", t)
    raise SystemExit

# Get latest form for each team (based on dataset)
home_form_row = latest_form[latest_form["TEAM"] == home_team]
away_form_row = latest_form[latest_form["TEAM"] == away_team]

if home_form_row.empty or away_form_row.empty:
    print("❌ Not enough recent games in dataset to compute last-10 form for one of the teams.")
    print("Try another team or reduce min_periods in the code if needed.")
    raise SystemExit

home_for = float(home_form_row["AVG_PTS_FOR_L10"].iloc[0])
home_against = float(home_form_row["AVG_PTS_AGAINST_L10"].iloc[0])
away_for = float(away_form_row["AVG_PTS_FOR_L10"].iloc[0])
away_against = float(away_form_row["AVG_PTS_AGAINST_L10"].iloc[0])

diff_for = home_for - away_for
diff_against = home_against - away_against

home_id = team_to_id[home_team]
away_id = team_to_id[away_team]

# Prediction input WITH feature names (no warnings)
X_pred = pd.DataFrame([{
    "HOME_TEAM_ID": home_id,
    "AWAY_TEAM_ID": away_id,
    "DIFF_AVG_FOR_L10": diff_for,
    "DIFF_AVG_AGAINST_L10": diff_against
}])

p_home_win = float(win_model.predict_proba(X_pred)[0][1])
pred_margin = float(margin_model.predict(X_pred)[0])  # home - away

pred_home_pts = (avg_total + pred_margin) / 2
pred_away_pts = (avg_total - pred_margin) / 2

# Nice rounding
pred_home_pts_r = int(round(pred_home_pts))
pred_away_pts_r = int(round(pred_away_pts))

print("\n================= V2 LIVE PREDICTION =================")
print(f"Matchup: {away_team} @ {home_team}")
print(f"Home win probability: {p_home_win:.1%} (confidence: {confidence_label(p_home_win)})")
print(f"Predicted margin (home - away): {pred_margin:.2f}")
print(f"Predicted final score: {home_team} {pred_home_pts_r} - {away_team} {pred_away_pts_r}")
print(f"(Score conversion uses avg total ≈ {avg_total:.1f} points)")

# Show what form stats were used (so you can sanity-check it)
print("\nForm inputs used (last-10, from your dataset):")
print(f"{home_team}: For={home_for:.1f}, Against={home_against:.1f}")
print(f"{away_team}: For={away_for:.1f}, Against={away_against:.1f}")
print(f"Differences: For={diff_for:.1f}, Against={diff_against:.1f}")

print("\nNote: 'last-10' is based on the most recent games available in games_clean.csv.")
print("======================================================\n")
