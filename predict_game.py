import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv("games_clean.csv")
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

# Team name -> ID mapping
teams = pd.concat([df["HOME_TEAM"], df["AWAY_TEAM"]]).unique()
team_to_id = {team: i for i, team in enumerate(teams)}

df["HOME_TEAM_ID"] = df["HOME_TEAM"].map(team_to_id)
df["AWAY_TEAM_ID"] = df["AWAY_TEAM"].map(team_to_id)

# Features (inputs)
X = df[["HOME_TEAM_ID", "AWAY_TEAM_ID"]]

# Targets
y_win = df["HOME_WIN"]         # for probability
y_margin = df["POINT_DIFF"]    # for predicted margin (home - away)

# ----------------------------
# Train models (simple V1)
# ----------------------------
win_model = LogisticRegression(max_iter=2000)
win_model.fit(X, y_win)

margin_model = Ridge(alpha=1.0)
margin_model.fit(X, y_margin)

# League-average total points (used to convert margin -> predicted score)
avg_total = (df["HOME_PTS"] + df["AWAY_PTS"]).mean()

# ----------------------------
# Pick teams (EDIT THESE)
# ----------------------------
home_team = "Boston Celtics"
away_team = "Los Angeles Lakers"

if home_team not in team_to_id or away_team not in team_to_id:
    print("❌ Team name not found.")
    print("\nAvailable team names:")
    for t in sorted(teams):
        print("-", t)
    raise SystemExit

home_id = team_to_id[home_team]
away_id = team_to_id[away_team]

# ----------------------------
# Make predictions (NO warnings)
# ----------------------------
X_pred = pd.DataFrame(
    [[home_id, away_id]],
    columns=["HOME_TEAM_ID", "AWAY_TEAM_ID"]
)

p_home_win = win_model.predict_proba(X_pred)[0][1]
pred_margin = float(margin_model.predict(X_pred)[0])  # home - away

# Convert to predicted score using avg_total
pred_home_pts = (avg_total + pred_margin) / 2
pred_away_pts = (avg_total - pred_margin) / 2

# Round nicely
pred_home_pts_r = int(round(pred_home_pts))
pred_away_pts_r = int(round(pred_away_pts))

# Confidence label (simple)
if p_home_win >= 0.65:
    conf = "High"
elif p_home_win >= 0.55:
    conf = "Medium"
else:
    conf = "Low"

# Output
print(f"\nMatchup: {away_team} @ {home_team}")
print(f"Home win probability: {p_home_win:.1%} (confidence: {conf})")
print(f"Predicted margin (home - away): {pred_margin:.2f}")
print(f"Predicted final score: {home_team} {pred_home_pts_r} - {away_team} {pred_away_pts_r}")
print(f"(Using league-average total ≈ {avg_total:.1f} points for score conversion)\n")
