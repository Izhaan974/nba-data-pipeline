import sys
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

def confidence_label(p):
    if p >= 0.65:
        return "High"
    if p >= 0.55:
        return "Medium"
    return "Low"

def usage_and_exit():
    print('Usage:')
    print('  python predict_game_v3.py "HOME TEAM NAME" "AWAY TEAM NAME"')
    print('Example:')
    print('  python predict_game_v3.py "Boston Celtics" "Los Angeles Lakers"')
    raise SystemExit

def load_injuries():
    """
    Tries to load injuries/injuries_today.csv (created by update_injuries.py).
    Returns a DataFrame or None.
    """
    try:
        inj = pd.read_csv("injuries/injuries_today.csv")
        # Normalize columns just in case
        expected = {"team", "player", "status", "reason"}
        if not expected.issubset(set(inj.columns)):
            return None
        return inj
    except Exception:
        return None

def show_team_injuries(inj_df, team_name: str):
    if inj_df is None:
        print("(No injury file found. Run: python update_injuries.py)")
        return

    team_rows = inj_df[inj_df["team"] == team_name].copy()
    if team_rows.empty:
        print(f"{team_name}: No entries on latest injury report (or team name mismatch).")
        return

    # Most relevant first
    order = {"Out": 0, "Doubtful": 1, "Questionable": 2, "Probable": 3, "Available": 4}
    team_rows["order"] = team_rows["status"].map(order).fillna(99)
    team_rows = team_rows.sort_values(["order", "player"])

    print(f"{team_name} injury report entries:")
    for _, r in team_rows.iterrows():
        reason = str(r.get("reason", "")).strip()
        suffix = f" ({reason})" if reason and reason != "nan" else ""
        print(f"  - {r['player']} — {r['status']}{suffix}")

# ----------------------------
# Parse command-line args
# ----------------------------
if len(sys.argv) != 3:
    usage_and_exit()

home_team = sys.argv[1].strip()
away_team = sys.argv[2].strip()

# ----------------------------
# Load data
# ----------------------------
games = pd.read_csv("games_clean.csv")
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
games = games.sort_values("GAME_DATE").reset_index(drop=True)

# ----------------------------
# Build team game log
# ----------------------------
home_rows = games[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS"]].rename(
    columns={"HOME_TEAM": "TEAM", "AWAY_TEAM": "OPP", "HOME_PTS": "PTS_FOR", "AWAY_PTS": "PTS_AGAINST"}
)
away_rows = games[["GAME_DATE", "AWAY_TEAM", "HOME_TEAM", "AWAY_PTS", "HOME_PTS"]].rename(
    columns={"AWAY_TEAM": "TEAM", "HOME_TEAM": "OPP", "AWAY_PTS": "PTS_FOR", "HOME_PTS": "PTS_AGAINST"}
)

teamlog = pd.concat([home_rows, away_rows], ignore_index=True)
teamlog = teamlog.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)

# Rolling form (last 10, shifted so we only use prior games)
teamlog["AVG_FOR_L10"] = teamlog.groupby("TEAM")["PTS_FOR"].transform(
    lambda s: s.shift(1).rolling(10, min_periods=3).mean()
)
teamlog["AVG_AGAINST_L10"] = teamlog.groupby("TEAM")["PTS_AGAINST"].transform(
    lambda s: s.shift(1).rolling(10, min_periods=3).mean()
)

# Rest & B2B
teamlog["LAST_GAME_DATE"] = teamlog.groupby("TEAM")["GAME_DATE"].shift(1)
teamlog["REST_DAYS"] = (teamlog["GAME_DATE"] - teamlog["LAST_GAME_DATE"]).dt.days - 1
teamlog["REST_DAYS"] = teamlog["REST_DAYS"].clip(lower=0)
teamlog["B2B"] = (teamlog["REST_DAYS"] == 0).astype(int)

# Latest snapshot per team (from current dataset)
latest = (
    teamlog.dropna(subset=["AVG_FOR_L10", "AVG_AGAINST_L10", "REST_DAYS", "B2B"])
    .sort_values(["TEAM", "GAME_DATE"])
    .groupby("TEAM")
    .tail(1)
)

# ----------------------------
# Build training set
# ----------------------------
g = games.merge(
    teamlog[["TEAM", "GAME_DATE", "AVG_FOR_L10", "AVG_AGAINST_L10", "REST_DAYS", "B2B"]].rename(columns={
        "TEAM": "HOME_TEAM",
        "AVG_FOR_L10": "HOME_FOR",
        "AVG_AGAINST_L10": "HOME_AGAINST",
        "REST_DAYS": "HOME_REST",
        "B2B": "HOME_B2B"
    }),
    on=["HOME_TEAM", "GAME_DATE"],
    how="left"
).merge(
    teamlog[["TEAM", "GAME_DATE", "AVG_FOR_L10", "AVG_AGAINST_L10", "REST_DAYS", "B2B"]].rename(columns={
        "TEAM": "AWAY_TEAM",
        "AVG_FOR_L10": "AWAY_FOR",
        "AVG_AGAINST_L10": "AWAY_AGAINST",
        "REST_DAYS": "AWAY_REST",
        "B2B": "AWAY_B2B"
    }),
    on=["AWAY_TEAM", "GAME_DATE"],
    how="left"
).dropna()

teams = pd.concat([g["HOME_TEAM"], g["AWAY_TEAM"]]).unique()
team_to_id = {t: i for i, t in enumerate(teams)}

# Helpful: if user misspells a team, show valid names
if home_team not in team_to_id or away_team not in team_to_id:
    print("❌ Team name not found in your data.")
    print("\nValid team names (copy/paste one):")
    for t in sorted(team_to_id.keys()):
        print("-", t)
    raise SystemExit

g["HOME_ID"] = g["HOME_TEAM"].map(team_to_id)
g["AWAY_ID"] = g["AWAY_TEAM"].map(team_to_id)

g["DIFF_FOR"] = g["HOME_FOR"] - g["AWAY_FOR"]
g["DIFF_AGAINST"] = g["HOME_AGAINST"] - g["AWAY_AGAINST"]
g["REST_DIFF"] = g["HOME_REST"] - g["AWAY_REST"]

feature_cols = ["HOME_ID", "AWAY_ID", "DIFF_FOR", "DIFF_AGAINST", "REST_DIFF", "HOME_B2B", "AWAY_B2B"]
X = g[feature_cols]
y_win = g["HOME_WIN"]
y_margin = g["POINT_DIFF"]

# Train models on all history
win_model = LogisticRegression(max_iter=5000)
win_model.fit(X, y_win)

margin_model = Ridge(alpha=1.0)
margin_model.fit(X, y_margin)

avg_total = (g["HOME_PTS"] + g["AWAY_PTS"]).mean()

# ----------------------------
# Build prediction row from latest team features
# ----------------------------
home_row = latest[latest["TEAM"] == home_team]
away_row = latest[latest["TEAM"] == away_team]

if home_row.empty or away_row.empty:
    print("❌ Not enough recent history to compute last-10 form for one of these teams.")
    raise SystemExit

X_pred = pd.DataFrame([{
    "HOME_ID": team_to_id[home_team],
    "AWAY_ID": team_to_id[away_team],
    "DIFF_FOR": float(home_row["AVG_FOR_L10"].iloc[0]) - float(away_row["AVG_FOR_L10"].iloc[0]),
    "DIFF_AGAINST": float(home_row["AVG_AGAINST_L10"].iloc[0]) - float(away_row["AVG_AGAINST_L10"].iloc[0]),
    "REST_DIFF": float(home_row["REST_DAYS"].iloc[0]) - float(away_row["REST_DAYS"].iloc[0]),
    "HOME_B2B": int(home_row["B2B"].iloc[0]),
    "AWAY_B2B": int(away_row["B2B"].iloc[0]),
}])

p_home = float(win_model.predict_proba(X_pred)[0][1])
margin = float(margin_model.predict(X_pred)[0])

home_pts = int(round((avg_total + margin) / 2))
away_pts = int(round((avg_total - margin) / 2))

# ----------------------------
# Print output (clear + includes injury report)
# ----------------------------
inj_df = load_injuries()

print("\n================= V3 PREDICTION =================")
print(f"Matchup: {away_team} @ {home_team}")
print(f"Home win probability: {p_home:.1%} ({confidence_label(p_home)})")
print(f"Predicted margin (home - away): {margin:+.2f}")
print(f"Predicted score: {home_team} {home_pts} - {away_team} {away_pts}")

print("\nInputs used (latest in your dataset):")
print(f"{home_team}: For_L10={float(home_row['AVG_FOR_L10'].iloc[0]):.1f}, Against_L10={float(home_row['AVG_AGAINST_L10'].iloc[0]):.1f}, Rest={int(home_row['REST_DAYS'].iloc[0])}, B2B={int(home_row['B2B'].iloc[0])}")
print(f"{away_team}: For_L10={float(away_row['AVG_FOR_L10'].iloc[0]):.1f}, Against_L10={float(away_row['AVG_AGAINST_L10'].iloc[0]):.1f}, Rest={int(away_row['REST_DAYS'].iloc[0])}, B2B={int(away_row['B2B'].iloc[0])}")

print("\n--- Injury report (latest saved snapshot) ---")
show_team_injuries(inj_df, home_team)
show_team_injuries(inj_df, away_team)

print("=================================================\n")
