import pandas as pd

# Load the raw NBA data
games = pd.read_csv("raw_games.csv")
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])

# Separate home and away teams
home = games[games["MATCHUP"].str.contains("vs.")].copy()
away = games[games["MATCHUP"].str.contains("@")].copy()

# Rename columns so they are clear
home = home.rename(columns={
    "TEAM_NAME": "HOME_TEAM",
    "PTS": "HOME_PTS",
    "WL": "HOME_WL"
})

away = away.rename(columns={
    "TEAM_NAME": "AWAY_TEAM",
    "PTS": "AWAY_PTS",
    "WL": "AWAY_WL"
})

# Merge into one row per game
merged = pd.merge(
    home,
    away,
    on=["GAME_ID", "GAME_DATE"]
)

# Create labels for the model (later)
merged["HOME_WIN"] = (merged["HOME_WL"] == "W").astype(int)
merged["POINT_DIFF"] = merged["HOME_PTS"] - merged["AWAY_PTS"]

# Final clean dataset
final = merged[[
    "GAME_DATE",
    "HOME_TEAM",
    "AWAY_TEAM",
    "HOME_PTS",
    "AWAY_PTS",
    "HOME_WIN",
    "POINT_DIFF"
]]

# Save clean data
final.to_csv("games_clean.csv", index=False)

print("Saved games_clean.csv")
print("Number of games:", len(final))
