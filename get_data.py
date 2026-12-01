import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

gamefinder = leaguegamefinder.LeagueGameFinder(
    league_id_nullable="00",
    season_type_nullable="Regular Season"
)

games = gamefinder.get_data_frames()[0]

games = games[[
    "GAME_ID",
    "GAME_DATE",
    "TEAM_NAME",
    "MATCHUP",
    "WL",
    "PTS"
]]

games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])

games.to_csv("raw_games.csv", index=False)

print("Saved raw_games.csv")
