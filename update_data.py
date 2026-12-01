import time
import pandas as pd
from datetime import datetime
from nba_api.stats.endpoints import leaguegamefinder

def current_nba_season_string(today: datetime) -> str:
    """
    NBA season format for nba_api: '2024-25', '2025-26', etc.
    NBA season typically starts in Oct. We'll treat Oct-Dec as new season start.
    """
    year = today.year
    if today.month >= 10:  # Oct, Nov, Dec -> new season starts
        start = year
        end = year + 1
    else:  # Jan-Sep -> season started previous year
        start = year - 1
        end = year
    return f"{start}-{str(end)[-2:]}"

def fetch_season_games(season: str, max_retries: int = 4, sleep_seconds: float = 1.0) -> pd.DataFrame:
    """
    Fetch regular season NBA games for a given season.
    Retries on occasional network/API errors.
    Returns "team-game" rows (each game appears twice).
    """
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            gf = leaguegamefinder.LeagueGameFinder(
                league_id_nullable="00",
                season_type_nullable="Regular Season",
                season_nullable=season
            )
            df = gf.get_data_frames()[0]
            return df
        except Exception as e:
            last_err = e
            print(f"⚠️  Error fetching season {season} (attempt {attempt}/{max_retries}): {e}")
            time.sleep(sleep_seconds * attempt)
    raise RuntimeError(f"Failed to fetch season {season} after {max_retries} retries. Last error: {last_err}")

def main():
    # Choose range of seasons to fetch
    start_season_year = 2015  # you can change this (e.g., 2000) if you want more history
    today = datetime.today()
    end_season = current_nba_season_string(today)

    # Build season strings like 2015-16, 2016-17, ...
    seasons = []
    for y in range(start_season_year, int(end_season[:4]) + 1):
        seasons.append(f"{y}-{str(y+1)[-2:]}")

    # Only fetch up through current season string
    seasons = [s for s in seasons if s <= end_season]

    print("Seasons to fetch:")
    print(", ".join(seasons))
    print("\nFetching...")

    all_games = []
    for i, season in enumerate(seasons, start=1):
        print(f"\n[{i}/{len(seasons)}] Fetching {season}...")
        df = fetch_season_games(season)
        print(f"  Rows fetched: {len(df)}")
        all_games.append(df)
        time.sleep(0.8)  # gentle pacing so we don't annoy the API

    games = pd.concat(all_games, ignore_index=True)

    # Keep only columns we need
    games = games[[
        "GAME_ID",
        "GAME_DATE",
        "TEAM_NAME",
        "MATCHUP",
        "WL",
        "PTS"
    ]].copy()

    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])

    # Deduplicate just in case
    games = games.drop_duplicates(subset=["GAME_ID", "TEAM_NAME", "GAME_DATE"])

    # Save raw
    games.to_csv("raw_games.csv", index=False)
    print("\n✅ Saved raw_games.csv")
    print("Rows:", len(games))
    print("Date range:", games["GAME_DATE"].min().date(), "to", games["GAME_DATE"].max().date())

    # Build games_clean.csv (one row per game)
    home = games[games["MATCHUP"].str.contains("vs.")].copy()
    away = games[games["MATCHUP"].str.contains("@")].copy()

    home = home.rename(columns={"TEAM_NAME": "HOME_TEAM", "PTS": "HOME_PTS", "WL": "HOME_WL"})
    away = away.rename(columns={"TEAM_NAME": "AWAY_TEAM", "PTS": "AWAY_PTS", "WL": "AWAY_WL"})

    merged = pd.merge(home, away, on=["GAME_ID", "GAME_DATE"], how="inner")

    merged["HOME_WIN"] = (merged["HOME_WL"] == "W").astype(int)
    merged["POINT_DIFF"] = merged["HOME_PTS"] - merged["AWAY_PTS"]

    final = merged[[
        "GAME_DATE",
        "HOME_TEAM",
        "AWAY_TEAM",
        "HOME_PTS",
        "AWAY_PTS",
        "HOME_WIN",
        "POINT_DIFF"
    ]].copy()

    final = final.sort_values("GAME_DATE").reset_index(drop=True)
    final.to_csv("games_clean.csv", index=False)

    print("✅ Saved games_clean.csv")
    print("Games:", len(final))
    print("Clean date range:", final["GAME_DATE"].min().date(), "to", final["GAME_DATE"].max().date())

if __name__ == "__main__":
    main()
