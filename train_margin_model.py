import warnings
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

# Optional: silence repetitive pandas FutureWarnings so your terminal doesn't get spammed
warnings.filterwarnings("ignore", category=FutureWarning)

def build_teamlog(games: pd.DataFrame) -> pd.DataFrame:
    home = games[["GAME_DATE","HOME_TEAM","AWAY_TEAM","HOME_PTS","AWAY_PTS"]].rename(
        columns={"HOME_TEAM":"TEAM","AWAY_TEAM":"OPP","HOME_PTS":"FOR","AWAY_PTS":"AGAINST"}
    )
    away = games[["GAME_DATE","AWAY_TEAM","HOME_TEAM","AWAY_PTS","HOME_PTS"]].rename(
        columns={"AWAY_TEAM":"TEAM","HOME_TEAM":"OPP","AWAY_PTS":"FOR","HOME_PTS":"AGAINST"}
    )
    tl = pd.concat([home, away], ignore_index=True).sort_values(["TEAM","GAME_DATE"]).reset_index(drop=True)

    tl["FOR_L10"] = tl.groupby("TEAM")["FOR"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())
    tl["AGAINST_L10"] = tl.groupby("TEAM")["AGAINST"].transform(lambda s: s.shift(1).rolling(10, min_periods=3).mean())

    tl["LAST_DATE"] = tl.groupby("TEAM")["GAME_DATE"].shift(1)
    tl["REST"] = (tl["GAME_DATE"] - tl["LAST_DATE"]).dt.days - 1
    tl["REST"] = tl["REST"].clip(lower=0)
    tl["B2B"] = (tl["REST"] == 0).astype(int)

    return tl

def main():
    print("Loading cleaned games...")
    games = pd.read_csv("games_clean.csv")
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    games = games.sort_values("GAME_DATE").reset_index(drop=True)

    teams = sorted(pd.unique(pd.concat([games["HOME_TEAM"], games["AWAY_TEAM"]])))
    team_to_id = {t: i for i, t in enumerate(teams)}

    tl = build_teamlog(games)

    # 🔥 Key speed + correctness fix:
    # Create an index so we can grab a team's row for a date instantly
    tl_idx = tl.set_index(["TEAM", "GAME_DATE"]).sort_index()

    rows = []
    skipped = 0

    for _, g in games.iterrows():
        d = g["GAME_DATE"]
        home = g["HOME_TEAM"]
        away = g["AWAY_TEAM"]

        key_h = (home, d)
        key_a = (away, d)

        if key_h not in tl_idx.index or key_a not in tl_idx.index:
            skipped += 1
            continue

        h = tl_idx.loc[key_h]
        a = tl_idx.loc[key_a]

        # h and a are Series now, so .iloc[0] issues are gone
        needed = ["FOR_L10", "AGAINST_L10", "REST", "B2B"]
        if any(pd.isna(h[c]) for c in needed) or any(pd.isna(a[c]) for c in needed):
            skipped += 1
            continue

        rows.append({
            "HOME_ID": team_to_id[home],
            "AWAY_ID": team_to_id[away],
            "DIFF_FOR": float(h["FOR_L10"]) - float(a["FOR_L10"]),
            "DIFF_AGAINST": float(h["AGAINST_L10"]) - float(a["AGAINST_L10"]),
            "REST_DIFF": float(h["REST"]) - float(a["REST"]),
            "HOME_B2B": int(h["B2B"]),
            "AWAY_B2B": int(a["B2B"]),
            "MARGIN": float(g["HOME_PTS"] - g["AWAY_PTS"])
        })

    df = pd.DataFrame(rows)
    print(f"Training samples: {len(df)} (skipped {skipped})")

    X = df.drop(columns=["MARGIN"])
    y = df["MARGIN"]

    model = Ridge(alpha=5.0)
    model.fit(X, y)

    preds = model.predict(X)
    residuals = y - preds
    sigma = float(np.std(residuals))

    mae = mean_absolute_error(y, preds)
    print(f"Margin MAE: {mae:.2f}")
    print(f"Estimated sigma: {sigma:.2f}")

    Path("models").mkdir(exist_ok=True)
    joblib.dump({
        "model": model,
        "team_to_id": team_to_id,
        "feature_cols": list(X.columns),
        "sigma": sigma
    }, "models/margin_model.joblib")

    print("✅ Saved models/margin_model.joblib")

if __name__ == "__main__":
    main()
