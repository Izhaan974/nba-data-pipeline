import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, brier_score_loss, accuracy_score

# -----------------------------
# Feature engineering
# -----------------------------
def build_teamlog(games: pd.DataFrame) -> pd.DataFrame:
    home_rows = games[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_PTS", "AWAY_PTS"]].rename(
        columns={"HOME_TEAM": "TEAM", "AWAY_TEAM": "OPP", "HOME_PTS": "PTS_FOR", "AWAY_PTS": "PTS_AGAINST"}
    )
    away_rows = games[["GAME_DATE", "AWAY_TEAM", "HOME_TEAM", "AWAY_PTS", "HOME_PTS"]].rename(
        columns={"AWAY_TEAM": "TEAM", "HOME_TEAM": "OPP", "AWAY_PTS": "PTS_FOR", "HOME_PTS": "PTS_AGAINST"}
    )
    teamlog = pd.concat([home_rows, away_rows], ignore_index=True)
    teamlog = teamlog.sort_values(["TEAM", "GAME_DATE"]).reset_index(drop=True)

    # Shifted rolling form (past only)
    teamlog["AVG_FOR_L10"] = teamlog.groupby("TEAM")["PTS_FOR"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).mean()
    )
    teamlog["AVG_AGAINST_L10"] = teamlog.groupby("TEAM")["PTS_AGAINST"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=3).mean()
    )

    # Rest / B2B
    teamlog["LAST_GAME_DATE"] = teamlog.groupby("TEAM")["GAME_DATE"].shift(1)
    teamlog["REST_DAYS"] = (teamlog["GAME_DATE"] - teamlog["LAST_GAME_DATE"]).dt.days - 1
    teamlog["REST_DAYS"] = teamlog["REST_DAYS"].clip(lower=0)
    teamlog["B2B"] = (teamlog["REST_DAYS"] == 0).astype(int)

    return teamlog

def build_training_table(games: pd.DataFrame) -> pd.DataFrame:
    teamlog = build_teamlog(games)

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
    )

    g = g.dropna(subset=["HOME_FOR", "HOME_AGAINST", "AWAY_FOR", "AWAY_AGAINST", "HOME_REST", "AWAY_REST"]).copy()
    return g

def add_features_and_ids(g: pd.DataFrame):
    teams = pd.concat([g["HOME_TEAM"], g["AWAY_TEAM"]]).unique()
    team_to_id = {t: i for i, t in enumerate(teams)}

    g["HOME_ID"] = g["HOME_TEAM"].map(team_to_id)
    g["AWAY_ID"] = g["AWAY_TEAM"].map(team_to_id)

    g["DIFF_FOR"] = g["HOME_FOR"] - g["AWAY_FOR"]
    g["DIFF_AGAINST"] = g["HOME_AGAINST"] - g["AWAY_AGAINST"]
    g["REST_DIFF"] = g["HOME_REST"] - g["AWAY_REST"]

    feature_cols = ["HOME_ID", "AWAY_ID", "DIFF_FOR", "DIFF_AGAINST", "REST_DIFF", "HOME_B2B", "AWAY_B2B"]
    return g, team_to_id, feature_cols

def report_metrics(name, y_true, p_pred):
    ll = log_loss(y_true, p_pred)
    bs = brier_score_loss(y_true, p_pred)
    acc = accuracy_score(y_true, (p_pred >= 0.5).astype(int))
    print(f"{name}: logloss={ll:.4f}  brier={bs:.4f}  acc={acc:.4f}")

# -----------------------------
# Main
# -----------------------------
def main():
    games = pd.read_csv("games_clean.csv")
    games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
    games = games.sort_values("GAME_DATE").reset_index(drop=True)

    g = build_training_table(games)
    g = g.sort_values("GAME_DATE").reset_index(drop=True)
    g, team_to_id, feature_cols = add_features_and_ids(g)

    X = g[feature_cols]
    y = g["HOME_WIN"].astype(int)

    n = len(g)
    if n < 2000:
        print("⚠️ Warning: dataset seems small; calibration may be unstable with limited data.")

    # Time-ordered split: 70% train / 15% cal / 15% test
    i_train_end = int(n * 0.70)
    i_cal_end = int(n * 0.85)

    X_train = X.iloc[:i_train_end]
    y_train = y.iloc[:i_train_end]

    X_cal = X.iloc[i_train_end:i_cal_end]
    y_cal = y.iloc[i_train_end:i_cal_end]

    X_test = X.iloc[i_cal_end:]
    y_test = y.iloc[i_cal_end:]

    # Train+Cal combined set (we still keep TEST untouched for honest evaluation)
    X_traincal = pd.concat([X_train, X_cal], axis=0)
    y_traincal = pd.concat([y_train, y_cal], axis=0)

    base = LogisticRegression(max_iter=5000)

    # Modern sklearn: no cv="prefit". Calibrate using CV inside train+cal.
    cal = CalibratedClassifierCV(estimator=base, method="sigmoid", cv=5)
    cal.fit(X_traincal, y_traincal)

    # Evaluate on held-out TEST slice
    p_cal = cal.predict_proba(X_test)[:, 1]

    print("\n=== Win model evaluation on held-out TEST slice ===")
    report_metrics("Calibrated (sigmoid)", y_test, p_cal)

    # Save
    os.makedirs("models", exist_ok=True)
    out_path = "models/win_calibrated.joblib"

    payload = {
        "model": cal,
        "team_to_id": team_to_id,
        "feature_cols": feature_cols,
        "max_game_date": str(games["GAME_DATE"].max().date()),
        "split_info": {"train_end": i_train_end, "cal_end": i_cal_end, "n": n},
        "calibration_method": "sigmoid",
        "sklearn_note": "Uses CalibratedClassifierCV(estimator=..., cv=5) (no prefit)."
    }

    joblib.dump(payload, out_path)

    print(f"\n✅ Saved calibrated model to: {out_path}")
    print(f"Max game date in games_clean.csv: {payload['max_game_date']}")

if __name__ == "__main__":
    main()
