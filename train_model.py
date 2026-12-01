import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

# Load model-ready data
df = pd.read_csv("games_clean.csv")
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

# Build a consistent team ID mapping (turn team names into numbers)
teams = pd.concat([df["HOME_TEAM"], df["AWAY_TEAM"]]).unique()
team_to_id = {team: i for i, team in enumerate(teams)}

df["HOME_TEAM_ID"] = df["HOME_TEAM"].map(team_to_id)
df["AWAY_TEAM_ID"] = df["AWAY_TEAM"].map(team_to_id)

# Features (inputs)
X = df[["HOME_TEAM_ID", "AWAY_TEAM_ID"]]

# Target (what we're trying to predict)
y = df["HOME_WIN"]

# Time-based split (train on older games, test on newer games)
split_index = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# Train model
model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

# Predict probabilities on test set
probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print("✅ Model trained!")
print("Test Log Loss:", round(log_loss(y_test, probs), 4))
print("Test Accuracy:", round(accuracy_score(y_test, preds), 4))

# Show a few example predictions from the test set
sample = df.iloc[split_index:split_index+10].copy()
sample["P_HOME_WIN"] = probs[:10]
print("\nExample predictions:")
print(sample[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_WIN", "P_HOME_WIN"]])
