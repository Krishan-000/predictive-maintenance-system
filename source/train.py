from preprocessing import load_data

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

import joblib

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"

X, y, scaler = load_data(DATA_PATH)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    pred
)

print("Accuracy:", accuracy)


BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

joblib.dump(
    model,
    MODELS_DIR / "model.pkl"
)

joblib.dump(
    scaler,
    MODELS_DIR / "scaler.pkl"
)

print("Model saved successfully")

print("Model Saved")