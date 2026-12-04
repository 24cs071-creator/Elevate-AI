"""Train the ElevateAI prototype models on SIMULATED data.

    RandomForestClassifier -> fault classification (6 classes)
    IsolationForest        -> unsupervised anomaly detection trained on healthy data only

Run from the project root:   python ml/train_model.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from ml.dataset_generator import FEATURES, generate_dataset

MODEL_DIR = ROOT / "ml" / "models"
MODEL_PATH = MODEL_DIR / "elevator_model.joblib"
DATA_DIR = ROOT / "data"


def train(verbose: bool = True) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset()
    df.to_csv(DATA_DIR / "training_data.csv", index=False)
    X, y = df[FEATURES], df["label"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    rf = RandomForestClassifier(n_estimators=120, max_depth=14, min_samples_leaf=3,
                                random_state=42, n_jobs=-1).fit(X_tr, y_tr)
    pred = rf.predict(X_te)
    accuracy = float(accuracy_score(y_te, pred))

    iso = IsolationForest(n_estimators=100, contamination=0.02, random_state=42)
    iso.fit(X_tr[y_tr == "NORMAL"])

    metrics = {
        "algorithm": "RandomForestClassifier + IsolationForest",
        "training_samples": int(len(X_tr)),
        "test_samples": int(len(X_te)),
        "holdout_accuracy": round(accuracy, 4),
        "classes": list(rf.classes_),
        "features": FEATURES,
        "data_source": "SIMULATED (synthetic) - prototype only",
    }
    joblib.dump({"rf": rf, "iso": iso, "metrics": metrics}, MODEL_PATH)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(classification_report(y_te, pred, digits=3))
        print(f"Hold-out accuracy: {accuracy:.3f}\nModel saved to {MODEL_PATH}")
    return metrics


if __name__ == "__main__":
    train()
