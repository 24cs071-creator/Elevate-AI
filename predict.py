"""Inference + health scoring for the ElevateAI prototype (simulated-data model)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from ml.dataset_generator import FEATURES

MODEL_PATH = ROOT / "ml" / "models" / "elevator_model.joblib"
MODEL_LABEL = "RandomForest + IsolationForest (prototype trained on simulated data)"

# key: (normal_low, normal_high, critical_low, critical_high, label, unit)
BANDS = {
    "temperature": (35.0, 55.0, 20.0, 85.0, "Temperature", "°C"),
    "vibration": (1.0, 3.0, -2.0, 9.0, "Vibration", "mm/s"),
    "current": (6.0, 10.0, 2.0, 16.0, "Motor Current", "A"),
    "speed": (1.2, 1.6, 0.6, 2.2, "Speed", "m/s"),
    "door_time": (1.5, 2.5, 0.5, 6.0, "Door Closing Time", "sec"),
}
WEIGHTS = {"temperature": 35, "vibration": 35, "current": 25, "speed": 20, "door_time": 20}

KNOWLEDGE = {
    "MOTOR_OVERHEATING": {
        "label": "Possible Motor Overheating",
        "params": ["Temperature", "Motor Current"],
        "cause": "Motor overload, restricted cooling/ventilation or degraded winding insulation.",
        "action": "Inspect motor cooling, ventilation and load; verify winding temperature.",
    },
    "VIBRATION_FAULT": {
        "label": "Possible Bearing / Vibration Fault",
        "params": ["Vibration", "Temperature"],
        "cause": "Worn bearings, loose motor mounting, guide-rail misalignment or rope tension imbalance.",
        "action": "Inspect bearings, guide shoes and motor mounts; check rope tension and alignment.",
    },
    "DOOR_FAULT": {
        "label": "Possible Door Mechanism Fault",
        "params": ["Door Closing Time"],
        "cause": "Obstructed door track, worn rollers, slack door belt or door-operator issue.",
        "action": "Inspect door track, rollers, belt and operator; clean and lubricate.",
    },
    "CURRENT_ABNORMALITY": {
        "label": "Possible Motor Current Abnormality",
        "params": ["Motor Current", "Temperature"],
        "cause": "Drive/inverter fault, mechanical overload, brake drag or winding fault.",
        "action": "Check drive parameters, brake release and mechanical load; test winding resistance.",
    },
    "SPEED_ABNORMALITY": {
        "label": "Possible Speed Abnormality",
        "params": ["Speed"],
        "cause": "Encoder or governor deviation, traction slip or drive configuration drift.",
        "action": "Check speed encoder, traction sheave condition and drive calibration.",
    },
}

URGENCY = {
    "LOW": "Monitor the trend and review at the next scheduled service.",
    "MEDIUM": "Schedule technician inspection within the recommended maintenance window.",
    "HIGH": "Schedule technician inspection within 24-48 hours.",
    "CRITICAL": "Prioritise technician attendance as soon as possible.",
}


def _penalty(key: str, value: float) -> float:
    lo, hi, clo, chi, _, _ = BANDS[key]
    if value > hi:
        return min(1.0, (value - hi) / (chi - hi))
    if value < lo:
        return min(1.0, (lo - value) / (lo - clo))
    return 0.0


def _health_label(h: float) -> str:
    return "Excellent" if h >= 90 else "Good" if h >= 75 else "Warning" if h >= 50 else "Critical"


class ElevatorPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        bundle = joblib.load(model_path)
        self.rf = bundle["rf"]
        self.iso = bundle["iso"]
        self.metrics = bundle.get("metrics", {})
        self.rf.n_jobs = 1
        self.classes = list(self.rf.classes_)

    # ---- public API -------------------------------------------------
    def predict(self, reading: dict, recent_abnormal: int = 0) -> dict:
        return self.predict_series([reading], recent_abnormal)[0]

    def predict_series(self, readings: list, recent_abnormal: int = 0) -> list:
        """Analyse readings in chronological order (batched model calls)."""
        X = pd.DataFrame([[float(r[f]) for f in FEATURES] for r in readings], columns=FEATURES)
        proba = self.rf.predict_proba(X)
        iso_pred = self.iso.predict(X)
        iso_score = self.iso.decision_function(X)
        hist = ["?"] * recent_abnormal
        out = []
        for i, r in enumerate(readings):
            recent = sum(1 for s in hist[-10:] if s != "NORMAL")
            res = self._assemble(r, proba[i], iso_pred[i] == -1, float(iso_score[i]), recent)
            hist.append(res["status"])
            out.append(res)
        return out

    # ---- internals --------------------------------------------------
    def _assemble(self, r, proba, is_outlier, iso_score, recent):
        idx = int(np.argmax(proba))
        code = self.classes[idx]
        p_normal = float(proba[self.classes.index("NORMAL")])
        penalties = {k: _penalty(k, float(r[k])) for k in FEATURES}

        loss = sum(WEIGHTS[k] * penalties[k] for k in FEATURES)       # parameter deviation
        loss += (1.0 - p_normal) * 15.0                                # model fault likelihood
        loss += 4.0 if is_outlier else 0.0                             # isolation-forest outlier
        loss += min(8.0, recent * 0.8)                                 # recent abnormal readings
        health = float(np.clip(100.0 - loss, 0, 100))
        confidence = float(proba[idx]) * 100

        if code != "NORMAL" and confidence >= 70:
            health = min(health, 74.0)
        status = "NORMAL" if health >= 75 else "WARNING" if health >= 50 else "CRITICAL"
        if status == "NORMAL":
            code, confidence = "NORMAL", p_normal * 100

        if code == "NORMAL":
            severity = "NONE"
        else:
            severity = "LOW" if health >= 75 else "MEDIUM" if health >= 55 else "HIGH" if health >= 35 else "CRITICAL"

        detected, affected = [], []
        for k in FEATURES:
            if penalties[k] > 0.12:
                _, hi, _, _, label, _ = BANDS[k][0], BANDS[k][1], 0, 0, BANDS[k][4], 0
                direction = "High" if float(r[k]) > BANDS[k][1] else "Low"
                detected.append(f"{direction} {label.lower()}")
                affected.append(label)

        info = KNOWLEDGE.get(code)
        if info:
            fault_type, cause = info["label"], info["cause"]
            recommendation = f"{info['action']} {URGENCY[severity]}"
            if not affected:
                affected = info["params"]
        else:
            fault_type, cause = "None", "No abnormal pattern detected."
            recommendation = "No action required. Continue routine preventive maintenance."

        return {
            "status": status,
            "fault_code": code,
            "fault_type": fault_type,
            "confidence": round(confidence, 1),
            "severity": severity,
            "health_score": int(round(health)),
            "health_label": _health_label(health),
            "recommendation": recommendation,
            "possible_cause": cause,
            "affected_parameters": affected,
            "detected_conditions": detected,
            "anomaly": bool(is_outlier),
            "anomaly_score": round(iso_score, 4),
            "probabilities": {c: round(float(p) * 100, 1) for c, p in zip(self.classes, proba)},
            "model": MODEL_LABEL,
        }


if __name__ == "__main__":
    p = ElevatorPredictor()
    demo = {"temperature": 82, "vibration": 3.1, "current": 12.0, "speed": 1.4, "door_time": 2.0}
    import json
    print(json.dumps(p.predict(demo), indent=2))
