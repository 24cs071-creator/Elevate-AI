"""Synthetic training-data generator for the ElevateAI prototype.

IMPORTANT: all data is SIMULATED. No real elevator data is used.
The same FAULT_OFFSETS are used by the live sensor simulator (backend/app/services/simulator.py),
so the model is trained on the same physical "shape" of faults it will later see in the demo.
"""
import numpy as np
import pandas as pd

FEATURES = ["temperature", "vibration", "current", "speed", "door_time"]
CLASSES = ["NORMAL", "MOTOR_OVERHEATING", "VIBRATION_FAULT", "DOOR_FAULT",
           "CURRENT_ABNORMALITY", "SPEED_ABNORMALITY"]

# (mean, std) of every sensor during healthy operation
NORMAL_PROFILE = {
    "temperature": (45.0, 3.5),   # deg C   (normal 35-55)
    "vibration": (2.0, 0.35),     # mm/s    (normal 1-3)
    "current": (8.0, 0.7),        # A       (normal 6-10)
    "speed": (1.4, 0.07),         # m/s     (normal 1.2-1.6)
    "door_time": (2.0, 0.22),     # sec     (normal 1.5-2.5)
}

# Shift applied to the healthy profile at full fault intensity (1.0)
FAULT_OFFSETS = {
    "MOTOR_OVERHEATING": {"temperature": 42.0, "current": 4.0, "vibration": 1.2},
    "VIBRATION_FAULT": {"vibration": 6.5, "temperature": 9.0, "current": 1.8},
    "DOOR_FAULT": {"door_time": 3.4},
    "CURRENT_ABNORMALITY": {"current": 6.5, "temperature": 7.0, "vibration": 1.0},
    "SPEED_ABNORMALITY": {"speed": -0.65, "current": 0.8},
}

_CLIP = {"temperature": (20, 130), "vibration": (0.1, 20), "current": (1, 30),
         "speed": (0.1, 3.0), "door_time": (0.5, 12)}


def _sample_normal(rng, n):
    return {k: rng.normal(m, s, n) for k, (m, s) in NORMAL_PROFILE.items()}


def generate_dataset(n_normal=3000, n_per_fault=700, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []

    df = pd.DataFrame(_sample_normal(rng, n_normal))
    df["label"] = "NORMAL"
    frames.append(df)

    for label, offsets in FAULT_OFFSETS.items():
        base = _sample_normal(rng, n_per_fault)
        data = {k: v.copy() for k, v in base.items()}
        severity = rng.uniform(0.3, 1.25, n_per_fault)          # mild -> severe faults
        for key, off in offsets.items():
            data[key] = data[key] + severity * off * rng.uniform(0.85, 1.15, n_per_fault)
        if label == "SPEED_ABNORMALITY":                          # ~30% are over-speed events
            over = rng.random(n_per_fault) < 0.3
            data["speed"] = np.where(over, base["speed"] + severity * 0.55, data["speed"])
        df = pd.DataFrame(data)
        df["label"] = label
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    for k, (lo, hi) in _CLIP.items():
        out[k] = out[k].clip(lo, hi)
    out[FEATURES] = out[FEATURES].round(3)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


if __name__ == "__main__":
    d = generate_dataset()
    print(d.groupby("label").mean(numeric_only=True).round(2))
