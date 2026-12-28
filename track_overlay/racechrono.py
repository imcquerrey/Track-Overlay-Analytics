"""RaceChrono CSV loading."""

import numpy as np
import pandas as pd

RACECHRONO_MPS_TO_MPH = 2.2369362920544


def _load_racechrono_csv(path):
    # RaceChrono has a small text header then a CSV header line starting with "timestamp,"
    header_idx = None
    with open(path, "r", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.lower().startswith("timestamp,"):
                header_idx = i
                break
    if header_idx is None:
        raise SystemExit(f"Could not find RaceChrono header row in: {path}")

    df = pd.read_csv(path, skiprows=header_idx, engine="python")
    # First 2 rows after header are units/source rows (non-numeric "timestamp")
    df["timestamp_num"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.loc[np.isfinite(df["timestamp_num"])].copy()

    # Pick speed column (RaceChrono sometimes has duplicates like speed & speed.1)
    speed_col = "speed.1" if "speed.1" in df.columns else (
        "speed" if "speed" in df.columns else None)
    if speed_col is None:
        raise SystemExit("RaceChrono CSV missing speed column.")

    def values(name):
        if name not in df:
            return np.full(len(df), np.nan)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

    out = {
        "t_unix": values("timestamp_num"),
        "speed_mph": values(speed_col) * RACECHRONO_MPS_TO_MPH,
        # GPS receiver speed is separate from the calculated synchronization channel.
        "gps_speed_mps": values("speed"),
        "lap_number": values("lap_number"),
        "lat_g": values("lateral_acc"),
        "lon_g": values("longitudinal_acc"),
        "gps_lat": values("latitude"),
        "gps_lon": values("longitude"),
    }
    # Basic cleanup
    m = np.isfinite(out["t_unix"]) & np.isfinite(out["speed_mph"])
    for k in out:
        out[k] = out[k][m]
    return out
