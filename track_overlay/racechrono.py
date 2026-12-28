"""RaceChrono CSV loading."""

import numpy as np
import pandas as pd

RACECHRONO_MPS_TO_MPH = 2.2369362920544


def speed_columns(names, sources):
    """Resolve raw and calculated speed by source even if their order changes."""
    speeds = [i for i, name in enumerate(names) if name.split(".")[0].strip().lower() == "speed"]
    if not speeds:
        raise ValueError("RaceChrono CSV missing speed column")
    gps = next((i for i in speeds if i < len(sources) and "gps" in str(sources[i]).lower()),
               speeds[0])
    calc = next((i for i in speeds if i < len(sources) and "calc" in str(sources[i]).lower()),
                gps)
    return gps, calc


def _load_racechrono_csv(path):
    # RaceChrono has a small text header then a CSV header line starting with "timestamp,"
    header_idx = None
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for i, line in enumerate(f):
            if line.lower().startswith("timestamp,"):
                header_idx = i
                break
    if header_idx is None:
        raise SystemExit(f"Could not find RaceChrono header row in: {path}")

    df = pd.read_csv(path, skiprows=header_idx, low_memory=False, encoding_errors="replace")
    df.columns = [name.strip().lower() for name in df.columns]
    if len(df) < 3:
        raise SystemExit("RaceChrono CSV missing units, sources or data")
    gps_col, calc_col = speed_columns(df.columns, df.iloc[1].to_list())
    # First 2 rows after header are units/source rows (non-numeric "timestamp")
    df["timestamp_num"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.loc[np.isfinite(df["timestamp_num"])]
    df = df.sort_values("timestamp_num", kind="stable")

    def values(name):
        if name not in df:
            return np.full(len(df), np.nan)
        return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64)

    numeric = pd.DataFrame({
        "t_unix": values("timestamp_num"),
        "calculated_mps": values(df.columns[calc_col]),
        "gps_speed_mps": values(df.columns[gps_col]),
        "lap_number": values("lap_number"),
        "lat_g": values("lateral_acc"),
        "lon_g": values("longitudinal_acc"),
        "gps_lat": values("latitude"),
        "gps_lon": values("longitude"),
    }).replace([np.inf, -np.inf], np.nan)
    if numeric["t_unix"].duplicated().any():
        # Sensor updates and lap transitions can occupy separate rows at
        # identical timestamps. Keep the last observation of each channel.
        numeric = numeric.groupby("t_unix", sort=False, as_index=False).last()
    out = {k: numeric[k].to_numpy(dtype=float) for k in numeric}
    calculated = out.pop("calculated_mps")
    out["speed_mph"] = np.where(
        np.isfinite(calculated), calculated, out["gps_speed_mps"]
    ) * RACECHRONO_MPS_TO_MPH
    return out
