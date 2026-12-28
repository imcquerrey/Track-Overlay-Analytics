"""Identify RaceChrono and Haltech data by their export headers, not filenames."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .racechrono import speed_columns


@dataclass
class Log:
    path: Path
    kind: str
    header_lines: int
    seconds: np.ndarray  # One timestamp per original data row. ECU relative, phone Unix.
    speed: np.ndarray  # m/s
    rpm: np.ndarray | None = None

    def window(self, start, duration, destination):
        """Copy native metadata and all original channels in [start, start + duration)."""
        chosen = (self.seconds >= start) & (self.seconds < start + duration)
        indices = np.flatnonzero(chosen)
        if not len(indices):
            raise ValueError(f"No {self.kind} records in the selected video interval")
        # Copy the original bytes, retaining blank sensor cells, timestamp precision,
        # duplicate samples, units, channel configuration and original line endings.
        with self.path.open("rb") as source, Path(destination).open("xb") as out:
            for _ in range(self.header_lines):
                out.write(next(source))
            n = 0
            for line in source:
                if not line.strip():
                    continue
                if n >= len(chosen):
                    raise ValueError(f"Row layout changed in {self.path.name}")
                if chosen[n]:
                    out.write(line)
                n += 1
            if n != len(chosen):
                raise ValueError(f"Row layout changed in {self.path.name}")
        selected = self.seconds[indices]
        return {"rows": len(indices), "first_s": float(selected.min()), "last_s": float(selected.max())}


def samples(clock, values):
    """Get the last finite observation at each time for one sparse channel."""
    mask = np.isfinite(clock) & np.isfinite(values)
    when, value = clock[mask], values[mask]
    if len(when) < 2:
        raise ValueError("Too few finite samples")
    if np.any(np.diff(when) < 0):
        order = np.argsort(when, kind="stable")
        when, value = when[order], value[order]
    keep = np.r_[np.diff(when) > 0, True]
    if keep.sum() < 2:
        raise ValueError("Too few distinct timestamps")
    return when[keep], value[keep]


def _fields(line):
    try:
        return [name.strip().lower() for name in next(csv.reader([line], strict=True))]
    except csv.Error as exc:
        raise ValueError("Invalid CSV header") from exc


def _layout(path):
    """Return export kind, data row, time/speed/RPM columns and speed units."""
    channels = ["log time"]
    with path.open(encoding="utf-8-sig", errors="replace") as source:
        for index, line in enumerate(source):
            if line.lower().startswith("timestamp,"):
                fields = _fields(line)
                units = _fields(source.readline())
                sources = _fields(source.readline())
                if not {"speed", "latitude", "longitude"} <= set(fields):
                    raise ValueError("RaceChrono export needs GPS coordinates and speed")
                if len(units) != len(fields) or not sources or units[0] != "unix time":
                    raise ValueError("Expected RaceChrono v3 units and source rows")
                gps, _ = speed_columns(fields, sources)
                if units[gps] != "m/s":
                    raise ValueError("Export RaceChrono speeds in m/s")
                return "racechrono", index + 3, gps, None
            if line.startswith("Channel :"):
                channels.append(line.partition(":")[2].strip().lower())
            elif re.match(r"^\d{2}:\d{2}:\d{2}\.\d+,", line):
                if "rpm" not in channels or "vehicle speed" not in channels:
                    raise ValueError("Haltech export needs RPM and Vehicle Speed")
                return "haltech", index, channels.index("vehicle speed"), channels.index("rpm")
    raise ValueError("Unrecognized CSV or no telemetry samples")


def read_log(path):
    """Load only the columns required to match. Preserve the source for rendering."""
    path = Path(path)
    kind, skip, speed_col, rpm_col = _layout(path)
    use = [0, speed_col] if rpm_col is None else [0, speed_col, rpm_col]
    frame = pd.read_csv(path, header=None, skiprows=skip, usecols=use, low_memory=False,
                        encoding_errors="replace")

    def numbers(column):
        return pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)

    speed = numbers(speed_col)
    if kind == "racechrono":
        seconds = numbers(0)
        rpm = None
    else:
        clock = pd.to_timedelta(frame[0], errors="coerce")
        if not len(clock) or pd.isna(clock.iloc[0]):
            raise ValueError("Missing initial Haltech timestamp")
        # Subtract as timedeltas first so e.g. 23:41:00.001 is precisely
        # one millisecond after 23:41:00.000 at the CSV cut boundary.
        seconds = (clock - clock.iloc[0]).dt.total_seconds().to_numpy(dtype=float)
        if np.any(np.diff(seconds[np.isfinite(seconds)]) < 0):
            raise ValueError("Haltech time went backwards. Export one continuous recording per file.")
        # The raw NSP vehicle speed in this export profile is tenths of km/h.
        speed = speed / 36.0
        rpm = numbers(rpm_col)
        samples(seconds, rpm)
    samples(seconds, speed)
    return Log(path, kind, skip, seconds, speed, rpm)
