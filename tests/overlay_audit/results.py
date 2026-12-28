"""A machine-readable ledger of checks and half-open time intervals."""

import csv
import json
from pathlib import Path

import numpy as np

from .reference import FPS


def runs(mask):
    edges = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def _value(x):
    if isinstance(x, np.ndarray):
        return _value(x.tolist())
    if isinstance(x, np.generic):
        return _value(x.item())
    if isinstance(x, float):
        return round(x, 6) if np.isfinite(x) else None
    if isinstance(x, (list, tuple)):
        return [_value(y) for y in x]
    if isinstance(x, dict):
        return {key: _value(value) for key, value in x.items()}
    return x


def begin_report(folder: Path, name="report.json"):
    """Invalidate the previous verdict before a repeat run starts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text('{"passed": false, "completed": false}\n')


class Ledger:
    def __init__(self):
        self.checks = {}
        self.columns = {}
        self.info = {}

    def check(self, name, ok, expected, actual, *, warning=False, spans=None):
        if name in self.checks:
            raise ValueError("Duplicate test " + name)
        self.checks[name] = {
            "status": "PASS" if ok else ("WARN" if warning else "FAIL"),
            "expected": expected,
            "actual": _value(actual),
            "intervals_s": _value(spans or []),
        }

    def mask(self, name, problem, expected, actual=None, *, warning=False):
        problem = np.asarray(problem, bool)
        spans = [(a / FPS, b / FPS) for a, b in runs(problem)]
        detail = {"bad_frames": int(problem.sum()), **(actual or {})}
        self.check(name, not spans, expected, detail, warning=warning, spans=spans)
        self.columns[name] = problem.astype(int)

    @property
    def failures(self):
        return [k for k, v in self.checks.items() if v["status"] == "FAIL"]

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        warnings = [k for k, v in self.checks.items() if v["status"] == "WARN"]
        completed = bool(self.checks) and "audit.complete" not in self.failures
        passed = completed and not self.failures
        payload = {
            "passed": passed,
            "completed": completed,
            "info": self.info,
            "failures": self.failures,
            "warnings": warnings,
            "checks": self.checks,
        }
        if self.columns:
            with (folder / "frames.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["frame", "time_s", *self.columns])
                for i in range(len(next(iter(self.columns.values())))):
                    writer.writerow(
                        [i, f"{i / FPS:.6f}", *(_value(values[i]) for values in self.columns.values())]
                    )
        elif (folder / "frames.csv").exists():
            (folder / "frames.csv").write_text("frame,time_s\n")
        verdict = ("PASS WITH WARNING" if warnings else "PASS") if passed else "FAIL"
        summary = f"{verdict}  |  {len(self.checks)} checks, {len(self.failures)} failed, {len(warnings)} warning{'s' if len(warnings) != 1 else ''}"
        lines = [summary, self.info.get("output", "Overlay audit"), ""]
        for name, item in self.checks.items():
            lines.extend(
                [
                    f"{item['status']:4}  {name}",
                    f"      Expected {item['expected']}",
                    "      Observed " + json.dumps(item["actual"]),
                ]
            )
            if item["intervals_s"]:
                spans = [f"{a:.3f}–{b:.3f}" for a, b in item["intervals_s"][:10]]
                lines.append("      Seconds " + ", ".join(spans))
        text = "\n".join(lines) + "\n"
        (folder / "report.txt").write_text(text)
        (folder / "report.json").write_text(
            json.dumps(_value(payload), indent=2, allow_nan=False) + "\n"
        )
        return text
