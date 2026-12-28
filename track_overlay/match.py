"""Pair unordered camera footage and logs and export one folder per distinct clip."""

from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .engine_audio import analyze_audio, audio_match, clearly_better
from .recordings import read_log, samples
from .speed_alignment import MIN_MARGIN, speed_match

RENDERER = Path(__file__).resolve().parents[1] / "newMain.py"
SOURCES = ("video", "haltech", "racechrono")


def _stamp(path):
    """Detect edits and replacements without re-reading a multi-GB video."""
    info = path.stat()
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _check_sources(data):
    for label in SOURCES:
        source = Path(data[label])
        if not source.is_absolute() or not source.is_file():
            raise ValueError(f"Original {label} file is missing")
        if data["source_stats"][label] != _stamp(source):
            raise ValueError(f"Original {label} file changed. Run matching again.")


def _discover(inputs):
    """Resolve overlaps between input folders and collapse byte-identical copies."""
    groups = defaultdict(list)
    files = set()
    for name in inputs:
        root = Path(name).expanduser().resolve(strict=True)
        if root.is_file():
            files.add(root)
            continue
        for folder, dirs, names in os.walk(root):
            # Ignore repository internals and previously generated sessions.
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            if "match.json" in names and "racechrono.csv" in names and "haltech.csv" in names:
                dirs.clear()
                continue
            for filename in names:
                if Path(filename).suffix.lower() in (".mp4", ".csv"):
                    files.add((Path(folder) / filename).resolve())

    for path in sorted(files):
        if path.suffix.lower() in (".mp4", ".csv") and path.is_file():
            groups[path.suffix.lower(), path.stat().st_size].append(path)
    unique, aliases = [], {}
    for paths in groups.values():
        seen = {}
        for path in paths:
            if len(paths) > 1:
                with path.open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").digest()
                if digest in seen:
                    aliases.setdefault(str(seen[digest]), []).append(str(path))
                    continue
                seen[digest] = path
            unique.append(path)
    return sorted(unique), aliases


def _duration(video):
    """Use the camera stream, not the file modification time or audio length."""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=duration",
        "-of", "default=nk=1:nw=1", str(video)
    ], capture_output=True, text=True, timeout=60)
    try:
        duration = float(result.stdout)
    except ValueError:
        raise ValueError("No readable MP4 video stream with a duration") from None
    if result.returncode or not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid camera duration")
    if duration < 10:
        raise ValueError("Need at least ten seconds of driving to match speed")
    return duration


def _choose(candidates, distinct, label, record):
    """Guard against ties across logs as well as multiple lags in a single log."""
    ranked = sorted(candidates, key=lambda item: item[1].score, reverse=True)
    record[label + "_candidates"] = [
        {"path": str(log.path), **asdict(result)} for log, result in ranked
    ]
    if not ranked:
        raise ValueError(f"No readable {label} CSV")
    log, top = ranked[0]
    if not top.accepted:
        raise ValueError(top.reason)
    if len(ranked) > 1 and not distinct(top.score, ranked[1][1].score):
        raise ValueError(f"Ambiguous {label} match across files")
    return log, top


def pair(video, ecus, phones, record):
    """Find a full-coverage alignment for one clip. Logs can serve several clips."""
    duration = _duration(video)
    record["duration_s"] = duration
    if not ecus or not phones:
        raise ValueError("Need a readable Haltech log and RaceChrono export")
    sound = analyze_audio(video, duration)
    ecu, engine = _choose(
        ((log, audio_match(sound, *samples(log.seconds, log.rpm))) for log in ecus),
        clearly_better, "haltech", record,
    )
    times, speeds = samples(ecu.seconds, ecu.speed)
    phone, gps = _choose(
        ((log, speed_match(times, speeds, engine.start_s, duration, *samples(log.seconds, log.speed)))
         for log in phones),
        lambda best, rival: best - rival >= MIN_MARGIN, "racechrono", record,
    )
    phone_start = gps.start_unix_s
    # Adjacent or overlapping GoPro chapters should share one clock when
    # both loggers covered the whole stint. A clear conflict is unsafe even
    # if the isolated clip happens to strongly resemble another lap.
    span = times[-1] - times[0]
    if span > duration + 10:
        full = speed_match(times, speeds, times[0], span, *samples(phone.seconds, phone.speed))
        record["surrounding_drive"] = asdict(full)
        if full.accepted:
            projected = full.start_unix_s + engine.start_s - times[0]
            if abs(projected - phone_start) > 0.75:
                raise ValueError("Clip timing disagrees with the surrounding drive")
            phone_start = projected
    record.update(haltech=str(ecu.path), racechrono=str(phone.path),
                  ecu_start_s=engine.start_s, phone_start_unix_s=float(phone_start))
    return ecu, phone


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _bundle(folder, record, ecu, phone):
    # A failed export must never leave a half-written CSV pair labelled as matched.
    with tempfile.TemporaryDirectory(dir=folder.parent) as work:
        stage = Path(work)
        duration = record["duration_s"]
        record["haltech_rows"] = ecu.window(record["ecu_start_s"], duration, stage / "haltech.csv")
        record["racechrono_rows"] = phone.window(
            record["phone_start_unix_s"], duration, stage / "racechrono.csv"
        )
        _check_sources(record)
        _save(stage / "match.json", record)
        stage.rename(folder)


def _render(folder, height):
    command = [sys.executable, "-u", str(RENDERER), "--alignment", str(folder / "match.json")]
    if height is not None:
        command += ["--height", str(height)]
    with (folder / "render.log").open("wb") as log:
        result = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Rendering failed. See {folder / 'render.log'}")


def match_folder(inputs, output, *, render=True, height=None):
    """Write a local JSON report and the accepted sessions. Never modify an input."""
    if isinstance(inputs, (str, os.PathLike)):
        inputs = [inputs]
    if height is not None and str(height) not in ("720", "1080", "source"):
        raise ValueError("Expected a height of 720, 1080 or source")
    output = Path(output).expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Choose a new or empty output directory")
    paths, aliases = _discover(inputs)
    videos = [p for p in paths if p.suffix.lower() == ".mp4"]
    if not videos:
        raise ValueError("No MP4 files in the selected inputs")
    stamps = {str(path): _stamp(path) for path in paths}
    output.mkdir(parents=True, exist_ok=True)
    report = {"aliases": aliases, "skipped_csv": [], "clips": []}
    logs = {"haltech": [], "racechrono": []}
    for path in paths:
        if path.suffix.lower() != ".csv":
            continue
        try:
            log = read_log(path)
        except (OSError, ValueError) as exc:
            report["skipped_csv"].append({"path": str(path), "reason": str(exc)})
            continue
        logs[log.kind].append(log)

    for index, video in enumerate(videos, 1):
        print(f"[{index}/{len(videos)}] {video.name}", flush=True)
        record = {"video": str(video)}
        report["clips"].append(record)
        try:
            ecu, phone = pair(video, logs["haltech"], logs["racechrono"], record)
            record["source_stats"] = {key: stamps[record[key]] for key in SOURCES}
            folder = output / f"{index:03d}-{video.stem[:60]}"
            _bundle(folder, record, ecu, phone)
            record.update(folder=folder.name, status="matched")
            print(f"  {ecu.path.name} at {record['ecu_start_s']:.3f} s, "
                  f"{phone.path.name} at {record['phone_start_unix_s']:.3f} Unix", flush=True)
            if render:
                print(f"  Rendering {folder.name}/overlay.mp4", flush=True)
                _render(folder, height)
                record["status"] = "rendered"
        except (ValueError, subprocess.TimeoutExpired) as exc:
            record.update(status="review", reason=str(exc))
        except (OSError, RuntimeError) as exc:
            record.update(status="error", reason=str(exc))
        if "reason" in record:
            print(f"  {record['status']}: {record['reason']}", flush=True)
        _save(output / "report.json", report)
    print(f"Report: {output / 'report.json'}")
    return report


def load_alignment(path):
    """Resolve a saved result against original logs so edge interpolation has context."""
    path = Path(path).expanduser().resolve(strict=True)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a saved match object")
    _check_sources(data)
    for label in ("duration_s", "ecu_start_s", "phone_start_unix_s"):
        if (type(data[label]) not in (float, int) or not math.isfinite(data[label])
                or data[label] < 0 or (label == "duration_s" and data[label] < 10)):
            raise ValueError(f"Invalid {label}")
    dest = path.parent / "overlay.mp4"
    if dest.exists() or dest.is_symlink():
        raise ValueError(f"Refusing to overwrite {dest}")
    return data, dest
