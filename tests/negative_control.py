"""Prove that defects inserted into a *real encoded MP4* set the right alarms."""

import argparse
import json
import subprocess as sp
import sys
import tempfile
from pathlib import Path

from .check_render import ROOT
from .overlay_audit.layout import LAYOUTS, Box
from .overlay_audit.media import probe
from .overlay_audit.results import Ledger, begin_report
from .overlay_audit.verify import verify


def damage(source, directory, nvenc):
    # Take small patches from single donor frames before starting the re-encode.
    # This avoids buffering 78 seconds of 4K footage in an FFmpeg split filter.
    height = probe(source)["resolution"][1]
    layout = LAYOUTS[height]
    # The right dashboard spans the tachometer and both colored bars. Erase
    # a course segment and the tiny speed decimal separately from the holds.
    dashboard, gap, decimal = {
        2160: (Box(2660, 1550, 1152, 582), Box(222, 92, 128, 48), Box(3397, 1754, 15, 22)),
        1080: (Box(1132, 674, 772, 392), Box(148, 62, 86, 32), Box(1625, 816, 6, 5)),
        720: (Box(690, 412, 578, 296), Box(112, 46, 64, 24), Box(1060, 522, 4, 4)),
    }[height]
    patches = [
        # donor time, region, on, off
        (49.99, layout.road, 50.00, 50.65),  # hold the road
        (59.90, layout.lap, 60.00, 60.65),  # hold the clock
        (75.00, dashboard, 76.02, 76.95),  # full throttle across a lift
        (78.00, layout.minimap, 78.02, 79.09),  # pin the dot
        (75.00, layout.g_panel, 78.02, 79.09),  # steady G through a corner
        (85.20, layout.gear, 86.00, 86.50),  # miss a gear shift
    ]
    result = directory / "injected-defects.mp4"
    base = ["ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-threads", "5"]
    command = [*base, "-i", str(source)]
    filters = []
    previous = "0:v:0"
    for i, (donor, box, start, end) in enumerate(patches, 1):
        patch = directory / f"donor-{i}.png"
        sp.run(
            [
                *base,
                "-ss",
                str(donor),
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-vf",
                box.crop(),
                "-threads:v",
                "1",
                str(patch),
            ],
            check=True,
        )
        command.extend(["-i", str(patch)])
        filters.append(
            f"[{previous}][{i}:v]overlay={box.x}:{box.y}:enable='between(t,{start},{end})'[v{i}]"
        )
        previous = f"v{i}"
    filters.append(
        f"[{previous}]drawbox=x={gap.x}:y={gap.y}:w={gap.w}:h={gap.h}:"
        "color=black:t=fill:enable='between(t,32,32.5)',"
        f"drawbox=x={decimal.x}:y={decimal.y}:w={decimal.w}:h={decimal.h}:"
        "color=black:t=fill:enable='between(t,45,45.5)'[extra]"
    )
    previous = "extra"
    codec = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-b:v", "18M"]
        if nvenc
        else ["-c:v", "libx264", "-threads:v", "6", "-crf", "17", "-preset", "veryfast"]
    )
    sp.run(
        [
            *command,
            "-filter_complex_threads",
            "2",
            "-filter_complex",
            ";".join(filters),
            "-map",
            f"[{previous}]",
            "-map",
            "0:a:0",
            *codec,
            "-pix_fmt",
            "yuv420p",
            "-af",
            "volume=0:enable='between(t,73,73.6)'",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-metadata",
            "title=INTENTIONALLY BROKEN - audit negative control",
            str(result),
        ],
        check=True,
    )
    return result


def detections(log):
    """Require failures where each defect was inserted, not just any red result."""
    found = {}
    probes = {
        "camera.content": 50.35,
        "camera.timing": 50.35,
        "camera.repeated": 50.35,
        "map.closed_loop": 32.25,
        "hud.brake_bar": 76.50,
        "hud.gear": 86.34,
        "hud.lateral_g": 78.55,
        "hud.longitudinal_g": 78.55,
        "hud.total_g": 78.55,
        "hud.g_meter": 78.55,
        "hud.lap_clock": 60.30,
        "audio.source": 73.30,
        "map.motion": 78.55,
        "audio.full_load_signal": 73.30,
        "hud.rpm": 76.50,
        "hud.mph": 76.50,
        "hud.throttle": 76.50,
        "hud.tachometer": 76.50,
        "hud.green_bar": 76.50,
        "hud.open_vs_closed": 76.50,
    }
    for name, instant in probes.items():
        check = log.checks[name]
        # Timing compares each image with its immediate neighbors. For a long
        # freeze, at least the first dropped frame must be detected.
        intervals = check["intervals_s"]
        if name == "camera.timing":
            inside = any(start < 50.65 and end > 50 for start, end in intervals)
        else:
            inside = any(start <= instant < end for start, end in intervals)
        found[name] = check["status"] == "FAIL" and inside
    found["missing_mph_decimal"] = any(
        start <= 45.25 < end for start, end in log.checks["hud.mph"]["intervals_s"]
    )
    cuts = log.checks["audio.throttle_lifts"]
    found["audio.throttle_lifts"] = (
        cuts["status"] == "FAIL"
        and isinstance(cuts["actual"], list)
        and any(76 < item["ecu_s"] < 76.2 and not item["ok"] for item in cuts["actual"])
    )
    pulls = log.checks["audio.full_load"]
    found["audio.full_load"] = (
        pulls["status"] == "FAIL"
        and isinstance(pulls["actual"], list)
        and any(item["start_s"] < 73.3 < item["end_s"] and not item["ok"] for item in pulls["actual"])
    )
    return found


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--video", required=True, type=Path, help="A passing full-length sample MP4")
    cli.add_argument("--report", required=True, type=Path)
    cli.add_argument("--nvenc", action="store_true", help="Use an NVIDIA encoder instead of x264")
    args = cli.parse_args()
    begin_report(args.report, "detections.json")
    clean, broken = Ledger(), Ledger()
    print("Verifying the clean control first...", flush=True)
    verify(clean, ROOT, args.video.resolve(), "GX010055")
    clean.save(args.report / "clean")
    if clean.failures:
        sys.exit(f"Invalid starting control. Failed {', '.join(clean.failures)}")
    print("Encoding deliberate faults and auditing the result...", flush=True)
    with tempfile.TemporaryDirectory(prefix="damaged-render-") as directory:
        damaged = damage(args.video.resolve(), Path(directory), args.nvenc)
        verify(broken, ROOT, damaged, "GX010055")
        broken.info["intentionally_damaged"] = True
        broken.save(args.report / "broken")
    found = detections(broken)
    result = {"passed": all(found.values()), "completed": True, "detected": found}
    (args.report / "detections.json").write_text(json.dumps(result, indent=2) + "\n")
    for name, detected in found.items():
        print("CAUGHT" if detected else "MISSED", name)
    return int(not all(found.values()))


if __name__ == "__main__":
    sys.exit(main())
