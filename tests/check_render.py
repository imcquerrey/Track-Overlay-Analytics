"""Run with python -m tests.check_render. See tests/README.md for the sampling contract."""

import argparse
import os
import shutil
import subprocess as sp
import sys
import tempfile
import traceback
from pathlib import Path

import cv2

from .overlay_audit.reference import SESSION
from .overlay_audit.results import Ledger, begin_report
from .overlay_audit.verify import verify

ROOT = Path(__file__).resolve().parents[1]


def render(root, output, report, cpu, height=None):
    """Launch the public script in a clean folder, without overwriting a user's MP4."""
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if cpu:
        actual = shutil.which("ffmpeg")
        if not actual:
            raise RuntimeError("FFmpeg is missing")
        env["OVERLAY_SYSTEM_FFMPEG"] = actual
        env["PATH"] = str(root / "tests/cpu") + os.pathsep + env["PATH"]
    for name in [
        "GX010055.mp4",
        "GX010056.mp4",
        "GX010055.csv",
        "GX010056.csv",
        SESSION,
        "dataMarks.txt",
    ]:
        (output / name).symlink_to(root / name)
    log_file = report / "render.log"
    command = [sys.executable, "-u", str(root / "newMain.py")]
    if height is not None:
        command += ["--height", height]
    try:
        with log_file.open("wb") as handle:
            sp.run(
                command,
                cwd=output,
                env=env,
                stdout=handle,
                stderr=sp.STDOUT,
                check=True,
                timeout=3600,
            )
    finally:
        if (output / "ffmpeg_error.log").is_file():
            shutil.copyfile(output / "ffmpeg_error.log", report / "encoder.log")
    return output / "GX010055Final.mp4"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--video", type=Path, help="Existing full-length sample render")
    mode.add_argument("--render", action="store_true", help="Render in a temporary working directory")
    profile = ap.add_mutually_exclusive_group()
    profile.add_argument("--auto", action="store_true",
                         help="Check an untrimmed sample overlay with adjacent match.json")
    profile.add_argument("--legacy", action="store_true",
                         help="Check an archived render from before the phone sync correction")
    ap.add_argument("--session", choices=["GX010055", "GX010056"], default="GX010055")
    ap.add_argument("--cpu", action="store_true", help="Exercise the software encoder with --render")
    ap.add_argument("--height", choices=["720", "1080", "source"],
                    help="Select the render profile or require this size for --video")
    ap.add_argument(
        "--save-video", action="store_true", help="Keep the freshly rendered MP4 in --report"
    )
    ap.add_argument(
        "--report", required=True, type=Path, help="Output directory for JSON, plain text and CSV"
    )
    args = ap.parse_args(argv)
    if args.render and (args.auto or args.legacy):
        ap.error("--auto and --legacy require --video")
    if (args.cpu or args.save_video) and not args.render:
        ap.error("--cpu and --save-video are render options")
    if args.render and args.session != "GX010055":
        ap.error("The public renderer only processes the first session. Use --video for the alias.")
    report = args.report.resolve()
    report.mkdir(parents=True, exist_ok=True)
    if args.save_video and (report / "GX010055Final.mp4").exists():
        ap.error("Refusing to overwrite an existing render. Choose a fresh report folder.")
    begin_report(report)
    log = Ledger()
    error = False
    try:
        with tempfile.TemporaryDirectory(prefix="overlay-audit-") as staging:
            if args.render:
                print(f"Rendering the stock sample. See {report / 'render.log'}", flush=True)
                video = render(ROOT, Path(staging), report, args.cpu, args.height)
                if args.save_video:
                    with video.open("rb") as source, (report / video.name).open("xb") as dest:
                        shutil.copyfileobj(source, dest)
            else:
                video = args.video.resolve()
            print("Auditing camera, audio, GPS and dashboard...", flush=True)
            expected_height = {"source": 2160, "1080": 1080, "720": 720}.get(args.height)
            if args.render and expected_height is None:
                expected_height = 1080
            verify(log, ROOT, video, args.session, expected_height=expected_height,
                   auto=args.auto, legacy=args.legacy)
    except (
        OSError,
        ValueError,
        RuntimeError,
        LookupError,
        ZeroDivisionError,
        sp.SubprocessError,
        cv2.error,
    ) as exc:
        error = True
        log.check(
            "audit.complete",
            False,
            "All media decoded and all checks executed",
            f"{type(exc).__name__} {exc}",
        )
        traceback.print_exc()
    else:
        log.check("audit.complete", True, "All media decoded and all checks executed", "Complete")
    print(log.save(report), end="")
    print(f"Report {report / 'report.json'}")
    if error:
        return 2
    return int(bool(log.failures))


if __name__ == "__main__":
    sys.exit(main())
