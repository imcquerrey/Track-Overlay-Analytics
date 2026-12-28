"""Video metadata probing, encoder checks and raw-frame decoding."""

import json
import shutil
import subprocess

import numpy as np


def output_dimensions(width, height, target_height):
    """Fit the source to an even H.264 frame without upscaling or cropping."""
    if width < 2 or height < 2:
        raise ValueError("Could not determine the camera frame size")
    if target_height not in (720, 1080, None):
        raise ValueError("OUTPUT_HEIGHT must be 720, 1080 or None")
    out_h = min(height, target_height or height) // 2 * 2
    out_w = max(2, min(width // 2, round(width * out_h / (2 * height))) * 2)
    return out_w, out_h


def probe_video_props(path):
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe, "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate",
        "-of", "json", path
    ]
    try:
        out = subprocess.check_output(cmd)
        j = json.loads(out)
        s = j["streams"][0]

        def parse_rate(r):
            if not r or r == "0/0" or r == "0/1":
                return 0.0
            num, den = r.split("/")
            den = float(den)
            return float(num) / den if den else 0.0

        return {
            "W": int(s.get("width", 0) or 0),
            "H": int(s.get("height", 0) or 0),
            "fps_avg": parse_rate(s.get("avg_frame_rate", "0/1")),
            "fps_r": parse_rate(s.get("r_frame_rate", "0/1")),
        }
    except Exception:
        return None


def can_encode_frame(ffmpeg, width, height, fps, options, log):
    """Some FFmpeg builds advertise NVENC but open the GPU only on the first frame."""
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=size={width}x{height}:rate={fps:.9f}",
        "-frames:v", "1", "-an", *options, "-f", "null", "-",
    ]
    try:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=log, timeout=15, check=False)
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        log.write(b"Video encoder probe timed out.\n")
        return False


def start_ffmpeg_frame_reader(video_in: str, W: int, H: int, fps: float, start_s: float,
                              max_frames: int | None = None):
    """Decode frames with ffmpeg and stream raw BGR24 frames to Python (faster/more reliable than OpenCV on Windows)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(
            "ffmpeg not found on PATH. Install it (e.g. winget install Gyan.FFmpeg).")

    # Resize in the decoder before BGR crosses the pipe. Both the dashboard
    # and the encoder then work directly at the final frame dimensions.
    cmd = [
        ffmpeg, "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.6f}",
        "-i", video_in,
        "-map", "0:v:0",
        "-an", "-sn", "-dn",
        "-filter_threads", "4",
        "-vf", f"fps={fps:.9f},scale={W}:{H}:flags=area",
        *(["-frames:v", str(max_frames)] if max_frames is not None else []),
        "-pix_fmt", "bgr24",
        "-threads:v", "1",
        "-f", "rawvideo",
        "pipe:1",
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, bufsize=64 * 1024)

    def read_frame():
        # Read into writable storage, avoiding a second full-frame copy.
        frame = np.empty((H, W, 3), dtype=np.uint8)
        if p.stdout.readinto(frame) != frame.nbytes:
            return None
        return frame

    return p, read_frame
