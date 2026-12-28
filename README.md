# Track Overlay Analytics

Track Overlay Analytics renders synchronized vehicle telemetry onto track-day video. It combines source video, matching vehicle telemetry, and a RaceChrono session export to produce a video with driving data, lap information, virtual splits, and a GPS minimap.

This repository includes two named 100-second 4K sample sessions so rendering and session-isolation work can be developed entirely from local data. `GX010055` and `GX010056` intentionally contain the same source media and telemetry under different session names; this makes it possible to compare a session rendered alone with the same session rendered after another one.

## Overlay features

- Speed, RPM, gear, ignition timing, and knock data
- Fuel pressure and level
- Tire pressure and temperature visualization
- Lateral and longitudinal G-force
- Current, previous, and session-best lap timing
- Configurable running virtual splits
- GPS track map with a timestamped position marker and an explicit warning for unavailable fixes
- 1080p exports with synchronized audio, plus 720p and original-size options
- NVIDIA NVENC encoding with a `libx264` fallback

## Requirements

- Python 3.12 or newer (the pinned NumPy version requires 3.12+)
- FFmpeg and `ffprobe` available on `PATH`
- The Python packages pinned in `requirements.txt`

Create a virtual environment and install the Python dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Install FFmpeg separately and verify both executables before rendering.

```bash
ffmpeg -version
ffprobe -version
```

## Included sample data

| File | Purpose |
| --- | --- |
| `GX010055.mp4` | First source track video |
| `GX010055.csv` | First vehicle telemetry log |
| `GX010056.mp4` | Second named source-video fixture |
| `GX010056.csv` | Second named telemetry fixture |
| `session_20251220_093244_grange_v3.csv` | RaceChrono GPS and lap-session export shared by the fixtures |
| `dataMarks.txt` | Per-session trim and synchronization anchors |
| `newMain.py` | Executable render pipeline and virtual-split logic |
| `track_overlay/` | Shared configuration, parsing, math, media, telemetry, and drawing modules |

The media files are large because they retain the 3840x2160 source resolution and audio needed to exercise the real decode, overlay, and encode pipeline.

## Current baseline behavior

The `NUMS` configuration contains both sample names, but the current implementation assigns `NUM = NUMS[0]` and renders only the first session. This repository is therefore a reproducible baseline for adding correct multi-session processing and isolating mutable rendering state between sessions.

Run the current baseline from the repository root because its input paths are relative to the working directory:

```bash
python newMain.py
```

It writes `GX010055Final.mp4`. Rendered `*Final.mp4` files and FFmpeg error logs are ignored by Git.

Before starting a render, the program tests the requested NVENC encoder with one frame at the output resolution. If it is unavailable, FFmpeg uses libx264. When the FFmpeg build supports the `addroi` filter, the compressed software encode gives the lap and G-force digits a larger share of the existing bitrate to keep them legible.

### Export size

| Command | Output for a 4K GoPro recording |
| --- | --- |
| `python newMain.py` | 1920×1080 by default |
| `python newMain.py --height 720` | 1280×720 for faster reviews |
| `python newMain.py --height 1080` | 1920×1080 for full HD |
| `python newMain.py --height source` | Original dimensions |

To change the default, set `OUTPUT_HEIGHT` to `720`, `1080` or `None` in [settings.py](track_overlay/settings.py). FFmpeg scales the camera frame before compositing, preserving its aspect ratio and frame rate. Dimensions are rounded to even values for the encoder. Smaller recordings are never enlarged. The gauges, timing panel, tires and minimap adapt to the available width and height. `UI_SCALE` still controls their size relative to the default layout.

The default compression profile targets 7 Mbit/s H.264 video and 128 kbit/s AAC audio. The CPU fallback uses the `veryfast` preset. Set `COMPRESS_OUTPUT = False` to use the alternative quality-oriented encoder configuration at the selected size.

## Session configuration

Each session name expects a video and main telemetry CSV with the same base name, such as `GX010055.mp4` and `GX010055.csv`. Each non-comment row in `dataMarks.txt` uses this pipe-delimited format:

```text
base_name|trim_start|trim_end|video_sync_anchor|log_sync_anchor|fine_tune_ms
```

The included rows are:

```text
GX010055|0:00|1:40|0:20.400|4:04.560|900
GX010056|0:00|1:40|0:20.400|4:04.560|900
```

Keep synchronization anchors tied to a clearly identifiable event visible in the video and present in the telemetry log. The shared RaceChrono filename and the rendering, minimap, virtual-split, temperature, compression, and UI-scale options are configured in `track_overlay/settings.py`.

## Reading the GPS map

The white line follows a complete lap from the matched video window when available. Low-speed corners stay on the course. For a partial route the renderer draws the measured sections without joining gaps. The red dot follows the interpolated phone coordinates, including pit entry, reversals and stops. The display fits both the course and the vehicle path in the same viewport.

When the receiver loses coverage or the car is moving while the phone position stays fixed, **GPS UNAVAILABLE** replaces the dot. The bundled drive has one such interval at about 1.07–11.85 seconds. The marker resumes with reliable position data. The phone log limits the accuracy of the path between fixes.

## Code structure

`newMain.py` remains the executable entry point and intentionally retains the render loop, virtual-split state and FFmpeg encoder lifecycle. The supporting `track_overlay` package separates the reusable concerns that feed that loop:

| Module | Responsibility |
| --- | --- |
| `settings.py` | User-editable session, encoding, minimap, split, and UI configuration |
| `data_marks.py` | Parsing `dataMarks.txt` trim and synchronization records |
| `timecode.py` | Time parsing and display formatting |
| `telemetry.py` | Channel selection, numeric scaling, and unit conversion |
| `drawing.py` | Text caching, compositing primitives, gauges, and dashboard layout |
| `tires.py` | Tire temperature/pressure conversion and drawing |
| `video_io.py` | `ffprobe` metadata, an encoder probe and raw FFmpeg frame decoding |
| `racechrono.py` | RaceChrono GPS, speed, lap, and acceleration loading |
| `math_utils.py` | FFT synchronization and split projection math |
| `minimap.py` | GPS validity, viewport, track outline and position marker |

The current baseline still renders only `NUMS[0]`. Moving mutable render state behind a per-session execution boundary and processing the complete `NUMS` list remain future work.

## Regression tests

Run both commands from the repository root on Linux. The second command renders the bundled sample in a temporary directory, checks the encoded video and audio, and saves the output in a fresh report directory.

```bash
python -m unittest discover -s tests -v
python -m tests.check_render --render --save-video --report ../audit/fresh
```

The [test guide](tests/README.md) covers offline Docker runs, the source GPS warning, measurement tolerances and a test that injects faults into a copy of a passing MP4.

## Short test renders

Before a full render, set `TEST_RENDER_FIRST_10S = True` and reduce `TEST_DURATION_S` in `track_overlay/settings.py`. This limits output duration while exercising the same decoding, overlay, audio, and encoding pipeline. Generated media should not be committed.

## License

This project is available under the [MIT License](LICENSE).
