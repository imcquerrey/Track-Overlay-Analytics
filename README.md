# Track Overlay Analytics

Track Overlay Analytics matches GoPro footage to Haltech and RaceChrono logs, then renders the driving data, lap times and GPS map over the original video with audio. Drop unordered files into a folder and run the [automatic workflow](#match-a-track-day). You can also [set the timing manually](#manual-render).

The two bundled sample names, `GX010055` and `GX010056`, contain byte-identical copies of one 100-second 4K drive and its ECU log. Automatic mode recognizes them as one recording.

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

## Match a track day

Use a folder containing the original recordings. Subfolders are fine. You do not need matching names, a known circuit, an event timestamp or a `dataMarks.txt` file. The program runs locally and leaves the inputs in place. Use a new or empty output folder each time.

```bash
python newMain.py --auto "/path/to/track day" -o "../results"
```

You can also list several files or directories in any order. For a faster 720p export, run

```bash
python newMain.py --auto ./camera ./phone ./ecu --height 720 -o ../results-720
```

To try the bundled sample or check the matches before encoding, run

```bash
python newMain.py --auto GX010055.mp4 GX010056.csv session_20251220_093244_grange_v3.csv --match-only -o ../sample
python newMain.py --alignment ../sample/001-GX010055/match.json --height 720
```

### What you get

Each accepted video gets a numbered subfolder with `overlay.mp4`, `haltech.csv`, `racechrono.csv` and `match.json`. The two CSVs preserve the original headers, units, timestamps, sensor columns and blank cells. Each contains the source samples from the first instant of the video up to, but excluding, its end. No outside rows or invented boundary samples are added. A longer log can serve several clips. Keep the original files for rendering so the program can interpolate at the edges and identify complete laps.

`--match-only` skips video encoding. Render one result later with `--alignment` as shown above. A saved match records absolute paths, sizes and modification times. If you edit, move or replace an input, match again. Existing overlays are protected against overwrite. Review local paths and GPS data before sharing the files.

The top-level `report.json` lists each distinct clip, candidate scores, skipped CSVs and byte-identical aliases. If the evidence is weak or two logs fit equally well, the clip is marked `review` and gets no guessed output. Other clips still run. A render failure is recorded as `error` with a per-clip log. Exit status 0 means every clip matched or rendered, 2 means review or invalid arguments, and 1 means a clip encountered a processing error.

### Recording requirements and limits

- Use continuous, normal-speed MP4s with at least ten seconds of changing engine sound, RPM and speed. The matcher compares changing engine harmonics with RPM across four sections of each clip. Muted audio, constant revs, very short clips and dubbed sound may prevent matching.
- Use raw Haltech NSP CSV exports like the supplied file. They need a log clock, RPM and Vehicle Speed in tenths of km/h. Throttle Position uses tenths of a percent. Export one continuous recording per file.
- Use RaceChrono v3 CSVs with Unix timestamps, latitude, longitude and GPS speed in m/s. Lap numbers and acceleration channels supply the corresponding instruments. The program compares wheel speed and changes in speed across the phone recording. It also checks the surrounding drive when both loggers span it.
- The matcher estimates one offset per clock. Scores measure signal agreement, not probabilities. Gaps, repeated laps, clock drift and partial coverage can leave a clip unresolved. Check the reported candidates before relying on a match. The ECU supplies throttle position. Audio cannot establish the exact pedal percentage.

## Manual render

Run this from the repository root to use the first configured sample and its manual marks.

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

### Manual session configuration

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

When the receiver loses coverage or the car is moving while the phone position stays fixed, **GPS UNAVAILABLE** replaces the dot. The marker resumes with reliable position data. On the supplied drive the matched phone trace shows the car leaving the pits. The phone log limits the accuracy of the path between fixes. The G-meter's outer ring represents 3 g. The numbers give the measured values even when the dot reaches the ring.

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
| `match.py` | Folder discovery, candidate selection, export and rendering |
| `recordings.py` | CSV detection, sensor samples and original-row extraction |
| `engine_audio.py` | Match engine harmonics to RPM |
| `speed_alignment.py` | Match speed and acceleration against the phone clock |
| `math_utils.py` | Split projection math |
| `minimap.py` | GPS validity, viewport, track outline and position marker |

## Regression tests

Run both commands from the repository root on Linux. The second command renders the bundled sample in a temporary directory, checks the encoded video and audio, and saves the output in a fresh report directory.

```bash
python -m unittest discover -s tests -v
python -m tests.check_render --render --save-video --report ../audit/fresh
```

The [test guide](tests/README.md) covers offline Docker runs, automatic and manual exports, measurement tolerances and a test that injects faults into a copy of a passing MP4.

## Short test renders

Before a full render, set `TEST_RENDER_FIRST_10S = True` and reduce `TEST_DURATION_S` in `track_overlay/settings.py`. This limits output duration while exercising the same decoding, overlay, audio, and encoding pipeline. Generated media should not be committed.

## License

This project is available under the [MIT License](LICENSE).
