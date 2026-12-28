# Track overlay video tests

This suite checks what a viewer sees and hears in the **finished MP4**. It covers the 100-second Grange fixture at 1920×1080 by default, 1280×720 for quick reviews and 3840×2160 for older full-size renders. The current sample should pass without GPS warnings, including the pit exit.

## Run the tests

Run the following commands from the repository root. Use Python 3.12 with the pinned packages in `requirements.txt`, FFmpeg and FFprobe. The offline container below supplies these dependencies.

```bash
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m tests.check_render --render --save-video --report ../audit/fresh
```

The first command after the export checks the sensors, map rendering on simulated drives, public input APIs, real audio, detection methods and deliberately faulty examples. The second command checks all 2,997 decoded output frames and the audio. **Use both** when evaluating the renderer. Quick tests alone cannot certify an output file.

The render check runs `newMain.py` in a temporary working directory. It needs a Linux filesystem with symlinks. It leaves any existing MP4 in the repository untouched. To check an existing file, use

```bash
python -m tests.check_render --video GX010055Final.mp4 --report ../audit/existing
```

To check automatic matching on the bundled recording, run

```bash
python newMain.py --auto GX010055.mp4 GX010056.csv session_20251220_093244_grange_v3.csv --height 720 -o ../automatic
python -m tests.check_render --video ../automatic/001-GX010055/overlay.mp4 --auto --height 720 --report ../audit/automatic
```

Keep `match.json` next to this MP4. The check first compares both selected clocks against the calibrated drive and validates the duration. It then uses the reported phase to predict each gauge from the original files. Offset errors in rendering still fail. The audio tests independently check RPM and throttle timing against the soundtrack.

Use `--render --height 720` for the smaller dashboard. The default render check requires 1080p. For an existing video, the audit detects the layout from its dimensions unless you specify `--height`.

HD checks sample the unobstructed road left of center in both videos. The full-size profile uses the original central crop. Map pixel measurements are normalized to a 360×360 reference square so the same motion limits apply to each size.

By default the renderer probes NVENC with a real frame and falls back to libx264. With `--render --cpu`, a [test wrapper](cpu/ffmpeg) also allows GPU hosts to exercise the software path. It declines the hardware probe and forwards the actual render to FFmpeg.

### How to read the result

| Exit | Meaning |
| --- | --- |
| 0 | All required checks passed. Read the warnings for unverified source intervals. |
| 1 | One or more quality checks failed. |
| 2 | The audit could not finish, for example because of an incomplete file, missing audio, unknown inputs or an encoder failure. |

Each audit creates `report.txt`, `report.json` and, when frames can be decoded, `frames.csv`. Time is in seconds from the first output frame. JSON intervals include the first affected time and exclude the end. An exact repeated-pixel event instead lists its first and last displayed frame. In the frame table a 1 in a named check means that frame was flagged. An empty measurement means unavailable. A missing reading cannot be silently replaced with the expected CSV value.

Use separate output folders for different runs. The main audit invalidates any old JSON verdict before starting, and refuses to overwrite a saved render. Read the JSON `completed` and `passed` fields together.

### Offline Docker

Prepare the dependency image once on Linux with internet access. This step installs system and Python packages. It excludes the application, tests and media from its build context. Repeat it if the pinned requirements change.

```bash
docker build -f tests/Dockerfile -t track-overlay-deps:local .
```

The application build and all checks below can now run disconnected. Use the same Docker engine with the dependency image available locally. The offline image copies the source, tests and bundled inputs without Git history, rendered output or host paths. Only the report directory is mounted writable. FFmpeg uses a temporary working directory.

```bash
docker build --pull=false --network none --no-cache \
    -f tests/Dockerfile.offline -t track-overlay-audit:local .
mkdir -p ../audit
run_overlay_audit() {
    docker run --rm --network none --cpus 10 --memory 8g \
      --user "$(id -u):$(id -g)" \
      --mount type=bind,src="$(realpath ../audit)",dst=/evidence \
      track-overlay-audit:local "$@"
}
run_overlay_audit
run_overlay_audit python -m tests.check_render --render --save-video --report /evidence/fresh
```

Allow several minutes for a CPU render. Rebuild the offline image after editing the source or tests. The documented limits were tested on Linux x86-64.

## Positive and negative controls

Use the actual output saved above as the positive control.

```bash
python -m tests.negative_control --video ../audit/fresh/GX010055Final.mp4 --report ../audit/injection
```

For Docker, prefix the command with `run_overlay_audit` and replace `../audit/` with `/evidence/`. For local NVIDIA acceleration add `--nvenc`.

The negative control first requires the clean video to pass. It then makes a temporary, intentionally damaged MP4, audits it and verifies each alarm **where the damage occurred**. Its exit code is zero only when all expected detections fire. The nested `broken/report.json` should fail. The verdict for the experiment is `detections.json`.

| Video time | Injected problem |
| --- | --- |
| 32.00–32.50 s | Erase part of the white circuit |
| 45.00–45.50 s | Remove the speed decimal point |
| 50.00–50.65 s | Freeze the road view |
| 60.00–60.65 s | Hold the lap timer |
| 73.00–73.60 s | Mute the engine under full load |
| 76.02–76.95 s | Show an earlier full-throttle dashboard over an audible lift and braking |
| 78.02–79.09 s | Pin the map marker and freeze the G-force display in a corner |
| 86.00–86.50 s | Hold second gear while the car shifts into third |

## What the checks establish

- **Timing and media.** FFprobe checks stream counts, cadence, presentation timestamps and duration. The road view is compared with the original and nearby frames up to 12 frames either side. This detects skips, repeats and offsets even when a road is visually similar for a short stretch.
- **Telemetry.** The suite parses the Haltech export separately and reads the digits from encoded pixels. The compatibility reference fills blank channel rows linearly by row, then interpolates values at each frame time. Interpolating only the nonempty timestamps can give different values. It checks RPM, mph, throttle, gear, the tachometer and both vertical bars on each frame. Digital tolerances follow display rounding, within 0.5 rpm, 0.05 mph, 0.5 percentage points and exact gear. The bar tolerances allow 50 rpm and 0.65 percentage points for rasterization. Brake pressure uses the fixture's display scale with 40% headroom over its 99.7th percentile.
- **Phone.** Lap resets in the manually anchored drive occur around 20.280 and 87.113 s. The clock must agree to the nearest millisecond. The lateral, longitudinal and combined readings must agree within 0.005 g. Missing lateral data in the first 54 frames of the manual export also makes the magnitude unavailable. The white ball must track measured axes within 0.08 g.
- **Map.** A single north-up scale and translation are fitted to the white circuit using GPS lap 1. The red marker cannot influence that fit. The tests check one visible dot, a complete course, projected bounds, distance from the registered phone position, direction, jumps and sustained timing error. The position allowance is 8 m, about twice the reported phone accuracy. A persistent lead or lag over 140 ms must also exceed 1.4 pixels along the local direction of travel.
- **Motion.** At this scale a dot can stay on one pixel for several frames. The freeze detector needs at least four frame intervals, at least 2.5 m of GPS travel and at least 2.5 projected pixels of movement while the observed marker stays within 1.55 pixels. A real halt is checked against both logs. Spin and reversal tests follow the measured direction, with no corner-specific exemption.
- **Audio.** The soundtrack must preserve the original timing and level in 100 ms blocks. The engine spectrum must follow visible RPM within 120 ms in each quarter. Four sharp lifts require at least a 5 dB loss of engine tone within 120 ms of the displayed transition. Five sustained runs at ≥95% throttle are compared with coasting at similar RPM. The high-to-low engine tone ratio must separate by at least 3 dB on each run. Wind, gears and microphone gain limit audio interpretation. The ECU supplies the exact percentage.

### Calibration and coverage

The manual cut has 2,997 frames at 30000/1001 fps. The first frame corresponds to 223.260 s in the ECU log and 1766252300.670104 in RaceChrono Unix time. The untrimmed automatic export has 2,998 frames. Its ECU start must be within 120 ms of the manual anchor and its phone offset relative to the ECU must agree within 250 ms. SHA-256 checks pin the source files. The phone reports a 1 Hz GPS device update rate. The 20 Hz RaceChrono export interpolates those fixes. The timing threshold checks the marker against that exported path. It cannot establish subsecond physical position accuracy.

The earlier matcher selected a later stint in the same phone file. The correct GPS path covers about 32 m in the first ten seconds, consistent with the wheel-speed estimate of about 30 m. The older window covers about 5 cm. Use `--legacy` with `--video` only for archived manual renders from before this correction. That profile retains the former 1.8 g ring, lap 35 and an expected GPS warning from 1.068 to 11.845 s. Separate tests cover lost fixes, missing receiver rows, duplicate timestamps and a first lap that follows blank lap numbers.

`GX010056` duplicates `GX010055` byte for byte, including the ECU log. Use `--session GX010056` with an existing video to check the alias. Additional tests synthesize independent driving signals, different coordinates, overlapping inputs, two clips sharing a log, conflicting exports, sparse channels and a slow session with similarly named control channels. These tests cannot demonstrate a second real track or a real spin-out. For a new drive, record independent anchors, expected coverage, actual layout and engine characteristics before adapting the fixture-specific checks.
