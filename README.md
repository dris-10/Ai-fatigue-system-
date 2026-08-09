# Pilot Fatigue Monitor (Prototype)

A VS Code-runnable prototype that watches a face (from a video file or webcam),
tracks **blink rate / PERCLOS / microsleeps** and estimates **heart rate via rPPG**,
and produces a rules-based fatigue verdict (`NORMAL` / `WARNING` / `ALERT`).

This is step 1 of your project (desktop prototype). Step 2 (porting to a
Raspberry Pi with a real camera module) is covered at the bottom.

## How it works

| Signal | Method |
|---|---|
| Blinks / eye closure | MediaPipe Face Mesh landmarks -> Eye Aspect Ratio (EAR) |
| PERCLOS (% time eyes closed) | Rolling window over EAR-below-threshold frames |
| Microsleeps | Continuous eye closure > 0.5s |
| Heart rate | Forehead ROI green-channel signal -> bandpass filter -> FFT peak (rPPG) |
| Fatigue verdict | Transparent rules engine combining all of the above (see `fatigue_analyzer.py`) |

PERCLOS is weighted most heavily because it's the metric most consistently
tied to drowsiness in the research literature. Blink rate and heart-rate drop
are used as supporting signals, not primary ones, because they're noisier and
vary a lot between individuals.

## Setup (in VS Code)

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Run on a saved video file, write an annotated copy:
python main.py --source path/to/pilot_video.mp4 --output annotated_output.mp4

# Run live from a webcam (index 0), just watch it in a window:
python main.py --source 0

# Headless (e.g. testing on a machine with no display):
python main.py --source path/to/pilot_video.mp4 --output annotated_output.mp4 --no-display
```

Press `q` to quit an interactive session early. A status line prints to the
terminal every 5 seconds, and a full summary prints when the video ends.

## Calibration (do this before trusting any output)

`config.py` has an `EAR_THRESHOLD` (default `0.21`). This varies a bit by
person, camera angle, and eyelid shape. Before relying on this for anything:

1. Run on a short clip of the actual pilot with eyes clearly open, note the `EAR` overlay value.
2. Run on a clip with eyes closed, note that `EAR` value.
3. Set `EAR_THRESHOLD` roughly halfway between the two.

## Known limitations - please read before treating this as more than a prototype

- **rPPG heart rate is the least reliable part of this.** It's sensitive to
  motion, vibration, and lighting changes — all common in a cockpit. Treat
  the HR number as a rough trend indicator, not a vital-sign-grade reading.
- Face Mesh needs a reasonably well-lit, mostly-forward-facing view. Sunglasses,
  oxygen masks, or extreme head angles will break landmark detection.
- The fatigue thresholds in `config.py` are reasonable literature-informed
  defaults, not clinically validated for a pilot population. Treat this as a
  research prototype, not a certified safety device.
- For an actual cockpit deployment, you'd want: an IR-capable camera (cockpits
  have poor/variable lighting), a dedicated contact-based HR sensor (pulse
  oximeter/wristband) as the primary HR source rather than rPPG, and a proper
  validation study before it's trusted to warn a real pilot.

## Porting to Raspberry Pi (step 2)

- Swap `cv2.VideoCapture(0)` for the Pi Camera. Easiest path: install
  `picamera2` and either (a) have it write frames to a `cv2`-compatible
  array, or (b) use `libcamera`'s V4L2 compatibility layer so `cv2.VideoCapture`
  keeps working unmodified.
- MediaPipe Face Mesh runs on a Pi 4/5 but expect lower FPS than a laptop —
  consider processing every 2nd or 3rd frame if it can't keep up in real time.
- For the "warns accordingly" part: swap the `print()` calls in `main.py` for
  whatever output you want on the Pi — a piezo buzzer/GPIO LED, an audio
  alert via a speaker, or a message to a cockpit display, depending on your
  hardware.
- Consider running the annotated-video writer off (`--no-display`, no
  `--output`) in production to save CPU/SD-card writes — the Pi should just
  be computing the verdict and firing the alert, not recording video, unless
  you specifically want that for logging/review.

## Files

- `main.py` — entry point, video I/O, overlay drawing, terminal reporting
- `blink_detector.py` — EAR/blink/PERCLOS/microsleep logic
- `heart_rate_estimator.py` — rPPG heart rate estimation
- `fatigue_analyzer.py` — combines signals into a verdict
- `config.py` — all tunable thresholds in one place
