"""
Remote photoplethysmography (rPPG) heart rate estimation from a webcam.

Method: track the mean green-channel intensity of a forehead ROI over time
(green responds most strongly to blood-volume changes under normal lighting),
detrend it, band-pass filter it to the plausible heart-rate range, then take
the dominant frequency via FFT.

IMPORTANT LIMITATIONS (be upfront about these with the pilot/stakeholders):
- Accuracy degrades a lot with movement, vibration, and changing/IR-only
  lighting - all of which are realistic in a cockpit.
- This is a *research-grade* estimate, not a clinical-grade one. For a real
  safety product you'd want a proper contact PPG sensor (e.g. in a headset
  or wristband) as the primary heart-rate source, with rPPG at most as a
  secondary/backup signal.
"""

import time
from collections import deque

import numpy as np
from scipy import signal

import config

# MediaPipe Face Mesh landmark indices roughly bounding the forehead.
FOREHEAD_IDX = [10, 338, 297, 332, 284, 251, 21, 54, 103, 67, 109]


def _forehead_roi(frame, landmarks, frame_w, frame_h):
    pts = np.array([
        (int(landmarks[i].x * frame_w), int(landmarks[i].y * frame_h)) for i in FOREHEAD_IDX
    ])
    x, y, w, h = _bbox(pts)
    x, y = max(x, 0), max(y, 0)
    w = max(w, 1)
    h = max(h, 1)
    roi = frame[y:y + h, x:x + w]
    return roi, (x, y, w, h)


def _bbox(pts):
    x_min, y_min = pts.min(axis=0)
    x_max, y_max = pts.max(axis=0)
    return int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)


class HeartRateEstimator:
    def __init__(self, fps_estimate=30.0):
        self.fps_estimate = fps_estimate
        self.timestamps = deque()
        self.green_values = deque()
        self.last_bpm = None
        self.last_update_time = 0.0
        self.baseline_bpm = None
        self.baseline_samples = deque()
        self.start_time = time.time()

    def update(self, frame, landmarks, frame_w, frame_h, now=None):
        now = now if now is not None else time.time()
        roi, bbox = _forehead_roi(frame, landmarks, frame_w, frame_h)
        if roi.size == 0:
            return self._result(bbox)

        mean_green = float(np.mean(roi[:, :, 1]))  # BGR -> index 1 is green
        self.timestamps.append(now)
        self.green_values.append(mean_green)

        # Keep only the last HR_BUFFER_SECONDS of samples.
        while self.timestamps and now - self.timestamps[0] > config.HR_BUFFER_SECONDS:
            self.timestamps.popleft()
            self.green_values.popleft()

        if now - self.last_update_time >= config.HR_UPDATE_EVERY_SEC and len(self.green_values) >= 30:
            bpm = self._estimate_bpm()
            if bpm is not None:
                self.last_bpm = bpm
                self._update_baseline(now, bpm)
            self.last_update_time = now

        return self._result(bbox)

    def _estimate_bpm(self):
        values = np.array(self.green_values, dtype=np.float64)
        times = np.array(self.timestamps, dtype=np.float64)

        duration = times[-1] - times[0]
        if duration <= 0:
            return None
        fs = len(values) / duration  # effective sample rate

        # Resample onto a uniform time grid (webcam frame timing is jittery).
        uniform_t = np.linspace(times[0], times[-1], len(values))
        values_uniform = np.interp(uniform_t, times, values)

        # Detrend + bandpass filter to plausible HR range.
        detrended = signal.detrend(values_uniform)
        nyq = fs / 2.0
        low = (config.HR_MIN_BPM / 60.0) / nyq
        high = (config.HR_MAX_BPM / 60.0) / nyq
        low = max(low, 1e-4)
        high = min(high, 0.999)
        if low >= high:
            return None
        try:
            b, a = signal.butter(3, [low, high], btype="band")
            filtered = signal.filtfilt(b, a, detrended)
        except ValueError:
            return None

        # FFT to find dominant frequency.
        windowed = filtered * np.hanning(len(filtered))
        freqs = np.fft.rfftfreq(len(windowed), d=1.0 / fs)
        power = np.abs(np.fft.rfft(windowed)) ** 2

        valid = (freqs >= config.HR_MIN_BPM / 60.0) & (freqs <= config.HR_MAX_BPM / 60.0)
        if not np.any(valid):
            return None

        peak_freq = freqs[valid][np.argmax(power[valid])]
        return peak_freq * 60.0

    def _update_baseline(self, now, bpm):
        if now - self.start_time <= config.HR_BASELINE_SECONDS:
            self.baseline_samples.append(bpm)
            self.baseline_bpm = float(np.mean(self.baseline_samples))

    def _result(self, bbox):
        drop_pct = None
        if self.baseline_bpm and self.last_bpm:
            drop_pct = (self.baseline_bpm - self.last_bpm) / self.baseline_bpm
        return {
            "bpm": self.last_bpm,
            "baseline_bpm": self.baseline_bpm,
            "drop_pct_vs_baseline": drop_pct,
            "roi_bbox": bbox,
        }
