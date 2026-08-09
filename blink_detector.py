"""
Blink and eye-closure (PERCLOS) detection using MediaPipe Face Mesh landmarks.

Eye Aspect Ratio (EAR) is the standard metric here (Soukupova & Cech, 2016):
    EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)
EAR stays roughly constant while the eye is open and drops sharply when it
closes, which makes it a cheap and fairly robust blink signal.

PERCLOS (percentage of eyelid closure over time) is the metric most consistently
correlated with drowsiness in the fatigue-detection literature (more so than
raw blink rate, which can go up OR down with fatigue depending on the person
and stage of fatigue).
"""

import time
from collections import deque

import numpy as np

import config

# MediaPipe Face Mesh landmark indices for the six EAR points per eye.
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def _eye_aspect_ratio(landmarks, eye_indices, frame_w, frame_h):
    pts = np.array([
        (landmarks[i].x * frame_w, landmarks[i].y * frame_h) for i in eye_indices
    ])
    p1, p2, p3, p4, p5, p6 = pts
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


class BlinkDetector:
    def __init__(self):
        self.consec_closed_frames = 0
        self.blink_timestamps = deque()          # timestamps of completed blinks
        self.closure_state_log = deque()         # (timestamp, is_closed) for PERCLOS
        self.eye_closed_since = None              # timestamp when current closure started
        self.microsleep_events = deque()          # timestamps of microsleep events
        self.last_ear = None
        self.total_blinks = 0

    def update(self, landmarks, frame_w, frame_h, now=None):
        """Feed one frame's worth of landmarks. Returns dict of current readings."""
        now = now if now is not None else time.time()

        left_ear = _eye_aspect_ratio(landmarks, LEFT_EYE, frame_w, frame_h)
        right_ear = _eye_aspect_ratio(landmarks, RIGHT_EYE, frame_w, frame_h)
        ear = (left_ear + right_ear) / 2.0
        self.last_ear = ear

        is_closed = ear < config.EAR_THRESHOLD
        self.closure_state_log.append((now, is_closed))

        if is_closed:
            self.consec_closed_frames += 1
            if self.eye_closed_since is None:
                self.eye_closed_since = now
        else:
            if self.consec_closed_frames >= config.EAR_CONSEC_FRAMES:
                # A blink (or longer closure) just ended.
                self.total_blinks += 1
                self.blink_timestamps.append(now)
                if self.eye_closed_since is not None:
                    duration = now - self.eye_closed_since
                    if duration >= config.MICROSLEEP_SECONDS:
                        self.microsleep_events.append((now, duration))
            self.consec_closed_frames = 0
            self.eye_closed_since = None

        self._prune(now)

        return {
            "ear": ear,
            "is_closed": is_closed,
            "blink_rate_per_min": self.blink_rate(now),
            "perclos": self.perclos(now),
            "total_blinks": self.total_blinks,
            "recent_microsleeps": len(self.microsleep_events),
            "currently_in_microsleep": (
                self.eye_closed_since is not None
                and (now - self.eye_closed_since) >= config.MICROSLEEP_SECONDS
            ),
        }

    def _prune(self, now):
        while self.blink_timestamps and now - self.blink_timestamps[0] > config.BLINK_RATE_WINDOW_SEC:
            self.blink_timestamps.popleft()
        while self.closure_state_log and now - self.closure_state_log[0][0] > config.PERCLOS_WINDOW_SEC:
            self.closure_state_log.popleft()
        while self.microsleep_events and now - self.microsleep_events[0][0] > config.PERCLOS_WINDOW_SEC:
            self.microsleep_events.popleft()

    def blink_rate(self, now):
        if not self.blink_timestamps:
            return 0.0
        window = min(config.BLINK_RATE_WINDOW_SEC, max(now - self.blink_timestamps[0], 1.0))
        return len(self.blink_timestamps) * (60.0 / window)

    def perclos(self, now):
        if not self.closure_state_log:
            return 0.0
        closed_count = sum(1 for _, closed in self.closure_state_log if closed)
        return closed_count / len(self.closure_state_log)
