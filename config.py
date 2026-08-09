"""
Tunable constants for the pilot fatigue monitor.

These are reasonable starting points based on published drowsiness-detection
literature (EAR/PERCLOS thresholds are the ones commonly used in driver/pilot
monitoring research). You WILL want to recalibrate EAR_THRESHOLD per-person
and per-camera during a short "eyes open / eyes closed" calibration step
before relying on this for anything real.
"""

# ---- Blink / eye-closure detection ----
EAR_THRESHOLD = 0.21          # Below this = eye considered "closed"
EAR_CONSEC_FRAMES = 2         # Frames below threshold before counting a blink
MICROSLEEP_SECONDS = 0.5      # Continuous eye-closure longer than this = microsleep event

# Rolling windows for rate-based metrics
BLINK_RATE_WINDOW_SEC = 60    # Window for blinks-per-minute
PERCLOS_WINDOW_SEC = 60       # Window for percentage-eye-closure

# ---- Heart rate (rPPG) estimation ----
HR_BUFFER_SECONDS = 15        # Sliding window of frames used per HR estimate
HR_MIN_BPM = 42
HR_MAX_BPM = 180
HR_UPDATE_EVERY_SEC = 5       # Recompute HR this often

# ---- Fatigue scoring thresholds ----
PERCLOS_WARNING = 0.12        # 12% of time eyes closed -> warning
PERCLOS_ALERT = 0.20          # 20% -> alert
BLINK_RATE_HIGH = 25          # blinks/min above this is a fatigue indicator
BLINK_RATE_LOW = 6            # blinks/min below this (staring) is also a fatigue indicator
HR_BASELINE_SECONDS = 30      # first N seconds of stable HR used as this person's baseline
HR_DROP_WARNING_PCT = 0.08    # sustained HR drop vs baseline

# ---- Misc ----
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
REPORT_INTERVAL_SEC = 5        # how often to print a status line to the terminal
