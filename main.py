"""
Pilot fatigue monitor - prototype.

Usage:
    python main.py --source path/to/video.mp4 --output annotated.mp4
    python main.py --source 0                      # webcam, no file saved
    python main.py --source 0 --output out.mp4      # webcam, save annotated video

Press 'q' to quit an interactive (webcam) session early.

This reads a video (file or webcam), tracks the face with MediaPipe Face Mesh,
estimates blink rate / PERCLOS / microsleeps, estimates heart rate via rPPG,
and prints a periodic fatigue verdict to the terminal. If --output is given,
it also writes an annotated copy of the video with the stats overlaid.
"""
from playsound3 import playsound  # Add at the top with other imports
import argparse
import time
import threading
import os
import winsound

import cv2
import mediapipe as mp

import config
from blink_detector import BlinkDetector
from heart_rate_estimator import HeartRateEstimator
from fatigue_analyzer import FatigueAnalyzer


def parse_args():
    p = argparse.ArgumentParser(description="Pilot fatigue monitor prototype")
    p.add_argument("--source", default="0",
                    help="Path to a video file, or an integer webcam index (default: 0)")
    p.add_argument("--output", default=None,
                    help="Optional path to write an annotated output video")
    p.add_argument("--no-display", action="store_true",
                    help="Don't open a preview window (useful for headless/Pi runs)")
    return p.parse_args()


def resolve_source(source_str):
    try:
        return int(source_str)
    except ValueError:
        return source_str


def draw_overlay(frame, blink_info, hr_info, verdict):
    h, w = frame.shape[:2]
    color = {"NORMAL": (0, 200, 0), "WARNING": (0, 165, 255), "ALERT": (0, 0, 255)}[verdict["level"]]

    lines = [
        f"EAR: {blink_info['ear']:.3f}  Blinks/min: {blink_info['blink_rate_per_min']:.1f}",
        f"PERCLOS: {blink_info['perclos']:.0%}  Microsleeps(60s): {blink_info['recent_microsleeps']}",
        f"HR: {hr_info['bpm']:.0f} bpm" if hr_info['bpm'] else "HR: estimating...",
        f"STATUS: {verdict['level']}",
    ]
    y = 25
    for line in lines:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        y += 25

    if verdict["level"] != "NORMAL":
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 8)

    bbox = hr_info.get("roi_bbox")
    if bbox:
        x, y0, bw, bh = bbox
        cv2.rectangle(frame, (x, y0), (x + bw, y0 + bh), (255, 200, 0), 1)

    return frame


def main():
    args = parse_args()
    source = resolve_source(args.source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (frame_w, frame_h))

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=config.MIN_FACE_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
    )

    blink_detector = BlinkDetector()
    hr_estimator = HeartRateEstimator(fps_estimate=fps)
    fatigue_analyzer = FatigueAnalyzer()

    last_report_time = 0.0
    frame_count = 0
    t_start = time.time()

   # Alert beep tracking
    alert_active = False
    beep_interval = 1.0  # Beep every 1 second while in ALERT
    stop_beeping = False
    beep_thread = None

    beep_file = "beep_sound.wav"

    print(f"[info] source={source} fps~{fps:.1f} size={frame_w}x{frame_h} output={args.output}")

    def beep_loop():
        """Background thread function to play beeps repeatedly"""
        while not stop_beeping:
            try:
                # Play beep on Windows
                winsound.Beep(1000, 300)  # 1000Hz for 300ms
            except:
                pass
            time.sleep(beep_interval)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_count += 1
            now = time.time()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                blink_info = blink_detector.update(landmarks, frame_w, frame_h, now=now)
                hr_info = hr_estimator.update(frame, landmarks, frame_w, frame_h, now=now)
                verdict = fatigue_analyzer.evaluate(blink_info, hr_info)

                # --- ALERT BEEPING LOGIC ---
                if verdict["level"] == "ALERT":
                    if not alert_active:
                        # Just entered ALERT state - start beeping
                        alert_active = True
                        stop_beeping = False
                        print("🚨 ALERT! Starting audible warning...")
                        # Start beep thread
                        beep_thread = threading.Thread(target=beep_loop, daemon=True)
                        beep_thread.start()
                else:
                    if alert_active:
                        # ALERT has ended - stop beeping
                        alert_active = False
                        stop_beeping = True
                        if beep_thread and beep_thread.is_alive():
                            beep_thread.join(timeout=0.5)
                        print("✅ Alert ended - beeping stopped")

                if args.output or not args.no_display:
                    frame = draw_overlay(frame, blink_info, hr_info, verdict)

                if now - last_report_time >= config.REPORT_INTERVAL_SEC:
                    bpm_str = f"{hr_info['bpm']:.0f}bpm" if hr_info["bpm"] else "hr:--"
                    alert_status = "🔴 ALERT" if verdict["level"] == "ALERT" else verdict['level']
                    print(f"[t={now - t_start:6.1f}s] {alert_status:7s} | "
                          f"PERCLOS={blink_info['perclos']:.0%} "
                          f"blinks/min={blink_info['blink_rate_per_min']:.1f} "
                          f"{bpm_str} | {'; '.join(verdict['reasons'])}")
                    last_report_time = now
            else:
                cv2.putText(frame, "No face detected", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
            if writer:
                writer.write(frame)
            if not args.no_display:
                cv2.imshow("Pilot Fatigue Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        # Clean up beep thread
        stop_beeping = True
        if beep_thread and beep_thread.is_alive():
            beep_thread.join(timeout=1.0)

        cap.release()
        if writer:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        face_mesh.close()

    print("\n[summary]")
    print(f"  Frames processed : {frame_count}")
    print(f"  Total blinks     : {blink_detector.total_blinks}")
    print(f"  Final verdict    : {fatigue_analyzer.last_verdict}")
    print(f"  Reasons          : {'; '.join(fatigue_analyzer.last_reasons)}")
    if args.output:
        print(f"  Annotated video  : {args.output}")


if __name__ == "__main__":
    main()
