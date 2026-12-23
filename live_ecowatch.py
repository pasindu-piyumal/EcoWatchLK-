"""
EcoWatch LK - Live detection using the Camo virtual camera.
Save beside dual_detection.py and run: python live_ecowatch.py
Press Q or ESC in the video window to stop.
"""

import time
import cv2
from dual_detection import load_models, process_frame

CAMERA_INDEX = 0
CAMERA_BACKEND = cv2.CAP_MSMF
REQUESTED_WIDTH = 1280
REQUESTED_HEIGHT = 720
LOG_EVERY_N_FRAMES = 30

def main():
    print("Loading EcoWatch LK detection models...")
    vehicle_model, smoke_model, device = load_models()

    print(f"Opening Camo camera at index {CAMERA_INDEX}...")
    camera = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
    if not camera.isOpened():
        raise RuntimeError(
            "Could not open Camo camera. Keep Camo Studio open and verify its live preview."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ok, frame = camera.read()
    if not ok or frame is None:
        camera.release()
        raise RuntimeError(
            "Camo opened but no frame arrived. Check the Camo preview and reconnect the camera."
        )

    print("Live detection started. Press Q or ESC to stop.")
    frame_count = 0
    previous_time = time.perf_counter()
    displayed_fps = 0.0

    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                print("Warning: camera frame unavailable.")
                if cv2.waitKey(10) & 0xFF in (ord("q"), 27):
                    break
                continue

            annotated, summary = process_frame(
                frame, vehicle_model, smoke_model, device
            )
            frame_count += 1

            now = time.perf_counter()
            elapsed = now - previous_time
            if elapsed > 0:
                instant_fps = 1.0 / elapsed
                displayed_fps = (
                    instant_fps if displayed_fps == 0
                    else 0.85 * displayed_fps + 0.15 * instant_fps
                )
            previous_time = now

            cv2.putText(
                annotated, f"FPS: {displayed_fps:.1f}",
                (12, annotated.shape[0] - 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (255, 255, 0), 2, cv2.LINE_AA
            )
            cv2.imshow("EcoWatch LK - Live Camo Detection", annotated)

            if frame_count % LOG_EVERY_N_FRAMES == 0:
                print(
                    f"Frames: {frame_count} | Vehicles: {summary['vehicles']} | "
                    f"Smoke: {summary['smoke']} | "
                    f"Associated smoke: {summary['associated_smoke']} | "
                    f"Unassociated smoke: {summary['unassociated_smoke']}"
                )

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    except KeyboardInterrupt:
        print("\nStopping live detection...")
    finally:
        camera.release()
        cv2.destroyAllWindows()
        print("Camo camera released. EcoWatch LK stopped.")

if __name__ == "__main__":
    main()