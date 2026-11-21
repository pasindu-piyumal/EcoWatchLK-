"""
EcoWatch LK - Dual YOLO Detection
Vehicle detector: pretrained YOLO11n COCO model
Smoke detector: custom EcoWatch YOLO11s model

Run from the project root:
    python dual_detection.py --source "test_video\\test_video.mp4" --show
    python dual_detection.py --source "path\\to\\image.jpg" --show
    python dual_detection.py --source 0 --show

Press Q to stop video/webcam display.
"""

from pathlib import Path
import argparse
import cv2
import torch
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
VEHICLE_MODEL_PATH = (
    BASE_DIR / "pretrained_vehicle_detection_models" / "yolo11s.pt"
)
SMOKE_MODEL_PATH = (
    BASE_DIR / "runs" / "ecowatch" / "model_comparison"
    / "YOLO11s" / "weights" / "best.pt"
)
OUTPUT_DIR = BASE_DIR / "outputs"

# COCO IDs: car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASS_IDS = [2, 3, 5, 7]
SMOKE_CLASS_ID = 0

SMOKE_CONF = 0.12
VEHICLE_CONF = 0.10
IMAGE_SIZE = 960

# Spatial association heuristic (tune after reviewing results).
HORIZONTAL_EXPANSION = 1.20
ABOVE_VEHICLE_MARGIN = 0.50
BELOW_VEHICLE_MARGIN = 0.50

def load_models():
    if not SMOKE_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"EcoWatch smoke model was not found:\n{SMOKE_MODEL_PATH}"
        )

    device = 0 if torch.cuda.is_available() else "cpu"

    print("Loading pretrained vehicle model...")
    vehicle_model = YOLO(VEHICLE_MODEL_PATH)

    print("Loading EcoWatch smoke model...")
    smoke_model = YOLO(str(SMOKE_MODEL_PATH))

    print(f"Device: {'CUDA GPU' if device == 0 else 'CPU'}")
    if device == 0:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    return vehicle_model, smoke_model, device

def get_vehicle_detections(frame, model, device):
    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=0.20,
        iou=0.35,
        classes=VEHICLE_CLASS_IDS,
        device=device,
        max_det=50,
        agnostic_nms=True,
        verbose=False
    )

    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
            class_id = int(box.cls[0].item())
            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0].item()),
                "class_id": class_id,
                "class_name": model.names[class_id]
            })
    return detections

def get_smoke_detections(frame, model, device):
    results = model.predict(
        source=frame,
        imgsz=IMAGE_SIZE,
        conf=SMOKE_CONF,
        device=device,
        verbose=False
    )

    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            if class_id != SMOKE_CLASS_ID:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().tolist())
            detections.append({
                "box": (x1, y1, x2, y2),
                "confidence": float(box.conf[0].item())
            })
    return detections

def smoke_near_vehicle(smoke_box, vehicle_box):
    """Spatial proximity check; this does not prove exhaust origin."""
    sx1, sy1, sx2, sy2 = smoke_box
    vx1, vy1, vx2, vy2 = vehicle_box

    vehicle_width = max(1, vx2 - vx1)
    vehicle_height = max(1, vy2 - vy1)
    smoke_cx = (sx1 + sx2) / 2
    smoke_cy = (sy1 + sy2) / 2

    left = vx1 - vehicle_width * HORIZONTAL_EXPANSION
    right = vx2 + vehicle_width * HORIZONTAL_EXPANSION
    top = vy1 - vehicle_height * ABOVE_VEHICLE_MARGIN
    bottom = vy2 + vehicle_height * BELOW_VEHICLE_MARGIN

    return left <= smoke_cx <= right and top <= smoke_cy <= bottom

def associate_detections(smoke_detections, vehicle_detections):
    associated, unassociated = [], []

    for smoke in smoke_detections:
        matched = [
            vehicle for vehicle in vehicle_detections
            if smoke_near_vehicle(smoke["box"], vehicle["box"])
        ]
        if matched:
            associated.append({"smoke": smoke, "vehicles": matched})
        else:
            unassociated.append(smoke)

    return associated, unassociated


def draw_box(frame, box, color, label, thickness=2):
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame, label, (x1, max(22, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
    )


def annotate_frame(frame, vehicles, associated, unassociated):
    output = frame.copy()

    # Green = vehicle
    for vehicle in vehicles:
        draw_box(
            output, vehicle["box"], (0, 220, 0),
            f'{vehicle["class_name"]} {vehicle["confidence"]:.2f}'
        )

    # Red = smoke spatially associated with a vehicle
    for item in associated:
        smoke = item["smoke"]
        draw_box(
            output, smoke["box"], (0, 0, 255),
            f'ASSOCIATED SMOKE {smoke["confidence"]:.2f}', 3
        )

    # Grey = smoke not associated with a detected vehicle
    for smoke in unassociated:
        draw_box(
            output, smoke["box"], (160, 160, 160),
            f'UNASSOCIATED SMOKE {smoke["confidence"]:.2f}'
        )

    status = "VEHICLE + NEARBY SMOKE" if associated else "NO ASSOCIATED SMOKE"
    status_color = (0, 0, 255) if associated else (255, 255, 255)
    cv2.rectangle(output, (8, 8), (410, 43), (0, 0, 0), -1)
    cv2.putText(
        output, status, (16, 33), cv2.FONT_HERSHEY_SIMPLEX,
        0.65, status_color, 2, cv2.LINE_AA
    )
    return output

def process_frame(frame, vehicle_model, smoke_model, device):
    vehicles = get_vehicle_detections(frame, vehicle_model, device)
    smoke = get_smoke_detections(frame, smoke_model, device)
    associated, unassociated = associate_detections(smoke, vehicles)
    annotated = annotate_frame(frame, vehicles, associated, unassociated)

    return annotated, {
        "vehicles": len(vehicles),
        "smoke": len(smoke),
        "associated_smoke": len(associated),
        "unassociated_smoke": len(unassociated)
    }

def print_summary(summary):
    print("\n========== ECOWATCH LK RESULTS ==========")
    print(f"Vehicle detections:       {summary['vehicles']}")
    print(f"Smoke detections:         {summary['smoke']}")
    print(f"Associated smoke boxes:   {summary['associated_smoke']}")
    print(f"Unassociated smoke boxes: {summary['unassociated_smoke']}")
    print("=========================================\n")


def process_image(source, output_path, vehicle_model, smoke_model, device, show):
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"Could not read image: {source}")

    annotated, summary = process_frame(frame, vehicle_model, smoke_model, device)
    if not cv2.imwrite(str(output_path), annotated):
        raise RuntimeError(f"Could not save image: {output_path}")

    print_summary(summary)
    print(f"Saved image: {output_path}")

    if show:
        cv2.imshow("EcoWatch LK - Dual YOLO", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def process_video(source, output_path, vehicle_model, smoke_model, device, show):
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open video/camera: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 120:
        fps = 25.0

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {output_path}")

    frame_count = 0
    totals = {
        "vehicles": 0, "smoke": 0,
        "associated_smoke": 0, "unassociated_smoke": 0
    }

    try:
        while True:
            success, frame = capture.read()
            if not success:
                break

            annotated, summary = process_frame(
                frame, vehicle_model, smoke_model, device
            )
            writer.write(annotated)
            frame_count += 1

            for key in totals:
                totals[key] += summary[key]

            if show:
                cv2.imshow("EcoWatch LK - Dual YOLO", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if frame_count % 30 == 0:
                print(
                    f"Frames: {frame_count} | "
                    f"Vehicles: {summary['vehicles']} | "
                    f"Associated smoke: {summary['associated_smoke']}"
                )
    finally:
        capture.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    print(f"\nProcessed frames: {frame_count}")
    print_summary(totals)
    print(f"Saved video: {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="EcoWatch LK Dual YOLO vehicle and smoke detection"
    )
    parser.add_argument(
        "--source", required=True,
        help="Image path, video path, or webcam index (for example 0)"
    )
    parser.add_argument(
        "--show", action="store_true",
        help="Display annotated output while processing"
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    vehicle_model, smoke_model, device = load_models()

    # A numeric source is interpreted as a webcam/camera index.
    if args.source.isdigit():
        camera_index = int(args.source)
        output_path = OUTPUT_DIR / f"webcam_{camera_index}_ecowatch.mp4"
        process_video(
            camera_index, output_path,
            vehicle_model, smoke_model, device, args.show
        )
        return

    source_path = Path(args.source)
    if not source_path.is_absolute():
        source_path = BASE_DIR / source_path

    if not source_path.is_file():
        raise FileNotFoundError(f"Input file not found: {source_path}")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if source_path.suffix.lower() in image_extensions:
        output_path = OUTPUT_DIR / f"{source_path.stem}_ecowatch.jpg"
        process_image(
            source_path, output_path,
            vehicle_model, smoke_model, device, args.show
        )
    else:
        output_path = OUTPUT_DIR / f"{source_path.stem}_ecowatch.mp4"
        process_video(
            str(source_path), output_path,
            vehicle_model, smoke_model, device, args.show
        )


if __name__ == "__main__":
    main()