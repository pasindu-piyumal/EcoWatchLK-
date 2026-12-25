import cv2
import base64
from ultralytics import YOLO

from ai_engine.config import (
    VEHICLE_MODEL_PATH,
    SMOKE_MODEL_PATH,
    VEHICLE_CLASS_IDS,
    SMOKE_CLASS_ID,
    VEHICLE_CONF,
    SMOKE_CONF,
    IMAGE_SIZE,
    HORIZONTAL_EXPANSION,
    ABOVE_VEHICLE_MARGIN,
    BELOW_VEHICLE_MARGIN,
    DEVICE
)

class EcoWatchDetector:
    def __init__(self):
        if not VEHICLE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Vehicle model missing: {VEHICLE_MODEL_PATH}"
            )

        if not SMOKE_MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Smoke model missing: {SMOKE_MODEL_PATH}"
            )

        print("Loading vehicle detection model...")
        self.vehicle_model = YOLO(str(VEHICLE_MODEL_PATH))

        print("Loading EcoWatch smoke model...")
        self.smoke_model = YOLO(str(SMOKE_MODEL_PATH))

        self.device = DEVICE

        print(f"AI device: {self.device}")
        print("EcoWatch dual detection engine ready.")

    def detect_vehicles(self, frame):
        results = self.vehicle_model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=VEHICLE_CONF,
            iou=0.35,
            classes=VEHICLE_CLASS_IDS,
            device=self.device,
            max_det=50,
            agnostic_nms=True,
            verbose=False
        )

        detections = []

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                coordinates = (
                    box.xyxy[0].cpu().tolist()
                )
                class_id = int(box.cls[0].item())

                detections.append({
                    "box": list(map(int, coordinates)),
                    "class_id": class_id,
                    "class_name": self.vehicle_model.names[class_id],
                    "confidence": float(box.conf[0].item())
                })

            return detections

    def detect_smoke(self, frame):
        results = self.smoke_model.predict(
            source=frame,
            imgsz=IMAGE_SIZE,
            conf=SMOKE_CONF,
            device=self.device,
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

                coordinates = (
                    box.xyxy[0].cpu().tolist()
                )

                detections.append({
                    "box": list(map(int, coordinates)),
                    "class_id": class_id,
                    "class_name": self.smoke_model.names[class_id],
                    "confidence": float(box.conf[0].item())
                })

        return detections

    def smoke_near_vehicle(self, smoke_box, vehicle_box):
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

        return (
            left <= smoke_cx <= right
            and top <= smoke_cy <= bottom
        )

    def associate_detections(self, smoke, vehicles):
        associated = []
        unassociated = []

        for smoke_item in smoke:
            matched = [
                vehicle
                for vehicle in vehicles
                if self.smoke_near_vehicle(
                    smoke_item["box"], 
                    vehicle["box"]
                )
            ]

            if matched:
                associated.append({
                    "smoke": smoke_item,
                    "vehicles": matched
                })

            else:
                unassociated.append(smoke_item)

        return associated, unassociated

    def draw_box(self, frame, box, color, label, thickness=2):
        x1, y1, x2, y2 = box
        height, width = frame.shape[:2]

        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            thickness
        )

        cv2.putText(
            frame,
            label,
            (x1, max(22, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

    def annotate(self, frame, vehicles, associated, unassociated):
        output = frame.copy()

        for vehicle in vehicles:
            self.draw_box(
                output,
                vehicle["box"],
                (0, 255, 0),
                f"{vehicle['class_name']}: {vehicle['confidence']:.2f}"
            )

        for item in associated:
            smoke = item["smoke"]
            self.draw_box(
                output,
                smoke["box"],
                (0, 0, 255),
                f'ASSOCIATED SMOKE '
                f'{smoke["confidence"]:.2f}',
                3
            )

        for smoke in unassociated:

            self.draw_box(
                output,
                smoke["box"],
                (160, 160, 160),
                f'UNASSOCIATED SMOKE '
                f'{smoke["confidence"]:.2f}'
            )

        return output

    def detect(self, frame):
        vehicles = self.detect_vehicles(frame)
        smoke = self.detect_smoke(frame)

        associated, unassociated = (
            self.associate_detections(
            smoke, 
            vehicles
            )
        )

        annotated = self.annotate(
            frame,
            vehicles,
            associated,
            unassociated
        )

        success, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

        if not success:
            raise RuntimeError("Image encoding failed")

        image_base64 = base64.b64encode(
            encoded.tobytes()
        ).decode("utf-8")

        return {
            "vehicles": vehicles,
            "smoke": smoke,
            "associated_smoke": [
                {
                    "smoke": item["smoke"],
                    "vehicles": item["vehicles"]
                }
                for item in associated
            ],
            "unassociated_smoke": unassociated,

            "summary": {
                "vehicles": len(vehicles),
                "smoke": len(smoke),
                "associated_smoke": len(associated),
                "unassociated_smoke": len(unassociated)
            },

            "annotated_image": image_base64
        }


# Initialize both models once
detector = EcoWatchDetector()
