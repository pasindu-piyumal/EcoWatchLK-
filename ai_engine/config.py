from pathlib import Path
import torch 

BASE_DIR = Path(__file__).resolve().parent.parent

VEHICLE_MODEL_PATH = (
    BASE_DIR
    / "pretrained_vehicle_detection_models"
    / "yolo11s.pt"
)

SMOKE_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "ecowatch"
    / "model_comparison"
    / "YOLO11s"
    / "weights"
    / "best.pt"
)

# Detection settings
VEHICLE_CLASS_IDS = [2, 3, 5, 7]
SMOKE_CLASS_ID = 0
VEHICLE_CONF = 0.20
SMOKE_CONF = 0.12
IMAGE_SIZE = 960
HORIZONTAL_EXPANSION = 1.20
ABOVE_VEHICLE_MARGIN = 0.50
BELOW_VEHICLE_MARGIN = 0.50

DEVICE = 0 if torch.cuda.is_available() else "cpu"