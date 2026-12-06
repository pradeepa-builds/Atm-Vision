"""
Configuration module for ATM Vision.

Centralizes file paths, upload validation rules, video processing defaults,
AI detection settings, and candidate-frame quality scoring weights.
"""

import os
from pathlib import Path

# Base project directory
BASE_DIR = Path(__file__).resolve().parent


class Config:
    """Application configuration settings."""

    # Flask secret key (override via environment variable in production)
    SECRET_KEY = os.environ.get("ATM_VISION_SECRET_KEY", "atm-vision-dev-local-key-change-in-prod")

    # Directory paths
    UPLOAD_FOLDER = BASE_DIR / "uploads"
    RESULTS_FOLDER = BASE_DIR / "results"
    INSTANCE_FOLDER = BASE_DIR / "instance"
    DATABASE_PATH = INSTANCE_FOLDER / "atm_vision.db"

    # Upload security and limits
    ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "m4v"}
    MAX_CONTENT_LENGTH = 250 * 1024 * 1024  # 250 MB maximum upload size

    # Video processing settings
    DEFAULT_SAMPLING_INTERVAL = 2  # seconds
    ALLOWED_SAMPLING_INTERVALS = {1, 2, 5, 10}
    MAX_CANDIDATE_FRAMES = 30

    # AI model settings
    YOLO_MODEL_PATH = os.environ.get("ATM_VISION_YOLO_MODEL", "yolov8n.pt")
    YOLO_PERSON_CLASS_ID = 0  # COCO dataset class 0 = person
    YOLO_CONFIDENCE_THRESHOLD = 0.25
    USE_GPU_IF_AVAILABLE = os.environ.get("ATM_VISION_USE_GPU", "false").lower() == "true"

    # Haar Cascade settings for face-like region detection (not identity recognition)
    HAAR_SCALE_FACTOR = 1.1
    HAAR_MIN_NEIGHBORS = 5
    HAAR_MIN_SIZE = (24, 24)

    # Image quality reference values
    SHARPNESS_REFERENCE = 300.0  # Laplacian variance considered sharp for CCTV frames
    IDEAL_BRIGHTNESS = 128.0     # Mid-tone grayscale intensity (0-255)
    FACE_AREA_REFERENCE = 0.04   # 4% of total frame area considered high face-region visibility

    # Transparent candidate-frame scoring weights (must sum to 1.0)
    SCORING_WEIGHTS = {
        "person_presence": 0.30,
        "face_region_visibility": 0.25,
        "sharpness": 0.20,
        "brightness_exposure": 0.15,
        "face_region_size": 0.10,
    }

    # Ethical & legal disclaimer shown across UI and reports
    ETHICAL_DISCLAIMER = (
        "ATM Vision provides AI-assisted visual analysis to help investigators review CCTV footage. "
        "AI-generated detections and ranking scores are not proof of identity, wrongdoing, or criminal activity. "
        "All findings must be verified by authorised human investigators."
    )


def ensure_directories() -> None:
    """Create required runtime directories if they do not exist."""
    for folder in (Config.UPLOAD_FOLDER, Config.RESULTS_FOLDER, Config.INSTANCE_FOLDER):
        folder.mkdir(parents=True, exist_ok=True)
