"""
AI detection module for ATM Vision.

Includes:
1. PersonDetector: Uses Ultralytics YOLOv8 Nano (COCO class 0: person) to locate
   human figures in CCTV frames.
2. FaceRegionDetector: Uses OpenCV Haar Cascade frontal face detector to locate
   possible face-like regions for visibility/quality assessment only.

IMPORTANT ETHICAL BOUNDARY:
Face-like region detection does NOT perform facial recognition, biometric
matching, or identity verification.
"""

from threading import Lock
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import Config


class ModelLoadError(Exception):
    """Raised when an AI or computer-vision detection model cannot be loaded."""


class PersonDetector:
    """Wrapper around Ultralytics YOLOv8 Nano for detecting COCO class 0 (person)."""

    _instance_lock = Lock()
    _cached_model = None
    _cached_model_path: Optional[str] = None

    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        use_gpu: Optional[bool] = None,
    ) -> None:
        self.model_path = str(model_path or Config.YOLO_MODEL_PATH)
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else Config.YOLO_CONFIDENCE_THRESHOLD
        )
        self.use_gpu = Config.USE_GPU_IF_AVAILABLE if use_gpu is None else use_gpu
        self.device = self._resolve_device()
        self.model = self._load_model()

    def _resolve_device(self) -> str:
        """Use CPU by default; optionally use CUDA GPU if enabled and available."""
        if not self.use_gpu:
            return "cpu"
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def _load_model(self):
        """Load and cache the YOLOv8 Nano model, raising ModelLoadError on failure."""
        with self._instance_lock:
            if (
                PersonDetector._cached_model is not None
                and PersonDetector._cached_model_path == self.model_path
            ):
                return PersonDetector._cached_model

            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ModelLoadError(
                    "The 'ultralytics' package is not installed. "
                    "Run 'pip install -r requirements.txt' to install dependencies."
                ) from exc

            try:
                model = YOLO(self.model_path)
                PersonDetector._cached_model = model
                PersonDetector._cached_model_path = self.model_path
                return model
            except Exception as exc:
                raise ModelLoadError(
                    f"Unable to load or download YOLO model '{self.model_path}'. "
                    "Verify your internet connection on first run or place yolov8n.pt "
                    f"in the project root. Details: {exc}"
                ) from exc

    def detect_people(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect people (COCO class 0) in a single BGR video frame.

        Returns a list of detections with keys:
        - bbox: [x1, y1, x2, y2] integer pixel coordinates
        - confidence: float between 0 and 1
        """
        if frame is None or frame.size == 0:
            return []

        try:
            results = self.model.predict(
                source=frame,
                classes=[Config.YOLO_PERSON_CLASS_ID],
                conf=self.confidence_threshold,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            raise ModelLoadError(f"YOLOv8 inference failed: {exc}") from exc

        detections: List[Dict[str, Any]] = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()

        for coords, conf in zip(xyxy_list, conf_list):
            x1, y1, x2, y2 = [int(round(v)) for v in coords]
            detections.append(
                {
                    "bbox": [x1, y1, x2, y2],
                    "confidence": round(float(conf), 4),
                }
            )

        return detections


class FaceRegionDetector:
    """
    OpenCV Haar Cascade detector for locating possible face-like regions.

    Note: This detector only identifies rectangular regions that resemble a
    frontal face structure so investigators know whether a frame captures a
    visible face region. It never identifies individuals.
    """

    def __init__(self, cascade_path: Optional[str] = None) -> None:
        default_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade_path = str(cascade_path or default_path)
        self.classifier = cv2.CascadeClassifier(self.cascade_path)
        if self.classifier.empty():
            raise ModelLoadError(
                f"Failed to load OpenCV Haar Cascade file at '{self.cascade_path}'."
            )

    def detect_face_regions(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect possible face-like regions in a single BGR frame.

        Returns a list of dicts with keys:
        - bbox: [x, y, w, h] integer pixel coordinates
        - area_ratio: fraction of total image area covered by this region
        """
        if frame is None or frame.size == 0:
            return []

        height, width = frame.shape[:2]
        frame_area = max(1, width * height)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # Histogram equalization improves contrast in dim ATM lighting
        equalized = cv2.equalizeHist(gray)

        faces = self.classifier.detectMultiScale(
            equalized,
            scaleFactor=Config.HAAR_SCALE_FACTOR,
            minNeighbors=Config.HAAR_MIN_NEIGHBORS,
            minSize=Config.HAAR_MIN_SIZE,
        )

        detections: List[Dict[str, Any]] = []
        if len(faces) == 0:
            return detections

        for x, y, w, h in faces:
            area_ratio = float(w * h) / float(frame_area)
            detections.append(
                {
                    "bbox": [int(x), int(y), int(w), int(h)],
                    "area_ratio": round(area_ratio, 6),
                }
            )

        return detections


def draw_annotations(
    frame: np.ndarray,
    person_detections: List[Dict[str, Any]],
    face_detections: List[Dict[str, Any]],
) -> np.ndarray:
    """
    Create a separate annotated preview image with person and face-region boxes.

    The original frame passed in is never mutated.
    """
    annotated = frame.copy()

    # Draw YOLOv8 person bounding boxes in cyan/blue
    for idx, det in enumerate(person_detections, start=1):
        x1, y1, x2, y2 = det["bbox"]
        conf = det.get("confidence", 0.0)
        color = (235, 99, 37)  # BGR for crisp blue (#2563EB)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        label = f"Person {idx} ({conf:.2f})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 8, th + 6)
        cv2.rectangle(
            annotated,
            (x1, label_y - th - 6),
            (x1 + tw + 8, label_y + 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x1 + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw Haar Cascade face-like region boxes in amber/emerald
    for idx, face in enumerate(face_detections, start=1):
        x, y, w, h = face["bbox"]
        color = (16, 185, 129)  # BGR for emerald (#10B981)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        label = f"Face Region {idx}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        label_y = min(y + h + th + 6, annotated.shape[0] - 4)
        cv2.rectangle(
            annotated,
            (x, label_y - th - 5),
            (x + tw + 8, label_y + 2),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label,
            (x + 4, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated
