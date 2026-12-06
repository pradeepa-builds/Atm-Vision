"""
Image-quality analysis and transparent candidate-frame scoring for ATM Vision.

Metrics Computed:
1. Sharpness (Variance of Laplacian):
   Applies the 2D Laplacian edge-detection operator to the grayscale frame and
   computes its variance. Higher variance indicates sharper edges and less motion blur.
2. Brightness (Grayscale Mean):
   Mean pixel intensity across the grayscale frame on a 0-255 scale.
   Very low values (< 30) indicate underexposed night footage; very high values
   (> 230) indicate washed-out glare.
3. Image Dimensions:
   Width and height in pixels.
4. Person Count & Max Confidence:
   Number of human figures detected by YOLOv8 Nano (COCO class 0).
5. Face-Like Region Count & Relative Size:
   Number of frontal face-like regions detected by OpenCV Haar Cascade and the
   largest region's fraction of total frame area.

Candidate-Frame Relevance / Quality Score (0 to 100):
This score helps investigators prioritize clearer frames that contain visible
subjects. It is strictly an image-relevance/quality metric—NOT a probability of
criminal activity, identity, or guilt.
"""

from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import Config


def analyze_frame_quality(
    frame: np.ndarray,
    person_detections: List[Dict[str, Any]],
    face_detections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute image-quality and detection summary metrics for one frame."""
    if frame is None or frame.size == 0:
        return {
            "width": 0,
            "height": 0,
            "sharpness": 0.0,
            "brightness": 0.0,
            "person_count": 0,
            "person_confidence_max": 0.0,
            "face_region_count": 0,
            "face_area_ratio": 0.0,
        }

    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 1. Sharpness via Variance of Laplacian
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(laplacian.var())

    # 2. Brightness via grayscale pixel mean (0-255)
    brightness = float(np.mean(gray))

    # 3. Person detection summary
    person_count = len(person_detections)
    max_person_conf = (
        max(float(d.get("confidence", 0.0)) for d in person_detections)
        if person_detections
        else 0.0
    )

    # 4. Face-like region summary
    face_region_count = len(face_detections)
    max_face_area_ratio = (
        max(float(f.get("area_ratio", 0.0)) for f in face_detections)
        if face_detections
        else 0.0
    )

    return {
        "width": int(width),
        "height": int(height),
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "person_count": int(person_count),
        "person_confidence_max": round(max_person_conf, 4),
        "face_region_count": int(face_region_count),
        "face_area_ratio": round(max_face_area_ratio, 6),
    }


def compute_candidate_score(
    metrics: Dict[str, Any],
    weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Calculate a transparent 0-100 Candidate-Frame Relevance & Quality Score.

    Formula:
      Each component is normalised into [0.0, 1.0]:
        - person_presence: 0.70 + 0.30 * max_person_confidence (if person_count > 0 else 0)
        - face_region_visibility: 0.75 + 0.25 * min(face_count, 2) / 2 (if face_count > 0 else 0)
        - sharpness: min(1.0, sharpness / SHARPNESS_REFERENCE)
        - brightness_exposure: max(0.0, 1.0 - abs(brightness - 128.0) / 128.0)
        - face_region_size: min(1.0, face_area_ratio / FACE_AREA_REFERENCE)

      Total Score = 100 * sum(weight_i * normalised_metric_i)
    """
    active_weights = weights or Config.SCORING_WEIGHTS

    person_count = int(metrics.get("person_count", 0))
    max_conf = float(metrics.get("person_confidence_max", 0.0))
    face_count = int(metrics.get("face_region_count", 0))
    sharpness = float(metrics.get("sharpness", 0.0))
    brightness = float(metrics.get("brightness", 0.0))
    face_area_ratio = float(metrics.get("face_area_ratio", 0.0))

    person_norm = min(1.0, 0.70 + 0.30 * max_conf) if person_count > 0 else 0.0
    face_norm = min(1.0, 0.75 + 0.25 * (min(face_count, 2) / 2.0)) if face_count > 0 else 0.0
    sharpness_norm = min(1.0, max(0.0, sharpness) / max(1.0, Config.SHARPNESS_REFERENCE))
    brightness_norm = max(
        0.0,
        1.0 - abs(brightness - Config.IDEAL_BRIGHTNESS) / max(1.0, Config.IDEAL_BRIGHTNESS),
    )
    face_size_norm = min(1.0, max(0.0, face_area_ratio) / max(0.0001, Config.FACE_AREA_REFERENCE))

    normalized = {
        "person_presence": round(person_norm, 4),
        "face_region_visibility": round(face_norm, 4),
        "sharpness": round(sharpness_norm, 4),
        "brightness_exposure": round(brightness_norm, 4),
        "face_region_size": round(face_size_norm, 4),
    }

    weighted_sum = sum(
        normalized[key] * float(active_weights.get(key, 0.0))
        for key in normalized
    )
    total_weight = sum(float(active_weights.get(key, 0.0)) for key in normalized)
    if total_weight > 0:
        weighted_sum = weighted_sum / total_weight

    ranking_score = round(max(0.0, min(100.0, weighted_sum * 100.0)), 2)

    return {
        "ranking_score": ranking_score,
        "normalized_components": normalized,
    }
