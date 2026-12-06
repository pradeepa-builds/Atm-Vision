"""
ATM Vision Video Processing Package.

Provides modular components for:
- Streaming video input and interval-based frame extraction
- AI person detection (YOLOv8 Nano)
- Face-like region detection (OpenCV Haar Cascade, non-identifying)
- Image-quality analysis and transparent candidate-frame scoring
"""

from video_processor.detector import (
    FaceRegionDetector,
    ModelLoadError,
    PersonDetector,
    draw_annotations,
)
from video_processor.processor import VideoProcessingError, process_cctv_video
from video_processor.quality_analyzer import analyze_frame_quality, compute_candidate_score

__all__ = [
    "PersonDetector",
    "FaceRegionDetector",
    "ModelLoadError",
    "VideoProcessingError",
    "draw_annotations",
    "analyze_frame_quality",
    "compute_candidate_score",
    "process_cctv_video",
]
