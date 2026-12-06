"""
Core video-processing pipeline for ATM Vision.

Steps executed per video upload:
1. Open and validate the uploaded video using OpenCV VideoCapture.
2. Read FPS, resolution, frame count, and calculate duration.
3. Stream frames sequentially without loading the entire video into memory,
   sampling at the configured interval (e.g., 0s, 2s, 4s, 6s...).
4. Run YOLOv8 Nano person detection and Haar Cascade face-region detection.
5. Compute sharpness, brightness, and transparent candidate-frame score (0-100).
6. Rank frames containing people or face-like regions, keep up to max_candidates (30),
   and save untouched original frames + annotated preview frames separately.
"""

import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2

from config import Config
from video_processor.detector import (
    FaceRegionDetector,
    PersonDetector,
    draw_annotations,
)
from video_processor.quality_analyzer import analyze_frame_quality, compute_candidate_score


class VideoProcessingError(Exception):
    """Raised when a video cannot be opened, decoded, or processed."""


def format_timestamp(seconds: float) -> str:
    """Format a timestamp in seconds into MM:SS.s (or HH:MM:SS.s for long clips)."""
    total_seconds = max(0.0, float(seconds))
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    secs = total_seconds % 60
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:04.1f}"
    return f"{minutes:02d}:{secs:04.1f}"


def process_cctv_video(
    video_path: Path,
    results_root: Path,
    job_id: str,
    sampling_interval: int = Config.DEFAULT_SAMPLING_INTERVAL,
    max_candidates: int = Config.MAX_CANDIDATE_FRAMES,
    person_detector: Optional[PersonDetector] = None,
    face_detector: Optional[FaceRegionDetector] = None,
    progress_callback: Optional[Callable[[int], None]] = None,
) -> Dict[str, Any]:
    """
    Process an ATM CCTV video file end-to-end and return metadata + ranked candidates.

    Original extracted frames are saved unchanged under:
        <results_root>/<job_id>/original/
    Annotated preview frames are saved separately under:
        <results_root>/<job_id>/annotated/
    """
    video_path = Path(video_path)
    if not video_path.exists() or video_path.stat().st_size == 0:
        raise VideoProcessingError("The uploaded video file is empty or missing.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError(
            "Unable to open the uploaded video. The file may be corrupted or use an unsupported codec."
        )

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        reported_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if math.isnan(fps) or fps <= 0.0:
            # Fallback to 25 FPS if container metadata omits FPS, while verifying actual frames
            fps = 25.0

        if width <= 0 or height <= 0:
            raise VideoProcessingError(
                "Video stream dimensions could not be determined. The file may be corrupted."
            )

        # Initialize AI/CV detectors before iterating frames
        active_person_detector = person_detector or PersonDetector()
        active_face_detector = face_detector or FaceRegionDetector()

        sampling_interval = max(1, int(sampling_interval))
        step_frames = max(1, int(round(fps * sampling_interval)))

        evaluated_frames: List[Dict[str, Any]] = []
        frames_processed = 0
        total_people_detections = 0
        total_face_detections = 0
        decoded_any_frame = False
        frame_idx = 0
        last_decoded_idx = 0

        # Stream frame-by-frame to avoid loading the entire video into RAM
        while True:
            if frame_idx % step_frames == 0:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break

                decoded_any_frame = True
                last_decoded_idx = frame_idx
                timestamp_sec = round(frame_idx / fps, 2)

                person_detections = active_person_detector.detect_people(frame)
                face_detections = active_face_detector.detect_face_regions(frame)

                metrics = analyze_frame_quality(frame, person_detections, face_detections)
                score_info = compute_candidate_score(metrics)

                frames_processed += 1
                total_people_detections += metrics["person_count"]
                total_face_detections += metrics["face_region_count"]

                if progress_callback is not None:
                    progress_callback(frames_processed)

                # Keep candidate frames where a person or face-like region was observed
                if metrics["person_count"] > 0 or metrics["face_region_count"] > 0:
                    annotated_frame = draw_annotations(frame, person_detections, face_detections)
                    evaluated_frames.append(
                        {
                            "frame_index": frame_idx,
                            "timestamp": timestamp_sec,
                            "timestamp_formatted": format_timestamp(timestamp_sec),
                            "person_count": metrics["person_count"],
                            "face_region_count": metrics["face_region_count"],
                            "sharpness": metrics["sharpness"],
                            "brightness": metrics["brightness"],
                            "width": metrics["width"],
                            "height": metrics["height"],
                            "person_confidence_max": metrics["person_confidence_max"],
                            "face_area_ratio": metrics["face_area_ratio"],
                            "ranking_score": score_info["ranking_score"],
                            "score_breakdown": score_info["normalized_components"],
                            "person_boxes": person_detections,
                            "face_boxes": face_detections,
                            "_original_image": frame.copy(),
                            "_annotated_image": annotated_frame,
                        }
                    )
                    # Keep memory bounded to at most max_candidates frames regardless of video length
                    if len(evaluated_frames) > max_candidates:
                        evaluated_frames.sort(
                            key=lambda item: (
                                item["ranking_score"],
                                item["person_count"],
                                item["face_region_count"],
                                item["sharpness"],
                            ),
                            reverse=True,
                        )
                        evaluated_frames = evaluated_frames[:max_candidates]
            else:
                # Efficiently skip intermediate frames without full decoding
                grabbed = cap.grab()
                if not grabbed:
                    break
                last_decoded_idx = frame_idx

            frame_idx += 1

        if not decoded_any_frame or frames_processed == 0:
            raise VideoProcessingError(
                "No readable video frames were found. The file appears empty or corrupted."
            )

        actual_total_frames = max(reported_frame_count, last_decoded_idx + 1)
        video_duration = round(actual_total_frames / fps, 2)

        # Rank candidate frames descending by score, then person count, face count, sharpness
        evaluated_frames.sort(
            key=lambda item: (
                item["ranking_score"],
                item["person_count"],
                item["face_region_count"],
                item["sharpness"],
            ),
            reverse=True,
        )

        selected_candidates = evaluated_frames[:max_candidates]

        job_results_dir = Path(results_root) / job_id
        original_dir = job_results_dir / "original"
        annotated_dir = job_results_dir / "annotated"
        original_dir.mkdir(parents=True, exist_ok=True)
        annotated_dir.mkdir(parents=True, exist_ok=True)

        saved_candidates: List[Dict[str, Any]] = []
        for rank_idx, candidate in enumerate(selected_candidates, start=1):
            filename = f"rank_{rank_idx:02d}_t{candidate['timestamp']:.1f}s_f{candidate['frame_index']}.jpg"
            orig_abs_path = original_dir / filename
            ann_abs_path = annotated_dir / filename

            orig_img = candidate.pop("_original_image")
            ann_img = candidate.pop("_annotated_image")

            if not cv2.imwrite(str(orig_abs_path), orig_img):
                raise VideoProcessingError(f"Failed to save extracted frame '{filename}'.")
            if not cv2.imwrite(str(ann_abs_path), ann_img):
                raise VideoProcessingError(f"Failed to save annotated frame '{filename}'.")

            candidate["rank_order"] = rank_idx
            candidate["image_path"] = f"{job_id}/original/{filename}"
            candidate["annotated_image_path"] = f"{job_id}/annotated/{filename}"
            saved_candidates.append(candidate)

        if saved_candidates:
            status = "Completed"
            if total_face_detections == 0:
                status_message = (
                    "People were detected, but no frontal face-like regions were detected "
                    "(this is common with overhead camera angles or partial occlusion)."
                )
            else:
                status_message = (
                    f"Successfully analysed {frames_processed} sampled frames and ranked "
                    f"{len(saved_candidates)} candidate frame(s)."
                )
        else:
            status = "Completed (No Detections)"
            status_message = (
                f"Analysed {frames_processed} sampled frames, but no people or face-like regions "
                "were detected. Try selecting a shorter sampling interval (e.g., 1 second)."
            )

        return {
            "job_id": job_id,
            "video_duration": video_duration,
            "video_fps": round(fps, 2),
            "video_resolution": f"{width}x{height}",
            "frames_processed": frames_processed,
            "people_detected": total_people_detections,
            "face_regions_detected": total_face_detections,
            "candidate_count": len(saved_candidates),
            "status": status,
            "status_message": status_message,
            "candidates": saved_candidates,
        }
    finally:
        cap.release()
