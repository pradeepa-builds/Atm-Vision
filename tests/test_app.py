"""
Automated test suite for ATM Vision.

Uses synthetic videos generated via OpenCV and isolated temporary directories/databases
so tests run cleanly without modifying production uploads, results, or instance data.
"""

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app import create_app
from database import get_analysis_by_job_id, get_candidate_frames, init_db
from video_processor.detector import FaceRegionDetector
from video_processor.quality_analyzer import analyze_frame_quality, compute_candidate_score


class StubPersonDetector:
    """Deterministic stub detector for testing pipeline integration without network weights."""

    def detect_people(self, frame):
        # Detect a person when the frame contains a bright synthetic silhouette rectangle
        mean_val = float(np.mean(frame))
        if mean_val > 40.0:
            return [{"bbox": [40, 30, 140, 210], "confidence": 0.91}]
        return []


class StubFaceDetector:
    """Deterministic stub face-region detector for pipeline integration tests."""

    def detect_face_regions(self, frame):
        mean_val = float(np.mean(frame))
        if mean_val > 70.0:
            return [{"bbox": [65, 45, 50, 50], "area_ratio": 0.0325}]
        return []


def create_synthetic_mp4(path: Path, seconds: int = 4, fps: int = 10, bright: bool = True) -> None:
    """Generate a valid synthetic MP4 test video using OpenCV VideoWriter."""
    width, height = 320, 240
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("OpenCV VideoWriter failed to open mp4v codec.")

    try:
        total_frames = seconds * fps
        for idx in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            if bright:
                frame[:] = (110, 120, 130)
                # Draw high-contrast synthetic shapes to yield realistic Laplacian sharpness
                cv2.rectangle(frame, (50, 40), (130, 200), (220, 220, 220), -1)
                cv2.circle(frame, (90, 70), 22, (60, 80, 100), -1)
                cv2.putText(
                    frame,
                    f"F{idx}",
                    (180, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
            else:
                frame[:] = (10, 10, 10)
            writer.write(frame)
    finally:
        writer.release()


class ATMVisionTestCase(unittest.TestCase):
    """End-to-end and unit tests for ATM Vision."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.upload_dir = self.root / "uploads"
        self.results_dir = self.root / "results"
        self.instance_dir = self.root / "instance"
        self.db_path = self.instance_dir / "test_atm_vision.db"

        self.app = create_app(
            {
                "TESTING": True,
                "UPLOAD_FOLDER": self.upload_dir,
                "RESULTS_FOLDER": self.results_dir,
                "INSTANCE_FOLDER": self.instance_dir,
                "DATABASE_PATH": self.db_path,
                "TEST_PERSON_DETECTOR": StubPersonDetector(),
                "TEST_FACE_DETECTOR": StubFaceDetector(),
            }
        )
        self.client = self.app.test_client()
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_core_pages_and_health(self):
        for route in ("/", "/dashboard", "/upload", "/history"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")

        health_resp = self.client.get("/health")
        self.assertEqual(health_resp.status_code, 200)
        payload = health_resp.get_json()
        self.assertEqual(payload["status"], "healthy")
        self.assertTrue(payload["database_connected"])

    def test_quality_analyzer_and_scoring_bounds(self):
        img = np.full((240, 320, 3), 128, dtype=np.uint8)
        cv2.rectangle(img, (60, 40), (140, 180), (255, 255, 255), 2)
        metrics = analyze_frame_quality(
            img,
            [{"bbox": [40, 20, 160, 220], "confidence": 0.9}],
            [{"bbox": [70, 45, 50, 50], "area_ratio": 0.0325}],
        )
        self.assertEqual(metrics["width"], 320)
        self.assertEqual(metrics["height"], 240)
        self.assertGreater(metrics["sharpness"], 0.0)
        self.assertGreater(metrics["brightness"], 0.0)

        score_data = compute_candidate_score(metrics)
        self.assertGreaterEqual(score_data["ranking_score"], 0.0)
        self.assertLessEqual(score_data["ranking_score"], 100.0)

    def test_upload_validation_errors(self):
        # Missing file
        resp = self.client.post("/analyse", data={"atm_id": "ATM-TEST-01"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"No video file", resp.data)

        # Unsupported extension
        resp = self.client.post(
            "/analyse",
            data={
                "atm_id": "ATM-TEST-01",
                "sampling_interval": "2",
                "video_file": (io.BytesIO(b"not a video"), "notes.txt"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(b"Unsupported file format", resp.data)

        # Corrupted video bytes with .mp4 extension
        resp = self.client.post(
            "/analyse",
            data={
                "atm_id": "ATM-TEST-01",
                "sampling_interval": "2",
                "video_file": (io.BytesIO(b"corrupted-garbage-bytes"), "broken.mp4"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(resp.status_code, 422)

    def test_valid_video_pipeline_sqlite_and_reports(self):
        sample_video = self.root / "synthetic_atm.mp4"
        create_synthetic_mp4(sample_video, seconds=4, fps=10, bright=True)

        with open(sample_video, "rb") as fh:
            resp = self.client.post(
                "/analyse",
                data={
                    "atm_id": "ATM-UNIT-99",
                    "transaction_reference": "TXN-9001",
                    "transaction_date": "2026-12-06",
                    "transaction_time": "08:00",
                    "sampling_interval": "2",
                    "video_file": (fh, "synthetic_atm.mp4"),
                },
                content_type="multipart/form-data",
                follow_redirects=False,
            )

        self.assertEqual(resp.status_code, 302)
        location = resp.headers["Location"]
        job_id = location.rstrip("/").split("/")[-1]

        # Verify SQLite persistence
        analysis = get_analysis_by_job_id(job_id, db_path=self.db_path)
        self.assertIsNotNone(analysis)
        self.assertEqual(analysis["atm_id"], "ATM-UNIT-99")
        self.assertEqual(analysis["status"], "Completed")
        self.assertGreaterEqual(analysis["candidate_count"], 1)

        candidates = get_candidate_frames(job_id, db_path=self.db_path)
        self.assertEqual(len(candidates), analysis["candidate_count"])

        # Verify results page & image serving
        results_resp = self.client.get(f"/results/{job_id}")
        self.assertEqual(results_resp.status_code, 200)
        self.assertIn(job_id.encode(), results_resp.data)

        first_img_rel = candidates[0]["annotated_image_path"]
        img_resp = self.client.get(f"/evidence/{first_img_rel}")
        self.assertEqual(img_resp.status_code, 200)
        img_resp.close()

        # Verify CSV download
        csv_resp = self.client.get(f"/download/{job_id}/csv")
        self.assertEqual(csv_resp.status_code, 200)
        rows = list(csv.reader(io.StringIO(csv_resp.data.decode("utf-8"))))
        self.assertEqual(rows[0][0], "job_id")
        self.assertEqual(len(rows), 1 + len(candidates))

        # Verify JSON download
        json_resp = self.client.get(f"/download/{job_id}/json")
        self.assertEqual(json_resp.status_code, 200)
        report = json.loads(json_resp.data.decode("utf-8"))
        self.assertEqual(report["job_id"], job_id)
        self.assertEqual(len(report["candidate_frames"]), len(candidates))

    def test_no_detections_empty_state(self):
        dark_video = self.root / "empty_dark.mp4"
        create_synthetic_mp4(dark_video, seconds=3, fps=10, bright=False)

        with open(dark_video, "rb") as fh:
            resp = self.client.post(
                "/analyse",
                data={
                    "atm_id": "ATM-EMPTY-01",
                    "sampling_interval": "1",
                    "video_file": (fh, "empty_dark.mp4"),
                },
                content_type="multipart/form-data",
                follow_redirects=True,
            )

        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"No Candidate Frames Generated", resp.data)

    def test_real_haar_face_region_detector_loads_and_runs(self):
        detector = FaceRegionDetector()
        blank = np.full((240, 320, 3), 120, dtype=np.uint8)
        regions = detector.detect_face_regions(blank)
        self.assertIsInstance(regions, list)

    def test_invalid_or_missing_job_id(self):
        resp = self.client.get("/results/INVALID!ID")
        self.assertEqual(resp.status_code, 400)

        resp = self.client.get("/results/JOB-DOES-NOT-EXIST")
        self.assertEqual(resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
