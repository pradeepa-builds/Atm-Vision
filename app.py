"""
ATM VISION – AI-Assisted ATM CCTV Evidence Analysis System.

Main Flask web application connecting the frontend UI, secure file handling,
SQLite persistence, AI video processing pipeline, and CSV/JSON report downloads.
"""

import csv
import io
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_from_directory,
    url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from config import Config, ensure_directories
from database import (
    DatabaseError,
    get_all_analyses,
    get_analysis_by_job_id,
    get_candidate_frames,
    get_dashboard_stats,
    init_db,
    insert_analysis,
    insert_candidate_frames,
    update_analysis,
)
from video_processor import ModelLoadError, VideoProcessingError, process_cctv_video

JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{6,64}$")


def create_app(test_config: Optional[Dict[str, Any]] = None) -> Flask:
    """Application factory for ATM Vision."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    ensure_directories()

    # Ensure configured directories exist (supports custom test paths too)
    for folder_key in ("UPLOAD_FOLDER", "RESULTS_FOLDER", "INSTANCE_FOLDER"):
        Path(app.config[folder_key]).mkdir(parents=True, exist_ok=True)

    db_path = Path(app.config["DATABASE_PATH"])
    init_db(db_path)

    @app.context_processor
    def inject_globals() -> Dict[str, Any]:
        """Make disclaimer and config constants available in all templates."""
        return {
            "ethical_disclaimer": app.config.get("ETHICAL_DISCLAIMER", Config.ETHICAL_DISCLAIMER),
            "max_upload_mb": int(app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)),
        }

    def is_valid_job_id(job_id: str) -> bool:
        """Validate job_id format to prevent path traversal or injection."""
        return bool(job_id and JOB_ID_PATTERN.match(job_id))

    def is_allowed_video(filename: str) -> bool:
        """Check whether the uploaded filename has an allowed video extension."""
        if "." not in filename:
            return False
        ext = filename.rsplit(".", 1)[1].lower()
        return ext in app.config["ALLOWED_EXTENSIONS"]

    def build_transaction_datetime(tx_date: str, tx_time: str) -> str:
        """Combine separate date and time inputs cleanly."""
        parts = [p.strip() for p in (tx_date, tx_time) if p and p.strip()]
        return " ".join(parts)

    # ------------------------------------------------------------------
    # Web Pages
    # ------------------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index():
        """Landing page introducing ATM Vision and its ethical boundaries."""
        return render_template("index.html", active_page="home")

    @app.route("/dashboard", methods=["GET"])
    def dashboard():
        """Main investigation dashboard with overview metrics and recent analyses."""
        try:
            stats = get_dashboard_stats(db_path=db_path)
            recent_analyses = get_all_analyses(limit=8, db_path=db_path)
            return render_template(
                "dashboard.html",
                active_page="dashboard",
                stats=stats,
                recent_analyses=recent_analyses,
            )
        except DatabaseError as exc:
            return (
                render_template(
                    "error.html",
                    error_title="Database Error",
                    error_message=str(exc),
                    status_code=500,
                ),
                500,
            )

    @app.route("/upload", methods=["GET"])
    def upload_page():
        """Video upload and analysis configuration form."""
        return render_template(
            "upload.html",
            active_page="upload",
            allowed_extensions=sorted(app.config["ALLOWED_EXTENSIONS"]),
            sampling_intervals=sorted(app.config["ALLOWED_SAMPLING_INTERVALS"]),
            default_interval=app.config["DEFAULT_SAMPLING_INTERVAL"],
            max_candidates=app.config["MAX_CANDIDATE_FRAMES"],
            error_message=None,
            form_data={},
        )

    @app.route("/analyse", methods=["POST"])
    def analyse_video():
        """Validate uploaded CCTV video, run AI pipeline, and persist results."""
        form_data = {
            "atm_id": request.form.get("atm_id", "").strip(),
            "transaction_reference": request.form.get("transaction_reference", "").strip(),
            "transaction_date": request.form.get("transaction_date", "").strip(),
            "transaction_time": request.form.get("transaction_time", "").strip(),
            "video_start_datetime": request.form.get("video_start_datetime", "").strip(),
            "sampling_interval": request.form.get(
                "sampling_interval", str(app.config["DEFAULT_SAMPLING_INTERVAL"])
            ).strip(),
        }

        def render_upload_error(message: str, code: int = 400):
            return (
                render_template(
                    "upload.html",
                    active_page="upload",
                    allowed_extensions=sorted(app.config["ALLOWED_EXTENSIONS"]),
                    sampling_intervals=sorted(app.config["ALLOWED_SAMPLING_INTERVALS"]),
                    default_interval=app.config["DEFAULT_SAMPLING_INTERVAL"],
                    max_candidates=app.config["MAX_CANDIDATE_FRAMES"],
                    error_message=message,
                    form_data=form_data,
                ),
                code,
            )

        # Validate required ATM ID
        if not form_data["atm_id"]:
            return render_upload_error("Please enter an ATM ID or location identifier.", 400)

        # Validate sampling interval
        try:
            sampling_interval = int(form_data["sampling_interval"])
            if sampling_interval not in app.config["ALLOWED_SAMPLING_INTERVALS"]:
                raise ValueError
        except ValueError:
            return render_upload_error(
                "Invalid frame sampling interval. Allowed values are 1, 2, 5, or 10 seconds.",
                400,
            )

        # Validate uploaded file presence
        if "video_file" not in request.files:
            return render_upload_error("No video file was included in the upload request.", 400)

        uploaded_file = request.files["video_file"]
        if not uploaded_file or not uploaded_file.filename or not uploaded_file.filename.strip():
            return render_upload_error("Please select a CCTV video file to analyse.", 400)

        original_filename = secure_filename(uploaded_file.filename)
        if not original_filename or not is_allowed_video(original_filename):
            allowed_list = ", ".join(sorted(ext.upper() for ext in app.config["ALLOWED_EXTENSIONS"]))
            return render_upload_error(
                f"Unsupported file format. Please upload one of: {allowed_list}.",
                400,
            )

        # Generate unique Job ID and secure storage filename
        timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
        job_id = f"JOB-{timestamp_slug}-{uuid.uuid4().hex[:6].upper()}"
        stored_filename = f"{job_id}_{original_filename}"

        upload_root = Path(app.config["UPLOAD_FOLDER"]).resolve()
        saved_video_path = (upload_root / stored_filename).resolve()
        if not saved_video_path.is_relative_to(upload_root):
            return render_upload_error("Invalid file path detected.", 400)

        try:
            uploaded_file.save(str(saved_video_path))
        except OSError as exc:
            return render_upload_error(f"Could not save uploaded file: {exc}", 500)

        # Check empty file after saving
        if not saved_video_path.exists() or saved_video_path.stat().st_size == 0:
            saved_video_path.unlink(missing_ok=True)
            return render_upload_error("The uploaded video file is empty (0 bytes).", 400)

        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        tx_datetime = build_transaction_datetime(
            form_data["transaction_date"], form_data["transaction_time"]
        )

        # Insert initial job record in SQLite
        try:
            insert_analysis(
                {
                    "job_id": job_id,
                    "atm_id": form_data["atm_id"],
                    "transaction_reference": form_data["transaction_reference"],
                    "transaction_datetime": tx_datetime,
                    "video_start_datetime": form_data["video_start_datetime"],
                    "video_filename": original_filename,
                    "sampling_interval": sampling_interval,
                    "status": "Processing",
                    "status_message": "Video received; AI analysis started.",
                    "created_at": created_at,
                },
                db_path=db_path,
            )
        except DatabaseError as exc:
            saved_video_path.unlink(missing_ok=True)
            return render_upload_error(f"Database error while creating analysis job: {exc}", 500)

        # Execute AI video processing pipeline
        try:
            custom_person_detector = app.config.get("TEST_PERSON_DETECTOR")
            custom_face_detector = app.config.get("TEST_FACE_DETECTOR")

            result = process_cctv_video(
                video_path=saved_video_path,
                results_root=Path(app.config["RESULTS_FOLDER"]),
                job_id=job_id,
                sampling_interval=sampling_interval,
                max_candidates=app.config["MAX_CANDIDATE_FRAMES"],
                person_detector=custom_person_detector,
                face_detector=custom_face_detector,
            )

            update_analysis(
                job_id,
                {
                    "video_duration": result["video_duration"],
                    "video_fps": result["video_fps"],
                    "video_resolution": result["video_resolution"],
                    "frames_processed": result["frames_processed"],
                    "people_detected": result["people_detected"],
                    "face_regions_detected": result["face_regions_detected"],
                    "candidate_count": result["candidate_count"],
                    "status": result["status"],
                    "status_message": result["status_message"],
                },
                db_path=db_path,
            )
            insert_candidate_frames(job_id, result["candidates"], db_path=db_path)

            return redirect(url_for("view_results", job_id=job_id))

        except VideoProcessingError as exc:
            _mark_job_failed(job_id, str(exc), db_path)
            saved_video_path.unlink(missing_ok=True)
            return render_upload_error(str(exc), 422)

        except ModelLoadError as exc:
            _mark_job_failed(job_id, str(exc), db_path)
            return render_upload_error(str(exc), 503)

        except DatabaseError as exc:
            return render_upload_error(f"Database error while saving results: {exc}", 500)

        except Exception as exc:
            _mark_job_failed(job_id, f"Unexpected processing failure: {exc}", db_path)
            return render_upload_error(
                f"An unexpected error occurred while processing the video: {exc}",
                500,
            )

    @app.route("/results/<job_id>", methods=["GET"])
    def view_results(job_id: str):
        """Display analysis summary and ranked candidate-frame gallery."""
        if not is_valid_job_id(job_id):
            return (
                render_template(
                    "error.html",
                    error_title="Invalid Job ID",
                    error_message="The requested analysis Job ID format is invalid.",
                    status_code=400,
                ),
                400,
            )

        try:
            analysis = get_analysis_by_job_id(job_id, db_path=db_path)
            if not analysis:
                return (
                    render_template(
                        "error.html",
                        error_title="Analysis Not Found",
                        error_message=f"No analysis record was found for Job ID '{job_id}'.",
                        status_code=404,
                    ),
                    404,
                )

            candidates = get_candidate_frames(job_id, db_path=db_path)
            return render_template(
                "results.html",
                active_page="history",
                analysis=analysis,
                candidates=candidates,
                scoring_weights=app.config["SCORING_WEIGHTS"],
            )
        except DatabaseError as exc:
            return (
                render_template(
                    "error.html",
                    error_title="Database Error",
                    error_message=str(exc),
                    status_code=500,
                ),
                500,
            )

    @app.route("/history", methods=["GET"])
    def history():
        """List all previous CCTV analyses stored in SQLite."""
        try:
            analyses = get_all_analyses(db_path=db_path)
            return render_template(
                "history.html",
                active_page="history",
                analyses=analyses,
            )
        except DatabaseError as exc:
            return (
                render_template(
                    "error.html",
                    error_title="Database Error",
                    error_message=str(exc),
                    status_code=500,
                ),
                500,
            )

    # ------------------------------------------------------------------
    # Controlled Evidence Image Serving (Never exposes uploads/)
    # ------------------------------------------------------------------

    @app.route("/evidence/<job_id>/<frame_kind>/<path:filename>", methods=["GET"])
    def serve_evidence_image(job_id: str, frame_kind: str, filename: str):
        """Serve generated candidate frame images from results/ with path-traversal protection."""
        if not is_valid_job_id(job_id) or frame_kind not in {"original", "annotated"}:
            abort(404)

        safe_name = Path(filename).name
        if safe_name != filename:
            abort(403)

        results_root = Path(app.config["RESULTS_FOLDER"]).resolve()
        target_dir = (results_root / job_id / frame_kind).resolve()
        target_file = (target_dir / safe_name).resolve()

        if not target_file.is_relative_to(results_root) or not target_file.is_file():
            abort(404)

        return send_from_directory(str(target_dir), safe_name)

    # ------------------------------------------------------------------
    # Report Downloads (CSV and JSON)
    # ------------------------------------------------------------------

    @app.route("/download/<job_id>/csv", methods=["GET"])
    def download_csv(job_id: str):
        """Generate and download a CSV report of ranked candidate frames."""
        if not is_valid_job_id(job_id):
            return (
                render_template(
                    "error.html",
                    error_title="Invalid Job ID",
                    error_message="Cannot generate CSV report for an invalid Job ID.",
                    status_code=400,
                ),
                400,
            )

        try:
            analysis = get_analysis_by_job_id(job_id, db_path=db_path)
            if not analysis:
                return (
                    render_template(
                        "error.html",
                        error_title="Report Not Found",
                        error_message=f"No analysis found for Job ID '{job_id}'.",
                        status_code=404,
                    ),
                    404,
                )

            candidates = get_candidate_frames(job_id, db_path=db_path)

            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(
                [
                    "job_id",
                    "rank_order",
                    "timestamp_seconds",
                    "timestamp_formatted",
                    "person_count",
                    "face_region_count",
                    "sharpness",
                    "brightness",
                    "candidate_score",
                    "original_image_path",
                    "annotated_image_path",
                ]
            )

            for frame in candidates:
                writer.writerow(
                    [
                        job_id,
                        frame["rank_order"],
                        frame["timestamp"],
                        frame["timestamp_formatted"],
                        frame["person_count"],
                        frame["face_region_count"],
                        frame["sharpness"],
                        frame["brightness"],
                        frame["ranking_score"],
                        frame["image_path"],
                        frame["annotated_image_path"],
                    ]
                )

            csv_data = output.getvalue()
            output.close()

            return Response(
                csv_data,
                mimetype="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="{job_id}_report.csv"'
                },
            )
        except Exception as exc:
            return (
                render_template(
                    "error.html",
                    error_title="Report Generation Failed",
                    error_message=f"Unable to generate CSV report: {exc}",
                    status_code=500,
                ),
                500,
            )

    @app.route("/download/<job_id>/json", methods=["GET"])
    def download_json(job_id: str):
        """Generate and download a structured JSON investigation report."""
        if not is_valid_job_id(job_id):
            return (
                render_template(
                    "error.html",
                    error_title="Invalid Job ID",
                    error_message="Cannot generate JSON report for an invalid Job ID.",
                    status_code=400,
                ),
                400,
            )

        try:
            analysis = get_analysis_by_job_id(job_id, db_path=db_path)
            if not analysis:
                return (
                    render_template(
                        "error.html",
                        error_title="Report Not Found",
                        error_message=f"No analysis found for Job ID '{job_id}'.",
                        status_code=404,
                    ),
                    404,
                )

            candidates = get_candidate_frames(job_id, db_path=db_path)

            report_payload = {
                "job_id": analysis["job_id"],
                "atm_id": analysis["atm_id"],
                "analysis_date": analysis["created_at"],
                "disclaimer": app.config["ETHICAL_DISCLAIMER"],
                "transaction_details": {
                    "transaction_reference": analysis["transaction_reference"],
                    "transaction_datetime": analysis["transaction_datetime"],
                    "video_start_datetime": analysis["video_start_datetime"],
                },
                "video_metadata": {
                    "video_filename": analysis["video_filename"],
                    "video_duration_seconds": analysis["video_duration"],
                    "video_fps": analysis["video_fps"],
                    "video_resolution": analysis["video_resolution"],
                    "sampling_interval_seconds": analysis["sampling_interval"],
                },
                "processing_summary": {
                    "status": analysis["status"],
                    "status_message": analysis["status_message"],
                    "frames_processed": analysis["frames_processed"],
                    "people_detected": analysis["people_detected"],
                    "face_regions_detected": analysis["face_regions_detected"],
                    "candidate_frames_generated": analysis["candidate_count"],
                },
                "scoring_weights": app.config["SCORING_WEIGHTS"],
                "candidate_frames": [
                    {
                        "rank": frame["rank_order"],
                        "frame_index": frame["frame_index"],
                        "timestamp_seconds": frame["timestamp"],
                        "timestamp_formatted": frame["timestamp_formatted"],
                        "candidate_score": frame["ranking_score"],
                        "person_count": frame["person_count"],
                        "face_region_count": frame["face_region_count"],
                        "sharpness": frame["sharpness"],
                        "brightness": frame["brightness"],
                        "resolution": f"{frame['width']}x{frame['height']}",
                        "original_image_path": frame["image_path"],
                        "annotated_image_path": frame["annotated_image_path"],
                    }
                    for frame in candidates
                ],
            }

            json_text = json.dumps(report_payload, indent=2)
            return Response(
                json_text,
                mimetype="application/json",
                headers={
                    "Content-Disposition": f'attachment; filename="{job_id}_report.json"'
                },
            )
        except Exception as exc:
            return (
                render_template(
                    "error.html",
                    error_title="Report Generation Failed",
                    error_message=f"Unable to generate JSON report: {exc}",
                    status_code=500,
                ),
                500,
            )

    # ------------------------------------------------------------------
    # Health Check & Global Error Handlers
    # ------------------------------------------------------------------

    @app.route("/health", methods=["GET"])
    def health_check():
        """Return application health, database readiness, and CV module status."""
        db_ok = True
        db_error = None
        try:
            get_dashboard_stats(db_path=db_path)
        except DatabaseError as exc:
            db_ok = False
            db_error = str(exc)

        haar_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        haar_ok = Path(haar_path).exists()

        try:
            import ultralytics  # noqa: F401

            ultralytics_available = True
        except ImportError:
            ultralytics_available = False

        status_code = 200 if db_ok else 503
        return (
            jsonify(
                {
                    "status": "healthy" if db_ok else "degraded",
                    "application": "ATM Vision",
                    "database_connected": db_ok,
                    "database_error": db_error,
                    "opencv_version": cv2.__version__,
                    "haar_cascade_available": haar_ok,
                    "ultralytics_installed": ultralytics_available,
                    "yolo_model_configured": app.config["YOLO_MODEL_PATH"],
                }
            ),
            status_code,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_error):
        """Return clear error UI when uploaded video exceeds MAX_CONTENT_LENGTH."""
        max_mb = int(app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024))
        return (
            render_template(
                "upload.html",
                active_page="upload",
                allowed_extensions=sorted(app.config["ALLOWED_EXTENSIONS"]),
                sampling_intervals=sorted(app.config["ALLOWED_SAMPLING_INTERVALS"]),
                default_interval=app.config["DEFAULT_SAMPLING_INTERVAL"],
                max_candidates=app.config["MAX_CANDIDATE_FRAMES"],
                error_message=f"File exceeds the maximum upload size limit of {max_mb} MB.",
                form_data={},
            ),
            413,
        )

    @app.errorhandler(404)
    def handle_not_found(_error):
        """Render clean 404 error page."""
        return (
            render_template(
                "error.html",
                error_title="Page Not Found",
                error_message="The requested page or evidence resource could not be found.",
                status_code=404,
            ),
            404,
        )

    @app.errorhandler(500)
    def handle_server_error(_error):
        """Render clean 500 error page."""
        return (
            render_template(
                "error.html",
                error_title="Internal Server Error",
                error_message="An unexpected server error occurred. Please check the application logs.",
                status_code=500,
            ),
            500,
        )

    return app


def _mark_job_failed(job_id: str, message: str, db_path: Path) -> None:
    """Safely mark an analysis job as Failed without masking the primary error."""
    try:
        update_analysis(
            job_id,
            {"status": "Failed", "status_message": message},
            db_path=db_path,
        )
    except DatabaseError:
        pass


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
