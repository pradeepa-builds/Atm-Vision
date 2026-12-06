"""
SQLite database layer for ATM Vision.

Manages automatic schema initialization, analysis job records,
and ranked candidate-frame records with explicit error handling.
"""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import Config


class DatabaseError(Exception):
    """Raised when a database operation fails."""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    """Create a configured SQLite connection with row-factory dictionary access."""
    target_path = Path(db_path or Config.DATABASE_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None):
    """Context manager that commits on success, rolls back on error, and closes safely."""
    conn = None
    try:
        conn = get_connection(db_path)
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create the analyses and candidate_frames tables if they do not exist."""
    with db_session(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT UNIQUE NOT NULL,
                atm_id TEXT NOT NULL,
                transaction_reference TEXT,
                transaction_datetime TEXT,
                video_start_datetime TEXT,
                video_filename TEXT NOT NULL,
                video_duration REAL DEFAULT 0.0,
                video_fps REAL DEFAULT 0.0,
                video_resolution TEXT DEFAULT '',
                sampling_interval INTEGER DEFAULT 2,
                frames_processed INTEGER DEFAULT 0,
                people_detected INTEGER DEFAULT 0,
                face_regions_detected INTEGER DEFAULT 0,
                candidate_count INTEGER DEFAULT 0,
                status TEXT NOT NULL,
                status_message TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_frames (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                rank_order INTEGER NOT NULL,
                frame_index INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                timestamp_formatted TEXT NOT NULL,
                image_path TEXT NOT NULL,
                annotated_image_path TEXT NOT NULL,
                person_count INTEGER DEFAULT 0,
                face_region_count INTEGER DEFAULT 0,
                sharpness REAL DEFAULT 0.0,
                brightness REAL DEFAULT 0.0,
                width INTEGER DEFAULT 0,
                height INTEGER DEFAULT 0,
                person_confidence_max REAL DEFAULT 0.0,
                face_area_ratio REAL DEFAULT 0.0,
                ranking_score REAL NOT NULL,
                FOREIGN KEY (job_id) REFERENCES analyses (job_id) ON DELETE CASCADE
            );
            """
        )

        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_candidate_frames_job_rank
            ON candidate_frames (job_id, rank_order);
            """
        )


def insert_analysis(record: Dict[str, Any], db_path: Optional[Path] = None) -> int:
    """Insert a new analysis job summary record and return its row ID."""
    with db_session(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                job_id, atm_id, transaction_reference, transaction_datetime,
                video_start_datetime, video_filename, video_duration, video_fps,
                video_resolution, sampling_interval, frames_processed,
                people_detected, face_regions_detected, candidate_count,
                status, status_message, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["job_id"],
                record["atm_id"],
                record.get("transaction_reference", ""),
                record.get("transaction_datetime", ""),
                record.get("video_start_datetime", ""),
                record["video_filename"],
                float(record.get("video_duration", 0.0)),
                float(record.get("video_fps", 0.0)),
                record.get("video_resolution", ""),
                int(record.get("sampling_interval", 2)),
                int(record.get("frames_processed", 0)),
                int(record.get("people_detected", 0)),
                int(record.get("face_regions_detected", 0)),
                int(record.get("candidate_count", 0)),
                record["status"],
                record.get("status_message", ""),
                record["created_at"],
            ),
        )
        return int(cursor.lastrowid)


def update_analysis(job_id: str, updates: Dict[str, Any], db_path: Optional[Path] = None) -> None:
    """Update an existing analysis record after processing completes or fails."""
    allowed_fields = {
        "video_duration",
        "video_fps",
        "video_resolution",
        "frames_processed",
        "people_detected",
        "face_regions_detected",
        "candidate_count",
        "status",
        "status_message",
    }
    filtered = {k: v for k, v in updates.items() if k in allowed_fields}
    if not filtered:
        return

    assignments = ", ".join(f"{col} = ?" for col in filtered)
    values = list(filtered.values()) + [job_id]

    with db_session(db_path) as conn:
        conn.execute(f"UPDATE analyses SET {assignments} WHERE job_id = ?", values)


def insert_candidate_frames(
    job_id: str,
    frames: List[Dict[str, Any]],
    db_path: Optional[Path] = None,
) -> None:
    """Bulk-insert ranked candidate-frame records for a completed analysis job."""
    if not frames:
        return

    rows = [
        (
            job_id,
            int(frame["rank_order"]),
            int(frame["frame_index"]),
            float(frame["timestamp"]),
            frame["timestamp_formatted"],
            frame["image_path"],
            frame["annotated_image_path"],
            int(frame["person_count"]),
            int(frame["face_region_count"]),
            float(frame["sharpness"]),
            float(frame["brightness"]),
            int(frame["width"]),
            int(frame["height"]),
            float(frame.get("person_confidence_max", 0.0)),
            float(frame.get("face_area_ratio", 0.0)),
            float(frame["ranking_score"]),
        )
        for frame in frames
    ]

    with db_session(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO candidate_frames (
                job_id, rank_order, frame_index, timestamp, timestamp_formatted,
                image_path, annotated_image_path, person_count, face_region_count,
                sharpness, brightness, width, height, person_confidence_max,
                face_area_ratio, ranking_score
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def get_analysis_by_job_id(job_id: str, db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Retrieve a single analysis record by job_id, or None if not found."""
    with db_session(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        return dict(row) if row else None


def get_candidate_frames(job_id: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve all ranked candidate frames for a given job_id ordered by rank."""
    with db_session(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM candidate_frames
            WHERE job_id = ?
            ORDER BY rank_order ASC, ranking_score DESC
            """,
            (job_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_all_analyses(limit: Optional[int] = None, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Retrieve analysis history ordered from newest to oldest."""
    query = "SELECT * FROM analyses ORDER BY created_at DESC, id DESC"
    params: tuple = ()
    if limit is not None:
        query += " LIMIT ?"
        params = (int(limit),)

    with db_session(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]


def get_dashboard_stats(db_path: Optional[Path] = None) -> Dict[str, Any]:
    """Compute aggregate overview statistics for the investigation dashboard."""
    with db_session(db_path) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(SUM(CASE WHEN status LIKE 'Completed%' THEN 1 ELSE 0 END), 0) AS total_videos_processed,
                COALESCE(SUM(candidate_count), 0) AS total_candidate_frames,
                COALESCE(SUM(people_detected), 0) AS total_people_detections
            FROM analyses
            """
        ).fetchone()

        return {
            "total_analyses": int(row["total_analyses"]),
            "total_videos_processed": int(row["total_videos_processed"]),
            "total_candidate_frames": int(row["total_candidate_frames"]),
            "total_people_detections": int(row["total_people_detections"]),
        }
