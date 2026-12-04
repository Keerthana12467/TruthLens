"""SQLite-backed analysis history store.

Stores sanitized metadata, transcripts, and risk assessment reports only.
Uploaded audio files and temporary filesystem paths are never stored.
"""
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import config
from services.errors import ServiceError

log = logging.getLogger("truthlens.history")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS analysis_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    converted_to TEXT NOT NULL,
    language TEXT,
    transcript TEXT NOT NULL,
    risk_score INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    classification TEXT NOT NULL,
    confidence TEXT NOT NULL,
    summary TEXT NOT NULL,
    advice TEXT NOT NULL,
    flags_json TEXT NOT NULL,
    matched_patterns_json TEXT NOT NULL,
    matched_phrases_json TEXT NOT NULL,
    highlights_json TEXT NOT NULL,
    mitigated_cues_json TEXT NOT NULL,
    ml_probability REAL NOT NULL,
    model_source TEXT NOT NULL,
    is_demo_fallback INTEGER NOT NULL,
    trained_on_real_dataset INTEGER NOT NULL,
    score_breakdown_json TEXT NOT NULL,
    disclaimer TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analysis_history_created_at
ON analysis_history (created_at DESC, id DESC);
"""


class HistoryError(ServiceError):
    pass


def _resolve_db_path(db_path: Optional[str]) -> Path:
    return Path(db_path or config.HISTORY_DB_PATH)


@contextmanager
def _connect(db_path: Optional[str]) -> Iterator[sqlite3.Connection]:
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
    except sqlite3.Error:
        log.exception("Failed to initialize analysis history database")
        raise HistoryError(500, "database_error", "Could not initialize analysis history database.")


def _row_to_report(row: sqlite3.Row) -> Dict[str, object]:
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "filename": row["filename"],
        "converted_to": row["converted_to"],
        "language": row["language"],
        "transcript": row["transcript"],
        "risk_score": int(row["risk_score"]),
        "risk_level": row["risk_level"],
        "classification": row["classification"],
        "confidence": row["confidence"],
        "summary": row["summary"],
        "advice": row["advice"],
        "flags": json.loads(row["flags_json"]),
        "matched_patterns": json.loads(row["matched_patterns_json"]),
        "matched_phrases": json.loads(row["matched_phrases_json"]),
        "highlights": json.loads(row["highlights_json"]),
        "mitigated_cues": json.loads(row["mitigated_cues_json"]),
        "ml_probability": float(row["ml_probability"]),
        "model_source": row["model_source"],
        "is_demo_fallback": bool(row["is_demo_fallback"]),
        "trained_on_real_dataset": bool(row["trained_on_real_dataset"]),
        "score_breakdown": json.loads(row["score_breakdown_json"]),
        "disclaimer": row["disclaimer"],
    }


def _row_to_summary(row: sqlite3.Row) -> Dict[str, object]:
    return {
        "id": int(row["id"]),
        "created_at": row["created_at"],
        "filename": row["filename"],
        "language": row["language"],
        "risk_score": int(row["risk_score"]),
        "risk_level": row["risk_level"],
        "classification": row["classification"],
        "confidence": row["confidence"],
        "summary": row["summary"],
        "flags": json.loads(row["flags_json"]),
        "is_demo_fallback": bool(row["is_demo_fallback"]),
        "trained_on_real_dataset": bool(row["trained_on_real_dataset"]),
    }


def save_analysis(record: Dict[str, object], db_path: Optional[str] = None) -> int:
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            cur = conn.execute(
                """
                INSERT INTO analysis_history (
                    created_at, filename, converted_to, language, transcript,
                    risk_score, risk_level, classification, confidence,
                    summary, advice, flags_json, matched_patterns_json,
                    matched_phrases_json, highlights_json, mitigated_cues_json,
                    ml_probability, model_source, is_demo_fallback,
                    trained_on_real_dataset, score_breakdown_json, disclaimer
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    str(record.get("filename") or "recording")[:120],
                    str(record.get("converted_to") or "WAV, mono, 16 kHz"),
                    record.get("language"),
                    str(record.get("transcript") or ""),
                    int(record.get("risk_score", 0)),
                    str(record.get("risk_level") or "UNCERTAIN"),
                    str(record.get("classification") or "uncertain"),
                    str(record.get("confidence") or "low"),
                    str(record.get("summary") or ""),
                    str(record.get("advice") or ""),
                    json.dumps(record.get("flags") or []),
                    json.dumps(record.get("matched_patterns") or []),
                    json.dumps(record.get("matched_phrases") or []),
                    json.dumps(record.get("highlights") or []),
                    json.dumps(record.get("mitigated_cues") or []),
                    float(record.get("ml_probability", 0.0)),
                    str(record.get("model_source") or "demo_fallback"),
                    1 if record.get("is_demo_fallback", True) else 0,
                    1 if record.get("trained_on_real_dataset", False) else 0,
                    json.dumps(record.get("score_breakdown") or {}),
                    str(record.get("disclaimer") or ""),
                ),
            )
            return int(cur.lastrowid)
    except sqlite3.Error:
        log.exception("Failed to save analysis report to database")
        raise HistoryError(500, "database_error", "Could not save analysis report.")


def count_analyses(db_path: Optional[str] = None) -> int:
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            row = conn.execute("SELECT COUNT(*) AS cnt FROM analysis_history").fetchone()
            return int(row["cnt"]) if row else 0
    except sqlite3.Error:
        log.exception("Failed to count analysis reports")
        raise HistoryError(500, "database_error", "Could not read analysis history.")


def list_analyses(
    limit: int = 50,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> List[Dict[str, object]]:
    safe_limit = max(1, min(int(limit), config.MAX_HISTORY_ITEMS))
    safe_offset = max(0, int(offset))
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            rows = conn.execute(
                """
                SELECT id, created_at, filename, language, risk_score, risk_level,
                       classification, confidence, summary, flags_json,
                       is_demo_fallback, trained_on_real_dataset
                FROM analysis_history
                ORDER BY id DESC
                LIMIT ? OFFSET ?
                """,
                (safe_limit, safe_offset),
            ).fetchall()
            return [_row_to_summary(row) for row in rows]
    except sqlite3.Error:
        log.exception("Failed to list analysis history")
        raise HistoryError(500, "database_error", "Could not retrieve analysis history.")


def get_analysis(report_id: int, db_path: Optional[str] = None) -> Dict[str, object]:
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            row = conn.execute(
                "SELECT * FROM analysis_history WHERE id = ?",
                (int(report_id),),
            ).fetchone()
    except sqlite3.Error:
        log.exception("Failed to retrieve analysis report %s", report_id)
        raise HistoryError(500, "database_error", "Could not retrieve analysis report.")

    if row is None:
        raise HistoryError(404, "report_not_found", f"Analysis report {report_id} was not found.")
    return _row_to_report(row)


def delete_analysis(report_id: int, db_path: Optional[str] = None) -> None:
    try:
        with _connect(db_path) as conn:
            conn.executescript(_SCHEMA_SQL)
            cur = conn.execute("DELETE FROM analysis_history WHERE id = ?", (int(report_id),))
            deleted = cur.rowcount
    except sqlite3.Error:
        log.exception("Failed to delete analysis report %s", report_id)
        raise HistoryError(500, "database_error", "Could not delete analysis report.")

    if deleted == 0:
        raise HistoryError(404, "report_not_found", f"Analysis report {report_id} was not found.")
