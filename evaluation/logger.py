import sqlite3
import os
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(__file__), "eval_log.db")


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Lets us access columns by name
    return conn


def init_db():
    """Creates the tables if they don't exist. Safe to call multiple times."""
    conn = _get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS turns (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT    NOT NULL,
            timestamp   TEXT    NOT NULL,
            topic       TEXT    NOT NULL,
            question    TEXT    NOT NULL,
            answer      TEXT    NOT NULL,
            score       INTEGER NOT NULL,
            feedback    TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_turn(
    session_id: str,
    topic: str,
    question: str,
    answer: str,
    score: int,
    feedback: str,
):
    """Persists a single scored turn. Call this after every evaluation."""
    init_db()
    conn = _get_connection()
    conn.execute("""
        INSERT INTO turns (session_id, timestamp, topic, question, answer, score, feedback)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        session_id,
        datetime.now(timezone.utc).isoformat(),
        topic,
        question,
        answer,
        score,
        feedback,
    ))
    conn.commit()
    conn.close()


def get_all_turns() -> list[dict]:
    """Returns every logged turn, newest first."""
    init_db()
    conn = _get_connection()
    rows = conn.execute(
        "SELECT * FROM turns ORDER BY timestamp DESC"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_topic_averages() -> list[dict]:
    """
    Returns average score per topic across all sessions.
    """
    init_db()
    conn = _get_connection()
    rows = conn.execute("""
        SELECT
            topic,
            COUNT(*)        AS attempts,
            AVG(score)      AS avg_score,
            MAX(score)      AS best_score,
            MIN(score)      AS worst_score
        FROM turns
        GROUP BY topic
        ORDER BY avg_score ASC  
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_scores(session_id: str) -> list[dict]:
    """Returns all turns for a specific session."""
    init_db()
    conn = _get_connection()
    rows = conn.execute(
        "SELECT * FROM turns WHERE session_id = ? ORDER BY timestamp ASC",
        (session_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
