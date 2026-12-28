from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.analyzer import MeetingReport


class MeetingStorage:
    """SQLite persistence for analyzed meetings and extracted action items."""

    def __init__(self, db_path: str | Path = "meetingpulse.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meetings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    duration_s REAL NOT NULL,
                    summary TEXT NOT NULL,
                    analyzer_mode TEXT NOT NULL,
                    report_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS tasks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    meeting_id INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                    owner TEXT NOT NULL,
                    task TEXT NOT NULL,
                    deadline TEXT,
                    priority TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open'
                );
                """
            )

    def save_meeting(self, report: MeetingReport, source_name: str = "") -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        report_json = json.dumps(report.model_dump(mode="json"), ensure_ascii=False)

        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO meetings (title, source_name, created_at, duration_s, summary, analyzer_mode, report_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.title,
                    source_name,
                    created_at,
                    report.duration_s,
                    report.summary,
                    report.analyzer_mode,
                    report_json,
                ),
            )
            meeting_id = int(cur.lastrowid)

            for item in report.action_items:
                conn.execute(
                    """
                    INSERT INTO tasks (meeting_id, owner, task, deadline, priority, timestamp, status)
                    VALUES (?, ?, ?, ?, ?, ?, 'open')
                    """,
                    (
                        meeting_id,
                        item.owner,
                        item.task,
                        item.deadline,
                        item.priority,
                        item.timestamp,
                    ),
                )

        record = self.get_meeting(meeting_id)
        assert record is not None
        return record

    def list_meetings(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT m.id, m.title, m.source_name, m.created_at, m.duration_s,
                       m.summary, m.analyzer_mode, m.report_json,
                       COUNT(t.id) AS task_count
                FROM meetings m
                LEFT JOIN tasks t ON t.meeting_id = m.id
                GROUP BY m.id
                ORDER BY m.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            report_data = json.loads(row["report_json"])
            results.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "source_name": row["source_name"],
                    "created_at": row["created_at"],
                    "duration_s": row["duration_s"],
                    "summary": row["summary"],
                    "analyzer_mode": row["analyzer_mode"],
                    "task_count": row["task_count"],
                    "decision_count": len(report_data.get("decisions", [])),
                    "risk_count": len(report_data.get("risks", [])),
                }
            )
        return results

    def get_meeting(self, meeting_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM meetings WHERE id = ?",
                (meeting_id,),
            ).fetchone()
            if row is None:
                return None

            task_rows = conn.execute(
                "SELECT id, owner, task, deadline, priority, timestamp, status FROM tasks WHERE meeting_id = ? ORDER BY id ASC",
                (meeting_id,),
            ).fetchall()

        report = MeetingReport.model_validate_json(row["report_json"])
        return {
            "id": row["id"],
            "title": row["title"],
            "source_name": row["source_name"],
            "created_at": row["created_at"],
            "duration_s": row["duration_s"],
            "summary": row["summary"],
            "analyzer_mode": row["analyzer_mode"],
            "report": report.model_dump(mode="json"),
            "tasks": [dict(t) for t in task_rows],
        }

    def list_tasks(self, meeting_id: int | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if meeting_id is None:
                rows = conn.execute(
                    "SELECT id, meeting_id, owner, task, deadline, priority, timestamp, status FROM tasks ORDER BY id DESC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, meeting_id, owner, task, deadline, priority, timestamp, status FROM tasks WHERE meeting_id = ? ORDER BY id ASC",
                    (meeting_id,),
                ).fetchall()
        return [dict(r) for r in rows]
