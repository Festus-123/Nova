"""
Dedicated SQLite persistence (`nebula_qa.db`) for the QA Suite.

Isolated from `nebula_memory.db` and `nebula_history.db` so browser QA runs,
ingested PRDs, and learned selector/app notes never pollute user chat memory.
"""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import QA_SETTINGS


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class QADatabase:
    """Manages persistent QA documents, dedicated QA app memory, runs, and step traces."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = db_path or QA_SETTINGS.db_path
        self._ensure_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _ensure_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT,
                    source TEXT,
                    app_origin TEXT,
                    summary TEXT,
                    rules_json TEXT,
                    edge_cases_json TEXT,
                    exploratory_goals_json TEXT,
                    raw_excerpt TEXT,
                    created_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_app_memory (
                    memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_origin TEXT NOT NULL,
                    category TEXT NOT NULL,
                    key_name TEXT NOT NULL,
                    value_text TEXT NOT NULL,
                    confidence INTEGER DEFAULT 5,
                    updated_at TEXT NOT NULL,
                    UNIQUE(app_origin, category, key_name)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_runs (
                    run_id TEXT PRIMARY KEY,
                    worker_id TEXT,
                    test_id TEXT,
                    row_number INTEGER,
                    sheet_tab TEXT,
                    mode TEXT NOT NULL,
                    goal TEXT,
                    app_origin TEXT,
                    status TEXT NOT NULL,
                    verdict TEXT,
                    trace_path TEXT,
                    sheet_synced INTEGER DEFAULT 0,
                    summary TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS qa_steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    tab_index INTEGER DEFAULT 0,
                    action TEXT NOT NULL,
                    target TEXT,
                    value TEXT,
                    assert_op TEXT,
                    rationale TEXT,
                    expected_change TEXT,
                    exec_status TEXT,
                    exec_detail TEXT,
                    url TEXT,
                    verification_passed INTEGER,
                    checked_criteria TEXT,
                    retry_count INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(qa_runs)").fetchall()
            }
            if "sheet_tab" not in cols:
                conn.execute("ALTER TABLE qa_runs ADD COLUMN sheet_tab TEXT")
                conn.commit()

    # ------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------

    def save_document(
        self,
        *,
        doc_id: str,
        title: str,
        source: str,
        app_origin: str,
        summary: str,
        rules: List[str],
        edge_cases: List[str],
        exploratory_goals: List[str],
        raw_excerpt: str,
    ) -> Dict[str, Any]:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO qa_documents (
                    doc_id, title, source, app_origin, summary,
                    rules_json, edge_cases_json, exploratory_goals_json,
                    raw_excerpt, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    title,
                    source,
                    app_origin,
                    summary,
                    json.dumps(rules),
                    json.dumps(edge_cases),
                    json.dumps(exploratory_goals),
                    raw_excerpt[:12000],
                    now,
                ),
            )
            conn.commit()
        return self.get_document(doc_id) or {}

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM qa_documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        if not row:
            return None
        return {
            "docId": row["doc_id"],
            "title": row["title"],
            "source": row["source"],
            "appOrigin": row["app_origin"],
            "summary": row["summary"],
            "rules": json.loads(row["rules_json"] or "[]"),
            "edgeCases": json.loads(row["edge_cases_json"] or "[]"),
            "exploratoryGoals": json.loads(row["exploratory_goals_json"] or "[]"),
            "rawExcerpt": row["raw_excerpt"] or "",
            "createdAt": row["created_at"],
        }

    def list_documents(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, source, app_origin, summary, created_at FROM qa_documents ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------
    # Dedicated QA App Memory (isolated from user memory.py)
    # ------------------------------------------------------------

    def save_app_memory(
        self,
        *,
        app_origin: str,
        category: str,
        key_name: str,
        value_text: str,
        confidence: int = 7,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_app_memory (app_origin, category, key_name, value_text, confidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(app_origin, category, key_name)
                DO UPDATE SET value_text = excluded.value_text,
                              confidence = excluded.confidence,
                              updated_at = excluded.updated_at
                """,
                (app_origin or "global", category, key_name, value_text, confidence, now),
            )
            conn.commit()

    def get_app_memories(self, app_origin: str, limit: int = 25) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT app_origin, category, key_name, value_text, confidence, updated_at
                FROM qa_app_memory
                WHERE app_origin IN (?, 'global')
                ORDER BY confidence DESC, updated_at DESC
                LIMIT ?
                """,
                (app_origin or "global", limit),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------
    # Runs & Step Audit Trail
    # ------------------------------------------------------------

    def create_run(
        self,
        *,
        run_id: str,
        worker_id: str,
        mode: str,
        goal: str,
        app_origin: str = "global",
        test_id: Optional[str] = None,
        row_number: Optional[int] = None,
        sheet_tab: Optional[str] = None,
    ) -> None:
        now = _now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_runs (
                    run_id, worker_id, test_id, row_number, sheet_tab, mode, goal, app_origin,
                    status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'RUNNING', ?, ?)
                """,
                (
                    run_id,
                    worker_id,
                    test_id,
                    row_number,
                    sheet_tab,
                    mode,
                    goal,
                    app_origin,
                    now,
                    now,
                ),
            )
            conn.commit()

    def update_run(
        self,
        run_id: str,
        *,
        status: Optional[str] = None,
        verdict: Optional[str] = None,
        trace_path: Optional[str] = None,
        sheet_synced: Optional[bool] = None,
        summary: Optional[str] = None,
    ) -> None:
        fields = ["updated_at = ?"]
        values: List[Any] = [_now_iso()]
        if status is not None:
            fields.append("status = ?")
            values.append(status)
        if verdict is not None:
            fields.append("verdict = ?")
            values.append(verdict)
        if trace_path is not None:
            fields.append("trace_path = ?")
            values.append(trace_path)
        if sheet_synced is not None:
            fields.append("sheet_synced = ?")
            values.append(1 if sheet_synced else 0)
        if summary is not None:
            fields.append("summary = ?")
            values.append(summary)

        values.append(run_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE qa_runs SET {', '.join(fields)} WHERE run_id = ?", values)
            conn.commit()

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM qa_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            steps = conn.execute(
                "SELECT * FROM qa_steps WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
        data = dict(row)
        data["steps"] = [dict(s) for s in steps]
        return data

    def record_proposed_step(
        self,
        *,
        run_id: str,
        step_id: str,
        step_index: int,
        tab_index: int,
        action: str,
        target: Optional[str],
        value: Optional[str],
        assert_op: Optional[str],
        rationale: str = "",
        expected_change: str = "",
        retry_count: int = 0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO qa_steps (
                    run_id, step_id, step_index, tab_index, action, target, value,
                    assert_op, rationale, expected_change, retry_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_id,
                    step_index,
                    tab_index,
                    action,
                    target,
                    value,
                    assert_op,
                    rationale,
                    expected_change,
                    retry_count,
                    _now_iso(),
                ),
            )
            conn.commit()

    def update_step_execution(
        self,
        *,
        run_id: str,
        step_id: str,
        exec_status: str,
        exec_detail: str,
        url: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE qa_steps
                SET exec_status = ?, exec_detail = ?, url = ?
                WHERE run_id = ? AND step_id = ?
                """,
                (exec_status, exec_detail, url, run_id, step_id),
            )
            conn.commit()

    def update_step_verification(
        self,
        *,
        run_id: str,
        step_id: str,
        passed: bool,
        checked_criteria: str,
        retry_count: int,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE qa_steps
                SET verification_passed = ?, checked_criteria = ?, retry_count = ?
                WHERE run_id = ? AND step_id = ?
                """,
                (1 if passed else 0, checked_criteria, retry_count, run_id, step_id),
            )
            conn.commit()

    def get_run_steps(self, run_id: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM qa_steps WHERE run_id = ? ORDER BY id ASC", (run_id,)
            ).fetchall()
        return [dict(r) for r in rows]
