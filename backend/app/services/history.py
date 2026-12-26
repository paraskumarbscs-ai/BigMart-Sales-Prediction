"""SQLite-backed prediction history service for session and API persistence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


class PredictionHistoryService:
    """Stores single and bulk prediction history entries in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    item_type TEXT NOT NULL,
                    item_mrp REAL NOT NULL,
                    outlet_identifier TEXT NOT NULL,
                    outlet_type TEXT NOT NULL,
                    decision_tree_sales REAL NOT NULL,
                    adaboost_sales REAL NOT NULL,
                    recommended_model TEXT NOT NULL,
                    input_payload TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def add_record(
        self,
        source: str,
        item_type: str,
        item_mrp: float,
        outlet_identifier: str,
        outlet_type: str,
        decision_tree_sales: float,
        adaboost_sales: float,
        recommended_model: str,
        input_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        timestamp = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO prediction_history (
                    timestamp, source, item_type, item_mrp, outlet_identifier,
                    outlet_type, decision_tree_sales, adaboost_sales,
                    recommended_model, input_payload
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    source,
                    item_type,
                    float(item_mrp),
                    outlet_identifier,
                    outlet_type,
                    float(decision_tree_sales),
                    float(adaboost_sales),
                    recommended_model,
                    json.dumps(input_payload),
                ),
            )
            conn.commit()
            record_id = int(cursor.lastrowid)

        return {
            "id": record_id,
            "timestamp": timestamp,
            "source": source,
            "item_type": item_type,
            "item_mrp": float(item_mrp),
            "outlet_identifier": outlet_identifier,
            "outlet_type": outlet_type,
            "decision_tree_sales": float(decision_tree_sales),
            "adaboost_sales": float(adaboost_sales),
            "recommended_model": recommended_model,
            "input_payload": input_payload,
        }

    def list_records(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, timestamp, source, item_type, item_mrp, outlet_identifier,
                       outlet_type, decision_tree_sales, adaboost_sales,
                       recommended_model, input_payload
                FROM prediction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "source": row["source"],
                    "item_type": row["item_type"],
                    "item_mrp": row["item_mrp"],
                    "outlet_identifier": row["outlet_identifier"],
                    "outlet_type": row["outlet_type"],
                    "decision_tree_sales": row["decision_tree_sales"],
                    "adaboost_sales": row["adaboost_sales"],
                    "recommended_model": row["recommended_model"],
                    "input_payload": json.loads(row["input_payload"]),
                }
            )
        return results

    def clear_records(self) -> int:
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM prediction_history")
            conn.commit()
            return int(cursor.rowcount)
