"""SQLite-backed decode cache, split manifest ledger, and consent audit log.

Follows Blueprint page 9: cache each decode by (source_id, impairment_hash,
model_revision, window_start_ms, window_len_ms) so both downstream questions
('boxes' and 'gate') reuse cached transcripts and labeling compute is halved.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import CACHE_DB_PATH


class DecodeCacheStore:
    """Thread-safe SQLite store for cached decodes, run manifests, and speaker consent."""

    def __init__(self, db_path: Path = CACHE_DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS decode_cache (
                    source_id TEXT NOT NULL,
                    impairment_hash TEXT NOT NULL,
                    model_rev TEXT NOT NULL,
                    window_start_ms INTEGER NOT NULL,
                    window_len_ms INTEGER NOT NULL,
                    transcript TEXT NOT NULL,
                    parsed_boxes INTEGER,
                    parsed_gate INTEGER,
                    decode_ms REAL NOT NULL,
                    created_at INTEGER NOT NULL,
                    PRIMARY KEY (source_id, impairment_hash, model_rev, window_start_ms, window_len_ms)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiment_runs (
                    run_id TEXT PRIMARY KEY,
                    seed INTEGER NOT NULL,
                    n_calls INTEGER NOT NULL,
                    evidence_level TEXT NOT NULL,
                    before_acc REAL NOT NULL,
                    learned_acc REAL NOT NULL,
                    rule_acc REAL NOT NULL,
                    oracle_acc REAL NOT NULL,
                    split_sha256 TEXT,
                    metadata_json TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS speaker_consent (
                    anonymous_id TEXT PRIMARY KEY,
                    split_role TEXT NOT NULL,
                    consent_participation INTEGER NOT NULL DEFAULT 0,
                    consent_training INTEGER NOT NULL DEFAULT 0,
                    consent_redistribution INTEGER NOT NULL DEFAULT 0,
                    bilingual_cohort INTEGER NOT NULL DEFAULT 0,
                    notes TEXT DEFAULT '',
                    updated_at INTEGER NOT NULL
                )
                """
            )
            conn.commit()

    def get_decode(
        self,
        source_id: str,
        impairment_hash: str,
        model_rev: str,
        window_start_ms: int,
        window_len_ms: int,
    ) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM decode_cache
                WHERE source_id=? AND impairment_hash=? AND model_rev=?
                  AND window_start_ms=? AND window_len_ms=?
                """,
                (source_id, impairment_hash, model_rev, window_start_ms, window_len_ms),
            ).fetchone()
        return dict(row) if row else None

    def put_decode(
        self,
        source_id: str,
        impairment_hash: str,
        model_rev: str,
        window_start_ms: int,
        window_len_ms: int,
        transcript: str,
        parsed_boxes: Optional[int],
        parsed_gate: Optional[int],
        decode_ms: float = 0.0,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO decode_cache (
                    source_id, impairment_hash, model_rev, window_start_ms, window_len_ms,
                    transcript, parsed_boxes, parsed_gate, decode_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    source_id,
                    impairment_hash,
                    model_rev,
                    int(window_start_ms),
                    int(window_len_ms),
                    transcript,
                    parsed_boxes,
                    parsed_gate,
                    float(decode_ms),
                    int(time.time()),
                ),
            )
            conn.commit()

    def record_run(
        self,
        run_id: str,
        seed: int,
        n_calls: int,
        evidence_level: str,
        before_acc: float,
        learned_acc: float,
        rule_acc: float,
        oracle_acc: float,
        metadata: Dict[str, Any],
        split_sha256: Optional[str] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiment_runs (
                    run_id, seed, n_calls, evidence_level, before_acc,
                    learned_acc, rule_acc, oracle_acc, split_sha256,
                    metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(seed),
                    int(n_calls),
                    evidence_level,
                    float(before_acc),
                    float(learned_acc),
                    float(rule_acc),
                    float(oracle_acc),
                    split_sha256,
                    json.dumps(metadata),
                    int(time.time()),
                ),
            )
            conn.commit()

    def list_runs(self, limit: int = 15) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, seed, n_calls, evidence_level, before_acc, learned_acc, rule_acc, oracle_acc, split_sha256, created_at "
                "FROM experiment_runs ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            n_decodes = conn.execute("SELECT COUNT(*) FROM decode_cache").fetchone()[0]
            n_runs = conn.execute("SELECT COUNT(*) FROM experiment_runs").fetchone()[0]
            n_speakers = conn.execute("SELECT COUNT(*) FROM speaker_consent").fetchone()[0]
            avg_ms = conn.execute("SELECT COALESCE(AVG(decode_ms), 0.0) FROM decode_cache").fetchone()[0]
            n_redist = conn.execute(
                "SELECT COUNT(*) FROM speaker_consent WHERE consent_redistribution=1"
            ).fetchone()[0]
        return {
            "db_path": str(self.db_path),
            "cached_decodes": int(n_decodes),
            "recorded_runs": int(n_runs),
            "consent_records": int(n_speakers),
            "redistribution_authorized": int(n_redist),
            "avg_decode_ms": round(float(avg_ms), 2),
        }

    def close(self) -> None:
        return None
