from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
import gzip
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from .reports import json_report


def _summary(report: dict) -> dict:
    return {
        "duration_s": report.get("signal", {}).get("duration_s"),
        "media_type": "video" if report.get("media", {}).get("video_streams") else "audio",
        "indicator_count": len(report.get("observations", [])),
        "tonal_count": len(report.get("candidates", [])),
        "input_context": report.get("input_context"),
        "demo_scenario": report.get("demo_scenario"),
    }


@dataclass(frozen=True)
class SavedAnalysis:
    id: str
    body: str
    label: str | None
    saved_at: str | None
    plot_blob: bytes | None

    def response(self) -> dict:
        plots = json.loads(gzip.decompress(self.plot_blob)) if self.plot_blob is not None else {}
        return {
            "id": self.id, "report": json.loads(self.body), "case_label": self.label,
            "saved_at": self.saved_at, "waveform": plots.get("waveform"),
            "spectrogram": plots.get("spectrogram"),
        }


class AnalysisStore:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(self.path)
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                connection.execute("CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, body TEXT NOT NULL)")
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS analysis_views (
                        id TEXT PRIMARY KEY REFERENCES reports(id) ON DELETE CASCADE,
                        saved_at TEXT NOT NULL,
                        case_label TEXT,
                        summary TEXT NOT NULL,
                        plots BLOB NOT NULL
                    )
                """)
                yield connection
        finally:
            connection.close()

    def save(self, report: dict, plots: dict, label: str | None) -> dict:
        body = json_report(report)
        compressed = gzip.compress(json.dumps(plots, separators=(",", ":"), allow_nan=False).encode("utf-8"), mtime=0)
        summary = json.dumps(_summary(report), separators=(",", ":"), allow_nan=False)
        identifier = str(uuid4())
        saved_at = datetime.now(UTC).isoformat(timespec="seconds")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute("INSERT INTO reports VALUES (?, ?)", (identifier, body))
            connection.execute("INSERT INTO analysis_views VALUES (?, ?, ?, ?, ?)",
                               (identifier, saved_at, label, summary, compressed))
        return {"id": identifier, "report": report, "case_label": label, "saved_at": saved_at, **plots}

    def list_page(self, limit: int, before: int | None) -> dict:
        if not self.path.is_file():
            return {"items": [], "next_before": None}
        with self._connection() as connection:
            rows = connection.execute("""
                SELECT reports.rowid AS cursor, reports.id, saved_at, case_label, summary,
                       CASE WHEN summary IS NULL THEN reports.body END AS legacy_body
                FROM reports LEFT JOIN analysis_views USING (id)
                WHERE reports.rowid < ?
                ORDER BY reports.rowid DESC
                LIMIT ?
            """, (before if before is not None else 2**63 - 1, limit + 1)).fetchall()
        entries = []
        for row in rows[:limit]:
            summary = json.loads(row["summary"]) if row["summary"] else _summary(json.loads(row["legacy_body"]))
            entries.append({
                "id": row["id"], "case_label": row["case_label"], "saved_at": row["saved_at"],
                "plots_available": row["summary"] is not None, **summary,
            })
        return {"items": entries, "next_before": rows[limit - 1]["cursor"] if len(rows) > limit else None}

    def get(self, identifier: str, *, include_plots=True) -> SavedAnalysis | None:
        if not self.path.is_file():
            return None
        with self._connection() as connection:
            row = connection.execute("""
                SELECT reports.id, reports.body, case_label, saved_at,
                       CASE WHEN ? THEN plots END AS plot_blob
                FROM reports LEFT JOIN analysis_views USING (id)
                WHERE reports.id = ?
            """, (include_plots, identifier)).fetchone()
        return SavedAnalysis(row["id"], row["body"], row["case_label"],
                             row["saved_at"], row["plot_blob"]) if row else None

    def delete(self, identifier: str) -> bool:
        if not self.path.is_file():
            return False
        with self._connection() as connection:
            deleted = connection.execute("DELETE FROM reports WHERE id = ?", (identifier,))
            return deleted.rowcount == 1
