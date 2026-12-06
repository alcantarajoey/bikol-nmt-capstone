"""SQLite store for the "Report Inaccurate Translation" feedback button (edge cases for retraining).

CLI:  python -m bikol_nmt.db export feedback_for_retraining.csv
"""
import csv
import os
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone

DEFAULT_DB = os.environ.get("FEEDBACK_DB", "feedback.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    source_text TEXT NOT NULL,
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    model_output TEXT NOT NULL,
    suggested_correction TEXT,
    comment TEXT,
    confidence_score REAL
)"""


def _connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def add_feedback(source_text, source_lang, target_lang, model_output,
                 suggested_correction=None, comment=None, confidence_score=None, path=None):
    with closing(_connect(path or DEFAULT_DB)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO feedback (created_at, source_text, source_lang, target_lang, model_output,"
            " suggested_correction, comment, confidence_score) VALUES (?,?,?,?,?,?,?,?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), source_text, source_lang,
             target_lang, model_output, suggested_correction or None, comment or None, confidence_score))
        return cur.lastrowid


def list_feedback(path=None, only_corrected=False):
    q = "SELECT * FROM feedback" + (" WHERE suggested_correction IS NOT NULL" if only_corrected else "")
    with closing(_connect(path or DEFAULT_DB)) as conn:
        return [dict(r) for r in conn.execute(q + " ORDER BY id")]


def get_latest_correction(source_text, source_lang, target_lang, path=None):
    normalized_text = " ".join((source_text or "").split()).casefold()
    if not normalized_text:
        return None
    with closing(_connect(path or DEFAULT_DB)) as conn:
        rows = conn.execute(
            "SELECT source_text, suggested_correction FROM feedback "
            "WHERE source_lang = ? AND target_lang = ? "
            "AND suggested_correction IS NOT NULL "
            "AND TRIM(suggested_correction) != '' "
            "ORDER BY id DESC",
            (source_lang, target_lang),
        ).fetchall()
    for row in rows:
        stored_text = row["source_text"] if "source_text" in row.keys() else None
        if stored_text is not None:
            if " ".join(stored_text.split()).casefold() == normalized_text:
                return row["suggested_correction"].strip()
    return None


def export_csv(out_path, path=None, only_corrected=True):
    rows = list_feedback(path, only_corrected)
    fields = ["id", "created_at", "source_text", "source_lang", "target_lang", "model_output",
              "suggested_correction", "comment", "confidence_score"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        print(f"exported {export_csv(sys.argv[2])} corrected rows")
    else:
        print(__doc__)
