from __future__ import annotations

import json
import sqlite3
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

_BASE_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent.parent
)
DEFAULT_DB_PATH = _BASE_DIR / "data" / "spy_analyzer.db"


@contextmanager
def get_connection(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                source_folder TEXT,
                output_folder TEXT,
                overall_summary TEXT,
                group_report_json TEXT,
                batch_name TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS api_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                used_ts REAL NOT NULL,
                usage_date TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_tokens INTEGER DEFAULT 0,
                output_tokens INTEGER DEFAULT 0,
                total_tokens INTEGER DEFAULT 0
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS videos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                batch_id INTEGER NOT NULL,
                file_name TEXT NOT NULL,
                source_path TEXT NOT NULL,
                organized_path TEXT,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                voice_language TEXT,
                text_language TEXT,
                insight_summary TEXT,
                insight_group TEXT,
                analyzed_at TEXT NOT NULL,
                FOREIGN KEY (batch_id) REFERENCES batches(id)
            )
            """
        )
        # Ensure new columns exist if migrating from an older DB file
        existing_batch_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(batches)").fetchall()
        }
        if "errors_json" not in existing_batch_cols:
            conn.execute("ALTER TABLE batches ADD COLUMN errors_json TEXT")
        if "batch_name" not in existing_batch_cols:
            conn.execute("ALTER TABLE batches ADD COLUMN batch_name TEXT")

        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(videos)").fetchall()
        }
        for col in ("voice_language", "text_language", "insight_summary", "insight_group"):
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE videos ADD COLUMN {col} TEXT")
        conn.commit()


def create_batch(
    provider: str,
    model: str,
    source_folder: str = "",
    output_folder: str = "",
    batch_name: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO batches (created_at, provider, model, source_folder, output_folder, batch_name)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (now, provider, model, source_folder, output_folder, batch_name.strip()),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_batch_name(
    batch_id: int,
    batch_name: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Update the user-defined name for an analysis batch."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE batches SET batch_name = ? WHERE id = ?",
            (batch_name.strip(), batch_id),
        )
        conn.commit()


def update_batch_report(
    batch_id: int,
    overall_summary: str,
    group_report: dict[str, Any],
    output_folder: Optional[str] = None,
    errors: Optional[list[str]] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    errors_payload = json.dumps(errors or [], ensure_ascii=False)
    with get_connection(db_path) as conn:
        if output_folder is not None:
            conn.execute(
                """
                UPDATE batches
                SET overall_summary = ?, group_report_json = ?, output_folder = ?, errors_json = ?
                WHERE id = ?
                """,
                (overall_summary, json.dumps(group_report, ensure_ascii=False), output_folder, errors_payload, batch_id),
            )
        else:
            conn.execute(
                """
                UPDATE batches
                SET overall_summary = ?, group_report_json = ?, errors_json = ?
                WHERE id = ?
                """,
                (overall_summary, json.dumps(group_report, ensure_ascii=False), errors_payload, batch_id),
            )
        conn.commit()


def update_batch_errors(
    batch_id: int,
    errors: list[str],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Persist per-video errors for a batch even if no videos succeeded."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE batches SET errors_json = ? WHERE id = ?",
            (json.dumps(errors, ensure_ascii=False), batch_id),
        )
        conn.commit()


def list_analyzed_file_names(
    source_folder: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> set[str]:
    """Return file names already analyzed in the DB (optionally scoped to source_folder)."""
    with get_connection(db_path) as conn:
        if source_folder:
            rows = conn.execute(
                """
                SELECT DISTINCT v.file_name
                FROM videos v
                JOIN batches b ON b.id = v.batch_id
                WHERE b.source_folder = ?
                """,
                (source_folder,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT DISTINCT file_name FROM videos").fetchall()
        return {r["file_name"] for r in rows if r["file_name"]}


def save_video_result(
    batch_id: int,
    record: dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO videos (
                batch_id, file_name, source_path, organized_path, provider, model,
                voice_language, text_language, insight_summary, insight_group, analyzed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                batch_id,
                record.get("file_name", ""),
                record.get("source_path", ""),
                record.get("organized_path", ""),
                record.get("provider", ""),
                record.get("model", ""),
                record.get("voice_language", ""),
                record.get("text_language", ""),
                record.get("insight_summary", ""),
                record.get("insight_group", ""),
                now,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def update_video_insight_group(
    video_id: int,
    insight_group: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE videos SET insight_group = ? WHERE id = ?",
            (insight_group, video_id),
        )
        conn.commit()


def update_video_organized_path(
    video_id: int,
    organized_path: str,
    source_path: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    with get_connection(db_path) as conn:
        if source_path is not None:
            conn.execute(
                "UPDATE videos SET organized_path = ?, source_path = ? WHERE id = ?",
                (organized_path, source_path, video_id),
            )
        else:
            conn.execute(
                "UPDATE videos SET organized_path = ? WHERE id = ?",
                (organized_path, video_id),
            )
        conn.commit()


def list_batches(db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM batches ORDER BY id DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def delete_batches(batch_ids: list[int], db_path: Path = DEFAULT_DB_PATH) -> int:
    """Delete the given batches and their associated video records."""
    unique_ids = sorted({int(bid) for bid in batch_ids})
    if not unique_ids:
        return 0
    placeholders = ", ".join("?" for _ in unique_ids)
    with get_connection(db_path) as conn:
        conn.execute(
            f"DELETE FROM videos WHERE batch_id IN ({placeholders})",
            unique_ids,
        )
        cur = conn.execute(
            f"DELETE FROM batches WHERE id IN ({placeholders})",
            unique_ids,
        )
        conn.commit()
        return int(cur.rowcount)


def merge_batches(
    batch_ids: list[int],
    merged_name: str = "",
    db_path: Path = DEFAULT_DB_PATH,
) -> tuple[int, int, int]:
    """
    Merge multiple batches into a single batch (keeping the most recent batch ID).
    Deduplicates videos by file_name (keeping the newest record) and deletes the other batches.
    Returns (target_batch_id, kept_video_count, removed_duplicate_count).
    """
    unique_ids = sorted({int(bid) for bid in batch_ids})
    if len(unique_ids) < 2:
        raise ValueError("Cần chọn ít nhất 2 đợt để gộp.")

    target_batch_id = unique_ids[-1]
    other_ids = [bid for bid in unique_ids if bid != target_batch_id]
    all_placeholders = ", ".join("?" for _ in unique_ids)
    other_placeholders = ", ".join("?" for _ in other_ids)

    with get_connection(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT id, file_name
            FROM videos
            WHERE batch_id IN ({all_placeholders})
            ORDER BY id DESC
            """,
            unique_ids,
        ).fetchall()

        seen_names: set[str] = set()
        keep_video_ids: list[int] = []
        dup_video_ids: list[int] = []
        for r in rows:
            fn = r["file_name"] or ""
            if fn and fn in seen_names:
                dup_video_ids.append(int(r["id"]))
            else:
                if fn:
                    seen_names.add(fn)
                keep_video_ids.append(int(r["id"]))

        if dup_video_ids:
            dup_ph = ", ".join("?" for _ in dup_video_ids)
            conn.execute(f"DELETE FROM videos WHERE id IN ({dup_ph})", dup_video_ids)

        if keep_video_ids:
            keep_ph = ", ".join("?" for _ in keep_video_ids)
            conn.execute(
                f"UPDATE videos SET batch_id = ? WHERE id IN ({keep_ph})",
                [target_batch_id, *keep_video_ids],
            )

        summary_msg = f"Đã gộp {len(unique_ids)} đợt ({len(keep_video_ids)} video)."
        if merged_name.strip():
            conn.execute(
                """
                UPDATE batches
                SET batch_name = ?, overall_summary = ?, group_report_json = NULL
                WHERE id = ?
                """,
                (merged_name.strip(), summary_msg, target_batch_id),
            )
        else:
            conn.execute(
                """
                UPDATE batches
                SET overall_summary = ?, group_report_json = NULL
                WHERE id = ?
                """,
                (summary_msg, target_batch_id),
            )

        conn.execute(
            f"DELETE FROM batches WHERE id IN ({other_placeholders})",
            other_ids,
        )
        conn.commit()

    return target_batch_id, len(keep_video_ids), len(dup_video_ids)


def query_videos(
    batch_id: Optional[int] = None,
    insight_group: Optional[str] = None,
    voice_language: Optional[str] = None,
    text_language: Optional[str] = None,
    search_text: Optional[str] = None,
    db_path: Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []

    if batch_id is not None:
        clauses.append("batch_id = ?")
        params.append(batch_id)
    if insight_group and insight_group != "Tất cả":
        clauses.append("insight_group = ?")
        params.append(insight_group)
    if voice_language and voice_language != "Tất cả":
        clauses.append("voice_language = ?")
        params.append(voice_language)
    if text_language and text_language != "Tất cả":
        clauses.append("text_language = ?")
        params.append(text_language)
    if search_text:
        like = f"%{search_text.strip()}%"
        clauses.append(
            "(file_name LIKE ? OR insight_summary LIKE ? OR insight_group LIKE ?)"
        )
        params.extend([like] * 3)

    sql = "SELECT * FROM videos"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY id DESC"

    with get_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


def log_api_usage(
    provider: str,
    model: str,
    prompt_tokens: int = 0,
    output_tokens: int = 0,
    total_tokens: int = 0,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """Record a single API request and its token counts for RPM/RPD/TPM tracking."""
    now_ts = time.time()
    today_str = datetime.now().strftime("%Y-%m-%d")
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO api_usage (used_ts, usage_date, provider, model, prompt_tokens, output_tokens, total_tokens)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_ts,
                today_str,
                provider,
                model,
                int(prompt_tokens or 0),
                int(output_tokens or 0),
                int(total_tokens or 0),
            ),
        )
        conn.commit()


def get_api_usage_stats(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    window_seconds: int = 60,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Return RPM (last window_seconds), TPM, RPD (today), and tokens_today."""
    cutoff_ts = time.time() - max(1, window_seconds)
    today_str = datetime.now().strftime("%Y-%m-%d")

    clauses: list[str] = []
    params: list[Any] = []
    if provider:
        clauses.append("provider = ?")
        params.append(provider)
    if model:
        clauses.append("model = ?")
        params.append(model)
    filter_sql = (" AND " + " AND ".join(clauses)) if clauses else ""

    with get_connection(db_path) as conn:
        row_min = conn.execute(
            f"""
            SELECT COUNT(*) AS reqs, COALESCE(SUM(total_tokens), 0) AS toks
            FROM api_usage
            WHERE used_ts >= ?{filter_sql}
            """,
            [cutoff_ts, *params],
        ).fetchone()
        row_day = conn.execute(
            f"""
            SELECT COUNT(*) AS reqs, COALESCE(SUM(total_tokens), 0) AS toks
            FROM api_usage
            WHERE usage_date = ?{filter_sql}
            """,
            [today_str, *params],
        ).fetchone()

    return {
        "rpm_used": int(row_min["reqs"]) if row_min else 0,
        "tpm_used": int(row_min["toks"]) if row_min else 0,
        "rpd_used": int(row_day["reqs"]) if row_day else 0,
        "tokens_today": int(row_day["toks"]) if row_day else 0,
    }
