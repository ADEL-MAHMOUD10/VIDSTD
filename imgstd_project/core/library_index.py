"""
Multi-Video / Multi-Image SQLite FTS5 Library Index for IMGSTD & VIDSTD.
Indexes .vidstd and .imgstd semantic layers (scenes, tracked objects, OCR text,
and audio events) for sub-10ms BM25 search across large media collections
with zero extra dependencies (Python stdlib sqlite3 + FTS5).
"""

import os
import re
import sqlite3
import time
from typing import Any, Dict, List, Optional, Tuple

from .inspector import inspect_imgstd
from .video_codec import inspect_vidstd

SUPPORTED_EXTS = (".vidstd", ".imgstd")


def get_default_library_db_path() -> str:
    """Returns default SQLite FTS5 index path (~/.imgstd/library_fts.db or IMGSTD_LIBRARY_DB)."""
    env_db = os.environ.get("IMGSTD_LIBRARY_DB")
    if env_db:
        return os.path.abspath(env_db)
    return os.path.join(os.path.expanduser("~"), ".imgstd", "library_fts.db")


def _open_db(db_path: str) -> sqlite3.Connection:
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS indexed_files (
            file_path TEXT PRIMARY KEY,
            media_type TEXT NOT NULL,
            mtime REAL NOT NULL,
            size_bytes INTEGER NOT NULL,
            duration_sec REAL DEFAULT 0.0,
            indexed_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS media_fts USING fts5(
            file_path UNINDEXED,
            media_type UNINDEXED,
            layer UNINDEXED,
            ref_id UNINDEXED,
            time_range UNINDEXED,
            content,
            tokenize='unicode61'
        )
        """
    )
    return conn


def _extract_vidstd_entries(file_path: str) -> Tuple[float, List[Tuple[str, str, str, str]]]:
    """Returns `(duration_sec, [(layer, ref_id, time_range, content), ...])` for a `.vidstd` file."""
    insp = inspect_vidstd(file_path)
    meta = insp.get("video_metadata", {}) or {}
    try:
        dur = float(meta.get("duration_seconds", 0.0) or 0.0)
    except (TypeError, ValueError):
        dur = 0.0

    rows: List[Tuple[str, str, str, str]] = []
    for sc in insp.get("scenes", []) or []:
        ctx = str(sc.get("context", "") or "").strip()
        if ctx:
            rows.append(("SCENE", str(sc.get("scene_id", "")), str(sc.get("time", "")), ctx))

    for trk in insp.get("tracked_objects", []) or []:
        parts = [str(trk.get("class", "") or "").strip()]
        if trk.get("role"):
            parts.append(str(trk["role"]))
        if trk.get("path"):
            parts.append(str(trk["path"]))
        if trk.get("inside_of"):
            parts.append(f"inside {trk['inside_of']}")
        txt = " | ".join(p for p in parts if p)
        if txt:
            rows.append(("TRK", str(trk.get("track_id", "")), str(trk.get("time", "")), txt))

    for tx in insp.get("text_events", []) or []:
        t_val = str(tx.get("text", "") or "").strip()
        if t_val:
            rows.append(("TXT", str(tx.get("text_track_id", "")), str(tx.get("time", "")), t_val))

    for aud in insp.get("audio_events", []) or []:
        dom = str(aud.get("dominant", "") or "").strip()
        tags = str(aud.get("tags", "") or "").strip()
        txt = " | ".join(p for p in (dom, tags) if p)
        if txt:
            rows.append(("AUD_EVT", str(aud.get("audio_id", "")), str(aud.get("time", "")), txt))

    for trn in insp.get("transcript_segments", []) or []:
        t_val = str(trn.get("text", "") or "").strip()
        if t_val:
            rows.append(("TRANSCRIPT", str(trn.get("transcript_id", "")), str(trn.get("time", "")), t_val))

    return dur, rows


def _extract_imgstd_entries(file_path: str) -> Tuple[float, List[Tuple[str, str, str, str]]]:
    """Returns `(0.0, [(layer, ref_id, time_range, content), ...])` for an `.imgstd` file."""
    insp = inspect_imgstd(file_path)
    rows: List[Tuple[str, str, str, str]] = []
    desc = str(insp.get("scene_description") or insp.get("scene_summary") or "").strip()
    if desc:
        rows.append(("SCENE", "SCENE:001", "image", desc))

    for reg in insp.get("regions", []) or []:
        if not isinstance(reg, dict):
            continue
        cls_name = str(reg.get("class") or reg.get("name") or reg.get("label") or "").strip()
        attrs = str(reg.get("attributes") or "").strip()
        role = str(reg.get("role") or "").strip()
        txt = " | ".join(p for p in (cls_name, role, attrs) if p)
        if txt:
            rows.append(("OBJ", str(reg.get("id", reg.get("region_id", ""))), "image", txt))

    for tx in insp.get("texts", []) or []:
        if isinstance(tx, dict):
            t_val = str(tx.get("text", "") or "").strip()
            t_id = str(tx.get("id", ""))
        else:
            t_val = str(tx or "").strip()
            t_id = ""
        if t_val:
            rows.append(("TXT", t_id, "image", t_val))

    return 0.0, rows


def index_media_directory(
    root_dir: str,
    db_path: Optional[str] = None,
    recursive: bool = True,
) -> Dict[str, Any]:
    """
    Incrementally indexes `.vidstd` and `.imgstd` files under `root_dir` into SQLite FTS5.
    Skips unchanged files (same `mtime` and `size_bytes`) and prunes deleted files under `root_dir`.
    """
    t0 = time.perf_counter()
    abs_root = os.path.abspath(root_dir)
    if not os.path.isdir(abs_root):
        raise FileNotFoundError(f"Directory not found: {root_dir}")

    target_db = os.path.abspath(db_path or get_default_library_db_path())
    discovered: List[str] = []
    if recursive:
        for dirpath, _, filenames in os.walk(abs_root):
            for fn in filenames:
                if fn.lower().endswith(SUPPORTED_EXTS):
                    discovered.append(os.path.abspath(os.path.join(dirpath, fn)))
    else:
        for fn in os.listdir(abs_root):
            full = os.path.abspath(os.path.join(abs_root, fn))
            if os.path.isfile(full) and fn.lower().endswith(SUPPORTED_EXTS):
                discovered.append(full)

    discovered_set = set(discovered)
    indexed_count = 0
    skipped_count = 0
    removed_count = 0
    errors: List[Dict[str, str]] = []

    conn = _open_db(target_db)
    try:
        existing_rows = {
            row["file_path"]: (float(row["mtime"]), int(row["size_bytes"]))
            for row in conn.execute("SELECT file_path, mtime, size_bytes FROM indexed_files")
        }

        # Prune deleted files scoped strictly to abs_root
        to_remove: List[str] = []
        for ex_path in existing_rows:
            try:
                in_root = os.path.commonpath([abs_root, os.path.abspath(ex_path)]) == abs_root
            except ValueError:
                in_root = False
            if in_root and ex_path not in discovered_set:
                to_remove.append(ex_path)

        for rm_path in to_remove:
            conn.execute("DELETE FROM media_fts WHERE file_path = ?", (rm_path,))
            conn.execute("DELETE FROM indexed_files WHERE file_path = ?", (rm_path,))
            removed_count += 1

        now_ts = time.time()
        for f_path in discovered:
            try:
                st = os.stat(f_path)
            except OSError as exc:
                errors.append({"file_path": f_path, "error": str(exc)})
                continue

            prev = existing_rows.get(f_path)
            if prev is not None and abs(prev[0] - st.st_mtime) < 1e-6 and prev[1] == st.st_size:
                skipped_count += 1
                continue

            ext = os.path.splitext(f_path)[1].lower()
            media_type = "video" if ext == ".vidstd" else "image"
            try:
                if media_type == "video":
                    dur, entries = _extract_vidstd_entries(f_path)
                else:
                    dur, entries = _extract_imgstd_entries(f_path)
            except Exception as exc:
                errors.append({"file_path": f_path, "error": str(exc)})
                continue

            conn.execute("DELETE FROM media_fts WHERE file_path = ?", (f_path,))
            conn.executemany(
                """
                INSERT INTO media_fts (file_path, media_type, layer, ref_id, time_range, content)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [(f_path, media_type, layer, ref_id, tr, content) for layer, ref_id, tr, content in entries],
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO indexed_files (file_path, media_type, mtime, size_bytes, duration_sec, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (f_path, media_type, st.st_mtime, st.st_size, dur, now_ts),
            )
            indexed_count += 1

        conn.commit()
        total_entries = int(conn.execute("SELECT COUNT(*) FROM media_fts").fetchone()[0])
    finally:
        conn.close()

    return {
        "db_path": target_db,
        "root_dir": abs_root,
        "indexed_files": indexed_count,
        "skipped_unchanged": skipped_count,
        "removed_files": removed_count,
        "total_entries": total_entries,
        "errors": errors,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _safe_fts_query(raw_query: str) -> str:
    """Quotes individual tokens so user punctuation cannot trigger SQLite FTS5 syntax errors."""
    tokens = re.findall(r"[\w\u0600-\u06FF]+", raw_query, flags=re.UNICODE)
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens)


def search_media_library(
    query: str,
    db_path: Optional[str] = None,
    limit: int = 20,
    layer: Optional[str] = None,
    media_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs BM25-ranked SQLite FTS5 search across indexed `.vidstd` and `.imgstd` containers.
    """
    t0 = time.perf_counter()
    clean_q = str(query or "").strip()
    if not clean_q:
        raise ValueError("Search query must be a non-empty string.")

    eff_limit = max(1, min(200, int(limit)))
    target_db = os.path.abspath(db_path or get_default_library_db_path())
    if not os.path.isfile(target_db):
        return {
            "db_path": target_db,
            "query": clean_q,
            "results": [],
            "total_hits": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    where_clauses = ["media_fts MATCH ?"]
    params_base: List[Any] = []
    if layer:
        where_clauses.append("layer = ?")
        params_base.append(layer.strip().upper())
    if media_type:
        where_clauses.append("media_type = ?")
        params_base.append(media_type.strip().lower())

    where_sql = " AND ".join(where_clauses)
    sql = f"""
        SELECT file_path, media_type, layer, ref_id, time_range, content,
               bm25(media_fts) AS rank_score
        FROM media_fts
        WHERE {where_sql}
        ORDER BY rank_score ASC
        LIMIT ?
    """

    conn = _open_db(target_db)
    try:
        try:
            rows = conn.execute(sql, [clean_q, *params_base, eff_limit]).fetchall()
        except sqlite3.OperationalError:
            safe_q = _safe_fts_query(clean_q)
            if not safe_q:
                rows = []
            else:
                rows = conn.execute(sql, [safe_q, *params_base, eff_limit]).fetchall()
    finally:
        conn.close()

    results = [
        {
            "file_path": row["file_path"],
            "media_type": row["media_type"],
            "layer": row["layer"],
            "ref_id": row["ref_id"],
            "time_range": row["time_range"],
            "content": row["content"],
            "score": round(-float(row["rank_score"]), 4),
        }
        for row in rows
    ]
    return {
        "db_path": target_db,
        "query": clean_q,
        "results": results,
        "total_hits": len(results),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
