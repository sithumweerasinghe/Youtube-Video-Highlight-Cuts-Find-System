"""MySQL / MariaDB persistence layer for the `video auto` database."""

from __future__ import annotations

import json
import re
from contextlib import contextmanager
from typing import Any, Iterator, Optional

import pymysql
from pymysql.cursors import DictCursor

from app.config import settings


def _quote_identifier(identifier: str) -> str:
    """Safely backtick-quote a MySQL identifier (supports spaces like `video auto`)."""
    cleaned = identifier.replace("`", "``")
    return f"`{cleaned}`"


def _db_name_sql() -> str:
    return _quote_identifier(settings.mysql_database)


@contextmanager
def get_connection(use_database: bool = True) -> Iterator[pymysql.connections.Connection]:
    """Open a utf8mb4 PyMySQL connection using `.env` settings."""
    conn = pymysql.connect(
        host=settings.mysql_host,
        port=settings.mysql_port,
        user=settings.mysql_user,
        password=settings.mysql_password,
        database=settings.mysql_database if use_database else None,
        charset="utf8mb4",
        cursorclass=DictCursor,
        autocommit=False,
    )
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Ensure the `video auto` database and required tables exist with utf8mb4 support."""
    db_ident = _db_name_sql()
    with get_connection(use_database=False) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"CREATE DATABASE IF NOT EXISTS {db_ident} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )
            cur.execute(
                f"ALTER DATABASE {db_ident} "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
            )

    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    youtube_id VARCHAR(32) NOT NULL,
                    video_url VARCHAR(512) NOT NULL,
                    title VARCHAR(512) NOT NULL,
                    channel VARCHAR(255) DEFAULT '',
                    duration_seconds INT NOT NULL DEFAULT 0,
                    thumbnail_url VARCHAR(512) DEFAULT '',
                    transcript_language VARCHAR(64) DEFAULT '',
                    transcript_source VARCHAR(64) DEFAULT '',
                    transcript_text MEDIUMTEXT,
                    hooks_json_path VARCHAR(512) DEFAULT '',
                    raw_hooks_json LONGTEXT,
                    full_video_path VARCHAR(512) DEFAULT '',
                    status VARCHAR(64) NOT NULL DEFAULT 'analyzed',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    UNIQUE KEY uq_youtube_id (youtube_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS wow_hooks (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    video_id INT NOT NULL,
                    hook_index INT NOT NULL,
                    start_time VARCHAR(16) NOT NULL,
                    end_time VARCHAR(16) NOT NULL,
                    start_seconds INT NOT NULL,
                    end_seconds INT NOT NULL,
                    duration_seconds INT NOT NULL,
                    wow_factor_en TEXT,
                    wow_factor_si TEXT,
                    hook_en TEXT,
                    hook_si TEXT,
                    summary_en TEXT,
                    summary_si TEXT,
                    caption_en TEXT,
                    caption_si TEXT,
                    confidence ENUM('high', 'medium', 'low') NOT NULL DEFAULT 'medium',
                    is_selected TINYINT(1) NOT NULL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    INDEX idx_wow_hooks_video (video_id),
                    CONSTRAINT fk_wow_hooks_video
                        FOREIGN KEY (video_id) REFERENCES videos(id)
                        ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS rendered_clips (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    video_id INT NOT NULL,
                    hook_id INT NOT NULL,
                    job_id VARCHAR(64) DEFAULT '',
                    aspect_ratio VARCHAR(16) NOT NULL DEFAULT '9:16',
                    crop_mode VARCHAR(32) NOT NULL DEFAULT 'smart_face',
                    caption_language VARCHAR(32) NOT NULL DEFAULT 'bilingual',
                    caption_style VARCHAR(32) NOT NULL DEFAULT 'bounce_pop',
                    caption_font VARCHAR(32) NOT NULL DEFAULT 'modern_sans',
                    bounce_animation TINYINT(1) NOT NULL DEFAULT 1,
                    show_hook_banner TINYINT(1) NOT NULL DEFAULT 0,
                    auto_cut_silence TINYINT(1) NOT NULL DEFAULT 1,
                    scene_detect TINYINT(1) NOT NULL DEFAULT 1,
                    raw_clip_path VARCHAR(512) DEFAULT '',
                    edited_clip_path VARCHAR(512) DEFAULT '',
                    duration_seconds FLOAT DEFAULT 0,
                    file_size_bytes BIGINT DEFAULT 0,
                    status VARCHAR(64) NOT NULL DEFAULT 'pending',
                    progress INT NOT NULL DEFAULT 0,
                    status_message VARCHAR(255) DEFAULT '',
                    error_message TEXT,
                    settings_json LONGTEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_clips_video (video_id),
                    INDEX idx_clips_hook (hook_id),
                    INDEX idx_clips_job (job_id),
                    CONSTRAINT fk_clips_video
                        FOREIGN KEY (video_id) REFERENCES videos(id)
                        ON DELETE CASCADE,
                    CONSTRAINT fk_clips_hook
                        FOREIGN KEY (hook_id) REFERENCES wow_hooks(id)
                        ON DELETE CASCADE
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    id VARCHAR(64) PRIMARY KEY,
                    video_id INT NULL,
                    job_type VARCHAR(64) NOT NULL,
                    status VARCHAR(32) NOT NULL DEFAULT 'queued',
                    progress INT NOT NULL DEFAULT 0,
                    message VARCHAR(512) DEFAULT '',
                    result_json LONGTEXT,
                    error_message TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                    INDEX idx_jobs_video (video_id)
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                """
            )

            # Safe lightweight migration for existing tables
            cur.execute("SHOW COLUMNS FROM rendered_clips LIKE 'caption_font'")
            if not cur.fetchone():
                cur.execute(
                    "ALTER TABLE rendered_clips "
                    "ADD COLUMN caption_font VARCHAR(32) NOT NULL DEFAULT 'modern_sans' AFTER caption_style"
                )


def _parse_ts(time_str: str) -> int:
    if not isinstance(time_str, str):
        return 0
    parts = [p for p in time_str.strip().split(":") if p != ""]
    if not parts or not all(re.fullmatch(r"\d+", p) for p in parts):
        return 0
    nums = [int(p) for p in parts]
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0]


def save_video_analysis(
    *,
    youtube_id: str,
    video_url: str,
    title: str,
    channel: str,
    duration_seconds: int,
    thumbnail_url: str,
    transcript_language: str,
    transcript_source: str,
    transcript_text: str,
    hooks_json_path: str,
    hooks_payload: dict[str, Any],
) -> int:
    """Insert or update a video and replace its extracted wow_hooks in MySQL."""
    raw_json = json.dumps(hooks_payload, ensure_ascii=False, indent=2)
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO videos (
                    youtube_id, video_url, title, channel, duration_seconds,
                    thumbnail_url, transcript_language, transcript_source,
                    transcript_text, hooks_json_path, raw_hooks_json, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'analyzed')
                ON DUPLICATE KEY UPDATE
                    video_url = VALUES(video_url),
                    title = VALUES(title),
                    channel = VALUES(channel),
                    duration_seconds = VALUES(duration_seconds),
                    thumbnail_url = VALUES(thumbnail_url),
                    transcript_language = VALUES(transcript_language),
                    transcript_source = VALUES(transcript_source),
                    transcript_text = VALUES(transcript_text),
                    hooks_json_path = VALUES(hooks_json_path),
                    raw_hooks_json = VALUES(raw_hooks_json),
                    status = 'analyzed'
                """,
                (
                    youtube_id,
                    video_url,
                    title[:512],
                    channel[:255],
                    int(duration_seconds or 0),
                    thumbnail_url[:512],
                    transcript_language[:64],
                    transcript_source[:64],
                    transcript_text,
                    hooks_json_path[:512],
                    raw_json,
                ),
            )
            cur.execute("SELECT id FROM videos WHERE youtube_id = %s", (youtube_id,))
            row = cur.fetchone()
            video_id = int(row["id"])

            cur.execute("DELETE FROM wow_hooks WHERE video_id = %s", (video_id,))

            hooks = hooks_payload.get("wow_hooks", [])
            for idx, hook in enumerate(hooks, start=1):
                start_str = str(hook.get("start", "00:00:00"))
                end_str = str(hook.get("end", "00:00:00"))
                start_sec = _parse_ts(start_str)
                end_sec = _parse_ts(end_str)
                dur_sec = int(hook.get("duration_seconds") or max(0, end_sec - start_sec))
                confidence = str(hook.get("confidence", "medium")).lower()
                if confidence not in ("high", "medium", "low"):
                    confidence = "medium"

                cur.execute(
                    """
                    INSERT INTO wow_hooks (
                        video_id, hook_index, start_time, end_time,
                        start_seconds, end_seconds, duration_seconds,
                        wow_factor_en, wow_factor_si, hook_en, hook_si,
                        summary_en, summary_si, caption_en, caption_si,
                        confidence, is_selected
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        video_id,
                        int(hook.get("id") or idx),
                        start_str,
                        end_str,
                        start_sec,
                        end_sec,
                        dur_sec,
                        hook.get("wow_factor_en", ""),
                        hook.get("wow_factor_si", ""),
                        hook.get("hook_en", ""),
                        hook.get("hook_si", ""),
                        hook.get("summary_en", ""),
                        hook.get("summary_si", ""),
                        hook.get("caption_en", ""),
                        hook.get("caption_si", ""),
                        confidence,
                        1 if idx <= 3 else 0,
                    ),
                )

    return video_id


def update_video_full_path(video_id: int, full_video_path: str) -> None:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE videos SET full_video_path = %s WHERE id = %s",
                (full_video_path[:512], video_id),
            )


def get_video(video_id: int) -> Optional[dict[str, Any]]:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM videos WHERE id = %s", (video_id,))
            video = cur.fetchone()
            if not video:
                return None
            cur.execute(
                "SELECT * FROM wow_hooks WHERE video_id = %s ORDER BY hook_index ASC, id ASC",
                (video_id,),
            )
            hooks = cur.fetchall()
            cur.execute(
                "SELECT * FROM rendered_clips WHERE video_id = %s ORDER BY created_at DESC, id DESC",
                (video_id,),
            )
            clips = cur.fetchall()
            video["hooks"] = hooks
            video["clips"] = clips
            return video


def list_videos(limit: int = 30) -> list[dict[str, Any]]:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT v.id, v.youtube_id, v.video_url, v.title, v.channel,
                       v.duration_seconds, v.thumbnail_url, v.transcript_language,
                       v.transcript_source, v.hooks_json_path, v.status, v.created_at,
                       (SELECT COUNT(*) FROM wow_hooks h WHERE h.video_id = v.id) AS hook_count,
                       (SELECT COUNT(*) FROM rendered_clips c WHERE c.video_id = v.id AND c.status = 'completed') AS clip_count
                FROM videos v
                ORDER BY v.updated_at DESC, v.id DESC
                LIMIT %s
                """,
                (limit,),
            )
            return list(cur.fetchall())


def delete_video(video_id: int) -> bool:
    """Delete a video and cascading hooks/rendered_clips from MySQL."""
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM videos WHERE id = %s", (video_id,))
            return cur.rowcount > 0


def get_hooks_by_ids(hook_ids: list[int]) -> list[dict[str, Any]]:
    if not hook_ids:
        return []
    placeholders = ",".join(["%s"] * len(hook_ids))
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT * FROM wow_hooks WHERE id IN ({placeholders}) ORDER BY hook_index ASC, id ASC",
                tuple(hook_ids),
            )
            return list(cur.fetchall())


def update_hook(hook_id: int, updates: dict[str, Any]) -> Optional[dict[str, Any]]:
    allowed = {
        "start_time",
        "end_time",
        "hook_en",
        "hook_si",
        "wow_factor_en",
        "wow_factor_si",
        "caption_en",
        "caption_si",
        "is_selected",
    }
    fields: dict[str, Any] = {k: v for k, v in updates.items() if k in allowed and v is not None}
    if "is_selected" in fields:
        fields["is_selected"] = 1 if fields["is_selected"] else 0

    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM wow_hooks WHERE id = %s", (hook_id,))
            existing = cur.fetchone()
            if not existing:
                return None

            start_str = fields.get("start_time", existing["start_time"])
            end_str = fields.get("end_time", existing["end_time"])
            start_sec = _parse_ts(start_str)
            end_sec = _parse_ts(end_str)
            if "start_time" in fields or "end_time" in fields:
                fields["start_seconds"] = start_sec
                fields["end_seconds"] = end_sec
                fields["duration_seconds"] = max(1, end_sec - start_sec)

            if fields:
                set_clause = ", ".join(f"{col} = %s" for col in fields.keys())
                values = list(fields.values()) + [hook_id]
                cur.execute(f"UPDATE wow_hooks SET {set_clause} WHERE id = %s", tuple(values))

            cur.execute("SELECT * FROM wow_hooks WHERE id = %s", (hook_id,))
            return cur.fetchone()


def create_job(job_id: str, job_type: str, video_id: Optional[int] = None, message: str = "") -> None:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO jobs (id, video_id, job_type, status, progress, message)
                VALUES (%s, %s, %s, 'running', 0, %s)
                """,
                (job_id, video_id, job_type, message[:512]),
            )


def update_job(
    job_id: str,
    *,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    message: Optional[str] = None,
    video_id: Optional[int] = None,
    result: Optional[dict[str, Any]] = None,
    error_message: Optional[str] = None,
) -> None:
    fields: dict[str, Any] = {}
    if status is not None:
        fields["status"] = status
    if progress is not None:
        fields["progress"] = max(0, min(100, int(progress)))
    if message is not None:
        fields["message"] = message[:512]
    if video_id is not None:
        fields["video_id"] = video_id
    if result is not None:
        fields["result_json"] = json.dumps(result, ensure_ascii=False)
    if error_message is not None:
        fields["error_message"] = error_message

    if not fields:
        return

    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            set_clause = ", ".join(f"{k} = %s" for k in fields.keys())
            cur.execute(f"UPDATE jobs SET {set_clause} WHERE id = %s", tuple(fields.values()) + (job_id,))


def get_job(job_id: str) -> Optional[dict[str, Any]]:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT * FROM jobs WHERE id = %s", (job_id,))
            row = cur.fetchone()
            if row and row.get("result_json"):
                try:
                    row["result"] = json.loads(row["result_json"])
                except json.JSONDecodeError:
                    row["result"] = None
            return row


def create_rendered_clip(
    *,
    video_id: int,
    hook_id: int,
    job_id: str,
    aspect_ratio: str,
    crop_mode: str,
    caption_language: str,
    caption_style: str,
    caption_font: str = "modern_sans",
    bounce_animation: bool,
    show_hook_banner: bool,
    auto_cut_silence: bool,
    scene_detect: bool,
    settings_dict: dict[str, Any],
) -> int:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO rendered_clips (
                    video_id, hook_id, job_id, aspect_ratio, crop_mode,
                    caption_language, caption_style, caption_font, bounce_animation,
                    show_hook_banner, auto_cut_silence, scene_detect,
                    status, progress, status_message, settings_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'queued', 0, 'Queued', %s)
                """,
                (
                    video_id,
                    hook_id,
                    job_id,
                    aspect_ratio,
                    crop_mode,
                    caption_language,
                    caption_style,
                    caption_font,
                    1 if bounce_animation else 0,
                    1 if show_hook_banner else 0,
                    1 if auto_cut_silence else 0,
                    1 if scene_detect else 0,
                    json.dumps(settings_dict, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)


def update_rendered_clip(clip_id: int, **fields: Any) -> None:
    allowed = {
        "raw_clip_path",
        "edited_clip_path",
        "duration_seconds",
        "file_size_bytes",
        "status",
        "progress",
        "status_message",
        "error_message",
    }
    filtered = {k: v for k, v in fields.items() if k in allowed}
    if not filtered:
        return
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            set_clause = ", ".join(f"{k} = %s" for k in filtered.keys())
            cur.execute(
                f"UPDATE rendered_clips SET {set_clause} WHERE id = %s",
                tuple(filtered.values()) + (clip_id,),
            )


def get_clip(clip_id: int) -> Optional[dict[str, Any]]:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.*, h.hook_index, h.hook_en, h.hook_si, h.wow_factor_en, h.wow_factor_si,
                       h.start_time, h.end_time, v.title AS video_title, v.youtube_id
                FROM rendered_clips c
                JOIN wow_hooks h ON h.id = c.hook_id
                JOIN videos v ON v.id = c.video_id
                WHERE c.id = %s
                """,
                (clip_id,),
            )
            return cur.fetchone()


def list_clips_for_job(job_id: str) -> list[dict[str, Any]]:
    with get_connection(use_database=True) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT c.*, h.hook_index, h.hook_en, h.hook_si, h.start_time, h.end_time
                FROM rendered_clips c
                JOIN wow_hooks h ON h.id = c.hook_id
                WHERE c.job_id = %s
                ORDER BY c.id ASC
                """,
                (job_id,),
            )
            return list(cur.fetchall())
