from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Optional

from src.api_errors import MediaToolMissingError

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def _get_media_binary(name: str) -> str:
    """Resolve ffmpeg/ffprobe binary from bundled _MEIPASS, exe dir, or system PATH."""
    exe_name = f"{name}.exe" if os.name == "nt" else name
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / exe_name)
        candidates.append(Path(meipass) / "bin" / exe_name)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / exe_name)
        candidates.append(exe_dir / "bin" / exe_name)
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return str(cand)
    return shutil.which(name) or name


def _subprocess_kwargs() -> dict:
    """Hide console windows for background ffmpeg/ffprobe calls on Windows."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


def _run_media(cmd: list[str], timeout: float) -> bool:
    """Run ffmpeg with a hard time limit so one broken video can never hang a worker."""
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            **_subprocess_kwargs(),
        )
    except subprocess.TimeoutExpired:
        return False
    except FileNotFoundError as exc:
        raise MediaToolMissingError("Không tìm thấy ffmpeg trên máy.") from exc
    return res.returncode == 0


def scan_video_folder(folder_path: str | Path, recursive: bool = False) -> list[Path]:
    """Scan a local directory for supported video files."""
    root = Path(folder_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Thư mục không tồn tại: {root}")

    iterator: Iterable[Path] = root.rglob("*") if recursive else root.iterdir()
    files = [
        p for p in iterator
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _probe_video(video_path: Path) -> tuple[float, bool]:
    """Return (duration_seconds, has_audio_stream) using ffprobe."""
    cmd = [
        _get_media_binary("ffprobe"),
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            check=True,
            timeout=30,
            **_subprocess_kwargs(),
        )
        data = json.loads(res.stdout or "{}")
        duration = float(data.get("format", {}).get("duration", 0.0) or 0.0)
        streams = data.get("streams", [])
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
        return duration, has_audio
    except FileNotFoundError as exc:
        raise MediaToolMissingError("Không tìm thấy ffprobe trên máy.") from exc
    except Exception:
        return 0.0, False


def extract_audio_and_frames(
    video_path: Path,
    temp_dir: Path,
    max_frames: int = 8,
    max_duration_seconds: Optional[float] = None,
    extract_audio: bool = True,
    extract_frames: bool = True,
) -> tuple[Optional[Path], list[Path], float]:
    """
    Extract audio (.mp3) and representative keyframes (.jpg) from a video.
    Prioritizes the first 3 seconds (Hook) and samples evenly across the rest.
    If max_duration_seconds is set and the video is longer, only processes the first N seconds.
    """
    temp_dir.mkdir(parents=True, exist_ok=True)
    duration, has_audio = _probe_video(video_path)
    is_trimmed = bool(
        max_duration_seconds is not None
        and max_duration_seconds > 0
        and duration > max_duration_seconds
    )
    effective_duration = float(max_duration_seconds) if is_trimmed else duration

    audio_path: Optional[Path] = None
    if extract_audio and has_audio:
        candidate_audio = temp_dir / "audio.mp3"
        cmd_audio = [
            _get_media_binary("ffmpeg"),
            "-y",
            "-i", str(video_path),
        ]
        if is_trimmed:
            cmd_audio.extend(["-t", f"{effective_duration:.2f}"])
        cmd_audio.extend([
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-b:a", "48k",
            str(candidate_audio),
        ])
        if _run_media(cmd_audio, timeout=120) and candidate_audio.exists() and candidate_audio.stat().st_size > 0:
            audio_path = candidate_audio
        else:
            # Báo lỗi thay vì trả None: None nghĩa là "video không có tiếng".
            raise RuntimeError(f"Không tách được audio từ {video_path.name}.")

    frame_paths: list[Path] = []
    if extract_frames:
        timestamps = _compute_frame_timestamps(effective_duration, max_frames=max_frames)
        for idx, ts in enumerate(timestamps):
            out_frame = temp_dir / f"frame_{idx:02d}.jpg"
            cmd_frame = [
                _get_media_binary("ffmpeg"),
                "-y",
                "-ss", f"{ts:.2f}",
                "-i", str(video_path),
                "-frames:v", "1",
                "-vf", "scale='min(768,iw)':-2",
                "-q:v", "4",
                str(out_frame),
            ]
            if _run_media(cmd_frame, timeout=60) and out_frame.exists() and out_frame.stat().st_size > 0:
                frame_paths.append(out_frame)

    return audio_path, frame_paths, duration


def trim_video_if_needed(
    video_path: Path,
    temp_dir: Path,
    max_duration_seconds: Optional[float] = None,
) -> tuple[Path, float, bool]:
    """
    If video duration exceeds max_duration_seconds, create a trimmed clip of the first
    max_duration_seconds in temp_dir. Returns (path_to_use, original_duration, was_trimmed).
    """
    try:
        duration, _ = _probe_video(video_path)
    except MediaToolMissingError:
        # Gemini đọc được video gốc, nên thiếu ffmpeg thì chỉ bỏ bước cắt ngắn.
        return video_path, 0.0, False
    if (
        max_duration_seconds is None
        or max_duration_seconds <= 0
        or duration <= max_duration_seconds
    ):
        return video_path, duration, False

    temp_dir.mkdir(parents=True, exist_ok=True)
    clipped_path = temp_dir / f"{video_path.stem}_clip.mp4"

    # Try fast stream copy first
    cmd_copy = [
        _get_media_binary("ffmpeg"),
        "-y",
        "-i", str(video_path),
        "-t", f"{max_duration_seconds:.2f}",
        "-c", "copy",
        "-movflags", "+faststart",
        str(clipped_path),
    ]
    if _run_media(cmd_copy, timeout=60) and clipped_path.exists() and clipped_path.stat().st_size > 0:
        return clipped_path, duration, True

    # Fallback to fast re-encode if stream copy fails for the container/codec
    cmd_encode = [
        _get_media_binary("ffmpeg"),
        "-y",
        "-i", str(video_path),
        "-t", f"{max_duration_seconds:.2f}",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-crf", "28",
        "-c:a", "aac",
        "-b:a", "64k",
        "-movflags", "+faststart",
        str(clipped_path),
    ]
    if _run_media(cmd_encode, timeout=300) and clipped_path.exists() and clipped_path.stat().st_size > 0:
        return clipped_path, duration, True

    return video_path, duration, False


def _compute_frame_timestamps(duration: float, max_frames: int) -> list[float]:
    """Compute timestamps emphasizing the 3s hook and covering the full video."""
    if max_frames <= 0:
        return []
    if duration <= 0:
        return [0.5]
    if duration <= 3.0:
        step = duration / max(1, min(max_frames, 3))
        return [round(min(duration - 0.1, i * step + 0.2), 2) for i in range(min(max_frames, 3))]

    hook_points = [0.4, 1.5, 2.7]
    if max_frames <= 3:
        return hook_points[:max_frames]

    remaining = max_frames - len(hook_points)
    span = max(0.5, duration - 3.2)
    step = span / (remaining + 1)
    body_points = [round(3.0 + (i + 1) * step, 2) for i in range(remaining)]
    return sorted(set(hook_points + body_points))


def sanitize_folder_name(name: str) -> str:
    """Sanitize a Vietnamese/English group name into a clean Windows-safe folder name."""
    cleaned = name.strip()
    cleaned = re.sub(r'[<>:"/\\|?*]+', " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip("._ ")
    return cleaned or "Chưa phân nhóm"


def _unique_destination(dest_dir: Path, filename: str) -> Path:
    """Avoid overwriting existing files when copying or moving videos."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _resolve_video_source(
    rec: dict,
    fallback_index: dict[str, Path] | None = None,
) -> Path | None:
    """Resolve an existing video file path from source_path, organized_path, or fallback_index."""
    for key in ("source_path", "organized_path"):
        raw = rec.get(key)
        if raw:
            candidate = Path(raw)
            if candidate.exists() and candidate.is_file():
                return candidate
    fname = rec.get("file_name")
    if fname and fallback_index and fname in fallback_index:
        return fallback_index[fname]
    return None


def organize_videos_by_group(
    records: list[dict],
    output_base_dir: str | Path,
    mode: str = "copy",
    group_field: str = "insight_group",
    group_fields: list[str] | None = None,
    fallback_source_dir: str | Path | None = None,
    stats_out: dict | None = None,
) -> dict[str, list[str]]:
    """
    Copy or move analyzed videos into nested subfolders named after group_fields
    (e.g. ['voice_language', 'insight_group'] -> <base>/<voice_language>/<insight_group>/file.mp4).
    Updates each record's 'organized_path' in-place and returns {relative_folder_path: [dest_paths]}.
    """
    fields = [f for f in (group_fields or [group_field]) if f]
    if not fields:
        fields = ["insight_group"]

    base = Path(output_base_dir).expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)

    fallback_index: dict[str, Path] | None = None
    if fallback_source_dir:
        fb_dir = Path(fallback_source_dir).expanduser()
        if fb_dir.exists() and fb_dir.is_dir():
            fallback_index = {
                p.name: p
                for p in fb_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
            }

    summary: dict[str, list[str]] = {}
    missing_files: list[str] = []
    org_errors: list[str] = []
    moved_or_copied = 0

    for rec in records:
        src = _resolve_video_source(rec, fallback_index=fallback_index)
        if src is None:
            missing_files.append(str(rec.get("file_name") or rec.get("source_path") or "(không rõ tên)"))
            continue

        # Refresh source_path in case it was resolved via fallback_source_dir
        rec["source_path"] = str(src)

        folder_parts = [
            sanitize_folder_name(str(rec.get(field) or "Chưa phân nhóm"))
            for field in fields
        ]
        target_dir = base.joinpath(*folder_parts)
        target_dir.mkdir(parents=True, exist_ok=True)

        dest = _unique_destination(target_dir, src.name)
        try:
            if mode == "move":
                shutil.move(str(src), str(dest))
                rec["source_path"] = str(dest)
            else:
                shutil.copy2(str(src), str(dest))
        except Exception as exc:
            org_errors.append(f"{src.name}: {exc}")
            continue

        rec["organized_path"] = str(dest)
        rel_folder = "/".join(folder_parts)
        summary.setdefault(rel_folder, []).append(str(dest))
        moved_or_copied += 1

    if stats_out is not None:
        stats_out["processed"] = moved_or_copied
        stats_out["missing_files"] = missing_files
        stats_out["errors"] = org_errors

    return summary
