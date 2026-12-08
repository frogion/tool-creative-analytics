from __future__ import annotations

import base64
import json
import random
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, create_model

from src.database import log_api_usage
from src.models import BatchInsightReport, DynamicInsightGroup, VideoAnalysis
from src.video_utils import extract_audio_and_frames, trim_video_if_needed


def _record_gemini_usage(model: str, response=None) -> None:
    try:
        usage = getattr(response, "usage_metadata", None) if response is not None else None
        prompt_t = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_t = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_t = int(getattr(usage, "total_token_count", 0) or (prompt_t + output_t))
        log_api_usage("Google Gemini", model, prompt_t, output_t, total_t)
    except Exception:
        pass


def _record_openai_usage(model: str, resp=None) -> None:
    try:
        usage = getattr(resp, "usage", None) if resp is not None else None
        prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_t = int(getattr(usage, "completion_tokens", 0) or 0)
        total_t = int(getattr(usage, "total_tokens", 0) or (prompt_t + output_t))
        log_api_usage("OpenAI", model, prompt_t, output_t, total_t)
    except Exception:
        pass

ALL_SCAN_TARGETS = ("voice", "text", "insight")
_TARGET_TO_FIELD = {
    "voice": "voice_language",
    "text": "text_language",
    "insight": "insight_summary",
}
_PROMPT_TASKS = {
    "voice": (
        "Xác định chính xác ngôn ngữ của giọng nói (voice_language) trong video. "
        "Nếu chỉ có nhạc/hiệu ứng thì ghi 'Không có voice'."
    ),
    "text": (
        "Xác định chính xác ngôn ngữ CHÍNH của chữ/phụ đề nội dung trên màn hình (text_language):\n"
        "   - BỎ QUA hoàn toàn logo, watermark, tên thương hiệu/tài khoản đứng yên ở góc hoặc viền màn hình.\n"
        "   - Chỉ xét ngôn ngữ của phụ đề (subtitle), tiêu đề/hook, hoặc chữ truyền tải nội dung quảng cáo chính.\n"
        "   - Nếu có nhiều lớp chữ nội dung, hãy chọn ngôn ngữ xuất hiện chủ đạo nhất (ưu tiên phụ đề/thông điệp chính).\n"
        "   - Nếu video chỉ có logo/watermark hoặc không có chữ nội dung nào thì ghi 'Không có text'."
    ),
    "insight": (
        "Viết ngắn gọn 1-2 câu tiếng Việt (insight_summary) mô tả nội dung chính và insight thực tế "
        "của video (video nói về cái gì, đánh vào tâm lý/góc tiếp cận nào)."
    ),
}


def normalize_scan_targets(scan_targets: Iterable[str] | None) -> list[str]:
    """Normalize and validate requested scan targets in canonical order."""
    if scan_targets is None:
        return list(ALL_SCAN_TARGETS)
    selected = {t for t in scan_targets if t in _TARGET_TO_FIELD}
    if not selected:
        raise ValueError("Phải chọn ít nhất một mục cần quét (voice, text hoặc insight).")
    return [t for t in ALL_SCAN_TARGETS if t in selected]


def build_analysis_schema(scan_targets: Iterable[str] | None) -> type[BaseModel]:
    """Return VideoAnalysis or a partial Pydantic model with only the requested fields."""
    targets = normalize_scan_targets(scan_targets)
    if targets == list(ALL_SCAN_TARGETS):
        return VideoAnalysis
    fields = {
        _TARGET_TO_FIELD[t]: (str, VideoAnalysis.model_fields[_TARGET_TO_FIELD[t]])
        for t in targets
    }
    return create_model("PartialVideoAnalysis", **fields)


def build_video_system_prompt(scan_targets: Iterable[str] | None) -> str:
    """Build a focused system prompt covering only the requested scan targets."""
    targets = normalize_scan_targets(scan_targets)
    lines = [
        "Bạn là chuyên gia phân tích video quảng cáo đa ngôn ngữ.",
        f"Với mỗi video được cung cấp, hãy thực hiện ĐÚNG {len(targets)} việc đơn giản sau:",
    ]
    for idx, target in enumerate(targets, start=1):
        lines.append(f"{idx}. {_PROMPT_TASKS[target]}")
    lines.append("Không cần chép lại hay dịch nguyên văn lời thoại hoặc chữ trên màn hình.")
    return "\n".join(lines)


def _to_video_analysis(parsed: BaseModel) -> VideoAnalysis:
    if isinstance(parsed, VideoAnalysis):
        return parsed
    data = parsed.model_dump()
    return VideoAnalysis(
        voice_language=data.get("voice_language", ""),
        text_language=data.get("text_language", ""),
        insight_summary=data.get("insight_summary", ""),
    )


_WHISPER_LANG_TO_VI = {
    "english": "Tiếng Anh",
    "vietnamese": "Tiếng Việt",
    "chinese": "Tiếng Trung",
    "mandarin": "Tiếng Trung",
    "japanese": "Tiếng Nhật",
    "korean": "Tiếng Hàn",
    "thai": "Tiếng Thái",
    "indonesian": "Tiếng Indonesia",
    "malay": "Tiếng Mã Lai",
    "spanish": "Tiếng Tây Ban Nha",
    "french": "Tiếng Pháp",
    "german": "Tiếng Đức",
    "portuguese": "Tiếng Bồ Đào Nha",
    "russian": "Tiếng Nga",
    "arabic": "Tiếng Ả Rập",
    "hindi": "Tiếng Hindi",
    "italian": "Tiếng Ý",
    "turkish": "Tiếng Thổ Nhĩ Kỳ",
    "filipino": "Tiếng Philippines",
    "tagalog": "Tiếng Philippines",
    "dutch": "Tiếng Hà Lan",
    "polish": "Tiếng Ba Lan",
}

_INLINE_AUDIO_MAX_BYTES = 18 * 1024 * 1024
_VOICE_ONLY_MAX_DURATION = 30.0


def _effective_max_duration(targets: list[str], max_duration_seconds: float | None) -> float | None:
    """Cap duration to 30s when only voice language is requested and trimming is enabled."""
    if targets == ["voice"] and max_duration_seconds is not None and max_duration_seconds > 0:
        return min(max_duration_seconds, _VOICE_ONLY_MAX_DURATION)
    return max_duration_seconds


def _resolve_whisper_voice_only(tr: object) -> str | None:
    """
    Resolve voice_language directly from Whisper verbose_json output when unambiguous.
    Returns None if fallback to LLM is needed.
    """
    transcript = (getattr(tr, "text", "") or "").strip()
    if not transcript:
        return "Không có voice"

    segments = getattr(tr, "segments", None) or []
    if segments and len(transcript) < 15:
        probs = [
            float(getattr(s, "no_speech_prob", 0.0) if not isinstance(s, dict) else s.get("no_speech_prob", 0.0))
            for s in segments
        ]
        if probs and all(p > 0.85 for p in probs):
            return "Không có voice"

    lang_key = (getattr(tr, "language", "") or "").strip().lower()
    return _WHISPER_LANG_TO_VI.get(lang_key)


def _encode_image_b64(image_path: Path) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def analyze_video_openai(
    video_path: Path,
    api_key: str,
    model: str = "gpt-4o-mini",
    max_frames: int = 8,
    max_duration_seconds: float | None = 90.0,
    scan_targets: Iterable[str] | None = None,
    rate_limiter: "RateLimiter | None" = None,
    stop_event: threading.Event | None = None,
) -> VideoAnalysis:
    from openai import OpenAI

    targets = normalize_scan_targets(scan_targets)
    voice_only = targets == ["voice"]
    effective_max_dur = _effective_max_duration(targets, max_duration_seconds)
    need_audio = ("voice" in targets) or ("insight" in targets)
    need_frames = ("text" in targets) or ("insight" in targets)
    schema = build_analysis_schema(targets)
    system_prompt = build_video_system_prompt(targets)

    client = OpenAI(api_key=api_key)
    with tempfile.TemporaryDirectory() as tmp:
        audio_path, frame_paths, duration = extract_audio_and_frames(
            video_path,
            Path(tmp),
            max_frames=max_frames,
            max_duration_seconds=effective_max_dur,
            extract_audio=need_audio,
            extract_frames=need_frames,
        )

        if voice_only and audio_path is None:
            return VideoAnalysis(voice_language="Không có voice")

        transcript_hint = ""
        detected_whisper_lang = ""
        if need_audio and audio_path is not None:
            if stop_event and stop_event.is_set():
                raise InterruptedError("Đã dừng theo yêu cầu.")
            if rate_limiter:
                rate_limiter.acquire(stop_event=stop_event)
            with open(audio_path, "rb") as af:
                tr = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=af,
                    response_format="verbose_json",
                )
                if voice_only:
                    direct_lang = _resolve_whisper_voice_only(tr)
                    if direct_lang is not None:
                        return VideoAnalysis(voice_language=direct_lang)
                detected_whisper_lang = getattr(tr, "language", "") or ""
                transcript_hint = (getattr(tr, "text", "") or "").strip()

        duration_note = f"thời lượng ~{duration:.1f}s"
        if effective_max_dur and effective_max_dur > 0 and duration > effective_max_dur:
            duration_note = f"tổng ~{duration:.1f}s, trích xuất {effective_max_dur:.0f}s đầu"

        text_lines = [f"Tên file: {video_path.name} ({duration_note})"]
        if need_audio:
            text_lines.append(
                f"Ngôn ngữ audio Whisper gợi ý: {detected_whisper_lang or 'Không rõ / Không có voice'}"
            )
            text_lines.append(
                f"Nội dung audio tham khảo: {transcript_hint[:1200] if transcript_hint else '(Không có lời thoại)'}"
            )
        text_lines.append("")
        text_lines.append("Hãy phân tích dữ liệu video kèm theo và trả về kết quả theo đúng JSON schema.")

        user_content: list[dict] = [{"type": "text", "text": "\n".join(text_lines)}]

        for fp in frame_paths:
            b64 = _encode_image_b64(fp)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{b64}",
                        "detail": "high",
                    },
                }
            )

        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã dừng theo yêu cầu.")
        if rate_limiter:
            rate_limiter.acquire(stop_event=stop_event)
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            response_format=schema,
            temperature=0.2,
        )
        _record_openai_usage(model, resp)
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI không trả về dữ liệu JSON hợp lệ.")
        return _to_video_analysis(parsed)


def analyze_video_gemini(
    video_path: Path,
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
    max_duration_seconds: float | None = 90.0,
    scan_targets: Iterable[str] | None = None,
    rate_limiter: "RateLimiter | None" = None,
    stop_event: threading.Event | None = None,
) -> VideoAnalysis:
    from google import genai
    from google.genai import types

    targets = normalize_scan_targets(scan_targets)
    voice_only = targets == ["voice"]
    effective_max_dur = _effective_max_duration(targets, max_duration_seconds)
    schema = build_analysis_schema(targets)
    system_prompt = build_video_system_prompt(targets)

    client = genai.Client(api_key=api_key)
    with tempfile.TemporaryDirectory() as tmp:
        if voice_only:
            audio_path, _, _ = extract_audio_and_frames(
                video_path,
                Path(tmp),
                max_frames=0,
                max_duration_seconds=effective_max_dur,
                extract_audio=True,
                extract_frames=False,
            )
            if audio_path is None:
                return VideoAnalysis(voice_language="Không có voice")

            audio_bytes = audio_path.read_bytes()
            prompt = (
                f"{system_prompt}\n\n"
                f"Hãy nghe đoạn audio từ video '{video_path.name}' và trả về kết quả theo đúng JSON schema."
            )
            if len(audio_bytes) <= _INLINE_AUDIO_MAX_BYTES:
                if stop_event and stop_event.is_set():
                    raise InterruptedError("Đã dừng theo yêu cầu.")
                if rate_limiter:
                    rate_limiter.acquire(stop_event=stop_event)
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        types.Part.from_bytes(data=audio_bytes, mime_type="audio/mp3"),
                        prompt,
                    ],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=schema,
                        temperature=0.2,
                    ),
                )
                _record_gemini_usage(model, response)
                if not response.text:
                    raise ValueError("Gemini trả về nội dung rỗng.")
                return _to_video_analysis(schema.model_validate_json(response.text))

            upload_source = audio_path
            orig_duration = 0.0
            was_trimmed = False
        else:
            upload_source, orig_duration, was_trimmed = trim_video_if_needed(
                video_path, Path(tmp), max_duration_seconds=effective_max_dur
            )

        uploaded = client.files.upload(file=str(upload_source))
        try:
            deadline = time.time() + 180
            while time.time() < deadline:
                if stop_event and stop_event.is_set():
                    raise InterruptedError("Đã dừng theo yêu cầu.")
                file_info = client.files.get(name=uploaded.name)
                state_name = getattr(file_info.state, "name", str(file_info.state))
                if state_name == "ACTIVE":
                    break
                if state_name == "FAILED":
                    raise RuntimeError(f"Gemini xử lý file thất bại: {video_path.name}")
                if stop_event:
                    if stop_event.wait(2):
                        raise InterruptedError("Đã dừng theo yêu cầu.")
                else:
                    time.sleep(2)
            else:
                raise TimeoutError(f"Quá thời gian chờ Gemini xử lý file: {video_path.name}")

            trim_note = (
                f" (Đây là {effective_max_dur:.0f}s đầu được cắt từ video gốc dài ~{orig_duration:.0f}s.)"
                if was_trimmed and effective_max_dur
                else ""
            )
            media_label = "đoạn audio từ video" if voice_only else "video"
            action_label = "nghe" if voice_only else "xem và nghe"
            prompt = (
                f"{system_prompt}\n\n"
                f"Hãy {action_label} {media_label} '{video_path.name}'{trim_note}, sau đó trả về kết quả theo đúng JSON schema."
            )
            if stop_event and stop_event.is_set():
                raise InterruptedError("Đã dừng theo yêu cầu.")
            if rate_limiter:
                rate_limiter.acquire(stop_event=stop_event)
            response = client.models.generate_content(
                model=model,
                contents=[uploaded, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.2,
                ),
            )
            _record_gemini_usage(model, response)
            if not response.text:
                raise ValueError("Gemini trả về nội dung rỗng.")
            return _to_video_analysis(schema.model_validate_json(response.text))
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass


class RateLimiter:
    """Thread-safe RPM rate limiter using scheduled slot pacing."""

    def __init__(self, max_rpm: int | None = None) -> None:
        self.max_rpm = int(max_rpm) if max_rpm and max_rpm > 0 else 0
        self._interval = (60.5 / self.max_rpm) if self.max_rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self, stop_event: threading.Event | None = None) -> None:
        """Block until the next request slot is available (aborting early if stopped)."""
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã dừng theo yêu cầu.")
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            scheduled = max(now, self._next_time)
            self._next_time = scheduled + self._interval
            wait = scheduled - now
        if wait > 0:
            if stop_event:
                if stop_event.wait(wait):
                    raise InterruptedError("Đã dừng theo yêu cầu.")
            else:
                time.sleep(wait)

    def backoff(self, delay_seconds: float) -> None:
        """Push back the next scheduled slot after a 429 rate-limit response."""
        if delay_seconds <= 0:
            return
        with self._lock:
            target = time.monotonic() + delay_seconds
            if target > self._next_time:
                self._next_time = target


def _is_non_retryable_error(exc: Exception) -> bool:
    """Return True for deterministic local errors that should not be retried."""
    if isinstance(exc, (FileNotFoundError, InterruptedError)):
        return True
    msg = str(exc).lower()
    if any(tok in msg for tok in ("api_key", "invalid api key", "permission_denied", "401", "403", "không được hỗ trợ")):
        return True
    return False


def _is_daily_quota_error(exc: Exception) -> bool:
    """Return True if the error indicates the daily RPD quota is exhausted."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("perday", "per_day", "requests per day", "rpd"))


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True for transient RPM/TPM 429 rate-limit errors."""
    msg = str(exc).lower()
    return any(tok in msg for tok in ("429", "resource_exhausted", "rate limit", "rate_limit", "too many requests", "quota"))


def _extract_retry_delay(exc: Exception) -> float | None:
    """Parse retry delay seconds from a provider error message when present."""
    match = re.search(
        r"(?:retry\s*(?:in|after|delay)?\s*[:=]?|retrydelay['\"]?\s*[:=]\s*['\"]?)(\d+(?:\.\d+)?)\s*s",
        str(exc),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def analyze_single_video(
    video_path: Path,
    provider: str,
    api_key: str,
    model: str,
    max_frames: int = 8,
    max_duration_seconds: float | None = 90.0,
    scan_targets: Iterable[str] | None = None,
    max_retries: int = 3,
    max_rate_limit_retries: int = 5,
    rate_limiter: RateLimiter | None = None,
    stop_event: threading.Event | None = None,
) -> VideoAnalysis:
    normal_attempts = 0
    rate_limit_attempts = 0
    while True:
        if stop_event and stop_event.is_set():
            raise InterruptedError("Đã dừng theo yêu cầu.")
        try:
            if provider == "OpenAI":
                return analyze_video_openai(
                    video_path=video_path,
                    api_key=api_key,
                    model=model,
                    max_frames=max_frames,
                    max_duration_seconds=max_duration_seconds,
                    scan_targets=scan_targets,
                    rate_limiter=rate_limiter,
                    stop_event=stop_event,
                )
            if provider == "Google Gemini":
                return analyze_video_gemini(
                    video_path=video_path,
                    api_key=api_key,
                    model=model,
                    max_duration_seconds=max_duration_seconds,
                    scan_targets=scan_targets,
                    rate_limiter=rate_limiter,
                    stop_event=stop_event,
                )
            raise ValueError(f"Provider không được hỗ trợ: {provider}")
        except Exception as exc:
            if _is_non_retryable_error(exc) or _is_daily_quota_error(exc):
                raise
            if _is_rate_limit_error(exc):
                rate_limit_attempts += 1
                if rate_limit_attempts > max_rate_limit_retries:
                    raise
                parsed_delay = _extract_retry_delay(exc)
                base_delay = (
                    min(90.0, max(15.0, parsed_delay))
                    if parsed_delay is not None
                    else min(65.0, 20.0 * rate_limit_attempts)
                )
                wait_s = base_delay + random.uniform(1.0, 4.0)
                if rate_limiter:
                    rate_limiter.backoff(wait_s)
                if stop_event:
                    if stop_event.wait(wait_s):
                        raise InterruptedError("Đã dừng theo yêu cầu.")
                else:
                    time.sleep(wait_s)
            else:
                normal_attempts += 1
                if normal_attempts > max_retries:
                    raise
                wait_s = min(30, 4 * (2 ** (normal_attempts - 1)))
                if stop_event:
                    if stop_event.wait(wait_s):
                        raise InterruptedError("Đã dừng theo yêu cầu.")
                else:
                    time.sleep(wait_s)


def group_videos_by_insight(
    records: list[dict],
    provider: str,
    api_key: str,
    model: str,
    max_retries: int = 2,
    rate_limiter: RateLimiter | None = None,
) -> tuple[BatchInsightReport, str | None]:
    """
    Use AI to dynamically cluster analyzed videos into high-level overview insight groups
    with clear Vietnamese names based on the actual batch content.
    Returns (report, error_message_if_fallback).
    """
    if not records:
        return BatchInsightReport(overall_summary="Chưa có video nào được phân tích.", groups=[]), None

    compact_items = [
        {
            "file_name": r.get("file_name"),
            "voice_language": r.get("voice_language"),
            "text_language": r.get("text_language"),
            "insight_summary": r.get("insight_summary"),
        }
        for r in records
    ]

    prompt = (
        "Dưới đây là danh sách các video quảng cáo vừa được phân tích trong 1 đợt.\n"
        "Hãy đọc `insight_summary` của tất cả các video và TỰ CHIA CHÚNG THÀNH CÁC NHÓM TỔNG QUAN theo insight thực tế:\n"
        "- KHÔNG dùng khuôn mẫu cứng nhắc, hãy đặt tên nhóm bằng TIẾNG VIỆT ngắn gọn, dễ hiểu (3-7 từ) sát với nội dung thực tế của tập video.\n"
        "- Không chia nhóm quá nhỏ lẻ chi tiết; hãy gom các video có cùng bản chất/góc tiếp cận vào chung 1 nhóm tổng quan.\n"
        "- Mọi `file_name` trong danh sách đầu vào đều phải xuất hiện đúng 1 lần trong một nhóm nào đó.\n\n"
        f"Danh sách {len(compact_items)} video:\n"
        f"{json.dumps(compact_items, ensure_ascii=False, indent=2)}"
    )

    report: BatchInsightReport | None = None
    last_error: str | None = None

    for attempt in range(max_retries + 1):
        try:
            if provider == "OpenAI":
                from openai import OpenAI

                if rate_limiter:
                    rate_limiter.acquire()
                client = OpenAI(api_key=api_key)
                resp = client.beta.chat.completions.parse(
                    model=model,
                    messages=[
                        {"role": "system", "content": "Bạn là chuyên gia phân loại insight video quảng cáo."},
                        {"role": "user", "content": prompt},
                    ],
                    response_format=BatchInsightReport,
                    temperature=0.2,
                )
                _record_openai_usage(model, resp)
                report = resp.choices[0].message.parsed
                if report and report.groups:
                    last_error = None
                    break

            elif provider == "Google Gemini":
                from google import genai
                from google.genai import types

                if rate_limiter:
                    rate_limiter.acquire()
                client = genai.Client(api_key=api_key)
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=BatchInsightReport,
                        temperature=0.2,
                    ),
                )
                _record_gemini_usage(model, response)
                if response.text:
                    report = BatchInsightReport.model_validate_json(response.text)
                    if report.groups:
                        last_error = None
                        break
        except Exception as exc:
            last_error = str(exc)
            if attempt < max_retries:
                if _is_rate_limit_error(exc) and not _is_daily_quota_error(exc):
                    parsed_delay = _extract_retry_delay(exc)
                    wait_s = min(65.0, max(15.0, parsed_delay)) if parsed_delay is not None else 25.0 * (attempt + 1)
                    time.sleep(wait_s)
                else:
                    time.sleep(3 * (attempt + 1))

    if report is None or not report.groups:
        return _fallback_batch_report(records, error_detail=last_error), (last_error or "AI không trả về nhóm hợp lệ.")

    # Ensure every video gets assigned to a group even if the LLM missed a filename
    assigned: set[str] = set()
    for grp in report.groups:
        for fn in grp.file_names:
            assigned.add(fn)

    missing = [r["file_name"] for r in records if r.get("file_name") not in assigned]
    if missing:
        report.groups.append(
            DynamicInsightGroup(
                group_name="Nhóm khác",
                group_insight="Các video chưa được xếp vào nhóm chính.",
                file_names=missing,
            )
        )
    return report, None


def _fallback_batch_report(records: list[dict], error_detail: str | None = None) -> BatchInsightReport:
    detail = f" Chi tiết lỗi: {error_detail}" if error_detail else ""
    return BatchInsightReport(
        overall_summary=f"Đã phân tích {len(records)} video (chưa tách được nhóm tự động).{detail}",
        groups=[
            DynamicInsightGroup(
                group_name="Tất cả video đã phân tích",
                group_insight=f"Gom chung do lỗi khi gọi AI tách nhóm.{detail}",
                file_names=[r.get("file_name", "") for r in records if r.get("file_name")],
            )
        ],
    )
