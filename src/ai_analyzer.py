from __future__ import annotations

import base64
import json
import random
import sqlite3
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, TypeVar

from pydantic import BaseModel, create_model

from src.api_errors import ApiCallError, ErrorKind, classify_error
from src.database import key_fingerprint, log_api_usage, save_live_remaining
from src.models import BatchInsightReport, DynamicInsightGroup, VideoAnalysis
from src.video_utils import extract_audio_and_frames, trim_video_if_needed


# Không lệnh gọi nào được treo vô hạn: quá các mốc này coi như lỗi mạng và thử lại.
_API_TIMEOUT_SECONDS = 180
_GROUPING_TIMEOUT_SECONDS = 300
_FILE_PROCESSING_TIMEOUT_SECONDS = 180

T = TypeVar("T")


class RateLimiter:
    """Thread-safe request pacing. Every waiting thread honours backoffs and stop requests at once."""

    def __init__(self, max_rpm: int | None = None) -> None:
        self.max_rpm = int(max_rpm) if max_rpm and max_rpm > 0 else 0
        self._interval = (60.5 / self.max_rpm) if self.max_rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_time = 0.0

    def acquire(self, stop_event: threading.Event | None = None) -> None:
        """Block until the next request slot is available (aborting early if stopped)."""
        while True:
            if stop_event and stop_event.is_set():
                raise InterruptedError("Đã dừng theo yêu cầu.")
            with self._lock:
                now = time.monotonic()
                wait = self._next_time - now
                if wait <= 0:
                    self._next_time = now + self._interval
                    return
            _sleep(min(wait, 1.0), stop_event)

    def backoff(self, delay_seconds: float) -> None:
        """Hold back every thread after a 429, including the ones already waiting for a slot."""
        with self._lock:
            self._next_time = max(self._next_time, time.monotonic() + max(0.0, delay_seconds))


def _sleep(seconds: float, stop_event: threading.Event | None) -> None:
    if stop_event is None:
        time.sleep(seconds)
    elif stop_event.wait(seconds):
        raise InterruptedError("Đã dừng theo yêu cầu.")


@dataclass
class ApiContext:
    """Everything one worker needs to talk to the provider."""

    provider: str
    api_key: str
    model: str
    rate_limiter: RateLimiter = field(default_factory=RateLimiter)
    stop_event: threading.Event | None = None
    on_status: Callable[[str], None] | None = None

    def status(self, text: str) -> None:
        if self.on_status:
            self.on_status(text)

    @property
    def key_id(self) -> str:
        return key_fingerprint(self.api_key)


_MAX_RETRIES = {ErrorKind.RATE_LIMIT: 5, ErrorKind.NETWORK: 2, ErrorKind.BAD_RESPONSE: 1}


def _call_api(ctx: ApiContext, fn: Callable[[], T], label: str, paced: bool = True) -> T:
    """
    Run one API request, retrying only failures that waiting can fix.
    Raises ApiCallError with a classified failure as soon as retrying is pointless.
    """
    attempts: dict[ErrorKind, int] = {}
    while True:
        if ctx.stop_event and ctx.stop_event.is_set():
            raise InterruptedError("Đã dừng theo yêu cầu.")
        if paced:
            ctx.status("Chờ tới lượt gọi AI")
            ctx.rate_limiter.acquire(ctx.stop_event)
        ctx.status(label)
        try:
            return fn()
        except InterruptedError:
            raise
        except Exception as exc:
            failure = classify_error(exc)
            attempts[failure.kind] = attempts.get(failure.kind, 0) + 1
            attempt = attempts[failure.kind]
            if attempt > _MAX_RETRIES.get(failure.kind, 0):
                raise ApiCallError(failure) from exc
            if failure.kind is ErrorKind.RATE_LIMIT:
                wait = failure.retry_after if failure.retry_after is not None else 20.0 * attempt
                wait = min(90.0, max(2.0, wait)) + random.uniform(0.5, 2.0)
                ctx.status(f"Bị giới hạn tốc độ, chờ {wait:.0f}s")
                ctx.rate_limiter.backoff(wait)
            else:
                wait = 4.0 * attempt
                ctx.status(f"Lỗi mạng, thử lại sau {wait:.0f}s")
            _sleep(wait, ctx.stop_event)


def _record_gemini_usage(ctx: ApiContext, response: object) -> None:
    usage = getattr(response, "usage_metadata", None)
    prompt_t = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_t = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_t = int(getattr(usage, "total_token_count", 0) or (prompt_t + output_t))
    _log_usage(ctx, prompt_t, output_t, total_t)


def _record_openai_usage(ctx: ApiContext, resp: object) -> None:
    usage = getattr(resp, "usage", None)
    prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
    output_t = int(getattr(usage, "completion_tokens", 0) or 0)
    total_t = int(getattr(usage, "total_tokens", 0) or (prompt_t + output_t))
    _log_usage(ctx, prompt_t, output_t, total_t)


def _log_usage(ctx: ApiContext, prompt_t: int, output_t: int, total_t: int) -> None:
    try:
        log_api_usage(ctx.provider, ctx.model, prompt_t, output_t, total_t, key_id=ctx.key_id)
    except sqlite3.Error:
        pass  # Không ghi được thống kê thì không được làm hỏng kết quả phân tích.


def _openai_client(ctx: ApiContext, timeout: float = _API_TIMEOUT_SECONDS):
    from openai import DefaultHttpxClient, OpenAI

    def capture_remaining(response) -> None:
        """OpenAI reports the real remaining allowance in headers of every chat response."""
        if not response.request.url.path.endswith("/chat/completions"):
            return
        values = []
        for name in ("x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
            raw = response.headers.get(name, "")
            values.append(int(raw) if raw.isdigit() else None)
        if values != [None, None]:
            try:
                save_live_remaining(ctx.provider, ctx.model, ctx.key_id, *values)
            except sqlite3.Error:
                pass

    # max_retries=0: chỉ một chỗ được quyền thử lại, là _call_api.
    return OpenAI(
        api_key=ctx.api_key,
        timeout=timeout,
        max_retries=0,
        http_client=DefaultHttpxClient(event_hooks={"response": [capture_remaining]}),
    )


def _gemini_client(ctx: ApiContext, timeout: float = _API_TIMEOUT_SECONDS):
    from google import genai
    from google.genai import types

    return genai.Client(api_key=ctx.api_key, http_options=types.HttpOptions(timeout=int(timeout * 1000)))


def _gemini_generate(ctx: ApiContext, client, contents, schema: type[BaseModel], label: str) -> BaseModel:
    from google.genai import types

    def request() -> BaseModel:
        response = client.models.generate_content(
            model=ctx.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.2,
            ),
        )
        _record_gemini_usage(ctx, response)
        if not response.text:
            raise ValueError("Gemini trả về nội dung rỗng.")
        return schema.model_validate_json(response.text)

    return _call_api(ctx, request, label)


def _openai_generate(ctx: ApiContext, client, messages: list[dict], schema: type[BaseModel], label: str) -> BaseModel:
    def request() -> BaseModel:
        resp = client.beta.chat.completions.parse(
            model=ctx.model,
            messages=messages,
            response_format=schema,
            temperature=0.2,
        )
        _record_openai_usage(ctx, resp)
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise ValueError("OpenAI không trả về dữ liệu JSON hợp lệ.")
        return parsed

    return _call_api(ctx, request, label)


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


def _analyze_video_openai(
    ctx: ApiContext,
    video_path: Path,
    targets: list[str],
    max_frames: int,
    max_duration_seconds: float | None,
) -> VideoAnalysis:
    voice_only = targets == ["voice"]
    effective_max_dur = _effective_max_duration(targets, max_duration_seconds)
    need_audio = ("voice" in targets) or ("insight" in targets)
    need_frames = ("text" in targets) or ("insight" in targets)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, _openai_client(ctx) as client:
        ctx.status("Đang tách audio và khung hình")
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

            def transcribe():
                with open(audio_path, "rb") as af:
                    return client.audio.transcriptions.create(
                        model="whisper-1",
                        file=af,
                        response_format="verbose_json",
                    )

            tr = _call_api(ctx, transcribe, "Đang nghe giọng nói")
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
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{_encode_image_b64(fp)}",
                        "detail": "high",
                    },
                }
            )

        parsed = _openai_generate(
            ctx,
            client,
            [
                {"role": "system", "content": build_video_system_prompt(targets)},
                {"role": "user", "content": user_content},
            ],
            build_analysis_schema(targets),
            "AI đang phân tích",
        )
        return _to_video_analysis(parsed)


def _wait_until_gemini_file_ready(ctx: ApiContext, client, file_name: str) -> None:
    ctx.status("Gemini đang xử lý file")
    deadline = time.monotonic() + _FILE_PROCESSING_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        info = _call_api(ctx, lambda: client.files.get(name=file_name), "Gemini đang xử lý file", paced=False)
        state_name = getattr(info.state, "name", str(info.state))
        if state_name == "ACTIVE":
            return
        if state_name == "FAILED":
            raise RuntimeError("Gemini không đọc được file video này.")
        _sleep(2, ctx.stop_event)
    raise TimeoutError("Quá thời gian chờ Gemini xử lý file.")


def _analyze_video_gemini(
    ctx: ApiContext,
    video_path: Path,
    targets: list[str],
    max_duration_seconds: float | None,
) -> VideoAnalysis:
    from google.genai import types

    voice_only = targets == ["voice"]
    effective_max_dur = _effective_max_duration(targets, max_duration_seconds)
    schema = build_analysis_schema(targets)
    system_prompt = build_video_system_prompt(targets)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, _gemini_client(ctx) as client:
        orig_duration = 0.0
        was_trimmed = False
        if voice_only:
            ctx.status("Đang tách audio")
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
            if audio_path.stat().st_size <= _INLINE_AUDIO_MAX_BYTES:
                prompt = (
                    f"{system_prompt}\n\n"
                    f"Hãy nghe đoạn audio từ video '{video_path.name}' và trả về kết quả theo đúng JSON schema."
                )
                audio_part = types.Part.from_bytes(data=audio_path.read_bytes(), mime_type="audio/mp3")
                return _to_video_analysis(
                    _gemini_generate(ctx, client, [audio_part, prompt], schema, "AI đang nghe")
                )
            upload_source = audio_path
        else:
            ctx.status("Đang chuẩn bị video")
            upload_source, orig_duration, was_trimmed = trim_video_if_needed(
                video_path, Path(tmp), max_duration_seconds=effective_max_dur
            )

        uploaded = _call_api(
            ctx, lambda: client.files.upload(file=str(upload_source)), "Đang tải video lên Gemini", paced=False
        )
        try:
            _wait_until_gemini_file_ready(ctx, client, uploaded.name)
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
            return _to_video_analysis(
                _gemini_generate(ctx, client, [uploaded, prompt], schema, "AI đang phân tích")
            )
        finally:
            try:
                client.files.delete(name=uploaded.name)
            except Exception:
                pass  # Gemini tự xoá file tạm sau 48 giờ.


def analyze_single_video(
    ctx: ApiContext,
    video_path: Path,
    max_frames: int = 8,
    max_duration_seconds: float | None = 90.0,
    scan_targets: Iterable[str] | None = None,
) -> VideoAnalysis:
    """Analyse one video. Every failure surfaces as ApiCallError (or InterruptedError when stopped)."""
    targets = normalize_scan_targets(scan_targets)
    try:
        if ctx.provider == "OpenAI":
            return _analyze_video_openai(ctx, video_path, targets, max_frames, max_duration_seconds)
        if ctx.provider == "Google Gemini":
            return _analyze_video_gemini(ctx, video_path, targets, max_duration_seconds)
        raise RuntimeError(f"Provider không được hỗ trợ: {ctx.provider}")
    except (ApiCallError, InterruptedError):
        raise
    except Exception as exc:
        raise ApiCallError(classify_error(exc)) from exc


def group_videos_by_insight(ctx: ApiContext, records: list[dict]) -> BatchInsightReport:
    """
    Use AI to cluster analyzed videos into insight groups with clear Vietnamese names.
    Raises ApiCallError when the AI cannot group them; callers keep the videos ungrouped.
    """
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

    label = "AI đang chia nhóm insight"
    try:
        if ctx.provider == "OpenAI":
            with _openai_client(ctx, _GROUPING_TIMEOUT_SECONDS) as client:
                report = _openai_generate(
                    ctx,
                    client,
                    [
                        {"role": "system", "content": "Bạn là chuyên gia phân loại insight video quảng cáo."},
                        {"role": "user", "content": prompt},
                    ],
                    BatchInsightReport,
                    label,
                )
        else:
            with _gemini_client(ctx, _GROUPING_TIMEOUT_SECONDS) as client:
                report = _gemini_generate(ctx, client, prompt, BatchInsightReport, label)
        if not report.groups:
            raise ValueError("AI không trả về nhóm nào.")
    except (ApiCallError, InterruptedError):
        raise
    except Exception as exc:
        raise ApiCallError(classify_error(exc)) from exc

    # Ensure every video gets assigned to a group even if the LLM missed a filename
    assigned = {fn for grp in report.groups for fn in grp.file_names}
    missing = [r["file_name"] for r in records if r.get("file_name") not in assigned]
    if missing:
        report.groups.append(
            DynamicInsightGroup(
                group_name="Nhóm khác",
                group_insight="Các video chưa được xếp vào nhóm chính.",
                file_names=missing,
            )
        )
    return report
