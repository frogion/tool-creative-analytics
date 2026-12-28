"""Turn raw Gemini / OpenAI / ffmpeg exceptions into one decision: stop, wait, retry or skip."""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterator


class ErrorKind(str, Enum):
    QUOTA_DAY = "quota_day"  # hết lượt trong ngày
    CREDIT = "credit"  # hết tiền / chạm trần chi tiêu
    AUTH = "auth"  # key sai, hết hạn, bị khoá
    MODEL = "model"  # model không tồn tại / gói hiện tại không dùng được
    SETUP = "setup"  # máy thiếu ffmpeg
    RATE_LIMIT = "rate_limit"  # quá nhanh, chờ rồi thử lại
    NETWORK = "network"  # mất mạng, timeout, máy chủ lỗi
    BAD_RESPONSE = "bad_response"  # AI trả về nội dung không đọc được
    VIDEO = "video"  # lỗi của riêng video này
    STOPPED = "stopped"  # người dùng bấm dừng


# Lỗi thuộc về tài khoản/máy: video nào cũng sẽ lỗi y hệt, nên phải dừng cả đợt.
FATAL_KINDS = frozenset(
    {ErrorKind.QUOTA_DAY, ErrorKind.CREDIT, ErrorKind.AUTH, ErrorKind.MODEL, ErrorKind.SETUP}
)


@dataclass(frozen=True)
class ApiFailure:
    kind: ErrorKind
    message: str
    detail: str = ""
    retry_after: float | None = None
    day_limit: int | None = None

    @property
    def is_fatal(self) -> bool:
        return self.kind in FATAL_KINDS


class ApiCallError(Exception):
    """Raised once an API call has definitively failed, carrying its classification."""

    def __init__(self, failure: ApiFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


class MediaToolMissingError(RuntimeError):
    """ffmpeg / ffprobe is not installed."""


_MESSAGES = {
    ErrorKind.QUOTA_DAY: "Đã hết lượt gọi AI trong ngày của API Key này.",
    ErrorKind.CREDIT: "Tài khoản AI đã hết tiền hoặc chạm trần chi tiêu.",
    ErrorKind.AUTH: "API Key không hợp lệ, đã hết hạn hoặc không có quyền.",
    ErrorKind.MODEL: "Model này không tồn tại hoặc gói hiện tại không dùng được.",
    ErrorKind.SETUP: "Máy chưa có ffmpeg nên không tách được audio/khung hình.",
    ErrorKind.RATE_LIMIT: "Gọi AI quá nhanh so với hạn mức mỗi phút.",
    ErrorKind.NETWORK: "Mất kết nối hoặc máy chủ AI không phản hồi.",
    ErrorKind.BAD_RESPONSE: "AI trả về nội dung không đọc được.",
    ErrorKind.VIDEO: "Không xử lý được video này.",
    ErrorKind.STOPPED: "Đã dừng theo yêu cầu.",
}

_OPENAI_BILLING_CODES = (
    "insufficient_quota",
    "credit_balance_exhausted",
    "billing_not_active",
    "billing_hard_limit_reached",
    "spend_limit_exceeded",
    "usage_limit_exceeded",
)
# Không dùng chữ "billing" đơn lẻ: Gemini in "check your plan and billing details" ở MỌI lỗi 429.
_CREDIT_PHRASES = ("prepay", "credits are depleted", "credit balance", "spending cap", "spend cap", "spending limit")
_DAY_PHRASES = ("perday", "per_day", "requests per day", "tokens per day", "(rpd)", "(tpd)")
_BAD_KEY_PHRASES = ("api_key_invalid", "api key not valid", "api key expired", "invalid_api_key", "incorrect api key")


def _violations(exc: BaseException) -> Iterator[dict[str, Any]]:
    """Yield Gemini QuotaFailure violations from the structured error body."""
    body = getattr(exc, "details", None)
    if not isinstance(body, dict):
        return
    error = body.get("error", body)
    details = error.get("details") if isinstance(error, dict) else None
    for item in details if isinstance(details, list) else []:
        if isinstance(item, dict):
            for violation in item.get("violations") or []:
                if isinstance(violation, dict):
                    yield violation


def _retry_after(exc: BaseException, text: str) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is not None:
        try:
            if headers.get("retry-after-ms"):
                return float(headers.get("retry-after-ms")) / 1000
            if headers.get("retry-after"):
                return float(headers.get("retry-after"))
        except (TypeError, ValueError):
            pass
    match = re.search(r"(?:retry|try again)\s+in\s+(\d+(?:\.\d+)?)\s*s", text) or re.search(
        r"retrydelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", text
    )
    return float(match.group(1)) if match else None


def _to_int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _is_network_error(exc: BaseException) -> bool:
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    names = {cls.__name__ for cls in type(exc).__mro__}
    return bool(names & {"TransportError", "TimeoutException", "APIConnectionError", "APITimeoutError"})


def classify_error(exc: BaseException) -> ApiFailure:
    """Classify any exception raised while analysing a video or grouping a batch."""
    if isinstance(exc, ApiCallError):
        return exc.failure

    raw = str(exc)
    text = raw.lower()

    def make(kind: ErrorKind, **extra: Any) -> ApiFailure:
        return ApiFailure(kind=kind, message=_MESSAGES[kind], detail=raw[:600], **extra)

    if isinstance(exc, InterruptedError):
        return make(ErrorKind.STOPPED)
    if isinstance(exc, MediaToolMissingError):
        return make(ErrorKind.SETUP)

    code = _to_int(getattr(exc, "status_code", None)) or _to_int(getattr(exc, "code", None))
    provider_code = f"{getattr(exc, 'code', '')} {getattr(exc, 'type', '')}".lower()

    if any(p in text for p in _BAD_KEY_PHRASES) or code == 401:
        return make(ErrorKind.AUTH)
    if code == 402:
        return make(ErrorKind.CREDIT)
    if code == 403:
        # Gemini cũng trả 403 khi file tạm vừa upload đã bị xoá: đó là lỗi riêng của video.
        return make(ErrorKind.VIDEO if "access the file" in text else ErrorKind.AUTH)

    if code == 429:
        if any(c in provider_code or c in text for c in _OPENAI_BILLING_CODES) or any(
            p in text for p in _CREDIT_PHRASES
        ):
            return make(ErrorKind.CREDIT)
        for violation in _violations(exc):
            quota_id = str(violation.get("quotaId", "")).lower()
            limit = _to_int(violation.get("quotaValue"))
            if limit == 0:
                return make(ErrorKind.MODEL)
            if "perday" in quota_id:
                # Chỉ hạn mức theo LƯỢT mới dùng được để tính số lượt còn lại.
                return make(ErrorKind.QUOTA_DAY, day_limit=limit if "request" in quota_id else None)
        if any(p in text for p in _DAY_PHRASES):
            return make(ErrorKind.QUOTA_DAY)
        return make(ErrorKind.RATE_LIMIT, retry_after=_retry_after(exc, text))

    if code == 404 and "model" in text:
        return make(ErrorKind.MODEL)
    if (code is not None and (code == 408 or code >= 500)) or _is_network_error(exc):
        return make(ErrorKind.NETWORK)
    if code is None and isinstance(exc, ValueError):
        return make(ErrorKind.BAD_RESPONSE)
    return make(ErrorKind.VIDEO)
