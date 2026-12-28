"""
Background scan: runs outside Streamlit's script so the page stays responsive, survives a
page reload, and stops the whole batch the moment the AI account can no longer serve it.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.ai_analyzer import ApiContext, RateLimiter, analyze_single_video, group_videos_by_insight
from src.api_errors import ApiFailure, ErrorKind, classify_error
from src.database import (
    key_fingerprint,
    mark_quota_blocked,
    save_video_result,
    update_batch_errors,
    update_batch_report,
    update_video_insight_group,
    update_video_organized_path,
)
from src.video_utils import organize_videos_by_group

TARGET_LABELS = {"voice": "Ngôn ngữ Voice", "text": "Ngôn ngữ Text", "insight": "Insight"}

# Sau chừng này video liên tiếp hỏng vì mạng / giới hạn tốc độ thì dừng thay vì cày hết danh sách.
_MAX_CONSECUTIVE_CONNECTION_FAILURES = 3
# Khi dừng: chờ các video đang gọi AI dở tối đa chừng này giây rồi chốt kết quả.
_STOP_GRACE_SECONDS = 20.0
_RETRYABLE_LATER = (ErrorKind.NETWORK, ErrorKind.RATE_LIMIT)


@dataclass
class ScanConfig:
    provider: str
    api_key: str = field(repr=False)
    model: str
    scan_targets: list[str]
    max_frames: int = 8
    max_duration_seconds: float | None = 90.0
    max_workers: int = 4
    max_rpm: int = 0
    output_folder: str = ""  # rỗng = không chia thư mục
    org_mode: str = "copy"
    group_fields: list[str] = field(default_factory=lambda: ["insight_group"])
    regroup_only: bool = False  # chỉ chia lại nhóm cho đợt đã quét xong


class ScanJob:
    """One batch. Phases: scanning -> grouping -> organizing -> done."""

    def __init__(
        self,
        config: ScanConfig,
        batch_id: int,
        video_paths: list[Path],
        records: list[dict] | None = None,
        errors: dict[str, str] | None = None,
    ) -> None:
        self.config = config
        self.batch_id = batch_id
        self.records: list[dict] = list(records or [])
        self.errors: dict[str, str] = dict(errors or {})
        self.total = len(video_paths) + len(self.records) + len(self.errors)
        self.phase = "scanning"
        self.halt: ApiFailure | None = None
        self.stopped_by_user = False
        self.report: dict[str, Any] | None = None
        self.org_summary: dict[str, list[str]] = {}
        self.notices: list[str] = []

        self._pending: deque[Path] = deque(video_paths)
        self._retry_later: list[Path] = []
        self._active: dict[Path, tuple[str, float]] = {}
        self._recent: deque[str] = deque(maxlen=8)
        self._connection_failures = 0
        self._closed = False
        self._lock = threading.RLock()
        self._stop_scan = threading.Event()
        self._stop_grouping = threading.Event()
        self._limiter = RateLimiter(config.max_rpm)
        self._scanned_at_start = len(self.records)
        self._started = time.monotonic()
        self._thread = threading.Thread(target=self._run, name=f"scan-{batch_id}", daemon=True)

    # ---------- control ----------

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        """Stop scanning (or skip the grouping step) and keep everything finished so far."""
        with self._lock:
            if self.phase == "scanning":
                self.stopped_by_user = True
                self._stop_scan.set()
            else:
                self._stop_grouping.set()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self.phase != "done"

    @property
    def remaining_paths(self) -> list[Path]:
        with self._lock:
            return [*self._pending, *self._retry_later]

    @property
    def can_resume(self) -> bool:
        return not self.running and self.halt is not None and bool(self.remaining_paths)

    def resume(self, config: ScanConfig) -> "ScanJob":
        """New job continuing this batch with the videos that were not scanned yet."""
        remaining = self.remaining_paths
        retried = {p.name for p in self._retry_later}
        return ScanJob(
            config=config,
            batch_id=self.batch_id,
            video_paths=remaining,
            records=self.records,
            errors={name: msg for name, msg in self.errors.items() if name not in retried},
        )

    def snapshot(self) -> dict[str, Any]:
        """Consistent copy of the live state for the UI."""
        with self._lock:
            now = time.monotonic()
            done = len(self.records) + len(self.errors)
            scanned = len(self.records) - self._scanned_at_start
            elapsed = now - self._started
            left = len(self._pending) + len(self._active)
            return {
                "phase": self.phase,
                "stopping": self.phase == "scanning" and self._stop_scan.is_set(),
                "total": self.total,
                "done": done,
                "ok": len(self.records),
                "failed": len(self.errors),
                "eta_seconds": elapsed / scanned * left if scanned >= 3 else None,
                "active": [(p.name, text, now - since) for p, (text, since) in self._active.items()],
                "recent": list(self._recent),
            }

    # ---------- background thread ----------

    def _run(self) -> None:
        try:
            self._scan()
            self._finalize()
        except Exception as exc:
            self.notices.append(f"Lỗi ngoài dự kiến khi chốt kết quả: {exc}. Các video đã quét vẫn nằm trong Thư viện.")
        finally:
            with self._lock:
                self.phase = "done"

    def _scan(self) -> None:
        workers = [
            threading.Thread(target=self._worker, name=f"scan-{self.batch_id}-{i}", daemon=True)
            for i in range(max(1, min(self.config.max_workers, len(self._pending))))
        ]
        for w in workers:
            w.start()
        deadline: float | None = None
        while any(w.is_alive() for w in workers):
            if self._stop_scan.is_set():
                deadline = deadline or time.monotonic() + _STOP_GRACE_SECONDS
                if time.monotonic() >= deadline:
                    break
            time.sleep(0.1)
        with self._lock:
            # Từ đây kết quả về muộn bị bỏ qua; video đang dở quay lại hàng chờ.
            self._closed = True
            self._pending.extendleft(self._active)
            self._active.clear()

    def _worker(self) -> None:
        while True:
            with self._lock:
                if self._stop_scan.is_set() or not self._pending:
                    return
                path = self._pending.popleft()
                self._active[path] = ("Bắt đầu", time.monotonic())
            try:
                analysis = analyze_single_video(
                    self._context(self._stop_scan, path),
                    path,
                    max_frames=self.config.max_frames,
                    max_duration_seconds=self.config.max_duration_seconds,
                    scan_targets=self.config.scan_targets,
                )
                self._on_success(path, analysis.model_dump())
            except Exception as exc:
                self._on_failure(path, classify_error(exc))

    def _context(self, stop_event: threading.Event, path: Path | None = None) -> ApiContext:
        def on_status(text: str) -> None:
            with self._lock:
                if path in self._active:
                    self._active[path] = (text, self._active[path][1])

        return ApiContext(
            provider=self.config.provider,
            api_key=self.config.api_key,
            model=self.config.model,
            rate_limiter=self._limiter,
            stop_event=stop_event,
            on_status=on_status if path is not None else None,
        )

    def _on_success(self, path: Path, rec: dict) -> None:
        rec.update(
            file_name=path.name,
            source_path=str(path),
            organized_path="",
            insight_group="",
            provider=self.config.provider,
            model=self.config.model,
        )
        with self._lock:
            if self._closed:
                return
            rec["id"] = save_video_result(self.batch_id, rec)
            self._active.pop(path, None)
            self.records.append(rec)
            self._connection_failures = 0
            parts = [rec["voice_language"], rec["text_language"], rec["insight_summary"]]
            self._recent.appendleft(f"✅ {path.name}: " + " | ".join(p for p in parts if p))

    def _on_failure(self, path: Path, failure: ApiFailure) -> None:
        with self._lock:
            if self._closed:
                return
            self._active.pop(path, None)
            if failure.is_fatal or failure.kind is ErrorKind.STOPPED:
                # Không phải lỗi của video: trả lại hàng chờ để quét tiếp sau.
                self._pending.appendleft(path)
                if failure.is_fatal:
                    self._halt(failure)
                return

            detail = f" ({failure.detail})" if failure.detail else ""
            self.errors[path.name] = f"{failure.message}{detail}"
            self._recent.appendleft(f"❌ {path.name}: {failure.message}")
            if failure.kind in _RETRYABLE_LATER:
                self._retry_later.append(path)
                self._connection_failures += 1
                if self._connection_failures >= _MAX_CONSECUTIVE_CONNECTION_FAILURES:
                    self._halt(failure)
            else:
                self._connection_failures = 0

    def _halt(self, failure: ApiFailure) -> None:
        self._stop_scan.set()
        if self.halt is not None:
            return
        self.halt = failure
        self._remember_block(failure)

    def _remember_block(self, failure: ApiFailure) -> None:
        if failure.kind in (ErrorKind.QUOTA_DAY, ErrorKind.CREDIT, ErrorKind.AUTH):
            mark_quota_blocked(
                self.config.provider,
                self.config.model,
                key_fingerprint(self.config.api_key),
                failure.kind.value,
                failure.message,
                day_limit=failure.day_limit,
            )

    # ---------- wrap-up ----------

    def _error_lines(self) -> list[str]:
        lines = [f"❌ `{name}`: {msg}" for name, msg in self.errors.items()]
        if self.halt:
            lines.insert(0, f"⛔ Đợt dừng giữa chừng: {self.halt.message} Còn {len(self.remaining_paths)} video chưa quét.")
        return lines + [f"⚠️ {n}" for n in self.notices]

    def _finalize(self) -> None:
        self.records.sort(key=lambda r: str(r["file_name"]).lower())
        if self.halt or not self.records:
            # Tài khoản AI không phục vụ nữa: giữ kết quả, chưa chia nhóm/thư mục để còn chạy tiếp.
            update_batch_errors(self.batch_id, self._error_lines())
            return

        if self.config.regroup_only:
            self.phase = "grouping"
            self._group()
            if self.report is not None:  # lỗi thì giữ nguyên nhóm cũ
                update_batch_report(self.batch_id, self.report["overall_summary"], self.report)
            return

        has_insight = "insight" in self.config.scan_targets
        if has_insight:
            self.phase = "grouping"
            self._group()
        if self.config.output_folder:
            if self.report is None and "insight_group" in self.config.group_fields:
                self.notices.append("Chưa chia thư mục vì chưa có nhóm insight.")
            else:
                self.phase = "organizing"
                self._organize()

        if self.report is not None:
            summary = self.report["overall_summary"]
        else:
            names = ", ".join(TARGET_LABELS[t] for t in self.config.scan_targets)
            summary = f"Đã quét {names} cho {len(self.records)} video."
        update_batch_report(
            batch_id=self.batch_id,
            overall_summary=summary,
            group_report=self.report or {},
            output_folder=self.config.output_folder,
            errors=self._error_lines(),
        )

    def _group(self) -> None:
        try:
            report = group_videos_by_insight(self._context(self._stop_grouping), self.records)
        except Exception as exc:
            failure = classify_error(exc)
            self._remember_block(failure)
            self.notices.append(
                f"Chưa chia được nhóm insight: {failure.message} "
                "Kết quả từng video đã lưu; vào Thư viện, chọn đợt này rồi bấm “Phân nhóm lại” khi AI dùng được."
            )
            return
        apply_groups(self.records, report.groups)
        self.report = report.model_dump()

    def _organize(self) -> None:
        stats: dict[str, Any] = {}
        self.org_summary = organize_videos_by_group(
            records=self.records,
            output_base_dir=self.config.output_folder,
            mode=self.config.org_mode,
            group_fields=self.config.group_fields,
            stats_out=stats,
        )
        for rec in self.records:
            if rec.get("organized_path"):
                update_video_organized_path(rec["id"], rec["organized_path"], source_path=rec["source_path"])
        if stats.get("missing_files"):
            self.notices.append(
                f"Không tìm thấy {len(stats['missing_files'])} file nguồn khi chia thư mục "
                "(có thể file đã bị di chuyển hoặc đổi tên)."
            )
        self.notices.extend(f"Lỗi chia thư mục: {e}" for e in stats.get("errors", []))


def apply_groups(records: list[dict], groups: list) -> None:
    """Write the AI's group names onto records and the database."""
    file_to_group = {fn: grp.group_name for grp in groups for fn in grp.file_names}
    for rec in records:
        rec["insight_group"] = file_to_group.get(rec["file_name"], "Nhóm khác")
        update_video_insight_group(rec["id"], rec["insight_group"])


# App chạy cho một người trên một máy nên mỗi lúc chỉ có một đợt quét.
_current: ScanJob | None = None
_current_lock = threading.Lock()


def get_current_job() -> ScanJob | None:
    return _current


def start_job(job: ScanJob) -> bool:
    """Make this the current job and start it. Returns False if another one is still running."""
    global _current
    with _current_lock:
        if _current is not None and _current.running:
            return False
        _current = job
        job.start()
        return True
