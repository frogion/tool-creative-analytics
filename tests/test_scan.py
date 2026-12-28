"""Run with: python -m unittest discover -s tests -t ."""
from __future__ import annotations

import inspect
import os
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src import ai_analyzer, database, scan_job
from src.api_errors import ErrorKind, MediaToolMissingError, classify_error
from src.scan_job import ScanConfig, ScanJob
from tests import fake_gemini as fg

PROVIDER, MODEL, KEY = "Google Gemini", "gemini-3.5-flash-lite", "test-key"


class ScanTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self._use_temp_db(self.dir / "test.db")
        database.init_db()

    def _use_temp_db(self, path: Path) -> None:
        """db_path defaults are bound at definition time, so swap them on each function."""
        for _, fn in inspect.getmembers(database, inspect.isfunction):
            old = fn.__defaults__
            if old and database.DEFAULT_DB_PATH in old:
                fn.__defaults__ = tuple(path if d == database.DEFAULT_DB_PATH else d for d in old)
                self.addCleanup(setattr, fn, "__defaults__", old)

    def serve(self, respond=lambda n: None, delay: float = 0.0) -> fg.FakeGemini:
        server = fg.FakeGemini(respond, delay)
        self.addCleanup(server.close)
        patcher = mock.patch.dict(os.environ, {"GOOGLE_GEMINI_BASE_URL": server.url})
        patcher.start()
        self.addCleanup(patcher.stop)
        return server

    def job(self, count: int = 10, **overrides) -> ScanJob:
        videos = []
        for i in range(count):
            path = self.dir / f"v{i:03d}.mp4"
            path.write_bytes(b"not a real video")
            videos.append(path)
        config = ScanConfig(PROVIDER, KEY, MODEL, ["voice", "text", "insight"], max_duration_seconds=None, **overrides)
        return ScanJob(config, database.create_batch(PROVIDER, MODEL), videos)

    def finish(self, job: ScanJob, within: float) -> float:
        started = time.monotonic()
        job.start()
        job.join(within)
        self.assertFalse(job.running, f"job vẫn chạy sau {within}s")
        return time.monotonic() - started

    def test_full_run_groups_and_organizes(self) -> None:
        self.serve()
        job = self.job(6, output_folder=str(self.dir / "out"))
        self.finish(job, 20)
        self.assertEqual((len(job.records), job.halt, job.errors, job.notices), (6, None, {}, []))
        self.assertEqual(len(list((self.dir / "out").rglob("*.mp4"))), 6)

    def test_day_quota_stops_batch_then_resume_finishes_it(self) -> None:
        exhausted = True
        server = self.serve(lambda n: fg.DAY_QUOTA if exhausted and n > 5 else None)
        job = self.job(40, output_folder=str(self.dir / "out"))
        self.finish(job, 15)
        self.assertEqual(job.halt.kind, ErrorKind.QUOTA_DAY)
        self.assertEqual(len(job.records), 5)
        self.assertEqual(len(job.remaining_paths), 35)
        self.assertLessEqual(server.generate_calls, 5 + job.config.max_workers)
        self.assertFalse((self.dir / "out").exists())
        quota = database.get_quota_status(PROVIDER, MODEL, database.key_fingerprint(KEY))
        self.assertTrue(quota["blocked"])
        self.assertEqual((quota["remaining"], quota["day_limit"], quota["day_requests"]), (0, 500, 5))

        exhausted = False
        resumed = job.resume(job.config)
        self.finish(resumed, 20)
        self.assertEqual((len(resumed.records), resumed.total, resumed.halt), (40, 40, None))
        self.assertEqual(len(database.query_videos(batch_id=job.batch_id)), 40)
        self.assertFalse(database.get_quota_status(PROVIDER, MODEL, database.key_fingerprint(KEY))["blocked"])

    def test_no_credit_and_expired_key_stop_immediately(self) -> None:
        for response, kind in ((fg.NO_CREDIT, ErrorKind.CREDIT), (fg.EXPIRED_KEY, ErrorKind.AUTH)):
            with self.subTest(kind=kind):
                server = self.serve(lambda n, r=response: r)
                job = self.job(30)
                self.finish(job, 10)
                self.assertEqual(job.halt.kind, kind)
                self.assertEqual(len(job.remaining_paths), 30)
                self.assertLessEqual(server.generate_calls, job.config.max_workers)

    def test_minute_limit_waits_without_uploading_again(self) -> None:
        server = self.serve(lambda n: fg.MINUTE_QUOTA if n == 2 else None)
        job = self.job(4)
        self.finish(job, 20)
        self.assertEqual((len(job.records), job.halt), (4, None))
        self.assertEqual(server.uploads, 4)

    def test_hanging_server_ends_in_a_resumable_stop(self) -> None:
        self.serve(delay=30)
        client = ai_analyzer._gemini_client
        with mock.patch.object(ai_analyzer, "_gemini_client", lambda ctx, timeout=0: client(ctx, 0.5)), mock.patch.dict(
            ai_analyzer._MAX_RETRIES, {ErrorKind.NETWORK: 0}
        ):
            job = self.job(20)
            self.finish(job, 15)
        self.assertEqual(job.halt.kind, ErrorKind.NETWORK)
        self.assertEqual(len(job.remaining_paths), 20)

    def test_stop_button_keeps_results_and_groups_them(self) -> None:
        self.serve(delay=0.2)
        job = self.job(60)
        job.start()
        while len(job.records) < 4:
            time.sleep(0.02)
        job.stop()
        job.join(10)
        self.assertFalse(job.running)
        self.assertLess(len(job.records), 20)
        self.assertIsNotNone(job.report)
        self.assertEqual(len(job.records) + len(job.remaining_paths), 60)

    def test_stop_does_not_wait_forever_for_a_stuck_call(self) -> None:
        self.serve(delay=30)
        with mock.patch.object(scan_job, "_STOP_GRACE_SECONDS", 0.5):
            job = self.job(5)
            job.start()
            time.sleep(1)
            job.stop()
            job.join(5)
        self.assertFalse(job.running)
        self.assertEqual(len(job.remaining_paths), 5)

    def test_grouping_failure_keeps_videos_and_skips_folders(self) -> None:
        self.serve(lambda n: fg.DAY_QUOTA if n > 3 else None)
        job = self.job(3, output_folder=str(self.dir / "out"))
        self.finish(job, 15)
        self.assertEqual((len(job.records), job.report), (3, None))
        self.assertFalse((self.dir / "out").exists())
        self.assertTrue(job.notices)

    def test_failed_regroup_leaves_old_report(self) -> None:
        self.serve(lambda n: fg.DAY_QUOTA)
        batch = database.create_batch(PROVIDER, MODEL)
        database.update_batch_report(batch, "cũ", {"groups": [1]})
        config = ScanConfig(PROVIDER, KEY, MODEL, ["insight"], regroup_only=True)
        self.finish(ScanJob(config, batch, [], records=[{"id": 1, "file_name": "a.mp4"}]), 10)
        self.assertEqual(database.list_batches()[0]["overall_summary"], "cũ")


class ClassifyTests(unittest.TestCase):
    def kind(self, **attrs) -> ErrorKind:
        exc = Exception(attrs.pop("text", ""))
        for name, value in attrs.items():
            setattr(exc, name, value)
        return classify_error(exc).kind

    def test_openai_errors(self) -> None:
        self.assertEqual(self.kind(status_code=429, code="credit_balance_exhausted"), ErrorKind.CREDIT)
        self.assertEqual(self.kind(status_code=429, code="rate_limit_exceeded", type="insufficient_quota"), ErrorKind.CREDIT)
        self.assertEqual(self.kind(status_code=429, code="rate_limit_exceeded", text="Limit 3 / min"), ErrorKind.RATE_LIMIT)
        self.assertEqual(self.kind(status_code=429, text="on requests per day (RPD): Limit 200"), ErrorKind.QUOTA_DAY)
        self.assertEqual(self.kind(status_code=401), ErrorKind.AUTH)
        self.assertEqual(self.kind(status_code=404, text="The model does not exist"), ErrorKind.MODEL)
        self.assertEqual(self.kind(status_code=500), ErrorKind.NETWORK)
        self.assertEqual(self.kind(status_code=400, text="bad video"), ErrorKind.VIDEO)

    def test_retry_after_and_local_errors(self) -> None:
        exc = Exception("Please try again in 7.5s")
        exc.status_code = 429
        self.assertEqual(classify_error(exc).retry_after, 7.5)
        exc.response = SimpleNamespace(headers={"retry-after-ms": "1500"})
        self.assertEqual(classify_error(exc).retry_after, 1.5)
        self.assertEqual(classify_error(MediaToolMissingError()).kind, ErrorKind.SETUP)
        self.assertEqual(classify_error(InterruptedError()).kind, ErrorKind.STOPPED)


class QuotaDayTests(unittest.TestCase):
    def test_gemini_day_follows_pacific_midnight(self) -> None:
        now = datetime(2026, 12, 28, 7, 30, tzinfo=timezone.utc).timestamp()  # 23:30 PST ngày 27
        start, end = database.quota_day_bounds(PROVIDER, now)
        self.assertEqual(datetime.fromtimestamp(start, timezone.utc), datetime(2026, 12, 27, 8, tzinfo=timezone.utc))
        self.assertEqual(datetime.fromtimestamp(end, timezone.utc), datetime(2026, 12, 28, 8, tzinfo=timezone.utc))


if __name__ == "__main__":
    unittest.main()
