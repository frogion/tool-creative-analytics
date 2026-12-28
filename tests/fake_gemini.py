"""Local stand-in for the Gemini API so the real SDK can be tested without spending quota."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def quota_error(quota_id: str, limit: str, retry: str = "1s") -> tuple[int, dict]:
    return 429, {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "You exceeded your current quota, please check your plan and billing details. "
            f"Please retry in {retry}.",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": quota_id, "quotaValue": limit}],
                },
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
            ],
        }
    }


DAY_QUOTA = quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "500")
MINUTE_QUOTA = quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "15")
NO_CREDIT = (402, {"error": {"code": 402, "status": "FAILED_PRECONDITION", "message": "Payment Required"}})
EXPIRED_KEY = (
    400,
    {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API key expired. Please renew the API key."}},
)
SERVER_DOWN = (503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}})


class FakeGemini:
    """`respond(n)` gets the 1-based generate call number and returns None (success) or (status, body)."""

    def __init__(self, respond=lambda n: None, delay: float = 0.0) -> None:
        self.respond = respond
        self.delay = delay
        self.generate_calls = 0
        self.uploads = 0
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                pass

            def _send(self, status: int, body: dict, headers: dict | None = None) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            def _file(self) -> dict:
                return {"name": "files/abc", "uri": f"{outer.url}/files/abc", "mimeType": "video/mp4", "state": "ACTIVE"}

            def do_GET(self) -> None:
                self._send(200, self._file())

            def do_DELETE(self) -> None:
                self._send(200, {})

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if "generateContent" in self.path:
                    with outer._lock:
                        outer.generate_calls += 1
                        n = outer.generate_calls
                    time.sleep(outer.delay)
                    failure = outer.respond(n)
                    if failure:
                        self._send(*failure)
                        return
                    if "TỔNG QUAN".encode() in body or b"T\\u1ed4NG QUAN" in body:
                        answer = {"overall_summary": "Tổng quan", "groups": [{"group_name": "Nhóm A", "group_insight": "x", "file_names": []}]}
                    else:
                        answer = {"voice_language": "Tiếng Anh", "text_language": "Tiếng Thái", "insight_summary": "Bán hàng"}
                    self._send(200, {
                        "candidates": [{"content": {"role": "model", "parts": [{"text": json.dumps(answer)}]}}],
                        "usageMetadata": {"promptTokenCount": 90, "candidatesTokenCount": 10, "totalTokenCount": 100},
                    })
                elif self.headers.get("X-Goog-Upload-Command") == "start":
                    with outer._lock:
                        outer.uploads += 1
                    self._send(200, {}, {"X-Goog-Upload-URL": f"{outer.url}/session", "X-Goog-Upload-Status": "active"})
                else:
                    self._send(200, {"file": self._file()}, {"X-Goog-Upload-Status": "final"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
