"""Opt-in localhost bridge for USER-RECORDED public quote-page views only.

No page fetching, page text, cookies, credentials, model calls, files or trading.
"""
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import re
import secrets
import threading
import time
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo


CODE = r"(?:00[0-3]\d{3}|30[01]\d{3}|60\d{4}|68[89]\d{3}|[489]\d{5})"
PUBLIC_PATHS = {
    "basic.10jqka.com.cn": re.compile(rf"^/({CODE})/(?:index\.html)?$"),
    "stockpage.10jqka.com.cn": re.compile(rf"^/({CODE})/(?:index\.html)?$"),
}


def public_stock(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in {"https", "http"} or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.port is not None):
        raise ValueError("仅接受不带参数的公开个股首页")
    rule = PUBLIC_PATHS.get(parsed.hostname)
    match = rule.fullmatch(parsed.path) if rule else None
    if not match:
        raise ValueError("该网址不在公开个股首页白名单")
    return match.group(1), f"{parsed.scheme}://{parsed.hostname}/{match.group(1)}/"


class EventStore:
    def __init__(self):
        self.token = secrets.token_urlsafe(32)
        self.events = deque(maxlen=100)
        self.lock = threading.Lock()

    def snapshot(self, now=None):
        now = time.monotonic() if now is None else now
        with self.lock:
            while self.events and now - self.events[0][0] > 600:
                self.events.popleft()
            counts = {}
            for at, event in self.events:
                if now - at <= 60:
                    counts[event["code"]] = counts.get(event["code"], 0) + 1
            return {"events": [event for _, event in self.events], "counts_last_60s": counts}

    def add(self, payload, now=None):
        if not isinstance(payload, dict) or set(payload) != {"kind", "code", "url", "event_id"}:
            raise ValueError("事件字段无效")
        code, canonical = public_stock(payload["url"])
        if payload["kind"] != "page_view" or code != payload["code"]:
            raise ValueError("仅支持公开页查看事件")
        if not isinstance(payload["event_id"], str) or not re.fullmatch(r"[a-zA-Z0-9-]{16,64}", payload["event_id"]):
            raise ValueError("事件标识无效")
        now = time.monotonic() if now is None else now
        self.snapshot(now)
        with self.lock:
            if any(e["event_id"] == payload["event_id"] for _, e in self.events):
                return {"status": "duplicate"}
            # Rapid double-clicks do not become evidence for an invitation.
            if any(e["code"] == code and now - at < 1 for at, e in self.events):
                return {"status": "ignored_double_click"}
            event = {"kind": "page_view", "code": code, "url": canonical,
                     "event_id": payload["event_id"],
                     "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")}
            self.events.append((now, event))
        return {"status": "recorded", "code": code}


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass  # Never log authorization headers or event bodies.

        def valid_request(self, require_auth=True):
            expected = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != expected:
                self.respond(403, {"error": "invalid host"})
                return False
            origin = self.headers.get("Origin", "")
            if origin and not re.fullmatch(r"chrome-extension://[a-p]{32}", origin):
                self.respond(403, {"error": "invalid origin"})
                return False
            if require_auth and not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + store.token):
                self.respond(401, {"error": "pairing required"})
                return False
            return True

        def respond(self, status, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            origin = self.headers.get("Origin", "")
            if re.fullmatch(r"chrome-extension://[a-p]{32}", origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            if not self.valid_request(require_auth=False):
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", self.headers.get("Origin", ""))
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.end_headers()

        def do_GET(self):
            if not self.valid_request(require_auth=self.path != "/health"):
                return
            if self.path == "/health":
                self.respond(200, {"status": "ok"})
            elif self.path == "/events":
                self.respond(200, store.snapshot())
            else:
                self.respond(404, {"error": "unknown route"})

        def do_POST(self):
            if not self.valid_request():
                return
            if self.path != "/events":
                self.respond(404, {"error": "unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                    raise ValueError("invalid request")
                payload = json.loads(self.rfile.read(length))
                result = store.add(payload)
            except (ValueError, TypeError, KeyError, AttributeError, UnicodeDecodeError):
                self.respond(400, {"error": "invalid public page event"})
                return
            self.respond(200, result)
    return Handler


def create_server(port=8765):
    store = EventStore()
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(store)), store


if __name__ == "__main__":
    server, store = create_server()
    print("Stock Council 公开页桥接：http://127.0.0.1:8765", flush=True)
    print("本次配对码（仅当前进程有效，不是账户或模型密钥）：" + store.token, flush=True)
    print("只接收主动记录的公开个股首页查看事件；关闭进程即清空。Ctrl+C 停止。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
