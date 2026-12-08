import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from companion.bridge import EventStore, create_server, public_stock


class CompanionTests(unittest.TestCase):
    def payload(self, event_id="0123456789abcdef"):
        return {"kind": "page_view", "code": "002594", "url": "https://basic.10jqka.com.cn/002594/", "event_id": event_id}

    def test_strict_public_url_allowlist(self):
        self.assertEqual(public_stock("https://basic.10jqka.com.cn/002594/")[0], "002594")
        for url in ("https://trade.10jqka.com.cn/002594/", "https://basic.10jqka.com.cn/account/",
                    "https://basic.10jqka.com.cn/002594/?token=secret", "https://basic.10jqka.com.cn/002594/#private",
                    "https://basic.10jqka.com.cn.evil.test/002594/", "https://a:b@basic.10jqka.com.cn/002594/",
                    "https://basic.10jqka.com.cn/002594/private.html", "https://basic.10jqka.com.cn:443/002594/"):
            with self.assertRaises(ValueError, msg=url):
                public_stock(url)

    def test_event_ttl_replay_and_minimal_schema(self):
        store = EventStore()
        self.assertEqual(store.add(self.payload(), now=0)["status"], "recorded")
        self.assertEqual(store.add(self.payload(), now=1)["status"], "duplicate")
        self.assertEqual(store.add(self.payload("a123456789abcdef"), now=.5)["status"], "ignored_double_click")
        store.add(self.payload("a123456789abcdef"), now=2)
        store.add(self.payload("b123456789abcdef"), now=4)
        self.assertEqual(store.snapshot(now=4)["counts_last_60s"]["002594"], 3)
        self.assertEqual(store.snapshot(now=65)["counts_last_60s"], {})
        self.assertEqual(store.snapshot(now=605)["events"], [])
        bad = self.payload()
        bad["account"] = "must never accept"
        with self.assertRaises(ValueError):
            store.add(bad)

    def test_http_pairing_origins_and_real_post_get(self):
        server, store = create_server(0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaises(HTTPError) as error:
                urlopen(base + "/events", timeout=2)
            self.assertEqual(error.exception.code, 401)
            headers = {"Authorization": "Bearer " + store.token, "Content-Type": "application/json"}
            request = Request(base + "/events", data=json.dumps(self.payload()).encode(), headers=headers)
            with urlopen(request, timeout=2) as response:
                self.assertEqual(json.load(response)["status"], "recorded")
            with urlopen(Request(base + "/events", headers=headers), timeout=2) as response:
                self.assertEqual(len(json.load(response)["events"]), 1)
            for origin in ("https://evil.test", "http://localhost:8504"):
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(base + "/events", headers={**headers, "Origin": origin}), timeout=2)
                self.assertEqual(error.exception.code, 403)
            request = Request(base + "/events", data=json.dumps({**self.payload("b123456789abcdef"), "kind": "order"}).encode(), headers=headers)
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=2)
            self.assertEqual(error.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
