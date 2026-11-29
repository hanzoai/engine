import argparse
import contextlib
import io
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import smoke_zen_nano as smoke


def events():
    return b"".join(
        f"event: {value['type']}\ndata: {json.dumps(value)}\r\n\r\n".encode()
        for value in (
            {"type": "message_start"},
            {
                "type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "Hello"},
            },
            {"type": "message_delta"},
            {"type": "message_stop"},
        )
    )


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, content_type, body):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def dispatch(self, payload=None):
        if self.path == "/v1/models":
            value = {"data": [{"id": "zen-nano"}]}
        elif self.path == "/v1/chat/completions" and payload.get("model") == "zen-nano":
            value = {"choices": [{"message": {"content": "Hello"}}]}
        elif self.path == "/v1/messages" and payload.get("stream"):
            self.reply("text/event-stream; charset=utf-8", self.server.message_events)
            return
        elif (
            self.path == "/v1/embeddings"
            and payload.get("model") == smoke.EMBEDDING_MODEL
        ):
            value = {
                "data": [{"index": i, "embedding": [0.2, 0.3]} for i in range(2)],
                "usage": {"prompt_tokens": 5, "total_tokens": 5},
            }
        elif self.path == "/ui/":
            self.reply(
                "text/html",
                b'<div id="app"></div><script type="module" src="./entry.js"></script>',
            )
            return
        elif self.path == "/ui/entry.js":
            self.reply("application/javascript", b"export {};")
            return
        elif self.path == "/ui/v1/capabilities":
            value = {"search_enabled": False}
        else:
            self.send_error(404)
            return
        self.reply("application/json", json.dumps(value).encode())

    def do_GET(self):
        self.dispatch()

    def do_POST(self):
        self.dispatch(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.message_events = events()
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def run_smoke(self):
        out, err = io.StringIO(), io.StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["smoke_zen_nano", "--chat-url", self.url, "--embedding-url", self.url],
            ),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            status = smoke.main()
        return status, out.getvalue(), err.getvalue()

    def test_all_routes(self):
        status, out, err = self.run_smoke()
        self.assertEqual(status, 0, err)
        self.assertEqual(out.count("PASS "), 5)

    def test_truncated_messages_fails_the_run(self):
        self.server.message_events = events().split(b"event: message_stop")[0]
        status, out, err = self.run_smoke()
        self.assertEqual(status, 1)
        self.assertIn("ended before message_stop", err)
        self.assertEqual(out.count("PASS "), 4)

    def test_model_must_be_listed(self):
        with self.assertRaisesRegex(smoke.SmokeError, "loaded model .* is missing"):
            smoke.check_models(smoke.loopback_origin(self.url), "wrong-model", 2)

    def test_rejects_non_loopback_origin(self):
        for url in ("http://example.test", "http://localhost", "http://127.0.0.1/v1"):
            with self.subTest(url=url), self.assertRaises(argparse.ArgumentTypeError):
                smoke.loopback_origin(url)


if __name__ == "__main__":
    unittest.main()
