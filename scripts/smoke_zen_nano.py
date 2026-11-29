#!/usr/bin/env python3
"""Smoke-test a running Hanzo Engine on loopback."""

import argparse
import contextlib
import http.client
import ipaddress
import json
import math
import sys
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

CHAT_URL = "http://127.0.0.1:1234"
EMBEDDING_URL = "http://127.0.0.1:1235"
CHAT_MODEL = "zen-nano"
EMBEDDING_MODEL = "zenlm/zen-embedding-0.6B"
REQUEST_TIMEOUT = 120
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
PROMPT = "Say hello in one short sentence."


class SmokeError(Exception):
    pass


def require(condition, description):
    if not condition:
        raise SmokeError(description)


def loopback_origin(raw):
    try:
        origin = urlsplit(raw)
        port = origin.port
        local = ipaddress.ip_address(origin.hostname or "").is_loopback
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "use an HTTP origin with a literal loopback IP"
        ) from error
    if (
        not local
        or origin.scheme != "http"
        or origin.username is not None
        or origin.path not in ("", "/")
        or origin.query
        or origin.fragment
    ):
        raise argparse.ArgumentTypeError(
            "use an HTTP origin with a literal loopback IP"
        )
    return origin.hostname, 80 if port is None else port


@contextlib.contextmanager
def request(origin, path, timeout, media_types, payload=None):
    with contextlib.closing(
        http.client.HTTPConnection(*origin, timeout=timeout)
    ) as client:
        headers = {"Accept": ", ".join(media_types)}
        if path == "/v1/messages":
            headers["anthropic-version"] = "2023-06-01"
        method = "GET"
        body = None
        if payload is not None:
            method = "POST"
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload)
        client.request(method, path, body, headers)
        with client.getresponse() as response:
            require(response.status == 200, f"{method} {path}: HTTP {response.status}")
            media_type = response.headers.get_content_type()
            require(
                media_type in media_types,
                f"{method} {path}: Content-Type {media_type}, expected {', '.join(media_types)}",
            )
            yield response


def bounded_read(response):
    data = response.read(MAX_RESPONSE_BYTES + 1)
    require(
        len(data) <= MAX_RESPONSE_BYTES, "response exceeds the smoke-test size limit"
    )
    return data


def read_json(origin, path, timeout, payload=None):
    with request(origin, path, timeout, ("application/json",), payload) as response:
        value = json.loads(bounded_read(response))
        require(isinstance(value, dict), f"{path}: expected a JSON object")
        return value


def check_models(origin, expected_id, timeout):
    value = read_json(origin, "/v1/models", timeout)
    models = value.get("data")
    require(isinstance(models, list), "/v1/models: expected a model list")
    require(
        any(
            isinstance(model, dict) and model.get("id") == expected_id
            for model in models
        ),
        f"/v1/models: loaded model {expected_id!r} is missing",
    )


def check_chat(origin, model, timeout):
    value = read_json(
        origin,
        "/v1/chat/completions",
        timeout,
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "max_tokens": 32,
            "enable_thinking": False,
        },
    )
    choices = value.get("choices")
    require(
        isinstance(choices, list) and bool(choices), "chat completion has no choices"
    )
    content = choices[0]["message"].get("content")
    require(
        isinstance(content, str) and bool(content.strip()),
        "chat completion has no text",
    )


def sse_events(response):
    event = "message"
    data = []
    received = 0
    while line := response.readline(MAX_RESPONSE_BYTES + 1):
        received += len(line)
        require(
            received <= MAX_RESPONSE_BYTES,
            "SSE response exceeds the smoke-test size limit",
        )
        line = line.decode("utf-8").rstrip("\r\n")
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if line == "":
            if data:
                yield event, json.loads("\n".join(data))
            event, data = "message", []
        elif field == "event":
            event = value
        elif field == "data":
            data.append(value)


def check_messages(origin, model, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "stream": True,
    }
    saw_start = saw_text = saw_delta = False
    with request(
        origin, "/v1/messages", timeout, ("text/event-stream",), payload
    ) as response:
        for event, value in sse_events(response):
            require(
                value.get("type") == event,
                f"Messages SSE type differs from event {event!r}",
            )
            if event == "ping":
                continue
            if event == "error":
                raise SmokeError("Messages API emitted an SSE error")
            if not saw_start:
                require(
                    event == "message_start",
                    "Messages SSE did not start with message_start",
                )
                saw_start = True
            if event == "content_block_delta":
                delta = value["delta"]
                if delta.get("type") == "text_delta" and delta.get("text"):
                    saw_text = True
            if event == "message_delta":
                saw_delta = True
            if event == "message_stop":
                require(
                    saw_text and saw_delta,
                    "Messages SSE stopped without text and message_delta",
                )
                return
    raise SmokeError("Messages SSE ended before message_stop")


def check_embeddings(origin, model, timeout):
    value = read_json(
        origin,
        "/v1/embeddings",
        timeout,
        {
            "model": model,
            "input": ["hello", "a second sentence"],
            "encoding_format": "float",
        },
    )
    entries = value.get("data")
    require(isinstance(entries, list) and len(entries) == 2, "expected two embeddings")
    widths = set()
    for index, entry in enumerate(entries):
        require(
            entry.get("index") == index,
            f"embedding index {index} is missing or out of order",
        )
        vector = entry.get("embedding")
        require(isinstance(vector, list) and bool(vector), "embedding vector is empty")
        require(
            all(
                type(component) in (int, float) and math.isfinite(component)
                for component in vector
            ),
            "embedding vector has a non-finite or non-numeric component",
        )
        widths.add(len(vector))
    require(len(widths) == 1, "embedding vector widths differ")
    usage = value["usage"]
    prompt, total = usage.get("prompt_tokens"), usage.get("total_tokens")
    require(
        type(prompt) is int and type(total) is int and 0 < prompt <= total,
        "invalid embedding usage",
    )


class ChatPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.app = False
        self.module = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div" and attrs.get("id") == "app":
            self.app = True
        if tag == "script" and attrs.get("type") == "module":
            self.module = attrs.get("src")


def check_ui(origin, timeout):
    with request(origin, "/ui/", timeout, ("text/html",)) as response:
        page = ChatPage()
        page.feed(bounded_read(response).decode("utf-8"))
    require(
        page.app and page.module, "/ui/: missing the chat app mount or JavaScript entry"
    )
    asset = urlsplit(urljoin("/ui/", page.module))
    require(
        not asset.scheme and not asset.netloc and asset.path.startswith("/ui/"),
        "/ui/: expected a local JavaScript entry under /ui/",
    )
    with request(
        origin, asset.path, timeout, ("text/javascript", "application/javascript")
    ) as response:
        require(bool(response.read(1)), f"{asset.path}: empty JavaScript")
    capabilities = read_json(origin, "/ui/v1/capabilities", timeout)
    require(
        type(capabilities.get("search_enabled")) is bool,
        "/ui/: invalid chat capabilities",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-url", type=loopback_origin, default=CHAT_URL)
    parser.add_argument("--chat-model", default=CHAT_MODEL)
    parser.add_argument("--embedding-url", type=loopback_origin, default=EMBEDDING_URL)
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL)
    parser.add_argument(
        "--timeout",
        type=float,
        default=REQUEST_TIMEOUT,
        help="socket timeout in seconds",
    )
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")

    checks = (
        ("/v1/models", check_models, (args.chat_url, args.chat_model)),
        ("/v1/chat/completions", check_chat, (args.chat_url, args.chat_model)),
        ("/v1/messages SSE", check_messages, (args.chat_url, args.chat_model)),
        (
            "/v1/embeddings",
            check_embeddings,
            (args.embedding_url, args.embedding_model),
        ),
        ("/ui/", check_ui, (args.chat_url,)),
    )
    failures = 0
    for label, check, check_args in checks:
        started = time.monotonic()
        try:
            check(*check_args, args.timeout)
        except (
            SmokeError,
            OSError,
            http.client.HTTPException,
            ValueError,
            AttributeError,
            KeyError,
            TypeError,
        ) as error:
            print(f"FAIL {label}: {error}", file=sys.stderr)
            failures += 1
        else:
            print(f"PASS {label} ({time.monotonic() - started:.2f}s)")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
