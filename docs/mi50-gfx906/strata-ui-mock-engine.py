#!/usr/bin/env python3
"""A stand-in for the NemoChonk engine, so the UI can be tested without a GPU.

It answers only what strata_ui.py asks: /health, and /v1/chat/completions
(streaming and plain). The reply is fixed, and marked as a mock in the model
name so nobody mistakes it for the real model.

    python3 strata-ui-mock-engine.py --port 8130
    python3 strata_ui.py --port 8131 --engine http://127.0.0.1:8130 --host 127.0.0.1
"""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8130)
parser.add_argument("--host", default="127.0.0.1")
ARGS = parser.parse_args()

SENTENCE = ("Measuring strata_ui.py without a card. **bold**, a list:\n"
            "- one\n- two\n\n```\ncode block\n```\nand an inline `code` mark.")
COUNTER = {"n": 0}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path.startswith("/health"):
            COUNTER["n"] += 0
            self._send(200, json.dumps({
                "status": "ok", "arch": "nemochonk", "model": "mock-engine", "gpus": 1,
                "peer_device": -1, "peer_direct": 0, "mtp": True, "mtp_depth": 2,
                "max_ctx": 33024, "vram_experts": 8207, "total_experts": 14848,
                "requests_served": COUNTER["n"]}))
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(n) or b"{}")
        COUNTER["n"] += 1
        if payload.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for word in SENTENCE.split(" "):
                chunk = {"choices": [{"delta": {"content": word + " "}}]}
                self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                self.wfile.flush()
                time.sleep(0.08)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        else:
            self._send(200, json.dumps({
                "choices": [{"message": {"role": "assistant", "content": SENTENCE}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 24}}))


if __name__ == "__main__":
    ThreadingHTTPServer((ARGS.host, ARGS.port), Handler).serve_forever()
