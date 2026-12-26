"""Scriptable HTTP server on 127.0.0.1 used by the provider tests (never a real remote host)."""
import http.server
import json
import threading
import time


def completion(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


class FakeLLMServer:
    """Records every request; replies from a queue (``reply``) or a default 200 answer."""

    def __init__(self, default_body=None):
        self.requests = []
        self.queue = []
        self.default_body = default_body
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self):
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b""
                outer.requests.append({
                    "method": self.command, "path": self.path, "headers": dict(self.headers), "raw": raw,
                    "body": json.loads(raw) if raw else None,
                })
                status, body, delay = outer.queue.pop(0) if outer.queue else outer.default(self.path)
                time.sleep(delay)
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            do_GET = do_POST = _serve

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def default(self, path):
        base = path.split("?")[0]
        if base.endswith("/models"):
            return 200, {"data": [{"id": "my-model"}, {"id": "other"}]}, 0
        if base.endswith("/api/tags"):
            return 200, {"models": [{"name": "llama3:latest"}]}, 0
        return 200, self.default_body if self.default_body is not None else completion("hello"), 0

    def reply(self, status=200, body=None, delay=0):
        self.queue.append((status, body if body is not None else completion("hi"), delay))

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
