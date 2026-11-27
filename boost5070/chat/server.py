"""Local backend for the chat window. Bound to 127.0.0.1, every call needs a per-launch token."""
import hmac
import json
import os
import secrets
import subprocess
import sys
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .llama import MODELS, NO_WINDOW, Engine

HTML = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
TOKEN = secrets.token_hex(16)
engine = Engine()

PICK = ("import tkinter as t, tkinter.filedialog as f; r=t.Tk(); r.withdraw(); r.attributes('-topmost',True); "
        "print(f.askopenfilename(title='Choose a GGUF model', filetypes=[('GGUF models','*.gguf')]))")


def pick_file():
    out = subprocess.run([sys.executable, "-c", PICK], capture_output=True, text=True, creationflags=NO_WINDOW).stdout
    return out.strip()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _host_ok(self):  # blocks DNS-rebinding: only our own origin may talk to us
        return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self._host_ok() or self.path.split("?")[0] != "/":
            return self._send(404, {"error": "not found"})
        self._send(200, HTML.replace("__TOKEN__", TOKEN).encode(), "text/html; charset=utf-8")

    def do_POST(self):
        if not self._host_ok() or not hmac.compare_digest(self.headers.get("X-Token", ""), TOKEN):
            return self._send(403, {"error": "forbidden"})
        n = int(self.headers.get("Content-Length") or 0)
        if n > 50 << 20:
            return self._send(413, {"error": "too large"})
        raw = self.rfile.read(n)
        route = self.path
        try:
            if route == "/api/chat":
                return self._chat(raw)
            a = json.loads(raw or b"{}")
            res = {
                "/api/status": engine.status,
                "/api/models": lambda: {"models": engine.models(), "dir": str(MODELS)},
                "/api/install_engine": lambda: engine.install_engine() or {},
                "/api/fetch": lambda: engine.fetch_model(a["url"]) or {},
                "/api/pick": lambda: {"path": pick_file()},
                "/api/load": lambda: engine.load(a["path"], a.get("ngl", 99), a.get("ctx", 8192)) or {},
                "/api/unload": lambda: engine.unload() or {},
                "/api/open_dir": lambda: os.startfile(MODELS) or {},
            }.get(route)
            if not res:
                return self._send(404, {"error": "not found"})
            self._send(200, res())
        except Exception as e:
            self._send(400, {"error": str(e)})

    def _chat(self, raw):
        try:
            r = engine.chat_request(raw)
        except urllib.error.HTTPError as e:
            return self._send(e.code, e.read())
        except Exception as e:
            return self._send(400, {"error": str(e)})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            while chunk := r.read1(4096):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionError):  # user pressed Stop: closing r aborts generation
            pass
        finally:
            r.close()


def start():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    import threading

    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_port}/"
