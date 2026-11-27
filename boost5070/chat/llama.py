"""Manages llama.cpp's llama-server: downloads the official CUDA build, loads GGUFs, reports status."""
import hashlib
import json
import re
import secrets
import socket
import subprocess
import threading
import time
import urllib.request
import zipfile
from collections import deque
from pathlib import Path

HOME = Path.home() / ".boost5070"
BIN, MODELS = HOME / "bin", HOME / "models"
RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=5"
NO_WINDOW = 0x08000000


def _get(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "boost5070"}), timeout=30)


def gpu():
    """(name, vram_gb, max CUDA version the driver supports) or (None, 0, None)."""
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW).stdout.split(",")
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, creationflags=NO_WINDOW).stdout
        v = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", full)
        return q[0].strip(), round(int(q[1]) / 1024), (int(v[1]), int(v[2])) if v else None
    except Exception:
        return None, 0, None


class Engine:
    def __init__(self):
        self.proc, self.port, self.model, self.state, self.err = None, 0, "", "off", ""
        self.key = secrets.token_hex(16)  # llama-server only answers requests carrying this key
        self.log = deque(maxlen=30)
        self.dl = {"active": False, "pct": 0, "msg": ""}
        self.gpu = gpu()
        BIN.mkdir(parents=True, exist_ok=True)
        MODELS.mkdir(parents=True, exist_ok=True)

    # ---- status ----
    def exe(self):
        return next(BIN.rglob("llama-server.exe"), None)

    def status(self):
        return {"engine": bool(self.exe()), "state": self.state, "model": self.model, "err": self.err, "dl": self.dl,
                "gpu": self.gpu[0], "vram": self.gpu[1]}

    def models(self):
        return [{"name": p.name, "path": str(p), "gb": round(p.stat().st_size / 2**30, 2)} for p in sorted(MODELS.glob("*.gguf"))]

    # ---- downloads ----
    def _download(self, url, dest, sha=None):
        h, got = hashlib.sha256(), 0
        with _get(url) as r, open(dest, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while chunk := r.read(1 << 20):
                f.write(chunk)
                h.update(chunk)
                got += len(chunk)
                if total:
                    self.dl["pct"] = round(100 * got / total)
        if sha and h.hexdigest() != sha:
            dest.unlink()
            raise RuntimeError("Checksum mismatch, download discarded")

    def _bg(self, fn):
        if self.dl["active"]:
            raise RuntimeError("A download is already running")
        self.dl = {"active": True, "pct": 0, "msg": ""}

        def run():
            try:
                fn()
                self.dl = {"active": False, "pct": 100, "msg": "Done"}
            except Exception as e:
                self.dl = {"active": False, "pct": 0, "msg": f"Failed: {e}"}

        threading.Thread(target=run, daemon=True).start()

    def install_engine(self):
        """Official llama.cpp Windows CUDA build, the newest one the installed driver can run."""
        def job():
            maxv = self.gpu[2] or (12, 4)
            for rel in json.load(_get(RELEASES)):
                assets = {a["name"]: a for a in rel["assets"]}
                cands = []
                for n in assets:
                    m = re.fullmatch(r"llama-b\d+-bin-win-cuda-(\d+)\.(\d+)-x64\.zip", n)
                    if m and (int(m[1]), int(m[2])) <= maxv and f"cudart-llama-bin-win-cuda-{m[1]}.{m[2]}-x64.zip" in assets:
                        cands.append(((int(m[1]), int(m[2])), n, f"cudart-llama-bin-win-cuda-{m[1]}.{m[2]}-x64.zip"))
                if cands:
                    _, main, rt = max(cands)
                    for n in (main, rt):
                        self.dl.update(pct=0, msg=f"Downloading {n}")
                        z = BIN / n
                        self._download(assets[n]["browser_download_url"], z, assets[n]["digest"].removeprefix("sha256:"))
                        with zipfile.ZipFile(z) as zf:
                            for member in zf.namelist():  # refuse paths escaping BIN
                                if not (BIN / member).resolve().is_relative_to(BIN.resolve()):
                                    raise RuntimeError("Unsafe path in archive")
                            zf.extractall(BIN)
                        z.unlink()
                    return
            raise RuntimeError("No compatible CUDA build found")

        self._bg(job)

    def fetch_model(self, url):
        m = re.fullmatch(r"https://huggingface\.co/([\w.-]+/[\w.-]+)/(?:resolve|blob)/([\w.-]+)/([\w./-]+\.gguf)(?:\?download=true)?", url.strip())
        if not m:
            raise ValueError("Use a huggingface.co link to a .gguf file")
        dest = MODELS / Path(m[3]).name
        self._bg(lambda: (self.dl.update(msg=f"Downloading {dest.name}"),
                          self._download(f"https://huggingface.co/{m[1]}/resolve/{m[2]}/{m[3]}", dest)))

    # ---- server ----
    def load(self, path, ngl=99, ctx=8192):
        p = Path(path)
        if p.suffix.lower() != ".gguf" or not p.is_file():
            raise ValueError("Pick a .gguf file")
        if p.open("rb").read(4) != b"GGUF":
            raise ValueError("Not a valid GGUF file")
        exe = self.exe()
        if not exe:
            raise RuntimeError("Install the engine first")
        self.unload()
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cmd = [str(exe), "-m", str(p), "-ngl", str(max(0, min(int(ngl), 999))), "-c", str(max(512, min(int(ctx), 262144))),
               "--host", "127.0.0.1", "--port", str(self.port), "--api-key", self.key, "--jinja"]
        self.proc = subprocess.Popen(cmd, cwd=exe.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     errors="replace", creationflags=NO_WINDOW)
        self.model, self.state, self.err = p.name, "loading", ""
        self.log.clear()
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()
        threading.Thread(target=self._wait, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        for line in proc.stdout:
            self.log.append(line.rstrip())

    def _wait(self, proc):
        t0 = time.time()
        while proc is self.proc and time.time() - t0 < 300:
            if proc.poll() is not None:
                self.state, self.err = "error", "\n".join(list(self.log)[-6:]) or "llama-server exited"
                return
            try:
                if _get(f"http://127.0.0.1:{self.port}/health").status == 200:
                    self.state = "ready"
                    return
            except Exception:
                pass
            time.sleep(0.5)

    def unload(self):
        p, self.proc, self.state, self.model = self.proc, None, "off", ""
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(5)
            except subprocess.TimeoutExpired:
                p.kill()

    def chat_request(self, body: bytes):
        if self.state != "ready":
            raise RuntimeError("No model loaded")
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        return urllib.request.urlopen(req, timeout=600)
