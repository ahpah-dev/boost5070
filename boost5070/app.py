"""Boost5070 desktop app: pick a model, see how much faster it runs on your GPU."""
import math
import queue
import threading

import customtkinter as ctk
import torch

from . import engine, models

GREEN, MUTED, BAD = "#76b900", "gray60", "#ff6b5e"
POPULAR = ["resnet50", "resnet18", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny",
           "vit_b_16", "swin_t", "bert-base-uncased", "distilbert-base-uncased", "gpt2"]
COLS = (230, 0, 90, 100, 80, 90)  # label, bar (stretches), ms, samples/s, VRAM, drift


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Boost5070 — GPU inference accelerator")
        self.geometry("1100x700")
        self.minsize(980, 640)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.q, self.rows, self.results = queue.Queue(), [], []
        self._sidebar()
        self._main()
        self.after(100, self._poll)

    # ---- layout ----
    def _sidebar(self):
        s = ctk.CTkFrame(self, width=300, corner_radius=0)
        s.grid(row=0, column=0, sticky="ns")
        s.grid_propagate(False)
        ctk.CTkLabel(s, text="Boost5070", font=("Segoe UI Semibold", 30), text_color=GREEN).pack(anchor="w", padx=24, pady=(28, 0))
        ctk.CTkLabel(s, text="GPU inference accelerator", text_color=MUTED).pack(anchor="w", padx=24)
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            gpu = f"{p.name}\n{p.total_memory / 2**30:.0f} GB · CUDA {torch.version.cuda}"
        else:
            gpu = "No CUDA GPU found"
        ctk.CTkLabel(s, text=gpu, justify="left", fg_color=("gray85", "gray17"), corner_radius=8, padx=12, pady=8).pack(anchor="w", padx=24, pady=(18, 4))

        def field(label):
            ctk.CTkLabel(s, text=label, text_color=MUTED).pack(anchor="w", padx=24, pady=(14, 2))

        field("Model (list, torchvision name, or Hugging Face id)")
        self.model = ctk.CTkComboBox(s, values=POPULAR, width=252)
        self.model.set("resnet50")
        self.model.pack(padx=24)
        field("Batch size")
        self.batch = ctk.CTkEntry(s, width=252)
        self.batch.insert(0, "32")
        self.batch.pack(padx=24)
        field("Image size (px) or sequence length (tokens)")
        self.size = ctk.CTkEntry(s, width=252)
        self.size.insert(0, "224")
        self.size.pack(padx=24)
        field("Low-precision format")
        self.prec = ctk.CTkSegmentedButton(s, values=["FP16", "BF16"], width=252, selected_color=GREEN, selected_hover_color=GREEN, text_color=("black", "white"))
        self.prec.set("FP16")
        self.prec.pack(padx=24)
        self.comp = ctk.CTkCheckBox(s, text="torch.compile stage", fg_color=GREEN, hover_color=GREEN, checkmark_color="black")
        self.comp.pack(anchor="w", padx=24, pady=(18, 0))
        if not engine.HAS_TRITON:
            self.comp.configure(state="disabled", text="torch.compile (needs Triton)")
        self.btn = ctk.CTkButton(s, text="Run benchmark", height=44, font=("Segoe UI Semibold", 15), fg_color=GREEN, hover_color="#8fd400", text_color="black", command=self._run)
        self.btn.pack(fill="x", padx=24, pady=(26, 8))
        self.status = ctk.CTkLabel(s, text="Ready", text_color=MUTED, wraplength=252, justify="left")
        self.status.pack(anchor="w", padx=24)

    def _main(self):
        m = ctk.CTkFrame(self, fg_color="transparent")
        m.grid(row=0, column=1, sticky="nsew", padx=28, pady=28)
        m.grid_columnconfigure(0, weight=1)
        hero = ctk.CTkFrame(m, corner_radius=16)
        hero.grid(sticky="ew")
        self.big = ctk.CTkLabel(hero, text="—", font=("Segoe UI Semibold", 64), text_color=GREEN)
        self.big.pack(anchor="w", padx=28, pady=(18, 0))
        self.sub = ctk.CTkLabel(hero, text="Run a benchmark to see your speedup", text_color=MUTED, font=("Segoe UI", 14))
        self.sub.pack(anchor="w", padx=30, pady=(0, 20))
        self.table = ctk.CTkFrame(m, fg_color="transparent")
        self.table.grid(sticky="ew", pady=(24, 0))
        self.table.grid_columnconfigure(1, weight=1)
        self._header()
        ctk.CTkLabel(m, text="Each row adds one optimization to the one above. Output drift is the relative L2 error vs. the FP32 baseline.",
                     text_color=MUTED, wraplength=700, justify="left").grid(sticky="w", pady=(16, 0))

    def _header(self):
        for c, t in enumerate(("Stage", "Speedup", "Latency", "Samples/s", "VRAM", "Output drift")):
            ctk.CTkLabel(self.table, text=t, text_color=MUTED, anchor="w", width=COLS[c]).grid(row=0, column=c, sticky="w", padx=6, pady=(0, 6))

    def _build_rows(self, precision, compile):
        for w in self.table.winfo_children():
            w.destroy()
        self._header()
        self.rows = []
        for i, (label, _) in enumerate(engine.stages(precision, compile), start=1):
            lab = ctk.CTkLabel(self.table, text=label, anchor="w", width=COLS[0])
            bar = ctk.CTkProgressBar(self.table, height=14, progress_color=GREEN)
            bar.set(0)
            vals = [ctk.CTkLabel(self.table, text="…", anchor="w", width=COLS[c], text_color=MUTED) for c in (2, 3, 4, 5)]
            lab.grid(row=i, column=0, sticky="w", padx=6, pady=7)
            bar.grid(row=i, column=1, sticky="ew", padx=10)
            for c, v in zip((2, 3, 4, 5), vals):
                v.grid(row=i, column=c, sticky="w", padx=6)
            self.rows.append((bar, vals))

    # ---- run ----
    def _run(self):
        try:
            batch, size = int(self.batch.get()), int(self.size.get())
            assert 1 <= batch <= 1024 and 8 <= size <= 1024
        except (ValueError, AssertionError):
            return self._say("Batch must be 1–1024 and size 8–1024", BAD)
        if not torch.cuda.is_available():
            return self._say("No CUDA GPU found — install a CUDA build of PyTorch", BAD)
        prec, comp = self.prec.get().lower(), bool(self.comp.get()) and engine.HAS_TRITON
        self.btn.configure(state="disabled")
        self.results, self.batch_n = [], batch
        self.big.configure(text="…")
        self.sub.configure(text="Working…")
        self._build_rows(prec, comp)
        threading.Thread(target=self._work, args=(self.model.get().strip(), batch, size, prec, comp), daemon=True).start()

    def _work(self, name, batch, size, prec, comp):
        try:
            self.q.put(("status", f"Loading {name}…"))
            model, x = models.load(name, batch, size)
            self.q.put(("status", "Benchmarking — about a minute"))
            for r in engine.ladder(model, x, prec, comp):
                self.q.put(("res", r))
            self.q.put(("done", None))
        except Exception as e:
            self.q.put(("err", f"{type(e).__name__}: {e}"[:300]))

    def _say(self, text, color=MUTED):
        self.status.configure(text=text, text_color=color)

    def _poll(self):
        try:
            while True:
                kind, v = self.q.get_nowait()
                if kind == "status":
                    self._say(v)
                elif kind == "res":
                    self._result(v)
                elif kind == "done":
                    self._say("Done", GREEN)
                    self.btn.configure(state="normal")
                else:
                    self._say(v, BAD)
                    self.big.configure(text="—")
                    self.sub.configure(text="Run failed")
                    self.btn.configure(state="normal")
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _result(self, r):
        self.results.append(r)
        _, vals = self.rows[len(self.results) - 1]
        base = self.results[0].ms
        if r.ms is None:
            vals[0].configure(text="skipped", text_color=BAD)
            return self._say(f"{r.label}: {r.note}", BAD)
        bad = r.err is None or math.isnan(r.err) or r.err > 0.05
        vals[0].configure(text=f"{r.ms:.2f} ms", text_color=("black", "white"))
        vals[1].configure(text=f"{r.thr:,.0f}", text_color=("black", "white"))
        vals[2].configure(text=f"{r.mem_mb:,.0f} MB", text_color=("black", "white"))
        vals[3].configure(text=f"{r.err:.1e}", text_color=BAD if bad else ("black", "white"))
        ok = [x for x in self.results if x.ms]
        top = max(base / x.ms for x in ok)
        for (bar, _), x in zip(self.rows, self.results):
            if x.ms:
                bar.set(base / x.ms / top)
        best = min(ok, key=lambda x: x.ms)
        self.big.configure(text=f"{base / best.ms:.1f}× faster")
        self.sub.configure(text=f"{base:.2f} ms → {best.ms:.2f} ms per batch of {self.batch_n}  ·  {best.thr:,.0f} samples/s  ·  {best.label}")


def main():
    App().mainloop()


if __name__ == "__main__":
    main()
