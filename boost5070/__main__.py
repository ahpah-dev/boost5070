import os
import sys

for _n in ("stdout", "stderr"):  # pythonw has no console; tqdm/transformers would crash writing to None
    if getattr(sys, _n) is None:
        setattr(sys, _n, open(os.devnull, "w"))

from .app import App

App().mainloop()
