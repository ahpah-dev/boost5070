import os
import sys

for _n in ("stdout", "stderr"):  # pythonw has no console
    if getattr(sys, _n) is None:
        setattr(sys, _n, open(os.devnull, "w"))

from . import server
from .llama import HOME


def main():
    url = server.start()
    try:
        import webview

        webview.create_window("Boost5070", url, width=1280, height=820, min_size=(900, 600), background_color="#0b0c0e")
        webview.start(private_mode=False, storage_path=str(HOME / "webview"))  # keeps chat history between launches
    except Exception:  # no WebView2: fall back to the default browser
        import webbrowser

        webbrowser.open(url)
        input("Boost5070 running in your browser. Press Enter to quit.")
    finally:
        server.engine.unload()


if __name__ == "__main__":
    main()
