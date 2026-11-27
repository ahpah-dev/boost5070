__all__ = ["Boosted", "boost", "bench", "ladder"]


def __getattr__(name):  # lazy: the chat app must not import torch
    if name in __all__:
        from . import engine

        return getattr(engine, name)
    raise AttributeError(name)
