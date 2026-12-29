"""H4 frozen memory selection."""

from .source import visible

__all__ = ["Selector", "visible"]


def __getattr__(name):
    if name == "Selector":
        from .selector import Selector

        return Selector
    raise AttributeError(name)
