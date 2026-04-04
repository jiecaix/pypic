"""Top-level package for pypic."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("pypic")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["io", "physics", "plot", "processing", "utils"]

_LAZY_EXPORTS = {
    "io": (".io", None),
    "physics": (".physics", None),
    "plot": (".plot", None),
    "processing": (".processing", None),
    "utils": (".utils", None),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(module_name, __name__)
        value = module if attr_name is None else getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
