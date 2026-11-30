"""Single logging point (contract C7): ``[Camleon] LEVEL: message``."""
from __future__ import annotations

import ida_kernwin

DEBUG_ENABLED: bool = False


def set_debug(flag: bool) -> None:
    global DEBUG_ENABLED
    DEBUG_ENABLED = bool(flag)


def _emit(level: str, msg: str) -> None:
    ida_kernwin.msg(f"[Camleon] {level}: {msg}\n")


def debug(msg: str) -> None:
    if DEBUG_ENABLED:
        _emit("DEBUG", msg)


def info(msg: str) -> None:
    _emit("INFO", msg)


def warn(msg: str) -> None:
    _emit("WARN", msg)


def error(msg: str) -> None:
    _emit("ERROR", msg)


def fmt_ea(ea: int) -> str:
    return f"0x{ea:X}"
