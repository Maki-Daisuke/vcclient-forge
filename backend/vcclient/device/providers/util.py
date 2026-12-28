from __future__ import annotations

from typing import Any


def configure_single_thread_boost_session_options(so: Any) -> None:
    """Limit ORT session pools to 1 non-spinning thread when GPU Boost has no CPU fallback."""
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")


def parse_vram_string(val: str | None) -> int:
    """Parse human-readable VRAM string like '128 MB' or '8 GB' into bytes."""
    if not val:
        return 0
    parts = val.strip().split()
    if not parts:
        return 0
    try:
        num = float(parts[0])
        unit = parts[1].upper() if len(parts) > 1 else "B"
        multipliers = {
            "B": 1,
            "KB": 1024,
            "MB": 1024 * 1024,
            "GB": 1024 * 1024 * 1024,
            "TB": 1024 * 1024 * 1024 * 1024,
        }
        return int(num * multipliers.get(unit, 1))
    except Exception:
        return 0
