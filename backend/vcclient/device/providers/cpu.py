from __future__ import annotations

import os
from typing import Any

import onnxruntime


def get_default_cpu_intra_op_num_threads() -> int:
    """Return default intra-op thread count for CPUExecutionProvider sessions."""
    return max(1, (os.cpu_count() or 2) // 2)


def configure_cpu_session_options(
    so: onnxruntime.SessionOptions,
    *,
    allow_spinning: bool = False,
) -> None:
    """Configure SessionOptions tuned for CPU inference."""
    so.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
    so.intra_op_num_threads = get_default_cpu_intra_op_num_threads()
    so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")


def resolve_cpu_provider() -> tuple[list[str], list[dict[str, Any]]]:
    """Return default CPUExecutionProvider configuration."""
    return ["CPUExecutionProvider"], [{}]
