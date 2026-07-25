"""Typed tool-error formatting, shared by both agents and the Sage wrapper.

Both agents under comparison must surface the same defect identically —
otherwise error-format differences become a confound in the per-category
failure comparison. Everything model-facing goes through these helpers.
"""

import json


def typed_tool_error(error_type: str, message: str, status: int | None = None) -> str:
    error: dict = {"type": error_type, "message": message}
    if status is not None:
        error["status"] = status
    return json.dumps({"error": error})


def format_tool_exception(exc: BaseException) -> str:
    return typed_tool_error("tool_exception", f"{type(exc).__name__}: {exc}")
