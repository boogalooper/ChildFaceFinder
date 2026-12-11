"""Resolve the optional personal preference model without changing the selected mode."""
from pathlib import Path


DEFAULT_PERSONAL_MODEL = Path(__file__).resolve().parents[1] / "models" / "personal_model" / "personal_preference.onnx"


def resolve_personal_path(mode, current, default=None):
    current = str(current or "").strip()
    if mode not in {"personal", "combined"}:
        return current
    if current and Path(current).expanduser().is_file():
        return str(Path(current).expanduser())
    default = Path(default) if default is not None else DEFAULT_PERSONAL_MODEL
    return str(default) if default.is_file() else current
