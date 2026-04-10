"""YOLO26 integration hooks.

This module intentionally keeps initialization lazy so environments without
Ultralytics/YOLO weights can still run tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class YOLO26Runtime:
    model_name: str
    loaded: bool
    backend: str



def load_yolo26(model_name: str, backend: str = "auto") -> tuple[YOLO26Runtime, Any | None]:
    try:
        from ultralytics import YOLO  # type: ignore

        model = YOLO(model_name)
        return YOLO26Runtime(model_name=model_name, loaded=True, backend=backend), model
    except Exception:
        return YOLO26Runtime(model_name=model_name, loaded=False, backend=backend), None
