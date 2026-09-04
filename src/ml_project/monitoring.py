"""Small monitoring boundary suitable for metrics, logs, or tracing adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


class PredictionObserver(Protocol):
    def record(
        self, *, latency_seconds: float, succeeded: bool, model_version: str | None
    ) -> None: ...


@dataclass
class NullPredictionObserver:
    def record(self, *, latency_seconds: float, succeeded: bool, model_version: str | None) -> None:
        return None
