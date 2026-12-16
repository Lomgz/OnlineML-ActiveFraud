from __future__ import annotations

from typing import Any, Dict, List

from river.drift import ADWIN


class ADWINDriftManager:
    """
    Passive river.drift.ADWIN monitor driven by the 0-1 prediction error stream
    at label maturity time. Logs drift events without mutating decision thresholds
    or sampling ratios.
    """

    def __init__(self, delta: float = 0.002) -> None:
        self.adwin = ADWIN(delta=delta)
        self.total_processed = 0
        self.drift_events: List[Dict[str, Any]] = []

    def update(self, y_pred: int, y_true: int, current_time: float) -> bool:
        self.total_processed += 1
        error = int(int(y_pred) != int(y_true))
        self.adwin.update(error)

        if bool(getattr(self.adwin, "drift_detected", False)):
            self.drift_events.append(
                {
                    "timestamp": float(current_time),
                    "step": self.total_processed,
                    "error_rate": float(getattr(self.adwin, "estimation", float(error))),
                    "action": "log_only",
                }
            )
            return True
        return False