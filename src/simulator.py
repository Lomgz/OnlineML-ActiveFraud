from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LabelEvent:
    t_label: float
    seq_id: int
    tx_id: int
    x: Dict[str, float]
    y_observed: int
    y_true: int
    is_fast_track: bool
    p_hat_at_arrive: float
    y_pred_at_arrive: int = 0


@dataclass(frozen=True)
class PrecomputedSchedule:
    """Deterministic label schedule generated once before running for a given label_seed."""

    std_t_label: np.ndarray
    std_y_obs: np.ndarray
    fast_t_label: np.ndarray
    fast_y_obs: np.ndarray


def precompute_label_schedule(
    times: np.ndarray,
    y_true: np.ndarray,
    confirm_window_sec: float = 21600.0,
    min_fraud_delay_sec: float = 1800.0,
    fast_track_delay_sec: float = 300.0,
    unreported_fraud_rate: float = 0.05,
    label_seed: int = 42,
) -> PrecomputedSchedule:
    """
    Pre-generate standard and Fast-Track maturity times and observed labels once
    prior to streaming so all strategies face identical schedule randomness for label_seed.
    Legitimate transactions (y_true == 0) always mature deterministically at t + D.
    """
    t_arr = np.asarray(times, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int32)
    n = len(y_arr)

    d_std = float(confirm_window_sec)
    d_min = float(min(min_fraud_delay_sec, confirm_window_sec))
    d_fast = float(fast_track_delay_sec)
    unrep = float(unreported_fraud_rate)

    rng = np.random.default_rng(label_seed)
    u_drop = rng.random(n)
    u_delay = rng.uniform(d_min, d_std, size=n)

    std_t_label = t_arr + d_std
    std_y_obs = np.zeros(n, dtype=np.int32)

    fraud_mask = y_arr == 1
    unreported_fraud = fraud_mask & (u_drop < unrep)
    reported_fraud = fraud_mask & (~unreported_fraud)

    std_t_label[reported_fraud] = t_arr[reported_fraud] + u_delay[reported_fraud]
    std_y_obs[reported_fraud] = 1
    std_t_label[unreported_fraud] = t_arr[unreported_fraud] + d_std
    std_y_obs[unreported_fraud] = 0

    fast_t_label = t_arr + d_fast
    fast_y_obs = y_arr.copy()

    return PrecomputedSchedule(
        std_t_label=std_t_label,
        std_y_obs=std_y_obs,
        fast_t_label=fast_t_label,
        fast_y_obs=fast_y_obs,
    )


class DelayedLabelQueue:
    """
    Causal event heap releasing matured labels when t_label <= t_current.
    Uses precomputed schedule per tx_id when provided (no dynamic RNG draw in push).
    """

    def __init__(
        self,
        confirm_window_sec: float = 21600.0,
        min_fraud_delay_sec: float = 1800.0,
        fast_track_delay_sec: float = 300.0,
        unreported_fraud_rate: float = 0.05,
        schedule: PrecomputedSchedule | None = None,
        seed: int = 42,
    ) -> None:
        if fast_track_delay_sec < 0 or confirm_window_sec <= 0:
            raise ValueError("Delay parameters must be positive.")
        self.confirm_window_sec = float(confirm_window_sec)
        self.min_fraud_delay_sec = float(min(min_fraud_delay_sec, confirm_window_sec))
        self.fast_track_delay_sec = float(fast_track_delay_sec)
        self.unreported_fraud_rate = float(unreported_fraud_rate)
        self.schedule = schedule
        self._rng = np.random.default_rng(seed)
        self._heap: List[Tuple[float, int, LabelEvent]] = []
        self._seq = 0

    def push(
        self,
        tx_id: int,
        t_arrive: float,
        x: Dict[str, float],
        y_true: int,
        is_fast_track: bool = False,
        p_hat_at_arrive: float = 0.0,
        y_pred_at_arrive: int = 0,
    ) -> float:
        y_true_int = int(y_true)
        ft = bool(is_fast_track)

        if self.schedule is not None and 0 <= int(tx_id) < len(self.schedule.std_t_label):
            idx = int(tx_id)
            if ft:
                t_label = float(self.schedule.fast_t_label[idx])
                y_observed = int(self.schedule.fast_y_obs[idx])
            else:
                t_label = float(self.schedule.std_t_label[idx])
                y_observed = int(self.schedule.std_y_obs[idx])
        else:
            if ft:
                t_label = float(t_arrive) + self.fast_track_delay_sec
                y_observed = y_true_int
            elif y_true_int == 1:
                if self._rng.random() < self.unreported_fraud_rate:
                    t_label = float(t_arrive) + self.confirm_window_sec
                    y_observed = 0
                else:
                    delay = float(
                        self._rng.uniform(self.min_fraud_delay_sec, self.confirm_window_sec)
                    )
                    t_label = float(t_arrive) + delay
                    y_observed = 1
            else:
                t_label = float(t_arrive) + self.confirm_window_sec
                y_observed = 0

        self._seq += 1
        event = LabelEvent(
            t_label=t_label,
            seq_id=self._seq,
            tx_id=int(tx_id),
            x=x,
            y_observed=y_observed,
            y_true=y_true_int,
            is_fast_track=ft,
            p_hat_at_arrive=float(p_hat_at_arrive),
            y_pred_at_arrive=int(y_pred_at_arrive),
        )
        heapq.heappush(self._heap, (t_label, self._seq, event))
        return t_label

    def pop_ready(self, t_current: float) -> List[LabelEvent]:
        ready: List[LabelEvent] = []
        t_now = float(t_current)
        while self._heap and self._heap[0][0] <= t_now:
            _, _, event = heapq.heappop(self._heap)
            ready.append(event)
        return ready

    def pending_count(self) -> int:
        return len(self._heap)


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return strictly model features (never include Time or Class)."""
    excluded = {"Time", "Class"}
    return [c for c in df.columns if c not in excluded]


def row_to_feature_dict(row: Any, feature_cols: List[str]) -> Dict[str, float]:
    return {col: float(row[col]) for col in feature_cols}


def prepare_stream_from_zero(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Sort stream chronologically and start directly from index 0."""
    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    feature_cols = get_feature_columns(ordered)
    return ordered, feature_cols


def prepare_temporal_split(
    df: pd.DataFrame,
    warmup_ratio: float = 0.5,
    confirm_window_sec: float = 21600.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    ordered = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    split_idx = int(len(ordered) * warmup_ratio)
    if split_idx <= 0 or split_idx >= len(ordered):
        raise ValueError("Invalid warmup_ratio for dataset size.")

    t_split = float(ordered.iloc[split_idx]["Time"])
    prefix = ordered.iloc[:split_idx]
    test_df = ordered.iloc[split_idx:].reset_index(drop=True)

    matured_mask = (prefix["Time"].astype(float) + float(confirm_window_sec)) <= t_split
    warmup_matured = prefix.loc[matured_mask].reset_index(drop=True)
    warmup_pending = prefix.loc[~matured_mask].reset_index(drop=True)
    feature_cols = get_feature_columns(ordered)

    return warmup_matured, warmup_pending, test_df, feature_cols