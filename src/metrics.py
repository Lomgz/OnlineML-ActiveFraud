from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def compute_chunk_k(ref_fraud_rate: float, chunk_size: int) -> int:
    """k = max(1, round(r_t0 * n_chunk))."""
    if chunk_size <= 0:
        return 0
    return max(1, int(round(max(0.0, float(ref_fraud_rate)) * int(chunk_size))))


def expected_precision_at_k_ties(
    y_true: np.ndarray, y_scores: np.ndarray, k: int
) -> Tuple[float, np.ndarray]:
    """
    Expected Precision@k under score ties without arbitrary index tie-breaking.
    Also returns tie-aware top-k selection weights in [0, 1] for consistent
    Recall, Precision, and FP calculation across all models.
    """
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_scores, dtype=np.float64)
    n = len(yt)
    if n == 0 or k <= 0:
        return 0.0, np.zeros(n, dtype=np.float64)

    k_eff = min(int(k), n)
    order = np.argsort(-ys, kind="mergesort")
    sorted_scores = ys[order]
    sorted_y = yt[order]

    cutoff_score = sorted_scores[k_eff - 1]
    strictly_above = sorted_scores > cutoff_score
    tied_at_cutoff = sorted_scores == cutoff_score

    m_above = int(np.sum(strictly_above))
    m_equal = int(np.sum(tied_at_cutoff))
    f_above = int(np.sum(sorted_y[strictly_above] == 1))
    f_equal = int(np.sum(sorted_y[tied_at_cutoff] == 1))

    rem = k_eff - m_above
    if rem <= 0 or m_equal <= 0:
        pr_k = float(f_above / k_eff)
        tie_weight = 0.0
    else:
        rem_clamped = min(rem, m_equal)
        pr_k = float((f_above + rem_clamped * (f_equal / m_equal)) / k_eff)
        tie_weight = float(rem_clamped / m_equal)

    sorted_weights = np.zeros(n, dtype=np.float64)
    sorted_weights[strictly_above] = 1.0
    sorted_weights[tied_at_cutoff] = tie_weight

    orig_weights = np.zeros(n, dtype=np.float64)
    orig_weights[order] = sorted_weights
    return pr_k, orig_weights


def compute_chunk_topk_metrics(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    k: int,
    fast_track_queries: int = 0,
    fast_track_frauds: int = 0,
) -> Dict[str, float]:
    """
    Compute chunk Pr@k (expected under ties) and Recall, Precision, FP
    on the exact same top-k set for every model.
    """
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_scores, dtype=np.float64)
    n = len(yt)
    n_pos = int(np.sum(yt == 1))

    pr_k, weights = expected_precision_at_k_ties(yt, ys, k)
    tp_k = float(np.sum(weights * (yt == 1)))
    fp_k = float(np.sum(weights * (yt == 0)))
    k_eff = min(max(0, int(k)), n)

    recall_k = float(tp_k / n_pos) if n_pos > 0 else 0.0
    precision_k = float(tp_k / k_eff) if k_eff > 0 else 0.0
    verif_yield = (
        float(fast_track_frauds / fast_track_queries) if fast_track_queries > 0 else 0.0
    )

    return {
        "Pr@k": pr_k,
        "Recall": recall_k,
        "Precision": precision_k,
        "TP": tp_k,
        "FP": fp_k,
        "FastTrack_Queries": float(fast_track_queries),
        "FastTrack_Frauds": float(fast_track_frauds),
        "Verification_Yield": verif_yield,
    }