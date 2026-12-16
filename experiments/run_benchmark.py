from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import river
import xgboost

from src.active_learning import CausalQuantileThreshold, VerificationController
from src.drift import ADWINDriftManager
from src.metrics import compute_chunk_k, compute_chunk_topk_metrics
from src.models import BatchXGBoostWrapper, OnlineFraudModel, SemiSupervisedHST
from src.simulator import (
from experiments.plot_v2 import generate_figures_from_dir
    DelayedLabelQueue,
    PrecomputedSchedule,
    prepare_stream_from_zero,
    precompute_label_schedule,
)


def build_feature_dicts(X: np.ndarray, feature_cols: List[str]) -> List[Dict[str, float]]:
    return [dict(zip(feature_cols, row)) for row in X.tolist()]


def event_x_to_vec(x_dict: Dict[str, float], feature_cols: List[str]) -> List[float]:
    return [float(x_dict[c]) for c in feature_cols]


def tune_on_20_to_50_slice(
    times: np.ndarray,
    X: np.ndarray,
    y_true: np.ndarray,
    feature_cols: List[str],
    schedule: PrecomputedSchedule,
    chunk_size: int,
    beta: float,
    confirm_window_sec: float,
    min_fraud_delay_sec: float,
    fast_track_delay_sec: float,
    unreported_fraud_rate: float,
    n_models: int,
    rho_candidates: List[float],
    max_share_candidates: List[float],
    seed: int,
) -> Tuple[float, float]:
    """Tune (rho, max_share_to_split) strictly on the [20%, 50%) slice of the stream."""
    n = len(y_true)
    start_idx = int(0.20 * n)
    end_idx = max(start_idx + 1, int(0.50 * n))
    dicts_all = build_feature_dicts(X, feature_cols)
    budget_per_chunk = max(1, int(round(beta * chunk_size)))

    best_score = -1.0
    best_rho = rho_candidates[0] if rho_candidates else 0.70
    best_split = max_share_candidates[0] if max_share_candidates else 0.99

    for max_share in max_share_candidates:
        for rho in rho_candidates:
            oml = OnlineFraudModel(n_models=n_models, max_share_to_split=max_share, seed=seed)
            hst = SemiSupervisedHST(seed=seed)
            queue = DelayedLabelQueue(
                confirm_window_sec=confirm_window_sec,
                min_fraud_delay_sec=min_fraud_delay_sec,
                fast_track_delay_sec=fast_track_delay_sec,
                unreported_fraud_rate=unreported_fraud_rate,
                schedule=schedule,
                seed=seed,
            )
            thresh_mgr = CausalQuantileThreshold(alert_rate=beta, initial_threshold=0.5)
            ctrl = VerificationController(
                strategy="B4_Hybrid",
                window_size=chunk_size,
                budget_per_window=budget_per_chunk,
                hybrid_top_ratio=rho,
                seed=seed,
            )

            slice_y: List[int] = []
            slice_scores: List[float] = []
            for idx in range(start_idx, end_idx):
                t_now = float(times[idx])
                for ev in queue.pop_ready(t_now):
                    oml.learn_one(ev.x, ev.y_observed)
                    hst.learn_one(ev.x, ev.y_observed)

                p_hat = oml.predict_proba_one(dicts_all[idx])
                h_score = hst.score_one(dicts_all[idx])
                theta = thresh_mgr.get_threshold()
                dec = ctrl.decide(p_hat=p_hat, hst_score=h_score, decision_threshold=theta)
                if dec.should_query and int(y_true[idx]) == 1:
                    ctrl.record_outcome(1)

                queue.push(
                    tx_id=idx,
                    t_arrive=t_now,
                    x=dicts_all[idx],
                    y_true=int(y_true[idx]),
                    is_fast_track=dec.should_query,
                    p_hat_at_arrive=p_hat,
                    y_pred_at_arrive=1 if p_hat >= theta else 0,
                )
                slice_y.append(int(y_true[idx]))
                slice_scores.append(p_hat)
                thresh_mgr.record_score(p_hat)
                if (idx - start_idx + 1) % chunk_size == 0:
                    thresh_mgr.end_chunk()
                    ctrl.end_window()

            r_t0 = max(1e-6, float(np.mean(y_true[: max(1, chunk_size)])))
            k_tune = compute_chunk_k(r_t0, len(slice_y))
            m_tune = compute_chunk_topk_metrics(slice_y, slice_scores, k=k_tune)
            if m_tune["Pr@k"] > best_score:
                best_score = m_tune["Pr@k"]
                best_rho = float(rho)
                best_split = float(max_share)

    return best_rho, best_split


def run_online_from_zero(
    strategy: str,
    times: np.ndarray,
    X: np.ndarray,
    dicts: List[Dict[str, float]],
    y_true: np.ndarray,
    feature_cols: List[str],
    schedule: PrecomputedSchedule,
    chunk_size: int,
    beta: float,
    rho: float,
    max_share_to_split: float,
    confirm_window_sec: float,
    min_fraud_delay_sec: float,
    fast_track_delay_sec: float,
    unreported_fraud_rate: float,
    n_models: int,
    model_seed: int,
    label_seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, float], Dict[int, Tuple[List[List[float]], List[int]]]]:
    n = len(y_true)
    budget_per_chunk = max(1, int(round(beta * chunk_size)))

    oml = OnlineFraudModel(
        n_models=n_models,
        max_share_to_split=max_share_to_split,
        seed=model_seed,
    )
    use_hst = strategy == "B4_Hybrid"
    hst = SemiSupervisedHST(seed=model_seed) if use_hst else None

    queue = DelayedLabelQueue(
        confirm_window_sec=confirm_window_sec,
        min_fraud_delay_sec=min_fraud_delay_sec,
        fast_track_delay_sec=fast_track_delay_sec,
        unreported_fraud_rate=unreported_fraud_rate,
        schedule=schedule,
        seed=label_seed,
    )
    thresh_mgr = CausalQuantileThreshold(alert_rate=beta, initial_threshold=0.5)
    ctrl = VerificationController(
        strategy=strategy,
        window_size=chunk_size,
        budget_per_window=budget_per_chunk,
        hybrid_top_ratio=rho,
        seed=model_seed,
    )
    drift_mgr = ADWINDriftManager(delta=0.002)

    infer_latencies_ms: List[float] = []
    learn_one_times_ms: List[float] = []

    y_scores = np.zeros(n, dtype=np.float64)
    y_preds = np.zeros(n, dtype=np.int32)

    chunk_rows: List[Dict[str, object]] = []
    matured_by_chunk: Dict[int, Tuple[List[List[float]], List[int]]] = {}

    # Reference fraud rate r_t0 from initial window
    ref_n = min(n, chunk_size)
    r_t0 = float(np.mean(y_true[:ref_n])) if ref_n > 0 else 0.0

    chunk_id = 0
    chunk_start = 0
    chunk_matured_X: List[List[float]] = []
    chunk_matured_y: List[int] = []
    chunk_queries = 0
    chunk_ft_frauds = 0

    for i in range(n):
        t_now = float(times[i])
        x_i = dicts[i]
        y_i = int(y_true[i])

        for ev in queue.pop_ready(t_now):
            t_l0 = time.perf_counter()
            oml.learn_one(ev.x, ev.y_observed)
            if use_hst and hst is not None:
                hst.learn_one(ev.x, ev.y_observed)
            learn_one_times_ms.append((time.perf_counter() - t_l0) * 1000.0)
            drift_mgr.update(
                y_pred=ev.y_pred_at_arrive,
                y_true=ev.y_observed,
                current_time=t_now,
            )
            chunk_matured_X.append(event_x_to_vec(ev.x, feature_cols))
            chunk_matured_y.append(int(ev.y_observed))

        t_p0 = time.perf_counter()
        p_hat = oml.predict_proba_one(x_i)
        h_score = hst.score_one(x_i) if (use_hst and hst is not None) else 0.0
        infer_latencies_ms.append((time.perf_counter() - t_p0) * 1000.0)

        theta = thresh_mgr.get_threshold()
        y_pred_i = 1 if p_hat >= theta else 0
        dec = ctrl.decide(p_hat=p_hat, hst_score=h_score, decision_threshold=theta)

        y_scores[i] = p_hat
        y_preds[i] = y_pred_i
        thresh_mgr.record_score(p_hat)

        if dec.should_query:
            chunk_queries += 1
            if y_i == 1:
                ctrl.record_outcome(1)
                chunk_ft_frauds += 1

        queue.push(
            tx_id=i,
            t_arrive=t_now,
            x=x_i,
            y_true=y_i,
            is_fast_track=dec.should_query,
            p_hat_at_arrive=p_hat,
            y_pred_at_arrive=y_pred_i,
        )

        is_chunk_end = ((i + 1 - chunk_start) == chunk_size) or (i == n - 1)
        if is_chunk_end:
            c_slice = slice(chunk_start, i + 1)
            c_len = i + 1 - chunk_start
            k_c = compute_chunk_k(r_t0, c_len)
            cm = compute_chunk_topk_metrics(
                y_true=y_true[c_slice],
                y_scores=y_scores[c_slice],
                k=k_c,
                fast_track_queries=chunk_queries,
                fast_track_frauds=chunk_ft_frauds,
            )
            cm.update(
                {
                    "model": strategy,
                    "model_seed": model_seed,
                    "label_seed": label_seed,
                    "chunk_id": chunk_id,
                    "chunk_n": c_len,
                    "k_c": k_c,
                    "adwin_logs": len(drift_mgr.drift_events),
                }
            )
            chunk_rows.append(cm)

            matured_by_chunk[chunk_id] = (chunk_matured_X, chunk_matured_y)
            chunk_matured_X = []
            chunk_matured_y = []
            chunk_queries = 0
            chunk_ft_frauds = 0

            thresh_mgr.end_chunk()
            ctrl.end_window()
            chunk_id += 1
            chunk_start = i + 1

    lat_arr = np.asarray(infer_latencies_ms, dtype=np.float64)
    learn_arr = np.asarray(learn_one_times_ms, dtype=np.float64)
    cost_row = {
        "model": strategy,
        "model_seed": model_seed,
        "label_seed": label_seed,
        "infer_p50_ms": float(np.percentile(lat_arr, 50)) if len(lat_arr) else 0.0,
        "infer_p99_ms": float(np.percentile(lat_arr, 99)) if len(lat_arr) else 0.0,
        "learn_one_total_ms": float(np.sum(learn_arr)) if len(learn_arr) else 0.0,
        "learn_one_mean_ms": float(np.mean(learn_arr)) if len(learn_arr) else 0.0,
        "retrain_total_ms": 0.0,
        "retrain_max_ms": 0.0,
        "adwin_logs": float(len(drift_mgr.drift_events)),
    }
    return chunk_rows, cost_row, matured_by_chunk


def run_batch_from_zero(
    name: str,
    mode: str,
    X: np.ndarray,
    y_true: np.ndarray,
    feature_cols: List[str],
    chunk_size: int,
    beta: float,
    matured_by_chunk: Dict[int, Tuple[List[List[float]], List[int]]],
    model_seed: int,
    label_seed: int,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    n = len(y_true)
    clf = BatchXGBoostWrapper(feature_cols=feature_cols, mode=mode, seed=model_seed)
    thresh_mgr = CausalQuantileThreshold(alert_rate=beta, initial_threshold=0.5)

    ref_n = min(n, chunk_size)
    r_t0 = float(np.mean(y_true[:ref_n])) if ref_n > 0 else 0.0

    pool_X: List[np.ndarray] = []
    pool_y: List[np.ndarray] = []
    retrain_times_ms: List[float] = []
    chunk_rows: List[Dict[str, object]] = []

    sample_n = min(500, n)
    sample_lat = np.zeros(sample_n, dtype=np.float64)
    for j in range(sample_n):
        row_dict = dict(zip(feature_cols, X[j].tolist()))
        ts = time.perf_counter()
        clf.predict_proba_one(row_dict)
        sample_lat[j] = (time.perf_counter() - ts) * 1000.0

    chunk_id = 0
    for chunk_start in range(0, n, chunk_size):
        chunk_end = min(chunk_start + chunk_size, n)
        c_len = chunk_end - chunk_start
        X_c = X[chunk_start:chunk_end]
        y_c = y_true[chunk_start:chunk_end]

        scores_c = clf.predict_proba_batch(X_c)
        for s in scores_c:
            thresh_mgr.record_score(float(s))

        k_c = compute_chunk_k(r_t0, c_len)
        cm = compute_chunk_topk_metrics(y_true=y_c, y_scores=scores_c, k=k_c)
        cm.update(
            {
                "model": name,
                "model_seed": model_seed,
                "label_seed": label_seed,
                "chunk_id": chunk_id,
                "chunk_n": c_len,
                "k_c": k_c,
                "adwin_logs": 0,
            }
        )
        chunk_rows.append(cm)
        thresh_mgr.end_chunk()

        if mode in {"periodic", "periodic_al"}:
            new_X, new_y = matured_by_chunk.get(chunk_id, ([], []))
            if new_X:
                pool_X.append(np.asarray(new_X, dtype=np.float32))
                pool_y.append(np.asarray(new_y, dtype=np.int32))
                t_r0 = time.perf_counter()
                clf.fit(np.vstack(pool_X), np.concatenate(pool_y))
                retrain_times_ms.append((time.perf_counter() - t_r0) * 1000.0)

        chunk_id += 1

    retrain_arr = np.asarray(retrain_times_ms, dtype=np.float64)
    cost_row = {
        "model": name,
        "model_seed": model_seed,
        "label_seed": label_seed,
        "infer_p50_ms": float(np.percentile(sample_lat, 50)) if len(sample_lat) else 0.0,
        "infer_p99_ms": float(np.percentile(sample_lat, 99)) if len(sample_lat) else 0.0,
        "learn_one_total_ms": 0.0,
        "learn_one_mean_ms": 0.0,
        "retrain_total_ms": float(np.sum(retrain_arr)) if len(retrain_arr) else 0.0,
        "retrain_max_ms": float(np.max(retrain_arr)) if len(retrain_arr) else 0.0,
        "adwin_logs": 0.0,
    }
    return chunk_rows, cost_row


def compute_paired_ci_table(chunk_df: pd.DataFrame) -> pd.DataFrame:
    """
    Average over model_seed first for each (model, label_seed, chunk_id),
    then compute paired delta Pr@k and 95% CI across (label_seed, chunk_id).
    """
    agg_ms = (
        chunk_df.groupby(["model", "label_seed", "chunk_id"], as_index=False)["Pr@k"]
        .mean()
        .rename(columns={"Pr@k": "mean_model_seed_prk"})
    )
    piv = agg_ms.pivot(
        index=["label_seed", "chunk_id"], columns="model", values="mean_model_seed_prk"
    )
    baselines = ["B0_NoAL", "B1_Random", "B2_TopRisk", "B3_Margin"]
    rows: List[Dict[str, object]] = []
    if "B4_Hybrid" not in piv.columns:
        return pd.DataFrame(rows)

    for base in baselines:
        if base not in piv.columns:
            continue
        diffs = (piv["B4_Hybrid"] - piv[base]).dropna().to_numpy(dtype=np.float64)
        m = len(diffs)
        mean_d = float(np.mean(diffs)) if m > 0 else 0.0
        if m > 1:
            se = float(np.std(diffs, ddof=1) / np.sqrt(m))
            ci_low = mean_d - 1.96 * se
            ci_high = mean_d + 1.96 * se
        else:
            ci_low, ci_high = mean_d, mean_d

        rows.append(
            {
                "comparison": f"B4_Hybrid - {base}",
                "mean_delta_prk": mean_d,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "strictly_above_zero": bool(ci_low > 0.0),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Causal Stream AL + Selective Verification Grid")
    parser.add_argument("--data", type=str, default="data/creditcard.csv")
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--beta", type=float, default=0.005)
    parser.add_argument("--confirm-window-sec", type=float, default=21600.0)
    parser.add_argument("--min-fraud-delay-sec", type=float, default=1800.0)
    parser.add_argument("--fast-track-delay-sec", type=float, default=300.0)
    parser.add_argument("--unreported-rate", type=float, default=0.05)
    parser.add_argument("--n-models", type=int, default=10)
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--label-seeds", type=int, nargs="+", default=[101, 202, 303])
    parser.add_argument("--rho-grid", type=float, nargs="+", default=[0.5, 0.7, 0.85])
    parser.add_argument("--max-share-grid", type=float, nargs="+", default=[0.99, 1.0])
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "river_version": river.__version__,
        "xgboost_version": xgboost.__version__,
        "model_seeds": args.model_seeds,
        "label_seeds": args.label_seeds,
        "beta": args.beta,
        "chunk_size": args.chunk_size,
    }
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Versions | river={river.__version__} | xgboost={xgboost.__version__}")

    df = pd.read_csv(args.data)
    stream_df, feature_cols = prepare_stream_from_zero(df)
    times = stream_df["Time"].to_numpy(dtype=np.float64)
    X = stream_df[feature_cols].to_numpy(dtype=np.float32)
    dicts = build_feature_dicts(X, feature_cols)
    y_true = stream_df["Class"].to_numpy(dtype=np.int32)

    all_chunk_rows: List[Dict[str, object]] = []
    all_cost_rows: List[Dict[str, float]] = []
    tuned_params_per_label_seed: List[Dict[str, object]] = []

    for l_seed in args.label_seeds:
        schedule = precompute_label_schedule(
            times=times,
            y_true=y_true,
            confirm_window_sec=args.confirm_window_sec,
            min_fraud_delay_sec=args.min_fraud_delay_sec,
            fast_track_delay_sec=args.fast_track_delay_sec,
            unreported_fraud_rate=args.unreported_rate,
            label_seed=l_seed,
        )
        best_rho, best_max_share = tune_on_20_to_50_slice(
            times=times,
            X=X,
            y_true=y_true,
            feature_cols=feature_cols,
            schedule=schedule,
            chunk_size=args.chunk_size,
            beta=args.beta,
            confirm_window_sec=args.confirm_window_sec,
            min_fraud_delay_sec=args.min_fraud_delay_sec,
            fast_track_delay_sec=args.fast_track_delay_sec,
            unreported_fraud_rate=args.unreported_rate,
            n_models=args.n_models,
            rho_candidates=args.rho_grid,
            max_share_candidates=args.max_share_grid,
            seed=l_seed,
        )
        tuned_params_per_label_seed.append(
            {
                "label_seed": l_seed,
                "tuned_rho": best_rho,
                "tuned_max_share_to_split": best_max_share,
            }
        )
        print(
            f"[label_seed={l_seed}] Tuned on 20-50%: rho={best_rho}, max_share_to_split={best_max_share}"
        )

        for m_seed in args.model_seeds:
            matured_b0: Dict[int, Tuple[List[List[float]], List[int]]] = {}
            matured_b4: Dict[int, Tuple[List[List[float]], List[int]]] = {}

            for strat in ["B0_NoAL", "B1_Random", "B2_TopRisk", "B3_Margin", "B4_Hybrid"]:
                c_rows, cost_row, matured_map = run_online_from_zero(
                    strategy=strat,
                    times=times,
                    X=X,
                    dicts=dicts,
                    y_true=y_true,
                    feature_cols=feature_cols,
                    schedule=schedule,
                    chunk_size=args.chunk_size,
                    beta=args.beta,
                    rho=best_rho,
                    max_share_to_split=best_max_share,
                    confirm_window_sec=args.confirm_window_sec,
                    min_fraud_delay_sec=args.min_fraud_delay_sec,
                    fast_track_delay_sec=args.fast_track_delay_sec,
                    unreported_fraud_rate=args.unreported_rate,
                    n_models=args.n_models,
                    model_seed=m_seed,
                    label_seed=l_seed,
                )
                all_chunk_rows.extend(c_rows)
                all_cost_rows.append(cost_row)
                if strat == "B0_NoAL":
                    matured_b0 = matured_map
                elif strat == "B4_Hybrid":
                    matured_b4 = matured_map

            for b_name, b_mode, b_mat in [
                ("Batch_XGB_NoAL", "periodic", matured_b0),
                ("Batch_XGB_B4AL", "periodic_al", matured_b4),
            ]:
                c_rows, cost_row = run_batch_from_zero(
                    name=b_name,
                    mode=b_mode,
                    X=X,
                    y_true=y_true,
                    feature_cols=feature_cols,
                    chunk_size=args.chunk_size,
                    beta=args.beta,
                    matured_by_chunk=b_mat,
                    model_seed=m_seed,
                    label_seed=l_seed,
                )
                all_chunk_rows.extend(c_rows)
                all_cost_rows.append(cost_row)

    chunk_df = pd.DataFrame(all_chunk_rows)
    cost_df = pd.DataFrame(all_cost_rows)
    ci_df = compute_paired_ci_table(chunk_df)
    tuned_df = pd.DataFrame(tuned_params_per_label_seed)

    chunk_df.to_csv(out_dir / "chunk_topk_metrics.csv", index=False)
    cost_df.to_csv(out_dir / "cost_sla_metrics.csv", index=False)
    ci_df.to_csv(out_dir / "paired_ci_prk.csv", index=False)
    tuned_df.to_csv(out_dir / "tuned_hyperparams.csv", index=False)

    print("Saved outputs to:", out_dir.resolve())
    saved_figs = generate_figures_from_dir(out_dir)
    print("Saved figures:", [str(x.resolve()) for x in saved_figs])


if __name__ == "__main__":
    main()
