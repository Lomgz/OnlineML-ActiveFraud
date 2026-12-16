from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_ORDER = [
    "B0_NoAL",
    "B1_Random",
    "B2_TopRisk",
    "B3_Margin",
    "B4_Hybrid",
    "Batch_XGB_NoAL",
    "Batch_XGB_B4AL",
]


def generate_figures_from_dir(out_dir: Path) -> list[Path]:
    chunk_path = out_dir / "chunk_topk_metrics.csv"
    cost_path = out_dir / "cost_sla_metrics.csv"
    ci_path = out_dir / "paired_ci_prk.csv"

    if not (chunk_path.exists() and cost_path.exists() and ci_path.exists()):
        raise FileNotFoundError(f"Missing required CSV files in {out_dir}")

    chunk_df = pd.read_csv(chunk_path)
    cost_df = pd.read_csv(cost_path)
    ci_df = pd.read_csv(ci_path)

    figs_dir = out_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Mean chunk Pr@k per run across seeds
    run_df = (
        chunk_df.groupby(["model", "model_seed", "label_seed"], as_index=False)
        .agg(
            prk_run=("Pr@k", "mean"),
            recall_run=("Recall", "mean"),
            yield_run=("Verification_Yield", "mean"),
            ft_frauds_run=("FastTrack_Frauds", "sum"),
        )
    )
    summary_df = (
        run_df.groupby("model", as_index=False)
        .agg(
            prk_mean=("prk_run", "mean"),
            prk_std=("prk_run", "std"),
            yield_mean=("yield_run", "mean"),
            ft_frauds_mean=("ft_frauds_run", "mean"),
        )
    )
    summary_df["model"] = pd.Categorical(summary_df["model"], categories=MODEL_ORDER, ordered=True)
    summary_df = summary_df.sort_values("model").dropna(subset=["model"]).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(summary_df))
    y = summary_df["prk_mean"].to_numpy(dtype=float)
    yerr = summary_df["prk_std"].fillna(0.0).to_numpy(dtype=float)
    bars = ax.bar(x, y, yerr=yerr, capsize=4, width=0.58, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["model"].astype(str), rotation=20, ha="right")
    ax.set_ylabel("Mean Chunk Pr@k")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Chunk Pr@k Across Runs (Mean ± 1 SD)")
    for bar, val in zip(bars, y):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 0.02, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    p1 = figs_dir / "fig_prk_summary.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(p1)

    # 2. Paired 95% CI of B4_Hybrid - baseline
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    comps = ci_df["comparison"].astype(str).tolist()
    deltas = ci_df["mean_delta_prk"].to_numpy(dtype=float)
    lows = ci_df["ci_low"].to_numpy(dtype=float)
    highs = ci_df["ci_high"].to_numpy(dtype=float)
    pos = np.arange(len(comps))
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.1)
    ax.errorbar(
        deltas,
        pos,
        xerr=[np.maximum(0.0, deltas - lows), np.maximum(0.0, highs - deltas)],
        fmt="o",
        ecolor="#333333",
        elinewidth=1.8,
        capsize=4,
    )
    ax.set_yticks(pos)
    ax.set_yticklabels(comps)
    ax.set_xlabel("Mean ΔPr@k (B4_Hybrid - Baseline)")
    ax.set_title("Paired 95% Confidence Interval of ΔPr@k")
    span = max(float(np.max(highs) - np.min(lows)), 0.1)
    ax.set_xlim(float(np.min(lows)) - 0.04, float(np.max(highs)) + 0.18 * span)
    for i, (d, lo, hi) in enumerate(zip(deltas, lows, highs)):
        ax.text(hi + 0.01, i, f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]", va="center", fontsize=8)
    fig.tight_layout()
    p2 = figs_dir / "fig_paired_ci.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved.append(p2)

    # 3. Chunk Pr@k trajectory across chunks
    traj = chunk_df.groupby(["model", "chunk_id"], as_index=False)["Pr@k"].mean()
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for m in MODEL_ORDER:
        sub = traj[traj["model"] == m].sort_values("chunk_id")
        if sub.empty:
            continue
        ls = "--" if "Batch" in m else "-"
        lw = 2.0 if m in {"B4_Hybrid", "Batch_XGB_B4AL"} else 1.2
        ax.plot(sub["chunk_id"], sub["Pr@k"], label=m, linestyle=ls, linewidth=lw, alpha=0.9)
    ax.set_xlabel("Chunk ID")
    ax.set_ylabel("Mean Chunk Pr@k")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title("Chunk Pr@k Trajectory Across Stream")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    p3 = figs_dir / "fig_chunk_trajectory.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved.append(p3)

    # 4. Online Fast-Track Verification Yield & caught frauds
    online_models = ["B0_NoAL", "B1_Random", "B2_TopRisk", "B3_Margin", "B4_Hybrid"]
    osub = summary_df[summary_df["model"].isin(online_models)].copy()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    x = np.arange(len(osub))
    ff = osub["ft_frauds_mean"].to_numpy(dtype=float)
    vy = osub["yield_mean"].to_numpy(dtype=float)
    bars = ax.bar(x, ff, width=0.52, alpha=0.85, label="Mean Fast-Track Frauds / run")
    ax.set_xticks(x)
    ax.set_xticklabels(osub["model"].astype(str), rotation=15)
    ax.set_ylabel("Mean Fast-Track Frauds / run")
    ax.set_ylim(0.0, max(float(np.max(ff)) * 1.25, 5.0))
    for bar, val in zip(bars, ff):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.0, f"{val:.1f}", ha="center", va="bottom", fontsize=8)
    ax2 = ax.twinx()
    ax2.plot(x, vy, marker="o", linewidth=2.0, color="#c0392b", label="Verification Yield")
    ax2.set_ylabel("Verification Yield", color="#c0392b")
    ax2.set_ylim(0.0, max(float(np.max(vy)) * 1.3, 0.02))
    ax.set_title("Online Fast-Track Frauds & Verification Yield")
    fig.tight_layout()
    p4 = figs_dir / "fig_fasttrack_yield.png"
    fig.savefig(p4, dpi=200)
    plt.close(fig)
    saved.append(p4)

    # 5. Latency (p50 vs p99) from cost_sla_metrics.csv
    cost_agg = cost_df.groupby("model", as_index=False).agg(
        p50=("infer_p50_ms", "mean"),
        p99=("infer_p99_ms", "mean"),
    )
    cost_agg["model"] = pd.Categorical(cost_agg["model"], categories=MODEL_ORDER, ordered=True)
    cost_agg = cost_agg.sort_values("model").dropna(subset=["model"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    x = np.arange(len(cost_agg))
    w = 0.36
    ax.bar(x - w / 2, cost_agg["p50"], width=w, label="Infer p50 (ms/tx)")
    ax.bar(x + w / 2, cost_agg["p99"], width=w, label="Infer p99 (ms/tx)")
    ax.set_xticks(x)
    ax.set_xticklabels(cost_agg["model"].astype(str), rotation=20, ha="right")
    ax.set_ylabel("Latency (ms/tx)")
    ax.set_yscale("log")
    ax.set_title("Inference Latency p50 vs p99 (Log Scale)")
    ax.legend()
    fig.tight_layout()
    p5 = figs_dir / "fig_latency_sla.png"
    fig.savefig(p5, dpi=200)
    plt.close(fig)
    saved.append(p5)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PNG charts from benchmark CSV outputs.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory containing benchmark CSV files")
    args = parser.parse_args()
    paths = generate_figures_from_dir(args.out_dir)
    for p in paths:
        print("Saved figure:", p.resolve())


if __name__ == "__main__":
    main()
