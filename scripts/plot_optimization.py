"""第三阶段优化对比图：仅使用真实实验数据。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(
        ROOT / "results/phase3/pytorch_optimization/Tesla_T4_inference"))
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    inference = load_json(run_dir / "inference_summary.json") or {}
    numerical = load_json(run_dir / "numerical_validation.json") or {}
    groups = list(inference.get("groups", {}).keys())
    if not groups:
        raise SystemExit("没有找到 inference_summary.json 中的有效组数据")

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    means = [inference["groups"][g]["formal_gpu"]["mean_ms"] for g in groups]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(groups, means, color="#2b7bba")
    ax.set_ylabel("Mean GPU Event latency (ms)")
    ax.set_title("PyTorch inference latency by experiment group")
    for i, v in enumerate(means):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(plots_dir / "inference_latency_comparison.png", dpi=160)
    plt.close(fig)

    latency_csv = run_dir / "inference_latency.csv"
    if latency_csv.exists():
        data = {g: [] for g in groups}
        with latency_csv.open() as f:
            for row in csv.DictReader(f):
                if row["group"] in data:
                    data[row["group"]].append(float(row["gpu_event_ms"]))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.boxplot([data[g] for g in groups], labels=groups, showfliers=False)
        ax.set_ylabel("GPU Event latency (ms)")
        ax.set_title(f"Inference latency distribution ({len(data[groups[0]])} runs/group)")
        fig.tight_layout()
        fig.savefig(plots_dir / "inference_latency_distribution.png", dpi=160)
        plt.close(fig)

    peaks = [inference["groups"][g]["gpu_memory"]["peak_allocated_gib"] for g in groups]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(groups, peaks, color="#ff7f00")
    ax.set_ylabel("Peak allocated memory (GiB)")
    ax.set_title("GPU memory by experiment group")
    for i, v in enumerate(peaks):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(plots_dir / "gpu_peak_memory_comparison.png", dpi=160)
    plt.close(fig)

    base = means[0]
    speedups = [base / m if m else 0 for m in means]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(groups, speedups, color="#33a02c")
    ax.axhline(1.0, color="gray", linestyle="--")
    ax.set_ylabel("Speedup vs B0")
    ax.set_title("Inference speedup over FP32/10-step baseline")
    for i, v in enumerate(speedups):
        ax.text(i, v, f"{v:.2f}x", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(plots_dir / "speedup_comparison.png", dpi=160)
    plt.close(fig)

    closed_root = ROOT / "results/phase3/pytorch_optimization/closed_loop_full"
    comparison_path = closed_root / "closed_loop_comparison.json"
    if comparison_path.exists():
        closed = load_json(comparison_path)
        rates = [closed[g]["success_rate"] * 100 for g in groups if g in closed]
        names = [g for g in groups if g in closed]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(names, rates, color="#6a3d9a")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Success rate (%)")
        ax.set_title("Closed-loop success rate (3 tasks x 3 episodes)")
        for i, v in enumerate(rates):
            ax.text(i, v + 2, f"{v:.1f}%", ha="center")
        fig.tight_layout()
        fig.savefig(plots_dir / "closed_loop_success_rate.png", dpi=160)
        plt.close(fig)

        hz = [closed[g]["control_hz"] for g in groups if g in closed]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(names, hz, color="#1f78b4")
        ax.set_ylabel("Closed-loop control frequency (Hz)")
        ax.set_title("Closed-loop frequency by group")
        for i, v in enumerate(hz):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
        fig.tight_layout()
        fig.savefig(plots_dir / "closed_loop_frequency.png", dpi=160)
        plt.close(fig)

        shares = []
        valid_names = []
        keys = ["model_call", "cached_action", "env_step", "video_capture", "video_encode"]
        for g in names:
            p = closed_root / f"{g}_summary.json"
            s = load_json(p)
            if not s:
                continue
            sh = s["end_to_end"].get("cumulative_share_pct", {})
            shares.append([sh.get(k, 0) for k in keys])
            valid_names.append(g)
        if shares:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            bottom = [0] * len(valid_names)
            colors = ["#e31a1c", "#fb9a99", "#33a02c", "#1f78b4", "#b2df8a"]
            for idx, key in enumerate(keys):
                vals = [row[idx] for row in shares]
                ax.bar(valid_names, vals, bottom=bottom, label=key, color=colors[idx])
                bottom = [b + v for b, v in zip(bottom, vals)]
            ax.set_ylabel("Share of episode wall time (%)")
            ax.set_title("Cumulative stage time share per episode")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(plots_dir / "end_to_end_stage_share.png", dpi=160)
            plt.close(fig)

    print(json.dumps({
        "plots": sorted(str(p.relative_to(run_dir)) for p in plots_dir.glob("*.png")),
        "groups": groups,
    }, indent=2))


if __name__ == "__main__":
    main()
