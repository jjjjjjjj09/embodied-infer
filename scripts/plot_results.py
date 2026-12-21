"""根据第二阶段真实评测结果生成可视化图表。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_run(run_dir: Path):
    summary = json.loads((run_dir / "benchmark_summary.json").read_text())
    with (run_dir / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    model_call_samples: list[float] = []
    for path in sorted(run_dir.glob("task_*/episode_*/steps.csv")):
        with path.open() as f:
            for row in csv.DictReader(f):
                if row.get("model_called") == "True":
                    model_call_samples.append(float(row["policy_ms"]))
    return summary, episodes, model_call_samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-dir",
        default=str(ROOT / "results/phase2/candidate/yutongzhu_smolvla_libero_spatial_only_10k_eval_Tesla_T4"),
    )
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    summary, episodes, samples = load_run(run_dir)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    tasks = sorted(summary["per_task"], key=int)
    rates = [summary["per_task"][t]["success_rate"] * 100 for t in tasks]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([f"task {t}" for t in tasks], rates, color="#2b7bba")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Success rate (%)")
    ax.set_title(f"LIBERO-Spatial success rate ({summary['overall']['episodes']} episodes)")
    for i, v in enumerate(rates):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center")
    fig.tight_layout()
    fig.savefig(plots_dir / "success_rate_by_task.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(samples, bins=20, color="#6a3d9a", edgecolor="black", alpha=0.85)
    mean = float(np.mean(samples)) if samples else 0.0
    p95 = float(np.percentile(samples, 95)) if samples else 0.0
    ax.axvline(mean, color="red", linestyle="--", label=f"mean {mean:.1f} ms")
    ax.axvline(p95, color="orange", linestyle="--", label=f"P95 {p95:.1f} ms")
    ax.set_xlabel("Model call wall time (ms)")
    ax.set_ylabel("Count")
    ax.set_title(f"Model call latency distribution (n={len(samples)})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "inference_latency_distribution.png", dpi=160)
    plt.close(fig)

    e2e = summary["end_to_end"]
    inf = summary["inference"]
    stages = {
        "preprocess": inf["preprocess"]["mean_ms"],
        "model call": e2e["model_call_ms"]["mean_ms"],
        "postprocess": inf["postprocess"]["mean_ms"],
        "cache lookup": e2e["cached_action_ms"]["mean_ms"],
        "env step": e2e["env_step_ms"]["mean_ms"],
    }
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(list(stages), list(stages.values()), color="#33a02c")
    ax.set_yscale("log")
    ax.set_ylabel("Mean latency (ms, log scale)")
    ax.set_title("End-to-end stage latency")
    for i, (k, v) in enumerate(stages.items()):
        ax.text(i, v, f"{v:.3g}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(plots_dir / "end_to_end_stage_times.png", dpi=160)
    plt.close(fig)

    mem = inf["gpu_memory"]
    keys = ["allocated_gib", "reserved_gib", "peak_allocated_gib", "peak_reserved_gib"]
    vals = [mem[k] for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(keys, vals, color="#ff7f00")
    ax.set_ylabel("GPU memory (GiB)")
    ax.set_title(f"GPU memory on {mem.get('device', 'unknown')}")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
    fig.tight_layout()
    fig.savefig(plots_dir / "gpu_memory.png", dpi=160)
    plt.close(fig)

    by_task_steps = [float(np.mean([float(e["steps"]) for e in episodes if int(e["task_id"]) == int(t)]))
                     for t in tasks]
    by_task_wall = [float(np.mean([float(e["wall_time_s"]) for e in episodes if int(e["task_id"]) == int(t)]))
                    for t in tasks]
    x = np.arange(len(tasks))
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(x - 0.18, by_task_steps, width=0.36, color="#1f78b4", label="steps")
    ax1.set_ylabel("Steps")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.18, by_task_wall, width=0.36, color="#e31a1c", label="wall seconds")
    ax2.set_ylabel("Wall time (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"task {t}" for t in tasks])
    ax1.set_title("Steps and wall time by task")
    fig.tight_layout()
    fig.savefig(plots_dir / "steps_and_wall_by_task.png", dpi=160)
    plt.close(fig)

    print(json.dumps({
        "run_dir": str(run_dir),
        "plots": sorted(str(p.relative_to(run_dir)) for p in plots_dir.glob("*.png")),
        "model_call_samples": len(samples),
    }, indent=2))


if __name__ == "__main__":
    main()
