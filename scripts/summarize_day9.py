"""汇总 Day9 三组 LIBERO 闭环结果并生成图表。"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = ROOT / "results/phase3/onnx/closed_loop/Tesla_T4_Day9"
GROUPS = {
    "A_pytorch": "A PyTorch vision",
    "B_onnx_fp32": "B ONNX FP32 vision",
    "C_onnx_fp16": "C ONNX FP16 vision",
}
PLOTS = RESULT_ROOT / "plots"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def compare_arrays(name: str, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return {
        "name": name,
        "a_shape": list(a.shape),
        "b_shape": list(b.shape),
        "shape_match": a.shape == b.shape,
        "max_abs_error": float(diff.max()) if diff.size else 0.0,
        "mean_abs_error": float(diff.mean()) if diff.size else 0.0,
        "cosine_similarity": float(np.dot(a.ravel(), b.ravel()) / denom) if denom else 0.0,
        "a_has_nan": bool(np.isnan(a).any()),
        "a_has_inf": bool(np.isinf(a).any()),
        "b_has_nan": bool(np.isnan(b).any()),
        "b_has_inf": bool(np.isinf(b).any()),
    }


def action_trajectory_rows(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.empty((0, 7))
    arr = []
    with path.open() as f:
        import csv
        for row in csv.DictReader(f):
            arr.append(json.loads(row["action"]))
    return np.asarray(arr, dtype=np.float64)


def style(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    videos_root = RESULT_ROOT / "videos"
    videos_root.mkdir(exist_ok=True)
    for group in GROUPS:
        link = videos_root / group
        if not link.exists():
            link.symlink_to(Path("..") / group / "full_multitask" / "videos")

    summaries = {
        group: load_json(RESULT_ROOT / group / "full_multitask" / "benchmark_summary.json")
        for group in GROUPS
    }
    single_summaries = {
        group: load_json(RESULT_ROOT / group / "single_task" / "benchmark_summary.json")
        for group in GROUPS
    }

    all_rows: list[dict[str, Any]] = []
    for group in GROUPS:
        path = RESULT_ROOT / group / "full_multitask" / "episodes.csv"
        with path.open() as f:
            import csv
            all_rows.extend(csv.DictReader(f))
    with (RESULT_ROOT / "episodes.csv").open("w", newline="") as f:
        import csv
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    failures = [row for row in all_rows if not str(row["success"]).lower().startswith("true")]
    (RESULT_ROOT / "failures.json").write_text(json.dumps(failures, indent=2, default=str))

    inference_stats = {group: summaries[group]["inference"] for group in GROUPS}
    (RESULT_ROOT / "inference_stats.json").write_text(json.dumps(inference_stats, indent=2, default=str))
    env = summaries["A_pytorch"]["environment"].copy()
    env["onnxruntime_gpu"] = {
        "version": summaries["B_onnx_fp32"]["environment"].get("onnxruntime"),
        "file": summaries["B_onnx_fp32"]["environment"].get("onnxruntime_file"),
        "providers": summaries["B_onnx_fp32"]["environment"].get("providers"),
    }
    (RESULT_ROOT / "environment_snapshot.json").write_text(json.dumps(env, indent=2, default=str))

    # 视觉特征数值对照：同一真实观测，native PyTorch BF16 输出作为参考。
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for group in GROUPS:
        base = RESULT_ROOT / group / "full_multitask" / "numerical"
        arrays[group] = {
            "native": np.load(base / "native_visual.npy"),
            "deployed": np.load(base / "deployed_visual.npy"),
        }
    comparisons = [
        compare_arrays("B_onnx_fp32_vs_native_pytorch", arrays["A_pytorch"]["native"], arrays["B_onnx_fp32"]["deployed"]),
        compare_arrays("C_onnx_fp16_vs_native_pytorch", arrays["A_pytorch"]["native"], arrays["C_onnx_fp16"]["deployed"]),
        compare_arrays("C_onnx_fp16_vs_B_onnx_fp32", arrays["B_onnx_fp32"]["deployed"], arrays["C_onnx_fp16"]["deployed"]),
    ]
    task8_actions = {}
    for group in GROUPS:
        task8_actions[group] = action_trajectory_rows(
            RESULT_ROOT / group / "full_multitask" / "videos" / "task_8" / "episode_00" / "steps.csv"
        )
    for group in ("B_onnx_fp32", "C_onnx_fp16"):
        a, b = task8_actions["A_pytorch"], task8_actions[group]
        n = min(len(a), len(b))
        if n:
            diff = np.abs(a[:n] - b[:n])
            comparisons.append({
                "name": f"{group}_task8_seed1000_action_trajectory_vs_A",
                "a_steps": len(a), "b_steps": len(b), "compared_steps": n,
                "max_abs_action_error": float(diff.max()),
                "mean_abs_action_error": float(diff.mean()),
                "note": "仅描述同一 task/seed 的实际动作差异，不作为严格数值一致性判据。",
            })
    numerical = {
        "reference": "native PyTorch vision frontend, same real observation",
        "threshold_policy": "不套用 FP32 1e-3 阈值；视觉 token 差异仅用于分析，最终以闭环成功率为判据。",
        "comparisons": comparisons,
    }
    (RESULT_ROOT / "numerical_validation.json").write_text(json.dumps(numerical, indent=2, default=str))

    groups = list(GROUPS)
    labels = [GROUPS[g] for g in groups]
    overall = [summaries[g]["overall"] for g in groups]
    success_rates = [o["success_rate"] * 100 for o in overall]
    model_means = [summaries[g]["end_to_end"]["model_call_mean_ms"] for g in groups]
    model_p95 = [summaries[g]["end_to_end"]["model_call_p95_ms"] for g in groups]
    vision_means = [summaries[g]["inference"]["vision_backend"]["latency"].get("mean_ms", 0) for g in groups]
    episode_wall = [summaries[g]["end_to_end"]["episode_wall_mean_s"] for g in groups]
    tasks = ["0", "2", "8"]
    task_steps = {
        g: [summaries[g]["per_task"][t]["mean_steps"] for t in tasks] for g in groups
    }
    task_success = {
        g: [summaries[g]["per_task"][t]["success_rate"] * 100 for t in tasks] for g in groups
    }

    # 成功率
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.bar(labels, success_rates, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("Success rate (%)")
    ax.set_title("LIBERO overall success rate (9 episodes per group)")
    ax.set_ylim(0, 100)
    style(ax)
    for i, v in enumerate(success_rates):
        ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(PLOTS / "01_success_rate.png")
    plt.close(fig)

    # 推理延迟
    x = np.arange(3)
    w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    ax.bar(x - w, model_means, w, label="Model call mean", color="#4C78A8")
    ax.bar(x, model_p95, w, label="Model call P95", color="#F58518")
    ax.bar(x + w, vision_means, w, label="Vision backend mean", color="#54A24B")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Latency (ms)")
    ax.set_title("Inference latency in closed loop")
    ax.legend()
    style(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "02_inference_latency.png")
    plt.close(fig)

    # 分任务完成步数
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    w = 0.25
    for idx, g in enumerate(groups):
        ax.bar(np.arange(3) - w + idx * w, task_steps[g], w, label=labels[idx])
    ax.set_xticks(np.arange(3), [f"Task {t}" for t in tasks])
    ax.set_ylabel("Mean steps")
    ax.set_title("Mean completed steps by task")
    ax.legend()
    style(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "03_steps_by_task.png")
    plt.close(fig)

    # 端到端任务耗时
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    ax.bar(labels, episode_wall, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("Episode wall time (s)")
    ax.set_title("Mean end-to-end episode time")
    style(ax)
    for i, v in enumerate(episode_wall):
        ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(PLOTS / "04_episode_wall_time.png")
    plt.close(fig)

    # 分任务成功率
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    w = 0.25
    for idx, g in enumerate(groups):
        ax.bar(np.arange(3) - w + idx * w, task_success[g], w, label=labels[idx])
    ax.set_xticks(np.arange(3), [f"Task {t}" for t in tasks])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Success rate by task")
    ax.legend()
    style(ax)
    fig.tight_layout()
    fig.savefig(PLOTS / "05_success_rate_by_task.png")
    plt.close(fig)

    comparisons_summary = {
        "A_vs_B_success_rate_delta": round(overall[1]["success_rate"] - overall[0]["success_rate"], 4),
        "A_vs_C_success_rate_delta": round(overall[2]["success_rate"] - overall[0]["success_rate"], 4),
        "B_vs_C_success_rate_delta": round(overall[2]["success_rate"] - overall[1]["success_rate"], 4),
        "B_vs_A_model_call_speedup": round(model_means[0] / model_means[1], 4),
        "C_vs_A_model_call_speedup": round(model_means[0] / model_means[2], 4),
        "C_vs_B_model_call_speedup": round(model_means[1] / model_means[2], 4),
        "C_vs_B_vision_backend_speedup": round(vision_means[1] / vision_means[2], 4) if vision_means[1] else None,
        "C_vs_B_episode_wall_change_percent": round((episode_wall[2] / episode_wall[1] - 1) * 100, 2),
        "single_task_task8_seed1000": {
            g: {
                "success": single_summaries[g]["overall"]["successes"] == 1,
                "steps": single_summaries[g]["overall"]["mean_steps"],
            }
            for g in groups
        },
        "note": "每组仅 9 个 episode，只能作为初步验证，不能宣称统计显著。",
    }
    summary = {
        "groups": {g: {
            "label": GROUPS[g],
            "overall": summaries[g]["overall"],
            "per_task": summaries[g]["per_task"],
            "end_to_end": summaries[g]["end_to_end"],
            "inference": summaries[g]["inference"],
            "numerical_validation": summaries[g]["numerical_validation"],
        } for g in groups},
        "single_task": {g: single_summaries[g]["overall"] for g in groups},
        "comparisons": comparisons_summary,
        "files": {
            "episodes_csv": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/episodes.csv",
            "benchmark_summary": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/benchmark_summary.json",
            "failures": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/failures.json",
            "inference_stats": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/inference_stats.json",
            "numerical_validation": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/numerical_validation.json",
            "environment_snapshot": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/environment_snapshot.json",
            "plots": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/plots",
            "videos": "results/phase3/onnx/closed_loop/Tesla_T4_Day9/videos",
        },
    }
    (RESULT_ROOT / "benchmark_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(comparisons_summary, indent=2, default=str))


if __name__ == "__main__":
    main()
