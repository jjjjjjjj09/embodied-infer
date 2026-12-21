"""第三阶段闭环评测入口：按实验组运行单任务或完整 3x3 对照。"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import BenchmarkConfig, environment_snapshot, run_benchmark
from inference.optimization import ExperimentGroup, speedup


def load_experiments(path: Path) -> tuple[dict, list[ExperimentGroup]]:
    cfg = yaml.safe_load(path.read_text())
    return cfg, [ExperimentGroup(**g) for g in cfg["groups"]]


def build_config(cfg: dict, group: ExperimentGroup, mode: str) -> BenchmarkConfig:
    root = ROOT
    model = cfg["model"]
    env = cfg["env"]
    base_results = root / cfg["output"]["results_dir"]
    seeds = [int(cfg["inference_benchmark"]["seed"])] if mode == "single" else \
        [int(s) for s in cfg["benchmark"]["seeds"]]
    task_ids = [int(env["task_id"])] if mode == "single" else \
        [int(t) for t in env["task_ids"]]
    return BenchmarkConfig(
        suite=env["suite"],
        task_ids=task_ids,
        seeds=seeds,
        image_size=int(env["image_size"]),
        max_steps=int(env["max_steps"]),
        model_path=root / model["path"],
        results_dir=base_results / f"closed_loop_{mode}",
        render_every=int(cfg["benchmark"]["render_every"]),
        repo_id=model.get("repo_id", ""),
        n_action_steps=group.n_action_steps,
        model_overrides={"n_action_steps": group.n_action_steps},
        rename_map=model.get("camera_rename", {}),
        control_mode=env.get("control_mode", "relative"),
        num_steps_wait=int(env.get("num_steps_wait", 10)),
        precision=group.precision,
        num_denoising_steps=group.num_denoising_steps,
        group_name=group.name,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase3_experiments.yaml"))
    parser.add_argument("--mode", choices=["single", "full"], default="single")
    parser.add_argument("--groups", nargs="*", default=None,
                        help="只运行指定实验组，例如 B0_fp32_steps10")
    args = parser.parse_args()

    cfg, groups = load_experiments(Path(args.config))
    if args.groups:
        groups = [g for g in groups if g.name in args.groups]
    results_root = ROOT / cfg["output"]["results_dir"] / f"closed_loop_{args.mode}"
    results_root.mkdir(parents=True, exist_ok=True)
    (results_root / "environment_snapshot.json").write_text(
        json.dumps(environment_snapshot(), indent=2))

    summaries: dict[str, dict] = {}
    for group in groups:
        print(f"=== CLOSED LOOP {args.mode}: {group.name} ===", flush=True)
        config = build_config(cfg, group, args.mode)
        t0 = time.perf_counter()
        summary = run_benchmark(config)
        summary["wall_clock_total_s"] = round(time.perf_counter() - t0, 3)
        summaries[group.name] = summary
        (results_root / f"{group.name}_summary.json").write_text(
            json.dumps(summary, indent=2, default=str))
        print(json.dumps({
            "group": group.name,
            "success_rate": summary["overall"]["success_rate"],
            "mean_steps": summary["overall"]["mean_steps"],
            "inference_mean_ms": summary["inference"]["inference"]["mean_ms"],
            "control_hz": summary["end_to_end"]["action_frequency_hz"]["mean"],
            "wall_clock_total_s": summary["wall_clock_total_s"],
        }, indent=2), flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_path = results_root / "closed_loop_comparison.json"
    comparison = {}
    b0 = summaries.get(groups[0].name) if groups else None
    b0_ms = None
    if b0 is not None:
        b0_ms = b0["inference"]["inference"]["mean_ms"]
    for name, s in summaries.items():
        ms = s["inference"]["inference"]["mean_ms"]
        comparison[name] = {
            "success_rate": s["overall"]["success_rate"],
            "mean_steps": s["overall"]["mean_steps"],
            "inference_mean_ms": ms,
            "speedup_vs_b0": speedup(b0_ms, ms) if b0_ms else None,
            "control_hz": s["end_to_end"]["action_frequency_hz"]["mean"],
            "total_wall_s": s["wall_clock_total_s"],
        }
    summary_path.write_text(json.dumps(comparison, indent=2))
    print("saved", summary_path)


if __name__ == "__main__":
    main()
