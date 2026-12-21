"""多任务评测入口。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.benchmark import load_config, run_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "phase2.yaml"))
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    summary = run_benchmark(cfg)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
