"""把真实 NPY 输入转换为 C++ 程序可直接读取的连续 FP32 二进制文件。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()

    x = np.ascontiguousarray(np.load(args.input), dtype=np.float32)
    if x.shape != (1, 3, 512, 512):
        raise ValueError(f"unexpected input shape: {x.shape}")
    Path(args.output).write_bytes(x.tobytes())
    metadata = {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "element_count": int(x.size),
        "byte_size": int(x.nbytes),
        "source": args.input,
        "binary": args.output,
    }
    Path(args.metadata).write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
