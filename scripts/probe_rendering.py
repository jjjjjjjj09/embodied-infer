"""探测 MuJoCo 无窗口渲染后端可用性（egl / osmesa / glfw）。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase1"
PY = sys.executable

PROBE_CODE = """
import mujoco, numpy as np
xml = '<mujoco><worldbody><light pos="0 0 2"/><geom type="plane" size="1 1 .1"/><geom type="sphere" size=".1" pos="0 0 .1"/></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, height=32, width=32); r.update_scene(d); img = r.render()
print('OK', img.shape, float(img.mean()))
"""

def probe(backend: str) -> dict:
    env = os.environ.copy()
    env["MUJOCO_GL"] = backend
    if backend == "egl":
        env["EGL_PLATFORM"] = "surfaceless"
    env.pop("DISPLAY", None)
    proc = subprocess.run([PY, "-c", PROBE_CODE], env=env, capture_output=True, text=True, timeout=60)
    return {
        "backend": backend,
        "ok": proc.returncode == 0 and "OK" in proc.stdout,
        "stdout": proc.stdout.strip()[-300:],
        "stderr": proc.stderr.strip()[-300:],
    }

def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    report = [probe(b) for b in ("egl", "osmesa", "glfw")]
    (RESULTS / "rendering_probe.json").write_text(json.dumps(report, indent=2))
    for r in report:
        print(f"{r['backend']:8s} {'OK' if r['ok'] else 'FAIL'} {r['stdout'] or r['stderr'][:120]}")

if __name__ == "__main__":
    main()
