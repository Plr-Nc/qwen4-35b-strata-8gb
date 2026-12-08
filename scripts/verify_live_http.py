#!/usr/bin/env python3
"""End-to-end live OpenAI HTTP verifier for rendered Strata server configs.

Usage:
    python scripts/verify_live_http.py \
        --python-exe "%LOCALAPPDATA%\\Strata\\components\\control\\0.1.77\\python\\python.exe" \
        --control-dir "D:\\strata\\app\\components\\control\\0.1.77" \
        --config "D:\\strata\\install\\strata-qwen4-iq4-1m-turbo.json" \
        --port 8088
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path


def wait_ready(port: int, timeout_s: float = 90.0) -> dict | None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            pass
        time.sleep(1.0)
    return None


def chat_req(port: int, model: str, prompt: str, max_tokens: int = 300) -> tuple[float, int, str]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = data.get("usage") or {}
    ct = int(usage.get("completion_tokens") or 0)
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or msg.get("reasoning_content") or "").strip()
    return ct / max(dt, 1e-6), ct, content


def main() -> None:
    default_py = os.path.join(
        os.environ.get("LOCALAPPDATA", r"C:\Users\YOU\AppData\Local"),
        "Strata", "components", "control", "0.1.77", "python", "python.exe",
    )
    ap = argparse.ArgumentParser(description="Verify a rendered Strata JSON config over OpenAI HTTP.")
    ap.add_argument("--config", required=True, help="Path to rendered Strata JSON config")
    ap.add_argument("--control-dir", required=True, help="Path to Strata control directory")
    ap.add_argument("--python-exe", default=default_py, help="Path to Strata bundled python.exe")
    ap.add_argument("--port", type=int, default=8088, help="Port to launch on (default: 8088)")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    control_dir = Path(args.control_dir).resolve()
    server_py = control_dir / "serve" / "server.py"
    model = cfg.get("model_name") or "qwen4-35b-a3b-ud-iq4_xs"

    env = os.environ.copy()
    env.update(cfg.get("env") or {})
    print(f"=== LIVE HTTP VERIFY: {cfg_path.name} (port {args.port}) ===")

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [args.python_exe, str(server_py), "--engine", "strata", "--config", str(cfg_path), "--port", str(args.port)],
        cwd=str(control_dir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        models = wait_ready(args.port, timeout_s=90.0)
        boot_s = time.perf_counter() - t0
        if not models:
            raise RuntimeError(f"Server did not become ready within 90s (poll={proc.poll()})")
        print(f"  [READY] in {boot_s:.1f}s | models={[m['id'] for m in models.get('data', [])]}")
        tps_w, n_w, _ = chat_req(args.port, model, "Explain GPU VRAM bandwidth in one sentence.", max_tokens=80)
        tps_1, n_1, _ = chat_req(args.port, model, "Write a clean Python function implementing an O(1) LRU cache with brief comments.", max_tokens=300)
        tps_2, n_2, out_2 = chat_req(args.port, model, "Explain why running 1M context on 8GB VRAM needs KV streaming plus an adaptive MoE expert cache.", max_tokens=280)
        print(f"  [HTTP] warmup={tps_w:.1f} tok/s ({n_w}t) | code_py={tps_1:.1f} tok/s ({n_1}t) | tech={tps_2:.1f} tok/s ({n_2}t)")
        print(f"  [SAMPLE] {out_2.replace(chr(10), ' ')[:160]}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
