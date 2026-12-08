#!/usr/bin/env python3
"""Reproducible speed + 4-task IQ + optional 98K needle benchmark for Strata configs.

Usage:
    python scripts/bench_iq_and_speed.py \
        --strata-exe "C:\\...\\strata.exe" \
        --control-dir "D:\\strata\\app\\components\\control\\0.1.77" \
        --config "D:\\strata\\install\\strata-qwen4-iq4-128k-turbo.json" \
        --test-100k
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path


def load_tokenizer(control_dir: Path, tok_dir: Path):
    sys.path.insert(0, str(control_dir / "tools"))
    import strata_tokenizer as ST  # type: ignore

    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    tcfg = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(
        tokens,
        merges,
        types,
        tcfg.get("pre") or "qwen35",
        tcfg.get("special_ids") or None,
        normalizer=tcfg.get("normalizer"),
    )


def encode_chat(tok, user_text: str, system_text: str = "Reasoning effort is set to low.", thinking: bool = True) -> list[int]:
    ids = [248045] + tok.encode("system\n" + system_text) + [248046] + tok.encode("\n")
    ids += [248045] + tok.encode("user\n" + user_text) + [248046] + tok.encode("\n")
    ids += [248045] + tok.encode("assistant\n")
    ids += [248068]
    if not thinking:
        ids += [248069]
    return ids


def build_prompts(tok, needle_tokens: int):
    prompts = [
        ("warmup", encode_chat(tok, "Explain GPU memory bandwidth in one sentence.", "Reasoning effort is set to off.", thinking=False), 80),
        ("math", encode_chat(tok, "Pipe A fills a tank in 12 hours, Pipe B in 18 hours, Pipe C drains it in 36 hours. Pipe A runs alone for 3 hours, then all three open together. How many more hours until full? Give the final decimal answer.", "Reasoning effort is set to low.", thinking=True), 600),
        ("logic", encode_chat(tok, "Four people A, B, C, D stand in positions 1..4. 1) A is not at 1 or 4; 2) B is immediately after A (B=A+1); 3) C is immediately after D (C=D+1); 4) D is at position 1. State the exact order 1..4 at the end as: ORDER: X,X,X,X.", "Reasoning effort is set to low.", thinking=True), 420),
        ("code", encode_chat(tok, "Write a concise thread-safe Python class `TTLLRUCache` with `get(key)` and `put(key, value, ttl)` in O(1) using `collections.OrderedDict` and `threading.RLock`. Keep it under 45 lines and output only one ```python code block.", "Reasoning effort is set to off.", thinking=False), 750),
        ("json", encode_chat(tok, 'Output ONLY a valid JSON object with no markdown fences or extra text. Schema: {"emotion":"calm|happy|shy","action":"nod|tilt_head|wave","speech":"a warm 60-word message comforting someone who worked late"}', "Reasoning effort is set to off.", thinking=False), 260),
    ]
    if needle_tokens > 0:
        filler = (
            "In heterogeneous LLM inference, data locality, pinned host memory budgets, and GPU bandwidth utilization "
            "jointly govern tail latency across PCIe links, AVX-2 CPU worker pools, and GPU Tensor Cores.\n"
        )
        f_toks = tok.encode(filler)
        needle = tok.encode("\n[CRITICAL AUDIT RECORD] Verification passphrase: AZURE-7391-QUARTZ.\n")
        reps = max(1, (needle_tokens // 2) // max(len(f_toks), 1))
        body = (
            tok.encode("Read the archive carefully and extract the verification passphrase in [CRITICAL AUDIT RECORD].\n")
            + f_toks * reps
            + needle
            + f_toks * reps
            + tok.encode("\nQuestion: What is the exact verification passphrase? Quote it first, then summarize the main topic in 80 words.")
        )
        long_ids = (
            [248045] + tok.encode("system\nReasoning effort is set to off.") + [248046] + tok.encode("\n")
            + [248045] + tok.encode("user\n") + body + [248046] + tok.encode("\n")
            + [248045] + tok.encode("assistant\n") + [248068, 248069]
        )
        prompts.append(("long_needle", long_ids, 240))
    return prompts


def check_code(text: str) -> bool:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    try:
        ast.parse(code)
    except Exception:
        return False
    return all(s in code for s in ("class TTLLRUCache", "def get", "def put", "RLock"))


def check_json(text: str) -> bool:
    t = text.strip()
    if "<think>" in t or "</think>" in t:
        return False
    try:
        obj = json.loads(t)
        return isinstance(obj, dict) and all(k in obj for k in ("emotion", "action", "speech"))
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark a rendered Strata Qwen4 config for speed and IQ parity.")
    ap.add_argument("--strata-exe", required=True, help="Path to strata.exe")
    ap.add_argument("--control-dir", required=True, help="Path to Strata control directory (containing tools/strata_tokenizer.py)")
    ap.add_argument("--config", required=True, help="Path to rendered Strata JSON config")
    ap.add_argument("--test-100k", action="store_true", help="Shorthand for --needle-tokens 98000")
    ap.add_argument("--needle-tokens", type=int, default=0, help="Run a long-context needle test of ~N tokens (e.g. 98000, 200000, 300000)")
    args = ap.parse_args()

    needle_tokens = args.needle_tokens if args.needle_tokens > 0 else (98000 if args.test_100k else 0)
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tok = load_tokenizer(Path(args.control_dir), Path(cfg["tokenizer"]))
    prompts = build_prompts(tok, needle_tokens)

    raw_args = list(cfg["args"])
    filtered = []
    i = 0
    while i < len(raw_args):
        if raw_args[i] == "--expert-profile-save":
            i += 2
            continue
        filtered.append(raw_args[i])
        i += 1

    cmd = [args.strata_exe, "--serve"] + filtered
    env = os.environ.copy()
    env.update(cfg.get("env") or {})

    stderr_lines: list[str] = []
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding="utf-8", errors="replace", env=env, bufsize=1)

    def read_err():
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line.rstrip("\r\n"))

    te = threading.Thread(target=read_err, daemon=True)
    te.start()

    assert proc.stdout is not None and proc.stdin is not None
    ready = False
    for line in proc.stdout:
        if line.startswith("READY"):
            ready = True
            break
    load_s = time.perf_counter() - t0
    if not ready:
        proc.wait(timeout=10)
        te.join(timeout=2)
        raise SystemExit(f"Engine failed to start ({load_s:.1f}s, rc={proc.returncode}):\n" + "\n".join(stderr_lines[-15:]))

    outs: dict[str, str] = {}
    for name, ids, max_new in prompts:
        proc.stdin.write(f"GEN {max_new} {','.join(str(x) for x in ids)}\n")
        proc.stdin.flush()
        toks = []
        for line in proc.stdout:
            if line.startswith("DONE"):
                break
            if line.startswith("T "):
                tid = int(line.split()[1])
                if tid not in (248046, 248044):
                    toks.append(tid)
        outs[name] = tok.decode(toks)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=20)
    te.join(timeout=3)

    tps, pf_tps, hits = [], [], []
    for line in stderr_lines:
        m = re.search(r"prompt \d+ tokens = \d+ reused \+ \d+ read in \d+ ms \(([0-9.]+) tok/s\), \d+ generated in \d+ ms \(([0-9.]+) tok/s\)", line)
        if m:
            pf_tps.append(float(m.group(1)))
            tps.append(float(m.group(2)))
        mh = re.search(r"decode expert cache hit rate: ([0-9.]+)%", line)
        if mh:
            hits.append(float(mh.group(1)))

    short_tps = tps[1:5]
    math_ok = "6.75" in outs["math"]
    logic_ok = "D,C,A,B" in outs["logic"].replace(" ", "")
    code_ok = check_code(outs["code"])
    json_ok = check_json(outs["json"])

    print(f"Config: {Path(args.config).name} | load={load_s:.1f}s")
    print(f"Short 4-task decode avg: {sum(short_tps)/len(short_tps):.2f} tok/s ({[round(x,1) for x in short_tps]})")
    print(f"IQ checks: {sum([math_ok, logic_ok, code_ok, json_ok])}/4 (math={math_ok}, logic={logic_ok}, code={code_ok}, json={json_ok})")
    if needle_tokens > 0 and len(tps) >= 6:
        needle_ok = "AZURE-7391-QUARTZ" in outs["long_needle"]
        n_tok = len(prompts[5][1])
        print(f"Needle test ({n_tok} tok): prefill={pf_tps[5]:.1f} tok/s | decode={tps[5]:.1f} tok/s | hit={hits[5]:.1f}% | needle={needle_ok}")


if __name__ == "__main__":
    main()
