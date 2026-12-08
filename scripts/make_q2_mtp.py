#!/usr/bin/env python3
"""Quantize Qwen4 1207 MTP Q8_0 GGUF directly into a compact Q2_0 runtime pack (~216 MiB experts).

Usage:
    python scripts/make_q2_mtp.py \
        --control-dir "D:\\strata\\app\\components\\control\\0.1.77" \
        --src-gguf "D:\\strata\\models\\mtp-Qwen4-35B-A3B-Q8_0-1207.gguf" \
        --iq4-dir "D:\\strata\\models\\unsloth\\Qwen4-35B-A3B-UD-IQ4_XS\\mtp-rt-1207-iq4nl" \
        --dst-dir "D:\\strata\\models\\unsloth\\Qwen4-35B-A3B-UD-IQ4_XS\\mtp-rt-1207-q2_0"
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np

NE, H, FF = 256, 2048, 512
Q2_BLOB = 3 * (H * FF * 18 // 64)  # 884,736 bytes per expert (~216 MiB total)


def pack_s2_blob(gu_q2: np.ndarray, dn_q2: np.ndarray) -> bytes:
    gub = gu_q2.reshape(2 * FF, H // 64, 18)
    inter = np.empty_like(gub)
    inter[0::2] = gub[:FF]
    inter[1::2] = gub[FF:]
    dnb = dn_q2.reshape(H, FF // 64, 18)
    out = b"".join([
        inter[:, :, 2:].tobytes(),
        dnb[:, :, 2:].tobytes(),
        inter[:, :, :2].tobytes(),
        dnb[:, :, :2].tobytes(),
    ])
    assert len(out) == Q2_BLOB, len(out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct Q8_0 -> Q2_0 MTP runtime pack builder for Qwen4-35B-A3B.")
    ap.add_argument("--control-dir", required=True, help="Path to Strata control directory (e.g. 0.1.77)")
    ap.add_argument("--src-gguf", required=True, help="Path to mtp-Qwen4-35B-A3B-Q8_0-1207.gguf")
    ap.add_argument("--iq4-dir", required=True, help="Existing prepared MTP runtime dir containing dense.bin / dense.txt")
    ap.add_argument("--dst-dir", required=True, help="Output directory for compact Q2_0 MTP runtime pack")
    ap.add_argument("--draft-vocab", default="", help="Optional draft_vocab.bin path (defaults to <control-dir>/data/draft_vocab.bin)")
    args = ap.parse_args()

    control_dir = Path(args.control_dir).resolve()
    sys.path.insert(0, str(control_dir / "tools"))
    from _paths import gguf_lib  # type: ignore
    import strata_quants as quants  # type: ignore
    from mtp_pack import q2_0  # type: ignore

    gguf = gguf_lib()
    src_gguf = Path(args.src_gguf).resolve()
    iq4_dir = Path(args.iq4_dir).resolve()
    dst = Path(args.dst_dir).resolve()
    draft_vocab = Path(args.draft_vocab).resolve() if args.draft_vocab else control_dir / "data" / "draft_vocab.bin"
    dst.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    reader = gguf.GGUFReader(str(src_gguf))
    tens = {t.name: t for t in reader.tensors}
    prefix = next(k.rsplit("ffn_gate_exps.weight", 1)[0] for k in tens if k.endswith("ffn_gate_exps.weight"))

    gate_t = tens[prefix + "ffn_gate_exps.weight"]
    up_t = tens[prefix + "ffn_up_exps.weight"]
    down_t = tens[prefix + "ffn_down_exps.weight"]
    g_name = gguf.GGMLQuantizationType(int(gate_t.tensor_type)).name
    u_name = gguf.GGMLQuantizationType(int(up_t.tensor_type)).name
    d_name = gguf.GGMLQuantizationType(int(down_t.tensor_type)).name
    g_src, u_src, d_src = np.asarray(gate_t.data), np.asarray(up_t.data), np.asarray(down_t.data)

    with open(dst / "experts.bin", "wb") as f:
        for e in range(NE):
            ge = quants.dequantize(g_src[e], g_name).astype(np.float32, copy=False).reshape(FF, H)
            ue = quants.dequantize(u_src[e], u_name).astype(np.float32, copy=False).reshape(FF, H)
            de = quants.dequantize(d_src[e], d_name).astype(np.float32, copy=False).reshape(H, FF)
            gu_f = np.concatenate([ge, ue], axis=0)
            f.write(pack_s2_blob(q2_0(gu_f), q2_0(de)))
            if (e + 1) % 64 == 0:
                print(f"packed {e + 1}/{NE} experts direct Q8_0 -> Q2_0 ({time.perf_counter() - t0:.1f}s)")

    for name in ("dense.bin", "dense.txt"):
        shutil.copy2(iq4_dir / name, dst / name)
    if draft_vocab.exists():
        shutil.copy2(draft_vocab, dst / "draft_vocab.bin")
    exp_txt = dst / "experts.txt"
    if exp_txt.exists():
        exp_txt.unlink()

    size_mib = (dst / "experts.bin").stat().st_size / (1 << 20)
    print(f"DONE: {dst / 'experts.bin'} = {size_mib:.1f} MiB in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
