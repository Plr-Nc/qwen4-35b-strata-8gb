#!/usr/bin/env python3
"""Render sanitized Strata config templates into local runnable JSON + .bat files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def build_vars(args: argparse.Namespace) -> dict[str, str]:
    strata_dir = Path(args.strata_dir).resolve()
    local_app = Path(args.local_strata_dir).resolve()
    control_dir = Path(args.control_dir).resolve() if args.control_dir else strata_dir / "app" / "components" / "control" / args.version
    pack_dir = Path(args.pack_dir).resolve() if args.pack_dir else strata_dir / "models" / "packs" / "qwen4-35b-a3b-ud-iq4_xs"
    model_dir = Path(args.model_dir).resolve() if args.model_dir else strata_dir / "models" / "unsloth" / "Qwen4-35B-A3B-UD-IQ4_XS"
    out_dir = Path(args.out_dir).resolve()
    vision_exe = (
        Path(args.vision_exe).resolve()
        if args.vision_exe
        else local_app / "components" / "shapes" / "q4_lite" / "engine" / f"{args.version}-windows-x86_64-cuda-cuda13" / "strata-vision.exe"
    )
    ple_gguf = Path(args.ple_gguf).resolve() if args.ple_gguf else model_dir / "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    df2_pack = Path(args.df2_pack).resolve() if args.df2_pack else model_dir / "dflash2-q4-sel.pack"
    mmproj = Path(args.mmproj_gguf).resolve() if args.mmproj_gguf else model_dir / "mmproj-BF16.gguf"
    mtp_q2_dir = Path(args.mtp_q2_dir).resolve() if args.mtp_q2_dir else model_dir / "mtp-rt-1207-q2_0"

    return {
        "STRATA_DIR": str(strata_dir),
        "CONTROL_DIR": str(control_dir),
        "PACK_DIR": str(pack_dir),
        "MODEL_DIR": str(model_dir),
        "PLE_GGUF": str(ple_gguf),
        "DF2_PACK": str(df2_pack),
        "MMPROJ_GGUF": str(mmproj),
        "MTP_Q2_DIR": str(mtp_q2_dir),
        "VISION_EXE": str(vision_exe),
        "OUT_DIR": str(out_dir),
    }


def replace_recursive(obj, mapping: dict[str, str]):
    if isinstance(obj, str):
        out = obj
        for k, v in mapping.items():
            out = out.replace("{{" + k + "}}", v)
        return out
    if isinstance(obj, list):
        return [replace_recursive(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: replace_recursive(v, mapping) for k, v in obj.items()}
    return obj


def write_bat(bat_path: Path, json_path: Path, env_map: dict[str, str], py_exe: str, server_py: str, control_dir: str, port: int) -> None:
    lines = [
        "@echo off",
        "setlocal",
        f'cd /d "{control_dir}"',
    ]
    for k, v in env_map.items():
        lines.append(f'set "{k}={v}"')
    lines.append(f'"{py_exe}" "{server_py}" --engine strata --config "{json_path}" --port {port}')
    lines.append("endlocal")
    bat_path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    default_local = os.path.join(os.environ.get("LOCALAPPDATA", r"C:\Users\YOU\AppData\Local"), "Strata")

    ap = argparse.ArgumentParser(description="Render Strata Qwen4-35B-A3B config templates into runnable JSON and .bat launchers.")
    ap.add_argument("--strata-dir", required=True, help="Root directory of your Strata installation (e.g. D:\\strata)")
    ap.add_argument("--out-dir", required=True, help="Output directory for generated .json and .bat files")
    ap.add_argument("--version", default="0.1.77", help="Strata engine/control build version (default: 0.1.77)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP server port written into configs and launchers (default: 8080)")
    ap.add_argument("--local-strata-dir", default=default_local, help="Path to %%LOCALAPPDATA%%\\Strata")
    ap.add_argument("--control-dir", default="", help="Override Strata control directory")
    ap.add_argument("--pack-dir", default="", help="Override Qwen4 Strata pack directory")
    ap.add_argument("--model-dir", default="", help="Override Qwen4 GGUF directory")
    ap.add_argument("--ple-gguf", default="", help="Override shard-2 PLE GGUF path")
    ap.add_argument("--df2-pack", default="", help="Override DFlash2 .pack path")
    ap.add_argument("--mmproj-gguf", default="", help="Override mmproj BF16 GGUF path")
    ap.add_argument("--mtp-q2-dir", default="", help="Override 1207 Q2_0 MTP runtime pack directory (optional backup)")
    ap.add_argument("--vision-exe", default="", help="Override strata-vision.exe path")
    args = ap.parse_args()

    mapping = build_vars(args)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    py_exe = str(Path(args.local_strata_dir).resolve() / "components" / "control" / args.version / "python" / "python.exe")
    server_py = str(Path(mapping["CONTROL_DIR"]) / "serve" / "server.py")

    templates = sorted((repo_root / "configs").glob("*.template.json"))
    if not templates:
        raise SystemExit("No *.template.json files found in configs/")

    for tpl in templates:
        data = json.loads(tpl.read_text(encoding="utf-8"))
        rendered = replace_recursive(data, mapping)
        rendered["port"] = args.port
        stem = tpl.name.replace(".template.json", "")
        json_out = out_dir / f"{stem}.json"
        json_out.write_text(json.dumps(rendered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        bat_name = "run-" + stem.replace("strata-", "") + ".bat"
        write_bat(out_dir / bat_name, json_out, rendered.get("env") or {}, py_exe, server_py, mapping["CONTROL_DIR"], args.port)
        print(f"Generated: {json_out.name} + {bat_name}")


if __name__ == "__main__":
    main()
