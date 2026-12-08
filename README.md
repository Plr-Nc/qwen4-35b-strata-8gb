# Qwen4-35B-A3B on 8 GB VRAM (Strata 0.1.77 · 128K / 256K / 1M)

[English](./README.md) | [简体中文](./README.zh-CN.md) | [Full Benchmark Archive](./benchmarks/RESULTS.md)

**136.2 tok/s average decode (138.1 tok/s peak) and 948 tok/s average prefill at 1M context on an 8 GB RTX 5060 Laptop GPU + 32 GB DDR5-4800 RAM** — running **Qwen4-35B-A3B (`UD-IQ4_XS`)** with **Strata `0.2.29` (engine `0.1.77`, CUDA 13)** and **DFlash2** speculative decoding.

<p align="center">
  <img src="./assets/1m-turbo-136tps.png" alt="Strata Monitor: 136.2 t/s Decode avg (max 138.1), 948 t/s Prefill avg (max 1,145) at 1M context" width="380" />
</p>

> **Transparency note:** The `136.2 t/s` screenshot above was captured during live long-output sessions (DeepSeek Harness) using the **`1M Turbo`** config (`STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`, mild tail-expert approximation on VRAM misses). Every tier below is provided in **both Strict Lossless (`SKIP=0`)** and **Turbo (`SKIP=5`)** variants, verified on 4-task intelligence checks and real 100K / 200K / 300K needle-in-a-haystack prompts.

---

## Hardware & Software Baseline

| Component | Spec |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Laptop GPU (`8,151 MiB` GDDR7, Blackwell `sm_120`, 26 SMs, 384 GB/s, 115 W, PCIe x8) |
| **CPU** | Intel Core i7-13645HX (6 P-cores / 12T + 8 E-cores, AVX-2) |
| **RAM** | 31.7 GiB DDR5-4800 (dual-channel mixed sticks, ~76.8 GB/s theoretical peak) |
| **OS / Engine** | Windows 11 · Strata `0.2.29` (`engine 0.1.77`, CUDA 13 `q4_lite`) |
| **Model** | Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (40 layers, 256 routed experts/layer = 10,240 experts, Top-8 + shared) |
| **Drafter** | `DFlash2 Q4-sel` (`dflash2-q4-sel.pack`, 399 MiB VRAM, `--draft-tap block-input`, 106K draft vocab) |

---

## Headline Results (128K / 256K / 1M)

| Tier & Mode | Config Template | Short Bench Avg | Single-Task Peak | Long-Context Filled Decode | Long Prefill | IQ + Needle |
|---|---|---:|---:|---:|---:|---|
| **128K Strict Lossless (`SKIP=0`)** | [`128k-lossless`](./configs/strata-qwen4-iq4-128k-lossless.template.json) | `112.0–113.8 t/s` | `150–163 t/s` | `79.6 t/s` @ 98K (`k8v4`) | `1,607 t/s` | **5/5 PASS** |
| **128K Turbo (`SKIP=5`, recommended)** | [`128k-turbo`](./configs/strata-qwen4-iq4-128k-turbo.template.json) | **`134.3 t/s`** | **`192.5 t/s`** | **`80.0–90.7 t/s`** @ 98K | `1,583–1,612 t/s` | **5/5 PASS** |
| **256K Strict Lossless (`SKIP=0`)** | [`256k-lossless`](./configs/strata-qwen4-iq4-256k-lossless.template.json) | `102.3–108.8 t/s` | `110+ t/s` | `75.5 t/s` @ 200K | `1,360 t/s` | **PASS** |
| **256K Turbo (`SKIP=5`)** | [`256k-turbo`](./configs/strata-qwen4-iq4-256k-turbo.template.json) | `115.8 t/s` | `139.2 t/s` | `91.9 t/s` @ 200K | `1,362 t/s` | **PASS** |
| **1M Strict Lossless (`SKIP=0`)** | [`1m-lossless`](./configs/strata-qwen4-iq4-1m-lossless.template.json) | `77.8–85.1 t/s` | `93.1 t/s` | `56.6 t/s` @ 300K | `1,093 t/s` | **PASS** |
| **1M Turbo (`SKIP=5` · 136 t/s build)** | [`1m-turbo`](./configs/strata-qwen4-iq4-1m-turbo.template.json) | `103.9–106.6 t/s` (bench)<br>**`136.2 t/s` (live Harness)** | **`138.1 t/s`** (live) | **`77.9 t/s`** @ 300K | `1,089 t/s` | **PASS** |

*Why is live Harness throughput (`136.2 t/s`) higher than short cold benchmarks (`104–107 t/s`)?*
During continuous multi-turn coding/reasoning sessions, the asynchronous adaptive tier warms the 1,360 GPU expert slots up to **75%–80% hit rate** (from only 13.3% of total experts!), while structured text pushes DFlash2 + suffix acceptance to **64%–73%** (yielding 5–6 verified tokens per forward window). On the exact same 5,200-token long-output test, `1M Lossless (SKIP=0)` achieves **73.3%–74.8%** of `1M Turbo (SKIP=5)` speed (~`100–102 t/s` equivalent in live Harness sessions).

---

## How the 6-Layer Optimization Stack Works

### 1. Memory Architecture: Solving the 1M-on-32GB-RAM Paging Cliff (24.3 → 85.1 t/s, Lossless)
A naive 1M launch locks `5.63 GiB` of pinned `q4_0` KV cache plus a `16.25 GiB` full expert arena plus ~9 GiB Windows OS — exceeding 31.7 GiB physical RAM and collapsing into SSD paging (`24.3 tok/s`).

**The fix (1M tier):**
- `--kv q4_0 --kv-resident 20480`: Keep only `20,480` hot KV cells/QSA layer in VRAM (**99.91%–99.97%** VRAM KV hit rate in live use) and the full 1M KV in `5.63 GiB` pinned RAM.
- `--resident-experts` + `--ram-keep-gib 0` + `STRATA_RESIDENT_HEADROOM_GIB=1.5` + `STRATA_ARENA_PIN_GIB=0`: Store **only the VRAM complement** (`~14.9–15.5 GiB`) locked in RAM via Windows `VirtualLock`, leaving CUDA page-lock budget for the 1M KV. Result: **zero SSD reads during decode (`file_blobs = 0`)**.
- `--conversation-cache-mib 0` + disable CPU vision on 1M to keep total RAM safely under 31.7 GiB.
- `--rope-scaling yarn --rope-scale 4`: Smooth YaRN ×4 extension beyond the 262K native RoPE horizon.

**8 GB VRAM Partition (1M):**
- Dense projections + Q6_K head + Q8_0 HC + base pack: `~2.39 GiB`
- 1M QSA Indexer (`1,280 B/tok × 1M`) + 20K resident KV window: `~1.4–1.5 GiB`
- DFlash2 Q4-sel drafter (`399 MiB`) + 1..8 CUDA Graph verify buffers (`67 MiB`): `~0.47 GiB`
- **GPU Expert Cache (`1,360` slots = 34/layer × 40 layers)**: **`2.16 GiB`**
- CUDA context + `--vram-reserve-mib 128` safety margin.

### 2. Quantization & Drafter Selection (Lossless)
- **`UD-IQ4_XS` beats `UD-IQ3_XXS` by +22–26 tok/s**: Although IQ3 fits ~500 more GPU slots, quantization noise degrades DFlash2 draft acceptance (`66.7% → 48.6–56.1%`) and breaks strict JSON formatting.
- **`DFlash2 Q4-sel` beats every MTP drafter** (old MTP, official 1207 `IQ4_NL` MTP, and direct Q8→`Q2_0` 1207 MTP). Setting `--draft-fallback none` saves ~0.9 GiB VRAM for expert slots.
- **Critical `server.py` gotcha:** Always set `"drafting": "manual"` in the JSON config; otherwise Strata's control layer silently rewrites `--spec 8 --draft-conf 0.35` down to `--spec 6 --draft-conf 0.8`.

### 3. Async Adaptive Tier + 9 Ablation-Verified Blackwell Kernels (+13.6% Lossless)
- `--adapt-async 1` alone delivers **+7.8%** lossless gain by overlapping expert cache swaps between verify windows.
- 9 individually ablated `0.1.77` micro-kernels deliver another **+5.8%** lossless gain:
  `STRATA_Q6K_CPASYNC=1`, `STRATA_HEAD_WIDE2=1`, `STRATA_GDN_NORM_WARP=1`, `STRATA_GR_FUSED=1`, `STRATA_HC_Q8_FAST=1`, `STRATA_DF2_BF16_RING=1`, `STRATA_DF2_SHADOW_SKIP=1`, `STRATA_SOLO_DF2_DEFER=1`, `STRATA_SELECT_TC_V2=1`.

### 4. Hybrid CPU & Tier-Specific PCIe/KV Sweet Spots (Lossless)
- **`--pool-affinity p-cores`**: Strictly exclude Intel E-cores. Enabling E-cores (`all`) drops decode from `104.8 → 71.7 tok/s` (`--pool-affinity measure` confirms `all 6.80 ms` vs `p-cores 5.81 ms`).
- **128K sweet spot (`--pcie-frac 0.25` + `--kv k8v4 --kv-grow`)**: With 2,240 GPU slots (~77% hit rate), lowering `--pcie-frac` from `0.42 → 0.25` frees GPU DMA contention and lets 6 P-cores chew the ~1.8 misses/layer in parallel — gaining **+3.2 to +5.9 tok/s** on short prompts and **+10.4 tok/s (+15%)** at 98K filled context (`69.2 → 79.6 t/s`). Switching 128K to `--kv k8v4` (INT8 K + Q4_0 V) guarantees 100% needle accuracy at 98K with zero speed penalty.
- **256K & 1M**: Keep `--pcie-frac 0.42` and `--kv q4_0 --kv-resident 20480` (since streamed `k8v4` on GGUF is >2× slower, and lower GPU slot count benefits from a larger PCIe share).

### 5. Mild Tail-Expert Skipping (`STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`)
- Skips an expert **only when** every token in the verify window routes it at rank `5, 6, or 7` (bottom 3 of Top-8) **and** it misses VRAM; resident tail experts still run, and active weights are renormalized.
- Passes **5/5** checks (math, logic, AST-parsed Python, strict JSON, and 100K/200K/300K needles) across all three tiers, adding **+20% (128K)** to **+35% (1M)**.
- **IQ Redline:** Do **not** push to `SKIP<=3` (breaks JSON / leaks `<think>` / hallucinations). Even `SKIP=4` showed intermittent JSON regressions (`3/4`) in controlled A-B-A runs.

---

## Proven Regressions — Do NOT Enable on 8 GB RTX 5060 Laptop

Every switch below was benchmarked and **rejected** due to measured slowdowns or instability (see [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md)):

- `--kv fp8` (`-20 tok/s`)
- `--pool-affinity all` / E-cores (`-33 tok/s`), `--host-core sibling` (`-16 tok/s`), `--pool-workers 8` SMT (`-25 tok/s`)
- `STRATA_ADAPT_OVERLAP=1` (slow on Windows WDDM)
- `STRATA_BW_Q4=1` / `STRATA_BW_Q4_BITPLANE=1`, `STRATA_SM120_5070=1`, `STRATA_NV8211=1`, `STRATA_SM120_UNMEASURED=1`
- `STRATA_QSA_PA_V3=1` + `STRATA_FUSE_HITS=1` + `STRATA_SUFFIX_V2=1` (`-12%`)
- `STRATA_HC_Q8_Q4=1` (hurts draft acceptance) or `STRATA_HC_Q8=0` (`-5 tok/s`)
- `STRATA_ARENA_PIN_GIB=16` on 128K (starves WDDM, collapses to `10–14 tok/s`); `PIN=6` (`-5 tok/s`)
- `--spec 12..16` / `--draft-conf 0.0..0.15` / `STRATA_DRAFT_COSTS_LEARN=1` (draft acceptance collapses)
- `STRATA_ROUTE_PRIOR=1.5` (`-9 tok/s`) and `STRATA_ROUTE_TAIL_SKIP <= 3` (quality degradation)
- `UD-IQ3_XXS` (`-22 to -26 tok/s` vs `UD-IQ4_XS` with DFlash2)

---

## Quick Start

1. Install **Strata `0.2.29` (engine `0.1.77`, CUDA 13)** and prepare the `Qwen4-35B-A3B-UD-IQ4_XS` pack + `dflash2-q4-sel.pack` + shard-2 PLE GGUF.
2. Render all 6 machine-specific `.json` configs and Windows `.bat` launchers in one command:
   ```powershell
   python scripts/render_configs.py `
     --strata-dir "D:\strata" `
     --out-dir "D:\strata\install" `
     --port 8088
   ```
   *(Pass `--ple-gguf`, `--df2-pack`, or `--mmproj-gguf` if those files live in a separate folder.)*
3. Double-click any generated launcher (e.g., `run-qwen4-iq4-1m-turbo.bat` or `run-qwen4-iq4-128k-lossless.bat`).
4. *(Optional)* Run the automated speed + 4-task IQ + 100K needle verifier:
   ```powershell
   python scripts/bench_iq_and_speed.py `
     --strata-exe "$env:LOCALAPPDATA\Strata\components\shapes\q4_lite\engine\0.1.77-windows-x86_64-cuda-cuda13\strata.exe" `
     --control-dir "D:\strata\app\components\control\0.1.77" `
     --config "D:\strata\install\strata-qwen4-iq4-128k-turbo.json" `
     --test-100k
   ```

### Connecting to DeepSeek Harness (`dsh`)
Strata `0.1.77` natively speaks OpenAI `/v1/chat/completions`, streaming `tools`/`tool_calls`, `reasoning_content`, `developer` role, and Qwen4 `reasoning_effort` (`off` / `low` / `high` / `xhigh`).

Copy [`configs/deepseek-harness.cordis.patch.example.yml`](./configs/deepseek-harness.cordis.patch.example.yml) into `~/.dsh/profiles/desktop/cordis.patch.yml` (under `llm-pi-ai.config.providers`) and restart DeepSeek Harness. Using `headers.Authorization: Bearer strata-local` works out-of-the-box without adding entries to `.credentials.yaml`.

---

## License

[MIT](./LICENSE)
