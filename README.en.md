# Qwen4-35B-A3B on 8 GB VRAM (Strata 0.1.77 · 128K / 256K / 1M)

[简体中文](./README.md) | [English](./README.en.md) | [Full Benchmark Archive](./benchmarks/RESULTS.md)

**136.2 tok/s average decode (138.1 tok/s peak) and 948 tok/s average prefill at 1M context on an 8 GB RTX 5060 Laptop GPU + 32 GB DDR5-4800 RAM** — running **Qwen4-35B-A3B (`UD-IQ4_XS`)** with **Strata `0.2.29` (engine `0.1.77`, CUDA 13)** and **DFlash2** speculative decoding.

<p align="center">
  <img src="./assets/1m-turbo-136tps.png" alt="Strata Monitor: 136.2 t/s Decode avg (max 138.1), 948 t/s Prefill avg (max 1,145) at 1M context" width="380" />
</p>

> **Transparency note:** The `136.2 t/s` screenshot above was captured during live long-output sessions (DeepSeek Harness) using the **`1M Turbo`** config (`STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`, mild tail-expert approximation on VRAM misses). Every tier below is provided in **both Strict Lossless (`SKIP=0`)** and **Turbo (`SKIP=5`)** variants (plus an optional lightweight `Q2_0` 1207 MTP backup config), verified on 4-task intelligence checks and real 100K / 200K / 300K needle-in-a-haystack prompts.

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

| Tier & Mode | Config Template | Short Bench Avg | Math Single-Task Peak | Long-Context Filled Decode | Long Prefill | IQ + Needle |
|---|---|---:|---:|---:|---:|---|
| **128K Strict Lossless (`SKIP=0`)** | [`128k-lossless`](./configs/strata-qwen4-iq4-128k-lossless.template.json) | **`114.4–123.7 t/s`** (`s6c50`) | **`168.4 t/s`** (math) / `140.3` (edit) | `103.6 t/s` @ 28K / `79.6 t/s` @ 98K (`k8v4`) | **`1,853–1,906 t/s`** (`pf=4096`) | **5/5 PASS** |
| **128K Turbo (`SKIP=5`, recommended)** | [`128k-turbo`](./configs/strata-qwen4-iq4-128k-turbo.template.json) | **`134.2–134.3 t/s`** (live 31K **`120–204 t/s`**) | `176.1 t/s` (base)<br>**`192.5 t/s`** (+4 extra switches*) | **`80.0–90.7 t/s`** @ 98K | `1,583–1,906 t/s` | **5/5 PASS** |
| **256K Strict Lossless (`SKIP=0`)** | [`256k-lossless`](./configs/strata-qwen4-iq4-256k-lossless.template.json) | **`108.5–114.9 t/s`** | `122.3 t/s` (`standard-v1`) | `75.5 t/s` @ 200K | **`1,875–1,928 t/s`** (`pf=4096`) | **PASS** |
| **256K Turbo (`SKIP=5`)** | [`256k-turbo`](./configs/strata-qwen4-iq4-256k-turbo.template.json) | `115.8 t/s` | `139.2 t/s` | `91.9 t/s` @ 200K | `1,362–1,928 t/s` | **PASS** |
| **1M Strict Lossless (`SKIP=0`, tuned)** | [`1m-lossless`](./configs/strata-qwen4-iq4-1m-lossless.template.json) | **`105.1–112.8 t/s`** (`ad_mid + pc4k`, 3×3 `+3.55%`) | `132.9 t/s` (`xhigh` math) | peak **`100.0 t/s`** @ 28K / `56.6 t/s` @ 300K | **`1,627–1,781 t/s`** (`pf=4096`) | **PASS** |
| **1M Turbo (`SKIP=5` · 136 t/s build)** | [`1m-turbo`](./configs/strata-qwen4-iq4-1m-turbo.template.json) | `103.9–108.3 t/s` (bench/`xhigh`)<br>**`136.2 t/s` (live Harness)** | **`138.1 t/s`** (live) | **`106.9 t/s`** @ 201K / **`98.7 t/s`** @ 309K (Harness `xhigh`) | `1,001–1,089 t/s` | **PASS** |

> **Official `strata bench run --suite standard-v1 --optional-concurrency` (Lossless `SKIP=0`, `xhigh`, `Status: complete`):**
> - **128K Lossless** (`1 min 52 s`): short **`114.4 t/s`** (`0.53 s` TTFT) · 4K **`1,853.4 / 101.3 t/s`** · 16K **`1,906.0 / 114.0 t/s`** · 4-conc **`105.4 / 102.5 / 108.0 t/s`** · Sanity `10/12` (`4/4` tools)
> - **256K Lossless** (`1 min 51 s`): short **`114.9 t/s`** (`0.52 s` TTFT) · 4K **`1,874.6 / 108.5 t/s`** · 16K **`1,928.1 / 103.2 t/s`** · 4-conc **`103.5 / 107.8 / 103.9 t/s`** · Sanity `9/12` (`4/4` tools)
> - **1M Lossless Tuned** (`2 min 8 s`): short **`107.9 t/s`** (`0.91 s` TTFT) · 4K **`1,627.4 / 105.9 t/s`** · 16K **`1,780.8 / 89.3 t/s`** · 4-conc **`85.8 / 91.0 / 83.0 t/s`** · Sanity `10/12` (`4/4` tools)

> \* **Note 1 (`192.5 t/s` peak):** Measured on the single `math` derivation prompt (`<think>` + LaTeX, while `json` in the same run was `79.8 t/s`, avg `134.3 t/s`) with 4 extra scheduler env flags enabled (`STRATA_DF_PDL=1`, `STRATA_DF2_PRIO=1`, `STRATA_ADAPT_NOWAIT=1`, `STRATA_ADAPT_PICK_INLINE=1`). Without those 4 flags, the 5-task average remains `134.2 t/s` with a `176.1 t/s` math peak.  
> **Note 2 (1M Lossless vs Turbo):** On the same 5,200-token mixed workload, `1M Lossless (SKIP=0)` delivers **73.3%–74.8%** of `1M Turbo (SKIP=5)` speed (`77.8` vs `103.9 t/s`, ~`100–102 t/s` equivalent in live Harness sessions).

---

## How the 6-Layer Optimization Stack Works

### 1. Memory Architecture: Solving the 1M-on-32GB-RAM Paging Cliff (24.3 → 85.1 t/s, Lossless)
A naive 1M launch locks `5.63 GiB` of pinned `q4_0` KV cache plus a `16.25 GiB` full expert arena plus ~9 GiB Windows OS — exceeding 31.7 GiB physical RAM and collapsing into SSD paging (`24.3 tok/s`).

- `--kv q4_0 --kv-resident 20480`: Keep only `20,480` hot KV cells/QSA layer in VRAM (**99.91%–99.97%** VRAM KV hit rate) and the full 1M KV in `5.63 GiB` pinned RAM.
- `--resident-experts` + `--ram-keep-gib 0` + `STRATA_RESIDENT_HEADROOM_GIB=0.8` + `STRATA_ARENA_PIN_GIB=0`: Store **all non-VRAM complement experts** (`16.05 GiB`) locked in RAM via Windows `VirtualLock` with zero disk-fallback warnings, leaving CUDA page-lock budget for the 1M KV.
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
- **Backup lightweight MTP:** For future `--parallel` batching or environments without DFlash2 weights, [`scripts/make_q2_mtp.py`](./scripts/make_q2_mtp.py) quantizes the official `Q8_0` 1207 MTP directly to a `216 MiB` experts / `309 MiB` VRAM `Q2_0` runtime pack for [`128k-mtp1207-backup`](./configs/strata-qwen4-iq4-128k-mtp1207-backup.template.json) (`98.62 t/s`).

### 3. Async Adaptive Tier + 9 Ablation-Verified Blackwell Kernels (+13.6% Lossless)
- `--adapt-async 1` alone delivers **+7.8%** lossless gain by overlapping expert cache swaps between verify windows.
- 9 individually ablated `0.1.77` micro-kernels deliver another **+5.8%** lossless gain:
  `STRATA_Q6K_CPASYNC=1`, `STRATA_HEAD_WIDE2=1`, `STRATA_GDN_NORM_WARP=1`, `STRATA_GR_FUSED=1`, `STRATA_HC_Q8_FAST=1`, `STRATA_DF2_BF16_RING=1`, `STRATA_DF2_SHADOW_SKIP=1`, `STRATA_SOLO_DF2_DEFER=1`, `STRATA_SELECT_TC_V2=1`.

### 4. Hybrid CPU, Fused Prefill Kernels & PCIe/Slot Sweet Spots (Lossless)
- **`--pool-affinity p-cores`**: Strictly exclude Intel E-cores (`all` drops decode from `104.8 → 71.7 tok/s`; `--pool-affinity measure` confirms `all 6.80 ms` vs `p-cores 5.81 ms`).
- **`--prefill 4096` (`+35% to +54%` Prefill across all tiers)**: Strata `0.1.77` runs 40/40 layers on fused prompt kernels only for chunks `>= 3072` tokens (`2048` falls back to staged entry). Switching to `4096` lifts 16K prefill to **`1,906–1,928 t/s`** (128K/256K) and **`1,781 t/s`** (1M) with zero permanent VRAM cost.
- **`--pcie-frac 0.25` across all three tiers**: Outperforms `0.42` on 26-SM RTX 5060 Laptop across both 128K (+15% @ 98K) and 1M.
- **128K uses `--kv k8v4 --kv-grow`**; **256K & 1M keep `--kv q4_0 --kv-resident 20480`**.
- **1M Lossless stack**: Removing `--expert-cache-per-layer` (`1,386` global slots) + `--spec 6 --draft-cap 6 --draft-conf 0.40` + explicitly unlocking Strata's mid-coverage adaptive schedule **`--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92`** (1M's `1,386 / 10,240 = 13.5%` sits just 1.5% below the engine's 15% auto-trigger; 3×3 Latin-square verified **3/3 zero-overlap `+3.55%`** to `105.1 t/s` with `100.0 t/s` peak at 28.4K).
- **128K/256K DFlash2 confidence sweet spot + Multi-turn Rewind & Idle Unload (all 6 tiers)**:
  - **128K/256K Lossless**: A-B-C-D-A verified `--spec 6 --draft-cap 6 --draft-conf 0.50` lifts weighted decode from `117.95 → 123.69 t/s` (**`+4.9%`**, `code_edit 107.8 → 140.3 t/s`, draft accept `67.9% → 80.7%`, async swap latency `28.7 → 23.2 ms`); Turbo tiers keep `--spec 8 --draft-cap 8` with `--draft-conf 0.50`.
  - **Agent rewind & parking fix**: All 6 tiers enable **`--prompt-cache-tail --prompt-cache-spread --prompt-cache-every 4096`** (zero cold overhead; **`95.5%`** reuse / **`6.3×`** faster 15.9K deep rewind); 128K/256K raise `--conversation-cache-mib 512 → 1536` so 31K–56K `k8v4` snapshots (`544–891 MiB`) park cleanly instead of hitting `skip parking`.
  - **Auto VRAM unload**: All 6 tiers set `"idle_unload_s": 300` (unloads all 8 GB VRAM & 16 GB RAM after 5 min idle and transparently reloads on the next request; adjust to `600` or `0` if desired).

### 5. Mild Tail-Expert Skipping (`STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`)
- Skips an expert **only when** every token in the verify window routes it at rank `5, 6, or 7` **and** it misses VRAM; resident tail experts still run, and active weights are renormalized.
- Passes **5/5** checks across all tiers, adding **+20% (128K)** to **+35% (1M)** speed. Avoid `SKIP<=3` (breaks JSON/thinking) and note `SKIP=4` showed intermittent JSON regressions (`3/4`).

---

## Proven Regressions — Do NOT Enable on 8 GB RTX 5060 Laptop

See [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md) for measurements:
- `--kv fp8` (`-20 tok/s`)
- `--pool-affinity all` / E-cores (`-33 tok/s`), `--host-core sibling` (`-16 tok/s`), `--pool-workers 8` SMT (`-25 tok/s`)
- `STRATA_ADAPT_OVERLAP=1` (slow on Windows WDDM)
- `STRATA_BW_Q4=1` / `STRATA_BW_Q4_BITPLANE=1`, `STRATA_SM120_5070=1`, `STRATA_NV8211=1`, `STRATA_SM120_UNMEASURED=1`
- `STRATA_QSA_PA_V3=1` + `STRATA_FUSE_HITS=1` + `STRATA_SUFFIX_V2=1` (`-12%`)
- `STRATA_HC_Q8_Q4=1` (hurts draft acceptance) or `STRATA_HC_Q8=0` (`-5 tok/s`)
- `STRATA_ARENA_PIN_GIB=16` on 128K (starves WDDM, collapses to `10–14 tok/s`); `PIN=6` (`-5 tok/s`)
- `--spec 12..16` / `--draft-conf 0.0..0.15` / `STRATA_DRAFT_COSTS_LEARN=1` (draft acceptance collapses)
- `STRATA_ROUTE_PRIOR=1.5` (`-9 tok/s`), `STRATA_ROUTE_TAIL_SKIP <= 3`, `UD-IQ3_XXS` (`-22 to -26 tok/s`)

---

## Quick Start & Troubleshooting

1. Install **Strata `0.2.29` (engine `0.1.77`, CUDA 13)** and prepare `Qwen4-35B-A3B-UD-IQ4_XS` pack + `dflash2-q4-sel.pack` + shard-2 PLE GGUF.
2. Render machine-specific `.json` configs and `.bat` launchers:
   ```powershell
   python scripts/render_configs.py `
     --strata-dir "D:\strata" `
     --out-dir "D:\strata\install" `
     --port 8088
   ```
3. *(Optional)* Verify speed, 4-task IQ, 98K/200K/300K needle recall, or end-to-end HTTP throughput:
   ```powershell
   python scripts/bench_iq_and_speed.py --strata-exe "..." --control-dir "..." --config "..." --needle-tokens 98000
   python scripts/verify_live_http.py --control-dir "..." --config "..." --port 8088
   ```
4. **DeepSeek Harness (`dsh`)**: Copy [`configs/deepseek-harness.cordis.patch.example.yml`](./configs/deepseek-harness.cordis.patch.example.yml) into `~/.dsh/profiles/desktop/cordis.patch.yml` and restart `dsh`.

**Key Pitfalls Fixed in These Configs:**
- `"drafting": "manual"` stops `server.py` from silently downgrading DFlash2 to `--spec 6 --draft-conf 0.8`.
- `--ram-keep-gib 0` + `STRATA_RAM_KEEP_GIB=0` stops `server.py` from silently injecting `--ram-keep-gib 7` on Windows (avoids a ~20s stall and partial-mmap slowdown).
- Windows 2 MB large pages may report `VirtualAlloc error 1450` after uptime fragmentation and safely fall back to 4 KB pages.
- **Avoid running Ollama alongside Strata on 8 GB VRAM**: Background model-health probes loading an Ollama model into VRAM (`UNTIL: Forever`) trigger Windows WDDM eviction (~1.7 GiB spilled to shared RAM) and cut Strata decode in half (`38–48 t/s`); disable Ollama auto-probing (e.g. `dsh-model source disable ollama`) and restart Strata if VRAM spill occurs.

---

## License

[MIT](./LICENSE)
