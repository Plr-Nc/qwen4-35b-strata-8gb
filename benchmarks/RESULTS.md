# Verified Benchmark Archive

All measurements were collected on the same machine:
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`8,151 MiB` GDDR7, Blackwell `sm_120`, 26 SMs, 115 W, PCIe x8)
- **CPU:** Intel Core i7-13645HX (6 P-cores + 8 E-cores, AVX-2)
- **RAM:** 31.7 GiB DDR5-4800
- **Engine:** Strata `0.2.29` (`engine 0.1.77`, CUDA 13 `q4_lite`)
- **Model:** Unsloth `Qwen4-35B-A3B-UD-IQ4_XS` (unless explicitly comparing `UD-IQ3_XXS`)

---

## 1. Drafter Head-to-Head PK (128K, `UD-IQ4_XS`)

| Drafter | VRAM Cost | Lossless (`SKIP=0`) | Turbo | Notes |
|---|---:|---:|---:|---|
| Legacy MTP (`IQ4_NL`) | ~525 MiB | `93.72 t/s` | — | Superseded |
| Official 1207 MTP (`IQ4_NL`) | ~525 MiB | `96.20 t/s` | — | Verified SHA-256 `09ee7bbe...` |
| Custom Direct Q8→`Q2_0` 1207 MTP | ~309 MiB | `98.62 t/s` | — | Extra GPU slots, still trails DFlash2 |
| **`DFlash2 Q4-sel` (`--spec 8 --draft-conf 0.35 --draft-cap 8 --draft-tap block-input --draft-fallback none`)** | **`399 MiB`** | **`100.48–113.8 t/s`** | **`129.7–143.6 t/s`** | **Winner across every tier** |

---

## 2. Quantization Comparison: `UD-IQ4_XS` vs `UD-IQ3_XXS` (with DFlash2)

| Quantization | GPU Slots (128K) | Lossless Avg | `SKIP=4` Avg | DFlash2 Accept Rate | Math (`6.75`) | Strict JSON |
|---|---:|---:|---:|---:|---|---|
| **`UD-IQ4_XS`** | 2,280 | **`97.9–113.8 t/s`** | **`126.8–143.6 t/s`** | **`63.2%–68.3%`** | PASS | PASS |
| `UD-IQ3_XXS` | 2,720 | `99.1 t/s` | `103.5 t/s` (`-23.3 t/s`) | `48.6%–56.1%` | PASS | **FAIL** (broke JSON at `SKIP=4`) |

Takeaway: `+440` extra GPU slots from IQ3 cannot overcome the severe DFlash2 draft-acceptance drop and quality loss. Always use `UD-IQ4_XS`.

---

## 3. Real Long-Context Filled Needle-in-a-Haystack Tests (100K / 200K / 300K)

| Tier | Prompt Length | Mode & KV | Prefill | Decode | GPU Expert Hit | KV VRAM Hit | Needle |
|---|---:|---|---:|---:|---:|---:|---|
| **128K** | `99,985 tok` | Lossless (`q4_0 --kv-grow`, `f=0.42`) | `1,447.9 t/s` | `80.9 t/s` | `65.5%` | 100% (in VRAM) | **PASS** |
| **128K** | `98,035 tok` | Lossless (`k8v4 --kv-grow`, `f=0.25`) | `1,583.6 t/s` | **`79.5 t/s`** | `68.4%` | 100% (in VRAM) | **PASS** |
| **128K** | `98,035 tok` | Lossless (`q4_0 --kv-grow`, `f=0.25` vs `f=0.42`) | `1,606.7 t/s` | **`79.6 t/s`** vs `69.2 t/s` (**+15%**) | `71.6%` | 100% (in VRAM) | `k8v4` recommended |
| **128K** | `99,985 tok` | Turbo `SKIP=5` (`q4_0 --kv-resident 20480`) | `1,442.2 t/s` | **`94.4 t/s`** | `77.8%` | `94.24%` | **PASS** |
| **128K** | `98,035 tok` | Turbo `SKIP=5` (`k8v4 --kv-grow`, `f=0.25`) | `1,582.5 t/s` | **`80.0 t/s`** | `81.6%` | 100% (in VRAM) | **PASS** |
| **256K** | `199,983 tok` | Lossless (`q4_0 --kv-resident 20480`) | `1,360.2 t/s` | **`75.5 t/s`** | `72.2%` | `92.51%` | **PASS** |
| **256K** | `199,983 tok` | Turbo `SKIP=5` (`q4_0 --kv-resident 20480`) | `1,362.2 t/s` | **`91.9 t/s`** | `78.9%` | `92.73%` | **PASS** |
| **1M** | `299,980 tok` | Lossless (`q4_0 --kv-resident 20480`, YaRN ×4) | `1,093.3 t/s` | **`56.6 t/s`** | `53.0%` | `91.81%` | **PASS** |
| **1M** | `299,980 tok` | Turbo `SKIP=5` (`q4_0 --kv-resident 20480`, YaRN ×4) | `1,088.9 t/s` | **`77.9 t/s`** | `66.1%` | `91.05%` | **PASS** |

---

## 4. 1M Head-to-Head: Strict Lossless (`SKIP=0`) vs 136 t/s Turbo (`SKIP=5`)

Exact same 5,200-token mixed workload (short math/office + two 2,200-token DeepSeek-Harness-style coding & architecture prompts):

| Workload | `1M Lossless (SKIP=0)` | `1M Turbo (SKIP=5)` | Turbo Speedup |
|---|---:|---:|---:|
| **Weighted Overall (~5,200 tok)** | **`77.8 t/s`** | **`103.9 t/s`** | **+33.6%** |
| Short Math (`~310 tok`) | `92.3 t/s` (`hit 54.7%`) | `107.3 t/s` (`hit 67.0%`) | +16.3% |
| Short Office (`500 tok`) | `68.4 t/s` (`hit 69.7%`) | `83.9 t/s` (`hit 80.1%`) | +22.7% |
| Long Python Code (`2,200 tok`) | `79.9 t/s` (`hit 69.1%`) | `108.5 t/s` (`hit 75.8%`) | +35.8% |
| Long Architecture Thinking (`2,200 tok`) | `76.4 t/s` (`hit 66.4%`) | `104.6 t/s` (`hit 75.9%`) | +36.9% |
| **Live Multi-Turn DeepSeek Harness** | ~`100–102 t/s` (projected) | **`136.2 t/s` (measured, max `138.1`)** | — |

---

## 5. 128K A-B-A Zero-Drift Optimization Sweep (4-Task IQ + 98K Needle)

Start baseline (`107.86 t/s`) vs end recheck baseline (`107.82 t/s`): **`0.04 t/s` drift**.

| Arm | Key Change | 5-Task Short Avg | Per-Task `[math, logic, code, office, json]` | 4-Task IQ | 98K Decode / Needle |
|---|---|---:|---|---|---|
| `old_base_f42_skip0` | `--pcie-frac 0.42`, `q4_0`, `SKIP=0` | `107.8–108.7 t/s` | `[142.1, 111.8, 124.6, 87.1, 78.1]` | **4/4** | `69.2 t/s` / PASS |
| **`new_f25_skip0`** | **`--pcie-frac 0.25`**, `SKIP=0` | **`112.0–113.8 t/s`** | `[150.1, 126.4, 126.9, 96.8, 68.7]` | **4/4** | **`79.6 t/s`** (+15%) |
| `f25_s10c30_skip0` | `f=0.25`, `--spec 10 --draft-conf 0.30` | `113.4 t/s` | `[144.4, 121.8, 129.7, 91.1, 79.9]` | **4/4** | — |
| `f25_dfpdl_skip0` | `f=0.25`, `STRATA_DF_PDL=1`, `DF2_PRIO=1` | `113.3 t/s` | `[150.8, 117.0, 128.8, 96.0, 74.1]` | **4/4** | — |
| **`f25_k8v4_skip5`** | **`f=0.25`, `--kv k8v4`, `SKIP=5`** | **`134.3 t/s`** | **`[192.5, 130.1, 164.3, 104.9, 79.8]`** | **4/4** | **`80.0 t/s` / PASS** |
| `f25_q4_skip5` | `f=0.25`, `--kv q4_0`, `SKIP=5` | `134.2 t/s` | `[176.1, 129.3, 173.1, 105.9, 86.5]` | **4/4** | `86.0–90.7 t/s` / PASS |
| `f25_q4_skip4` | `f=0.25`, `SKIP=4` | `143.6 t/s` | `[184.0, 164.2, 155.9, 128.8, 85.3]` | 4/4 (old `SKIP=4` failed JSON `3/4`) | `86.2 t/s` / intermittent |

### 128K `--pcie-frac` Curve (`SKIP=0`, 2,280 GPU slots)
| `--pcie-frac` | `0.00` | **`0.25`** | `0.42` | `0.55` | `0.75` | `1.00` |
|---|---:|---:|---:|---:|---:|---:|
| **Decode Avg** | `107.25 t/s` | **`111.92–113.78 t/s`** | `101.88–104.80 t/s` | `95.12 t/s` | `83.50 t/s` | `73.90 t/s` |

---

## 6. Complete Negative-Optimization Blacklist (Measured Slowdowns)

| Knob / Flag | Measured Result | Why Rejected |
|---|---|---|
| `--kv fp8` | `79.4 t/s` (`-20 t/s`) | Much slower than `q4_0` / `k8v4` on `q4_lite` |
| `--pool-affinity all` (E-cores) | `71.7 t/s` (`-33 t/s`) | E-cores stall synchronization barrier (`6.80 ms` vs P-cores `5.81 ms`) |
| `--host-core sibling` / `--pool-workers 8` | `79.3–88.3 t/s` | Worse than 5 physical P-core workers + host on core 0 |
| `STRATA_ARENA_PIN_GIB=16` (128K) | `64.6 t/s` (tail `10.6 t/s`) | Exhausts WDDM commit/pinning budget |
| `STRATA_ARENA_PIN_GIB=6` (128K) | `-4.8 t/s` vs `PIN=10` | Higher PCIe staging overhead |
| `STRATA_HC_Q8=0` | `-5.2 t/s` | Verify slowdown outweighs +210 GPU slots |
| `STRATA_ADAPT_OVERLAP=1` | `86.6 t/s` | Regresses under Windows WDDM; use `--adapt-async 1` |
| `STRATA_BW_Q4=1` / `BITPLANE=1` | `92.4–92.9 t/s` | Regresses on 26-SM RTX 5060 Laptop |
| `STRATA_SM120_5070=1` / `NV8211=1` / `UNMEASURED=1` | `93.4–96.9 t/s` | Built for larger desktop Blackwell dies |
| `STRATA_QSA_PA_V3` + `FUSE_HITS` + `SUFFIX_V2` | `-12%` | Net decode regression |
| `STRATA_MMVQ_IL_120` / `VERIFY_ASYNC_LAUNCH` / `CPU_YMM` bundles | `75.5–97.4 t/s` | Net decode regression |
| `--spec 12..16` / `--draft-conf 0.0` / `DRAFT_COSTS_LEARN=1` | `78.7–101.6 t/s` | Lowers acceptance rate (`26%–57%`) |
| `STRATA_ROUTE_PRIOR=1.5` | `97.3 t/s` (`-9 t/s`) | Hurts draft acceptance |
| `STRATA_ROUTE_TAIL_SKIP=3` or `2` | Slower + broken IQ | Leaks `<think>` into JSON (`SKIP=3`) and triggers refusal hallucinations (`SKIP=2`) |
