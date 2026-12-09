# 8 GB 显存笔记本跑 Qwen4-35B-A3B（Strata 0.1.77 · 128K / 256K / 1M 全档调优）

[简体中文](./README.md) | [English](./README.en.md) | [完整实测数据集](./benchmarks/RESULTS.md)

在 **RTX 5060 Laptop（8 GB 显存）+ 32 GB DDR5-4800 内存** 上，通过 **Strata `0.2.29`（引擎 `0.1.77`，CUDA 13）+ DFlash2 投机解码** 运行 **Qwen4-35B-A3B（`UD-IQ4_XS`）**，在 **1M 上下文**下实测跑出 **Decode 均速 `136.2 tok/s`（峰值 `138.1 tok/s`）、Prefill 均速 `948 tok/s`（峰值 `1,145 tok/s`）**。

<p align="center">
  <img src="./assets/1m-turbo-136tps.png" alt="Strata Monitor 实测：1M 上下文 Decode 136.2 t/s（峰值 138.1），Prefill 948 t/s（峰值 1,145）" width="380" />
</p>

> **透明说明**：上方 `136.2 t/s` 截屏来自 DeepSeek Harness 真实长对话场景下的 **`1M Turbo`** 配置（开启了轻度尾部专家跳过 `STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`）。本仓库同时提供 **128K / 256K / 1M 三个档位的严格无损（`SKIP=0`）与 Turbo（`SKIP=5`）全部 6 套脱敏配置**（另附轻量 `Q2_0` 1207 MTP 备用模板），均经过 4 项智力题和 100K / 200K / 300K 真实满载大海捞针验证。

---

## 测试平台与软件底座

| 项目 | 配置 |
|---|---|
| **GPU** | NVIDIA GeForce RTX 5060 Laptop（`8,151 MiB` GDDR7，Blackwell `sm_120`，26 SM，384 GB/s，115 W，PCIe x8） |
| **CPU** | Intel Core i7-13645HX（6 P-core / 12T + 8 E-core，AVX-2） |
| **内存** | `31.7 GiB` DDR5-4800（16G DDR5-5600 + 16G DDR5-4800 混插，实际运行在 4800 MT/s，理论峰值 76.8 GB/s） |
| **系统 / 引擎** | Windows 11 · Strata `0.2.29`（`engine 0.1.77`，CUDA 13 `q4_lite`） |
| **模型** | Unsloth `Qwen4-35B-A3B-UD-IQ4_XS`（40 层 MoE，每层 256 专家共 `10,240` 个路由专家，Top-8 激活 + 共享专家） |
| **投机草稿器** | `DFlash2 Q4-sel`（`dflash2-q4-sel.pack`，399 MiB VRAM，`--draft-tap block-input`，106K 裁剪词表） |

---

## 核心实测成绩总览（128K / 256K / 1M）

| 档位与模式 | 配置模板 | 短文本基准均速 | 单题数学峰值 | 真实长上下文满载 Decode | 长上下文 Prefill | 智力 + 捞针 |
|---|---|---:|---:|---:|---:|---|
| **128K 严格无损（`SKIP=0`）** | [`128k-lossless`](./configs/strata-qwen4-iq4-128k-lossless.template.json) | **`114.4–123.7 t/s`**（`s6c50`） | **`168.4 t/s`**（数学） / `140.3`（重构） | `103.6 t/s` @ 28K / `79.6 t/s` @ 98K（`k8v4`） | **`1,853–1,906 t/s`**（`pf=4096`） | **5/5 全过** |
| **128K Turbo（`SKIP=5`，推荐）** | [`128k-turbo`](./configs/strata-qwen4-iq4-128k-turbo.template.json) | **`134.2–134.3 t/s`**（实战 31K **`120–204 t/s`**） | `176.1 t/s`（基础）<br>**`192.5 t/s`**（+4 扩展开关*） | **`80.0–90.7 t/s`** @ 98K | `1,583–1,906 t/s` | **5/5 全过** |
| **256K 严格无损（`SKIP=0`）** | [`256k-lossless`](./configs/strata-qwen4-iq4-256k-lossless.template.json) | **`108.5–114.9 t/s`** | `122.3 t/s`（`standard-v1`） | `75.5 t/s` @ 200K | **`1,875–1,928 t/s`**（`pf=4096`） | **PASS** |
| **256K Turbo（`SKIP=5`）** | [`256k-turbo`](./configs/strata-qwen4-iq4-256k-turbo.template.json) | `115.8 t/s` | `139.2 t/s` | `91.9 t/s` @ 200K | `1,362–1,928 t/s` | **PASS** |
| **1M 严格无损（`SKIP=0` · 精调版）** | [`1m-lossless`](./configs/strata-qwen4-iq4-1m-lossless.template.json) | **`105.1–112.8 t/s`**（`ad_mid + pc4k` 3×3 实测 `+3.55%`） | `132.9 t/s`（`xhigh` 数学） | 峰 **`100.0 t/s`** @ 28K / `56.6 t/s` @ 300K | **`1,627–1,781 t/s`**（`pf=4096`） | **PASS** |
| **1M Turbo（`SKIP=5` · 136 t/s 配置）** | [`1m-turbo`](./configs/strata-qwen4-iq4-1m-turbo.template.json) | `103.9–108.3 t/s`（基准/`xhigh`）<br>**`136.2 t/s`（Harness 实跑）** | **`138.1 t/s`**（实跑） | **`106.9 t/s`** @ 201K / **`98.7 t/s`** @ 309K（Harness `xhigh`） | `1,001–1,089 t/s` | **PASS** |

> **官方合规 `strata bench run --suite standard-v1 --optional-concurrency`（全无损 `SKIP=0`、`xhigh`、`Status: complete`）三档成绩：**
> - **128K 无损**（`1 min 52 s`）：short **`114.4 t/s`**（TTFT `0.53s`）· 4K **`1,853.4 / 101.3 t/s`** · 16K **`1,906.0 / 114.0 t/s`** · 4 并发 **`105.4 / 102.5 / 108.0 t/s`** · Sanity `10/12`（工具调用 `4/4`）
> - **256K 无损**（`1 min 51 s`）：short **`114.9 t/s`**（TTFT `0.52s`）· 4K **`1,874.6 / 108.5 t/s`** · 16K **`1,928.1 / 103.2 t/s`** · 4 并发 **`103.5 / 107.8 / 103.9 t/s`** · Sanity `9/12`（工具调用 `4/4`）
> - **1M 无损精调**（`2 min 8 s`）：short **`107.9 t/s`**（TTFT `0.91s`）· 4K **`1,627.4 / 105.9 t/s`** · 16K **`1,780.8 / 89.3 t/s`** · 4 并发 **`85.8 / 91.0 / 83.0 t/s`** · Sanity `10/12`（工具调用 `4/4`）
> （完整 1M 精调前后对比与 23 分钟 `xhigh` 309K 连续实测见 [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md)。）

> \* **注 1（单题峰值 `192.5 t/s` 说明）**：`192.5 t/s` 出现在 128K 数学应用题推导（`<think>` + LaTeX 高可预测序列，同组短 JSON 为 `79.8 t/s`、5 题均速 `134.3 t/s`），且测试组在模板基础上额外开启了 4 个调度开关（`STRATA_DF_PDL=1`、`STRATA_DF2_PRIO=1`、`STRATA_ADAPT_NOWAIT=1`、`STRATA_ADAPT_PICK_INLINE=1`）。不加这 4 个开关时 5 题均速仍为 `134.2 t/s`，数学单题峰值 `176.1 t/s`。  
> **注 2（1M 无损 vs Turbo 同题换算）**：在同一套 5,200-token 短题 + 长代码/长思考负载下，1M 严格无损（`SKIP=0`）实测 `77.8 t/s`（长输出 `78.1 t/s`），1M Turbo（`SKIP=5`）实测 `103.9 t/s`（长输出 `106.6 t/s`），**无损约等于 Turbo 速度的 `73.3%–74.8%`**（对应 `136.2 t/s` 真实 Harness 场景约 **`100–102 t/s`**）。

---

## 8 GB 显存 + 31.7 GiB 内存精确账本（以 1M 档为例）

| 层级 | 占用模块 | 容量 |
|---|---|---:|
| **GPU 显存（~7.7 GiB）** | 原生稠密投影 + 共享专家 + Q6_K 输出头 + Q8_0 超连接 + 基础权重 | `~2.39 GiB` |
| | **MoE 专家热缓存**（`1,360` 槽 = 每层 34 槽 × 40 层，占总专家 13.3%） | **`2.16 GiB`** |
| | 1M QSA Indexer（`1,280 B/tok × 1M`）+ 20K 常驻 KV 滑窗 | `~1.4–1.5 GiB` |
| | DFlash2 Q4-sel 草稿器（`399 MiB`）+ 1..8 宽度 CUDA Graph 验证缓冲（`67 MiB`） | `~0.47 GiB` |
| | CUDA 上下文 + `--vram-reserve-mib 128` 安全预留 | `~1.2 GiB` |
| **系统内存（~30 GiB）** | **1M 全量 `q4_0` KV Cache 锁页池**（Pinned RAM） | **`5.63 GiB`** |
| | **显存外补集专家常驻池**（`VirtualLock` 锁死物理内存，Decode 零读 SSD） | **`14.86–15.52 GiB`** |
| | Token Embedding（`Q5_K`, `333 MiB`）+ Windows 系统与后台 | `~9.5 GiB` |

---

## 6 层核心优化栈与实现原理

### 1. 破解 1M 上下文 32 GB 内存死局（`24.3 → 85.1 t/s`，纯无损）
直接开 1M 时，`5.63 GiB` 锁页 KV + `16.25 GiB` 完整专家 arena + ~9 GiB Windows 占用会撑爆 31.7 GiB 内存，触发疯狂 SSD 换页（跌到 `24.3 t/s`）。
- `--kv q4_0 --kv-resident 20480`：1M 全量 4-bit Hadamard 旋转 KV 放进 `5.63 GiB` 锁页 RAM，显存每层只常驻 `20,480` 个最热 KV 槽（实测 KV 显存命中率 **`99.91%–99.97%`**），显存腾给专家槽。
- `--resident-experts` + `--ram-keep-gib 0` + `STRATA_RESIDENT_HEADROOM_GIB=0.8` + `STRATA_ARENA_PIN_GIB=0`：只在 RAM 里用 `VirtualLock` 锁死**显存里放不下的全部补集专家**（`16.05 GiB`，`0` 警告、`0` 读盘），不抢 CUDA 锁页池（注：原先 `headroom=1.5` 在开机可用内存偏紧时会把 1.5–2.6 GiB 专家踢回 SSD 读盘，压到 `0.8` 彻底根治）。
- `--conversation-cache-mib 0` + 关掉 CPU 视觉子进程，防止多会话泊车或视觉模型把 32 GB 内存顶爆。
- `--rope-scaling yarn --rope-scale 4`：将 262K 原生 RoPE 平滑外推到 1M。

### 2. 量化与投机草稿器选型（纯无损）
- **`UD-IQ4_XS` 完胜 `UD-IQ3_XXS`（快 22–26 t/s）**：IQ3 虽然显存能多塞 ~500 个专家槽，但量化噪声把 DFlash2 接受率从 `66.7%` 砸到 `48.6%–56.1%`，且破坏 JSON 格式。
- **`DFlash2 Q4-sel` 干翻所有 MTP 版本**（旧 MTP、官方 1207 `IQ4_NL` MTP、自制 Q8→`Q2_0` 1207 MTP）。搭配 `--draft-fallback none` 不加载 ~0.9 GiB 的 MTP 层，显存全给专家槽。
- **备用轻量 MTP**：如果后续需要开多并发 `--parallel`（或没有 DFlash2 权重），可用 [`scripts/make_q2_mtp.py`](./scripts/make_q2_mtp.py) 把官方 Q8_0 1207 MTP 直压成仅 `216 MiB` 专家 / `309 MiB` VRAM 的 `Q2_0` 运行包，配合 [`128k-mtp1207-backup`](./configs/strata-qwen4-iq4-128k-mtp1207-backup.template.json) 跑出 `98.62 t/s`。

### 3. 异步自适应缓存 + 9 项精选 Blackwell 微内核（合计 +13.6%，纯无损）
- `--adapt-async 1`：单这一项提速 **+7.8%**，在验证窗口间隙异步完成 VRAM ↔ RAM 专家热替换，不卡主推理流；长会话下 1,360 个槽位就能打出 **75%–80%** 的 GPU 专家命中率。
- 逐项消融筛出的 **9 项 `0.1.77` 正收益微内核（+5.8%）**：
  `STRATA_Q6K_CPASYNC=1`、`STRATA_HEAD_WIDE2=1`、`STRATA_GDN_NORM_WARP=1`、`STRATA_GR_FUSED=1`、`STRATA_HC_Q8_FAST=1`、`STRATA_DF2_BF16_RING=1`、`STRATA_DF2_SHADOW_SKIP=1`、`STRATA_SOLO_DF2_DEFER=1`、`STRATA_SELECT_TC_V2=1`。

### 4. 混合大小核调度、融合 Prefill 核与全档 PCIe / 槽位甜点（纯无损）
- **`--pool-affinity p-cores`**：强制隔离 8 个 E-core。实测打开 `all`（加 E-core）会从 `104.8` 暴跌到 `71.7 t/s`（引擎内置 `--pool-affinity measure` 实测 `all 6.80 ms` vs `p-cores 5.81 ms`）。
- **`--prefill 4096`（全三档暴涨 `+35% ~ +54%` Prefill）**：Strata `0.1.77` 仅在分块 `>= 3072` 时才对全部 40/40 层启用融合 Prefill 内核（`2048` 会回退到较慢的分段核）。切到 `--prefill 4096` 后，128K/256K 16K Prefill 直接冲到 **`1,906–1,928 t/s`**，1M 从 `1,315` 暴涨到 **`1,781 t/s`**，零常驻显存开销。
- **全三档统一 `--pcie-frac 0.25`**：实测在 26-SM 的 RTX 5060 Laptop 上，无论 128K 还是 1M，`0.25` 均显著优于 `0.42`（128K 98K 满载 `+15%`，1M `standard-v1` + A-B-A 同步胜出）。
- **128K 专属 `--kv k8v4 --kv-grow`**（保 98K 针率）；**256K & 1M 保持 `--kv q4_0 --kv-resident 20480`**（1M 下 `k8v4` 会挤压 32 GB 内存反掉速到 `91.7 t/s`）。
- **1M 无损专属组合**：去掉 `--expert-cache-per-layer`（改全局热频分槽 `1,360 → 1,386` 槽）+ `--spec 6 --draft-cap 6 --draft-conf 0.40` + 显式解锁中覆盖自适应曲线 **`--adapt-every 2 --adapt-swaps 192 --adapt-decay 0.92`**（1M 的 `1,386 / 10,240 = 13.5%` 仅差 `1.5%` 未触发 Strata 内置的 `>=15%` 自动档，手动解锁经 3×3 拉丁方格零重叠 3/3 完胜，再提 **`+3.55%`** 至 `105.1 t/s`、28.4K 峰值破 `100.0 t/s`）。
- **128K / 256K DFlash2 置信度甜点 + 多轮回卷/自动卸载栈（全六档落盘）**：
  - **128K / 256K 无损**：A-B-C-D-A 实测 `--spec 6 --draft-cap 6 --draft-conf 0.50` 将综合均速从 `117.95 → 123.69 t/s`（**`+4.9%`**，代码重构 `107.8 → 140.3 t/s`、草稿接受率 `67.9% → 80.7%`、异步换入延迟 `28.7 → 23.2 ms`）；Turbo 档保留 `spec 8` 满爆发宽度并同步将 `--draft-conf` 提至 `0.50`。
  - **多轮 Agent 回卷与泊车修复**：全六档加入 **`--prompt-cache-tail --prompt-cache-spread --prompt-cache-every 4096`**（实测冷预填充零开销，15.9K 深度回卷复用率 **`95.5%`**、提速 **`6.3×`**）；128K / 256K 将 `--conversation-cache-mib` 由 `512 → 1536`，避免 `k8v4` 下 31K–56K 会话快照（`544–891 MiB`）触发 `skip parking` 导致缓存作废。
  - **空闲自动卸载**：全六档启用 `"idle_unload_s": 300`（空闲 5 分钟自动释放全部 8 GB 显存与 16 GB 内存归零，下次请求透明重载；可按需改为 `600` 或 `0`）。

### 5. 轻度尾部路由跳过（`STRATA_ROUTE_TAIL_SKIP=5` + `RENORM=1`）
- **机制**：Top-8 路由里，只有当某专家对当前验证窗口内**所有 token**都排在末尾 rank `5, 6, 7` **且恰好不在显存里（miss）**时才跳过，并对剩余活跃专家重归一化；**已经在显存里的尾部专家依然照常计算**。
- **实测效果**：128K/256K/1M 全档通过 **4 项智力题 + 100K/200K/300K 大海捞针**，带来 **+20%（128K）~ +35%（1M）** 提速。
- **智力红线**：严禁下探到 `SKIP<=3`（JSON 崩溃、`<think>` 泄漏、安全拒答幻觉）；即便是 `SKIP=4` 在严格对照中也出现过偶发 JSON 失手（`3/4`），因此统一推荐 **`SKIP=0`（严格无损）** 或 **`SKIP=5`（最稳轻损甜点）**。

---

## 已证伪的负优化黑名单（RTX 5060 Laptop 8GB 切勿开启）

完整对照数据见 [`benchmarks/RESULTS.md`](./benchmarks/RESULTS.md)：
- `--kv fp8`（`-20 t/s`）
- `--pool-affinity all`（E-core，`-33 t/s`）、`--host-core sibling`（`-16 t/s`）、`--pool-workers 8` 超线程（`-25 t/s`）
- `STRATA_ADAPT_OVERLAP=1`（Windows WDDM 下反而掉速）
- `STRATA_BW_Q4=1` / `STRATA_BW_Q4_BITPLANE=1`、`STRATA_SM120_5070=1`、`STRATA_NV8211=1`、`STRATA_SM120_UNMEASURED=1`
- `STRATA_QSA_PA_V3=1` + `STRATA_FUSE_HITS=1` + `STRATA_SUFFIX_V2=1`（`-12%`）
- `STRATA_HC_Q8_Q4=1`（伤草稿接受率）或 `STRATA_HC_Q8=0`（`-5 t/s`）
- 128K 下 `STRATA_ARENA_PIN_GIB=16`（撑爆 WDDM 掉到 `10–14 t/s`）或 `PIN=6`（`-5 t/s`）
- `--spec 12..16` / `--draft-conf 0.0..0.15` / `STRATA_DRAFT_COSTS_LEARN=1`（草稿接受率暴跌）
- `STRATA_ROUTE_PRIOR=1.5`（`-9 t/s`）、`STRATA_ROUTE_TAIL_SKIP <= 3`、`UD-IQ3_XXS`（反慢 `22–26 t/s`）
- **1M 档新增证伪项**：1M 下 `--kv k8v4`（`91.7 t/s` 挤内存）、`--vram-reserve-mib 64`（`94.3 t/s`）、`STRATA_ADAPT_FETCH=2`（关 `--adapt-async` 反掉到 `98.6 t/s`）、`STRATA_PREFILL_CPU_SHARE=auto`（`98.4 t/s`）、无损 `SKIP=0` 下叠加 `STRATA_DF_PDL`/`ADAPT_NOWAIT`（拉低代码生成）

---

## 快速复用指南

1. 安装 **Strata `0.2.29`（引擎 `0.1.77` CUDA 13）** 并准备好 `Qwen4-35B-A3B-UD-IQ4_XS` pack、`dflash2-q4-sel.pack` 与第二分片 PLE GGUF。
2. 一键将脱敏模板实例化为你本机路径的 `.json` 与 `.bat` 启动器：
   ```powershell
   python scripts/render_configs.py `
     --strata-dir "D:\strata" `
     --out-dir "D:\strata\install" `
     --port 8088
   ```
   （如果 `dflash2-q4-sel.pack`、`PLE`、`mmproj` 或 `mtp-rt-1207-q2_0` 放在其他目录，可通过 `--df2-pack` / `--ple-gguf` / `--mmproj-gguf` / `--mtp-q2-dir` 单独指定。）
3. 双击生成的 `run-qwen4-iq4-1m-turbo.bat` 或 `run-qwen4-iq4-128k-lossless.bat` 即可启动。
4. *(可选)* 复现速度、4 题智力与任意长度（100K/200K/300K）大海捞针测试，或做真实 HTTP 端到端验速：
   ```powershell
   python scripts/bench_iq_and_speed.py `
     --strata-exe "$env:LOCALAPPDATA\Strata\components\shapes\q4_lite\engine\0.1.77-windows-x86_64-cuda-cuda13\strata.exe" `
     --control-dir "D:\strata\app\components\control\0.1.77" `
     --config "D:\strata\install\strata-qwen4-iq4-128k-turbo.json" `
     --needle-tokens 98000

   python scripts/verify_live_http.py `
     --control-dir "D:\strata\app\components\control\0.1.77" `
     --config "D:\strata\install\strata-qwen4-iq4-1m-turbo.json" `
     --port 8088
   ```
5. **接入 DeepSeek Harness (`dsh`)**：参考 [`configs/deepseek-harness.cordis.patch.example.yml`](./configs/deepseek-harness.cordis.patch.example.yml)，贴入 `~/.dsh/profiles/desktop/cordis.patch.yml` 的 `llm-pi-ai.config.providers` 下重启桌面版即可在模型选择栏直接调用（原生支持流式 `tools` 工具调用与 `off/low/high/xhigh` 四档思考强度）。

---

## 调优踩坑与排错指南

- **`"drafting": "manual"` 绝对不能少**：只要 JSON 里没写这句，Strata 的 `server.py` 启动时就会静默把 `--spec 8 --draft-conf 0.35` 改写降配成 `--spec 6 --draft-conf 0.8`。
- **128K / 256K 必须显式写 `--ram-keep-gib 0` + `STRATA_RAM_KEEP_GIB=0`**：在 Windows 32 GB 内存机器上，如果不显式归零，`server.py` 会暗中注入 `--ram-keep-gib 7`，导致启动卡死 ~20 秒并退化成部分 mmap（HTTP 速度从 `107–117 t/s` 跌回 `91–95 t/s`）。
- **1M 档启动慢/爆内存掉到 `24 t/s`**：不要用全量 arena + 锁页 KV（加起来超 32 GB 触发 SSD 换页），必须用 `--resident-experts` + `STRATA_RESIDENT_HEADROOM_GIB=0.8` + `STRATA_ARENA_PIN_GIB=0` + `--conversation-cache-mib 0`，并建议在内存较干净时（开机可用 `>= 21 GiB`）启动以实现 `16.05 GiB` 零读盘。
- **Windows 2MB 大页 `VirtualAlloc error 1450`**：开机久了物理内存碎片化后，引擎申请 17.4 GB 连续大页可能报 `error 1450` 并自动安全回退到 4KB 页（不影响正常使用，仅刚重启电脑时易命中大页）。
- **切勿在 8 GB 卡上让 Ollama 与 Strata 同时占显存**：如果 `dsh-model` 等插件在后台健康巡检时偷偷把本地 Ollama 模型拉进独显（`UNTIL: Forever`），Windows WDDM 会把 Strata ~1.7 GiB 热缓冲区驱逐进共享内存，导致解码速度腰斩至 `38–48 t/s`。务必关闭后台对 Ollama 的自动巡检（例如 `dsh-model source disable ollama`）并在必要时重启 Strata 恢复纯独显。

---

## 开源协议

[MIT](./LICENSE)
