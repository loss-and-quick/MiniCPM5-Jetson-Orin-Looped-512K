# MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8 GB) — Looped Transformer, 512K NVMe KV & WSP Stack

[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters%20%26%20Overlays-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
[![Base Model](https://img.shields.io/badge/Base%20Model-openbmb%2FMiniCPM5--15B--A2.5B-blue)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

End-to-end local LLM inference, **DIY Looped Transformer** (`34` effective layers + cached CUDA-graph hard early-exit), **512K context (`-c 524288`) via two-tier KV compression + NVMe `O_DIRECT`**, **load-time `BF16 -> F16` resident overlays**, **reversible Weight-Space Programming (WSP)**, and **Jetson-native RLVR training** — engineered and verified exclusively on an **NVIDIA Jetson Orin Nano Developer Kit Super** (8 GB unified LPDDR5, `sm_87`, 250 GB NVMe SSD, JetPack 6.2.1 / CUDA 12.6).

- **Pre-trained Binary Artifacts (`.loopbin`, `.wspbin`, `.f16ovl`, ~18 MB total):** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
- **Official Base Weights (never modified on disk):** [openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) (`Apache-2.0`)

> **Zero Base-Weight Mutation Invariant:** Pristine OpenBMB `.gguf` / `-LCO.gguf` checkpoints on disk are **never mutated**. All Looped Transformer adapters (`.loopbin`), Weight-Space Programming deltas (`.wspbin`), and selective `F16` resident overlays (`.f16ovl`) are tiny, reversible sidecars applied in-memory at load time (`< 0.3 ms` hot-reload for `.loopbin`).

---

## Base vs. Final Scorecard (8 GB Jetson Orin Nano Super, `MAXN_SUPER`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy_comparison_light.png">
    <img src="assets/accuracy_comparison_light.png" alt="42-Task Quality Breakdown: Base Q4_K_M vs. 34L Looped Stack on NVIDIA Jetson Orin Nano Super" width="100%">
  </picture>
</p>

| Dimension | Starting Base (`Q4_K_M` on Jetson) | Best Verified Result (This Stack) | Net Improvement |
| :--- | :--- | :--- | :--- |
| **Jetson CUDA Boot** | Stock `llama.cpp-omni` crashed (`no CUDA alloc-only buft`) | `CUDA0_ZeroCopy` + `O_DIRECT` + `io_uring` LES | Broken → rock-solid (`91.64 GB/s` GPU read) |
| **Decode Speed (`Q4_K_M`)** | `5.97 tok/s` (first working port) | **`9.78–13.3 tok/s`** 34L Looped / **`13.38 tok/s`** non-looped | **`+64%` to `+124%`** (**~3× faster than `Q8_0`**) |
| **Overall Accuracy (42 tasks)** | `34/42 (81.0%)` (non-looped Q4) | **`41/42 (97.62%)`** (`jetson_stageb_v1` + Set 1 F16 + opt-in `tb=700`) · **`37/42 (88.1%)`** `spsa_v1` RAW / **`36/42 (85.7%)`** `jetson_stageb_v1` RAW (`tb=0`) | **`+16.6 pp`** (**`-87.5%`** fewer errors: `8 → 1`) |
| **Math Accuracy (12 tasks)** | `10/12 (83.3%)` | **`12/12 (100.0%)`** | **`+16.7 pp`** (perfect score) |
| **Coding Accuracy (10 tasks)** | `4/10 (40.0%)` | **`10/10 (100.0%)`** (`tb=700`) · `6/10` (`spsa_v1` RAW) | **`+60.0 pp`** (**`2.5×`** relative) |
| **Unseen OOD (`hfval48`, 48 tasks)** | `34/48 (70.8%)` (`spsa_v1` + Set 1 + `tb=700`) | **`39/48 (81.3%)`** (`jetson_stageb_v1`, fastest wall `723.8s`) | **`+10.4 pp`** genuine out-of-distribution generalization |
| **Hallucination / Repeat Cycles** | `0` hallu / `0.0%` cycles (`rep_04`: `820` think toks) | **`12/12` Hallu (`0` hallu) / `0.0%` cycles** (`6.70 GiB` peak RAM, `60.8°C`) | Zero hallucinations, zero cycles |
| **Max Context on 8 GB RAM** | `4,096` tokens | **`524,288` (`512K`) tokens** (`--kvq` + NVMe Tier 2) | **`128×` context**, `7.09 GiB` peak RAM, **0 OOM** |
| **Persistent Session Reload** | Full cold prefill (`~4.15h` at `512K`) | **`75.8 ms`** (`10K`, `6/6` exact) / **`2.81 s`** (`512K`) | **`5,320×` faster** cold-restart restore (`99.98%` reuse) |

---

## Headline Verified Presets (`scripts/jetson_serve.sh`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed_vs_accuracy_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/speed_vs_accuracy_light.png">
    <img src="assets/speed_vs_accuracy_light.png" alt="Decode Speed vs. Reasoning Accuracy Pareto Frontier on 8 GB Jetson Orin Nano Super" width="100%">
  </picture>
</p>

> **Mandatory Looped Transformer Default:** **`q4_looped`** is the primary default profile in [`scripts/jetson_serve.sh`](scripts/jetson_serve.sh). Non-looped `q4_fast_baseline` / `q8_lco_baseline` are retained strictly as legacy A/B comparison baselines.

Evaluated on our deterministic 42-task gatekeeper ([`benchmarks/eval_suite.py`](benchmarks/eval_suite.py), `temp=0.0, min_p=0.0, max_tokens=1024`):

| Preset (`scripts/jetson_serve.sh`) | Role | Precision & Loop Stack | Mean PP | Mean TG (Peak) | Overall (42) | Math (12) | Code (10) | Hallucination (12) | Repeat Curse (8) | Cycle % |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`q4_looped --think-budget 700`** | **Phase 10 Champion (Opt-In)** | `Q4_K_M-LCO` + `jetson_stageb_v1` (34L) + **Set 1 BF16→F16 (`+16 MiB`)** + opt-in `tb=700` | 14.47 t/s | **9.78 t/s** (`6.70 GiB` RAM) | **41/42 (97.6%)** | **12/12 (100%)** | **10/10 (100%)** | **12/12 (`0` hallu)** | 7/8 (`8/8` right ans) | **0.0%** |
| **`q4_looped` (DEFAULT, RAW `tb=0`)** | **Primary Unforced** | `Q4_K_M-LCO` + `jetson_stageb_v1` (34L) + Set 1 F16 (`tb=0`, raw unforced) | 14.51 t/s | **9.75 t/s** (`6.70 GiB` RAM) | **36/42 (85.7%)** | 11/12 (91.7%) | 5/10 (50.0%) | **12/12 (`0` hallu)** | **8/8 (100%)** | **0.0%** |
| *`q4_looped` (`spsa_v1`, RAW `tb=0`)* | *Phase 6B Apache-2.0 RAW* | `Q4_K_M-LCO` + `spsa_v1` (34L) + Think-Only Hard EE (`to=1`, `tb=0`) | 14.54 t/s | **10.95 t/s** (`12.5+` post-`</think>`) | **37/42 (88.1%)** | **12/12 (100%)** | **6/10 (60.0%)** | **11/12 (`0` hallu)** | **8/8 (100%)** | **0.0%** |
| **`q4_looped_512k`** | **512K Context** | `Q4_K_M-LCO` + `jetson_stageb_v1` + Set 1 F16 + **JetBrains `--kvq` (`K2V1`) + NVMe `O_DIRECT` Tier 2** (`-c 524288`, `-b 1024`, matched `34L`) | **144.6 t/s** (`10K`) / **126.6 t/s** (`32K`) / **34.2 t/s** (`512K`) | **2.0–2.4 t/s** (`10K`) / **1.4–1.5 t/s** (`32K`) / **0.9–1.3 t/s** (`512K`) | **10K `6/6` (`75.8 ms` reload)** · **32K `3/3`** · **512K `7.09 GiB` RAM** | **12/12** (`Gate B`) | 3/10 (`-b 256` parity) | **12/12 (`0` hallu)** | **8/8** (`Gate B`) | **0.0%** |
| **`q4_looped_fast`** | **Fast Looped** | `Q4_K_M-LCO` + `spsa_v1` (34L) + Cached CUDA-Graph Hard EE (`cos=0.555, to=1`, `60.3%` skip) | 14.61 t/s | **10.91–11.58 t/s** (**13.32** peak) | **35/42 (83.3%)** | **12/12 (100%)** | 4/10 (40.0%) | **11/12 (`0` hallu)** | **8/8 (100%)** | **0.0%** |
| **`q8_looped`** | **8-bit Looped** | **`Q8_0-LCO`** + `spsa_v1` (34L) + Hard EE (`cos=0.555, to=1`, `55.7%` skip) | — | **3.13 t/s** (3.39 peak) | 2/4 hard subset (`math_07`, `hallu_09` PASS) | `math_07` PASS | `code_01` `cyc->False` | `hallu_09` PASS | `rep_04` `cyc->False` | **0.0%** |
| *`q4_fast_baseline` (Legacy)* | *Comparison only* | *Non-looped `Q4_K_M-LCO` (28L)* | *17.27 t/s* | *13.38 t/s (15.90 peak)* | *34/42 (81.0%)* | *10/12 (83.3%)* | *4/10 (40.0%)* | *12/12 (100%)* | *8/8 (100%)* | *0.0%* |

---

## Cross-Architecture Fleet Verification (Same Zero-Mutation Stack)

Without a single platform-specific retraining step, our exact Jetson-trained **`jetson_stageb_v1.loopbin`** (`421 KB`) + lossless **`ovl_set1_shexp20_27_bf16.f16ovl`** (`+16 MiB`) + opt-in `think_budget=700` generalized cleanly across **five distinct hardware targets** (NVIDIA CUDA `sm_87`/`sm_86`, Apple A19 Pro Metal 4, Apple M1 Metal, and AMD Vega 11 Vulkan 1.4):

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Fleet Verification of Looped MiniCPM5-15B-A2.5B Across 5 Devices" width="100%">
  </picture>
</p>

| Hardware Target & Backend | Suite | Score | Breakdown | Mean `pp` | Mean `tg` (Peak) | Cycle % | Key Telemetry |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **NVIDIA Jetson Orin Nano Super (8 GB CUDA `sm_87`, LCO)** | Full-42 | **41/42 (97.6%)** | **12/12** Math · **10/10** Code · **12/12** Hallu · 7/8 Rep | 14.47 t/s | **9.78 t/s** | **0.0%** | `6,861 MiB` peak RAM · `60.8 °C` |
| **Apple iPhone 17 Pro Max (12 GB A19 Pro Metal 4, `sb=256`)** | Full-42 | **41/42 (97.6%)** | **12/12** Math · 9/10 Code · **12/12** Hallu · **8/8** Rep | 16.86 t/s | **7.86 t/s** (**10.64**) | **0.0%** | `5,695 MiB` peak · `449 MiB` free · `fair` thermal (`16/16` Quick-16) |
| **Apple MacBook Air M1 (8 GB Metal, `sb=192`, `w=72`)** | Full-42 | **41/42 (97.6%)** | 11/12 Math · **10/10** Code · **12/12** Hallu · **8/8** Rep | **21.18 t/s** | 5.26 t/s (5.77) | 2.4% | `4,801 MiB` RSS · **`+0 MiB` swap growth** over `65.4 min` (`16/16` Quick-16) |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (35W Vulkan `VK24`)** | Full-42 | **39/42 (92.9%)** | 11/12 Math · 9/10 Code · 11/12 Hallu (`0` hallu) · **8/8** Rep | 19.91 t/s | **9.09 t/s** (**10.00**) | **0.0%** | Unified-Loop rule (`blk.24..27` only on CPU → `blk.12..17` 100% GPU) |
| **Main PC RTX 3060 Ti (8 GB CUDA `sm_86`, Unseen OOD)** | `hfval48` | **39/48 (81.3%)** | `+10.4 pp` over `spsa_v1` (`34/48 = 70.8%`), `24/28` Code, `8/12` Math, `7/8` Abstain/QA | — | **31.40 t/s** | — | `7,054 MiB` VRAM · `723.8 s` fastest wall |

Full chronological logs and raw JSON results: [`benchmarks/EXPERIMENT_LOG.md`](benchmarks/EXPERIMENT_LOG.md) and [`benchmarks/results/`](benchmarks/results/).

---

## Key Engineering Highlights

1. **Jetson Unified-Memory CUDA Zero-Copy + `O_DIRECT` + `io_uring` LES Engine (`engines/patches/minicpm5-jetson-full.patch`):**
   - Implements `CUDA0_ZeroCopy` (`cudaHostAllocMapped|Portable`, 4096-aligned, `is_host_addressable=true`, `WC=0` cacheable) giving **91.64 GB/s** GPU read (97.5% of `cudaMalloc`) while DMA-streaming MoE experts straight from NVMe at **2,336 MB/s** via `O_DIRECT` + Linux **`io_uring`** (`IORING_OP_READV`, qd=128) — replacing 108 per-token `std::thread` spawns.
   - Adds **cross-prefill persistent decode-window cache**, **empirical 27-layer marginal-gain optimal cache windows** (`-14.5%` misses at fixed RAM), **`LLAMA_MOE_PREWARM`** (`+55.8%` faster cold-start), standalone OpenAI **`llama-server`** (`engines/patches/server-oai.cpp`), and bit-exact `O(V)` greedy argmax for `DSpark`.
   - Packs official `MiniCPM5-15B-A2.5B-Q8_0.gguf` + 54-tensor predictor into byte-verified 8-bit `MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf`.

2. **Mandatory DIY Looped Transformer + Cached CUDA-Graph Hard Early-Exit (`engines/patches/minicpm5-loop.h`, `looped/`):**
   - Native C++/CUDA looping of middle reasoning core `L12..L17` (`T=2` -> **34 effective layers**) with `WorkspaceEntry` (RMS-matched state bridge + rank-16 residual), pass-conditioned MoE `router.bias_delta`, `LoopCD-Hidden` RMS-matched core-exit extrapolation, **shared/final-pass KV cache (0 extra KV RAM)**, LES `L_end-1 -> L_start` lookahead synergy, and **100% Pass-2 RAM cache hit rate**.
   - **True Token-Level Hard Dynamic Early-Exit (`ee_sched[0..3]`):** Physically skips all 6 Pass-2 layers via 4 tiny persistent `n_tokens=1` schedulers (**`2.04 MiB`** total CUDA0 VRAM) preserving **100% CUDA graph replay** (`0.00 ms` split overhead, **100% bit-exact** at `0%` skip): supports zero-overhead Think-Only skipping (`LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY=1`, default `q4_looped`: **`37/42 = 88.1%`**) and dynamic per-token cosine skipping (`LLAMA_MINICPM5_LOOP_HARD_EE_COS=0.555`, `q4_looped_fast`: `60.3%` skip, up to `13.32 tok/s`, `0%` cycles).
   - Supports `< 0.3 ms` in-place GPU tensor hot-reload (`LLAMA_MINICPM5_LOOP_HOT_RELOAD=1`) for Jetson-native SPSA/MeZO training ([`looped/train_loop_jetson.py`](looped/train_loop_jetson.py)): `spsa_v1` reduced disjoint NLL by **`-45.3%`** (`0.6362 -> 0.3480`), lifting Math to **`12/12 (100%)`** and Coding from **`4/10 -> 6/10`**.

3. **MIT Weight-Space Programming Diagnostics & Reversible `.wspbin` Editor (`engines/patches/minicpm5-wsp.h`, `weight_space/`):**
   - Zero mutation of pristine read-only base GGUFs: applies `add_f32`, `scale_rows`, `col_scale`, and `rank1_sub` strictly in-memory at load time (`LLAMA_WSP_DELTA`).
   - Streaming activation hook (`LLAMA_WSP_DIAG`) isolated a localized `L20–L23` overthinking attention-gate circuit (`L21 H23`, `L23 H09`, `L23 H12`, `L23 H05`) and late-layer `ffn_down_shexp` outlier columns (`L20–L27`, peaking `2.77×` at `L25 col 468`).
   - Surgical `0.65×` damping of 48 outlier columns (`wsp_03_shexp65.wspbin`, `1.5 KB` = `0.0006%` of weights) cured 8-bit `Q8_0-LCO`'s Repeat Curse (`code_01 cyc->False`, `rep_04 PASS`) while strict full-42 gatekeeping caught and reverted Q4 `shexp` regressions (`wsp_03` and `wsp_loop_a`).

4. **Mandatory 512K Context (`-c 524288`) via MIT JetBrains Hardware Two-Tier KV Cache (`--kvq`) + Jetson NVMe `O_DIRECT` Tier 2:**
   - Ported MIT-licensed **`JetBrains-Hardware/llama.cpp`** `--kvq` (`K2V1` metric-weighted whitening + Ampere `cp.async` `f16` MMA kernels + tiled scratch attention + striped top-K; authors: **Stanislav Erokhin & Vladimir Sotnikov @ JetBrains**) onto our Looped `llama.cpp-omni` fork with dual-pass `trig_p2`/`trig_tile_p2` triggers and a **`0 MiB`-RAM NVMe `O_DIRECT` Tier-2 backing store** (`kvq_tier2.bin`, `8.8 GiB` sparse at 512K).
   - Verified end-to-end up to **`512,006` tokens** on 8 GB Jetson (`peakRAM = 7.09 GiB < 7.2 GiB`, zero OOM, `70.2°C`, `124.6 tok/s` prefill at `32K` / `81.7 tok/s` at `128K` / `55.6 tok/s` at `256K` / `34.2 tok/s` at `512K`), with **persistent NVMe KV snapshots** (`310 ms` save / **`2.81s` cold reload** after `kill -9` + `drop_caches` — **`5,320×` faster than cold prefill**, `100%` 6/6 unseen-needle post-reload verification at 10K, `100%` 3/3 exact recall at 32K, `100%` 3/3 needle core recall at 128K).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/context_512k_scaling_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/context_512k_scaling_light.png">
    <img src="assets/context_512k_scaling_light.png" alt="512K Context Scaling on 8 GB Unified RAM via JetBrains --kvq and NVMe O_DIRECT Tier 2" width="100%">
  </picture>
</p>

5. **Selective Load-Time `F16` Resident Tensor Overlay (`LLAMA_WSP_F16_OVERLAY`, Phase 8):**
   - Promotes targeted resident tensors (`blk.20..27.ffn_down_shexp.weight`, `+16 MiB` CUDA0) to native `GGML_TYPE_F16` at model load time directly from official ungated `openbmb/MiniCPM5-15B-A2.5B` BF16 safetensors via selective HTTP Range streaming (`weight_space/build_f16_overlay.py`, verified `min_cos = 0.999949` vs `Q8_0-LCO`, zero 30 GB download, zero base GGUF mutation).
   - Eliminates `Q6_K` super-block coupling on `L20..27`, cuts hard-8 `cycle_rate` `12.5% -> 0.0%` and `math_07` thinking `-55%` (`701 -> 317` tokens), and passes `q4_looped_512k` (`-c 524288`, `--kvq` NVMe Tier 2) 10K NIAH at `3/3` (100%) and `143.5 tok/s` prefill (`peakRAM = 6.63 GiB`). All static coda WSP edits (even 100% lossless F16/FP32) were rigorously tested and reverted under strict `0%`-cycle gatekeeping.

6. **Jetson-Native Diverse HF Coding-First RLVR Ingestion & Hybrid SPSA/RLVR Trainer (`docs/HF_RL_DATASETS_SPEC.md`, Phase 9):**
   - Streams & decontaminates curated ungated Parquet RLVR datasets directly onto Jetson NVMe (`looped/fetch_rlvr_datasets_jetson.py` -> `1,171` train / `235` val rows, **`1.87 MB` total**, `57.3%` coding / `23.9%` math / `18.8%` abstention & grounded QA; 4-layer decontamination against all 42 gatekeeper tasks; zero host PC downloads, zero raw datasets in git).
   - Hybrid 2-level `.loopbin` trainer (`looped/train_loop_rlvr_jetson.py`) combines anchor-regularized mini-batch SPSA (`1,679` diverse probes) with an outer sandboxed Python unit-test RLVR rollout gate (`timeout=3s`, `RLIMIT_AS=512MB`, blocked network, `-2.0` cycle penalty): improved unseen HF RLVR validation reward by **`+0.4070`** (`-1.2013 -> -0.7943`, `-40%` cycles) and held **`0.0%` cycles, `12/12` Math, `0` hallucinations, and `3/3` 512K NIAH compatibility** (`34/42` full-42; `spsa_v1` `37/42` retained as default under strict keep/revert).

---

## Quick Start (On NVIDIA Jetson Orin Nano Super)

```bash
# 1. Clone this repository on your Jetson Orin Nano Super (NVMe SSD recommended)
git clone https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K.git /home/nvidia/llm-workspace
cd /home/nvidia/llm-workspace

# 2. Unlock MAXN_SUPER + clocks (optional: stop gdm3 for +700 MiB RAM headroom)
./scripts/jetson_env.sh

# 3. Download official OpenBMB base GGUF + pre-trained Jetson Looped adapters from Hugging Face (~18 MB adapters)
./scripts/jetson_download_models.sh

# 4. Build the patched CUDA sm_87 llama.cpp-omni engine with Looped, WSP, F16 Overlay & 512K --kvq
./scripts/jetson_build_engine.sh

# 5. Launch tuned OpenAI-compatible server on port 8080 (q4_looped is the default):
./scripts/jetson_serve.sh                               # Default RAW unforced (tb=0): 36/42 (85.7%, 0% cycles)
./scripts/jetson_serve.sh q4_looped --think-budget 700  # Opt-in Phase 10 Champion: 41/42 (97.6%, 12/12M, 10/10C, 0% cycles)
./scripts/jetson_serve.sh q4_looped_512k                # Mandatory Looped + 512K Context (-c 524288) via JetBrains --kvq + NVMe Tier 2
./scripts/jetson_serve.sh q4_looped_fast                # Looped + dynamic cosine hard EE (60.3% skip, 83.3% acc, up to 13.3 t/s)
./scripts/jetson_serve.sh q8_looped                     # 8-bit Q8_0-LCO Looped + hard EE (0% cycles, 3.1-3.4 t/s)
./scripts/jetson_serve.sh q8_looped_wsp                 # 8-bit Q8_0-LCO Looped + WSP delta (3.4-3.8 t/s, CTX=2048)

# 6. Run the 42-task automated speed + quality gatekeeper:
python3 benchmarks/eval_suite.py --suite full --exp-id my_run --max-tokens 1024

# 7. Train a custom Looped Transformer .loopbin adapter directly on Jetson:
python3 looped/train_loop_jetson.py --live-adapter /home/nvidia/llm-workspace/looped/checkpoints/live_12_18.loopbin \
  --best-out /home/nvidia/llm-workspace/looped/checkpoints/custom.loopbin --steps 20
```

---

## Repository Layout

- `engines/patches/` — Unified Jetson patch (`minicpm5-jetson-full.patch`), native C++/CUDA Looped Transformer (`minicpm5-loop.h`), Weight-Space Programming & F16 Overlay (`minicpm5-wsp.h`), standalone OpenAI server (`server-oai.cpp`).
- `looped/` — `.loopbin` binary format (`adapter_format.py`), Jetson-native SPSA/MeZO trainer (`train_loop_jetson.py`), HF RLVR streaming downloader & 42-task decontaminator (`fetch_rlvr_datasets_jetson.py`), and Hybrid SPSA + Sandboxed Python RLVR trainer (`train_loop_rlvr_jetson.py`).
- `docs/` — Verified HuggingFace RLVR dataset specification & Jetson streaming rules (`HF_RL_DATASETS_SPEC.md`).
- `weight_space/` — `.wspbin` reversible delta format (`delta_format.py`), selective official BF16->F16 overlay builder (`build_f16_overlay.py`), resident GGUF weight auditor (`inspect_resident_weights.py`), and contrastive activation analyzers/editors (`diagnose_and_edit.py`, `diagnose_looped_wsp.py`).
- `benchmarks/` — Zero-dependency evaluation harness (`eval_suite.py`), 512K NIAH & cold-restart benchmark (`eval_niah_512k.py`), 42 tasks (`tasks/`), chronological log (`EXPERIMENT_LOG.md`), and raw JSON results (`results/`).
- `assets/` — Dual-theme (Dark & Light, 300 DPI) benchmark comparison charts generated by `scripts/generate_benchmark_charts.py`.
- `scripts/` — Jetson setup, model/adapter downloader, predictor extraction, CUDA `sm_87` build, chart generator, and one-command server launcher (`jetson_serve.sh`).
- `models/` — `.gitignored` placeholder (`README.md` + `.gitkeep` only; weights live on Jetson NVMe and Hugging Face).

---

## Licenses & Acknowledgments

- **This repository, default adapter (`spsa_v1.loopbin`), WSP delta (`wsp_03_shexp65.wspbin`), and `BF16 -> F16` overlay (`ovl_set1_shexp20_27_bf16.f16ovl`):** [Apache License 2.0](LICENSE).
- **Base Model:** [OpenBMB `MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Inference Engine & Two-Tier KV Compression:** Built upon [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) and [`JetBrains-Hardware/llama.cpp`](https://github.com/JetBrains-Hardware/llama.cpp) `--kvq` two-tier KV cache (MIT, Stanislav Erokhin & Vladimir Sotnikov).
- **Weight-Space Diagnostics:** Inspired by MIT Weight-Space Programming (Takehi et al., 2026).
- **Experimental Phase 9 RLVR Checkpoint (`rlvr_v1.loopbin`):** Research artifact trained using decontaminated public HuggingFace RLVR datasets including `TIGER-Lab/AceCode-87K` (MIT), `google-research-datasets/mbpp` (CC-BY-4.0), `open-r1/Big-Math-RL-Verified-Processed` (Apache-2.0), `open-r1/DAPO-Math-17k-Processed` (Apache-2.0), `openai/gsm8k` (MIT), `NousResearch/hermes-function-calling-v1` (Apache-2.0), `rajpurkar/squad_v2` (CC-BY-SA-4.0), and `allenai/coconot` (AI2 Impact License). See [`docs/HF_RL_DATASETS_SPEC.md`](docs/HF_RL_DATASETS_SPEC.md) for full dataset attribution.
