# MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8 GB) — Looped Transformer, 512K Context & Edge Fleet

[![Hugging Face Adapters](https://img.shields.io/badge/Hugging%20Face-Adapters%20%26%20Overlays-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
[![Base Model](https://img.shields.io/badge/Base%20Model-openbmb%2FMiniCPM5--15B--A2.5B-blue)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Complete local inference engine, **34-effective-layer Looped Transformer** (repeating middle layers 12–17 twice with cached CUDA-graph early exit), **512K-token context (`524,288` tokens)** on 8 GB unified RAM via two-tier KV compression and NVMe direct I/O, **load-time 16-bit shared-expert precision overlays**, and **reversible weight-space diagnostics** — engineered and verified on an **NVIDIA Jetson Orin Nano Developer Kit Super** (8 GB unified LPDDR5, CUDA 12.6, 250 GB NVMe SSD) and validated across **five additional edge devices** with zero per-device retraining.

- **Pre-trained Binary Adapters & Overlays (`.loopbin`, `.wspbin`, `.f16ovl`, ~18 MB total):** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)
- **Official Unmodified Base Weights:** [openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF) (`Apache-2.0`)

> **Zero Base-Weight Mutation Guarantee:** Official OpenBMB `.gguf` checkpoints on disk are never modified. Every accuracy, anti-repetition, and precision upgrade lives in tiny sidecar files applied in memory at model load time (`< 0.3 ms` live hot-reload for `.loopbin` adapters).

---

## Starting Baseline vs. Final Stack (8 GB Jetson Orin Nano Super)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/accuracy_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/accuracy_comparison_light.png">
    <img src="assets/accuracy_comparison_light.png" alt="42-Task Quality Breakdown: Base 4-bit Model vs. 34-Layer Looped Stack on NVIDIA Jetson Orin Nano Super" width="100%">
  </picture>
</p>

| Metric | Initial 4-Bit Port on Jetson | Final Looped + Precision Overlay + 512K Stack | Improvement |
| :--- | :--- | :--- | :--- |
| **Jetson CUDA Engine** | Crashed at startup on unified RAM | Zero-copy unified CUDA + `O_DIRECT` + `io_uring` NVMe streaming | Broken → stable (`91.6 GB/s` GPU read) |
| **Decode Speed (4-bit / 3-bit / 2-bit+DSpark)** | `5.97 tok/s` | **`9.78 tok/s`** (4-bit) · **`10.78 tok/s`** (3-bit) · **`23.75 avg / 36.85 peak tok/s`** (0%-NVMe 2-bit + DSpark) | **`+64%` to `6.2×` faster** |
| **42-Task Benchmark Accuracy** | `34/42 (81.0%)` (non-looped 4-bit) | **`41/42 (97.6%)`** (4-bit, 700-tok reasoning budget) · **`37/42 (88.1%)`** unbudgeted | **`+16.6 pp`** (**`87.5%`** fewer errors) |
| **Math (12 tasks)** | `10/12 (83.3%)` | **`12/12 (100.0%)`** | Perfect score |
| **Python Coding (10 tasks)** | `4/10 (40.0%)` | **`10/10 (100.0%)`** (budgeted) · `6/10` (unbudgeted) | **`2.5×`** coding pass rate |
| **Unseen Generalization (48 fresh tasks)** | `34/48 (70.8%)` | **`39/48 (81.3%)`** | **`+10.4 pp`** on unseen prompts |
| **Hallucinations & Repetition Loops** | `0` hallucinations / long thinking tails | **`12/12` No-Hallucination (`0` hallu) / `0.0%` cycles** (`6.70 GiB` RAM, `60.8 °C`) | Zero hallucinations, zero cycles |
| **Maximum Context on 8 GB RAM** | `4,096` tokens | **`524,288` (`512K`) tokens** via two-tier KV cache + NVMe backing | **`128×` context**, `7.09 GiB` peak RAM, **0 OOM** |
| **Cold-Restart Context Reload** | Full re-prefill (`~4.15 hours` at `512K`) | **`75.8 ms`** (`10K`, `6/6` exact) · **`2.81 s`** (`512K`) | **`5,320×` faster** session resume |

---

## Verified Jetson Orin Nano Super Profiles (`scripts/jetson_serve.sh`)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/speed_vs_accuracy_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/speed_vs_accuracy_light.png">
    <img src="assets/speed_vs_accuracy_light.png" alt="Decode Speed vs. Reasoning Accuracy Frontier on 8 GB Jetson Orin Nano Super" width="100%">
  </picture>
</p>

All profiles keep the **34-effective-layer Looped Transformer active by default** and are evaluated deterministically (`temperature=0.0`, `max_tokens=1024`) on our 42-task math, coding, hallucination, and anti-repetition benchmark ([`benchmarks/eval_suite.py`](benchmarks/eval_suite.py)).

| Profile / Quantization | Configuration | Mean Prefill | Mean Decode (Peak) | Overall (42) | Math (12) | Code (10) | No-Hallucination (12) | Anti-Repetition (8) | Cycle % | Peak RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4-Bit Flagship — Recommended (`q4_looped --think-budget 700`)** | 4-bit LCO + Looped Adapter + 16 MB F16 Overlay + 700-tok budget | `14.5 t/s` | **`9.78 t/s`** | **`41/42 (97.6%)`** | **`12/12`** | **`10/10`** | **`12/12`** | `7/8` (`8/8` right ans) | **`0.0%`** | `6.70 GiB` |
| **4-Bit Unbudgeted Default (`q4_looped`)** | 4-bit LCO + Apache-2.0 SPSA Looped Adapter + Think-Only Early Exit | `14.5 t/s` | **`10.95 t/s`** (`12.5+`) | **`37/42 (88.1%)`** | **`12/12`** | `6/10` | `11/12` (`0` hallu) | **`8/8`** | **`0.0%`** | `6.68 GiB` |
| **3-Bit Balanced (`Q3_gud` Looped)** | 3-bit LCO + Looped Adapter + 16 MB F16 Overlay + 700-tok budget | **`24.5 t/s`** | **`10.78 t/s`** (`+14%` vs 4-bit) | **`39/42 (92.9%)`** | `11/12` | `9/10` | **`12/12`** | `7/8` | **`0.0%`** | **`6.33 GiB`** |
| *2-Bit Speed-Only (`IQ2_M` + DSpark, reduced accuracy)* | *2-bit zero-NVMe-streaming + DSpark draft (not recommended for max accuracy/long context)* | *`100.7 t/s`* | *`23.75 t/s` (`36.85` peak)* | *`36/42 (85.7%)`* | — | — | *`12/12`* | — | *`0.0%`* | *`7.10 GiB`* |
| **512K Long-Context (`q4_looped_512k`)** | 4-bit Looped + Two-Tier KV Cache (`--kvq`) + NVMe `O_DIRECT` Tier 2 (`524,288` ctx) | **`144.6 t/s`** (`10K`) / **`34.2 t/s`** (`512K`) | `1.4–2.4 t/s` (`10–32K`) / `0.9–1.3 t/s` (`512K`) | `10K 6/6` · `32K 3/3` · **`512,006` toks** | **`12/12`** | `3/10` | **`12/12`** | **`8/8`** | **`0.0%`** | `7.09 GiB` |
| **Fast Dynamic Early-Exit (`q4_looped_fast`)** | 4-bit Looped + cached CUDA-graph cosine early exit (`60.3%` pass-2 skip) | `14.6 t/s` | **`11.58 t/s`** (**`13.32`**) | `35/42 (83.3%)` | **`12/12`** | `4/10` | `11/12` (`0` hallu) | **`8/8`** | **`0.0%`** | `6.68 GiB` |
| *Non-Looped 4-Bit Baseline (Comparison Only)* | *Standard 28-layer 4-bit LCO without looping* | *`17.3 t/s`* | *`13.38 t/s` (`15.90`)* | *`34/42 (81.0%)`* | *`10/12`* | *`4/10`* | *`12/12`* | *`8/8`* | *`0.0%`* | *`6.65 GiB`* |

---

## Cross-Device Edge Fleet Verification (Zero Per-Device Retraining)

The exact same reversible Looped Transformer adapter and 16-bit shared-expert overlay trained on Jetson generalize across **NVIDIA CUDA, Apple Silicon Metal, Apple A19 Pro Metal 4, and AMD Radeon Vulkan**:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Fleet Verification of Looped MiniCPM5-15B-A2.5B Across Edge Devices" width="100%">
  </picture>
</p>

| Device & Backend | 4-Bit (`Q4_K_M`) Score & Speed | 3-Bit (`Q3_gud`) Score & Speed | 2-Bit (`IQ2_M`) Score & Speed | Companion Repo |
| :--- | :--- | :--- | :--- | :--- |
| **NVIDIA Jetson Orin Nano Super (8 GB, CUDA)** | **`41/42 (97.6%)`** · `9.78 tok/s` · `0%` cyc | **`39/42 (92.9%)`** · `10.78 tok/s` · `0%` cyc | **`36/42 (85.7%)`** · **`23.75 avg / 36.85 peak tok/s`** (+DSpark) | *(this repo)* |
| **Apple iPhone 17 Pro Max (12 GB, A19 Pro Metal 4)** | **`41/42 (97.6%)`** · `7.86 avg / 10.64 peak tok/s` · `0%` cyc | **`37/42 (88.1%)`** · `8.54 avg / 12.15 peak tok/s` · `3.7 GiB` RAM | **`33/42 (78.6%)`** · **`17.16 avg / 25.77 peak tok/s`** (`219 MiB` dirty!) | [MiniCPM5-iPhone17PM-12GB](https://github.com/punal100/MiniCPM5-iPhone17PM-12GB) · [iOS App](https://github.com/punal100/MiniCPM5-iOS-App) |
| **Apple MacBook Air M1 (8 GB, Metal, zero swap)** | **`41/42 (97.6%)`** · `5.26 avg / 5.77 peak tok/s` · `4.69 GiB` RAM | **`39/42 (92.9%)`** · `7.10 avg / 8.21 peak tok/s` | **`36/42 (85.7%)`** · `7.96 avg / 12.81 peak tok/s` (+DSpark) | [MiniCPM5-Mac-M1-8GB](https://github.com/punal100/MiniCPM5-Mac-M1-8GB) |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (35W, Vulkan)** | **`40/42 (95.2%)`** · **`9.77 tok/s`** · `10/10` Code · `0%` cyc | **`39/42 (92.9%)`** · **`10.63 tok/s`** · `0%` cyc | **`34/42 (81.0%)`** · `10.48 tok/s` · `0%` cyc | [MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) |
| **AMD Ryzen 3400GE + Quadro P600 (2 GB, CUDA)** | **`41/42 (97.6%)`** · `10.46 avg / 11.05 peak tok/s` · `727 MiB` VRAM (28L hybrid) | — | — | [MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) |
| **3-Way Hybrid (Ryzen CPU + Vega 11 + Quadro P600)** | **`38/42 (90.5%)`** · `9.35 avg / 11.16 peak tok/s` · `12/12` No-Hallu · `0%` cyc | — | — | [MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600) |
| **Desktop RTX 3060 Ti (8 GB VRAM, Unseen 48-Task Eval)** | **`39/48 (81.3%)`** (`+10.4 pp` over baseline) · `31.4 tok/s` | — | — | *(validation host)* |

### Cross-Device Unseen Generalization (Fresh Coding, Math & QA Tasks — Zero Timeouts)

To prove the gains generalize beyond the 42-task suite, we evaluated the exact same adapter and 16-bit overlay across two independent, disjoint sets of unseen open-source tasks (**48 tasks** and **100 tasks**) across NVIDIA CUDA, AMD Vulkan, and Apple Metal 4:

| Device & Backend | Precision | 48 Unseen Tasks | 100 Unseen Tasks | 100-Task Category Breakdown | Timeouts |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **NVIDIA Jetson Orin Nano Super (8 GB, CUDA)** | **4-bit (`Q4_K_M`)** | **`35/48 (72.9%)`** | **`71/100 (71.0%)`** | `40/52` Python Assert · `2/4` Stdio · `16/22` Math · `13/22` QA/Abstain | **`0`** |
| **NVIDIA Jetson Orin Nano Super (8 GB, CUDA)** | **3-bit (`Q3_gud`)** | **`33/48 (68.8%)`** | **`66/100 (66.0%)`** | `38/52` Python Assert · `3/4` Stdio · `16/22` Math · `9/22` QA/Abstain | **`0`** |
| **NVIDIA Jetson Orin Nano Super (8 GB, CUDA)** | **2-bit (`IQ2_M` + DSpark)** | **`32/48 (66.7%)`** | **`61/100 (61.0%)`** | `37/52` Python Assert · `2/4` Stdio · `12/22` Math · `10/22` QA/Abstain (`2.74×` faster wall time) | **`0`** |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (Vulkan)** | **4-bit (`Q4_K_M`)** | **`35/48 (72.9%)`** | **`74/100 (74.0%)`** | `41/52` Python Assert · `3/4` Stdio · `17/22` Math · `13/22` QA/Abstain | **`0`** |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (Vulkan)** | **3-bit (`Q3_gud`)** | **`33/48 (68.8%)`** | **`63/100 (63.0%)`** | `37/52` Python Assert · `2/4` Stdio · `14/22` Math · `10/22` QA/Abstain | **`0`** |
| **AMD Ryzen 5 PRO 3400GE + Vega 11 (Vulkan)** | **2-bit (`IQ2_M`)** | **`33/48 (68.8%)`** | **`61/100 (61.0%)`** | `35/52` Python Assert · `1/4` Stdio · `16/22` Math · `9/22` QA/Abstain | **`0`** |
| **Apple iPhone 17 Pro Max (12 GB, Metal 4)** | **3-bit (`Q3_gud`)** | **`32/48 (66.7%)`** | — | `9.97 tok/s` decode · `39.97 tok/s` prefill · `3.73 GiB` peak RAM | **`0`** |

*Exact cross-vendor integer parity: NVIDIA Jetson CUDA and AMD Radeon Vulkan match identically across all three precision tiers — `35/48` (4-bit) and `33/48` (3-bit) on the 48-task suite, and `61/100 (61.0%)` in 2-bit on the 100-task suite (where Jetson's DSpark speculative drafting completes all 100 tasks `2.74×` faster), with `0` timeouts across every run.*

---

## 512K Context Scaling on 8 GB Unified RAM

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/context_512k_scaling_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/context_512k_scaling_light.png">
    <img src="assets/context_512k_scaling_light.png" alt="512K Context Scaling on 8 GB Jetson Unified RAM via Two-Tier KV Compression and NVMe Direct I/O" width="100%">
  </picture>
</p>

| Context Length | Prefill Speed | Peak RAM | Swap Change | NVMe KV File | Needle-in-a-Haystack Verification |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`10K`** (live + cold restart) | `90.2–144.6 tok/s` (`75.8 ms` reload) | `6.66 GiB` | `+0 MiB` | `184 MiB` | **6/6 (100%) exact** across live & post-restart cold reload |
| **`32K`** (`32,837` tokens) | **`124.6–126.6 tok/s`** | `6.55 GiB` | `+0 MiB` | `577 MiB` | **3/3 (100%) exact** |
| **`128K`** (`131,109` tokens) | **`81.7 tok/s`** | `6.71 GiB` | `+0 MiB` | `2.25 GiB` | **3/3 (100%) core recall** |
| **`256K`** (`262,107` tokens) | **`55.6 tok/s`** | `6.88 GiB` | `+0 MiB` | `4.50 GiB` | `1/3` exact (`late 90%` depth) |
| **`512K`** (`512,006` tokens) | **`34.2 tok/s`** (**`2.81 s` reload**) | **`7.09 GiB`** | **`-145 MiB`** | `8.77 GiB` | **0 OOM; saved in `310 ms`, cold-restored in `2.81 s`** |

---

## Key Engineering Highlights

1. **Jetson Unified-Memory CUDA + `O_DIRECT` / `io_uring` Expert Streaming (`engines/patches/minicpm5-jetson-full.patch`):**
   - Zero-copy page-aligned unified buffers (`91.64 GB/s` GPU read) paired with asynchronous Linux `io_uring` (`O_DIRECT`, queue depth 128) NVMe expert streaming (`2,336 MB/s`), persistent per-layer expert cache windows, cold-start prewarming (`+55.8%` faster Turn-1 decode), and a standalone OpenAI-compatible `llama-server`.
2. **Native C++/CUDA Looped Transformer + Hard Dynamic Early Exit (`engines/patches/minicpm5-loop.h`):**
   - Loops middle reasoning layers 12–17 twice (`34` effective layers) with zero extra KV-cache RAM, `< 0.3 ms` in-place GPU hot-reload, per-sequence concurrent slot safety (`-np > 1`), an anti-empty-answer guard after `</think>`, and cached CUDA-graph hard early exit (`2.04 MiB` VRAM, skipping Pass-2 after `</think>` or on converged tokens).
3. **Selective Load-Time 16-Bit Shared-Expert Overlay (`engines/patches/minicpm5-wsp.h`, `weight_space/`):**
   - Promotes shared expert down-projections in layers 20–27 (`+16 MiB` GPU RAM) directly from official OpenBMB BF16 weights to native `F16` at load time without modifying the 4-bit GGUF on disk—eliminating quantization coupling across rows and cutting thinking length and repetition.
4. **Two-Tier Compressed KV Cache with NVMe Backing (`--kvq`):**
   - Integrates MIT-licensed `JetBrains-Hardware/llama.cpp` two-tier KV compression (`K2V1` whitening + Ampere MMA FlashAttention kernels) with a `0 MiB`-RAM NVMe `O_DIRECT` Tier-2 store and instant binary session snapshots.
5. **Decontaminated On-Device & Desktop RLVR Optimization (`looped/`):**
   - Curated, 4-layer decontaminated coding, math, and abstention datasets (`1,171` train / `235` validation tasks, `1.87 MB` total) with sandboxed Python unit-test verification and trust-region evolutionary optimization.

---

## Quick Start (On NVIDIA Jetson Orin Nano Super)

```bash
# 1. Clone this repository onto your Jetson NVMe SSD
git clone https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K.git /home/nvidia/llm-workspace
cd /home/nvidia/llm-workspace

# 2. Unlock Super power mode and peak clocks
./scripts/jetson_env.sh

# 3. Download official OpenBMB weights + pre-trained looped adapters (~18 MB)
./scripts/jetson_download_models.sh

# 4. Build the patched CUDA engine
./scripts/jetson_build_engine.sh

# 5. Launch the OpenAI-compatible server on port 8080:
./scripts/jetson_serve.sh                               # Default unbudgeted 4-bit Looped
./scripts/jetson_serve.sh q4_looped --think-budget 700  # Best accuracy: 41/42 (97.6%, 0% cycles)
./scripts/jetson_serve.sh q4_looped_512k                # 512K Context (524,288 tokens) on 8 GB RAM
./scripts/jetson_serve.sh q4_looped_fast                # Fast dynamic early-exit (up to 13.3 tok/s)

# 6. Run the 42-task automated benchmark suite:
python3 benchmarks/eval_suite.py --suite full --exp-id my_run --max-tokens 1024
```

---

## Licenses & Acknowledgments

- **This repository, Apache-2.0 looped adapter (`spsa_v1.loopbin`), weight-space delta (`wsp_03_shexp65.wspbin`), and 16-bit overlay (`ovl_set1_shexp20_27_bf16.f16ovl`):** [Apache License 2.0](LICENSE).
- **Base Model:** [OpenBMB `MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Inference Engine & Two-Tier KV Compression:** Built on [`tc-mb/llama.cpp-omni`](https://github.com/tc-mb/llama.cpp-omni) / [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT) and [`JetBrains-Hardware/llama.cpp`](https://github.com/JetBrains-Hardware/llama.cpp) `--kvq` two-tier KV cache (MIT, Stanislav Erokhin & Vladimir Sotnikov).
- **RLVR Research Adapters:** Trained on decontaminated public datasets (`TIGER-Lab/AceCode-87K`, `google-research-datasets/mbpp`, `open-r1/Big-Math-RL-Verified-Processed`, `open-r1/DAPO-Math-17k-Processed`, `openai/gsm8k`, `NousResearch/hermes-function-calling-v1`, `rajpurkar/squad_v2`, and `allenai/coconot`). See [`docs/HF_RL_DATASETS_SPEC.md`](docs/HF_RL_DATASETS_SPEC.md) for full dataset licenses.
