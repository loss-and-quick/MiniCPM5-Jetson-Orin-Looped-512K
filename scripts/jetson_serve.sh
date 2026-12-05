#!/usr/bin/env bash
# One-command tuned launcher for OpenBMB MiniCPM5-15B-A2.5B on NVIDIA Jetson Orin Nano Super (8GB + NVMe)
# Primary profile: q4_looped (Mandatory Looped Transformer, 34 effective layers + dynamic hard early-exit)
# Usage:
#   ./scripts/jetson_serve.sh [q4_looped|q4_looped_512k|q4_looped_fast|q4_loop_tf|q8_looped|q8_looped_wsp|q4_fast_baseline|q8_lco_baseline|q8_wsp|q4_dspark] [extra llama-server args...]
set -euo pipefail

WS="${LLM_WORKSPACE:-/home/nvidia/llm-workspace}"
BIN="${LLAMA_SERVER_BIN:-$WS/engines/llama.cpp-omni/build-cuda/bin/llama-server}"
MODELS="$WS/models/minicpm5-15b-a2.5b"

PROFILE="${1:-q4_looped}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"

# Empirically optimized 27-layer MoE LRU windows (from marginal-gain sweep on Jetson 8GB)
Q4_OPT_WINDOWS="0:122,1:114,2:110,3:86,4:54,5:74,6:78,7:82,8:66,9:74,10:66,11:62,12:66,13:66,14:70,15:70,16:78,17:86,18:78,19:74,20:58,21:66,22:70,23:70,24:82,25:82,26:74"
Q4_512K_WINDOWS="0:40,1:36,2:34,3:28,4:20,5:24,6:26,7:28,8:22,9:24,10:22,11:20,12:22,13:22,14:24,15:24,16:26,17:28,18:26,19:24,20:20,21:22,22:24,23:24,24:28,25:28,26:24"
Q8_OPT_WINDOWS="0:26,1:26,2:46,3:42,4:34,5:42,6:34,7:38,8:34,9:42,10:42,11:38,12:38,13:30,14:38,15:42,16:34,17:34,18:34,19:38,20:38,21:34,22:34,23:34,24:42,25:42,26:42"
Q8_SAFE_WINDOWS="0:22,1:22,2:38,3:34,4:28,5:34,6:28,7:32,8:28,9:34,10:34,11:32,12:32,13:26,14:32,15:34,16:28,17:28,18:28,19:32,20:32,21:28,22:28,23:28,24:34,25:34,26:34"

# Ensure MAXN_SUPER + clocks locked
if [[ "${SKIP_CLOCKS:-0}" != "1" ]]; then
  sudo nvpmodel -m 2 >/dev/null 2>&1 || true
  sudo jetson_clocks >/dev/null 2>&1 || true
fi

# Reclaim clean page cache before allocating pinned CUDA0_ZeroCopy MoE buffers
if [[ "${DROP_CACHES:-1}" == "1" ]]; then
  sync && sudo sh -c "echo 3 > /proc/sys/vm/drop_caches" >/dev/null 2>&1 || true
fi

# Verified Phase 3 Jetson Unified-Memory Zero-Copy (cacheable WC=0) + O_DIRECT + io_uring LES defaults
export GGML_CUDA_ZERO_COPY="${GGML_CUDA_ZERO_COPY:-1}"
export GGML_CUDA_ZERO_COPY_WC="${GGML_CUDA_ZERO_COPY_WC:-0}"
export LLAMA_MOE_O_DIRECT="${LLAMA_MOE_O_DIRECT:-1}"
export LLAMA_MOE_IO_URING="${LLAMA_MOE_IO_URING:-1}"
export LLAMA_MOE_IO_THREADS="${LLAMA_MOE_IO_THREADS:-4}"
export LLAMA_MOE_LOOKAHEAD_PREFETCH="${LLAMA_MOE_LOOKAHEAD_PREFETCH:-1}"
export LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH="${LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH:-6}"
export LLAMA_MOE_PREFETCH_UNIFIED="${LLAMA_MOE_PREFETCH_UNIFIED:-1}"

if [[ -f "$MODELS/lco/hot_experts_minicpm5.txt" && -z "${LLAMA_MOE_PREWARM:-}" ]]; then
  export LLAMA_MOE_PREWARM="$MODELS/lco/hot_experts_minicpm5.txt"
fi

COMMON_ARGS=(
  -a MiniCPM5-15B-A2.5B
  --host 0.0.0.0
  --port "$PORT"
  -fit off
  --no-mmap
  --moe-slot-bank "${MOE_SLOT_BANK:-160}"
  --moe-predictor
  -ngl 99
  -fa on
  -ctk q8_0
  -ctv q8_0
  -b 64
  -ub 64
  -c "$CTX"
  -np 1
  --cache-ram "${CACHE_RAM:-0}"
  --ctx-checkpoints "${CTX_CHECKPOINTS:-0}"
  --min-p 0
  --jinja
)

EXTRA_ARGS=()
case "$PROFILE" in
  q4_looped)
    # Primary mandatory Looped Transformer profile (34L in <think>, 0-overhead 1-stage 28L fast pass after </think>)
    # Verified 37/42 (88.1%: 12/12 Math, 6/10 Code, 11/12 Hallu [0 hallu], 8/8 Repeat, 0.0% cycles)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-76}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    export LLAMA_MINICPM5_LOOP_ADAPTER="${LLAMA_MINICPM5_LOOP_ADAPTER:-$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_COS="${LLAMA_MINICPM5_LOOP_HARD_EE_COS:-0.0}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="${LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY:-1}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    ;;
  q4_looped_512k)
    # Mandatory Looped Transformer (34L) + Mandatory 512K Context (-c 524288) on 8 GB Jetson
    # Uses MIT-licensed JetBrains Hardware Two-Tier KV Cache (--kvq, K2V1) + Jetson NVMe O_DIRECT Tier 2 (0 MiB Tier-2 RAM)
    # Verified end-to-end up to 512,006 tokens (peakRAM 7.09 GiB < 7.2 GiB, 0 OOM, 310ms save / 2.81s cold reload)
    if [[ "${SKIP_CLOCKS:-0}" != "1" ]]; then
      # Eliminate WD Green SN350 APST sleep & PCIe ASPM stalls under sustained O_DIRECT KV + MoE streaming
      sudo sh -c "echo performance > /sys/module/pcie_aspm/parameters/policy" >/dev/null 2>&1 || true
      sudo sh -c "echo 3000 > /sys/block/nvme0n1/queue/io_timeout" >/dev/null 2>&1 || true
      sudo nvme set-feature /dev/nvme0 -f 0x0c -v 0 >/dev/null 2>&1 || true
    fi
    mkdir -p "$WS/kv_cache/snapshots"
    export LLAMA_MOE_IO_URING="${LLAMA_MOE_IO_URING:-0}"
    export LLAMA_KVQ_IO_URING="${LLAMA_KVQ_IO_URING:-0}"
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-26}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_512K_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    export LLAMA_MINICPM5_LOOP_ADAPTER="${LLAMA_MINICPM5_LOOP_ADAPTER:-$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_COS="${LLAMA_MINICPM5_LOOP_HARD_EE_COS:-0.0}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="${LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY:-1}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    EXTRA_ARGS=(
      -c "${CTX_512K:-524288}"
      -b 1024
      -ub 1024
      --kvq
      --kvq-nvme-path "${KVQ_NVME_PATH:-$WS/kv_cache/kvq_tier2.bin}"
      --kvq-resident-cap "${KVQ_RESIDENT_CAP:-1024}"
      --kvq-prefetch-n "${KVQ_PREFETCH_N:-512}"
      --kvq-tail "${KVQ_TAIL:-1024}"
      --kvq-scr-block "${KVQ_SCR_BLOCK:-8192}"
      --slot-save-path "${KVQ_SNAPSHOT_DIR:-$WS/kv_cache/snapshots}"
    )
    ;;
  q4_looped_fast)
    # Looped Transformer + dynamic per-token cosine hard early-exit (60.3% skip, 35/42, 12/12 Math, 8/8 Repeat, 0% cycles, up to 13.5 tok/s)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-76}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    export LLAMA_MINICPM5_LOOP_ADAPTER="${LLAMA_MINICPM5_LOOP_ADAPTER:-$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_COS="${LLAMA_MINICPM5_LOOP_HARD_EE_COS:-0.555}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="${LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY:-1}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    ;;
  q4_loop_tf)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-76}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    export LLAMA_MINICPM5_LOOP_SPEC="${LLAMA_MINICPM5_LOOP_SPEC:-12:18:2:0.12:0.15:prev:0.0}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    ;;
  q8_looped)
    # 8-bit Q8_0-LCO + Looped Transformer (34L) + dynamic hard early-exit (0% cycles, 3.13-3.39 tok/s)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-36}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q8_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-4}"
    export LLAMA_MINICPM5_LOOP_ADAPTER="${LLAMA_MINICPM5_LOOP_ADAPTER:-$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_COS="${LLAMA_MINICPM5_LOOP_HARD_EE_COS:-0.555}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="${LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY:-1}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf"
    EXTRA_ARGS=(--chat-template-file "$MODELS/meta/minicpm5_working.jinja")
    ;;
  q8_looped_wsp)
    # 8-bit Q8_0-LCO + Looped Transformer + MIT WSP delta (RAM-safe DECODE_WINDOW=30, CTX=2048, 3.37-3.81 tok/s)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-30}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q8_SAFE_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-4}"
    export LLAMA_MINICPM5_LOOP_ADAPTER="${LLAMA_MINICPM5_LOOP_ADAPTER:-$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_COS="${LLAMA_MINICPM5_LOOP_HARD_EE_COS:-0.555}"
    export LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="${LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY:-1}"
    export LLAMA_WSP_DELTA="${LLAMA_WSP_DELTA:-$WS/weight_space/deltas/wsp_03_shexp65.wspbin}"
    CTX="${CTX_Q8_WSP:-2048}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf"
    EXTRA_ARGS=(-c "$CTX" --chat-template-file "$MODELS/meta/minicpm5_working.jinja")
    ;;
  q4_fast_baseline|q4_fast)
    # Legacy non-looped baseline (for A/B speed/quality comparison only)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-76}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    ;;
  q4_wsp)
    # Legacy non-looped Q4 + WSP ablation profile
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-76}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q4_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-0}"
    export LLAMA_WSP_DELTA="${LLAMA_WSP_DELTA:-$WS/weight_space/deltas/wsp_03_shexp65.wspbin}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    ;;
  q4_dspark)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-64}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-0:88,1:80}"
    export LLAMA_MOE_WINDOW_MAX_ROWS="${LLAMA_MOE_WINDOW_MAX_ROWS:-4}"
    export LLAMA_MOE_LOOKAHEAD_PREFETCH="0"
    export LLAMA_MOE_MATMUL_SPLIT="0"
    CTX="${CTX_DSPARK:-2048}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"
    EXTRA_ARGS=(
      -c "$CTX"
      -md "$MODELS/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf"
      --spec-type draft-dspark
      --spec-draft-n-max "${DSPARK_N_MAX:-3}"
      --spec-draft-p-min "${DSPARK_P_MIN:-0.4}"
      --n-gpu-layers-draft 99
    )
    ;;
  q8_lco_baseline|q8_lco)
    # Legacy non-looped 8-bit baseline
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-36}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q8_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-4}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf"
    EXTRA_ARGS=(--chat-template-file "$MODELS/meta/minicpm5_working.jinja")
    ;;
  q8_wsp)
    export LLAMA_MOE_DECODE_WINDOW="${LLAMA_MOE_DECODE_WINDOW:-36}"
    export LLAMA_MOE_LAYER_WINDOWS="${LLAMA_MOE_LAYER_WINDOWS:-$Q8_OPT_WINDOWS}"
    export LLAMA_MOE_MATMUL_SPLIT="${LLAMA_MOE_MATMUL_SPLIT:-4}"
    export LLAMA_WSP_DELTA="${LLAMA_WSP_DELTA:-$WS/weight_space/deltas/wsp_03_shexp65.wspbin}"
    MODEL="$MODELS/lco/MiniCPM5-15B-A2.5B-Q8_0-LCO.gguf"
    EXTRA_ARGS=(--chat-template-file "$MODELS/meta/minicpm5_working.jinja")
    ;;
  *)
    echo "Unknown profile: $PROFILE" >&2
    echo "Available: q4_looped (default) | q4_looped_512k | q4_looped_fast | q4_loop_tf | q8_looped | q8_looped_wsp | q4_fast_baseline | q8_lco_baseline | q8_wsp | q4_dspark" >&2
    exit 1
    ;;
esac

shift || true
exec "$BIN" -m "$MODEL" "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}" "$@"
