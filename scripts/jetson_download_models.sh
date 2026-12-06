#!/usr/bin/env bash
# Reproducible downloader for official OpenBMB MiniCPM5-15B-A2.5B artifacts directly on Jetson NVMe.
set -euo pipefail

BASE="${LLM_WORKSPACE:-/home/nvidia/llm-workspace}/models/minicpm5-15b-a2.5b"
mkdir -p "$BASE"/{meta,lco,gguf,dspark,deltas,looped_adapters}

check_disk() {
  local pct avail_gb
  pct=$(df --output=pcent / | tail -n 1 | tr -dc '0-9')
  avail_gb=$(df -BG --output=avail / | tail -n 1 | tr -dc '0-9')
  if (( pct > 80 || avail_gb < 35 )); then
    echo "ERROR: Insufficient safe disk headroom (used=${pct}%, avail=${avail_gb}G)." >&2
    exit 1
  fi
}

dl() {
  local url="$1" dest="$2"
  check_disk
  echo "[$(date -Is)] Downloading -> $dest"
  curl -fL -C - --retry 5 --retry-delay 5 -o "$dest" "$url"
}

# Metadata & tokenizer
for f in config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja special_tokens_map.json; do
  dl "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/resolve/main/$f" "$BASE/meta/$f"
done

# Official DSpark draft model (0.86 GB)
dl "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf" \
   "$BASE/dspark/MiniCPM5-15B-A2.5B-DSpark.gguf"

# Official Q4_K_M-LCO repacked GGUF with built-in expert predictor (9.19 GB)
dl "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q4_K_M-LCO-GGUF/resolve/main/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf" \
   "$BASE/lco/MiniCPM5-15B-A2_5B-Q4_K_M-LCO.gguf"

# Official standard Q4_K_M GGUF (9.12 GB)
dl "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" \
   "$BASE/gguf/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"

# Optional: Official standard Q8_0 GGUF (15.97 GB, set INCLUDE_Q8=1 to fetch)
if [[ "${INCLUDE_Q8:-0}" == "1" ]]; then
  dl "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q8_0.gguf" \
     "$BASE/gguf/MiniCPM5-15B-A2.5B-Q8_0.gguf"
fi

# Published Jetson Looped Adapters, WSP Delta, F16 Coda Overlay & Prewarm List (~18 MB total)
WS="${LLM_WORKSPACE:-/home/nvidia/llm-workspace}"
HF_ADAPTER_REPO="${HF_ADAPTER_REPO:-punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters}"
mkdir -p "$WS/looped/checkpoints" "$WS/weight_space/deltas" "$WS/weight_space/overlays"

dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/looped_adapters/minicpm5_loop_12_18_t2_jetson_stageb_v1.loopbin" \
   "$WS/looped/checkpoints/minicpm5_loop_12_18_t2_jetson_stageb_v1.loopbin"
dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/looped_adapters/minicpm5_loop_12_18_t2_spsa_v1.loopbin" \
   "$WS/looped/checkpoints/minicpm5_loop_12_18_t2_spsa_v1.loopbin"
dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/looped_adapters/minicpm5_loop_12_18_t2_rlvr_v1.loopbin" \
   "$WS/looped/checkpoints/minicpm5_loop_12_18_t2_rlvr_v1.loopbin"
dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/deltas/wsp_03_shexp65.wspbin" \
   "$WS/weight_space/deltas/wsp_03_shexp65.wspbin"
dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/overlays/ovl_set1_shexp20_27_bf16.f16ovl" \
   "$WS/weight_space/overlays/ovl_set1_shexp20_27_bf16.f16ovl"
dl "https://huggingface.co/$HF_ADAPTER_REPO/resolve/main/prewarm/hot_experts_minicpm5.txt" \
   "$BASE/lco/hot_experts_minicpm5.txt"

chmod a-w "$BASE"/lco/*.gguf "$BASE"/gguf/*.gguf "$BASE"/dspark/*.gguf 2>/dev/null || true
echo "[$(date -Is)] All official base weights (read-only) and Jetson adapters downloaded."
ls -lh "$BASE"/*/* "$WS"/looped/checkpoints/*.loopbin "$WS"/weight_space/deltas/*.wspbin "$WS"/weight_space/overlays/*.f16ovl 2>/dev/null || true
