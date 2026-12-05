#!/usr/bin/env bash
# Build tc-mb/llama.cpp-omni for Jetson Orin Nano Super (CUDA sm_87) with project patches.
set -euo pipefail

WS="${LLM_WORKSPACE:-/home/nvidia/llm-workspace}"
REPO="$WS/engines/llama.cpp-omni"
BUILD_DIR="$REPO/build-cuda"
JOBS="${BUILD_JOBS:-4}"

export PATH=/usr/local/cuda/bin:$PATH

if [[ ! -d "$REPO" ]]; then
  mkdir -p "$WS/engines"
  git clone --depth 1 https://github.com/tc-mb/llama.cpp-omni.git "$REPO"
fi

cd "$REPO"

if [[ "${APPLY_PATCHES:-0}" == "1" && -n "${PATCH_DIR:-}" && -d "${PATCH_DIR}" ]]; then
  for p in "${PATCH_DIR}"/*.patch; do
    [[ -f "$p" ]] || continue
    echo "[patch] Checking $(basename "$p")..."
    if git apply --check "$p" 2>/dev/null; then
      git apply "$p"
      echo "[patch] Applied $(basename "$p")"
    else
      echo "[patch] Already applied or skipped: $(basename "$p")"
    fi
  done
fi

cmake -S . -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_ALL_QUANTS=OFF \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=OFF

TARGETS=(llama-cli llama-bench llama-completion llama-perplexity)
if grep -q "add_executable(llama-server" tools/server/CMakeLists.txt 2>/dev/null; then
  TARGETS+=(llama-server)
fi

cmake --build "$BUILD_DIR" --config Release --target "${TARGETS[@]}" -j"$JOBS"
ls -lh "$BUILD_DIR/bin/"
