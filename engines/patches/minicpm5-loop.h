#pragma once

// Native C++/CUDA Looped Transformer Runtime for OpenBMB MiniCPM5-15B-A2.5B
// Supports:
//   1. Training-free / ODE-damped + LoopCD-Hidden looping via env:
//        LLAMA_MINICPM5_LOOP_SPEC="start:end:passes:gs:omega[:ref[:ee_cos]]"
//        e.g. "11:19:2:0.15:0.15:prev:0.0"
//   2. Trained Gated Workspace Looped Adapter (.loopbin, magic "MCPMLOOP"):
//        LLAMA_MINICPM5_LOOP_ADAPTER="/path/to/adapter.loopbin"
//      - WorkspaceEntry (RMSNorm + RMS-matched state bridge + low-rank [2H->R->H] with zero-init gates gs, gm)
//      - Optional per-core-layer CrossPassMixer
//      - Optional per-core-layer pass-conditioned MoE router bias delta (router.bias_delta)
//      - Optional LoopCD-Hidden core-exit extrapolation (RMS-matched)
//      - Optional cosine-similarity soft early-exit gate (ee_cos)
//      - True token-level HARD dynamic early-exit (2-stage graph split on decode):
//          LLAMA_MINICPM5_LOOP_HARD_EE_COS="0.90"         (skip Pass 2 when cos(anchor, h0) >= thresh; <0 = force skip)
//          LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY="1"     (skip Pass 2 outside <think>...</think>)
//          LLAMA_MINICPM5_LOOP_HARD_EE_LOG="1"            (log cosine distribution & skip ratio)
//
// Memory cost on Jetson Orin Nano Super: ~0.4-3.0 MiB GPU RAM, 0 extra KV cache RAM (shared/final-pass KV).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama-impl.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <sys/stat.h>
#endif

struct minicpm5_loop_runtime {
    bool        enabled          = false;
    int32_t     model_layers     = 28;
    int32_t     hidden_size      = 2048;
    int32_t     n_expert         = 160;
    int32_t     loop_start       = 10;
    int32_t     loop_end         = 20;   // exclusive: loops layers [loop_start .. loop_end - 1]
    int32_t     num_passes       = 1;    // 1 = disabled, 2..3 = looped
    int32_t     rank_entry       = 0;
    int32_t     rank_mix         = 0;
    float       loopcd_omega     = 0.0f;
    bool        loopcd_ref_first = false; // false = "prev" (T-2), true = "first" (pass 0)
    float       early_exit_cos   = 0.0f;  // soft gate: if > 0, smoothly damp pass >= 1 when cos(anchor, h0) >= thresh
    bool        use_router_delta = false;
    float       scalar_gs        = 0.0f;  // used in zero-file env mode when ws_gs == nullptr

    // True token-level HARD dynamic early-exit controls (decode n_tokens == 1)
    float       hard_ee_cos        = 0.0f;  // >0: skip Pass 2 when cos >= thresh; <0: force skip; 0: off
    bool        hard_ee_think_only = false; // true: skip Pass 2 whenever !in_think
    bool        hard_ee_log        = false;
    mutable int exec_stage         = 0;     // 0=full, 1=stage1(0..loop_end-1), 2=stage2_fast(loop_end..end), 3=stage2_loop(pass2+coda), 4=28L fast
    mutable bool in_think          = false;

    // Phase 10C: Optional opt-in soft <think> budget controller (default 0 = OFF; raw benchmarks untouched)
    int32_t     think_budget             = 0;  // >0: smoothly ramp </think> logit and cap at budget tokens
    int32_t     think_budget_ramp        = 48; // smooth quadratic ramp window before think_budget
    mutable int32_t think_tok_count      = 0;
    mutable bool budget_applied_this_step = false;
    mutable uint64_t budget_triggers     = 0;

    // Phase 10D: Optional 28L non-looped prefill on long contexts (while keeping 34L looped decode)
    int32_t     skip_long_prefill_n      = 0;  // >0: skip Pass 2 during multi-token prefill when max_pos >= N
    mutable uint64_t long_prefill_skips  = 0;

    // Hard early-exit telemetry
    mutable uint64_t ee_total          = 0;
    mutable uint64_t ee_skipped        = 0;
    mutable uint64_t ee_skipped_cos    = 0;
    mutable uint64_t ee_skipped_ans    = 0;
    mutable double   ee_cos_sum        = 0.0;
    mutable float    ee_cos_min        =  2.0f;
    mutable float    ee_cos_max        = -2.0f;
    mutable std::vector<float> ee_cos_recent;

    // Resident GPU (or fallback CPU) adapter tensors allocated once at model load
    ggml_context *          ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    ggml_context *          ee_ctx = nullptr;
    ggml_backend_buffer_t   ee_buf = nullptr;

    ggml_tensor * ws_norm_s    = nullptr; // [H]
    ggml_tensor * ws_norm_a    = nullptr; // [H]
    ggml_tensor * ws_gs        = nullptr; // [H, P]  (P = num_passes - 1)
    ggml_tensor * ws_gm        = nullptr; // [H, P]
    ggml_tensor * ws_entry_a   = nullptr; // [2H, R]  (transposed from Python [2H, R] -> GGML ne0=2H, ne1=R)
    ggml_tensor * ws_entry_b   = nullptr; // [R, H]   (transposed from Python [R, H] -> GGML ne0=R, ne1=H)

    ggml_tensor * mix_norm     = nullptr; // [H, C]
    ggml_tensor * mix_dk       = nullptr; // [H, C, P]
    ggml_tensor * mix_g        = nullptr; // [H, C, P]
    ggml_tensor * mix_a        = nullptr; // [H, R_mix, C]
    ggml_tensor * mix_b        = nullptr; // [R_mix, H, C]

    ggml_tensor * router_delta = nullptr; // [n_expert, C, P]
    ggml_tensor * ws_omega     = nullptr; // [1] (GPU scalar for zero-rebuild hot-reload of LoopCD omega)

    // Tiny resident GPU scratch tensors for 2-stage hard early-exit (~16 KiB)
    ggml_tensor * ee_anchor    = nullptr; // [H, 1] F32
    ggml_tensor * ee_h0        = nullptr; // [H, 1] F32
    ggml_tensor * ee_cos       = nullptr; // [1, 1] F32
    ggml_tensor * ee_mprev     = nullptr; // [H, C] F32 (only if rank_mix > 0)

    std::string   adapter_file;
    bool          hot_reload   = false;
    int64_t       last_mtime_ns = 0;
    mutable std::mutex reload_mtx;

    ~minicpm5_loop_runtime() {
        if (ee_total > 0) {
            log_ee_stats(true);
        }
        reset();
    }

    bool hard_ee_enabled() const {
        return enabled && num_passes >= 2 && loop_end < model_layers &&
               ee_anchor != nullptr && ee_h0 != nullptr && ee_cos != nullptr &&
               (hard_ee_cos != 0.0f || hard_ee_think_only);
    }

    void observe_tokens(const int32_t * tokens, int32_t n_tokens) const {
        budget_applied_this_step = false;
        if (!tokens || n_tokens <= 0) {
            return;
        }
        // Reset per-generation think counter on multi-token prefill
        if (n_tokens > 1) {
            think_tok_count = 0;
        }
        // MiniCPM5-15B-A2.5B special token IDs: <think>=8, </think>=9, <|im_start|>=130072, <|im_end|>=130073
        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t t = tokens[i];
            if (t == 8) {
                in_think = true;
                think_tok_count = 0;
            } else if (t == 9 || t == 130072 || t == 130073) {
                in_think = false;
                think_tok_count = 0;
            } else if (n_tokens == 1 && in_think) {
                think_tok_count++;
            }
        }
    }

    // Opt-in soft <think> budget controller (LLAMA_MINICPM5_THINK_BUDGET, default 0 = OFF)
    void apply_think_budget(float * row_logits, int32_t n_vocab) const {
        if (think_budget <= 0 || !in_think || !row_logits || n_vocab <= 9 || budget_applied_this_step) {
            return;
        }
        budget_applied_this_step = true;
        if (think_tok_count >= think_budget) {
            row_logits[9] += 50.0f;
            budget_triggers++;
        } else if (think_tok_count >= think_budget - think_budget_ramp) {
            const float denom = (float) std::max<int32_t>(1, think_budget_ramp);
            const float frac  = (float) (think_tok_count - (think_budget - think_budget_ramp)) / denom;
            row_logits[9] += 10.0f * frac * frac;
        }
    }

    bool should_skip_long_prefill(int32_t n_tokens, int32_t max_pos) const {
        if (!enabled || num_passes < 2 || skip_long_prefill_n <= 0 || n_tokens <= 1) {
            return false;
        }
        if (max_pos >= skip_long_prefill_n || n_tokens >= skip_long_prefill_n) {
            long_prefill_skips++;
            return true;
        }
        return false;
    }

    void record_preskip(bool is_force) const {
        ee_total++;
        ee_skipped++;
        if (is_force) {
            ee_skipped_cos++;
        } else {
            ee_skipped_ans++;
        }
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
    }

    void record_preloop() const {
        ee_total++;
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
    }

    bool decide_skip_pass2(float cos_val) const {
        ee_total++;
        ee_cos_sum += (double) cos_val;
        if (cos_val < ee_cos_min) ee_cos_min = cos_val;
        if (cos_val > ee_cos_max) ee_cos_max = cos_val;
        if (hard_ee_log && ee_cos_recent.size() < 4096) {
            ee_cos_recent.push_back(cos_val);
        }

        bool skip = false;
        if (hard_ee_cos < 0.0f) {
            skip = true;
            ee_skipped_cos++;
        } else if (hard_ee_think_only && !in_think) {
            skip = true;
            ee_skipped_ans++;
        } else if (hard_ee_cos > 0.0f && cos_val >= hard_ee_cos) {
            skip = true;
            ee_skipped_cos++;
        }
        if (skip) {
            ee_skipped++;
        }
        if (hard_ee_log && (ee_total % 200 == 0)) {
            log_ee_stats(false);
        }
        return skip;
    }

    void log_ee_stats(bool final_summary) const {
        if (ee_total == 0) return;
        const double pct = 100.0 * (double) ee_skipped / (double) ee_total;
        const uint64_t n_cos = ee_total - ee_skipped_ans;
        const double mean_c = n_cos > 0 ? (ee_cos_sum / (double) n_cos) : 0.0;
        if (!ee_cos_recent.empty()) {
            std::vector<float> tmp = ee_cos_recent;
            std::sort(tmp.begin(), tmp.end());
            auto pct_at = [&](double q) -> float {
                size_t idx = (size_t) std::min<double>((double) (tmp.size() - 1), std::max<double>(0.0, q * (double) (tmp.size() - 1)));
                return tmp[idx];
            };
            fprintf(stderr, "[loop-ee]%s total=%llu skipped=%llu (%.1f%%: cos=%llu ans=%llu) cos mean=%.4f min=%.4f p25=%.4f p50=%.4f p75=%.4f p90=%.4f max=%.4f\n",
                    final_summary ? " [FINAL]" : "",
                    (unsigned long long) ee_total,
                    (unsigned long long) ee_skipped,
                    pct,
                    (unsigned long long) ee_skipped_cos,
                    (unsigned long long) ee_skipped_ans,
                    mean_c, ee_cos_min,
                    pct_at(0.25), pct_at(0.50), pct_at(0.75), pct_at(0.90),
                    ee_cos_max);
        } else {
            fprintf(stderr, "[loop-ee]%s total=%llu skipped=%llu (%.1f%%: cos=%llu ans=%llu) cos mean=%.4f min=%.4f max=%.4f\n",
                    final_summary ? " [FINAL]" : "",
                    (unsigned long long) ee_total,
                    (unsigned long long) ee_skipped,
                    pct,
                    (unsigned long long) ee_skipped_cos,
                    (unsigned long long) ee_skipped_ans,
                    mean_c, ee_cos_min, ee_cos_max);
        }
        fflush(stderr);
    }

    void reset() {
        if (ee_buf) {
            ggml_backend_buffer_free(ee_buf);
            ee_buf = nullptr;
        }
        if (ee_ctx) {
            ggml_free(ee_ctx);
            ee_ctx = nullptr;
        }
        if (buf) {
            ggml_backend_buffer_free(buf);
            buf = nullptr;
        }
        if (ctx) {
            ggml_free(ctx);
            ctx = nullptr;
        }
        ws_norm_s = ws_norm_a = ws_gs = ws_gm = ws_entry_a = ws_entry_b = nullptr;
        mix_norm = mix_dk = mix_g = mix_a = mix_b = nullptr;
        router_delta = nullptr;
        ws_omega = nullptr;
        ee_anchor = ee_h0 = ee_cos = ee_mprev = nullptr;
        adapter_file.clear();
        hot_reload = false;
        last_mtime_ns = 0;
        hard_ee_cos = 0.0f;
        hard_ee_think_only = false;
        hard_ee_log = false;
        exec_stage = 0;
        in_think = false;
        think_budget = 0;
        think_budget_ramp = 48;
        think_tok_count = 0;
        budget_applied_this_step = false;
        budget_triggers = 0;
        skip_long_prefill_n = 0;
        long_prefill_skips = 0;
        ee_total = ee_skipped = ee_skipped_cos = ee_skipped_ans = 0;
        ee_cos_sum = 0.0;
        ee_cos_min = 2.0f;
        ee_cos_max = -2.0f;
        ee_cos_recent.clear();
        enabled = false;
        num_passes = 1;
    }

    void init_hard_ee(ggml_backend_buffer_type_t buft) {
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_COS")) {
            if (*v) hard_ee_cos = std::strtof(v, nullptr);
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY")) {
            hard_ee_think_only = (*v && v[0] != '0');
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_HARD_EE_LOG")) {
            hard_ee_log = (*v && v[0] != '0');
        }
        if (!(hard_ee_cos != 0.0f || hard_ee_think_only)) {
            return;
        }
        if (loop_end >= model_layers) {
            LLAMA_LOG_WARN("[loop] hard early-exit disabled because loop_end (%d) >= model_layers (%d)\n",
                           loop_end, model_layers);
            hard_ee_cos = 0.0f;
            hard_ee_think_only = false;
            return;
        }
        const size_t ee_ctx_mem = ggml_tensor_overhead() * 8;
        struct ggml_init_params ip = { ee_ctx_mem, nullptr, true };
        ee_ctx = ggml_init(ip);
        if (!ee_ctx) {
            throw std::runtime_error("ggml_init failed for hard early-exit scratch");
        }
        ee_anchor = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, 1);
        ee_h0     = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, 1);
        ee_cos    = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, 1, 1);
        if (rank_mix > 0) {
            ee_mprev = ggml_new_tensor_2d(ee_ctx, GGML_TYPE_F32, hidden_size, core_len());
        }
        if (!buft) {
            buft = ggml_backend_cpu_buffer_type();
        }
        ee_buf = ggml_backend_alloc_ctx_tensors_from_buft(ee_ctx, buft);
        if (!ee_buf) {
            throw std::runtime_error("failed to allocate backend buffer for hard early-exit scratch");
        }
        ggml_backend_buffer_set_usage(ee_buf, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        fprintf(stderr, "[loop] hard early-exit enabled: hard_ee_cos=%.4f, think_only=%s, log=%s (%.1f KiB on %s)\n",
                hard_ee_cos,
                hard_ee_think_only ? "on" : "off",
                hard_ee_log ? "on" : "off",
                (double) ggml_backend_buffer_get_size(ee_buf) / 1024.0,
                ggml_backend_buffer_name(ee_buf));
        fflush(stderr);
    }

    static int64_t file_mtime_ns(const std::string & path) {
#ifdef _WIN32
        struct _stat64 st {};
        if (_stat64(path.c_str(), &st) == 0) {
            return (int64_t) st.st_mtime * 1000000000LL;
        }
#else
        struct stat st {};
        if (stat(path.c_str(), &st) == 0) {
#ifdef __APPLE__
            return (int64_t) st.st_mtimespec.tv_sec * 1000000000LL + (int64_t) st.st_mtimespec.tv_nsec;
#else
            return (int64_t) st.st_mtim.tv_sec * 1000000000LL + (int64_t) st.st_mtim.tv_nsec;
#endif
        }
#endif
        return 0;
    }

    int32_t core_len() const {
        return std::max(0, loop_end - loop_start);
    }

    static std::vector<float> transpose_2d(const float * src, int64_t rows, int64_t cols) {
        std::vector<float> out((size_t) rows * (size_t) cols);
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                out[(size_t) c * (size_t) rows + (size_t) r] = src[(size_t) r * (size_t) cols + (size_t) c];
            }
        }
        return out;
    }

    void init_phase10_controls() {
        if (const char * v = std::getenv("LLAMA_MINICPM5_THINK_BUDGET")) {
            if (*v) think_budget = std::max(0, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_THINK_BUDGET_RAMP")) {
            if (*v) think_budget_ramp = std::max(1, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MINICPM5_LOOP_SKIP_LONG_PREFILL")) {
            if (*v) skip_long_prefill_n = std::max(0, std::atoi(v));
        }
        if (think_budget > 0) {
            fprintf(stderr, "[loop] opt-in soft <think> budget enabled: budget=%d ramp=%d (default OFF when unset)\n",
                    think_budget, think_budget_ramp);
            fflush(stderr);
        }
        if (skip_long_prefill_n > 0) {
            fprintf(stderr, "[loop] long-context 28L prefill enabled: skip_long_prefill_n=%d (34L looped decode preserved)\n",
                    skip_long_prefill_n);
            fflush(stderr);
        }
    }

    bool init_from_env(int32_t model_n_layer, int32_t model_n_embd, int32_t model_n_expert, ggml_backend_buffer_type_t buft) {
        reset();
        model_layers = model_n_layer;
        hidden_size  = model_n_embd;
        n_expert     = model_n_expert;

        init_phase10_controls();

        const char * adapter_path = std::getenv("LLAMA_MINICPM5_LOOP_ADAPTER");
        const char * spec_env     = std::getenv("LLAMA_MINICPM5_LOOP_SPEC");

        if (adapter_path && *adapter_path) {
            return load_loopbin(adapter_path, model_n_layer, buft);
        }
        if (spec_env && *spec_env) {
            return load_env_spec(spec_env, model_n_layer, buft);
        }
        return false;
    }

    bool load_env_spec(const std::string & spec, int32_t model_n_layer, ggml_backend_buffer_type_t buft) {
        // Format: start:end:passes:gs:omega[:ref[:ee_cos]]
        std::vector<std::string> parts;
        std::stringstream ss(spec);
        std::string item;
        while (std::getline(ss, item, ':')) {
            parts.push_back(item);
        }
        if (parts.size() < 5) {
            LLAMA_LOG_WARN("[loop] invalid LLAMA_MINICPM5_LOOP_SPEC='%s' (need start:end:passes:gs:omega[:ref[:ee_cos]])\n",
                           spec.c_str());
            return false;
        }
        loop_start       = std::atoi(parts[0].c_str());
        loop_end         = std::atoi(parts[1].c_str());
        num_passes       = std::atoi(parts[2].c_str());
        scalar_gs        = std::strtof(parts[3].c_str(), nullptr);
        loopcd_omega     = std::strtof(parts[4].c_str(), nullptr);
        loopcd_ref_first = (parts.size() >= 6 && parts[5] == "first");
        early_exit_cos   = (parts.size() >= 7) ? std::strtof(parts[6].c_str(), nullptr) : 0.0f;

        if (num_passes < 2 || loop_start < 1 || loop_end <= loop_start || loop_end > model_n_layer) {
            LLAMA_LOG_WARN("[loop] invalid loop span [%d,%d) passes=%d for n_layer=%d\n",
                           loop_start, loop_end, num_passes, model_n_layer);
            return false;
        }
        enabled = true;
        LLAMA_LOG_INFO("[loop] training-free mode enabled: core=[%d,%d) (%d layers), T=%d, gs=%.4f, omega=%.4f (%s), ee_cos=%.4f\n",
                       loop_start, loop_end, core_len(), num_passes, scalar_gs, loopcd_omega,
                       loopcd_ref_first ? "first" : "prev", early_exit_cos);
        init_hard_ee(buft);
        return true;
    }

    bool load_loopbin(const std::string & path, int32_t model_n_layer, ggml_backend_buffer_type_t buft) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("failed to open .loopbin adapter: " + path);
        }
        char magic[8] = {};
        f.read(magic, 8);
        if (std::memcmp(magic, "MCPMLOOP", 8) != 0) {
            throw std::runtime_error("invalid .loopbin magic in " + path);
        }
        uint32_t ver = 0, meta_len = 0;
        f.read(reinterpret_cast<char *>(&ver), 4);
        f.read(reinterpret_cast<char *>(&meta_len), 4);
        if (ver != 1 || meta_len == 0 || meta_len > (16u << 20)) {
            throw std::runtime_error("unsupported .loopbin version or header size in " + path);
        }
        std::string meta_str(meta_len, '\0');
        f.read(meta_str.data(), meta_len);
        const size_t prefix = 16 + meta_len;
        const size_t pad = (64 - (prefix % 64)) % 64;
        if (pad > 0) {
            f.seekg((std::streamoff) pad, std::ios::cur);
        }

        const auto meta = nlohmann::json::parse(meta_str);
        const auto & cfg = meta.at("config");
        hidden_size      = cfg.value("hidden_size", hidden_size);
        n_expert         = cfg.value("n_expert", n_expert);
        loop_start       = cfg.at("loop_start").get<int32_t>();
        loop_end         = cfg.at("loop_end").get<int32_t>();
        num_passes       = cfg.at("num_passes").get<int32_t>();
        rank_entry       = cfg.value("rank_entry", 0);
        rank_mix         = cfg.value("rank_mix", 0);
        loopcd_omega     = cfg.value("loopcd_omega", 0.0f);
        loopcd_ref_first = (cfg.value("loopcd_ref", std::string("prev")) == "first");
        early_exit_cos   = cfg.value("early_exit_cos", 0.0f);
        use_router_delta = cfg.value("use_router_delta", false);

        if (num_passes < 2 || loop_start < 1 || loop_end <= loop_start || loop_end > model_n_layer) {
            throw std::runtime_error("invalid .loopbin span or num_passes in " + path);
        }

        // Read payload
        const std::streampos payload_start = f.tellg();
        f.seekg(0, std::ios::end);
        const size_t payload_size = (size_t) (f.tellg() - payload_start);
        f.seekg(payload_start, std::ios::beg);
        std::vector<uint8_t> payload(payload_size);
        if (payload_size > 0) {
            f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) payload_size);
        }

        struct t_entry {
            size_t offset;
            size_t nbytes;
            std::vector<int64_t> shape;
        };
        std::unordered_map<std::string, t_entry> dir;
        for (const auto & e : meta.at("tensors")) {
            dir[e.at("name").get<std::string>()] = {
                e.at("offset").get<size_t>(),
                e.at("nbytes").get<size_t>(),
                e.at("shape").get<std::vector<int64_t>>()
            };
        }

        const int64_t H = hidden_size;
        const int64_t P = std::max<int64_t>(1, num_passes - 1);
        const int64_t C = core_len();

        const size_t ctx_mem = ggml_tensor_overhead() * 32;
        struct ggml_init_params ip = { ctx_mem, nullptr, true };
        ctx = ggml_init(ip);
        if (!ctx) {
            throw std::runtime_error("ggml_init failed for .loopbin adapter");
        }

        if (dir.count("ws.norm_s"))  ws_norm_s  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        if (dir.count("ws.norm_a"))  ws_norm_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        if (dir.count("ws.gs"))      ws_gs      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P);
        if (dir.count("ws.gm"))      ws_gm      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, P);
        if (rank_entry > 0 && dir.count("ws.entry_a") && dir.count("ws.entry_b")) {
            // GGML mul_mat(W, x) expects W.ne[0] == x.ne[0]
            ws_entry_a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * H, rank_entry);
            ws_entry_b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank_entry, H);
        }
        if (rank_mix > 0 && dir.count("mix.a") && dir.count("mix.b")) {
            mix_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, H, C);
            mix_dk   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, C, P);
            mix_g    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, C, P);
            mix_a    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, rank_mix, C);
            mix_b    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, rank_mix, H, C);
        }
        if (use_router_delta && dir.count("router.bias_delta")) {
            router_delta = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_expert, C, P);
        }
        ws_omega = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        if (!buft) {
            buft = ggml_backend_cpu_buffer_type();
        }
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate backend buffer for .loopbin adapter");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        auto upload_raw = [&](ggml_tensor * t, const std::string & name) {
            if (!t) return;
            const auto & e = dir.at(name);
            GGML_ASSERT(e.nbytes == ggml_nbytes(t));
            ggml_backend_tensor_set(t, payload.data() + e.offset, 0, e.nbytes);
        };
        auto upload_transposed_2d = [&](ggml_tensor * t, const std::string & name, int64_t py_rows, int64_t py_cols) {
            if (!t) return;
            const auto & e = dir.at(name);
            GGML_ASSERT(e.nbytes == (size_t) (py_rows * py_cols) * sizeof(float));
            const float * src = reinterpret_cast<const float *>(payload.data() + e.offset);
            auto tr = transpose_2d(src, py_rows, py_cols);
            ggml_backend_tensor_set(t, tr.data(), 0, tr.size() * sizeof(float));
        };

        upload_raw(ws_norm_s, "ws.norm_s");
        upload_raw(ws_norm_a, "ws.norm_a");
        upload_raw(ws_gs, "ws.gs");
        upload_raw(ws_gm, "ws.gm");
        upload_transposed_2d(ws_entry_a, "ws.entry_a", 2 * H, rank_entry);
        upload_transposed_2d(ws_entry_b, "ws.entry_b", rank_entry, H);

        if (mix_a && mix_b) {
            upload_raw(mix_norm, "mix.norm");
            upload_raw(mix_dk, "mix.dk");
            upload_raw(mix_g, "mix.g");
            // mix.a Python shape [C, H, R_mix] -> per-layer transpose [H, R_mix] -> [R_mix, H] -> GGML [H, R_mix, C]
            const auto & ea = dir.at("mix.a");
            const auto & eb = dir.at("mix.b");
            const float * pa = reinterpret_cast<const float *>(payload.data() + ea.offset);
            const float * pb = reinterpret_cast<const float *>(payload.data() + eb.offset);
            std::vector<float> tr_a((size_t) (C * H * rank_mix));
            std::vector<float> tr_b((size_t) (C * rank_mix * H));
            for (int64_t j = 0; j < C; ++j) {
                auto ta = transpose_2d(pa + j * H * rank_mix, H, rank_mix);
                auto tb = transpose_2d(pb + j * rank_mix * H, rank_mix, H);
                std::memcpy(tr_a.data() + j * H * rank_mix, ta.data(), ta.size() * sizeof(float));
                std::memcpy(tr_b.data() + j * rank_mix * H, tb.data(), tb.size() * sizeof(float));
            }
            ggml_backend_tensor_set(mix_a, tr_a.data(), 0, tr_a.size() * sizeof(float));
            ggml_backend_tensor_set(mix_b, tr_b.data(), 0, tr_b.size() * sizeof(float));
        }

        upload_raw(router_delta, "router.bias_delta");

        // Optional env overrides for fast inference-time sweeps without rewriting files
        if (const char * ov_omega = std::getenv("LLAMA_MINICPM5_LOOP_OMEGA")) {
            if (*ov_omega) loopcd_omega = std::strtof(ov_omega, nullptr);
        }
        if (const char * ov_ee = std::getenv("LLAMA_MINICPM5_LOOP_EE_COS")) {
            if (*ov_ee) early_exit_cos = std::strtof(ov_ee, nullptr);
        }
        if (ws_omega) {
            ggml_backend_tensor_set(ws_omega, &loopcd_omega, 0, sizeof(float));
        }
        adapter_file = path;
        last_mtime_ns = file_mtime_ns(path);
        const char * hr = std::getenv("LLAMA_MINICPM5_LOOP_HOT_RELOAD");
        hot_reload = (hr && *hr && hr[0] != '0');

        enabled = true;
        LLAMA_LOG_INFO("[loop] loaded .loopbin '%s' (%.3f MiB on %s, hot_reload=%s): core=[%d,%d) (%dL), T=%d, rank_entry=%d, rank_mix=%d, router_delta=%s, omega=%.4f (%s), ee_cos=%.4f\n",
                       path.c_str(),
                       (double) ggml_backend_buffer_get_size(buf) / (1024.0 * 1024.0),
                       ggml_backend_buffer_name(buf),
                       hot_reload ? "on" : "off",
                       loop_start, loop_end, core_len(), num_passes,
                       rank_entry, rank_mix,
                       router_delta ? "on" : "off",
                       loopcd_omega, loopcd_ref_first ? "first" : "prev", early_exit_cos);
        init_hard_ee(buft);
        return true;
    }

    // Zero-restart in-place GPU tensor reload when LLAMA_MINICPM5_LOOP_HOT_RELOAD=1
    // Preserves warm MoE expert caches and CUDA graph addresses during Jetson SPSA/MeZO training!
    void maybe_reload() const {
        if (!hot_reload || adapter_file.empty() || !buf) {
            return;
        }
        const int64_t mt = file_mtime_ns(adapter_file);
        if (mt == 0 || mt == last_mtime_ns) {
            return;
        }
        std::lock_guard<std::mutex> lk(reload_mtx);
        if (mt == last_mtime_ns) {
            return;
        }
        try {
            std::ifstream f(adapter_file, std::ios::binary);
            if (!f) return;
            char magic[8] = {};
            f.read(magic, 8);
            if (std::memcmp(magic, "MCPMLOOP", 8) != 0) return;
            uint32_t ver = 0, meta_len = 0;
            f.read(reinterpret_cast<char *>(&ver), 4);
            f.read(reinterpret_cast<char *>(&meta_len), 4);
            if (ver != 1 || meta_len == 0 || meta_len > (16u << 20)) return;
            std::string meta_str(meta_len, '\0');
            f.read(meta_str.data(), meta_len);
            const size_t pad = (64 - ((16 + meta_len) % 64)) % 64;
            if (pad > 0) f.seekg((std::streamoff) pad, std::ios::cur);
            const std::streampos p0 = f.tellg();
            f.seekg(0, std::ios::end);
            const size_t psize = (size_t) (f.tellg() - p0);
            f.seekg(p0, std::ios::beg);
            std::vector<uint8_t> payload(psize);
            if (psize > 0) f.read(reinterpret_cast<char *>(payload.data()), (std::streamsize) psize);

            const auto meta = nlohmann::json::parse(meta_str);
            const float new_omega = meta.at("config").value("loopcd_omega", loopcd_omega);
            std::unordered_map<std::string, std::pair<size_t, size_t>> dir;
            for (const auto & e : meta.at("tensors")) {
                dir[e.at("name").get<std::string>()] = { e.at("offset").get<size_t>(), e.at("nbytes").get<size_t>() };
            }
            const int64_t H = hidden_size;
            const int64_t C = core_len();
            auto up_raw = [&](ggml_tensor * t, const std::string & name) {
                if (!t || !dir.count(name)) return;
                auto [off, nb] = dir.at(name);
                if (nb == ggml_nbytes(t)) ggml_backend_tensor_set(t, payload.data() + off, 0, nb);
            };
            auto up_tr = [&](ggml_tensor * t, const std::string & name, int64_t pr, int64_t pc) {
                if (!t || !dir.count(name)) return;
                auto [off, nb] = dir.at(name);
                if (nb == (size_t) (pr * pc) * sizeof(float)) {
                    auto tr = transpose_2d(reinterpret_cast<const float *>(payload.data() + off), pr, pc);
                    ggml_backend_tensor_set(t, tr.data(), 0, tr.size() * sizeof(float));
                }
            };
            up_raw(ws_norm_s, "ws.norm_s");
            up_raw(ws_norm_a, "ws.norm_a");
            up_raw(ws_gs, "ws.gs");
            up_raw(ws_gm, "ws.gm");
            up_tr(ws_entry_a, "ws.entry_a", 2 * H, rank_entry);
            up_tr(ws_entry_b, "ws.entry_b", rank_entry, H);
            if (mix_a && mix_b && dir.count("mix.a") && dir.count("mix.b")) {
                up_raw(mix_norm, "mix.norm");
                up_raw(mix_dk, "mix.dk");
                up_raw(mix_g, "mix.g");
                const float * pa = reinterpret_cast<const float *>(payload.data() + dir.at("mix.a").first);
                const float * pb = reinterpret_cast<const float *>(payload.data() + dir.at("mix.b").first);
                std::vector<float> tr_a((size_t) (C * H * rank_mix)), tr_b((size_t) (C * rank_mix * H));
                for (int64_t j = 0; j < C; ++j) {
                    auto ta = transpose_2d(pa + j * H * rank_mix, H, rank_mix);
                    auto tb = transpose_2d(pb + j * rank_mix * H, rank_mix, H);
                    std::memcpy(tr_a.data() + j * H * rank_mix, ta.data(), ta.size() * sizeof(float));
                    std::memcpy(tr_b.data() + j * rank_mix * H, tb.data(), tb.size() * sizeof(float));
                }
                ggml_backend_tensor_set(mix_a, tr_a.data(), 0, tr_a.size() * sizeof(float));
                ggml_backend_tensor_set(mix_b, tr_b.data(), 0, tr_b.size() * sizeof(float));
            }
            up_raw(router_delta, "router.bias_delta");
            if (ws_omega) {
                ggml_backend_tensor_set(ws_omega, &new_omega, 0, sizeof(float));
            }
            const_cast<minicpm5_loop_runtime *>(this)->loopcd_omega = new_omega;
            const_cast<minicpm5_loop_runtime *>(this)->last_mtime_ns = mt;
        } catch (...) {
            // Ignore partial atomic write race; next call will pick it up
        }
    }

    // RMS along ne[0] for x of shape [H, n_tokens] -> returns [1, n_tokens]
    static ggml_tensor * row_rms(ggml_context * ctx0, ggml_tensor * x) {
        ggml_tensor * sq = ggml_sqr(ctx0, x);
        ggml_tensor * ms = ggml_mean(ctx0, sq);
        ms = ggml_clamp(ctx0, ms, 1e-12f, 1e30f);
        return ggml_sqrt(ctx0, ms);
    }

    // Cosine similarity per token between a and b ([H, n_tokens]) -> [1, n_tokens]
    static ggml_tensor * row_cosine(ggml_context * ctx0, ggml_tensor * a, ggml_tensor * b) {
        ggml_tensor * dot = ggml_sum_rows(ctx0, ggml_mul(ctx0, a, b));
        ggml_tensor * na  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, a)), 1e-12f, 1e30f));
        ggml_tensor * nb  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_sum_rows(ctx0, ggml_sqr(ctx0, b)), 1e-12f, 1e30f));
        return ggml_div(ctx0, dot, ggml_mul(ctx0, na, nb));
    }

    // WorkspaceEntry for pass p >= 1 (p_idx = p - 1)
    ggml_tensor * build_workspace_entry(
            ggml_context * ctx0,
            ggml_tensor * anchor,
            ggml_tensor * s_prev,
            ggml_tensor * h_pass0,
            int32_t p_idx,
            float rms_eps) const {
        ggml_tensor * ns = ggml_rms_norm(ctx0, s_prev, rms_eps);
        if (ws_norm_s) {
            ns = ggml_mul(ctx0, ns, ws_norm_s);
        }
        ggml_tensor * na = ggml_rms_norm(ctx0, anchor, rms_eps);
        if (ws_norm_a) {
            na = ggml_mul(ctx0, na, ws_norm_a);
        }

        // RMS-match ns to anchor so s_hat sits on the exact hidden-norm manifold of loop_start
        ggml_tensor * rms_a  = row_rms(ctx0, anchor);
        ggml_tensor * rms_ns = row_rms(ctx0, ns);
        ggml_tensor * s_hat  = ggml_mul(ctx0, ns, ggml_div(ctx0, rms_a, rms_ns));

        // diff = s_hat - anchor
        ggml_tensor * diff = ggml_sub(ctx0, s_hat, anchor);
        ggml_tensor * term_s = nullptr;
        if (ws_gs) {
            ggml_tensor * gs_p = ggml_view_1d(ctx0, ws_gs, hidden_size, (size_t) p_idx * ws_gs->nb[1]);
            term_s = ggml_mul(ctx0, diff, gs_p);
        } else {
            term_s = ggml_scale(ctx0, diff, scalar_gs);
        }

        ggml_tensor * total_delta = term_s;
        if (ws_entry_a && ws_entry_b && ws_gm) {
            ggml_tensor * cat   = ggml_concat(ctx0, ns, na, 0); // [2H, n_tokens]
            ggml_tensor * mid   = ggml_mul_mat(ctx0, ws_entry_a, cat); // [R, n_tokens]
            ggml_tensor * delta = ggml_mul_mat(ctx0, ws_entry_b, mid); // [H, n_tokens]
            ggml_tensor * gm_p  = ggml_view_1d(ctx0, ws_gm, hidden_size, (size_t) p_idx * ws_gm->nb[1]);
            total_delta = ggml_add(ctx0, total_delta, ggml_mul(ctx0, delta, gm_p));
        }

        // Adaptive cosine early-exit soft gate: if cos(anchor, h_pass0) >= early_exit_cos,
        // smoothly damp the workspace state update toward 0 so easy tokens stay unperturbed.
        if (early_exit_cos > 0.0f && h_pass0 != nullptr) {
            ggml_tensor * cos_sim = row_cosine(ctx0, anchor, h_pass0); // [1, n_tokens]
            // gate = sigmoid(20 * (early_exit_cos - cos_sim)) in (0, 1)
            ggml_tensor * ee_gate = ggml_sigmoid(ctx0, ggml_scale_bias(ctx0, cos_sim, -20.0f, 20.0f * early_exit_cos));
            total_delta = ggml_mul(ctx0, total_delta, ee_gate);
        }

        return ggml_add(ctx0, anchor, total_delta);
    }

    // Optional per-core-layer CrossPassMixer on pass >= 1
    ggml_tensor * build_cross_pass_mixer(
            ggml_context * ctx0,
            ggml_tensor * x,
            ggml_tensor * m_prev,
            int32_t p_idx,
            int32_t core_j,
            float rms_eps) const {
        if (!mix_a || !mix_b || !m_prev) {
            return x;
        }
        ggml_tensor * mn = ggml_view_1d(ctx0, mix_norm, hidden_size, (size_t) core_j * mix_norm->nb[1]);
        ggml_tensor * u  = ggml_mul(ctx0, ggml_rms_norm(ctx0, m_prev, rms_eps), mn);

        ggml_tensor * ma = ggml_view_2d(ctx0, mix_a, hidden_size, rank_mix, mix_a->nb[1], (size_t) core_j * mix_a->nb[2]);
        ggml_tensor * mb = ggml_view_2d(ctx0, mix_b, rank_mix, hidden_size, mix_b->nb[1], (size_t) core_j * mix_b->nb[2]);
        ggml_tensor * delta = ggml_mul_mat(ctx0, mb, ggml_mul_mat(ctx0, ma, u));

        const size_t off_jp = (size_t) p_idx * mix_dk->nb[2] + (size_t) core_j * mix_dk->nb[1];
        ggml_tensor * dk = ggml_view_1d(ctx0, mix_dk, hidden_size, off_jp);
        ggml_tensor * g  = ggml_view_1d(ctx0, mix_g,  hidden_size, off_jp);

        // x * (1 + dk) + g * delta = x + x * dk + g * delta
        ggml_tensor * out = ggml_add(ctx0, x, ggml_mul(ctx0, x, dk));
        return ggml_add(ctx0, out, ggml_mul(ctx0, delta, g));
    }

    // Optional pass-conditioned MoE router bias delta for core layer core_j on pass >= 1
    ggml_tensor * get_router_bias_delta(ggml_context * ctx0, int32_t p_idx, int32_t core_j) const {
        if (!router_delta || p_idx < 0) {
            return nullptr;
        }
        const size_t off = (size_t) p_idx * router_delta->nb[2] + (size_t) core_j * router_delta->nb[1];
        return ggml_view_1d(ctx0, router_delta, n_expert, off);
    }

    // LoopCD-Hidden core-exit extrapolation: h_ext = h_last + omega * (h_last - h_ref), RMS-matched to h_last
    ggml_tensor * build_loopcd_hidden(ggml_context * ctx0, ggml_tensor * h_last, ggml_tensor * h_ref) const {
        if (!h_ref) {
            return h_last;
        }
        if (!ws_omega && std::fabs(loopcd_omega) < 1e-6f) {
            return h_last;
        }
        ggml_tensor * diff  = ggml_sub(ctx0, h_last, h_ref);
        ggml_tensor * scaled = ws_omega ? ggml_mul(ctx0, diff, ws_omega) : ggml_scale(ctx0, diff, loopcd_omega);
        ggml_tensor * h_ext = ggml_add(ctx0, h_last, scaled);
        ggml_tensor * r_last = row_rms(ctx0, h_last);
        ggml_tensor * r_ext  = row_rms(ctx0, h_ext);
        return ggml_mul(ctx0, h_ext, ggml_div(ctx0, r_last, r_ext));
    }
};
