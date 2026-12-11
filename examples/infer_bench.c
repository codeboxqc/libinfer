/* ========================================================================== */
/* examples/infer_bench.c - Cross-Platform libinfer Benchmark Suite           */
/* Supports Windows, Linux, and macOS (x64 & ARM64)                           */
/* ========================================================================== */
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "infer.h"

static double monotonic_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static double process_cpu_ms(void) {
#if defined(_WIN32)
    FILETIME ct, et, kt, ut;
    if (GetProcessTimes(GetCurrentProcess(), &ct, &et, &kt, &ut)) {
        ULARGE_INTEGER k, u;
        k.LowPart = kt.dwLowDateTime; k.HighPart = kt.dwHighDateTime;
        u.LowPart = ut.dwLowDateTime; u.HighPart = ut.dwHighDateTime;
        return (double)(k.QuadPart + u.QuadPart) / 10000.0;
    }
    return 0.0;
#else
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        double u = (double)ru.ru_utime.tv_sec * 1000.0 + (double)ru.ru_utime.tv_usec * 1e-3;
        double s = (double)ru.ru_stime.tv_sec * 1000.0 + (double)ru.ru_stime.tv_usec * 1e-3;
        return u + s;
    }
    return 0.0;
#endif
}

static const char* kv_name(int32_t kv) {
    switch (kv) {
        case INFER_KV_TYPE_F16:  return "F16";
        case INFER_KV_TYPE_BF16: return "BF16";
        case INFER_KV_TYPE_Q8_0: return "Q8_0";
        case INFER_KV_TYPE_Q4_0: return "Q4_0";
        default:                 return "F16(def)";
    }
}

static void quiet_log(infer_log_level level, const char* text, void* ud) {
    (void)ud;
    if (level == INFER_LOG_ERROR) {
        fprintf(stderr, "[libinfer] %s", text ? text : "");
    }
}

typedef struct stream_sink {
    size_t pieces;
    size_t bytes;
} stream_sink;

static bool bench_stream_cb(const char* piece, size_t len, void* ud) {
    (void)piece;
    stream_sink* s = (stream_sink*)ud;
    if (s) {
        s->pieces++;
        s->bytes += len;
    }
    return true;
}

static const char* SHORT_PROMPT =
    "Explain in clear technical prose how GPU memory bandwidth limits autoregressive LLM token generation.";

static char g_long_prompt[16384];

static void build_long_prompt(void) {
    const char* para =
        "In modern transformer inference engines, the computation splits into two distinct regimes: "
        "prefill (prompt evaluation), which processes many tokens simultaneously through dense matrix "
        "multiplications and is typically compute-bound on tensor cores or SIMD units, and autoregressive "
        "decode (token generation), which processes one token at a time and reads the entire weight matrix "
        "and key-value cache from DRAM or VRAM per step, making it strictly memory-bandwidth-bound. "
        "Flash Attention reduces attention scratchpad memory from quadratic to linear in sequence length "
        "and fuses softmax with matrix multiplication inside fast on-chip SRAM. Quantizing the KV cache "
        "to Q8_0 or Q4_0 cuts KV VRAM usage and attention memory traffic by 2x to 4x with minimal perplexity impact. ";
    g_long_prompt[0] = '\0';
    for (int i = 0; i < 8; ++i) {
        strncat(g_long_prompt, para, sizeof(g_long_prompt) - strlen(g_long_prompt) - 1);
    }
    strncat(g_long_prompt, "\nSummarize the two regimes in three concise bullet points.",
            sizeof(g_long_prompt) - strlen(g_long_prompt) - 1);
}

static void print_hw_banner(void) {
    infer_hw_info hw;
    memset(&hw, 0, sizeof(hw));
    hw.struct_size = sizeof(hw);
    if (!infer_get_hardware_info(&hw)) {
        printf("Hardware detection unavailable.\n");
        return;
    }
    printf("=========================================================================\n");
    printf(" libinfer v%s Benchmark Suite\n", INFER_VERSION_STR);
    printf(" CPU:      %s (%u P-cores / %u phys / %u logical)\n",
           hw.cpu_name, hw.perf_cores, hw.physical_cores, hw.logical_threads);
    printf(" CPU ISA:  %s\n", hw.cpu_isa_str);
    printf(" RAM:      %.1f GiB avail / %.1f GiB total\n",
           (double)hw.ram_available_bytes / (1024.0 * 1024.0 * 1024.0),
           (double)hw.ram_total_bytes / (1024.0 * 1024.0 * 1024.0));
    printf(" GPU:      %s (Backend: %s, Count: %u)\n",
           hw.primary_gpu_name, hw.primary_backend, hw.gpu_count);
    if (hw.vram_total_bytes > 0) {
        printf(" VRAM:     %.0f MiB free / %.0f MiB total\n",
               (double)hw.vram_free_bytes / (1024.0 * 1024.0),
               (double)hw.vram_total_bytes / (1024.0 * 1024.0));
    }
    printf(" Backends: CUDA=%s Vulkan=%s Metal=%s OpenCL=%s mmap=%s mlock=%s\n",
           hw.has_cuda ? "ON" : "OFF",
           hw.has_vulkan ? "ON" : "OFF",
           hw.has_metal ? "ON" : "OFF",
           hw.has_opencl ? "ON" : "OFF",
           hw.supports_mmap ? "YES" : "NO",
           hw.supports_mlock ? "YES" : "NO");
    printf("=========================================================================\n");
}

static void print_gguf_plan(const char* model_path, infer_profile prof) {
    infer_model_params mp = infer_recommend_model_params(model_path, prof);
    infer_gguf_plan plan;
    memset(&plan, 0, sizeof(plan));
    plan.struct_size = sizeof(plan);
    if (!infer_inspect_gguf(model_path, &mp, &plan)) {
        printf("GGUF inspection failed for '%s': %s\n", model_path, plan.reason);
        return;
    }
    printf("GGUF Plan [arch=%s quant=%s layers=%u ctx_train=%u vocab=%u experts=%u]\n",
           plan.architecture, plan.quant_name, plan.n_layer, plan.n_ctx_train, plan.vocab_size, plan.n_expert);
    printf("  Weights: %.1f MiB total (embd=%.1f, out=%.1f, avg_layer=%.1f, moe_exps=%.1f)\n",
           (double)plan.total_weight_bytes / (1024.0 * 1024.0),
           (double)plan.token_embd_bytes / (1024.0 * 1024.0),
           (double)plan.output_weight_bytes / (1024.0 * 1024.0),
           (double)plan.avg_layer_bytes / (1024.0 * 1024.0),
           (double)plan.moe_expert_bytes / (1024.0 * 1024.0));
    printf("  Budget:  KV=%.1f MiB, compute=%.1f MiB, est_VRAM=%.1f MiB, est_RAM=%.1f MiB\n",
           (double)plan.est_kv_cache_bytes / (1024.0 * 1024.0),
           (double)plan.est_compute_bytes / (1024.0 * 1024.0),
           (double)plan.est_vram_required_bytes / (1024.0 * 1024.0),
           (double)plan.est_ram_required_bytes / (1024.0 * 1024.0));
    printf("  Rec:     ngl=%d ctx=%u kv=%s/%s FA=%s can_load=%s -> %s\n",
           plan.recommended_gpu_layers, plan.recommended_ctx,
           kv_name(plan.recommended_kv_type_k), kv_name(plan.recommended_kv_type_v),
           plan.recommended_flash_attn ? "ON" : "OFF",
           plan.can_load ? "YES" : "NO", plan.reason);
}

static void run_case(
    const char* model_path,
    const char* label,
    const infer_model_params* mp_in,
    bool use_long_prompt,
    int32_t max_tokens,
    int32_t runs
) {
    char err[512] = {0};
    infer_ctx* ctx = infer_init_ex(err, sizeof(err));
    if (!ctx) {
        printf("BENCH|%s|INIT_FAIL|err=%s\n", label, err);
        return;
    }

    if (!infer_load_model_ex(ctx, model_path, mp_in)) {
        infer_get_last_error(ctx, err, sizeof(err));
        printf("BENCH|%s|LOAD_FAIL|err=%s\n", label, err);
        infer_free(ctx);
        return;
    }

    infer_sampler_params sp = infer_sampler_default_params();
    sp.temperature = 0.0f;
    sp.seed        = 42;
    (void)infer_set_sampler(ctx, &sp);

    const char* sys    = "You are a concise technical assistant.";
    const char* prompt = use_long_prompt ? g_long_prompt : SHORT_PROMPT;

    /* Warmup */
    {
        (void)infer_memory_clear(ctx);
        infer_chat_msg msgs[2] = { { "system", sys }, { "user", prompt } };
        stream_sink sink = {0, 0};
        (void)infer_generate_chat_v2(ctx, msgs, 2, 16, bench_stream_cb, &sink);
    }

    double sum_pp_tps = 0.0, sum_tg_tps = 0.0, sum_ttft = 0.0, sum_tot = 0.0, sum_cpu_pct = 0.0;
    double tg_vals[32];
    int n_ok = 0;
    infer_perf_metrics last_pm;
    memset(&last_pm, 0, sizeof(last_pm));
    last_pm.struct_size = sizeof(last_pm);

    for (int r = 0; r < runs && r < 32; ++r) {
        (void)infer_memory_clear(ctx);
        infer_chat_msg msgs[2] = { { "system", sys }, { "user", prompt } };
        stream_sink sink = {0, 0};

        double cpu0 = process_cpu_ms();
        double wall0 = monotonic_ms();
        bool ok = infer_generate_chat_v2(ctx, msgs, 2, max_tokens, bench_stream_cb, &sink);
        double wall_dt = monotonic_ms() - wall0;
        double cpu_dt  = process_cpu_ms() - cpu0;

        if (!ok) {
            infer_get_last_error(ctx, err, sizeof(err));
            printf("BENCH|%s|GEN_FAIL|run=%d|err=%s\n", label, r, err);
            continue;
        }
        (void)infer_get_perf_metrics(ctx, &last_pm);
        sum_pp_tps  += last_pm.prompt_tps;
        sum_tg_tps  += last_pm.eval_tps;
        sum_ttft    += last_pm.ttft_ms;
        sum_tot     += last_pm.total_gen_ms;
        sum_cpu_pct += (wall_dt > 0.0) ? (cpu_dt * 100.0 / wall_dt) : 0.0;
        tg_vals[n_ok++] = last_pm.eval_tps;
    }

    /* Multi-turn Turn 2 KV prefix reuse timing */
    double t2_ttft = 0.0;
    uint32_t t2_prompt_toks = 0;
    {
        stream_sink sink2 = {0, 0};
        if (infer_generate_chat_turn_v2(ctx, "user", "Now state the key bottleneck in one sentence.", 32, bench_stream_cb, &sink2)) {
            infer_perf_metrics pm2;
            memset(&pm2, 0, sizeof(pm2));
            pm2.struct_size = sizeof(pm2);
            if (infer_get_perf_metrics(ctx, &pm2)) {
                t2_ttft = pm2.ttft_ms;
                t2_prompt_toks = pm2.prompt_tokens;
            }
        }
    }

    double mean_tg = n_ok ? (sum_tg_tps / n_ok) : 0.0;
    double var_tg = 0.0;
    for (int i = 0; i < n_ok; ++i) {
        double d = tg_vals[i] - mean_tg;
        var_tg += d * d;
    }
    double std_tg = (n_ok > 1) ? sqrt(var_tg / (n_ok - 1)) : 0.0;

    printf("BENCH|%s|be=%s|ngl=%d/%d|ctx=%u|b=%u/%u|th=%d/%d|fa=%d|kv=%s|load_ms=%.1f|ttft_ms=%.1f|pp_tps=%.2f|tg_tps=%.2f|tg_std=%.2f|tot_ms=%.1f|t2_ttft_ms=%.1f|t2_new_tok=%u|kv_mib=%.1f|rss_mib=%.1f|vram_mib=%.0f/%.0f|cpu_cores_pct=%.0f%%\n",
           label,
           last_pm.backend_name,
           last_pm.gpu_layers_offloaded, last_pm.total_layers + 1,
           last_pm.kv_tokens_capacity,
           last_pm.active_n_batch, last_pm.active_n_ubatch,
           last_pm.active_n_threads, last_pm.active_n_threads_batch,
           last_pm.flash_attn_active ? 1 : 0,
           kv_name(mp_in->kv_type_k),
           last_pm.model_load_ms,
           n_ok ? sum_ttft / n_ok : 0.0,
           n_ok ? sum_pp_tps / n_ok : 0.0,
           mean_tg, std_tg,
           n_ok ? sum_tot / n_ok : 0.0,
           t2_ttft, t2_prompt_toks,
           (double)last_pm.kv_cache_bytes_est / (1024.0 * 1024.0),
           (double)last_pm.process_rss_bytes / (1024.0 * 1024.0),
           (double)last_pm.vram_used_bytes / (1024.0 * 1024.0),
           (double)last_pm.vram_total_bytes / (1024.0 * 1024.0),
           n_ok ? sum_cpu_pct / n_ok : 0.0);
    fflush(stdout);

    infer_free(ctx);
}

static void print_usage(const char* prog) {
    printf(
        "Usage: %s -m <model.gguf> [options]\n"
        "Options:\n"
        "  -m, --model <path>        GGUF model path (required)\n"
        "  --sweep                   Run full multi-config benchmark sweep\n"
        "  --profile <speed|balanced|maxsize>  Use hardware recommendation profile\n"
        "  -ngl <N>                  GPU layers (-1=auto, 0=CPU)\n"
        "  -c, --ctx <N>             Context size (0=auto)\n"
        "  -b, --batch <N>           Logical n_batch (0=auto)\n"
        "  -ub, --ubatch <N>         Physical n_ubatch (0=auto)\n"
        "  -t, --threads <N>         Decode threads (0=auto)\n"
        "  -tb, --threads-batch <N>  Prefill threads (0=auto)\n"
        "  --kv <f16|q8|q4>          KV cache type\n"
        "  --fa <auto|on|off>        Flash Attention mode\n"
        "  --long                    Use ~1250-token long prompt\n"
        "  -n, --max-tokens <N>      Tokens to generate per run (default: 64)\n"
        "  --runs <N>                Measured runs after warmup (default: 3)\n",
        prog
    );
}

int main(int argc, char** argv) {
    const char* model_path = NULL;
    bool sweep             = false;
    bool use_long          = false;
    bool use_profile       = false;
    infer_profile prof     = INFER_PROFILE_DEFAULT;
    int32_t max_tokens     = 64;
    int32_t runs           = 3;

    infer_model_params mp  = infer_model_default_params();
    mp.allow_ctx_reduction = true;

    for (int i = 1; i < argc; ++i) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--sweep") == 0) {
            sweep = true;
        } else if (strcmp(argv[i], "--long") == 0) {
            use_long = true;
        } else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            const char* p = argv[++i];
            use_profile = true;
            if (strcmp(p, "speed") == 0 || strcmp(p, "max_speed") == 0) prof = INFER_PROFILE_MAX_SPEED;
            else if (strcmp(p, "balanced") == 0) prof = INFER_PROFILE_BALANCED;
            else if (strcmp(p, "maxsize") == 0 || strcmp(p, "max_size") == 0) prof = INFER_PROFILE_MAX_MODEL_SIZE;
            else prof = INFER_PROFILE_DEFAULT;
        } else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            mp.n_gpu_layers = (int32_t)strtol(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx") == 0) && i + 1 < argc) {
            mp.requested_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--batch") == 0) && i + 1 < argc) {
            mp.n_batch = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-ub") == 0 || strcmp(argv[i], "--ubatch") == 0) && i + 1 < argc) {
            mp.n_ubatch = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            mp.n_threads = (int32_t)strtol(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-tb") == 0 || strcmp(argv[i], "--threads-batch") == 0) && i + 1 < argc) {
            mp.n_threads_batch = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--kv") == 0 && i + 1 < argc) {
            const char* k = argv[++i];
            if (strcmp(k, "q8") == 0)      { mp.kv_type_k = INFER_KV_TYPE_Q8_0; mp.kv_type_v = INFER_KV_TYPE_Q8_0; }
            else if (strcmp(k, "q4") == 0) { mp.kv_type_k = INFER_KV_TYPE_Q4_0; mp.kv_type_v = INFER_KV_TYPE_Q4_0; }
            else                           { mp.kv_type_k = INFER_KV_TYPE_F16;  mp.kv_type_v = INFER_KV_TYPE_F16;  }
        } else if (strcmp(argv[i], "--fa") == 0 && i + 1 < argc) {
            const char* f = argv[++i];
            if (strcmp(f, "on") == 0)       mp.flash_attn_mode = INFER_FLASH_ATTN_ENABLED;
            else if (strcmp(f, "off") == 0) mp.flash_attn_mode = INFER_FLASH_ATTN_DISABLED;
            else                            mp.flash_attn_mode = INFER_FLASH_ATTN_AUTO;
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--max-tokens") == 0) && i + 1 < argc) {
            max_tokens = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (!model_path && argv[i][0] != '-') {
            model_path = argv[i];
        }
    }

    if (!model_path) {
        print_usage(argv[0]);
        return 1;
    }

    build_long_prompt();
    infer_set_log_callback(quiet_log, NULL);
    print_hw_banner();

    if (!sweep) {
        if (use_profile) {
            mp = infer_recommend_model_params(model_path, prof);
            print_gguf_plan(model_path, prof);
        } else {
            print_gguf_plan(model_path, INFER_PROFILE_DEFAULT);
        }
        run_case(model_path, use_long ? "single_long" : "single_short", &mp, use_long, max_tokens, runs);
        return 0;
    }

    print_gguf_plan(model_path, INFER_PROFILE_MAX_SPEED);
    print_gguf_plan(model_path, INFER_PROFILE_BALANCED);
    print_gguf_plan(model_path, INFER_PROFILE_MAX_MODEL_SIZE);
    printf("\n--- Running Benchmark Sweep (runs=%d + warmup) ---\n", runs);

    /* 1. Default auto (short & long) */
    {
        infer_model_params p = infer_model_default_params();
        p.allow_ctx_reduction = true;
        run_case(model_path, "opt_auto_short", &p, false, max_tokens, runs);
        run_case(model_path, "opt_auto_long",  &p, true,  max_tokens, runs);
    }

    /* 2. Profile recommendations */
    {
        infer_model_params ps = infer_recommend_model_params(model_path, INFER_PROFILE_MAX_SPEED);
        run_case(model_path, "opt_prof_speed_long", &ps, true, max_tokens, runs);

        infer_model_params pb = infer_recommend_model_params(model_path, INFER_PROFILE_BALANCED);
        run_case(model_path, "opt_prof_bal_long", &pb, true, max_tokens, runs);

        infer_model_params pm = infer_recommend_model_params(model_path, INFER_PROFILE_MAX_MODEL_SIZE);
        run_case(model_path, "opt_prof_maxsize_long", &pm, true, max_tokens, runs);
    }

    /* 3. GPU ctx=4096 KV & Batch sweep (F16 FA=ON vs Q8 FA=ON vs Q4 FA=ON, batch 512 vs 2048) */
    {
        infer_model_params p = infer_model_default_params();
        p.requested_ctx = 4096;
        p.allow_ctx_reduction = true;
        p.n_batch = 512; p.n_ubatch = 512;
        p.flash_attn_mode = INFER_FLASH_ATTN_DISABLED;
        p.kv_type_k = INFER_KV_TYPE_F16; p.kv_type_v = INFER_KV_TYPE_F16;
        run_case(model_path, "opt_4k_f16_faOFF_b512", &p, true, max_tokens, runs);

        p.n_batch = 2048; p.n_ubatch = 512;
        p.flash_attn_mode = INFER_FLASH_ATTN_AUTO;
        run_case(model_path, "opt_4k_f16_faAUTO_b2048", &p, true, max_tokens, runs);

        p.n_batch = 2048; p.n_ubatch = 1024;
        run_case(model_path, "opt_4k_f16_faAUTO_ub1024", &p, true, max_tokens, runs);

        p.n_ubatch = 512;
        p.kv_type_k = INFER_KV_TYPE_Q8_0; p.kv_type_v = INFER_KV_TYPE_Q8_0;
        run_case(model_path, "opt_4k_q8_faAUTO_b2048", &p, true, max_tokens, runs);

        p.kv_type_k = INFER_KV_TYPE_Q4_0; p.kv_type_v = INFER_KV_TYPE_Q4_0;
        run_case(model_path, "opt_4k_q4_faAUTO_b2048", &p, true, max_tokens, runs);
    }

    /* 4. Large context capacity test (16K with Q8_0 KV + FA on 6 GB GPU!) */
    {
        infer_model_params p = infer_model_default_params();
        p.requested_ctx = 16384;
        p.allow_ctx_reduction = true;
        p.kv_type_k = INFER_KV_TYPE_Q8_0;
        p.kv_type_v = INFER_KV_TYPE_Q8_0;
        p.flash_attn_mode = INFER_FLASH_ATTN_AUTO;
        run_case(model_path, "opt_16k_q8_faAUTO", &p, true, max_tokens, runs);
    }

    /* 5. Hybrid GPU/CPU offload sweep */
    {
        infer_model_params p = infer_model_default_params();
        p.requested_ctx = 2048;
        p.allow_ctx_reduction = true;
        p.n_gpu_layers = 20;
        run_case(model_path, "opt_hyb_20_2k", &p, false, max_tokens, runs);
    }

    /* 6. CPU-only thread sweep */
    {
        int32_t t_counts[] = { 4, 6, 12 };
        for (size_t i = 0; i < sizeof(t_counts) / sizeof(t_counts[0]); ++i) {
            infer_model_params p = infer_model_default_params();
            p.requested_ctx = 2048;
            p.allow_ctx_reduction = true;
            p.n_gpu_layers = 0;
            p.n_threads = t_counts[i];
            p.n_threads_batch = t_counts[i];
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "opt_cpu_%dt_2k", t_counts[i]);
            run_case(model_path, lbl, &p, false, 48, runs);
        }
    }

    return 0;
}
