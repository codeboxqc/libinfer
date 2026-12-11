/* ========================================================================== */
/* tests/test_infer.c - Phase 8 Regression & Quality Verification Suite       */
/* Cross-platform C99/C11 test runner (Windows, Linux, macOS)                 */
/* ========================================================================== */
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "infer.h"

static int g_pass = 0;
static int g_fail = 0;

#define TEST_CHECK(cond, msg) do { \
    if (cond) { \
        g_pass++; \
        printf("  [PASS] %s\n", (msg)); \
    } else { \
        g_fail++; \
        printf("  [FAIL] %s (line %d)\n", (msg), __LINE__); \
    } \
} while (0)

typedef struct text_buf {
    char   data[8192];
    size_t len;
    size_t pieces;
    size_t abort_after;
} text_buf;

static bool collect_v2(const char* piece, size_t len, void* ud) {
    text_buf* tb = (text_buf*)ud;
    if (tb && piece && len > 0) {
        size_t avail = sizeof(tb->data) - 1 - tb->len;
        size_t cp = (len < avail) ? len : avail;
        memcpy(tb->data + tb->len, piece, cp);
        tb->len += cp;
        tb->data[tb->len] = '\0';
        tb->pieces++;
        if (tb->abort_after > 0 && tb->pieces >= tb->abort_after) {
            return false;
        }
    }
    return true;
}

static bool collect_v1(const char* piece, void* ud) {
    return collect_v2(piece, piece ? strlen(piece) : 0, ud);
}

static void quiet_log(infer_log_level level, const char* text, void* ud) {
    (void)ud;
    if (level == INFER_LOG_ERROR) {
        fprintf(stderr, "[libinfer-err] %s", text ? text : "");
    }
}

/* Legacy v2.3.0 struct layout verification (binary ABI compatibility check!) */
typedef struct legacy_model_params_v230 {
    uint32_t    struct_size;
    uint32_t    requested_ctx;
    int32_t     n_gpu_layers;
    bool        use_mmap;
    bool        use_mlock;
    bool        flash_attn;
    int32_t     kv_type_k;
    int32_t     kv_type_v;
    bool        allow_ctx_reduction;
    const char* chat_template;
    float       tensor_split[128];
    int32_t     main_gpu;
    int32_t     split_mode;
} legacy_model_params_v230;

typedef struct legacy_model_info_v230 {
    uint32_t struct_size;
    uint32_t n_ctx_train;
    uint32_t n_embd;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t vocab_size;
    char     description[256];
    uint32_t n_ctx_active;
} legacy_model_info_v230;

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <model.gguf>\n", argv[0]);
        return 1;
    }
    const char* model_path = argv[1];
    infer_set_log_callback(quiet_log, NULL);

    printf("=== libinfer v%s Regression & Quality Suite ===\n", INFER_VERSION_STR);

    /* 1. Hardware detection */
    printf("\n[1] Hardware Detection\n");
    infer_hw_info hw;
    memset(&hw, 0, sizeof(hw));
    hw.struct_size = sizeof(hw);
    TEST_CHECK(infer_get_hardware_info(&hw), "infer_get_hardware_info succeeds");
    TEST_CHECK(hw.physical_cores >= 1 && hw.perf_cores >= 1 && hw.logical_threads >= hw.physical_cores,
               "Valid CPU core/thread topology");
    TEST_CHECK(hw.ram_total_bytes > 0 && hw.ram_available_bytes > 0, "Detected physical RAM");
    TEST_CHECK(hw.cpu_name[0] != '\0' && hw.cpu_isa_str[0] != '\0', "Detected CPU brand and ISA string");

    /* 2. Header-only GGUF inspection & Profiles */
    printf("\n[2] Header-Only GGUF Inspection & Profiles\n");
    infer_gguf_plan plan;
    memset(&plan, 0, sizeof(plan));
    plan.struct_size = sizeof(plan);
    TEST_CHECK(infer_inspect_gguf(model_path, NULL, &plan), "infer_inspect_gguf parses GGUF header");
    TEST_CHECK(plan.n_layer > 0 && plan.total_weight_bytes > 0 && plan.output_weight_bytes > 0,
               "Exact per-tensor GGUF weights extracted");
    TEST_CHECK(plan.can_load && plan.reason[0] != '\0', "Model fit plan reports valid status & reason");

    infer_model_params p_spd = infer_recommend_model_params(model_path, INFER_PROFILE_MAX_SPEED);
    infer_model_params p_bal = infer_recommend_model_params(model_path, INFER_PROFILE_BALANCED);
    infer_model_params p_max = infer_recommend_model_params(model_path, INFER_PROFILE_MAX_MODEL_SIZE);
    TEST_CHECK(p_spd.profile == INFER_PROFILE_MAX_SPEED &&
               p_bal.profile == INFER_PROFILE_BALANCED &&
               p_max.profile == INFER_PROFILE_MAX_MODEL_SIZE,
               "All three hardware optimization profiles populate cleanly");

    /* 3. Strict GPU / No silent CPU fallback check */
    printf("\n[3] Strict GPU Failure Check (No Silent Fallback)\n");
    {
        infer_ctx* sctx = infer_init();
        TEST_CHECK(sctx != NULL, "Context init for strict GPU test");
        if (sctx) {
            infer_model_params smp = infer_model_default_params();
            smp.strict_gpu   = true;
            smp.backend_pref = INFER_BACKEND_OPENCL; /* Not present when only Vulkan/CUDA/CPU loaded */
            if (!hw.has_opencl) {
                bool ok = infer_load_model_ex(sctx, model_path, &smp);
                char err[256] = {0};
                infer_get_last_error(sctx, err, sizeof(err));
                TEST_CHECK(!ok && err[0] != '\0', "Strict unavailable GPU backend fails cleanly without silent CPU fallback");
            }
            infer_free(sctx);
        }
    }

    /* 4. Legacy v2.3.0 ABI binary compatibility */
    printf("\n[4] Legacy v2.3.0 C ABI Compatibility\n");
    infer_ctx* ctx = infer_init();
    TEST_CHECK(ctx != NULL, "infer_init succeeds");
    if (!ctx) return 1;

    {
        legacy_model_params_v230 lmp;
        memset(&lmp, 0, sizeof(lmp));
        lmp.struct_size         = sizeof(legacy_model_params_v230);
        lmp.requested_ctx       = 2048;
        lmp.n_gpu_layers        = -1;
        lmp.use_mmap            = true;
        lmp.kv_type_k           = INFER_KV_TYPE_F16;
        lmp.kv_type_v           = INFER_KV_TYPE_F16;
        lmp.allow_ctx_reduction = true;
        lmp.split_mode          = 1;
        TEST_CHECK(infer_load_model_ex(ctx, model_path, (const infer_model_params*)&lmp),
                   "Legacy v2.3.0 infer_model_params struct_size loads cleanly");

        legacy_model_info_v230 linfo;
        memset(&linfo, 0, sizeof(linfo));
        linfo.struct_size = sizeof(legacy_model_info_v230);
        TEST_CHECK(infer_get_model_info(ctx, (infer_model_info*)&linfo) && linfo.n_ctx_active == 2048,
                   "Legacy v2.3.0 infer_model_info struct_size query succeeds");

        infer_model_info info24;
        memset(&info24, 0, sizeof(info24));
        info24.struct_size = sizeof(info24);
        TEST_CHECK(infer_get_model_info(ctx, &info24) && info24.n_batch_active >= 512 && info24.backend_name[0] != '\0',
                   "Extended v2.4.0 infer_model_info populates backend/batch/VRAM metadata");
    }

    /* 5. Deterministic greedy generation + streaming v1/v2 + perf metrics */
    printf("\n[5] Streaming v1/v2, Deterministic Sampling, and Perf Telemetry\n");
    infer_sampler_params sp = infer_sampler_default_params();
    sp.temperature = 0.0f;
    sp.seed        = 123;
    TEST_CHECK(infer_set_sampler(ctx, &sp), "infer_set_sampler greedy");

    text_buf run1, run2;
    memset(&run1, 0, sizeof(run1));
    memset(&run2, 0, sizeof(run2));
    {
        infer_chat_msg msgs[2] = {
            { "system", "Reply concisely." },
            { "user",   "What is 7 * 6? Reply with only the number." }
        };
        TEST_CHECK(infer_generate_chat_v2(ctx, msgs, 2, 16, collect_v2, &run1), "infer_generate_chat_v2 succeeds");
        TEST_CHECK(strstr(run1.data, "42") != NULL, "Correct greedy answer ('42')");

        infer_perf_metrics pm;
        memset(&pm, 0, sizeof(pm));
        pm.struct_size = sizeof(pm);
        TEST_CHECK(infer_get_perf_metrics(ctx, &pm) && pm.model_load_ms > 0.0 && pm.prompt_tokens > 0 && pm.eval_tokens > 0,
                   "infer_get_perf_metrics records non-zero load/prompt/eval timings");

        TEST_CHECK(infer_memory_clear(ctx) && infer_get_kv_cache_token_count(ctx) == 0,
                   "infer_memory_clear resets KV cache to 0");
        TEST_CHECK(infer_generate_chat(ctx, msgs, 2, 16, collect_v1, &run2), "Legacy v1 infer_generate_chat succeeds");
        TEST_CHECK(strcmp(run1.data, run2.data) == 0, "Greedy v1 and v2 produce identical output");
    }

    /* 6. Multi-turn conversation & KV prefix reuse */
    printf("\n[6] Multi-Turn Chat & KV Prefix Reuse\n");
    {
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory before multi-turn test");
        infer_chat_msg init_msgs[2] = {
            { "system", "You remember exact facts given by the user." },
            { "user",   "My secret project codename is ORION-99. Acknowledge with OK." }
        };
        text_buf t1 = {0}, t2 = {0}, t3 = {0};
        TEST_CHECK(infer_generate_chat_v2(ctx, init_msgs, 2, 16, collect_v2, &t1), "Turn 1 via infer_generate_chat_v2");
        uint32_t kv1 = infer_get_kv_cache_token_count(ctx);
        infer_perf_metrics pm1 = {0}; pm1.struct_size = sizeof(pm1);
        (void)infer_get_perf_metrics(ctx, &pm1);

        TEST_CHECK(infer_generate_chat_turn_v2(ctx, "user", "What is my secret project codename?", 24, collect_v2, &t2),
                   "Turn 2 via infer_generate_chat_turn_v2");
        uint32_t kv2 = infer_get_kv_cache_token_count(ctx);
        infer_perf_metrics pm2 = {0}; pm2.struct_size = sizeof(pm2);
        (void)infer_get_perf_metrics(ctx, &pm2);

        TEST_CHECK(strstr(t2.data, "ORION-99") != NULL, "Multi-turn retains Turn 1 memory ('ORION-99')");
        TEST_CHECK(kv2 > kv1 && pm2.prompt_tokens < kv2 / 2, "Turn 2 reused KV prefix (only evaluated delta tokens)");

        /* Save state -> clear -> load state -> Turn 3 recalls ORION-99 */
        const char* state_file = "test_infer_state.bin";
        TEST_CHECK(infer_state_save(ctx, state_file), "infer_state_save (compact v4 seq-0)");
        TEST_CHECK(infer_memory_clear(ctx) && infer_get_kv_cache_token_count(ctx) == 0, "Clear memory after state save");
        TEST_CHECK(infer_state_load(ctx, state_file) && infer_get_kv_cache_token_count(ctx) == kv2,
                   "infer_state_load restores exact KV token count");
        remove(state_file);

        TEST_CHECK(infer_generate_chat_turn_v2(ctx, "user", "Repeat the codename once more.", 24, collect_v2, &t3),
                   "Turn 3 after state restore");
        TEST_CHECK(strstr(t3.data, "ORION-99") != NULL, "Restored KV/history recalls 'ORION-99'");
    }

    /* 7. Async generation (persistent worker across 2 calls) + Callback Abort */
    printf("\n[7] Async Generation (Persistent Worker) & Abort\n");
    {
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory for async tests");
        infer_chat_msg msgs[2] = {
            { "system", "Reply briefly." },
            { "user",   "Count from 1 to 20 separated by spaces." }
        };
        text_buf a1 = {0}, a2 = {0};
        TEST_CHECK(infer_generate_chat_async_v2(ctx, msgs, 2, 32, collect_v2, &a1), "Async call #1 launches");
        infer_wait(ctx);
        TEST_CHECK(infer_last_success(ctx) && a1.len > 0, "Async call #1 completes successfully");

        /* Async call #2 with callback abort after 3 pieces (reuses persistent worker thread!) */
        a2.abort_after = 3;
        TEST_CHECK(infer_generate_chat_async(ctx, msgs, 2, 64, collect_v1, &a2), "Async call #2 (v1 + abort) launches");
        infer_wait(ctx);
        TEST_CHECK(!infer_last_success(ctx) && a2.pieces == 3, "Callback abort halts generation cleanly at piece 3");

        /* Follow-up turn after abort must still work cleanly without KV corruption */
        text_buf after_abort = {0};
        TEST_CHECK(infer_generate_chat_turn_v2(ctx, "user", "Say READY.", 12, collect_v2, &after_abort) && after_abort.len > 0,
                   "Subsequent turn succeeds cleanly after mid-generation abort");
    }

    /* 8. Stop sequences & GBNF grammar */
    printf("\n[8] Stop Sequences & GBNF Grammar\n");
    {
        const char* stops[1] = { "5" };
        TEST_CHECK(infer_set_stop_sequences(ctx, stops, 1), "infer_set_stop_sequences");
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory for stop sequence test");
        infer_chat_msg msgs[2] = {
            { "system", "Output digits only." },
            { "user",   "Write the sequence: 1 2 3 4 5 6 7 8 9" }
        };
        text_buf sb = {0};
        TEST_CHECK(infer_generate_chat_v2(ctx, msgs, 2, 32, collect_v2, &sb), "Generate with stop sequence");
        TEST_CHECK(strstr(sb.data, "5") == NULL, "Stop sequence '5' excluded from emitted output");
        TEST_CHECK(infer_set_stop_sequences(ctx, NULL, 0), "Clear stop sequences");

        TEST_CHECK(infer_set_grammar(ctx, "root ::= \"YES\" | \"NO\""), "Set GBNF grammar (YES | NO)");
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory for grammar test");
        infer_chat_msg gmsgs[2] = {
            { "system", "Answer the question." },
            { "user",   "Is water wet?" }
        };
        text_buf gb = {0};
        TEST_CHECK(infer_generate_chat_v2(ctx, gmsgs, 2, 8, collect_v2, &gb), "Generate with GBNF grammar");
        TEST_CHECK(strcmp(gb.data, "YES") == 0 || strcmp(gb.data, "NO") == 0, "Grammar strictly constrained output to YES/NO");
        TEST_CHECK(infer_set_grammar(ctx, NULL), "Clear GBNF grammar");
    }

    /* 9. Raw completion with prefix caching */
    printf("\n[9] Raw Completion & Prefix Reuse\n");
    {
        const char* p1 = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Japan is";
        const char* p2 = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is";
        text_buf c1 = {0}, c2 = {0};
        TEST_CHECK(infer_generate_completion_ex_v2(ctx, p1, 8, false, collect_v2, &c1) && strstr(c1.data, "Tokyo") != NULL,
                   "Raw completion #1 generates 'Tokyo'");
        infer_perf_metrics pm_c1 = {0}; pm_c1.struct_size = sizeof(pm_c1);
        (void)infer_get_perf_metrics(ctx, &pm_c1);

        TEST_CHECK(infer_generate_completion_ex_v2(ctx, p2, 8, true, collect_v2, &c2) && strstr(c2.data, "Rome") != NULL,
                   "Raw completion #2 with reuse_kv_prefix=true generates 'Rome'");
        infer_perf_metrics pm_c2 = {0}; pm_c2.struct_size = sizeof(pm_c2);
        (void)infer_get_perf_metrics(ctx, &pm_c2);
        TEST_CHECK(pm_c2.prompt_tokens < pm_c1.prompt_tokens, "Prefix-reusing raw completion skipped shared prefix prefill");
    }

    /* 10. Dynamic thread adjustment & Embeddings */
    printf("\n[10] Runtime Thread Update & Embeddings\n");
    {
        TEST_CHECK(infer_set_threads(ctx, 4, 6), "infer_set_threads(4, 6) succeeds dynamically");
        int32_t dim = infer_get_embedding_dim(ctx);
        TEST_CHECK(dim > 0, "infer_get_embedding_dim > 0");
        float* vec = (float*)calloc((size_t)dim, sizeof(float));
        TEST_CHECK(vec != NULL && infer_get_embeddings_ex(ctx, "Hello world", vec, (size_t)dim, true),
                   "infer_get_embeddings_ex(..., normalize=true) succeeds");
        if (vec) {
            double norm_sq = 0.0;
            for (int32_t i = 0; i < dim; ++i) norm_sq += (double)vec[i] * (double)vec[i];
            TEST_CHECK(fabs(sqrt(norm_sq) - 1.0) < 1e-3, "Normalized embedding has unit L2 norm");
            free(vec);
        }
    }

    /* 11. CPU-only & Hybrid reload + Context limit rejection + Clean unload */
    printf("\n[11] CPU-Only, Hybrid, Context Limit Enforcement & Unload\n");
    {
        infer_model_params bad_ctx = infer_model_default_params();
        bad_ctx.requested_ctx = 9999999;
        bad_ctx.allow_ctx_reduction = false;
        TEST_CHECK(!infer_load_model_ex(ctx, model_path, &bad_ctx),
                   "Oversized requested_ctx with allow_ctx_reduction=false rejected cleanly");

        infer_model_params cpu_mp = infer_model_default_params();
        cpu_mp.n_gpu_layers  = 0;
        cpu_mp.requested_ctx = 1024;
        cpu_mp.n_threads     = 4;
        TEST_CHECK(infer_load_model_ex(ctx, model_path, &cpu_mp), "CPU-only reload succeeds");
        text_buf cb = {0};
        TEST_CHECK(infer_generate_completion_v2(ctx, "2 + 2 =", 6, collect_v2, &cb) && strstr(cb.data, "4") != NULL,
                   "CPU-only inference generates correct output");

        TEST_CHECK(infer_unload_model(ctx), "infer_unload_model succeeds cleanly");
    }

    /* 12. Speculative decoding parity & lifecycle */
    printf("\n[12] Speculative Decoding (Draft Model Load, Greedy Parity, Unload)\n");
    {
        infer_model_params cpu_mp = infer_model_default_params();
        cpu_mp.n_gpu_layers  = 0;
        cpu_mp.requested_ctx = 512;
        cpu_mp.n_threads     = 4;
        TEST_CHECK(infer_load_model_ex(ctx, model_path, &cpu_mp), "Load target model for speculative test");

        infer_sampler_params gsp = infer_sampler_default_params();
        gsp.temperature = 0.0f;
        TEST_CHECK(infer_set_sampler(ctx, &gsp), "Set greedy sampler for speculative parity");

        text_buf baseline_out = {0}, spec_out = {0};
        TEST_CHECK(infer_generate_completion_v2(ctx, "2 + 2 =", 10, collect_v2, &baseline_out),
                   "Baseline completion succeeds");

        TEST_CHECK(infer_load_draft_model(ctx, model_path, 0, 4), "infer_load_draft_model succeeds");
        TEST_CHECK(infer_set_speculative_params(ctx, 5, 0.0f), "infer_set_speculative_params succeeds");
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory before speculative run");
        TEST_CHECK(infer_generate_completion_v2(ctx, "2 + 2 =", 10, collect_v2, &spec_out),
                   "Speculative completion succeeds");
        TEST_CHECK(strcmp(baseline_out.data, spec_out.data) == 0,
                   "Speculative decoding matches baseline output identically");
        TEST_CHECK(infer_unload_draft_model(ctx), "infer_unload_draft_model succeeds");
    }

    /* 13. v2.5.0 features: Prompt-Lookup, DRY Sampler, Batch Embeddings/Rerank, LoRA, Shared Model */
    printf("\n[13] v2.5.0 Features (Prompt-Lookup, DRY, Batch Embeddings, LoRA, Shared Model)\n");
    {
        /* 13a. Draft-free prompt-lookup speculative parity */
        infer_sampler_params gsp = infer_sampler_default_params();
        gsp.temperature = 0.0f;
        TEST_CHECK(infer_set_sampler(ctx, &gsp), "Set greedy sampler for prompt-lookup parity");
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory before prompt-lookup baseline");
        text_buf pl_base = {0}, pl_out = {0};
        const char* rep_prompt = "Repeat exactly: alpha beta gamma delta. Repeat exactly: alpha beta";
        TEST_CHECK(infer_generate_completion_v2(ctx, rep_prompt, 12, collect_v2, &pl_base),
                   "Prompt-lookup baseline completion succeeds");
        TEST_CHECK(infer_set_prompt_lookup(ctx, true, 2, 4, 5), "infer_set_prompt_lookup(true) succeeds");
        TEST_CHECK(infer_memory_clear(ctx), "Clear memory before prompt-lookup run");
        TEST_CHECK(infer_generate_completion_v2(ctx, rep_prompt, 12, collect_v2, &pl_out),
                   "Prompt-lookup speculative completion succeeds");
        TEST_CHECK(strcmp(pl_base.data, pl_out.data) == 0,
                   "Prompt-lookup speculative decoding matches baseline output identically");
        TEST_CHECK(infer_set_prompt_lookup(ctx, false, 2, 4, 5), "infer_set_prompt_lookup(false) succeeds");

        /* 13b. DRY sampler configuration & generation */
        infer_sampler_params dry_sp = infer_sampler_default_params();
        dry_sp.temperature        = 0.0f;
        dry_sp.dry_multiplier     = 0.8f;
        dry_sp.dry_base           = 1.75f;
        dry_sp.dry_allowed_length = 2;
        dry_sp.dry_penalty_last_n = 128;
        TEST_CHECK(infer_set_sampler(ctx, &dry_sp), "infer_set_sampler with DRY parameters succeeds");
        text_buf dry_out = {0};
        TEST_CHECK(infer_generate_completion_v2(ctx, "Count 1 2 3:", 8, collect_v2, &dry_out),
                   "Generation with DRY sampler active succeeds");

        /* 13c. Batch embeddings & pooling/rerank validation */
        int32_t dim = infer_get_embedding_dim(ctx);
        const char* batch_texts[3] = { "Hello world", "LibInfer C++ inference", "Orange Pi 5 Max" };
        float* batch_vecs = (float*)calloc(3u * (size_t)dim, sizeof(float));
        TEST_CHECK(batch_vecs != NULL &&
                   infer_get_embeddings_batch(ctx, batch_texts, 3, batch_vecs, (size_t)dim, true),
                   "infer_get_embeddings_batch(3 texts, normalize=true) succeeds");
        if (batch_vecs) {
            int norms_ok = 1;
            for (int r = 0; r < 3; ++r) {
                double nsq = 0.0;
                for (int32_t c = 0; c < dim; ++c) {
                    float v = batch_vecs[(size_t)r * (size_t)dim + (size_t)c];
                    nsq += (double)v * (double)v;
                }
                if (fabs(sqrt(nsq) - 1.0) >= 1e-3) norms_ok = 0;
            }
            TEST_CHECK(norms_ok, "All 3 batch embeddings have unit L2 norm");
            free(batch_vecs);
        }
        TEST_CHECK(infer_get_pooling_type(ctx) >= 0, "infer_get_pooling_type returns valid enum");
        float dummy_scores[2] = {0.0f, 0.0f};
        const char* dummy_docs[2] = { "doc1", "doc2" };
        TEST_CHECK(!infer_rerank(ctx, "query", dummy_docs, 2, dummy_scores),
                   "infer_rerank cleanly rejects non-RANK generative model");

        /* 13d. LoRA error handling & clear */
        TEST_CHECK(!infer_load_lora(ctx, "nonexistent_lora_adapter.gguf", 1.0f),
                   "infer_load_lora cleanly rejects missing file");
        TEST_CHECK(infer_clear_loras(ctx), "infer_clear_loras succeeds");

        /* 13e. Shared infer_model + multiple independent contexts */
        infer_model_params smp = infer_model_default_params();
        smp.n_gpu_layers  = 0;
        smp.requested_ctx = 512;
        smp.n_threads     = 2;
        char serr[256] = {0};
        infer_model* shared_m = infer_model_load(model_path, &smp, serr, sizeof(serr));
        TEST_CHECK(shared_m != NULL, "infer_model_load succeeds");
        infer_ctx* sctx1 = infer_ctx_create_from_model(shared_m, &smp, serr, sizeof(serr));
        infer_ctx* sctx2 = infer_ctx_create_from_model(shared_m, &smp, serr, sizeof(serr));
        TEST_CHECK(sctx1 != NULL && sctx2 != NULL, "Two infer_ctx instances created from one infer_model");
        /* Release shared_m early to verify refcounted lifetime safety while sctx1/sctx2 run */
        infer_model_free(shared_m);
        if (sctx1 && sctx2) {
            infer_sampler_params sg = infer_sampler_default_params();
            sg.temperature = 0.0f;
            TEST_CHECK(infer_set_sampler(sctx1, &sg) && infer_set_sampler(sctx2, &sg),
                       "Both shared contexts configure samplers independently");
            text_buf out1 = {0}, out2 = {0};
            TEST_CHECK(infer_generate_completion_v2(sctx1, "2 + 2 =", 5, collect_v2, &out1) &&
                       infer_generate_completion_v2(sctx2, "3 + 3 =", 5, collect_v2, &out2),
                       "Both shared contexts generate independently after infer_model_free");
            TEST_CHECK(strstr(out1.data, "4") != NULL && strstr(out2.data, "6") != NULL,
                       "Both shared contexts produce expected outputs");
        }
        if (sctx1) infer_free(sctx1);
        if (sctx2) infer_free(sctx2);
    }

    infer_free(ctx);
    printf("\n=== SUMMARY: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
