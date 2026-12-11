/* ========================================================================== */
/* infer.h - Production C/C++ Inference API                                   */
/* ========================================================================== */
/**
 * @file infer.h
 * @brief Thread-safe C API wrapper for llama.cpp model lifecycle, chat,
 *        completion, state persistence, and embedding extraction.
 *
 * @section build_sec Build & Symbol Visibility
 * - **Shared Library (Windows)**: Define `INFER_BUILD_SHARED` when compiling the
 *   DLL to export symbols (`__declspec(dllexport)`). Consumers linking against
 *   the DLL require no special macro (`__declspec(dllimport)` is the default).
 * - **Static Library (All Platforms)**: Define `INFER_STATIC` in both the
 *   library build and consumer targets to disable DLL import/export attributes.
 * - **ELF/Mach-O Visibility (Linux/macOS)**: Compile with `-fvisibility=hidden`
 *   and `-fvisibility-inlines-hidden` so only `INFER_API` entry points are
 *   exported from the shared object.
 *
 * @section thread_sec Threading & Concurrency Model
 * - **Context Serialization**: A single `infer_ctx` instance serializes all
 *   mutating and generation operations internally. Concurrent generation requests
 *   on the same `infer_ctx` will immediately return `false` with a busy error.
 * - **Cross-Thread Control**: `infer_abort()`, `infer_is_generating()`,
 *   `infer_wait()`, `infer_get_last_error()`, `infer_last_success()`, and
 *   `infer_get_kv_cache_token_count()` are safe to call concurrently from any
 *   non-callback thread.
 * - **Stream Callback Contract**:
 *   1. The callback is invoked synchronously on the thread executing decode
 *      (the caller's thread for synchronous APIs, or the internal worker thread
 *      for `infer_generate_chat_async*`).
 *   2. The `piece` pointer is valid ONLY for the duration of the callback call.
 *   3. Returning `false` from the callback immediately halts generation and
 *      marks the generation as aborted.
 *   4. **NEVER** call `infer_free()` or `infer_wait()` from inside a stream
 *      callback. Both detect self-invocation from the generation thread and
 *      refuse to block to prevent self-deadlock.
 * - **Async Lifecycle**: After starting `infer_generate_chat_async()`, call
 *   `infer_wait()` to synchronize completion, then check `infer_last_success()`
 *   and `infer_get_last_error()` for the outcome.
 * - **Ownership**: `infer_init()` / `infer_init_ex()` transfer ownership of the
 *   returned `infer_ctx*` to the caller, which must eventually release it via
 *   `infer_free()` from a non-callback thread.
 */

#ifndef LIBINFER_H
#define LIBINFER_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#if defined(INFER_STATIC)
    #define INFER_API
#elif defined(_WIN32) || defined(__CYGWIN__)
    #if defined(INFER_BUILD_SHARED)
        #define INFER_API __declspec(dllexport)
    #else
        #define INFER_API __declspec(dllimport)
    #endif
#elif defined(__GNUC__) && __GNUC__ >= 4
    #define INFER_API __attribute__((visibility("default")))
#else
    #define INFER_API
#endif

#if defined(__cplusplus) && __cplusplus >= 201703L
    #define INFER_NODISCARD [[nodiscard]]
#elif defined(__GNUC__) || defined(__clang__)
    #define INFER_NODISCARD __attribute__((warn_unused_result))
#elif defined(_MSC_VER) && _MSC_VER >= 1700
    #define INFER_NODISCARD _Check_return_
#else
    #define INFER_NODISCARD
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define INFER_STR_HELPER(x) #x
#define INFER_STR(x)        INFER_STR_HELPER(x)

#define INFER_VERSION_MAJOR 2
#define INFER_VERSION_MINOR 5
#define INFER_VERSION_PATCH 0
#define INFER_VERSION_NUM   ((INFER_VERSION_MAJOR << 16) | (INFER_VERSION_MINOR << 8) | (INFER_VERSION_PATCH))
#define INFER_VERSION_STR   INFER_STR(INFER_VERSION_MAJOR) "." INFER_STR(INFER_VERSION_MINOR) "." INFER_STR(INFER_VERSION_PATCH)

/** Opaque inference context handle. */
typedef struct infer_ctx infer_ctx;

/** Opaque shared model handle (weights loaded once, shared across multiple `infer_ctx` instances). */
typedef struct infer_model infer_model;

/**
 * @brief Legacy NUL-terminated streaming token callback.
 * @param piece     NUL-terminated valid UTF-8 slice. Valid only during the call.
 * @param user_data Opaque pointer supplied by the caller.
 * @return `true` to continue generation, `false` to abort immediately.
 */
typedef bool (*infer_stream_cb)(const char* piece, void* user_data);

/**
 * @brief Binary-safe streaming token callback with explicit byte length.
 * @param piece     Pointer to valid UTF-8 bytes (also NUL-terminated for convenience).
 *                  Valid only during the call.
 * @param len       Byte length of @p piece (excluding the trailing NUL).
 * @param user_data Opaque pointer supplied by the caller.
 * @return `true` to continue generation, `false` to abort immediately.
 */
typedef bool (*infer_stream_cb_v2)(const char* piece, size_t len, void* user_data);

/** Log severity levels forwarded from the backend. */
typedef enum infer_log_level {
    INFER_LOG_NONE  = 0,
    INFER_LOG_DEBUG = 1,
    INFER_LOG_INFO  = 2,
    INFER_LOG_WARN  = 3,
    INFER_LOG_ERROR = 4,
    INFER_LOG_CONT  = 5
} infer_log_level;

/**
 * @brief Global log callback type.
 * @param level     Log severity level.
 * @param text      NUL-terminated log message string.
 * @param user_data Opaque user pointer registered with `infer_set_log_callback()`.
 */
typedef void (*infer_log_cb)(infer_log_level level, const char* text, void* user_data);

/** KV cache element data types for `infer_model_params`. */
typedef enum infer_kv_type {
    INFER_KV_TYPE_DEFAULT = 0, /**< Default (F16) */
    INFER_KV_TYPE_F16     = 1, /**< 16-bit floating point */
    INFER_KV_TYPE_BF16    = 2, /**< 16-bit brain floating point */
    INFER_KV_TYPE_Q8_0    = 3, /**< 8-bit quantized KV */
    INFER_KV_TYPE_Q4_0    = 4  /**< 4-bit quantized KV */
} infer_kv_type;

/** Automatic hardware optimization profiles for `infer_recommend_model_params()` and `infer_model_params.profile`. */
typedef enum infer_profile {
    INFER_PROFILE_DEFAULT        = 0, /**< Use explicit parameters / standard auto-scaling */
    INFER_PROFILE_MAX_SPEED      = 1, /**< Maximize generation TPS (full GPU, FA, large batch) */
    INFER_PROFILE_BALANCED       = 2, /**< Balance speed, memory footprint, and quality */
    INFER_PROFILE_MAX_MODEL_SIZE = 3  /**< Prioritize fitting larger models (Q8/Q4 KV, hybrid/MoE offload) */
} infer_profile;

/** Flash Attention mode for `infer_model_params.flash_attn_mode`. */
typedef enum infer_flash_attn_mode {
    INFER_FLASH_ATTN_AUTO     = 0, /**< Auto-enable Flash Attention when supported by model and backend (default) */
    INFER_FLASH_ATTN_ENABLED  = 1, /**< Force Flash Attention ON */
    INFER_FLASH_ATTN_DISABLED = 2  /**< Force Flash Attention OFF */
} infer_flash_attn_mode;

/** Preferred accelerator backend hint for `infer_model_params.backend_pref`. */
typedef enum infer_backend_pref {
    INFER_BACKEND_AUTO   = 0, /**< Automatically prioritize CUDA > Metal > Vulkan > OpenCL > CPU */
    INFER_BACKEND_CUDA   = 1, /**< Prefer CUDA backend */
    INFER_BACKEND_VULKAN = 2, /**< Prefer Vulkan backend */
    INFER_BACKEND_METAL  = 3, /**< Prefer Metal backend */
    INFER_BACKEND_OPENCL = 4, /**< Prefer OpenCL backend */
    INFER_BACKEND_CPU    = 5  /**< Force CPU-only execution */
} infer_backend_pref;

/** CPU SIMD instruction set bitmask reported by `infer_get_hardware_info()`. */
typedef enum infer_cpu_isa_flags {
    INFER_CPU_ISA_NONE        = 0,
    INFER_CPU_ISA_SSE42       = (1u << 0),
    INFER_CPU_ISA_AVX         = (1u << 1),
    INFER_CPU_ISA_AVX2        = (1u << 2),
    INFER_CPU_ISA_FMA         = (1u << 3),
    INFER_CPU_ISA_F16C        = (1u << 4),
    INFER_CPU_ISA_AVX_VNNI    = (1u << 5),
    INFER_CPU_ISA_AVX512      = (1u << 6),
    INFER_CPU_ISA_NEON        = (1u << 7),
    INFER_CPU_ISA_ARM_DOTPROD = (1u << 8),
    INFER_CPU_ISA_ARM_I8MM    = (1u << 9),
    INFER_CPU_ISA_ARM_SVE     = (1u << 10),
    INFER_CPU_ISA_ARM_SME     = (1u << 11)
} infer_cpu_isa_flags;

/** Sampler configuration parameters. Initialize via `infer_sampler_default_params()`. */
typedef struct infer_sampler_params {
    uint32_t struct_size;    /**< Must be set to `sizeof(infer_sampler_params)` */
    float    temperature;    /**< `<= 0.0f` enables greedy decoding */
    float    top_p;          /**< `1.0f` or `<= 0.0f` disables nucleus sampling */
    int32_t  top_k;          /**< `<= 0` disables top-k sampling */
    float    min_p;          /**< `<= 0.0f` or `>= 1.0f` disables min-p sampling */
    float    repeat_penalty; /**< `1.0f` or `<= 0.0f` disables repetition penalty (default: `1.0f`) */
    int32_t  repeat_last_n;  /**< `<= 0` defaults to 64; clamped to active `n_ctx` */
    uint32_t seed;           /**< `0` selects a default/random seed */
    /* ---- v2.5.0 ABI-compatible extensions (versioned by struct_size) ---- */
    float    dry_multiplier;     /**< DRY repetition penalty multiplier (`0.0f` = disabled; typical: `0.8f`) */
    float    dry_base;           /**< DRY exponential base (`0.0f` defaults to `1.75f`) */
    int32_t  dry_allowed_length; /**< Max allowed repeat length before DRY triggers (`<= 0` defaults to `2`) */
    int32_t  dry_penalty_last_n; /**< Tokens to scan for DRY (`<= 0` defaults to active `n_ctx`) */
} infer_sampler_params;

/** Extended model and context loading parameters. Initialize via `infer_model_default_params()`. */
typedef struct infer_model_params {
    uint32_t    struct_size;         /**< Must be set to `sizeof(infer_model_params)` */
    uint32_t    requested_ctx;       /**< Desired context size (`0` = auto-scale to VRAM/RAM budget) */
    int32_t     n_gpu_layers;        /**< Number of layers to offload to GPU (`< 0` = all, `0` = CPU only) */
    bool        use_mmap;            /**< Memory-map model weights where supported (default: `true`) */
    bool        use_mlock;           /**< Lock model weights in RAM to prevent paging (default: `false`) */
    bool        flash_attn;          /**< Enable Flash Attention when supported (default: `false`) */
    int32_t     kv_type_k;           /**< Key cache quantization (`infer_kv_type`, default: `INFER_KV_TYPE_F16`) */
    int32_t     kv_type_v;           /**< Value cache quantization (`infer_kv_type`, default: `INFER_KV_TYPE_F16`) */
    bool        allow_ctx_reduction; /**< If `true`, allows shrinking an explicit `requested_ctx` on OOM */
    const char* chat_template;       /**< Optional custom Jinja/named chat template override (`NULL` = model default) */
    float       tensor_split[128];   /**< Multi-GPU tensor split proportions (all `0.0f` = default) */
    int32_t     main_gpu;                  /**< Primary GPU index (default: `0`) */
    int32_t     split_mode;                /**< Multi-GPU split mode (`0` = none, `1` = layer, `2` = row; default: `1`) */
    /* ---- v2.4.0 ABI-compatible extensions (versioned by struct_size) ---- */
    int32_t     flash_attn_mode;           /**< `infer_flash_attn_mode` (`0` = AUTO, `1` = ENABLED, `2` = DISABLED) */
    uint32_t    n_batch;                   /**< Logical batch size for prefill (`0` = auto, up to 2048) */
    uint32_t    n_ubatch;                  /**< Physical micro-batch size (`0` = auto, default 512) */
    int32_t     n_threads;                 /**< Generation threads (`0` = auto P-core / GPU-aware) */
    int32_t     n_threads_batch;           /**< Prompt batch threads (`0` = auto physical cores) */
    int32_t     offload_kqv;               /**< KV cache GPU placement (`-1` = auto/GPU, `0` = CPU, `1` = force GPU) */
    int32_t     profile;                   /**< `infer_profile` hint (`0` = default, `1` = speed, `2` = balanced, `3` = max size) */
    int32_t     backend_pref;              /**< `infer_backend_pref` (`0` = auto CUDA > Metal > Vulkan > OpenCL > CPU) */
    bool        strict_gpu;                /**< If `true`, fail with error instead of falling back to CPU when GPU is unavailable */
    bool        moe_cpu_experts;           /**< If `true`, keep MoE routed expert FFN tensors on CPU RAM to fit huge MoE models */
    bool        enable_perf;               /**< If `true`, enable llama.cpp internal timing counters (`no_perf = false`) */
    bool        allow_gpu_layer_reduction; /**< If `true`, step down GPU layers gracefully on VRAM OOM (default: `true`) */
    /* ---- v2.5.0 ABI-compatible extensions (versioned by struct_size) ---- */
    bool        prompt_lookup;             /**< Enable draft-free N-gram prompt-lookup speculative decoding (auto ON in `MAX_SPEED`) */
} infer_model_params;

/** Single chat message entry. */
typedef struct infer_chat_msg {
    const char* role;    /**< Whitelisted: `"system"`, `"user"`, `"assistant"`, `"tool"`, `"developer"` */
    const char* content; /**< UTF-8 message body */
} infer_chat_msg;

/** Model metadata and active context dimensions. Initialize `struct_size` before calling `infer_get_model_info()`. */
typedef struct infer_model_info {
    uint32_t struct_size;      /**< Set to `sizeof(infer_model_info)` before querying */
    uint32_t n_ctx_train;      /**< Model native training context length */
    uint32_t n_embd;           /**< Embedding dimension size */
    uint32_t n_layer;          /**< Number of transformer layers */
    uint32_t n_head;           /**< Number of attention query heads */
    uint32_t vocab_size;       /**< Number of tokens in vocabulary */
    char     description[256]; /**< NUL-terminated human-readable model description */
    uint32_t n_ctx_active;     /**< Actual allocated context length (`n_ctx`) */
    /* ---- v2.4.0 ABI-compatible extensions (versioned by struct_size) ---- */
    int32_t  n_gpu_layers_active; /**< Actual layers offloaded to GPU */
    uint32_t n_batch_active;      /**< Actual logical batch size (`n_batch`) */
    uint32_t n_ubatch_active;     /**< Actual micro-batch size (`n_ubatch`) */
    uint64_t model_size_bytes;    /**< Total model tensor bytes */
    uint64_t kv_cache_bytes_est;  /**< Estimated allocated KV cache bytes */
    bool     flash_attn_active;   /**< Whether Flash Attention was enabled/auto-enabled */
    char     backend_name[32];    /**< Primary active compute backend (e.g., `"CUDA"`, `"Vulkan"`, `"Metal"`, `"CPU"`) */
} infer_model_info;

/** Hardware topology and backend capability snapshot. Initialize `struct_size` before calling `infer_get_hardware_info()`. */
typedef struct infer_hw_info {
    uint32_t struct_size;          /**< Set to `sizeof(infer_hw_info)` before querying */
    char     cpu_name[128];        /**< CPU model/brand string */
    uint32_t cpu_isa_flags;        /**< Bitmask of `infer_cpu_isa_flags` */
    char     cpu_isa_str[128];     /**< Human-readable SIMD instruction summary (e.g. `"AVX2 FMA F16C"`) */
    uint32_t physical_cores;       /**< Total physical CPU cores */
    uint32_t perf_cores;           /**< Performance (P) cores on hybrid CPUs (equals `physical_cores` on homogeneous CPUs) */
    uint32_t logical_threads;      /**< Logical hardware threads (including SMT) */
    uint64_t ram_total_bytes;      /**< Total physical system RAM in bytes */
    uint64_t ram_available_bytes;  /**< Currently available physical system RAM in bytes */
    uint32_t gpu_count;            /**< Number of unique GPU/iGPU devices detected */
    char     primary_gpu_name[128];/**< Name/description of primary GPU (or `"None"`) */
    char     primary_backend[32];  /**< Best available backend (`"CUDA"`, `"Metal"`, `"Vulkan"`, `"OpenCL"`, or `"CPU"`) */
    uint64_t vram_total_bytes;     /**< Total VRAM across selected GPU(s) in bytes */
    uint64_t vram_free_bytes;      /**< Free VRAM across selected GPU(s) in bytes */
    bool     has_cuda;             /**< True if CUDA backend & device are available */
    bool     has_vulkan;           /**< True if Vulkan backend & device are available */
    bool     has_metal;            /**< True if Metal backend & device are available */
    bool     has_opencl;           /**< True if OpenCL backend & device are available */
    bool     supports_mmap;        /**< True if llama.cpp supports mmap on this platform */
    bool     supports_mlock;       /**< True if llama.cpp supports mlock on this platform */
    bool     supports_gpu_offload; /**< True if llama.cpp supports GPU layer offloading */
} infer_hw_info;

/** Pre-load GGUF inspection and hardware fit plan. Initialize `struct_size` before calling `infer_inspect_gguf()`. */
typedef struct infer_gguf_plan {
    uint32_t struct_size;                /**< Set to `sizeof(infer_gguf_plan)` before querying */
    char     architecture[64];           /**< GGUF `general.architecture` (e.g. `"qwen2"`, `"llama"`) */
    char     quant_name[64];             /**< GGUF quantization label (e.g. `"Q4_K_M"`, `"Q8_0"`) */
    uint32_t n_layer;                    /**< Transformer block count */
    uint32_t n_ctx_train;                /**< Native training context length */
    uint32_t n_embd;                     /**< Embedding dimension */
    uint32_t n_head;                     /**< Attention query heads */
    uint32_t n_head_kv;                  /**< Key/value heads (GQA/MQA) */
    uint32_t vocab_size;                 /**< Vocabulary token count */
    uint32_t n_expert;                   /**< MoE expert count (`0` for dense models) */
    uint32_t n_expert_used;              /**< Active MoE experts per token (`0` for dense models) */
    uint64_t file_size_bytes;            /**< Total GGUF file size on disk (including shards if split) */
    uint64_t total_weight_bytes;         /**< Exact sum of tensor bytes from GGUF header */
    uint64_t token_embd_bytes;           /**< Input embedding tensor bytes (resident on CPU) */
    uint64_t output_weight_bytes;        /**< Output/lm_head tensor bytes (offloaded first on GPU) */
    uint64_t avg_layer_bytes;            /**< Average bytes per repeating transformer block */
    uint64_t moe_expert_bytes;           /**< Total MoE routed expert tensor bytes (`0` for dense) */
    uint64_t est_kv_cache_bytes;         /**< Estimated KV cache bytes for recommended context and KV types */
    uint64_t est_compute_bytes;          /**< Estimated compute scratchpad + runtime buffer bytes */
    uint64_t est_vram_required_bytes;    /**< Estimated VRAM required for recommended offload */
    uint64_t est_ram_required_bytes;     /**< Estimated system RAM required for CPU weights/KV/runtime */
    int32_t  recommended_gpu_layers;     /**< Safe GPU layers (`0` = CPU, `n_layer + 1` = full GPU) */
    uint32_t recommended_ctx;            /**< Safe context length */
    int32_t  recommended_kv_type_k;      /**< Recommended K cache `infer_kv_type` */
    int32_t  recommended_kv_type_v;      /**< Recommended V cache `infer_kv_type` */
    bool     recommended_flash_attn;     /**< Whether Flash Attention is recommended */
    bool     recommended_moe_cpu_experts;/**< Whether offloading MoE experts to CPU is recommended */
    bool     fits_full_gpu;              /**< True if entire model + KV + compute fits in free VRAM */
    bool     fits_hybrid;                /**< True if partial GPU offload + CPU RAM fits safely */
    bool     fits_cpu;                   /**< True if CPU-only execution fits safely in available RAM */
    bool     can_load;                   /**< True if model can safely load under the requested constraints */
    char     reason[256];                /**< Human-readable explanation of placement or why it cannot fit */
} infer_gguf_plan;

/** Real-time inference performance & memory telemetry. Initialize `struct_size` before calling `infer_get_perf_metrics()`. */
typedef struct infer_perf_metrics {
    uint32_t struct_size;            /**< Set to `sizeof(infer_perf_metrics)` before querying */
    double   model_load_ms;          /**< Last model load duration in milliseconds */
    double   prompt_eval_ms;         /**< Last prompt prefill duration in milliseconds */
    double   eval_ms;                /**< Last token generation (decode) duration in milliseconds */
    double   ttft_ms;                /**< Time to first token of last generation in milliseconds */
    double   total_gen_ms;           /**< Total wall-clock time of last generation in milliseconds */
    double   prompt_tps;             /**< Prompt processing throughput (tokens/sec) */
    double   eval_tps;               /**< Token generation throughput (tokens/sec) */
    uint32_t prompt_tokens;          /**< Newly prefilled prompt tokens in last generation */
    uint32_t eval_tokens;            /**< Generated tokens in last generation */
    uint32_t kv_tokens_used;         /**< Active tokens currently in KV cache */
    uint32_t kv_tokens_capacity;     /**< Allocated KV cache token capacity (`n_ctx`) */
    uint64_t kv_cache_bytes_est;     /**< Estimated KV cache memory footprint in bytes */
    uint64_t process_rss_bytes;      /**< Current process resident RAM (RSS / Working Set) in bytes */
    uint64_t vram_used_bytes;        /**< Current GPU VRAM used in bytes (`total - free`) */
    uint64_t vram_total_bytes;       /**< Total GPU VRAM in bytes */
    int32_t  gpu_layers_offloaded;   /**< Layers offloaded to GPU */
    int32_t  total_layers;           /**< Total transformer layers in active model */
    uint32_t active_n_batch;         /**< Active `n_batch` */
    uint32_t active_n_ubatch;        /**< Active `n_ubatch` */
    int32_t  active_n_threads;       /**< Active decode `n_threads` */
    int32_t  active_n_threads_batch; /**< Active prefill `n_threads_batch` */
    bool     flash_attn_active;      /**< Whether Flash Attention is enabled/auto-enabled */
    char     backend_name[32];       /**< Active primary compute backend name */
} infer_perf_metrics;

/** @return Packed version integer `((MAJOR << 16) | (MINOR << 8) | PATCH)`. */
INFER_API uint32_t infer_version(void);

/**
 * @brief Registers or clears a global logging callback. Thread-safe.
 * @param callback  Function pointer, or `NULL` to silence backend logs.
 * @param user_data Opaque pointer passed back to @p callback.
 */
INFER_API void infer_set_log_callback(infer_log_cb callback, void* user_data);

/**
 * @brief Populates @p out_info with active model metadata.
 * @param ctx      Initialized context with a loaded model.
 * @param out_info Output struct; caller MUST set `out_info->struct_size = sizeof(infer_model_info)` prior to calling.
 * @return `true` on success, `false` if invalid or no model is loaded.
 */
INFER_NODISCARD INFER_API bool infer_get_model_info(infer_ctx* ctx, infer_model_info* out_info);

/**
 * @brief Retrieves the last error string recorded on @p ctx.
 * @param ctx      Context handle.
 * @param out_buf  Destination buffer, or `NULL` to query required length.
 * @param buf_size Size of @p out_buf in bytes.
 * @return Full byte length of the error message (excluding the NUL terminator), matching `snprintf` semantics.
 */
INFER_API size_t infer_get_last_error(infer_ctx* ctx, char* out_buf, size_t buf_size);

/**
 * @brief Returns whether the most recent generation or embedding call on @p ctx succeeded.
 *        Especially useful after `infer_generate_chat_async()` + `infer_wait()`.
 */
INFER_API bool infer_last_success(infer_ctx* ctx);

/** @return Default sampler parameters (`repeat_penalty = 1.0f`, `temperature = 0.7f`). */
INFER_API infer_sampler_params infer_sampler_default_params(void);

/**
 * @brief Initializes @p out_params with v2.4.0+ default model loading parameters.
 *        Versioned by @p struct_size so future ABI extensions never overflow caller stack buffers.
 * @param out_params  Destination struct pointer.
 * @param struct_size Size of caller's `infer_model_params` struct (`sizeof(infer_model_params)`).
 */
INFER_API void infer_model_default_params_v2(infer_model_params* out_params, uint32_t struct_size);

/**
 * @brief Queries detected CPU, RAM, GPU, VRAM, and backend capabilities.
 *        Initializes dynamic backends automatically if not already initialized.
 * @param out_info Caller MUST set `out_info->struct_size = sizeof(infer_hw_info)`.
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_get_hardware_info(infer_hw_info* out_info);

/**
 * @brief Performs lightweight header-only GGUF inspection (no weight allocation) and computes
 *        memory requirements, safe GPU layer offloading, and hardware fit diagnostics.
 * @param path     UTF-8 path to `.gguf` file.
 * @param params   Optional loading parameters (`NULL` uses default parameters).
 * @param out_plan Caller MUST set `out_plan->struct_size = sizeof(infer_gguf_plan)`.
 * @return `true` if GGUF header was parsed and plan populated (`out_plan->can_load` indicates fit).
 */
INFER_NODISCARD INFER_API bool infer_inspect_gguf(const char* path, const infer_model_params* params, infer_gguf_plan* out_plan);

/**
 * @brief Computes optimal hardware-aware `infer_model_params` into @p out_params for @p profile
 *        and optional @p model_path. Caller MUST set `out_params->struct_size = sizeof(infer_model_params)`.
 *        Returned parameters may be further customized by the caller before `infer_load_model_ex()`.
 * @param model_path Optional UTF-8 path to `.gguf` model (`NULL` uses hardware-only defaults).
 * @param profile    Optimization profile (`INFER_PROFILE_MAX_SPEED`, `BALANCED`, or `MAX_MODEL_SIZE`).
 * @param out_params Destination struct pointer (`struct_size` must be non-zero).
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_recommend_model_params_ex(const char* model_path, infer_profile profile, infer_model_params* out_params);

#ifndef INFER_BUILD_SHARED
/*
 * Header-inline convenience wrappers routed through size-versioned pointer exports.
 * Preserves 100% binary compatibility with precompiled v2.3.0 binaries (whose exported
 * `infer_model_default_params` symbol writes the exact v2.3.0 struct size) while giving
 * v2.4.0+ callers full zero-overflow struct initialization.
 */
#if defined(__cplusplus) || (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L)
static inline infer_model_params infer_model_default_params(void) {
    infer_model_params p;
    infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    return p;
}
static inline infer_model_params infer_recommend_model_params(const char* model_path, infer_profile profile) {
    infer_model_params p;
    p.struct_size = (uint32_t)sizeof(p);
    if (!infer_recommend_model_params_ex(model_path, profile, &p)) {
        infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    }
    return p;
}
#elif defined(_MSC_VER)
static __inline infer_model_params infer_model_default_params(void) {
    infer_model_params p;
    infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    return p;
}
static __inline infer_model_params infer_recommend_model_params(const char* model_path, infer_profile profile) {
    infer_model_params p;
    p.struct_size = (uint32_t)sizeof(p);
    if (!infer_recommend_model_params_ex(model_path, profile, &p)) {
        infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    }
    return p;
}
#elif defined(__GNUC__) || defined(__clang__)
static __inline__ infer_model_params infer_model_default_params(void) {
    infer_model_params p;
    infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    return p;
}
static __inline__ infer_model_params infer_recommend_model_params(const char* model_path, infer_profile profile) {
    infer_model_params p;
    p.struct_size = (uint32_t)sizeof(p);
    if (!infer_recommend_model_params_ex(model_path, profile, &p)) {
        infer_model_default_params_v2(&p, (uint32_t)sizeof(p));
    }
    return p;
}
#endif
#endif

/**
 * @brief Retrieves detailed performance and memory metrics from the last load and generation on @p ctx.
 * @param ctx         Context handle.
 * @param out_metrics Caller MUST set `out_metrics->struct_size = sizeof(infer_perf_metrics)`.
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_get_perf_metrics(infer_ctx* ctx, infer_perf_metrics* out_metrics);

/**
 * @brief Dynamically updates CPU thread counts on an active loaded context without reloading the model.
 * @param ctx             Context handle.
 * @param n_threads       Decode threads (`<= 0` restores auto P-core / GPU-aware setting).
 * @param n_threads_batch Prompt batch threads (`<= 0` restores auto physical-core setting).
 * @return `true` on success, `false` if busy or no context loaded.
 */
INFER_NODISCARD INFER_API bool infer_set_threads(infer_ctx* ctx, int32_t n_threads, int32_t n_threads_batch);

/**
 * @brief Loads a smaller draft GGUF model on @p ctx for speculative decoding.
 *        Dramatically accelerates hybrid CPU/GPU or large-model generation while preserving exact
 *        target-model output distribution. Both models must share a compatible vocabulary.
 * @param ctx          Context handle with an active target model already loaded.
 * @param draft_path   UTF-8 path to the small draft `.gguf` model (e.g. 0.5B-1.5B).
 * @param n_gpu_layers GPU layers for draft model (`-1` = auto GPU if spare VRAM permits, `0` = CPU).
 * @param n_draft_max  Draft tokens per verification step (`<= 0` defaults to `5`, clamped `1..15`).
 * @return `true` on success, `false` on error (e.g. incompatible vocabulary or OOM).
 */
INFER_NODISCARD INFER_API bool infer_load_draft_model(infer_ctx* ctx, const char* draft_path, int32_t n_gpu_layers, int32_t n_draft_max);

/**
 * @brief Unloads any active draft model on @p ctx and disables speculative decoding.
 * @return `true` on success, `false` if @p ctx is null or busy.
 */
INFER_API bool infer_unload_draft_model(infer_ctx* ctx);

/**
 * @brief Tunes speculative decoding draft length and acceptance threshold on @p ctx.
 * @param ctx         Context handle.
 * @param n_draft_max Draft tokens per verification step (`1..15`, `<= 0` keeps current).
 * @param p_min       Minimum draft probability threshold (`0.0f` = default).
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_set_speculative_params(infer_ctx* ctx, int32_t n_draft_max, float p_min);

/**
 * @brief Configures draft-free N-gram prompt-lookup speculative decoding on @p ctx.
 *        Uses zero extra VRAM/RAM and no second draft model; matches n-grams in the active
 *        context/prompt to speculate up to @p n_draft_max tokens per step.
 * @param ctx         Context handle.
 * @param enabled     `true` to enable, `false` to disable.
 * @param ngram_min   Minimum n-gram match length (`<= 0` defaults to `2`, clamped `1..8`).
 * @param ngram_max   Maximum n-gram match length (`<= 0` defaults to `4`, clamped `ngram_min..16`).
 * @param n_draft_max Max draft tokens per verification step (`<= 0` defaults to `5`, clamped `1..15`).
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_set_prompt_lookup(infer_ctx* ctx, bool enabled, int32_t ngram_min, int32_t ngram_max, int32_t n_draft_max);

/**
 * @brief Loads a GGUF model once into a shareable `infer_model` handle (weights in RAM/VRAM
 *        are shared across all contexts created via `infer_ctx_create_from_model()`).
 * @param path         UTF-8 path to `.gguf` file.
 * @param params       Optional loading parameters (`NULL` uses auto-recommended balanced parameters).
 * @param err_buf      Optional buffer to receive a NUL-terminated error message on failure.
 * @param err_buf_size Capacity of @p err_buf in bytes.
 * @return Newly loaded shared model handle, or `NULL` on failure.
 */
INFER_NODISCARD INFER_API infer_model* infer_model_load(const char* path, const infer_model_params* params, char* err_buf, size_t err_buf_size);

/**
 * @brief Releases caller ownership of a shared `infer_model` handle.
 *        Internal reference counting ensures any still-active `infer_ctx` created from this
 *        model remains valid until `infer_free(ctx)` is called.
 */
INFER_API void infer_model_free(infer_model* model);

/**
 * @brief Creates a new independent `infer_ctx` sharing weights from @p model.
 *        Each context has its own KV cache, sampler, LoRA bindings, and thread-safe execution state.
 * @param model        Shared model handle from `infer_model_load()`.
 * @param ctx_params   Optional context/batch/thread overrides (`NULL` inherits @p model's parameters).
 * @param err_buf      Optional buffer to receive a NUL-terminated error message on failure.
 * @param err_buf_size Capacity of @p err_buf in bytes.
 * @return Newly allocated context handle, or `NULL` on failure.
 */
INFER_NODISCARD INFER_API infer_ctx* infer_ctx_create_from_model(infer_model* model, const infer_model_params* ctx_params, char* err_buf, size_t err_buf_size);

/**
 * @brief Hot-loads (or updates the scale of) a LoRA adapter GGUF on @p ctx without reloading the base model.
 *        Clears the active KV cache on @p ctx so subsequent turns reflect the updated adapter weights.
 * @param ctx   Context handle with an active model.
 * @param path  UTF-8 path to the LoRA `.gguf` file.
 * @param scale Adapter scaling factor (typically `1.0f`).
 * @return `true` on success, `false` on error or if @p ctx is busy.
 */
INFER_NODISCARD INFER_API bool infer_load_lora(infer_ctx* ctx, const char* path, float scale);

/**
 * @brief Detaches and frees all active LoRA adapters on @p ctx and clears the KV cache.
 * @return `true` on success, `false` if @p ctx is null or busy.
 */
INFER_NODISCARD INFER_API bool infer_clear_loras(infer_ctx* ctx);

/**
 * @brief Initializes the backend and allocates a new `infer_ctx`.
 * @return Newly allocated context handle, or `NULL` on failure.
 */
INFER_NODISCARD INFER_API infer_ctx* infer_init(void);

/**
 * @brief Initializes the backend and allocates a new `infer_ctx`, writing diagnostic text on failure.
 * @param err_buf      Optional buffer to receive a NUL-terminated error message on failure.
 * @param err_buf_size Capacity of @p err_buf in bytes.
 * @return Newly allocated context handle, or `NULL` on failure.
 */
INFER_NODISCARD INFER_API infer_ctx* infer_init_ex(char* err_buf, size_t err_buf_size);

/**
 * @brief Loads a GGUF model from @p path using default model parameters.
 *        Frees any previously loaded model on @p ctx before allocating the new one.
 * @param ctx           Context handle.
 * @param path          UTF-8 file path to the `.gguf` file.
 * @param requested_ctx Target context size (`0` to auto-size based on free memory; if non-zero,
 *                      returns `false` if the requested size cannot fit).
 * @return `true` on success, `false` on error.
 */
INFER_NODISCARD INFER_API bool infer_load_model(infer_ctx* ctx, const char* path, uint32_t requested_ctx);

/**
 * @brief Loads a GGUF model from @p path with explicit GPU offload, mmap, mlock, KV quantization, and Flash Attention controls.
 * @param ctx    Context handle.
 * @param path   UTF-8 file path to the `.gguf` file.
 * @param params Pointer to initialized `infer_model_params` (`struct_size` must be non-zero).
 * @return `true` on success, `false` on error.
 */
INFER_NODISCARD INFER_API bool infer_load_model_ex(infer_ctx* ctx, const char* path, const infer_model_params* params);

/**
 * @brief Unloads the active model and releases all associated VRAM/RAM buffers on @p ctx.
 * @return `true` on success, `false` if @p ctx is null or currently busy generating.
 */
INFER_NODISCARD INFER_API bool infer_unload_model(infer_ctx* ctx);

/**
 * @brief Updates the active sampler chain on @p ctx.
 * @param ctx    Context handle.
 * @param params Pointer to `infer_sampler_params` with `struct_size > 0`.
 * @return `true` on success, `false` on validation failure or busy context.
 */
INFER_NODISCARD INFER_API bool infer_set_sampler(infer_ctx* ctx, const infer_sampler_params* params);

/**
 * @brief Overrides the chat template used by `infer_generate_chat*` and `infer_generate_chat_turn*`.
 * @param ctx             Context handle.
 * @param custom_template Jinja/named chat template string, or `NULL` / `""` to revert to the model's built-in template.
 * @return `true` on success, `false` if busy.
 */
INFER_NODISCARD INFER_API bool infer_set_chat_template(infer_ctx* ctx, const char* custom_template);

/**
 * @brief Aborts any in-flight generation, waits for completion, frees all model/context resources,
 *        and destroys @p ctx. Must NOT be called from inside a stream callback.
 */
INFER_API void infer_free(infer_ctx* ctx);

/**
 * @brief Counts the number of tokens produced by tokenizing @p text after special-token neutralization.
 * @return Token count (`>= 0`), or `-1` on error.
 */
INFER_API int32_t infer_tokenize_count(infer_ctx* ctx, const char* text, bool add_special);

/** @return Number of tokens currently stored in sequence 0 of the KV cache. */
INFER_API uint32_t infer_get_kv_cache_token_count(infer_ctx* ctx);

/**
 * @brief Runs synchronous chat generation over @p msgs.
 *        Populates internal chat history upon completion so subsequent `infer_generate_chat_turn()`
 *        calls can seamlessly continue the conversation.
 * @param max_tokens Maximum tokens to generate (`<= 0` caps at active `n_ctx`).
 */
INFER_NODISCARD INFER_API bool infer_generate_chat(infer_ctx* ctx, const infer_chat_msg* msgs, size_t num_msgs, int32_t max_tokens, infer_stream_cb callback, void* user_data);

/** Binary-safe v2 callback variant of `infer_generate_chat()`. */
INFER_NODISCARD INFER_API bool infer_generate_chat_v2(infer_ctx* ctx, const infer_chat_msg* msgs, size_t num_msgs, int32_t max_tokens, infer_stream_cb_v2 callback, void* user_data);

/**
 * @brief Launches asynchronous chat generation on a background worker thread.
 *        Use `infer_wait()` followed by `infer_last_success()` to check completion status.
 */
INFER_NODISCARD INFER_API bool infer_generate_chat_async(infer_ctx* ctx, const infer_chat_msg* msgs, size_t num_msgs, int32_t max_tokens, infer_stream_cb callback, void* user_data);

/** Binary-safe v2 callback variant of `infer_generate_chat_async()`. */
INFER_NODISCARD INFER_API bool infer_generate_chat_async_v2(infer_ctx* ctx, const infer_chat_msg* msgs, size_t num_msgs, int32_t max_tokens, infer_stream_cb_v2 callback, void* user_data);

/**
 * @brief Appends a single turn (`role`, `content`) to the active conversation, pruning whole
 *        historical turns if needed, and streams the assistant response while reusing the KV prefix.
 *        Note: Once the prompt is prefilled into the KV cache, the user turn remains in history
 *        even if generation is subsequently aborted by the caller.
 */
INFER_NODISCARD INFER_API bool infer_generate_chat_turn(infer_ctx* ctx, const char* role, const char* content, int32_t max_tokens, infer_stream_cb callback, void* user_data);

/** Binary-safe v2 callback variant of `infer_generate_chat_turn()`. */
INFER_NODISCARD INFER_API bool infer_generate_chat_turn_v2(infer_ctx* ctx, const char* role, const char* content, int32_t max_tokens, infer_stream_cb_v2 callback, void* user_data);

/**
 * @brief Runs raw text completion without chat template formatting or special-token neutralization.
 * @param max_tokens Maximum tokens to generate (`<= 0` caps at active `n_ctx`).
 */
INFER_NODISCARD INFER_API bool infer_generate_completion(infer_ctx* ctx, const char* raw_prompt, int32_t max_tokens, infer_stream_cb callback, void* user_data);

/** Binary-safe v2 callback variant of `infer_generate_completion()`. */
INFER_NODISCARD INFER_API bool infer_generate_completion_v2(infer_ctx* ctx, const char* raw_prompt, int32_t max_tokens, infer_stream_cb_v2 callback, void* user_data);

/**
 * @brief Extended raw completion supporting optional KV prefix reuse across repeated prompts.
 * @param reuse_kv_prefix If `true`, reuses matching leading token prefix in KV cache instead of clearing it.
 */
INFER_NODISCARD INFER_API bool infer_generate_completion_ex_v2(infer_ctx* ctx, const char* raw_prompt, int32_t max_tokens, bool reuse_kv_prefix, infer_stream_cb_v2 callback, void* user_data);

/**
 * @brief Configures stop sequences that halt generation and roll back trailing stop tokens.
 *        Every stop sequence must be non-null and between 1 and 256 bytes in length.
 */
INFER_NODISCARD INFER_API bool infer_set_stop_sequences(infer_ctx* ctx, const char* const* stop_words, size_t num_words);

/**
 * @brief Sets or clears (`NULL` / `""`) a GBNF grammar constraint on the sampler chain.
 */
INFER_NODISCARD INFER_API bool infer_set_grammar(infer_ctx* ctx, const char* grammar_gbnf);

/**
 * @brief Clears the KV cache, resets sampler state, and empties stored chat history.
 * @return `true` on success, `false` if @p ctx is null, busy, or encounters an internal error.
 */
INFER_NODISCARD INFER_API bool infer_memory_clear(infer_ctx* ctx);

/**
 * @brief Atomically saves KV cache state and chat history to @p filepath with permissions `0600`
 *        and full-file CRC32 integrity verification.
 */
INFER_NODISCARD INFER_API bool infer_state_save(infer_ctx* ctx, const char* filepath);

/**
 * @brief Restores KV cache state and validated/neutralized chat history from @p filepath.
 */
INFER_NODISCARD INFER_API bool infer_state_load(infer_ctx* ctx, const char* filepath);

/** @return Embedding dimension (`n_embd`) of the loaded model, or `0` if none. */
INFER_API int32_t infer_get_embedding_dim(infer_ctx* ctx);

/**
 * @brief Computes embeddings for @p text into @p out_vec.
 *        Note: Output vectors are unnormalized raw model embeddings (for `LLAMA_POOLING_TYPE_NONE`,
 *        the last token's unnormalized hidden state is returned). Use `infer_get_embeddings_ex()`
 *        to optionally L2-normalize the output vector.
 */
INFER_NODISCARD INFER_API bool infer_get_embeddings(infer_ctx* ctx, const char* text, float* out_vec, size_t vec_len);

/**
 * @brief Computes embeddings for @p text into @p out_vec, with optional L2 normalization.
 */
INFER_NODISCARD INFER_API bool infer_get_embeddings_ex(infer_ctx* ctx, const char* text, float* out_vec, size_t vec_len, bool normalize);

/**
 * @brief Computes embeddings for @p num_texts inputs in batched `llama_decode` passes.
 * @param ctx           Context handle with an active model.
 * @param texts         Array of @p num_texts NUL-terminated UTF-8 strings.
 * @param num_texts     Number of input texts (`0` is a valid no-op returning `true`).
 * @param out_vecs      Output buffer of at least `num_texts * stride` floats.
 * @param stride_floats Row stride in floats (`0` defaults to `infer_get_embedding_dim(ctx)`).
 * @param normalize     If `true`, L2-normalizes each output vector.
 * @return `true` on success.
 */
INFER_NODISCARD INFER_API bool infer_get_embeddings_batch(infer_ctx* ctx, const char* const* texts, size_t num_texts, float* out_vecs, size_t stride_floats, bool normalize);

/**
 * @brief Returns the active context's pooling type (`0`=NONE, `1`=MEAN, `2`=CLS, `3`=LAST, `4`=RANK), or `-1` if no context.
 */
INFER_API int32_t infer_get_pooling_type(infer_ctx* ctx);

/**
 * @brief Scores @p num_docs documents against @p query using a reranker model (`LLAMA_POOLING_TYPE_RANK`).
 * @param ctx        Context handle loaded with a reranker model.
 * @param query      UTF-8 query string.
 * @param documents  Array of @p num_docs UTF-8 document strings.
 * @param num_docs   Number of documents (`0` is a valid no-op returning `true`).
 * @param out_scores Output array of @p num_docs relevance scores.
 * @return `true` on success, `false` if model is not a reranker or on error.
 */
INFER_NODISCARD INFER_API bool infer_rerank(infer_ctx* ctx, const char* query, const char* const* documents, size_t num_docs, float* out_scores);

/** Signals an asynchronous abort to any in-flight generation or embedding call on @p ctx. */
INFER_API void infer_abort(infer_ctx* ctx);

/** @return `true` if a generation or mutating operation is currently active on @p ctx. */
INFER_API bool infer_is_generating(infer_ctx* ctx);

/**
 * @brief Blocks until any active synchronous or asynchronous generation on @p ctx completes.
 *        Must NOT be called from inside a stream callback.
 */
INFER_API void infer_wait(infer_ctx* ctx);

#ifdef __cplusplus
}
#endif

#endif /* LIBINFER_H */