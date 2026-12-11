# libinfer

[![Build libinfer](https://github.com/codeboxqc/libinfer/actions/workflows/build.yml/badge.svg)](https://github.com/codeboxqc/libinfer/actions)
[![Latest Release](https://img.shields.io/github/v/release/codeboxqc/libinfer?include_prereleases&color=blue)](https://github.com/codeboxqc/libinfer/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**`libinfer`** is a high-performance, lightweight, cross-platform, thread-safe C/C++ inference library for Large Language Models (LLMs) built on top of [`llama.cpp`](https://github.com/ggml-org/llama.cpp).

It exposes a simple C ABI interface (`infer.h`), making it easy to embed real-time local LLM inference, streaming token callbacks, context shifting, state persistence, and embeddings into C, C++, Rust, Python, Go, or GUI applications across **Windows (x64 & ARM64)**, **Linux (x64 & ARM64 / Orange Pi 5 & 6)**, and **macOS (Apple Silicon ARM64)**.

---

## Prebuilt Downloads (Latest Release)

| Platform | Architecture | GPU Backends Included | Download |
| :--- | :--- | :--- | :--- |
| **Windows** | `x64` | CUDA 12.4 + Vulkan + CPU | [libinfer-windows-x64.zip](https://github.com/codeboxqc/libinfer/releases/download/latest/libinfer-windows-x64.zip) |
| **Windows** | `ARM64` (Snapdragon X / WoA) | Vulkan + CPU (NEON) | [libinfer-windows-arm64.zip](https://github.com/codeboxqc/libinfer/releases/download/latest/libinfer-windows-arm64.zip) |
| **Linux** | `x64` | CUDA 12.4 + Vulkan + CPU | [libinfer-linux-x64.zip](https://github.com/codeboxqc/libinfer/releases/download/latest/libinfer-linux-x64.zip) |
| **Linux** | `ARM64` (Orange Pi 5 / 6, RPi 5, Servers) | Vulkan + Multi-variant CPU (`NEON`/`dotprod`/`i8mm`/`SVE2`) | [libinfer-linux-arm64.zip](https://github.com/codeboxqc/libinfer/releases/download/latest/libinfer-linux-arm64.zip) |
| **macOS** | `ARM64` (Apple Silicon) | Metal + CPU | [libinfer-macos-arm64.zip](https://github.com/codeboxqc/libinfer/releases/download/latest/libinfer-macos-arm64.zip) |

---

## Features
* **Cross-Platform x64 & ARM64**: First-class support for Windows x64/ARM64, Linux x64/ARM64 (including ARM SBCs such as Orange Pi 5 & Orange Pi 6), and macOS ARM64.
* **Multi-ISA CPU Runtime Dispatch**: Ships multi-variant `ggml-cpu` plugins (`SSE4.2`/`AVX`/`AVX2`/`AVX-VNNI`/`AVX-512` on x64, `NEON`/`dotprod`/`i8mm`/`SVE2`/`SME` on ARM64) automatically selecting the fastest SIMD backend at startup.
* **Hybrid Core Auto-Detection & Big-Core Threadpool Pinning**: Dynamically detects ANY number of performance/big cores (4, 6, 7, 8, etc.) vs efficiency/LITTLE cores on ARM64 big.LITTLE SoCs (Orange Pi 5/5 Max/6, tri-cluster SoCs), Intel 12th–15th Gen P+E, and Apple Silicon, and automatically pins decode CPU threads strictly onto the big cores via `ggml_threadpool` (leaving homogeneous boards untouched; override with `INFER_CPU_PIN=0` or `INFER_CPU_PIN=1`).
* **Hardware-Aware Auto-Tuning & Profiles**: Detects CPU, SIMD ISA, RAM, GPU, and VRAM (`infer_get_hardware_info()`), inspects GGUF headers with zero weight allocation (`infer_inspect_gguf()`), and recommends optimal settings for `INFER_PROFILE_MAX_SPEED`, `INFER_PROFILE_BALANCED`, and `INFER_PROFILE_MAX_MODEL_SIZE`.
* **Larger Model Support**: Exact per-layer backward GPU packing, `n_outputs_max=1` compute VRAM savings, Flash Attention (`AUTO` by default), quantized KV caches (`Q8_0`/`Q4_0`), OOM layer step-down retry, MoE CPU-expert + N-gram/PLE table offloading (`moe_cpu_experts`), and automatic spare-VRAM MoE GPU LRU caching (`moe_cache_size`).
* **Speculative Decoding**: Optional draft-model acceleration (`infer_load_draft_model()`, `infer_set_speculative_params()`, `infer_unload_draft_model()`) for faster hybrid CPU/GPU generation with identical target-model output.
* **Fast Inference Pipeline**: Up to `n_batch=2048`, reusable persistent `llama_batch`, zero-copy streaming fast path, persistent async worker thread, prefix-reusing chat & completions, and compact seq-0 CRC32 state persistence.
* **Thread-Safe & Strict GPU Control**: Safely call abort, wait, and state checks from any thread; explicit GPU requests never silently fall back to CPU.
* **Built-In Benchmarks & Tests**: Includes `infer_bench` (load time, TTFT, PP TPS, TG TPS, RAM, VRAM, KV cache) and `infer_tests` regression suite.

---

## Build and Install

### Standard Build (Linux / macOS / Windows x64)

```bash
# Clone with submodules (required for llama.cpp)
git clone --recursive https://github.com/codeboxqc/libinfer.git
cd libinfer

# Build (add -DGGML_CUDA=ON and/or -DGGML_VULKAN=ON for GPU backends;
# add -DGGML_CPU_ALL_VARIANTS=ON for portable multi-ISA CPU dispatch)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
cmake --build build --config Release
```

### Benchmarking & Regression Verification

```bash
# Run full multi-profile benchmark sweep (GPU, hybrid, CPU, KV quant, batch sizes)
./build/infer_bench -m path/to/model.gguf --sweep

# Run automated regression & quality test suite
./build/infer_tests path/to/model.gguf
```

### Windows ARM64 (Snapdragon X / Windows on ARM)

`llama.cpp` requires **LLVM / Clang (`clang-cl`)** on Windows ARM64 for ARM NEON intrinsics and assembly optimizations. From an **ARM64 Native Tools Command Prompt for VS 2022** (with `C++ Clang Compiler for Windows` or LLVM installed):

```powershell
cmake -G Ninja -B build `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=clang-cl `
  -DCMAKE_CXX_COMPILER=clang-cl `
  -DCMAKE_C_COMPILER_TARGET=aarch64-pc-windows-msvc `
  -DCMAKE_CXX_COMPILER_TARGET=aarch64-pc-windows-msvc `
  -DGGML_OPENMP=OFF `
  -DGGML_VULKAN=ON

cmake --build build --config Release
```

> The Visual Studio 2022 example solution in `vs2022-example/inference.sln` also includes `Debug|ARM64` and `Release|ARM64` configurations. Drop `infer.lib`, `infer.dll`, `llama.dll`, `ggml*.dll`, and `vulkan/` from `libinfer-windows-arm64.zip` alongside the executable.

### Linux ARM64 — Orange Pi 5 & Orange Pi 6 Example

Full guide & hardware tuning tips: **[examples/orangepi/README.md](examples/orangepi/README.md)**

```bash
# 1. Install build & Vulkan dependencies (Debian / Ubuntu / Armbian)
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build git libvulkan-dev glslc spirv-headers

# 2. Build for your board (RK3588 on Orange Pi 5, CIX P1 on Orange Pi 6)
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_VULKAN=ON
cmake --build build --config Release -j"$(nproc)"

# 3a. Orange Pi 5 (RK3588, 4x A76 big cores + Q8_0 KV cache for 4GB/8GB RAM)
./build/infer_orange_pi ~/models/qwen2.5-3b-instruct-q4_k_m.gguf --cpu --ctx 2048 --kv-q8

# 3b. Orange Pi 6 (CIX P1, Immortalis-G720 Vulkan GPU or 8x A720 big cores)
./build/infer_orange_pi ~/models/qwen2.5-7b-instruct-q4_k_m.gguf --vulkan --ctx 4096 --flash-attn
```

Or run the all-in-one helper script:

```bash
chmod +x examples/orangepi/build_and_run.sh
./examples/orangepi/build_and_run.sh ~/models/qwen2.5-3b-instruct-q4_k_m.gguf --cpu --kv-q8
```

---

## API Reference (Wiki)

Here is a detailed breakdown of all functions available in `infer.h`.

### Initialization & Lifecycle
* `infer_init()` / `infer_init_ex()`: Initializes the backend and allocates a new inference context (`infer_ctx`).
* `infer_free(infer_ctx* ctx)`: Safely aborts any running generation, clears memory, and destroys the context.
* `infer_version()`: Returns the compiled version integer.

### Hardware Detection, Profiles & Telemetry (v2.4.0)
* `infer_get_hardware_info(infer_hw_info* out_info)`: Queries CPU model, SIMD ISA flags, P-cores/physical/logical counts, RAM, GPU, VRAM, and available backends.
* `infer_inspect_gguf(const char* path, const infer_model_params* params, infer_gguf_plan* out_plan)`: Lightweight header-only GGUF inspection (exact per-layer/output/MoE weight bytes, KV/compute estimates, fit diagnostics).
* `infer_recommend_model_params(const char* model_path, infer_profile profile)` / `infer_recommend_model_params_ex(...)`: Auto-tunes parameters for `INFER_PROFILE_MAX_SPEED`, `INFER_PROFILE_BALANCED`, or `INFER_PROFILE_MAX_MODEL_SIZE`.
* `infer_model_default_params()` / `infer_model_default_params_v2(infer_model_params* out, uint32_t struct_size)`: ABI-safe model parameter initialization preserving full binary compatibility with v2.3.0 callers.
* `infer_get_perf_metrics(infer_ctx* ctx, infer_perf_metrics* out_metrics)`: Returns load time, TTFT, prompt TPS, generation TPS, KV memory, RSS RAM, and VRAM usage.
* `infer_set_threads(infer_ctx* ctx, int32_t n_threads, int32_t n_threads_batch)`: Dynamically updates decode/prefill threads without reloading.
* `infer_generate_completion_ex_v2(..., bool reuse_kv_prefix, ...)`: Raw completion with optional KV prefix reuse across repeated prompts.

### Model Management
* `infer_load_model(infer_ctx* ctx, const char* path, uint32_t requested_ctx)`: Loads a `.gguf` model using default auto-scaling parameters.
* `infer_load_model_ex(infer_ctx* ctx, const char* path, const infer_model_params* params)`: Loads a model with explicit GPU offload, mmap, mlock, KV quantization, and Flash Attention settings.
* `infer_unload_model(infer_ctx* ctx)`: Unloads the active model and releases VRAM/RAM without destroying the context.
* `infer_get_model_info(infer_ctx* ctx, infer_model_info* out_info)`: Retrieves model metadata (layers, dimensions, active context).

### Configuration
* `infer_set_sampler(infer_ctx* ctx, const infer_sampler_params* params)`: Updates the sampler chain (temperature, top-p, min-p, etc.).
* `infer_set_chat_template(infer_ctx* ctx, const char* custom_template)`: Overrides the built-in Jinja chat template.
* `infer_set_stop_sequences(infer_ctx* ctx, const char* const* stop_words, size_t num_words)`: Configures custom stop words.
* `infer_set_grammar(infer_ctx* ctx, const char* grammar_gbnf)`: Constrains output using a GBNF grammar string.
* `infer_set_log_callback(infer_log_cb callback, void* user_data)`: Hooks into the backend logging system.

### Generation & Chat
* `infer_generate_chat(...)` / `infer_generate_chat_v2(...)`: Synchronous chat generation over an array of messages.
* `infer_generate_chat_async(...)` / `infer_generate_chat_async_v2(...)`: Non-blocking chat generation on a background thread.
* `infer_generate_chat_turn(...)` / `infer_generate_chat_turn_v2(...)`: Appends a single turn to the ongoing history, reusing the KV cache prefix automatically.
* `infer_generate_completion(...)` / `infer_generate_completion_v2(...)`: Raw text completion without chat templates.

### State & Memory Management
* `infer_memory_clear(infer_ctx* ctx)`: Clears the KV cache and empties the stored chat history.
* `infer_state_save(infer_ctx* ctx, const char* filepath)`: Atomically saves KV cache and chat history to disk.
* `infer_state_load(infer_ctx* ctx, const char* filepath)`: Restores KV cache and chat history from disk.
* `infer_get_kv_cache_token_count(infer_ctx* ctx)`: Returns the number of active tokens in the KV cache.

### Embeddings
* `infer_get_embeddings(infer_ctx* ctx, const char* text, float* out_vec, size_t vec_len)`: Computes raw unnormalized embeddings.
* `infer_get_embeddings_ex(...)`: Computes embeddings with optional L2 normalization.
* `infer_get_embedding_dim(infer_ctx* ctx)`: Returns the embedding dimension (`n_embd`) of the loaded model.

### Concurrency & Synchronization
* `infer_abort(infer_ctx* ctx)`: Asynchronously halts any in-flight generation.
* `infer_wait(infer_ctx* ctx)`: Blocks until active async generation completes.
* `infer_is_generating(infer_ctx* ctx)`: Returns `true` if the context is currently busy.
* `infer_last_success(infer_ctx* ctx)`: Returns `true` if the last generation/embedding task completed without errors.
* `infer_get_last_error(infer_ctx* ctx, char* out_buf, size_t buf_size)`: Retrieves the last error message string.

---

## Minimal Examples

### 1. Initializing and Loading a Model

This example demonstrates how to spin up a context and load a model with an automatic context size (passing `0` allows it to auto-size based on free RAM/VRAM).

```c
#include <stdio.h>
#include "infer.h"

int main() {
    // 1. Initialize the inference context
    infer_ctx* ctx = infer_init();
    if (!ctx) {
        printf("Failed to initialize libinfer.\n");
        return 1;
    }

    // 2. Load a model (requesting auto-sized context by passing 0)
    printf("Loading model...\n");
    if (!infer_load_model(ctx, "models/llama3-8b.gguf", 0)) {
        char err[256];
        infer_get_last_error(ctx, err, sizeof(err));
        printf("Error loading model: %s\n", err);
        infer_free(ctx);
        return 1;
    }

    printf("Model loaded successfully!\n");

    // 3. Clean up
    infer_free(ctx);
    return 0;
}
```

### 2. Synchronous Chat Generation with Streaming

This example shows how to set up a stream callback to print tokens as they are generated, and how to execute a synchronous chat completion.

```c
#include <stdio.h>
#include <string.h>
#include "infer.h"

// Stream callback to print generated pieces in real-time
bool stream_callback(const char* piece, void* user_data) {
    printf("%s", piece);
    fflush(stdout);
    return true; // Return false to abort generation
}

int main() {
    infer_ctx* ctx = infer_init();
    infer_load_model(ctx, "models/llama3-8b.gguf", 4096);

    // Setup chat messages
    infer_chat_msg msgs[] = {
        {"system", "You are a helpful AI assistant."},
        {"user", "Write a haiku about C++ programming."}
    };

    printf("Assistant: ");

    // Generate chat (max 100 tokens)
    bool success = infer_generate_chat(
        ctx,
        msgs,
        2,             // Number of messages
        100,           // Max tokens to generate
        stream_callback,
        NULL           // User data
    );

    printf("\n");

    if (!success) {
        char err[256];
        infer_get_last_error(ctx, err, sizeof(err));
        printf("Generation failed: %s\n", err);
    }

    infer_free(ctx);
    return 0;
}
```

### 3. Extracting Embeddings

This example demonstrates how to extract L2-normalized embeddings for a string of text.

```c
#include <stdio.h>
#include <stdlib.h>
#include "infer.h"

int main() {
    infer_ctx* ctx = infer_init();

    // Note: The loaded model must support embeddings
    infer_load_model(ctx, "models/embedding-model.gguf", 1024);

    // Get the required vector dimension
    int32_t dim = infer_get_embedding_dim(ctx);
    if (dim <= 0) {
        printf("Model does not support embeddings.\n");
        infer_free(ctx);
        return 1;
    }

    // Allocate memory for the output vector
    float* embd = (float*)malloc(dim * sizeof(float));

    // Extract normalized embeddings (passing 'true' for normalize)
    const char* text_to_embed = "This is a test document.";
    if (infer_get_embeddings_ex(ctx, text_to_embed, embd, dim, true)) {
        printf("Successfully generated embedding of size %d.\n", dim);
        printf("First 3 values: [%f, %f, %f]\n", embd[0], embd[1], embd[2]);
    } else {
        char err[256];
        infer_get_last_error(ctx, err, sizeof(err));
        printf("Failed to get embeddings: %s\n", err);
    }

    free(embd);
    infer_free(ctx);
    return 0;
}
```
