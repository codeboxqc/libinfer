/* ========================================================================== */
/* infer_core.cpp - Production Implementation (Auto GPU/CPU Scaling)          */
/* ========================================================================== */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "infer.h"

#include <llama.h>
#include <ggml-backend.h>
#include <gguf.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <io.h>
#include <psapi.h>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <unistd.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#endif
#if defined(__linux__)
#include <dirent.h>
#include <sched.h>
#if defined(__aarch64__)
#include <sys/auxv.h>
#endif
#endif
#endif
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
#include <cpuid.h>
#endif

namespace {

constexpr uint32_t STATE_MAGIC          = 0x494E4655; // "INFU"
constexpr uint32_t STATE_VERSION_V3     = 3;          // Legacy v3 full-context state
constexpr uint32_t STATE_VERSION        = 4;          // Version 4 compact seq-0 state with CRC & history
constexpr uint32_t DEFAULT_BATCH_CAP    = 2048;
constexpr uint32_t DEFAULT_UBATCH_CAP   = 512;
constexpr uint32_t DEFAULT_FALLBACK_CTX = 4096;
constexpr uint64_t MAX_STATE_FILE_SIZE  = 64ULL * 1024ULL * 1024ULL * 1024ULL; // 64 GiB bound

struct CpuTopology {
    uint32_t             physical_cores  = 0;
    uint32_t             perf_cores      = 0;
    uint32_t             logical_threads = 0;
    bool                 is_hybrid       = false;
    std::vector<int32_t> perf_cpu_ids;        // OS logical CPU IDs of P/big physical cores
    std::vector<int32_t> all_phys_cpu_ids;    // OS logical CPU IDs of all physical cores (big first)
    std::vector<int32_t> all_allowed_cpu_ids; // All OS-allowed logical CPU IDs
};

std::mutex  g_backend_mutex;
int32_t     g_backend_ref_count  = 0;
bool        g_backends_scanned   = false;
int32_t     g_cached_env_threads = 0;
bool        g_cached_topo_valid  = false;
CpuTopology g_cached_topo;

// Exact v2.3.0 infer_model_params layout preserved for binary-compatible by-value return export
struct infer_model_params_v230 {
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
};

static_assert(offsetof(infer_model_params, flash_attn_mode) == sizeof(infer_model_params_v230),
              "infer_model_params v2.3.0 prefix layout mismatch!");

infer_model_params make_default_model_params() {
    infer_model_params p{};
    p.struct_size               = sizeof(infer_model_params);
    p.requested_ctx             = 0;
    p.n_gpu_layers              = -1;
    p.use_mmap                  = true;
    p.use_mlock                 = false;
    p.flash_attn                = false;
    p.kv_type_k                 = INFER_KV_TYPE_DEFAULT;
    p.kv_type_v                 = INFER_KV_TYPE_DEFAULT;
    p.allow_ctx_reduction       = false;
    p.chat_template             = nullptr;
    std::memset(p.tensor_split, 0, sizeof(p.tensor_split));
    p.main_gpu                  = 0;
    p.split_mode                = 1;
    /* v2.4.0 extensions */
    p.flash_attn_mode           = INFER_FLASH_ATTN_AUTO;
    p.n_batch                   = 0;
    p.n_ubatch                  = 0;
    p.n_threads                 = 0;
    p.n_threads_batch           = 0;
    p.offload_kqv               = -1;
    p.profile                   = INFER_PROFILE_DEFAULT;
    p.backend_pref              = INFER_BACKEND_AUTO;
    p.strict_gpu                = false;
    p.moe_cpu_experts           = false;
    p.enable_perf               = false;
    p.allow_gpu_layer_reduction = true;
    /* v2.5.0 extensions */
    p.prompt_lookup             = false;
    return p;
}

double monotonic_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

void copy_cstr_trunc(char* dst, size_t dst_size, const char* src) {
    if (!dst || dst_size == 0) return;
    if (!src) {
        dst[0] = '\0';
        return;
    }
    size_t len = std::min(dst_size - 1, std::strlen(src));
    std::memcpy(dst, src, len);
    dst[len] = '\0';
}

uint64_t query_process_rss_bytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return static_cast<uint64_t>(pmc.WorkingSetSize);
    }
    return 0;
#elif defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.resident_size);
    }
    return 0;
#elif defined(__linux__)
    FILE* f = std::fopen("/proc/self/statm", "r");
    if (f) {
        unsigned long long size_pages = 0, rss_pages = 0;
        bool ok = (std::fscanf(f, "%llu %llu", &size_pages, &rss_pages) == 2);
        std::fclose(f);
        if (ok) {
            long page_sz = ::sysconf(_SC_PAGESIZE);
            if (page_sz > 0) {
                return static_cast<uint64_t>(rss_pages) * static_cast<uint64_t>(page_sz);
            }
        }
    }
    return 0;
#else
    return 0;
#endif
}

infer_log_cb g_user_log_cb   = nullptr;
void*        g_user_log_data = nullptr;
std::mutex   g_log_mutex;

#if defined(_WIN32)
HANDLE g_instance_mutex = NULL;
#else
int g_instance_fd = -1;
#endif

CpuTopology detect_cpu_topology() {
    CpuTopology topo{};
    topo.logical_threads = std::thread::hardware_concurrency();
#if defined(_WIN32)
    DWORD_PTR proc_mask = 0;
    DWORD_PTR sys_mask  = 0;
    const bool have_proc_mask =
        (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) != 0 && proc_mask != 0);

    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (GetLastError() == ERROR_INSUFFICIENT_BUFFER && length > 0) {
        std::vector<uint8_t> buffer(length);
        auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length)) {
            struct WinCore {
                int32_t cpu_id = -1;
                BYTE    eff    = 0;
            };
            std::vector<WinCore> cores;
            bool all_group0 = true;
            BYTE min_eff = 255;
            BYTE max_eff = 0;
            DWORD offset = 0;
            while (offset < length) {
                auto* current = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
                if (current->Relationship == RelationProcessorCore) {
                    int32_t primary_cpu = -1;
                    bool    allowed_core = true;
                    if (current->Processor.GroupCount > 0) {
                        const WORD      grp  = current->Processor.GroupMask[0].Group;
                        const KAFFINITY mask = current->Processor.GroupMask[0].Mask;
                        if (grp != 0) {
                            all_group0 = false;
                        } else {
                            const uint64_t eff_mask = have_proc_mask
                                                          ? (static_cast<uint64_t>(mask) & static_cast<uint64_t>(proc_mask))
                                                          : static_cast<uint64_t>(mask);
                            if (have_proc_mask && eff_mask == 0) {
                                allowed_core = false;
                            } else {
                                for (int bit = 0; bit < 64; ++bit) {
                                    if (eff_mask & (1ULL << bit)) {
                                        primary_cpu = static_cast<int32_t>(bit);
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (allowed_core) {
                        const BYTE ec = current->Processor.EfficiencyClass;
                        cores.push_back({ primary_cpu, ec });
                        if (ec < min_eff) min_eff = ec;
                        if (ec > max_eff) max_eff = ec;
                    }
                }
                if (current->Size == 0) break;
                offset += current->Size;
            }
            if (!cores.empty()) {
                topo.physical_cores = static_cast<uint32_t>(cores.size());
                topo.perf_cores     = topo.physical_cores;

                // Sort performance cores (higher EfficiencyClass) first, ascending CPU ID within tier
                std::sort(cores.begin(), cores.end(), [](const WinCore& a, const WinCore& b) {
                    if (a.eff != b.eff) return a.eff > b.eff;
                    return a.cpu_id < b.cpu_id;
                });

                if (all_group0) {
                    for (const auto& c : cores) {
                        if (c.cpu_id >= 0 && c.cpu_id < 64 && c.cpu_id < GGML_MAX_N_THREADS) {
                            topo.all_phys_cpu_ids.push_back(c.cpu_id);
                        }
                    }
                    if (have_proc_mask) {
                        for (int bit = 0; bit < 64 && bit < GGML_MAX_N_THREADS; ++bit) {
                            if (static_cast<uint64_t>(proc_mask) & (1ULL << bit)) {
                                topo.all_allowed_cpu_ids.push_back(static_cast<int32_t>(bit));
                            }
                        }
                    }
                }

                // Heterogeneous CPUs (Intel 12th-15th gen P+E cores and Windows ARM64 big.LITTLE):
                // dynamically detect ANY big-core count (2, 4, 6, 7, 8, ...) strictly above min_eff.
                if (min_eff < max_eff) {
                    std::vector<int32_t> perf_ids;
                    uint32_t perf = 0;
                    for (const auto& c : cores) {
                        if (c.eff > min_eff) {
                            perf++;
                            if (all_group0 && c.cpu_id >= 0 && c.cpu_id < 64 && c.cpu_id < GGML_MAX_N_THREADS) {
                                perf_ids.push_back(c.cpu_id);
                            }
                        }
                    }
                    if (perf >= 2 && perf < topo.physical_cores) {
                        topo.perf_cores = perf;
                        if (all_group0 && perf_ids.size() == perf) {
                            std::sort(perf_ids.begin(), perf_ids.end());
                            topo.perf_cpu_ids = std::move(perf_ids);
                            topo.is_hybrid    = true;
                        }
                    }
                }
                if (topo.logical_threads == 0) topo.logical_threads = topo.physical_cores;
                return topo;
            }
        }
    }
#elif defined(__APPLE__)
    int32_t phys = 0;
    size_t sz = sizeof(phys);
    if (sysctlbyname("hw.physicalcpu", &phys, &sz, nullptr, 0) == 0 && phys > 0) {
        topo.physical_cores = static_cast<uint32_t>(phys);
        topo.perf_cores     = static_cast<uint32_t>(phys);
        int32_t pcores = 0;
        size_t psz = sizeof(pcores);
        if (sysctlbyname("hw.perflevel0.physicalcpu", &pcores, &psz, nullptr, 0) == 0 &&
            pcores >= 2 && static_cast<uint32_t>(pcores) < topo.physical_cores) {
            topo.perf_cores = static_cast<uint32_t>(pcores);
            topo.is_hybrid  = true;
        }
        int32_t logical = 0;
        size_t lsz = sizeof(logical);
        if (sysctlbyname("hw.logicalcpu", &logical, &lsz, nullptr, 0) == 0 && logical > 0) {
            topo.logical_threads = static_cast<uint32_t>(logical);
        }
        if (topo.logical_threads == 0) topo.logical_threads = topo.physical_cores;
        return topo;
    }
#elif defined(__linux__)
    auto read_uint_file = [](const std::string& path, uint64_t& out) -> bool {
        FILE* fp = std::fopen(path.c_str(), "r");
        if (!fp) return false;
        char buf[64] = {};
        bool ok = false;
        if (std::fgets(buf, sizeof(buf), fp)) {
            char* endp = nullptr;
            unsigned long long v = std::strtoull(buf, &endp, 10);
            if (endp != buf && v > 0) {
                out = static_cast<uint64_t>(v);
                ok = true;
            }
        }
        std::fclose(fp);
        return ok;
    };

    // Respect existing OS/container/taskset CPU affinity mask so we never pin outside allowed cores
    cpu_set_t allowed_set;
    CPU_ZERO(&allowed_set);
    const bool have_allowed = (::sched_getaffinity(0, sizeof(allowed_set), &allowed_set) == 0);

    DIR* dir = ::opendir("/sys/devices/system/cpu");
    if (dir) {
        struct CoreInfo {
            int32_t  core_key = 0;
            int32_t  cpu_id   = 0;
            uint64_t capacity = 0;
            uint64_t max_freq = 0;
        };
        std::vector<CoreInfo> phys_cores;

        struct dirent* ent = nullptr;
        while ((ent = ::readdir(dir)) != nullptr) {
            if (std::strncmp(ent->d_name, "cpu", 3) != 0) continue;
            const char* num_str = ent->d_name + 3;
            if (*num_str < '0' || *num_str > '9') continue;
            char* endp = nullptr;
            long cpu_id_l = std::strtol(num_str, &endp, 10);
            if (!endp || *endp != '\0' || cpu_id_l < 0 || cpu_id_l > INT32_MAX) continue;
            const int32_t cpu_id = static_cast<int32_t>(cpu_id_l);

            const std::string base = std::string("/sys/devices/system/cpu/") + ent->d_name;

            FILE* online_fp = std::fopen((base + "/online").c_str(), "r");
            if (online_fp) {
                char obuf[16] = {};
                bool is_online = (std::fgets(obuf, sizeof(obuf), online_fp) && std::atoi(obuf) != 0);
                std::fclose(online_fp);
                if (!is_online) continue;
            }

            if (have_allowed && cpu_id < CPU_SETSIZE && !CPU_ISSET(cpu_id, &allowed_set)) {
                continue;
            }

            if (cpu_id < GGML_MAX_N_THREADS) {
                topo.all_allowed_cpu_ids.push_back(cpu_id);
            }

            int32_t core_key = cpu_id;
            FILE* sib_fp = std::fopen((base + "/topology/core_cpus_list").c_str(), "r");
            if (!sib_fp) {
                sib_fp = std::fopen((base + "/topology/thread_siblings_list").c_str(), "r");
            }
            if (sib_fp) {
                char sbuf[128] = {};
                if (std::fgets(sbuf, sizeof(sbuf), sib_fp)) {
                    char* sendp = nullptr;
                    long first_id = std::strtol(sbuf, &sendp, 10);
                    if (sendp != sbuf && first_id >= 0 && first_id <= INT32_MAX) {
                        core_key = static_cast<int32_t>(first_id);
                    }
                }
                std::fclose(sib_fp);
            }

            uint64_t cap  = 0;
            uint64_t freq = 0;
            read_uint_file(base + "/cpu_capacity", cap);
            read_uint_file(base + "/cpufreq/cpuinfo_max_freq", freq);

            // Keep one primary allowed logical CPU per physical core (works even if sibling 0 is masked off)
            bool merged = false;
            for (auto& existing : phys_cores) {
                if (existing.core_key == core_key) {
                    if (cpu_id < existing.cpu_id) {
                        existing.cpu_id = cpu_id;
                    }
                    if (cap > existing.capacity) existing.capacity = cap;
                    if (freq > existing.max_freq) existing.max_freq = freq;
                    merged = true;
                    break;
                }
            }
            if (!merged) {
                phys_cores.push_back({ core_key, cpu_id, cap, freq });
            }
        }
        ::closedir(dir);

        std::sort(topo.all_allowed_cpu_ids.begin(), topo.all_allowed_cpu_ids.end());

        if (!phys_cores.empty()) {
            topo.physical_cores = static_cast<uint32_t>(phys_cores.size());
            topo.perf_cores     = topo.physical_cores;

            // Evaluate ARM64 cpu_capacity first (IPC * clock), falling back to cpuinfo_max_freq
            // (covers x86_64 hybrid P+E and vendor ARM kernels without DT capacity-dmips-mhz).
            uint64_t min_cap = UINT64_MAX, max_cap = 0;
            uint64_t min_freq = UINT64_MAX, max_freq = 0;
            size_t cap_count = 0, freq_count = 0;
            for (const auto& c : phys_cores) {
                if (c.capacity > 0) {
                    cap_count++;
                    if (c.capacity < min_cap) min_cap = c.capacity;
                    if (c.capacity > max_cap) max_cap = c.capacity;
                }
                if (c.max_freq > 0) {
                    freq_count++;
                    if (c.max_freq < min_freq) min_freq = c.max_freq;
                    if (c.max_freq > max_freq) max_freq = c.max_freq;
                }
            }

            const bool use_cap  = (cap_count == phys_cores.size() && max_cap > 0);
            const bool use_freq = (!use_cap && freq_count == phys_cores.size() && max_freq > 0);

            // Order physical cores fastest-first (ascending CPU ID within equal performance tier)
            std::sort(phys_cores.begin(), phys_cores.end(), [&](const CoreInfo& a, const CoreInfo& b) {
                const uint64_t sa = use_cap ? a.capacity : (use_freq ? a.max_freq : 0);
                const uint64_t sb = use_cap ? b.capacity : (use_freq ? b.max_freq : 0);
                if (sa != sb) return sa > sb;
                return a.cpu_id < b.cpu_id;
            });

            for (const auto& c : phys_cores) {
                if (c.cpu_id >= 0 && c.cpu_id < GGML_MAX_N_THREADS) {
                    topo.all_phys_cpu_ids.push_back(c.cpu_id);
                }
            }

            // Dynamically classify performance/big cores across ANY topology:
            //   - 4+4 (RK3588 Orange Pi 5/5 Max)          -> 4 big cores
            //   - 8+4 (CIX P1 Orange Pi 6)                -> 8 big cores
            //   - 1+5+2 / 6P+8E / 6+2                     -> 6 big cores
            //   - 1+6+1 / 3+4+1 / 7P+E                    -> 7 big cores
            //   - 1+3+4 (Snapdragon/Exynos tri-cluster)   -> 4 big cores
            //   - Homogeneous / all-big (RPi5, Dimensity) -> is_hybrid = false (all cores used)
            std::vector<int32_t> perf_ids;
            if (use_cap && min_cap * 100ULL < max_cap * 85ULL) {
                const uint64_t threshold = (max_cap * 65ULL) / 100ULL;
                for (const auto& c : phys_cores) {
                    if (c.capacity >= threshold && c.cpu_id >= 0 && c.cpu_id < GGML_MAX_N_THREADS) {
                        perf_ids.push_back(c.cpu_id);
                    }
                }
            } else if (use_freq && min_freq * 100ULL < max_freq * 85ULL) {
                const uint64_t threshold = min_freq + (max_freq - min_freq) / 3ULL;
                for (const auto& c : phys_cores) {
                    if (c.max_freq > threshold && c.cpu_id >= 0 && c.cpu_id < GGML_MAX_N_THREADS) {
                        perf_ids.push_back(c.cpu_id);
                    }
                }
            }

            if (perf_ids.size() >= 2 && perf_ids.size() < phys_cores.size()) {
                std::sort(perf_ids.begin(), perf_ids.end());
                topo.perf_cores   = static_cast<uint32_t>(perf_ids.size());
                topo.perf_cpu_ids = std::move(perf_ids);
                topo.is_hybrid    = true;
            }

            if (topo.logical_threads == 0) topo.logical_threads = topo.physical_cores;
            return topo;
        }
    }

    FILE* f = std::fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[256];
        uint32_t cpu_cores = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "cpu cores", 9) == 0) {
                const char* colon = std::strchr(line, ':');
                if (colon) {
                    int val = std::atoi(colon + 1);
                    if (val > 0) {
                        cpu_cores = static_cast<uint32_t>(val);
                        break;
                    }
                }
            }
        }
        std::fclose(f);
        if (cpu_cores > 0) {
            topo.physical_cores = cpu_cores;
            topo.perf_cores     = cpu_cores;
            if (topo.logical_threads == 0) topo.logical_threads = cpu_cores;
            return topo;
        }
    }
#endif
    uint32_t hc = topo.logical_threads;
#if defined(__aarch64__) || defined(_M_ARM64) || defined(__arm__)
    topo.physical_cores = (hc > 0) ? hc : 4;
#else
    topo.physical_cores = (hc > 1) ? (hc / 2) : 4;
#endif
    topo.perf_cores = topo.physical_cores;
    if (topo.logical_threads == 0) topo.logical_threads = topo.physical_cores;
    return topo;
}

CpuTopology get_cached_cpu_topology() {
    {
        std::lock_guard<std::mutex> lock(g_backend_mutex);
        if (g_cached_topo_valid) {
            return g_cached_topo;
        }
    }
    CpuTopology topo = detect_cpu_topology();
    {
        std::lock_guard<std::mutex> lock(g_backend_mutex);
        g_cached_topo       = topo;
        g_cached_topo_valid = true;
    }
    return topo;
}

uint32_t detect_physical_cores() {
    return detect_cpu_topology().physical_cores;
}

void detect_cpu_brand_and_isa(std::string& brand_out, uint32_t& isa_flags_out, std::string& isa_str_out) {
    brand_out.clear();
    isa_flags_out = INFER_CPU_ISA_NONE;
    isa_str_out.clear();

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    auto run_cpuid = [](uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#if defined(_MSC_VER)
        int r[4] = {};
        __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
        for (int i = 0; i < 4; ++i) regs[i] = static_cast<uint32_t>(r[i]);
#else
        __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
    };

    uint32_t regs[4] = {};
    run_cpuid(0x80000000u, 0, regs);
    if (regs[0] >= 0x80000004u) {
        char brand[64] = {};
        for (uint32_t i = 0; i < 3; ++i) {
            run_cpuid(0x80000002u + i, 0, regs);
            std::memcpy(brand + i * 16, regs, 16);
        }
        brand[48] = '\0';
        const char* p = brand;
        while (*p == ' ' || *p == '\t') ++p;
        brand_out = p;
        while (!brand_out.empty() && (brand_out.back() == ' ' || brand_out.back() == '\t')) {
            brand_out.pop_back();
        }
    }

    run_cpuid(0, 0, regs);
    uint32_t max_leaf = regs[0];
    if (max_leaf >= 1) {
        run_cpuid(1, 0, regs);
        const uint32_t ecx1 = regs[2];
        if (ecx1 & (1u << 20)) isa_flags_out |= INFER_CPU_ISA_SSE42;
        const bool osxsave = (ecx1 & (1u << 27)) != 0;
        uint64_t xcr0 = 0;
        if (osxsave) {
#if defined(_MSC_VER)
            xcr0 = _xgetbv(0);
#else
            uint32_t lo = 0, hi = 0;
            // Raw xgetbv opcode (0f 01 d0) so GCC/Clang assembles cleanly even without -mxsave
            __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
            xcr0 = (static_cast<uint64_t>(hi) << 32) | lo;
#endif
        }
        const bool ymm_ok = ((xcr0 & 0x6u) == 0x6u);
        const bool zmm_ok = ymm_ok && ((xcr0 & 0xE0u) == 0xE0u);
        if (ymm_ok && (ecx1 & (1u << 28))) isa_flags_out |= INFER_CPU_ISA_AVX;
        if (ymm_ok && (ecx1 & (1u << 12))) isa_flags_out |= INFER_CPU_ISA_FMA;
        if (ymm_ok && (ecx1 & (1u << 29))) isa_flags_out |= INFER_CPU_ISA_F16C;

        if (max_leaf >= 7) {
            run_cpuid(7, 0, regs);
            const uint32_t ebx7 = regs[1];
            if (ymm_ok && (ebx7 & (1u << 5)))  isa_flags_out |= INFER_CPU_ISA_AVX2;
            if (zmm_ok && (ebx7 & (1u << 16))) isa_flags_out |= INFER_CPU_ISA_AVX512;

            run_cpuid(7, 1, regs);
            const uint32_t eax71 = regs[0];
            if (ymm_ok && (eax71 & (1u << 4))) isa_flags_out |= INFER_CPU_ISA_AVX_VNNI;
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    isa_flags_out |= INFER_CPU_ISA_NEON;
#if defined(__APPLE__)
    char brand[128] = {};
    size_t bsz = sizeof(brand);
    if (sysctlbyname("machdep.cpu.brand_string", brand, &bsz, nullptr, 0) == 0 && brand[0]) {
        brand_out = brand;
    } else {
        brand_out = "Apple Silicon ARM64";
    }
    auto check_sysctl_flag = [](const char* name) -> bool {
        int32_t v = 0;
        size_t sz = sizeof(v);
        return sysctlbyname(name, &v, &sz, nullptr, 0) == 0 && v != 0;
    };
    if (check_sysctl_flag("hw.optional.arm.FEAT_DotProd")) isa_flags_out |= INFER_CPU_ISA_ARM_DOTPROD;
    if (check_sysctl_flag("hw.optional.arm.FEAT_I8MM"))    isa_flags_out |= INFER_CPU_ISA_ARM_I8MM;
    if (check_sysctl_flag("hw.optional.arm.FEAT_SME"))     isa_flags_out |= INFER_CPU_ISA_ARM_SME;
#elif defined(__linux__)
    FILE* dtf = std::fopen("/proc/device-tree/model", "rb");
    if (dtf) {
        char mbuf[128] = {};
        size_t n = std::fread(mbuf, 1, sizeof(mbuf) - 1, dtf);
        std::fclose(dtf);
        while (n > 0 && (mbuf[n - 1] == '\0' || mbuf[n - 1] == '\n' || mbuf[n - 1] == '\r')) --n;
        mbuf[n] = '\0';
        if (n > 0) brand_out = mbuf;
    }
    if (brand_out.empty()) brand_out = "Linux ARM64";
    unsigned long hwcap = ::getauxval(AT_HWCAP);
    if (hwcap & (1UL << 20))  isa_flags_out |= INFER_CPU_ISA_ARM_DOTPROD; // HWCAP_ASIMDDP
    if (hwcap & (1UL << 22))  isa_flags_out |= INFER_CPU_ISA_ARM_SVE;     // HWCAP_SVE
#ifdef AT_HWCAP2
    unsigned long hwcap2 = ::getauxval(AT_HWCAP2);
    if (hwcap2 & (1UL << 13)) isa_flags_out |= INFER_CPU_ISA_ARM_I8MM;    // HWCAP2_I8MM
    if (hwcap2 & (1UL << 23)) isa_flags_out |= INFER_CPU_ISA_ARM_SME;     // HWCAP2_SME
#endif
#elif defined(_WIN32)
    brand_out = "Windows ARM64";
#ifdef PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
    if (IsProcessorFeaturePresent(PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE)) {
        isa_flags_out |= INFER_CPU_ISA_ARM_DOTPROD;
    }
#endif
#endif
#endif

    if (brand_out.empty()) {
        brand_out = "Unknown CPU";
    }

    auto append_flag = [&](uint32_t bit, const char* name) {
        if (isa_flags_out & bit) {
            if (!isa_str_out.empty()) isa_str_out.push_back(' ');
            isa_str_out += name;
        }
    };
    append_flag(INFER_CPU_ISA_SSE42,       "SSE4.2");
    append_flag(INFER_CPU_ISA_AVX,         "AVX");
    append_flag(INFER_CPU_ISA_AVX2,        "AVX2");
    append_flag(INFER_CPU_ISA_FMA,         "FMA");
    append_flag(INFER_CPU_ISA_F16C,        "F16C");
    append_flag(INFER_CPU_ISA_AVX_VNNI,    "AVX-VNNI");
    append_flag(INFER_CPU_ISA_AVX512,      "AVX-512");
    append_flag(INFER_CPU_ISA_NEON,        "NEON");
    append_flag(INFER_CPU_ISA_ARM_DOTPROD, "DOTPROD");
    append_flag(INFER_CPU_ISA_ARM_I8MM,    "I8MM");
    append_flag(INFER_CPU_ISA_ARM_SVE,     "SVE");
    append_flag(INFER_CPU_ISA_ARM_SME,     "SME");
    if (isa_str_out.empty()) isa_str_out = "Generic";
}

void query_system_ram(uint64_t& total_out, uint64_t& avail_out) {
    total_out = 0;
    avail_out = 0;
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        total_out = static_cast<uint64_t>(status.ullTotalPhys);
        avail_out = static_cast<uint64_t>(status.ullAvailPhys);
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t sz = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &sz, nullptr, 0) == 0) {
        total_out = memsize;
    }
    mach_port_t host_port = mach_host_self();
    vm_size_t page_size = 4096;
    host_page_size(host_port, &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host_port, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        uint64_t free_pages = static_cast<uint64_t>(vm_stat.free_count) + static_cast<uint64_t>(vm_stat.inactive_count);
        avail_out = free_pages * static_cast<uint64_t>(page_size);
    }
#elif defined(__linux__)
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        uint64_t total_kb = 0, avail_kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::strncmp(line, "MemTotal:", 9) == 0) {
                char* endp = nullptr;
                unsigned long long v = std::strtoull(line + 9, &endp, 10);
                if (endp != line + 9 && v > 0) total_kb = static_cast<uint64_t>(v);
            } else if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                char* endp = nullptr;
                unsigned long long v = std::strtoull(line + 13, &endp, 10);
                if (endp != line + 13 && v > 0) avail_kb = static_cast<uint64_t>(v);
            }
            if (total_kb > 0 && avail_kb > 0) break;
        }
        std::fclose(f);
        total_out = total_kb * 1024ULL;
        avail_out = avail_kb * 1024ULL;
    }
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    if (total_out == 0) {
        long pages = ::sysconf(_SC_PHYS_PAGES);
        long page_sz = ::sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_sz > 0) total_out = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#endif
#if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    if (avail_out == 0) {
        long pages = ::sysconf(_SC_AVPHYS_PAGES);
        long page_sz = ::sysconf(_SC_PAGESIZE);
        if (pages > 0 && page_sz > 0) avail_out = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
    }
#endif
#elif defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
    long pages = ::sysconf(_SC_AVPHYS_PAGES);
    long page_sz = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_sz > 0) avail_out = static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_sz);
#endif
}

uint64_t query_system_free_ram() {
    uint64_t total = 0, avail = 0;
    query_system_ram(total, avail);
    return avail;
}

bool get_module_dir_utf8(std::string& out) {
#if defined(_WIN32)
    HMODULE hm = nullptr;
    if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                            GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCWSTR>(&get_module_dir_utf8), &hm)) {
        return false;
    }
    std::vector<wchar_t> buf(32768);
    DWORD n = GetModuleFileNameW(hm, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0 || n >= buf.size()) return false;
    std::wstring w(buf.data(), n);
    size_t slash = w.find_last_of(L"\\/");
    if (slash == std::wstring::npos) return false;
    w.resize(slash);
    int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return false;
    out.assign(static_cast<size_t>(len), '\0');
    return WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &out[0], len, nullptr, nullptr) > 0;
#else
    Dl_info info{};
    if (!dladdr(reinterpret_cast<void*>(&get_module_dir_utf8), &info) || !info.dli_fname) return false;
    std::string p = info.dli_fname;
    char resolved[PATH_MAX];
    if (::realpath(info.dli_fname, resolved) != nullptr) {
        p = resolved;
    }
    size_t slash = p.find_last_of('/');
    if (slash == std::string::npos) {
        out = ".";
        return true;
    }
    out = (slash == 0) ? "/" : p.substr(0, slash);
    return true;
#endif
}

bool directory_exists_utf8(const std::string& path) {
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return false;
    std::vector<wchar_t> wbuf(static_cast<size_t>(wlen));
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wbuf.data(), wlen);
    DWORD attr = GetFileAttributesW(wbuf.data());
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
#else
    struct stat st{};
    return (::stat(path.c_str(), &st) == 0) && S_ISDIR(st.st_mode);
#endif
}

void add_to_dll_path(const std::string& path, bool set_primary_dll_dir) {
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen > 0) {
        std::vector<wchar_t> wbuf(static_cast<size_t>(wlen));
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wbuf.data(), wlen);

        // 1. Prepend directory to process PATH only if not already present (prevents duplicate bloat)
        std::wstring entry(wbuf.data(), static_cast<size_t>(wlen - 1));
        DWORD req = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        bool already_present = false;
        std::wstring orig_str;
        if (req > 0) {
            std::vector<wchar_t> orig_path(static_cast<size_t>(req));
            DWORD got = GetEnvironmentVariableW(L"PATH", orig_path.data(), req);
            if (got > 0 && got < req) {
                orig_str.assign(orig_path.data(), static_cast<size_t>(got));
                if (orig_str.find(entry) != std::wstring::npos) {
                    already_present = true;
                }
            }
        }
        if (!already_present) {
            std::wstring new_path = entry;
            if (!orig_str.empty()) {
                new_path.push_back(L';');
                new_path.append(orig_str);
            }
            SetEnvironmentVariableW(L"PATH", new_path.c_str());
        }

        // 2. SetDllDirectoryW replaces the previous value on each call, so only set it
        //    when requested for the primary directory.
        if (set_primary_dll_dir) {
            SetDllDirectoryW(wbuf.data());
        }
    }
#else
    (void)set_primary_dll_dir;
#endif

    ggml_backend_load_all_from_path(path.c_str());
}

bool has_registered_gpu_backend_prefix(const char* prefix) {
    const size_t n = ggml_backend_dev_count();
    const size_t plen = prefix ? std::strlen(prefix) : 0;
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (!prefix || plen == 0) return true;
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char* rname = reg ? ggml_backend_reg_name(reg) : ggml_backend_dev_name(dev);
        if (rname && std::strncmp(rname, prefix, plen) == 0) {
            return true;
        }
    }
    return false;
}

bool ref_llama_backend(std::string& err_out) {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    if (g_backend_ref_count == 0) {
        const char* single_inst = std::getenv("INFER_SINGLE_INSTANCE");
        const bool want_lock = (single_inst && std::strcmp(single_inst, "1") == 0);

        if (want_lock) {
#if defined(_WIN32)
            SetLastError(0);
            g_instance_mutex = CreateMutexA(NULL, FALSE, "Local\\InferCoreSingleInstance");
            DWORD err = GetLastError();
            if (!g_instance_mutex || err == ERROR_ALREADY_EXISTS || err == ERROR_ACCESS_DENIED) {
                if (g_instance_mutex) {
                    CloseHandle(g_instance_mutex);
                    g_instance_mutex = NULL;
                }
                err_out = "Single-instance lock already held or access denied.";
                return false;
            }
#else
            std::string lock_path;
            const char* xdg_dir = std::getenv("XDG_RUNTIME_DIR");
            if (xdg_dir && *xdg_dir) {
                lock_path = std::string(xdg_dir) + "/infer_core_single_instance.lock";
            } else {
                lock_path = "/tmp/infer_core_single_instance_" +
                            std::to_string(static_cast<unsigned long>(::getuid())) + ".lock";
            }
            g_instance_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (g_instance_fd < 0) {
                err_out = "Failed to open single-instance lock file: " + lock_path;
                return false;
            }
            struct flock fl{};
            fl.l_type   = F_WRLCK;
            fl.l_whence = SEEK_SET;
            if (::fcntl(g_instance_fd, F_SETLK, &fl) < 0) {
                ::close(g_instance_fd);
                g_instance_fd = -1;
                err_out = "Single-instance file lock already held: " + lock_path;
                return false;
            }
#endif
        }

        if (const char* e = std::getenv("INFER_N_THREADS")) {
            int v = std::atoi(e);
            g_cached_env_threads = (v > 0) ? std::min(v, 256) : 0;
        } else {
            g_cached_env_threads = 0;
        }
        g_cached_topo       = detect_cpu_topology();
        g_cached_topo_valid = true;

        if (!g_backends_scanned) {
            std::string dir;
            if (!get_module_dir_utf8(dir)) {
#if defined(_WIN32)
                if (g_instance_mutex) {
                    CloseHandle(g_instance_mutex);
                    g_instance_mutex = NULL;
                }
#else
                if (g_instance_fd >= 0) {
                    ::close(g_instance_fd);
                    g_instance_fd = -1;
                }
#endif
                err_out = "Failed to resolve module directory for backend initialization.";
                return false;
            }

            // 1. Scan root executable/module directory (CPU variants, Metal on macOS, or sibling plugins)
            add_to_dll_path(dir, true);

            const char* load_all_env = std::getenv("INFER_LOAD_ALL_BACKENDS");
            const bool load_all = (load_all_env && std::strcmp(load_all_env, "1") == 0);

            // 2. Prioritize CUDA first so NVIDIA GPUs never incur redundant Vulkan init or lose priority
            const std::string cuda_sub = dir + "/cuda";
            if (directory_exists_utf8(cuda_sub)) {
                add_to_dll_path(cuda_sub, false);
            }

            const bool have_cuda = has_registered_gpu_backend_prefix("CUDA");

            // 3. Load Vulkan if no CUDA GPU is active (or when multi-backend loading is requested)
            const std::string vulkan_sub = dir + "/vulkan";
            if ((load_all || !have_cuda) && directory_exists_utf8(vulkan_sub)) {
                add_to_dll_path(vulkan_sub, false);
            }

            const bool have_gpu = have_cuda || has_registered_gpu_backend_prefix("Vulkan") ||
                                  has_registered_gpu_backend_prefix("Metal");

            // 4. Load OpenCL only if no higher-priority GPU backend registered (or load_all)
            const std::string opencl_sub = dir + "/opencl";
            if ((load_all || !have_gpu) && directory_exists_utf8(opencl_sub)) {
                add_to_dll_path(opencl_sub, false);
            }

            g_backends_scanned = true;
        }

        llama_backend_init();
    }
    g_backend_ref_count++;
    return true;
}

void unref_llama_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mutex);
    g_backend_ref_count--;
    if (g_backend_ref_count <= 0) {
        llama_backend_free();
#if defined(_WIN32)
        if (g_instance_mutex) {
            CloseHandle(g_instance_mutex);
            g_instance_mutex = NULL;
        }
#else
        if (g_instance_fd >= 0) {
            ::close(g_instance_fd);
            g_instance_fd = -1;
        }
#endif
        g_backend_ref_count = 0;
    }
}

infer_log_level map_log_level(enum ggml_log_level level) {
    switch (level) {
        case GGML_LOG_LEVEL_NONE:  return INFER_LOG_NONE;
        case GGML_LOG_LEVEL_DEBUG: return INFER_LOG_DEBUG;
        case GGML_LOG_LEVEL_INFO:  return INFER_LOG_INFO;
        case GGML_LOG_LEVEL_WARN:  return INFER_LOG_WARN;
        case GGML_LOG_LEVEL_ERROR: return INFER_LOG_ERROR;
        case GGML_LOG_LEVEL_CONT:  return INFER_LOG_CONT;
        default:                   return INFER_LOG_INFO;
    }
}

void noop_ggml_log(enum ggml_log_level, const char*, void*) {}

void internal_ggml_log(enum ggml_log_level level, const char* text, void* user_data) {
    (void)user_data;
    infer_log_cb cb   = nullptr;
    void*        data = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_log_mutex);
        cb   = g_user_log_cb;
        data = g_user_log_data;
    }
    if (cb) {
        try {
            cb(map_log_level(level), text, data);
        } catch (...) {
            // Swallow all exceptions to prevent crossing the C ABI boundary
        }
    }
}

std::atomic<uint32_t> g_tmp_counter{0};

std::string make_tmp_path(const char* dst) {
#if defined(_WIN32)
    unsigned long pid = GetCurrentProcessId();
#else
    unsigned long pid = static_cast<unsigned long>(getpid());
#endif
    return std::string(dst) + ".tmp." + std::to_string(pid) + "." +
           std::to_string(g_tmp_counter.fetch_add(1, std::memory_order_relaxed));
}

FILE* open_file_utf8(const char* path, const char* mode) {
#if defined(_WIN32)
    int wpath_len = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    int wmode_len = MultiByteToWideChar(CP_UTF8, 0, mode, -1, nullptr, 0);
    if (wpath_len > 0 && wmode_len > 0) {
        std::vector<wchar_t> wpath(static_cast<size_t>(wpath_len));
        std::vector<wchar_t> wmode(static_cast<size_t>(wmode_len));
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wpath_len);
        MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode.data(), wmode_len);
        return _wfopen(wpath.data(), wmode.data());
    }
    return nullptr;
#else
    return std::fopen(path, mode);
#endif
}

bool remove_file_utf8(const char* path) {
#if defined(_WIN32)
    int wpath_len = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    if (wpath_len > 0) {
        std::vector<wchar_t> wpath(static_cast<size_t>(wpath_len));
        MultiByteToWideChar(CP_UTF8, 0, path, -1, wpath.data(), wpath_len);
        return _wremove(wpath.data()) == 0;
    }
    return false;
#else
    return std::remove(path) == 0;
#endif
}

struct TmpGuard {
    std::string path;
    bool armed = false;
    ~TmpGuard() {
        if (armed) {
            remove_file_utf8(path.c_str());
        }
    }
};

FILE* open_tmp_exclusive(const std::string& path) {
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return nullptr;
    std::vector<wchar_t> w(static_cast<size_t>(wlen));
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wlen);
    return _wfopen(w.data(), L"wbx");
#else
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return nullptr;
    FILE* f = ::fdopen(fd, "wb");
    if (!f) {
        ::close(fd);
        ::unlink(path.c_str());
    }
    return f;
#endif
}

bool sync_file(FILE* f) {
    if (std::fflush(f) != 0) return false;
#if defined(_WIN32)
    return _commit(_fileno(f)) == 0;
#else
    int fd = ::fileno(f);
#if defined(__APPLE__) && defined(F_FULLFSYNC)
    if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
    return ::fsync(fd) == 0;
#endif
}

void sync_parent_dir(const char* filepath) {
#if !defined(_WIN32)
    std::string path(filepath);
    size_t slash = path.find_last_of('/');
    std::string dir = (slash == std::string::npos) ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    int fd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd >= 0) {
        ::fsync(fd);
        ::close(fd);
    }
#else
    (void)filepath;
#endif
}

bool file_size_64(FILE* f, uint64_t& out) {
#if defined(_WIN32)
    if (_fseeki64(f, 0, SEEK_END) != 0) return false;
    __int64 pos = _ftelli64(f);
    if (pos < 0) return false;
    out = static_cast<uint64_t>(pos);
    return _fseeki64(f, 0, SEEK_SET) == 0;
#else
    if (fseeko(f, 0, SEEK_END) != 0) return false;
    off_t pos = ftello(f);
    if (pos < 0) return false;
    out = static_cast<uint64_t>(pos);
    return fseeko(f, 0, SEEK_SET) == 0;
#endif
}

struct Crc32Tables {
    uint32_t tab[8][256]{};
    constexpr Crc32Tables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int j = 0; j < 8; ++j) {
                c = (c >> 1) ^ (0xEDB88320u & (~(c & 1u) + 1u));
            }
            tab[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = tab[0][i];
            for (int k = 1; k < 8; ++k) {
                c = tab[0][c & 0xFFu] ^ (c >> 8);
                tab[k][i] = c;
            }
        }
    }
};

constexpr Crc32Tables g_crc32_tables{};

uint32_t update_crc32(uint32_t crc_in, const void* buf, size_t len) {
    if (!buf || len == 0) return crc_in;
    const auto* data = static_cast<const uint8_t*>(buf);
    uint32_t crc = ~crc_in;

    while (len >= 8) {
        uint32_t b0 = data[0] ^ (crc & 0xFFu);
        uint32_t b1 = data[1] ^ ((crc >> 8) & 0xFFu);
        uint32_t b2 = data[2] ^ ((crc >> 16) & 0xFFu);
        uint32_t b3 = data[3] ^ ((crc >> 24) & 0xFFu);
        crc = g_crc32_tables.tab[7][b0] ^
              g_crc32_tables.tab[6][b1] ^
              g_crc32_tables.tab[5][b2] ^
              g_crc32_tables.tab[4][b3] ^
              g_crc32_tables.tab[3][data[4]] ^
              g_crc32_tables.tab[2][data[5]] ^
              g_crc32_tables.tab[1][data[6]] ^
              g_crc32_tables.tab[0][data[7]];
        data += 8;
        len -= 8;
    }

    while (len > 0) {
        crc = g_crc32_tables.tab[0][(crc ^ *data++) & 0xFFu] ^ (crc >> 8);
        --len;
    }

    return ~crc;
}

size_t find_valid_utf8_end(std::string_view s) {
    if (s.empty()) return 0;
    for (size_t back = 1; back <= std::min<size_t>(4, s.size()); ++back) {
        uint8_t b = static_cast<uint8_t>(s[s.size() - back]);
        if ((b & 0x80) == 0x00) {
            return s.size();
        }
        if ((b & 0xC0) == 0xC0) {
            size_t expected = ((b & 0xE0) == 0xC0) ? 2 : (((b & 0xF0) == 0xE0) ? 3 : (((b & 0xF8) == 0xF0) ? 4 : 1));
            if (back == expected) {
                return s.size();
            }
            if (back < expected) {
                return s.size() - back;
            }
            return s.size();
        }
    }
    return s.size();
}

bool want_bos(const struct llama_vocab* v, const char* text) {
    if (!v || !text || !llama_vocab_get_add_bos(v)) return false;
    llama_token bos_id = llama_vocab_bos(v);
    if (bos_id == LLAMA_TOKEN_NULL) return false;
    const char* bos = llama_vocab_get_text(v, bos_id);
    return !(bos && std::strncmp(text, bos, std::strlen(bos)) == 0);
}

bool tokenize_checked(
    const struct llama_vocab* vocab,
    const char* text,
    size_t text_len,
    bool add_special,
    bool parse_special,
    std::vector<llama_token>* out_tokens,
    int32_t* out_count = nullptr
) {
    if (!vocab || !text || text_len > static_cast<size_t>(INT32_MAX)) {
        return false;
    }
    const int32_t len_i32 = static_cast<int32_t>(text_len);

    if (!out_tokens) {
        const int32_t n = llama_tokenize(vocab, text, len_i32, nullptr, 0, add_special, parse_special);
        if (n == INT32_MIN) {
            return false;
        }
        const int32_t needed = (n < 0) ? -n : n;
        if (needed <= 0) {
            if (out_count) *out_count = 0;
            return (text_len == 0);
        }
        if (out_count) *out_count = needed;
        return true;
    }

    // Single-pass fast path: pre-allocate estimated token capacity to avoid tokenizing twice
    const size_t est_cap = std::min<size_t>(
        std::max<size_t>(32, (text_len / 2) + 16),
        static_cast<size_t>(INT32_MAX)
    );
    out_tokens->resize(est_cap);

    int32_t actual = llama_tokenize(
        vocab, text, len_i32, out_tokens->data(), static_cast<int32_t>(out_tokens->size()), add_special, parse_special);
    if (actual < 0) {
        if (actual == INT32_MIN) {
            out_tokens->clear();
            return false;
        }
        const int32_t needed = -actual;
        if (needed <= 0) {
            out_tokens->clear();
            if (out_count) *out_count = 0;
            return (text_len == 0);
        }
        out_tokens->resize(static_cast<size_t>(needed));
        actual = llama_tokenize(
            vocab, text, len_i32, out_tokens->data(), static_cast<int32_t>(out_tokens->size()), add_special, parse_special);
        if (actual < 0) {
            out_tokens->clear();
            return false;
        }
    }

    if (actual == 0 && text_len > 0) {
        out_tokens->clear();
        if (out_count) *out_count = 0;
        return false;
    }

    out_tokens->resize(static_cast<size_t>(actual));
    if (out_count) *out_count = actual;
    return true;
}

bool is_plain_html_tag(const char* t, size_t len) {
    static const char* const tags[] = {
        "a","b","i","u","p","br","hr","em","li","ol","ul","tr","td","th","sub","sup",
        "h1","h2","h3","h4","h5","h6","div","img","pre","span","code","table","thead",
        "tbody","tfoot","caption","strong","blockquote"
    };
    const char* name = t + 1;
    size_t n = len - 2;
    if (n > 0 && name[0] == '/') {
        ++name;
        --n;
    }
    for (const char* tag : tags) {
        if (n == std::strlen(tag) && std::memcmp(name, tag, n) == 0) return true;
    }
    return false;
}

std::vector<std::string> collect_special_texts(const struct llama_vocab* v) {
    std::vector<std::string> out;
    if (!v) return out;
    const int32_t n = llama_vocab_n_tokens(v);
    for (int32_t i = 0; i < n; ++i) {
        const auto attr = llama_vocab_get_attr(v, i);
        if (!(attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) continue;
        const char* t = llama_vocab_get_text(v, i);
        if (!t) continue;
        const size_t len = std::strlen(t);
        if (len < 3) continue;

        const bool is_control  = (attr & LLAMA_TOKEN_ATTR_CONTROL) != 0;
        const bool angle       = t[0] == '<' && t[len - 1] == '>';
        const bool square      = t[0] == '[' && t[len - 1] == ']';
        const bool pipe_marker = angle && len >= 5 && t[1] == '|' && t[len - 2] == '|';

        const bool user_marker = pipe_marker || (angle && !is_plain_html_tag(t, len));
        if (is_control ? (angle || square) : user_marker) out.emplace_back(t, len);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

struct SpecialTokenLookup {
    std::vector<std::string> sorted_tokens;
    size_t min_len = SIZE_MAX;
    size_t max_len = 0;

    void build(const std::vector<std::string>& specials) {
        sorted_tokens = specials;
        std::sort(sorted_tokens.begin(), sorted_tokens.end());
        sorted_tokens.erase(std::unique(sorted_tokens.begin(), sorted_tokens.end()), sorted_tokens.end());
        min_len = SIZE_MAX;
        max_len = 0;
        for (const auto& sp : sorted_tokens) {
            if (sp.size() < min_len) min_len = sp.size();
            if (sp.size() > max_len) max_len = sp.size();
        }
    }

    bool contains(std::string_view probe) const noexcept {
        auto it = std::lower_bound(
            sorted_tokens.begin(),
            sorted_tokens.end(),
            probe,
            [](const std::string& a, std::string_view b) noexcept {
                return std::string_view(a) < b;
            }
        );
        return it != sorted_tokens.end() && std::string_view(*it) == probe;
    }

    bool empty() const noexcept {
        return sorted_tokens.empty();
    }

    void clear() noexcept {
        sorted_tokens.clear();
        min_len = SIZE_MAX;
        max_len = 0;
    }
};

std::string neutralize_special_fast(const char* in, const SpecialTokenLookup& lookup) {
    if (!in || !*in) return "";
    const std::string_view s(in);
    if (lookup.empty()) return std::string(s);

    size_t pos = s.find_first_of("<[");
    if (pos == std::string_view::npos) {
        return std::string(s);
    }

    static constexpr std::string_view ZWSP("\xE2\x80\x8B", 3);
    std::string out;
    out.reserve(s.size() + 16);

    size_t last = 0;
    while (pos != std::string_view::npos) {
        out.append(s.data() + last, pos - last + 1);
        const char c = s[pos];
        const size_t rem = s.size() - pos;
        if (rem >= lookup.min_len) {
            const size_t max_check = std::min(rem, lookup.max_len);
            const char expected_close = (c == '<') ? '>' : ']';
            // Jump directly between matching close delimiters inside [min_len..max_check]
            const std::string_view window = s.substr(pos, max_check);
            size_t close_idx = window.find(expected_close, lookup.min_len - 1);
            while (close_idx != std::string_view::npos) {
                if (lookup.contains(window.substr(0, close_idx + 1))) {
                    out.append(ZWSP.data(), ZWSP.size());
                    break;
                }
                close_idx = window.find(expected_close, close_idx + 1);
            }
        }
        last = pos + 1;
        pos = s.find_first_of("<[", last);
    }
    if (last < s.size()) {
        out.append(s.data() + last, s.size() - last);
    }
    return out;
}

bool is_valid_role(const char* r) {
    if (!r) return false;
    static const char* const ok[] = {"system", "user", "assistant", "tool", "developer"};
    for (const char* o : ok) {
        if (std::strcmp(r, o) == 0) return true;
    }
    return false;
}

uint64_t compute_model_fingerprint(struct llama_model* model) {
    if (!model) return 0;
    uint64_t h = 14695981039346656037ULL;
    auto add_bytes = [&h](const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            h ^= p[i];
            h *= 1099511628211ULL;
        }
    };
    auto add_u64 = [&add_bytes](uint64_t val) {
        add_bytes(&val, sizeof(val));
    };
    auto add_cstr = [&add_bytes](const char* s) {
        if (s) add_bytes(s, std::strlen(s) + 1);
    };

    add_u64(static_cast<uint64_t>(llama_model_n_ctx_train(model)));
    add_u64(static_cast<uint64_t>(llama_model_n_embd(model)));
    add_u64(static_cast<uint64_t>(llama_model_n_layer(model)));
    add_u64(static_cast<uint64_t>(llama_model_n_head(model)));
    add_u64(static_cast<uint64_t>(llama_model_n_head_kv(model)));
    add_u64(static_cast<uint64_t>(llama_model_size(model)));
    add_u64(static_cast<uint64_t>(llama_model_n_params(model)));

    const struct llama_vocab* v = llama_model_get_vocab(model);
    const int32_t n_vocab = v ? llama_vocab_n_tokens(v) : 0;
    add_u64(static_cast<uint64_t>(n_vocab));

    char desc[256] = {};
    llama_model_desc(model, desc, sizeof(desc));
    add_cstr(desc);

    const char* chat_tmpl = llama_model_chat_template(model, nullptr);
    add_cstr(chat_tmpl ? chat_tmpl : "");

    const int32_t meta_count = llama_model_meta_count(model);
    add_u64(static_cast<uint64_t>(meta_count));
    char key_buf[256];
    char val_buf[512];
    for (int32_t i = 0; i < meta_count; ++i) {
        if (llama_model_meta_key_by_index(model, i, key_buf, sizeof(key_buf)) >= 0) {
            add_cstr(key_buf);
        }
        if (llama_model_meta_val_str_by_index(model, i, val_buf, sizeof(val_buf)) >= 0) {
            add_cstr(val_buf);
        }
    }

    if (v && n_vocab > 0) {
        const int32_t step = std::max<int32_t>(1, n_vocab / 64);
        for (int32_t tok = 0; tok < n_vocab; tok += step) {
            const char* t = llama_vocab_get_text(v, tok);
            if (t) add_cstr(t);
        }
    }

    return h;
}

struct V1StreamThunk {
    infer_stream_cb cb = nullptr;
    void* user_data    = nullptr;
};

bool v1_stream_adapter(const char* piece, size_t len, void* udata) {
    (void)len;
    auto* thunk = static_cast<V1StreamThunk*>(udata);
    return thunk && thunk->cb ? thunk->cb(piece, thunk->user_data) : false;
}

class StreamOutputBuffer {
public:
    StreamOutputBuffer(infer_stream_cb_v2 cb, void* udata, const std::vector<std::string>& stops)
        : callback_(cb), user_data_(udata), stop_words_(stops) {
        for (const auto& w : stop_words_) {
            if (w.size() > max_stop_len_) {
                max_stop_len_ = w.size();
            }
        }
        if (max_stop_len_ > 0) {
            buffer_.reserve(256);
            emit_buf_.reserve(256);
        }
    }

    // piece MUST be NUL-terminated at piece[len] for zero-copy fast path
    bool append_and_flush(const char* piece, size_t len) {
        if (user_aborted_) return false;
        if (len == 0) return true;

        // Zero-copy fast path: no stop sequences and no partial UTF-8 bytes pending
        if (max_stop_len_ == 0 && buffer_.empty()) {
            const size_t valid = find_valid_utf8_end(std::string_view(piece, len));
            if (valid == len) {
                flushed_ += len;
                if (!callback_(piece, len, user_data_)) {
                    user_aborted_ = true;
                    return false;
                }
                return true;
            }
            if (valid > 0) {
                emit_buf_.assign(piece, valid);
                buffer_.assign(piece + valid, len - valid);
                flushed_ += valid;
                if (!callback_(emit_buf_.c_str(), valid, user_data_)) {
                    user_aborted_ = true;
                    return false;
                }
                return true;
            }
            buffer_.append(piece, len);
            return true;
        }

        const size_t old_len = buffer_.size();
        buffer_.append(piece, len);

        size_t earliest_pos = std::string::npos;
        if (max_stop_len_ > 0) {
            for (const auto& stop : stop_words_) {
                if (stop.empty()) continue;
                // Only scan starting where a match could possibly overlap the newly appended bytes
                const size_t scan_start = (old_len >= stop.size() - 1) ? (old_len - (stop.size() - 1)) : 0;
                const size_t pos = buffer_.find(stop, scan_start);
                if (pos != std::string::npos) {
                    if (earliest_pos == std::string::npos || pos < earliest_pos) {
                        earliest_pos = pos;
                    }
                }
            }
        }

        if (earliest_pos != std::string::npos) {
            hit_stop_ = true;
            stop_abs_ = flushed_ + earliest_pos;
            if (earliest_pos > 0) {
                size_t valid = find_valid_utf8_end(std::string_view(buffer_.data(), earliest_pos));
                if (valid > 0 && !user_aborted_) {
                    emit_buf_.assign(buffer_.data(), valid);
                    if (!callback_(emit_buf_.c_str(), valid, user_data_)) {
                        user_aborted_ = true;
                    }
                }
            }
            buffer_.clear();
            return false;
        }

        size_t keep_len = (max_stop_len_ > 1) ? (max_stop_len_ - 1) : 0;
        if (buffer_.size() <= keep_len) {
            return true;
        }

        size_t candidate = buffer_.size() - keep_len;
        while (candidate > 0 && candidate < buffer_.size() &&
               (static_cast<uint8_t>(buffer_[candidate]) & 0xC0) == 0x80) {
            candidate--;
        }

        size_t flushable = find_valid_utf8_end(std::string_view(buffer_.data(), candidate));

        if (flushable > 0) {
            emit_buf_.assign(buffer_.data(), flushable);
            buffer_.erase(0, flushable);
            flushed_ += flushable;
            if (!callback_(emit_buf_.c_str(), flushable, user_data_)) {
                user_aborted_ = true;
                return false;
            }
        }

        return true;
    }

    bool flush_remaining() {
        if (hit_stop_ || user_aborted_) return true;

        size_t earliest_pos = std::string::npos;
        for (const auto& stop : stop_words_) {
            if (stop.empty()) continue;
            size_t pos = buffer_.find(stop);
            if (pos != std::string::npos) {
                if (earliest_pos == std::string::npos || pos < earliest_pos) {
                    earliest_pos = pos;
                }
            }
        }

        if (earliest_pos != std::string::npos) {
            hit_stop_ = true;
            stop_abs_ = flushed_ + earliest_pos;
            if (earliest_pos > 0) {
                size_t valid = find_valid_utf8_end(std::string_view(buffer_.data(), earliest_pos));
                if (valid > 0 && !user_aborted_) {
                    emit_buf_.assign(buffer_.data(), valid);
                    if (!callback_(emit_buf_.c_str(), valid, user_data_)) {
                        user_aborted_ = true;
                    }
                }
            }
            buffer_.clear();
            return true;
        }

        if (!buffer_.empty()) {
            size_t valid = find_valid_utf8_end(std::string_view(buffer_));
            if (valid > 0 && !user_aborted_) {
                emit_buf_.assign(buffer_.data(), valid);
                if (!callback_(emit_buf_.c_str(), valid, user_data_)) {
                    user_aborted_ = true;
                }
            }
            flushed_ += valid;
            buffer_.clear();
        }
        return true;
    }

    bool hit_stop() const { return hit_stop_; }
    size_t stop_offset() const { return stop_abs_; }
    size_t total_flushed_bytes() const { return flushed_; }
    bool user_aborted() const { return user_aborted_; }

private:
    infer_stream_cb_v2 callback_;
    void* user_data_;
    const std::vector<std::string>& stop_words_;
    size_t max_stop_len_ = 0;
    std::string buffer_;
    std::string emit_buf_;
    size_t flushed_    = 0;
    size_t stop_abs_   = 0;
    bool hit_stop_     = false;
    bool user_aborted_ = false;
};

#pragma pack(push, 1)
struct StateFileHeader {
    uint32_t magic;         // STATE_MAGIC
    uint32_t version;       // STATE_VERSION (3)
    uint32_t n_ctx;
    uint32_t n_past;
    uint32_t vocab_size;
    uint32_t n_embd;
    uint32_t n_layer;
    uint32_t n_head;
    uint64_t fingerprint;
    uint32_t payload_crc;   // CRC32 over header (with payload_crc=0) + KV payload + history
    uint32_t history_bytes; // Byte length of serialized chat history
    uint64_t data_size;
};
#pragma pack(pop)

struct FileCloser {
    void operator()(FILE* f) const noexcept {
        if (f) std::fclose(f);
    }
};
using ScopedFile = std::unique_ptr<FILE, FileCloser>;

struct OwnedMsg {
    std::string role;
    std::string content;
};

struct AsyncChatTask {
    std::vector<OwnedMsg> msgs;
    int32_t               max_tokens = 0;
    infer_stream_cb       v1_cb      = nullptr;
    infer_stream_cb_v2    v2_cb      = nullptr;
    void*                 user_data  = nullptr;
};

} // anonymous namespace

struct SharedModel {
    struct llama_model* model = nullptr;
    std::string         path;
    infer_model_params  params{};
    bool                is_encoder_only = false;
    uint32_t            n_head_kv       = 0;
    uint32_t            head_dim_k      = 0;
    uint32_t            head_dim_v      = 0;
    int32_t             actual_gpu_layers = 0;
    std::string         backend_name = "CPU";
    uint64_t            model_size_bytes = 0;
    uint64_t            model_fingerprint = 0;
    SpecialTokenLookup  special_lookup;
    bool                backend_reffed = false;

    ~SharedModel() {
        if (model) {
            llama_model_free(model);
            model = nullptr;
        }
        if (backend_reffed) {
            unref_llama_backend();
            backend_reffed = false;
        }
    }
};

struct infer_model {
    std::shared_ptr<SharedModel> shared;
};

struct LoadedLora {
    std::string                path;
    struct llama_adapter_lora* adapter = nullptr;
    float                      scale   = 1.0f;
};

struct infer_ctx {
    std::shared_ptr<SharedModel> shared_model;
    struct llama_model*   model        = nullptr;
    struct llama_context* lctx         = nullptr;
    struct llama_sampler* sampler      = nullptr;
    struct llama_sampler* penalty_smpl = nullptr;
    std::vector<LoadedLora> loras;

    // Reusable decode batch to eliminate per-turn malloc/free churn
    struct llama_batch    reusable_batch{};
    int32_t               reusable_batch_cap = 0;

    // Optional big-core pinned CPU threadpools (attached on hybrid big.LITTLE / P+E CPUs)
    ggml_threadpool_t        threadpool              = nullptr;
    ggml_threadpool_t        threadpool_batch        = nullptr;
    void (*threadpool_free_fn)(struct ggml_threadpool*)  = nullptr;
    void (*threadpool_pause_fn)(struct ggml_threadpool*) = nullptr;

    // Optional draft model for speculative decoding
    struct llama_model*      draft_model             = nullptr;
    struct llama_context*    draft_lctx              = nullptr;
    struct llama_sampler*    draft_sampler           = nullptr;
    struct llama_batch       draft_batch{};
    int32_t                  draft_batch_cap         = 0;
    uint32_t                 draft_n_ctx             = 0;
    int32_t                  n_draft_max             = 5;
    float                    spec_p_min              = 0.0f;
    std::vector<llama_token> draft_kv_tokens;
    uint32_t                 n_outputs_max_active    = 1;

    // Draft-free N-gram prompt-lookup speculative decoding
    bool                     prompt_lookup_enabled   = false;
    int32_t                  prompt_lookup_ngram_min = 2;
    int32_t                  prompt_lookup_ngram_max = 4;
    int32_t                  prompt_lookup_draft_max = 5;

    infer_sampler_params     sampler_params{};
    infer_model_params       loaded_model_params{};
    std::string              loaded_model_path;
    int32_t                  loaded_gpu_layers       = 0;
    uint32_t                 n_batch_active          = 0;
    uint32_t                 n_ubatch_active         = 0;
    int32_t                  n_threads_active        = 0;
    int32_t                  n_threads_batch_active  = 0;
    bool                     flash_attn_active       = false;
    uint64_t                 model_size_bytes        = 0;
    uint64_t                 kv_cache_bytes_est      = 0;
    std::string              backend_name            = "CPU";
    bool                     kv_shifted              = false;

    // Telemetry from last load & generation
    double                   last_model_load_ms      = 0.0;
    double                   last_prompt_eval_ms     = 0.0;
    double                   last_eval_ms            = 0.0;
    double                   last_ttft_ms            = 0.0;
    double                   last_total_gen_ms       = 0.0;
    uint32_t                 last_prompt_tokens      = 0;
    uint32_t                 last_eval_tokens        = 0;

    std::string              grammar_gbnf;
    std::string              custom_chat_template;
    std::vector<std::string> stop_words;
    SpecialTokenLookup       special_lookup;
    uint64_t                 model_fingerprint = 0;
    uint32_t                 n_ctx             = 0;
    int                      n_keep            = 0;

    std::atomic<int>             n_past{0};
    std::atomic<bool>            abort_flag{false};
    std::atomic<bool>            is_generating{false};
    std::atomic<bool>            shutting_down{false};
    std::atomic<bool>            last_success{true};
    std::atomic<std::thread::id> active_gen_thread_id{};

    std::vector<OwnedMsg>    chat_history;
    std::vector<llama_token> active_kv_tokens;

    mutable std::mutex      gen_mutex;
    std::condition_variable cv_generating;

    // Persistent background worker for async generation (avoids thread churn per call)
    std::thread             async_worker;
    mutable std::mutex      worker_mutex;
    std::condition_variable worker_cv;
    bool                    worker_has_task = false;
    bool                    worker_stop     = false;
    AsyncChatTask           worker_task;

    mutable std::mutex      ctx_mutex;

    mutable std::mutex err_mutex;
    std::string        last_error;

    void set_error(const std::string& err) {
        std::lock_guard<std::mutex> lock(err_mutex);
        last_error = err;
    }

    void clear_error() {
        std::lock_guard<std::mutex> lock(err_mutex);
        last_error.clear();
    }
};

namespace {

void invalidate_kv(infer_ctx* ctx) {
    if (!ctx) return;
    if (ctx->lctx) {
        llama_memory_clear(llama_get_memory(ctx->lctx), false);
    }
    if (ctx->draft_lctx) {
        llama_memory_clear(llama_get_memory(ctx->draft_lctx), false);
    }
    ctx->active_kv_tokens.clear();
    ctx->draft_kv_tokens.clear();
    ctx->n_past.store(0, std::memory_order_relaxed);
    ctx->n_keep = 0;
    ctx->kv_shifted = false;
}

bool safe_kv_seq_rm(infer_ctx* ctx, int seq_id, int p0, int p1) {
    if (!ctx || !ctx->lctx) return false;
    bool ok = llama_memory_seq_rm(llama_get_memory(ctx->lctx), seq_id, p0, p1);
    if (!ok) {
        invalidate_kv(ctx);
        return false;
    }
    return true;
}

void release_gen(infer_ctx* c) {
    if (!c) return;
    std::lock_guard<std::mutex> lk(c->gen_mutex);
    c->active_gen_thread_id.store(std::thread::id{}, std::memory_order_release);
    c->is_generating.store(false, std::memory_order_release);
    c->cv_generating.notify_all();
}

struct GenAcquireGuard {
    infer_ctx* ctx = nullptr;
    bool acquired  = false;

    explicit GenAcquireGuard(infer_ctx* c) : ctx(c) {
        if (!ctx || ctx->shutting_down.load(std::memory_order_acquire)) return;
        bool expected = false;
        if (ctx->is_generating.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            if (ctx->shutting_down.load(std::memory_order_acquire)) {
                release_gen(ctx);
                return;
            }
            ctx->active_gen_thread_id.store(std::this_thread::get_id(), std::memory_order_release);
            acquired = true;
        }
    }

    ~GenAcquireGuard() {
        if (acquired && ctx) {
            release_gen(ctx);
        }
    }
};

struct PrefillRollbackGuard {
    infer_ctx* ctx = nullptr;
    int start_past = 0;
    bool completed = false;

    ~PrefillRollbackGuard() {
        if (!completed && ctx && ctx->lctx) {
            if (safe_kv_seq_rm(ctx, 0, start_past, -1)) {
                if (ctx->active_kv_tokens.size() > static_cast<size_t>(start_past)) {
                    ctx->active_kv_tokens.resize(static_cast<size_t>(start_past));
                }
                ctx->n_past.store(start_past, std::memory_order_relaxed);
            }
        }
    }
};

 


bool internal_abort_cb(void* data) {
    auto* ctx = static_cast<infer_ctx*>(data);
    if (!ctx) return false;
    return ctx->abort_flag.load(std::memory_order_relaxed) ||
           ctx->shutting_down.load(std::memory_order_relaxed);
}

bool internal_load_progress_cb(float progress, void* data) {
    (void)progress;
    auto* ctx = static_cast<infer_ctx*>(data);
    if (!ctx) return true;
    return !(ctx->abort_flag.load(std::memory_order_relaxed) ||
             ctx->shutting_down.load(std::memory_order_relaxed));
}

int backend_priority_rank(const char* reg_name) {
    if (!reg_name) return 0;
    if (std::strncmp(reg_name, "CUDA", 4) == 0)   return 50;
    if (std::strncmp(reg_name, "Metal", 5) == 0)  return 45;
    if (std::strncmp(reg_name, "HIP", 3) == 0)    return 40;
    if (std::strncmp(reg_name, "ROCm", 4) == 0)   return 40;
    if (std::strncmp(reg_name, "SYCL", 4) == 0)   return 35;
    if (std::strncmp(reg_name, "Vulkan", 6) == 0) return 30;
    if (std::strncmp(reg_name, "OpenCL", 6) == 0) return 20;
    return 10;
}

const char* dev_backend_name(ggml_backend_dev_t dev) {
    if (!dev) return "CPU";
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char* rname = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (rname && *rname) return rname;
    const char* dname = ggml_backend_dev_name(dev);
    return (dname && *dname) ? dname : "Unknown";
}

bool dev_matches_backend_pref(ggml_backend_dev_t dev, int32_t pref) {
    if (pref == INFER_BACKEND_AUTO) return true;
    if (pref == INFER_BACKEND_CPU)  return false;
    const char* bn = dev_backend_name(dev);
    switch (pref) {
        case INFER_BACKEND_CUDA:   return std::strncmp(bn, "CUDA", 4) == 0;
        case INFER_BACKEND_VULKAN: return std::strncmp(bn, "Vulkan", 6) == 0;
        case INFER_BACKEND_METAL:  return std::strncmp(bn, "Metal", 5) == 0;
        case INFER_BACKEND_OPENCL: return std::strncmp(bn, "OpenCL", 6) == 0;
        default:                   return true;
    }
}

// Enumerate unique physical GPU/iGPU devices, deduplicating backends that expose
// the same PCI device (e.g. CUDA0 + Vulkan0 on the same NVIDIA GPU), strictly
// keeping the highest-priority backend (CUDA > Metal > Vulkan > OpenCL) unless
// an explicit backend_pref is specified.
std::vector<ggml_backend_dev_t> enumerate_unique_gpu_devices(int32_t backend_pref = INFER_BACKEND_AUTO) {
    std::vector<ggml_backend_dev_t> candidates;
    const size_t dev_count = ggml_backend_dev_count();
    candidates.reserve(dev_count);

    for (size_t i = 0; i < dev_count; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev) continue;
        auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        if (!dev_matches_backend_pref(dev, backend_pref)) {
            continue;
        }
        candidates.push_back(dev);
    }

    // Sort: discrete GPUs before iGPUs, higher-priority backend (CUDA > Metal > Vulkan > OpenCL) first
    std::stable_sort(candidates.begin(), candidates.end(), [](ggml_backend_dev_t a, ggml_backend_dev_t b) {
        const bool a_dgpu = (ggml_backend_dev_type(a) == GGML_BACKEND_DEVICE_TYPE_GPU);
        const bool b_dgpu = (ggml_backend_dev_type(b) == GGML_BACKEND_DEVICE_TYPE_GPU);
        if (a_dgpu != b_dgpu) return a_dgpu;
        return backend_priority_rank(dev_backend_name(a)) > backend_priority_rank(dev_backend_name(b));
    });

    std::vector<ggml_backend_dev_t> unique_devs;
    std::vector<std::string> seen_ids;
    unique_devs.reserve(candidates.size());
    seen_ids.reserve(candidates.size());

    for (ggml_backend_dev_t dev : candidates) {
        struct ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        if (props.device_id && props.device_id[0] != '\0') {
            std::string id_str(props.device_id);
            bool duplicate = false;
            for (const auto& seen : seen_ids) {
                if (seen == id_str) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;
            seen_ids.push_back(std::move(id_str));
        }
        unique_devs.push_back(dev);
    }
    return unique_devs;
}

uint64_t compute_gpu_compute_headroom(uint64_t total_vram) {
    // Base driver / allocator / fragmentation safety floor (tighter than old 384-1024 MiB
    // because actual KV cache and compute scratchpad are now budgeted explicitly).
    constexpr uint64_t MIN_HEADROOM = 192ULL * 1024ULL * 1024ULL;
    constexpr uint64_t MAX_HEADROOM = 512ULL * 1024ULL * 1024ULL;
    if (total_vram == 0) return MIN_HEADROOM;
    return std::clamp<uint64_t>(total_vram / 20, MIN_HEADROOM, MAX_HEADROOM);
}

bool infer_has_real_gpu(int32_t backend_pref = INFER_BACKEND_AUTO) {
    return !enumerate_unique_gpu_devices(backend_pref).empty();
}

int32_t pick_threads(bool full_gpu_offload, bool batch_phase) {
    if (g_cached_env_threads > 0) {
        return g_cached_env_threads;
    }
    const CpuTopology topo = get_cached_cpu_topology();
    const uint32_t phys = (topo.physical_cores > 0) ? topo.physical_cores : 4u;
    const uint32_t perf = (topo.perf_cores > 0) ? topo.perf_cores : phys;
    if (full_gpu_offload && !batch_phase) {
        // When all layers + lm_head execute on GPU, CPU only runs lightweight orchestration/sampling
        return static_cast<int32_t>(std::min<uint32_t>(perf, 4u));
    }
    // Prefill is compute-bound (use all physical cores); decode is barrier/bandwidth-bound (use P-cores)
    return static_cast<int32_t>(batch_phase ? phys : perf);
}

void pause_threadpools_locked(infer_ctx* ctx) {
    if (!ctx || !ctx->threadpool_pause_fn) return;
    if (ctx->threadpool) {
        ctx->threadpool_pause_fn(ctx->threadpool);
    }
    if (ctx->threadpool_batch && ctx->threadpool_batch != ctx->threadpool) {
        ctx->threadpool_pause_fn(ctx->threadpool_batch);
    }
}

void detach_and_free_threadpools_locked(infer_ctx* ctx) {
    if (!ctx) return;
    if (ctx->lctx && (ctx->threadpool || ctx->threadpool_batch)) {
        llama_detach_threadpool(ctx->lctx);
    }
    if (ctx->threadpool_free_fn) {
        if (ctx->threadpool_batch && ctx->threadpool_batch != ctx->threadpool) {
            ctx->threadpool_free_fn(ctx->threadpool_batch);
        }
        if (ctx->threadpool) {
            ctx->threadpool_free_fn(ctx->threadpool);
        }
    }
    ctx->threadpool          = nullptr;
    ctx->threadpool_batch    = nullptr;
    ctx->threadpool_free_fn  = nullptr;
    ctx->threadpool_pause_fn = nullptr;
}

struct ThreadpoolPauseGuard {
    infer_ctx* ctx = nullptr;
    ~ThreadpoolPauseGuard() {
        pause_threadpools_locked(ctx);
    }
};

// Automatically attaches P-core / big-core pinned ggml_threadpool(s) on hybrid big.LITTLE / P+E CPUs
// (e.g., 4+4 RK3588, 8+4 CIX P1, 6-big / 7-big multi-cluster ARM SoCs, Intel 12th-15th gen P+E).
// Leaves homogeneous CPUs and macOS completely untouched (zero overhead / zero regression).
// Override with INFER_CPU_PIN=0 to disable, or INFER_CPU_PIN=1 to pin physical cores explicitly.
void attach_optimal_threadpools_locked(infer_ctx* ctx, bool full_gpu_offload) {
    detach_and_free_threadpools_locked(ctx);
    if (!ctx || !ctx->lctx) return;

#if defined(__APPLE__)
    (void)full_gpu_offload;
    return; // Apple platforms do not support pthread_setaffinity_np; macOS QoS schedules P-cores natively
#else
    const char* pin_env = std::getenv("INFER_CPU_PIN");
    const bool force_off = pin_env && (std::strcmp(pin_env, "0") == 0 ||
                                       std::strcmp(pin_env, "off") == 0 ||
                                       std::strcmp(pin_env, "false") == 0);
    const bool force_on  = pin_env && (std::strcmp(pin_env, "1") == 0 ||
                                       std::strcmp(pin_env, "on") == 0 ||
                                       std::strcmp(pin_env, "true") == 0);
    if (force_off || full_gpu_offload) return;

    const CpuTopology topo = get_cached_cpu_topology();
    const std::vector<int32_t>& target_big_ids =
        topo.is_hybrid ? topo.perf_cpu_ids : (force_on ? topo.all_phys_cpu_ids : topo.perf_cpu_ids);
    if ((!topo.is_hybrid && !force_on) || target_big_ids.size() < 2) {
        return; // Homogeneous CPU or single-tier cpuset -> preserve exact default llama.cpp behavior
    }

    const int32_t tg = std::max<int32_t>(1, ctx->n_threads_active);
    const int32_t tb = std::max<int32_t>(1, ctx->n_threads_batch_active);
    const bool pin_gen   = (tg <= static_cast<int32_t>(target_big_ids.size()));
    const bool pin_batch = (tb <= static_cast<int32_t>(target_big_ids.size()));
    if (!pin_gen && !pin_batch) {
        return; // Caller explicitly requested more threads than big cores for both phases
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) return;
    ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
    if (!cpu_reg) return;

    using tp_new_t   = struct ggml_threadpool* (*)(struct ggml_threadpool_params*);
    using tp_free_t  = void (*)(struct ggml_threadpool*);
    using tp_pause_t = void (*)(struct ggml_threadpool*);

    auto* new_fn   = reinterpret_cast<tp_new_t>(ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_new"));
    auto* free_fn  = reinterpret_cast<tp_free_t>(ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_free"));
    auto* pause_fn = reinterpret_cast<tp_pause_t>(ggml_backend_reg_get_proc_address(cpu_reg, "ggml_threadpool_pause"));
    if (!new_fn || !free_fn) return;

    auto fill_mask = [](struct ggml_threadpool_params& p, const std::vector<int32_t>& ids) {
        std::memset(p.cpumask, 0, sizeof(p.cpumask));
        for (int32_t id : ids) {
#if defined(_WIN32)
            if (id >= 0 && id < 64 && id < GGML_MAX_N_THREADS) {
                p.cpumask[id] = true;
            }
#else
            if (id >= 0 && id < GGML_MAX_N_THREADS) {
                p.cpumask[id] = true;
            }
#endif
        }
    };

    const auto& wide_gen_ids =
        (static_cast<size_t>(tg) <= topo.all_phys_cpu_ids.size() && !topo.all_phys_cpu_ids.empty())
            ? topo.all_phys_cpu_ids
            : topo.all_allowed_cpu_ids;
    const auto& wide_batch_ids =
        (static_cast<size_t>(tb) <= topo.all_phys_cpu_ids.size() && !topo.all_phys_cpu_ids.empty())
            ? topo.all_phys_cpu_ids
            : topo.all_allowed_cpu_ids;

    struct ggml_threadpool_params tpp{};
    ggml_threadpool_params_init(&tpp, tg);
    tpp.strict_cpu = false;
    tpp.paused     = true;
    fill_mask(tpp, pin_gen ? target_big_ids : wide_gen_ids);

    struct ggml_threadpool_params tpp_batch{};
    ggml_threadpool_params_init(&tpp_batch, tb);
    tpp_batch.strict_cpu = false;
    tpp_batch.paused     = true;
    fill_mask(tpp_batch, pin_batch ? target_big_ids : wide_batch_ids);

    ggml_threadpool_t tp       = nullptr;
    ggml_threadpool_t tp_batch = nullptr;

    if (ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        tp = new_fn(&tpp);
        if (!tp) return;
        tp_batch = tp;
    } else {
        tp_batch = new_fn(&tpp_batch);
        if (!tp_batch) return;
        tp = new_fn(&tpp);
        if (!tp) {
            free_fn(tp_batch);
            return;
        }
    }

    llama_attach_threadpool(ctx->lctx, tp, tp_batch);
    ctx->threadpool          = tp;
    ctx->threadpool_batch    = tp_batch;
    ctx->threadpool_free_fn  = free_fn;
    ctx->threadpool_pause_fn = pause_fn;
#endif
}

enum ggml_type map_kv_type(int32_t kv_type) {
    switch (kv_type) {
        case INFER_KV_TYPE_F16:     return GGML_TYPE_F16;
        case INFER_KV_TYPE_BF16:    return GGML_TYPE_BF16;
        case INFER_KV_TYPE_Q8_0:    return GGML_TYPE_Q8_0;
        case INFER_KV_TYPE_Q4_0:    return GGML_TYPE_Q4_0;
        case INFER_KV_TYPE_DEFAULT:
        default:                    return GGML_TYPE_F16;
    }
}

int32_t read_model_meta_i32(struct llama_model* model, const std::string& key, int32_t fallback) {
    char buf[128] = {};
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) > 0) {
        char* endp = nullptr;
        long v = std::strtol(buf, &endp, 10);
        if (endp != buf && v > 0 && v <= INT32_MAX) {
            return static_cast<int32_t>(v);
        }
    }
    return fallback;
}

// Header-only GGUF model metadata & exact per-layer byte layout (zero tensor data allocation)
struct GgufModelMeta {
    std::string architecture;
    std::string quant_name;
    uint32_t    ftype               = 0;
    uint32_t    n_layer             = 0;
    uint32_t    n_ctx_train         = 0;
    uint32_t    n_embd              = 0;
    uint32_t    n_head              = 0;
    uint32_t    n_head_kv           = 0;
    uint32_t    head_dim_k          = 0;
    uint32_t    head_dim_v          = 0;
    uint32_t    sliding_window      = 0;
    uint32_t    vocab_size          = 0;
    uint32_t    n_expert            = 0;
    uint32_t    n_expert_used       = 0;
    int32_t     pooling_type        = 0;
    bool        is_encoder_only     = false;

    uint64_t    file_size_bytes      = 0;
    uint64_t    total_weight_bytes   = 0;
    uint64_t    token_embd_bytes     = 0;
    uint64_t    per_layer_embd_bytes = 0;
    uint64_t    output_weight_bytes  = 0;
    uint64_t    other_bytes          = 0;
    uint64_t    moe_expert_bytes     = 0;
    std::vector<uint64_t> layer_bytes;
    std::vector<uint64_t> layer_moe_expert_bytes;
};

uint32_t gguf_read_u32_any(const struct gguf_context* gctx, const char* key, uint32_t fallback) {
    if (!gctx || !key) return fallback;
    const int64_t kid = gguf_find_key(gctx, key);
    if (kid < 0) return fallback;
    switch (gguf_get_kv_type(gctx, kid)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8(gctx, kid);
        case GGUF_TYPE_INT8:   { int8_t v = gguf_get_val_i8(gctx, kid); return v > 0 ? static_cast<uint32_t>(v) : fallback; }
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(gctx, kid);
        case GGUF_TYPE_INT16:  { int16_t v = gguf_get_val_i16(gctx, kid); return v > 0 ? static_cast<uint32_t>(v) : fallback; }
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(gctx, kid);
        case GGUF_TYPE_INT32:  { int32_t v = gguf_get_val_i32(gctx, kid); return v > 0 ? static_cast<uint32_t>(v) : fallback; }
        case GGUF_TYPE_UINT64: { uint64_t v = gguf_get_val_u64(gctx, kid); return v <= UINT32_MAX ? static_cast<uint32_t>(v) : UINT32_MAX; }
        case GGUF_TYPE_INT64:  { int64_t v = gguf_get_val_i64(gctx, kid); return (v > 0 && v <= UINT32_MAX) ? static_cast<uint32_t>(v) : fallback; }
        case GGUF_TYPE_ARRAY: {
            // Some architectures store per-layer head_count_kv as an array; use maximum across layers
            const size_t n = gguf_get_arr_n(gctx, kid);
            if (n == 0) return fallback;
            const auto atype = gguf_get_arr_type(gctx, kid);
            const void* data = gguf_get_arr_data(gctx, kid);
            if (!data) return fallback;
            uint32_t best = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t v = 0;
                if (atype == GGUF_TYPE_UINT32)      v = static_cast<const uint32_t*>(data)[i];
                else if (atype == GGUF_TYPE_INT32)  { int32_t iv = static_cast<const int32_t*>(data)[i]; v = iv > 0 ? static_cast<uint32_t>(iv) : 0; }
                else if (atype == GGUF_TYPE_UINT64) v = static_cast<uint32_t>(std::min<uint64_t>(UINT32_MAX, static_cast<const uint64_t*>(data)[i]));
                if (v > best) best = v;
            }
            return best > 0 ? best : fallback;
        }
        default: return fallback;
    }
}

bool resolve_gguf_first_split_path(const char* path, std::string& resolved_out, std::string& err_out) {
    resolved_out.clear();
    if (!path || !*path) {
        err_out = "Null or empty GGUF path.";
        return false;
    }
    resolved_out = path;

    ScopedFile mf(open_file_utf8(path, "rb"));
    if (!mf) {
        return true; // Let caller's normal open/error path report missing file
    }
    struct gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx      = nullptr;
    std::unique_ptr<struct gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file_ptr(mf.get(), gparams), &gguf_free);
    if (!gctx) {
        return true; // Let caller's normal GGUF parser report invalid header
    }

    const uint32_t split_count = gguf_read_u32_any(gctx.get(), "split.count", 1);
    const uint32_t split_no    = gguf_read_u32_any(gctx.get(), "split.no", 0);
    if (split_count > 1 && split_no > 0) {
        char prefix_buf[4096] = {};
        char shard0_path[4096] = {};
        if (llama_split_prefix(prefix_buf, sizeof(prefix_buf), path,
                               static_cast<int32_t>(split_no), static_cast<int32_t>(split_count)) > 0 &&
            llama_split_path(shard0_path, sizeof(shard0_path), prefix_buf,
                             0, static_cast<int32_t>(split_count)) > 0) {
            ScopedFile s0(open_file_utf8(shard0_path, "rb"));
            if (s0) {
                resolved_out = shard0_path;
                return true;
            }
            err_out = "Split GGUF shard " + std::to_string(split_no + 1) + " of " + std::to_string(split_count) +
                      " cannot be loaded directly; missing first shard: " + std::string(shard0_path);
            return false;
        }
        err_out = "Split GGUF shard " + std::to_string(split_no + 1) + " of " + std::to_string(split_count) +
                  " cannot be loaded directly; please load the first shard (*-00001-of-*).";
        return false;
    }
    return true;
}

bool inspect_gguf_metadata(const char* path, GgufModelMeta& out, std::string& err_out) {
    out = GgufModelMeta{};
    if (!path || !*path) {
        err_out = "Null or empty GGUF path.";
        return false;
    }

    auto parse_shard_tensors = [&](const struct gguf_context* gctx, uint64_t shard_file_sz) {
        out.file_size_bytes += shard_file_sz;
        const int64_t n_tensors = gguf_get_n_tensors(gctx);
        for (int64_t ti = 0; ti < n_tensors; ++ti) {
            const char* tname = gguf_get_tensor_name(gctx, ti);
            const uint64_t tbytes = static_cast<uint64_t>(gguf_get_tensor_size(gctx, ti));
            out.total_weight_bytes += tbytes;
            if (!tname) {
                out.other_bytes += tbytes;
                continue;
            }
            if (std::strncmp(tname, "blk.", 4) == 0) {
                char* endp = nullptr;
                long idx = std::strtol(tname + 4, &endp, 10);
                if (endp && *endp == '.' && idx >= 0 && idx < 4096) {
                    if (static_cast<size_t>(idx) >= out.layer_bytes.size()) {
                        out.layer_bytes.resize(static_cast<size_t>(idx) + 1, 0);
                        out.layer_moe_expert_bytes.resize(static_cast<size_t>(idx) + 1, 0);
                    }
                    out.layer_bytes[static_cast<size_t>(idx)] += tbytes;
                    if (std::strstr(endp, "_exps") != nullptr) {
                        out.layer_moe_expert_bytes[static_cast<size_t>(idx)] += tbytes;
                        out.moe_expert_bytes += tbytes;
                    }
                    continue;
                }
            }
            if (std::strncmp(tname, "per_layer_token_embd", 20) == 0) {
                // Per-layer N-gram / PLE embedding tables (e.g. Qwen4 / Gemma-style) stay host-resident
                out.per_layer_embd_bytes += tbytes;
                out.token_embd_bytes     += tbytes;
            } else if (std::strncmp(tname, "token_embd", 10) == 0 || std::strncmp(tname, "position_embd", 13) == 0) {
                out.token_embd_bytes += tbytes;
            } else if (std::strncmp(tname, "output", 6) == 0) {
                out.output_weight_bytes += tbytes;
            } else {
                out.other_bytes += tbytes;
            }
        }
    };

    uint64_t primary_file_sz = 0;
    ScopedFile mf(open_file_utf8(path, "rb"));
    if (!mf || !file_size_64(mf.get(), primary_file_sz) || primary_file_sz == 0) {
        err_out = "Failed to open or read model file from path: " + std::string(path);
        return false;
    }

    struct gguf_init_params gparams{};
    gparams.no_alloc = true;
    gparams.ctx      = nullptr;

    std::unique_ptr<struct gguf_context, decltype(&gguf_free)> gctx(
        gguf_init_from_file_ptr(mf.get(), gparams), &gguf_free);
    if (!gctx) {
        err_out = "Invalid or unsupported GGUF file header: " + std::string(path);
        return false;
    }

    const int64_t arch_id = gguf_find_key(gctx.get(), "general.architecture");
    if (arch_id >= 0 && gguf_get_kv_type(gctx.get(), arch_id) == GGUF_TYPE_STRING) {
        const char* a = gguf_get_val_str(gctx.get(), arch_id);
        if (a) out.architecture = a;
    }
    if (out.architecture.empty()) {
        out.architecture = "llama";
    }

    out.ftype = gguf_read_u32_any(gctx.get(), "general.file_type", 0);
    const char* fn = llama_ftype_name(static_cast<enum llama_ftype>(out.ftype));
    out.quant_name = (fn && *fn) ? fn : "unknown";

    const std::string& arch = out.architecture;
    out.n_layer       = gguf_read_u32_any(gctx.get(), (arch + ".block_count").c_str(), 0);
    out.n_ctx_train   = gguf_read_u32_any(gctx.get(), (arch + ".context_length").c_str(), 0);
    out.n_embd        = gguf_read_u32_any(gctx.get(), (arch + ".embedding_length").c_str(), 0);
    out.n_head        = gguf_read_u32_any(gctx.get(), (arch + ".attention.head_count").c_str(), 0);
    out.n_head_kv     = gguf_read_u32_any(gctx.get(), (arch + ".attention.head_count_kv").c_str(), out.n_head);
    const uint32_t def_hd = (out.n_head > 0 && out.n_embd > 0) ? (out.n_embd / out.n_head) : 0;
    out.head_dim_k    = gguf_read_u32_any(gctx.get(), (arch + ".attention.key_length").c_str(), def_hd);
    out.head_dim_v    = gguf_read_u32_any(gctx.get(), (arch + ".attention.value_length").c_str(), out.head_dim_k);
    out.sliding_window= gguf_read_u32_any(gctx.get(), (arch + ".attention.sliding_window").c_str(), 0);
    out.n_expert      = gguf_read_u32_any(gctx.get(), (arch + ".expert_count").c_str(), 0);
    out.n_expert_used = gguf_read_u32_any(gctx.get(), (arch + ".expert_used_count").c_str(), 0);
    out.pooling_type  = static_cast<int32_t>(gguf_read_u32_any(gctx.get(), (arch + ".pooling_type").c_str(), 0));
    out.is_encoder_only = (arch == "bert" || arch == "nomic-bert" || arch == "jina-bert-v2" ||
                           arch == "t5encoder" || arch == "roberta" || arch == "neo-bert" ||
                           out.pooling_type > 0);

    const int64_t tok_id = gguf_find_key(gctx.get(), "tokenizer.ggml.tokens");
    if (tok_id >= 0 && gguf_get_kv_type(gctx.get(), tok_id) == GGUF_TYPE_ARRAY) {
        out.vocab_size = static_cast<uint32_t>(std::min<size_t>(gguf_get_arr_n(gctx.get(), tok_id), UINT32_MAX));
    }
    if (out.vocab_size == 0) {
        out.vocab_size = gguf_read_u32_any(gctx.get(), (arch + ".vocab_size").c_str(), 32000);
    }

    if (out.n_layer > 0) {
        out.layer_bytes.assign(out.n_layer, 0);
        out.layer_moe_expert_bytes.assign(out.n_layer, 0);
    }

    parse_shard_tensors(gctx.get(), primary_file_sz);

    // Handle multi-part split GGUF files (e.g. model-00001-of-00004.gguf)
    const uint32_t split_count = gguf_read_u32_any(gctx.get(), "split.count", 1);
    const uint32_t split_no    = gguf_read_u32_any(gctx.get(), "split.no", 0);
    if (split_count > 1 && split_count <= 256) {
        char prefix_buf[4096] = {};
        if (llama_split_prefix(prefix_buf, sizeof(prefix_buf), path,
                               static_cast<int32_t>(split_no), static_cast<int32_t>(split_count)) > 0) {
            for (uint32_t s = 0; s < split_count; ++s) {
                if (s == split_no) continue;
                char shard_path[4096] = {};
                if (llama_split_path(shard_path, sizeof(shard_path), prefix_buf,
                                     static_cast<int32_t>(s), static_cast<int32_t>(split_count)) <= 0) {
                    continue;
                }
                ScopedFile sf(open_file_utf8(shard_path, "rb"));
                uint64_t ssz = 0;
                if (!sf || !file_size_64(sf.get(), ssz)) continue;
                std::unique_ptr<struct gguf_context, decltype(&gguf_free)> sgctx(
                    gguf_init_from_file_ptr(sf.get(), gparams), &gguf_free);
                if (sgctx) {
                    parse_shard_tensors(sgctx.get(), ssz);
                }
            }
        }
    }

    if (out.n_layer == 0 && !out.layer_bytes.empty()) {
        out.n_layer = static_cast<uint32_t>(out.layer_bytes.size());
    }
    return true;
}

uint64_t calc_kv_bytes_per_layer_token(
    uint32_t n_head_kv,
    uint32_t head_dim_k,
    uint32_t head_dim_v,
    enum ggml_type type_k,
    enum ggml_type type_v
) {
    if (n_head_kv == 0 || head_dim_k == 0 || head_dim_v == 0) return 0;
    const uint64_t blck_k = std::max<uint64_t>(1, static_cast<uint64_t>(ggml_blck_size(type_k)));
    const uint64_t blck_v = std::max<uint64_t>(1, static_cast<uint64_t>(ggml_blck_size(type_v)));
    const uint64_t row_k  = (static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim_k) * static_cast<uint64_t>(ggml_type_size(type_k))) / blck_k;
    const uint64_t row_v  = (static_cast<uint64_t>(n_head_kv) * static_cast<uint64_t>(head_dim_v) * static_cast<uint64_t>(ggml_type_size(type_v))) / blck_v;
    return row_k + row_v;
}

uint64_t estimate_compute_scratch_bytes(
    const GgufModelMeta& meta,
    uint32_t n_ctx,
    uint32_t n_ubatch,
    bool flash_attn_on,
    bool single_output_logits
) {
    const uint64_t embd  = std::max<uint64_t>(meta.n_embd, 2048);
    const uint64_t ub    = std::max<uint64_t>(n_ubatch, 128);
    const uint64_t heads = std::max<uint64_t>(meta.n_head, 16);
    const uint64_t vocab = std::max<uint64_t>(meta.vocab_size, 32000);

    // Core activation / FFN intermediate scratchpad
    uint64_t act_bytes = ub * embd * 4ULL * 14ULL;

    // Output logits buffer in compute graph (n_outputs_max == 1 saves 300+ MiB on large vocabs!)
    uint64_t logit_bytes = (single_output_logits ? 1ULL : ub) * vocab * 4ULL;

    // Attention score matrix scratch: O(ub * ctx) when FA is OFF vs linear when FA is ON
    uint64_t attn_bytes = 0;
    if (!flash_attn_on) {
        attn_bytes = heads * ub * static_cast<uint64_t>(n_ctx) * 4ULL;
        // Clamp against pathological estimates on huge context sizes
        attn_bytes = std::min<uint64_t>(attn_bytes, 2048ULL * 1024ULL * 1024ULL);
    } else {
        attn_bytes = heads * ub * 128ULL * 4ULL;
    }

    uint64_t total = act_bytes + logit_bytes + attn_bytes;
    constexpr uint64_t MIN_SCRATCH = 64ULL * 1024ULL * 1024ULL;
    return std::max<uint64_t>(total, MIN_SCRATCH);
}

uint32_t pick_auto_tier_ctx(uint64_t total_vram, uint64_t free_sys_ram, bool gpu_enabled) {
    if (!gpu_enabled || total_vram == 0) {
        if (free_sys_ram >= (16000ULL * 1024ULL * 1024ULL)) return 8192;
        if (free_sys_ram >= (6000ULL * 1024ULL * 1024ULL))  return 4096;
        return 2048;
    }
    // Strictly monotonic VRAM tiers (fixes legacy bug where 8-12 GiB GPUs dropped to 4096)
    if (total_vram <= (4600ULL * 1024ULL * 1024ULL))  return 2048;
    if (total_vram <= (6500ULL * 1024ULL * 1024ULL))  return 4096;
    if (total_vram <= (14000ULL * 1024ULL * 1024ULL)) return 8192;
    return 16384;
}

uint64_t query_effective_vram_budget(
    const infer_model_params& mparams,
    uint64_t& out_total_vram,
    uint64_t& out_free_vram,
    std::string* out_primary_backend = nullptr
) {
    out_total_vram = 0;
    out_free_vram  = 0;
    const auto unique_devs = enumerate_unique_gpu_devices(mparams.backend_pref);
    if (unique_devs.empty()) {
        if (out_primary_backend) *out_primary_backend = "CPU";
        return 0;
    }
    if (out_primary_backend) {
        *out_primary_backend = dev_backend_name(unique_devs[0]);
    }

    bool has_custom_split = false;
    double split_weight_sum = 0.0;
    for (size_t i = 0; i < 128; ++i) {
        if (mparams.tensor_split[i] > 0.0f) {
            has_custom_split = true;
            split_weight_sum += static_cast<double>(mparams.tensor_split[i]);
        }
    }

    size_t dgpu_count = 0;
    for (ggml_backend_dev_t dev : unique_devs) {
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) dgpu_count++;
    }

    std::vector<uint64_t> dev_frees;
    std::vector<uint64_t> dev_totals;
    dev_frees.reserve(unique_devs.size());
    dev_totals.reserve(unique_devs.size());

    for (ggml_backend_dev_t dev : unique_devs) {
        size_t df = 0, dt = 0;
        ggml_backend_dev_memory(dev, &df, &dt);
        dev_frees.push_back(static_cast<uint64_t>(df));
        dev_totals.push_back(static_cast<uint64_t>(dt));
    }

    if (mparams.split_mode == 0) {
        size_t idx = (mparams.main_gpu >= 0 && static_cast<size_t>(mparams.main_gpu) < unique_devs.size())
                         ? static_cast<size_t>(mparams.main_gpu)
                         : 0;
        out_total_vram = dev_totals[idx];
        out_free_vram  = dev_frees[idx];
        const uint64_t headroom = compute_gpu_compute_headroom(dev_totals[idx]);
        return (dev_frees[idx] > headroom) ? (dev_frees[idx] - headroom) : 0;
    }

    if (has_custom_split && split_weight_sum > 0.0) {
        uint64_t usable_sum = 0;
        uint64_t split_bounded = UINT64_MAX;
        for (size_t idx = 0; idx < unique_devs.size() && idx < 128; ++idx) {
            double w = static_cast<double>(mparams.tensor_split[idx]);
            if (w > 0.0) {
                out_total_vram += dev_totals[idx];
                out_free_vram  += dev_frees[idx];
                const uint64_t hr = compute_gpu_compute_headroom(dev_totals[idx]);
                const uint64_t avail = (dev_frees[idx] > hr) ? (dev_frees[idx] - hr) : 0;
                double ratio = w / split_weight_sum;
                uint64_t dev_cap = static_cast<uint64_t>(static_cast<double>(avail) / ratio);
                split_bounded = std::min<uint64_t>(split_bounded, dev_cap);
                usable_sum += avail;
            }
        }
        return std::min<uint64_t>(usable_sum, split_bounded);
    }

    uint64_t usable_sum = 0;
    for (size_t idx = 0; idx < unique_devs.size(); ++idx) {
        auto dtype = ggml_backend_dev_type(unique_devs[idx]);
        if (dgpu_count > 0 && dtype != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        out_total_vram += dev_totals[idx];
        out_free_vram  += dev_frees[idx];
        const uint64_t hr = compute_gpu_compute_headroom(dev_totals[idx]);
        if (dev_frees[idx] > hr) {
            usable_sum += (dev_frees[idx] - hr);
        }
    }
    return usable_sum;
}

bool compute_gguf_plan_internal(
    const GgufModelMeta& meta,
    const infer_model_params& mparams,
    infer_gguf_plan& plan
) {
    std::memset(&plan, 0, sizeof(plan));
    plan.struct_size = sizeof(infer_gguf_plan);

    copy_cstr_trunc(plan.architecture, sizeof(plan.architecture), meta.architecture.c_str());
    copy_cstr_trunc(plan.quant_name, sizeof(plan.quant_name), meta.quant_name.c_str());
    plan.n_layer             = meta.n_layer;
    plan.n_ctx_train         = meta.n_ctx_train;
    plan.n_embd              = meta.n_embd;
    plan.n_head              = meta.n_head;
    plan.n_head_kv           = meta.n_head_kv;
    plan.vocab_size          = meta.vocab_size;
    plan.n_expert            = meta.n_expert;
    plan.n_expert_used       = meta.n_expert_used;
    plan.file_size_bytes     = meta.file_size_bytes;
    plan.total_weight_bytes  = meta.total_weight_bytes;
    plan.token_embd_bytes    = meta.token_embd_bytes;
    plan.output_weight_bytes = meta.output_weight_bytes;
    plan.moe_expert_bytes    = meta.moe_expert_bytes;

    uint64_t layer_sum = 0;
    for (uint64_t b : meta.layer_bytes) layer_sum += b;
    plan.avg_layer_bytes = (meta.n_layer > 0) ? (layer_sum / meta.n_layer) : 0;

    uint64_t ram_total = 0, ram_avail = 0;
    query_system_ram(ram_total, ram_avail);

    uint64_t total_vram = 0, free_vram = 0;
    std::string backend_name;
    const uint64_t gpu_budget_base = query_effective_vram_budget(mparams, total_vram, free_vram, &backend_name);

    const bool want_cpu_only = (mparams.n_gpu_layers == 0 || mparams.backend_pref == INFER_BACKEND_CPU);
    const bool has_gpu       = (!want_cpu_only && total_vram > 0);
    const bool explicit_gpu_requested =
        mparams.strict_gpu ||
        (mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < 999) ||
        (mparams.backend_pref != INFER_BACKEND_AUTO && mparams.backend_pref != INFER_BACKEND_CPU);

    if (explicit_gpu_requested && !has_gpu) {
        plan.can_load = false;
        copy_cstr_trunc(plan.reason, sizeof(plan.reason),
                        "GPU acceleration explicitly requested, but no compatible GPU backend/device is available.");
        return true;
    }

    // Resolve target KV types & Flash Attention based on profile & explicit settings
    int32_t kv_k = (mparams.kv_type_k == INFER_KV_TYPE_DEFAULT) ? INFER_KV_TYPE_F16 : mparams.kv_type_k;
    int32_t kv_v = (mparams.kv_type_v == INFER_KV_TYPE_DEFAULT) ? INFER_KV_TYPE_F16 : mparams.kv_type_v;
    bool fa_on = (mparams.flash_attn_mode != INFER_FLASH_ATTN_DISABLED) || mparams.flash_attn;
    if (kv_v == INFER_KV_TYPE_Q8_0 || kv_v == INFER_KV_TYPE_Q4_0) {
        fa_on = true; // Quantized V cache requires Flash Attention in llama.cpp
    }

    uint32_t target_ctx = (mparams.requested_ctx > 0)
        ? mparams.requested_ctx
        : pick_auto_tier_ctx(total_vram, ram_avail, has_gpu);
    if (meta.n_ctx_train > 0 && target_ctx > meta.n_ctx_train) {
        if (mparams.requested_ctx > 0 && !mparams.allow_ctx_reduction) {
            plan.can_load = false;
            std::string r = "Requested context (" + std::to_string(mparams.requested_ctx) +
                            ") exceeds model training context (" + std::to_string(meta.n_ctx_train) + ").";
            copy_cstr_trunc(plan.reason, sizeof(plan.reason), r.c_str());
            return true;
        }
        target_ctx = meta.n_ctx_train;
    }
    target_ctx = std::max<uint32_t>(target_ctx, 256u);

    const uint32_t eff_ubatch = std::min<uint32_t>(
        target_ctx,
        (mparams.n_ubatch > 0) ? mparams.n_ubatch : DEFAULT_UBATCH_CAP
    );
    const bool single_logits = !meta.is_encoder_only;
    const bool is_moe = (meta.n_expert > 1 && meta.moe_expert_bytes > 0);
    bool use_moe_cpu = mparams.moe_cpu_experts;
    bool offload_kqv = (mparams.offload_kqv != 0);

    // Helper to evaluate backward GPU layer packing matching llama-model.cpp:
    // output.weight offloads FIRST (ngl >= 1), then blk.(N-1) down to blk.0.
    struct PackResult {
        int32_t  gpu_layers         = 0;
        uint64_t gpu_weights        = 0;
        uint64_t gpu_kv             = 0;
        uint64_t gpu_compute        = 0;
        uint64_t cpu_weights        = 0;
        uint64_t cpu_kv             = 0;
        bool     fits_full_gpu      = false;
    };

    auto evaluate_pack = [&](uint32_t ctx_len, int32_t tk_enum, int32_t tv_enum, bool fa, bool moe_cpu, bool kqv_gpu) -> PackResult {
        PackResult pr{};
        const enum ggml_type tk = map_kv_type(tk_enum);
        const enum ggml_type tv = map_kv_type(tv_enum);
        const uint64_t bpt = calc_kv_bytes_per_layer_token(meta.n_head_kv, meta.head_dim_k, meta.head_dim_v, tk, tv);
        const uint32_t eff_kv_ctx = (meta.sliding_window > 0 && meta.sliding_window < ctx_len)
            ? ctx_len // Conservative unless pure SWA; llama.cpp allocates full unless swa_full=false
            : ctx_len;
        const uint64_t kv_per_layer = static_cast<uint64_t>(eff_kv_ctx) * bpt;
        const uint64_t scratch = estimate_compute_scratch_bytes(meta, ctx_len, std::min(ctx_len, eff_ubatch), fa, single_logits);

        if (!has_gpu || gpu_budget_base <= scratch) {
            pr.gpu_layers  = 0;
            pr.cpu_weights = meta.total_weight_bytes;
            pr.cpu_kv      = static_cast<uint64_t>(meta.n_layer) * kv_per_layer;
            return pr;
        }

        pr.gpu_compute = scratch;
        const uint64_t vram_for_weights_and_kv = gpu_budget_base - scratch;
        const bool auto_ngl = (mparams.n_gpu_layers < 0 || mparams.n_gpu_layers >= 999);
        const int32_t max_ngl_allowed = auto_ngl
            ? static_cast<int32_t>(meta.n_layer) + 1
            : std::min<int32_t>(mparams.n_gpu_layers, static_cast<int32_t>(meta.n_layer) + 1);

        uint64_t used_vram = 0;
        int32_t placed = 0;

        // Layer index n_layer (output.weight + output_norm) is offloaded FIRST
        if (max_ngl_allowed >= 1 && used_vram + meta.output_weight_bytes <= vram_for_weights_and_kv) {
            used_vram      += meta.output_weight_bytes;
            pr.gpu_weights += meta.output_weight_bytes;
            placed = 1;

            // Pack transformer layers backwards from n_layer - 1 down to 0
            for (int32_t li = static_cast<int32_t>(meta.n_layer) - 1; li >= 0 && placed < max_ngl_allowed; --li) {
                const size_t uli = static_cast<size_t>(li);
                uint64_t lbytes = (uli < meta.layer_bytes.size() && meta.layer_bytes[uli] > 0)
                    ? meta.layer_bytes[uli]
                    : plan.avg_layer_bytes;
                if (moe_cpu && uli < meta.layer_moe_expert_bytes.size()) {
                    lbytes = (lbytes > meta.layer_moe_expert_bytes[uli]) ? (lbytes - meta.layer_moe_expert_bytes[uli]) : 0;
                }
                const uint64_t lkv = kqv_gpu ? kv_per_layer : 0;
                if (used_vram + lbytes + lkv <= vram_for_weights_and_kv) {
                    used_vram      += lbytes + lkv;
                    pr.gpu_weights += lbytes;
                    pr.gpu_kv      += lkv;
                    placed++;
                } else {
                    break;
                }
            }
        }

        pr.gpu_layers = placed;
        pr.fits_full_gpu = (placed >= static_cast<int32_t>(meta.n_layer) + 1);
        pr.cpu_weights = (meta.total_weight_bytes > pr.gpu_weights) ? (meta.total_weight_bytes - pr.gpu_weights) : 0;
        const uint64_t total_kv = static_cast<uint64_t>(meta.n_layer) * kv_per_layer;
        pr.cpu_kv = (total_kv > pr.gpu_kv) ? (total_kv - pr.gpu_kv) : 0;
        return pr;
    };

    PackResult best = evaluate_pack(target_ctx, kv_k, kv_v, fa_on, use_moe_cpu, offload_kqv);

    // Profile-driven optimization:
    // - MAX_SPEED / BALANCED: if F16 KV caused spilling a few layers to CPU, try Q8_0 KV + FA
    //   because keeping 100% of layers on GPU is 1.5x-3x faster than spilling to CPU!
    if (has_gpu && !best.fits_full_gpu &&
        (mparams.profile == INFER_PROFILE_MAX_SPEED || mparams.profile == INFER_PROFILE_BALANCED) &&
        mparams.kv_type_k == INFER_KV_TYPE_DEFAULT && mparams.kv_type_v == INFER_KV_TYPE_DEFAULT &&
        mparams.flash_attn_mode != INFER_FLASH_ATTN_DISABLED) {
        PackResult q8_try = evaluate_pack(target_ctx, INFER_KV_TYPE_Q8_0, INFER_KV_TYPE_Q8_0, true, use_moe_cpu, offload_kqv);
        if (q8_try.gpu_layers > best.gpu_layers) {
            kv_k  = INFER_KV_TYPE_Q8_0;
            kv_v  = INFER_KV_TYPE_Q8_0;
            fa_on = true;
            best  = q8_try;
        }
    }

    // - MAX_MODEL_SIZE: prioritize Q8_0 -> Q4_0 KV, MoE CPU expert offloading, and CPU KV if needed
    if (has_gpu && mparams.profile == INFER_PROFILE_MAX_MODEL_SIZE) {
        if (mparams.kv_type_k == INFER_KV_TYPE_DEFAULT && mparams.kv_type_v == INFER_KV_TYPE_DEFAULT &&
            mparams.flash_attn_mode != INFER_FLASH_ATTN_DISABLED) {
            kv_k  = INFER_KV_TYPE_Q8_0;
            kv_v  = INFER_KV_TYPE_Q8_0;
            fa_on = true;
            best  = evaluate_pack(target_ctx, kv_k, kv_v, fa_on, use_moe_cpu, offload_kqv);
            if (!best.fits_full_gpu) {
                PackResult q4_try = evaluate_pack(target_ctx, INFER_KV_TYPE_Q4_0, INFER_KV_TYPE_Q4_0, true, use_moe_cpu, offload_kqv);
                if (q4_try.gpu_layers > best.gpu_layers) {
                    kv_k = INFER_KV_TYPE_Q4_0;
                    kv_v = INFER_KV_TYPE_Q4_0;
                    best = q4_try;
                }
            }
        }
        if (is_moe && !best.fits_full_gpu && !use_moe_cpu) {
            PackResult moe_try = evaluate_pack(target_ctx, kv_k, kv_v, fa_on, true, offload_kqv);
            if (moe_try.gpu_layers > best.gpu_layers) {
                use_moe_cpu = true;
                best        = moe_try;
            }
        }
        if (!best.fits_full_gpu && mparams.offload_kqv < 0) {
            PackResult cpu_kv_try = evaluate_pack(target_ctx, kv_k, kv_v, fa_on, use_moe_cpu, false);
            if (cpu_kv_try.gpu_layers > best.gpu_layers + 1) {
                offload_kqv = false;
                best        = cpu_kv_try;
            }
        }
    }

    // If auto/reducible context and we didn't fit KV cache in RAM, shrink context cleanly
    const uint64_t cpu_headroom = (ram_avail > 0)
        ? std::clamp<uint64_t>(ram_avail / 8, 256ULL * 1024ULL * 1024ULL, 1024ULL * 1024ULL * 1024ULL)
        : (512ULL * 1024ULL * 1024ULL);

    auto check_ram_fit = [&](const PackResult& pr) -> bool {
        if (ram_avail == 0 && ram_total == 0) return true; // Unknown OS RAM
        const uint64_t cpu_scratch = (pr.fits_full_gpu) ? (64ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
        const uint64_t mandatory_ram = pr.cpu_kv + cpu_scratch +
            ((!mparams.use_mmap || mparams.use_mlock) ? pr.cpu_weights : 0);
        if (ram_avail > cpu_headroom && mandatory_ram > (ram_avail - cpu_headroom)) {
            return false;
        }
        // Even with mmap, total resident CPU weights + KV shouldn't exceed total physical RAM
        if (ram_total > 0 && (pr.cpu_weights + pr.cpu_kv) > (ram_total * 95ULL / 100ULL)) {
            return false;
        }
        return true;
    };

    while (!check_ram_fit(best) && target_ctx > 256 && (mparams.requested_ctx == 0 || mparams.allow_ctx_reduction)) {
        target_ctx = std::max<uint32_t>(256u, target_ctx / 2);
        best = evaluate_pack(target_ctx, kv_k, kv_v, fa_on, use_moe_cpu, offload_kqv);
    }

    const bool ram_ok = check_ram_fit(best);
    const uint64_t cpu_scratch_est = best.fits_full_gpu ? (64ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);

    plan.est_kv_cache_bytes          = best.gpu_kv + best.cpu_kv;
    plan.est_compute_bytes           = best.gpu_compute;
    plan.est_vram_required_bytes     = best.gpu_weights + best.gpu_kv + best.gpu_compute;
    plan.est_ram_required_bytes      = best.cpu_weights + best.cpu_kv + cpu_scratch_est;
    plan.recommended_gpu_layers      = best.gpu_layers;
    plan.recommended_ctx             = target_ctx;
    plan.recommended_kv_type_k       = kv_k;
    plan.recommended_kv_type_v       = kv_v;
    plan.recommended_flash_attn      = fa_on;
    plan.recommended_moe_cpu_experts = use_moe_cpu;
    plan.fits_full_gpu               = has_gpu && best.fits_full_gpu && ram_ok;
    plan.fits_hybrid                 = has_gpu && (best.gpu_layers > 0) && !best.fits_full_gpu && ram_ok;
    plan.fits_cpu                    = (ram_total == 0) ||
                                       ((meta.total_weight_bytes + plan.est_kv_cache_bytes) <= (ram_total * 95ULL / 100ULL) &&
                                        ((mparams.use_mmap && !mparams.use_mlock) ||
                                         (ram_avail > cpu_headroom && (meta.total_weight_bytes + plan.est_kv_cache_bytes) <= (ram_avail - cpu_headroom))));

    if (!ram_ok) {
        plan.can_load = false;
        std::string r = "Insufficient system RAM: model requires ~" +
                        std::to_string(plan.est_ram_required_bytes / (1024ULL * 1024ULL)) +
                        " MiB RAM, available " +
                        std::to_string(ram_avail / (1024ULL * 1024ULL)) + " MiB (total " +
                        std::to_string(ram_total / (1024ULL * 1024ULL)) + " MiB).";
        copy_cstr_trunc(plan.reason, sizeof(plan.reason), r.c_str());
    } else if (mparams.strict_gpu && best.gpu_layers == 0) {
        plan.can_load = false;
        std::string r = "Strict GPU mode failed: 0 layers fit in free VRAM (" +
                        std::to_string(free_vram / (1024ULL * 1024ULL)) + " MiB free on " + backend_name + ").";
        copy_cstr_trunc(plan.reason, sizeof(plan.reason), r.c_str());
    } else {
        plan.can_load = true;
        std::string r;
        if (plan.fits_full_gpu) {
            r = "Full GPU residency on " + backend_name + " (" + std::to_string(best.gpu_layers) + "/" +
                std::to_string(meta.n_layer + 1) + " layers, ~" +
                std::to_string(plan.est_vram_required_bytes / (1024ULL * 1024ULL)) + " MiB VRAM" +
                (use_moe_cpu ? ", MoE experts on CPU RAM" : "") + ").";
        } else if (plan.fits_hybrid) {
            r = "Hybrid GPU/CPU on " + backend_name + " (" + std::to_string(best.gpu_layers) + "/" +
                std::to_string(meta.n_layer + 1) + " layers on GPU, ~" +
                std::to_string(plan.est_vram_required_bytes / (1024ULL * 1024ULL)) + " MiB VRAM + ~" +
                std::to_string(plan.est_ram_required_bytes / (1024ULL * 1024ULL)) + " MiB RAM).";
        } else {
            r = "CPU-only execution (~" +
                std::to_string(plan.est_ram_required_bytes / (1024ULL * 1024ULL)) + " MiB RAM).";
        }
        copy_cstr_trunc(plan.reason, sizeof(plan.reason), r.c_str());
    }
    return true;
}

uint32_t calculate_safe_n_ctx(
    struct llama_model* model,
    uint32_t requested_ctx,
    int32_t n_gpu_layers,
    enum ggml_type type_k,
    enum ggml_type type_v,
    const infer_model_params* mparams_opt = nullptr
) {
    constexpr uint32_t CONSERVATIVE_FALLBACK_CTX = 512;

    if (!model) {
        return (requested_ctx > 0) ? std::min<uint32_t>(requested_ctx, CONSERVATIVE_FALLBACK_CTX) : CONSERVATIVE_FALLBACK_CTX;
    }

    uint32_t max_train = static_cast<uint32_t>(llama_model_n_ctx_train(model));
    infer_model_params mp = mparams_opt ? *mparams_opt : make_default_model_params();

    uint64_t total_vram = 0, free_vram = 0;
    const uint64_t usable_vram_after_base = query_effective_vram_budget(mp, total_vram, free_vram);
    uint64_t free_sys_ram = query_system_free_ram();

    const bool gpu_enabled = (total_vram > 0 && n_gpu_layers != 0 && mp.backend_pref != INFER_BACKEND_CPU);
    uint32_t auto_tier_ctx = pick_auto_tier_ctx(total_vram, free_sys_ram, gpu_enabled);

    uint32_t target_ctx = (requested_ctx > 0) ? requested_ctx : auto_tier_ctx;
    if (max_train > 0) {
        target_ctx = std::min<uint32_t>(target_ctx, max_train);
    }

    const uint32_t fallback_ctx = std::min<uint32_t>(target_ctx, CONSERVATIVE_FALLBACK_CTX);

    int32_t n_layer   = llama_model_n_layer(model);
    int32_t n_head_kv = llama_model_n_head_kv(model);
    int32_t n_head    = llama_model_n_head(model);
    int32_t n_embd    = llama_model_n_embd(model);

    if (n_head <= 0 || n_layer <= 0 || n_head_kv <= 0 || n_embd <= 0) {
        return fallback_ctx;
    }

    int32_t default_head_dim = n_embd / n_head;
    int32_t head_dim_k = default_head_dim;
    int32_t head_dim_v = default_head_dim;

    char arch_buf[64] = {};
    if (llama_model_meta_val_str(model, "general.architecture", arch_buf, sizeof(arch_buf)) > 0) {
        std::string arch(arch_buf);
        head_dim_k = read_model_meta_i32(model, arch + ".attention.key_length", default_head_dim);
        head_dim_v = read_model_meta_i32(model, arch + ".attention.value_length", head_dim_k);
    }

    const uint64_t bytes_per_layer_token = calc_kv_bytes_per_layer_token(
        static_cast<uint32_t>(n_head_kv),
        static_cast<uint32_t>(head_dim_k),
        static_cast<uint32_t>(head_dim_v),
        type_k, type_v
    );

    if (bytes_per_layer_token == 0) {
        return fallback_ctx;
    }

    // Account for output.weight taking 1 slot in n_gpu_layers
    const int32_t gpu_kv_layers = (gpu_enabled && mp.offload_kqv != 0)
        ? ((n_gpu_layers < 0) ? n_layer : std::min<int32_t>(std::max<int32_t>(0, n_gpu_layers - 1), n_layer))
        : 0;
    const int32_t cpu_kv_layers = n_layer - gpu_kv_layers;

    if (gpu_kv_layers == 0 && free_sys_ram == 0) return fallback_ctx;
    if (gpu_kv_layers > 0 && free_vram == 0 && free_sys_ram == 0) return fallback_ctx;

    const uint64_t cpu_headroom = (free_sys_ram > 0)
        ? std::clamp<uint64_t>(free_sys_ram / 8, 256ULL * 1024ULL * 1024ULL, 1024ULL * 1024ULL * 1024ULL)
        : (1024ULL * 1024ULL * 1024ULL);

    // Reserve minimal compute scratch on top of base driver headroom (model weights are already loaded in VRAM here!)
    const uint64_t post_load_scratch = 160ULL * 1024ULL * 1024ULL;
    uint64_t max_tokens_gpu = UINT64_MAX;
    if (gpu_kv_layers > 0 && free_vram > 0) {
        if (usable_vram_after_base <= post_load_scratch) {
            max_tokens_gpu = 0;
        } else {
            const uint64_t avail_vram = usable_vram_after_base - post_load_scratch;
            const uint64_t gpu_bpt = static_cast<uint64_t>(gpu_kv_layers) * bytes_per_layer_token;
            max_tokens_gpu = avail_vram / gpu_bpt;
        }
    }

    uint64_t max_tokens_cpu = UINT64_MAX;
    if (cpu_kv_layers > 0 && free_sys_ram > 0) {
        if (free_sys_ram <= cpu_headroom) {
            max_tokens_cpu = 0;
        } else {
            const uint64_t avail_ram = free_sys_ram - cpu_headroom;
            const uint64_t cpu_bpt = static_cast<uint64_t>(cpu_kv_layers) * bytes_per_layer_token;
            max_tokens_cpu = avail_ram / cpu_bpt;
        }
    } else if (gpu_kv_layers > 0 && free_vram == 0 && free_sys_ram > 0) {
        if (free_sys_ram <= cpu_headroom) {
            max_tokens_cpu = 0;
        } else {
            const uint64_t avail_ram = free_sys_ram - cpu_headroom;
            const uint64_t total_bpt = static_cast<uint64_t>(n_layer) * bytes_per_layer_token;
            max_tokens_cpu = avail_ram / total_bpt;
        }
    }

    const uint64_t max_tokens_64 = std::min<uint64_t>(max_tokens_gpu, max_tokens_cpu);
    const uint32_t safe_tokens = (max_tokens_64 > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(max_tokens_64);

    return std::min<uint32_t>(target_ctx, safe_tokens);
}



template <typename T, typename = void>
struct has_flash_attn_bool : std::false_type {};

template <typename T>
struct has_flash_attn_bool<T, std::void_t<decltype(std::declval<T&>().flash_attn = true)>> : std::true_type {};

template <typename T, typename = void>
struct has_flash_attn_type : std::false_type {};

template <typename T>
struct has_flash_attn_type<T, std::void_t<decltype(std::declval<T&>().flash_attn_type)>> : std::true_type {};

template <typename T, typename = void>
struct has_n_outputs_max : std::false_type {};

template <typename T>
struct has_n_outputs_max<T, std::void_t<decltype(std::declval<T&>().n_outputs_max = 1u)>> : std::true_type {};

template <typename T, typename = void>
struct has_tensor_buft_overrides : std::false_type {};

template <typename T>
struct has_tensor_buft_overrides<T, std::void_t<decltype(std::declval<T&>().tensor_buft_overrides)>> : std::true_type {};

template <typename T, typename = void>
struct has_model_devices : std::false_type {};

template <typename T>
struct has_model_devices<T, std::void_t<decltype(std::declval<T&>().devices)>> : std::true_type {};

template <typename CtxParams = struct llama_context_params>
void apply_flash_attn_mode_param(CtxParams& ctx_params, int32_t fa_mode) {
    if constexpr (has_flash_attn_type<CtxParams>::value) {
        using FaEnum = decltype(ctx_params.flash_attn_type);
        if (fa_mode == INFER_FLASH_ATTN_DISABLED) {
            ctx_params.flash_attn_type = static_cast<FaEnum>(0); // LLAMA_FLASH_ATTN_TYPE_DISABLED
        } else if (fa_mode == INFER_FLASH_ATTN_ENABLED) {
            ctx_params.flash_attn_type = static_cast<FaEnum>(1); // LLAMA_FLASH_ATTN_TYPE_ENABLED
        } else {
            ctx_params.flash_attn_type = static_cast<FaEnum>(-1); // LLAMA_FLASH_ATTN_TYPE_AUTO
        }
    } else if constexpr (has_flash_attn_bool<CtxParams>::value) {
        ctx_params.flash_attn = (fa_mode != INFER_FLASH_ATTN_DISABLED);
    } else {
        (void)ctx_params;
        (void)fa_mode;
    }
}

template <typename T, typename = void>
struct has_moe_cache_size : std::false_type {};

template <typename T>
struct has_moe_cache_size<T, std::void_t<decltype(std::declval<T&>().moe_cache_size)>> : std::true_type {};

template <typename CtxParams = struct llama_context_params>
void apply_n_outputs_max_param(CtxParams& ctx_params, uint32_t max_out) {
    if constexpr (has_n_outputs_max<CtxParams>::value) {
        ctx_params.n_outputs_max = max_out;
    } else {
        (void)ctx_params;
        (void)max_out;
    }
}

template <typename CtxParams = struct llama_context_params>
void apply_moe_cache_size_param(CtxParams& ctx_params, size_t cache_bytes) {
    if constexpr (has_moe_cache_size<CtxParams>::value) {
        ctx_params.moe_cache_size      = cache_bytes;
        ctx_params.moe_cache_cpu_share = 0.0f;
    } else {
        (void)ctx_params;
        (void)cache_bytes;
    }
}

template <typename T, typename = void>
struct has_model_use_mmap : std::false_type {};

template <typename T>
struct has_model_use_mmap<T, std::void_t<decltype(std::declval<T&>().use_mmap = true)>> : std::true_type {};

template <typename T, typename = void>
struct has_model_use_mlock : std::false_type {};

template <typename T>
struct has_model_use_mlock<T, std::void_t<decltype(std::declval<T&>().use_mlock = true)>> : std::true_type {};

template <typename T, typename = void>
struct has_model_load_mode : std::false_type {};

template <typename T>
struct has_model_load_mode<T, std::void_t<decltype(std::declval<T&>().load_mode)>> : std::true_type {};

template <typename ModelParams = struct llama_model_params>
void apply_model_load_params(ModelParams& llama_mparams, bool use_mmap, bool use_mlock) {
    if constexpr (has_model_use_mmap<ModelParams>::value) {
        llama_mparams.use_mmap = use_mmap;
    }
    if constexpr (has_model_use_mlock<ModelParams>::value) {
        llama_mparams.use_mlock = use_mlock;
    }
    if constexpr (has_model_load_mode<ModelParams>::value) {
        using ModeEnum = decltype(llama_mparams.load_mode);
        if (use_mmap && use_mlock) {
            llama_mparams.load_mode = static_cast<ModeEnum>(3); // LLAMA_LOAD_MODE_MMAP_MLOCK
        } else if (use_mlock) {
            llama_mparams.load_mode = static_cast<ModeEnum>(2); // LLAMA_LOAD_MODE_MLOCK
        } else if (use_mmap) {
            llama_mparams.load_mode = static_cast<ModeEnum>(1); // LLAMA_LOAD_MODE_MMAP
        } else {
            llama_mparams.load_mode = static_cast<ModeEnum>(0); // LLAMA_LOAD_MODE_NONE
        }
    }
}

using UniqueSampler = std::unique_ptr<struct llama_sampler, decltype(&llama_sampler_free)>;

UniqueSampler create_sampler(
    const infer_sampler_params& params_in,
    struct llama_model* model,
    uint32_t n_ctx,
    const std::string& grammar_gbnf,
    std::string& err_out,
    struct llama_sampler** penalty_smpl_out = nullptr
) {
    if (penalty_smpl_out) *penalty_smpl_out = nullptr;

    infer_sampler_params params = params_in;
    if (std::isnan(params.temperature) || std::isinf(params.temperature)) {
        err_out = "Invalid temperature parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }
    if (params.temperature < 0.0f) {
        params.temperature = 0.0f;
    }
    if (std::isnan(params.top_p) || std::isinf(params.top_p) || params.top_p < 0.0f || params.top_p > 1.0f) {
        err_out = "Invalid top_p parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }
    if (std::isnan(params.min_p) || std::isinf(params.min_p) || params.min_p < 0.0f || params.min_p > 1.0f) {
        err_out = "Invalid min_p parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }
    if (std::isnan(params.repeat_penalty) || std::isinf(params.repeat_penalty) || params.repeat_penalty < 0.0f) {
        err_out = "Invalid repeat_penalty parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }
    if (std::isnan(params.dry_multiplier) || std::isinf(params.dry_multiplier) || params.dry_multiplier < 0.0f) {
        err_out = "Invalid dry_multiplier parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }
    if (std::isnan(params.dry_base) || std::isinf(params.dry_base) || params.dry_base < 0.0f) {
        err_out = "Invalid dry_base parameter.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }

    struct llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    UniqueSampler chain(llama_sampler_chain_init(sparams), &llama_sampler_free);
    if (!chain) {
        err_out = "Failed to allocate sampler chain.";
        return UniqueSampler(nullptr, &llama_sampler_free);
    }

    auto add_sampler_checked = [&](struct llama_sampler* s, const char* name) -> bool {
        if (!s) {
            err_out = std::string("Failed to initialize sampler stage: ") + name;
            if (penalty_smpl_out) *penalty_smpl_out = nullptr;
            return false;
        }
        llama_sampler_chain_add(chain.get(), s);
        return true;
    };

    const struct llama_vocab* vocab = model ? llama_model_get_vocab(model) : nullptr;

    if (params.repeat_penalty > 0.0f && params.repeat_penalty != 1.0f && vocab) {
        const int32_t max_window = (n_ctx > 0) ? static_cast<int32_t>(std::min<uint32_t>(n_ctx, 65536u)) : 4096;
        int32_t last_n = (params.repeat_last_n <= 0) ? 64 : params.repeat_last_n;
        last_n = std::min(last_n, max_window);
        int32_t n_vocab = llama_vocab_n_tokens(vocab);
        struct llama_sampler* psmpl = llama_sampler_init_penalties(n_vocab, last_n, params.repeat_penalty, 0.0f, 0.0f);
        if (psmpl) {
            llama_sampler_chain_add(chain.get(), psmpl);
            if (penalty_smpl_out) *penalty_smpl_out = psmpl;
        }
    }

    if (params.dry_multiplier > 0.0f && vocab) {
        const int32_t max_window = (n_ctx > 0) ? static_cast<int32_t>(std::min<uint32_t>(n_ctx, 65536u)) : 4096;
        const float d_base = (params.dry_base > 0.0f) ? params.dry_base : 1.75f;
        const int32_t d_allow = (params.dry_allowed_length > 0) ? params.dry_allowed_length : 2;
        int32_t d_last_n = (params.dry_penalty_last_n <= 0) ? max_window : std::min(params.dry_penalty_last_n, max_window);
        static const char* kDryBreakers[4] = { "\n", ":", "\"", "*" };
        if (!add_sampler_checked(
                llama_sampler_init_dry(vocab, params.dry_multiplier, d_base, d_allow, d_last_n, kDryBreakers, 4),
                "dry")) {
            return UniqueSampler(nullptr, &llama_sampler_free);
        }
    }

    if (!grammar_gbnf.empty() && vocab) {
        struct llama_sampler* gsampler = llama_sampler_init_grammar(vocab, grammar_gbnf.c_str(), "root");
        if (gsampler) {
            llama_sampler_chain_add(chain.get(), gsampler);
        } else {
            err_out = "Failed to parse grammar rules.";
            if (penalty_smpl_out) *penalty_smpl_out = nullptr;
            return UniqueSampler(nullptr, &llama_sampler_free);
        }
    }

    if (params.top_k > 0) {
        if (!add_sampler_checked(llama_sampler_init_top_k(params.top_k), "top_k")) {
            return UniqueSampler(nullptr, &llama_sampler_free);
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            if (!add_sampler_checked(llama_sampler_init_top_p(params.top_p, 1), "top_p")) {
                return UniqueSampler(nullptr, &llama_sampler_free);
            }
        }
        if (params.min_p > 0.0f && params.min_p < 1.0f) {
            if (!add_sampler_checked(llama_sampler_init_min_p(params.min_p, 1), "min_p")) {
                return UniqueSampler(nullptr, &llama_sampler_free);
            }
        }
    } else {
        // When top_k is disabled, apply min_p before top_p to prune the 128K-256K vocab prior to sorting
        if (params.min_p > 0.0f && params.min_p < 1.0f) {
            if (!add_sampler_checked(llama_sampler_init_min_p(params.min_p, 1), "min_p")) {
                return UniqueSampler(nullptr, &llama_sampler_free);
            }
        }
        if (params.top_p > 0.0f && params.top_p < 1.0f) {
            if (!add_sampler_checked(llama_sampler_init_top_p(params.top_p, 1), "top_p")) {
                return UniqueSampler(nullptr, &llama_sampler_free);
            }
        }
    }

    if (params.temperature > 0.0f) {
        if (!add_sampler_checked(llama_sampler_init_temp(params.temperature), "temp") ||
            !add_sampler_checked(llama_sampler_init_dist(params.seed ? params.seed : LLAMA_DEFAULT_SEED), "dist")) {
            return UniqueSampler(nullptr, &llama_sampler_free);
        }
    } else {
        if (!add_sampler_checked(llama_sampler_init_greedy(), "greedy")) {
            return UniqueSampler(nullptr, &llama_sampler_free);
        }
    }

    return chain;
}

bool render_chat_template_with_fallback(
    infer_ctx* ctx,
    const std::vector<struct llama_chat_message>& llama_msgs,
    std::string& out_rendered,
    bool add_ass = true
) {
    const char* model_tmpl = llama_model_chat_template(ctx->model, nullptr);
    const char* active_tmpl = !ctx->custom_chat_template.empty()
                                  ? ctx->custom_chat_template.c_str()
                                  : model_tmpl;

    auto try_apply = [&](const char* tmpl) -> bool {
        if (!tmpl || !*tmpl) return false;
        int alloc_size = llama_chat_apply_template(tmpl, llama_msgs.data(), llama_msgs.size(), add_ass, nullptr, 0);
        if (alloc_size <= 0) return false;
        std::vector<char> buf(static_cast<size_t>(alloc_size) + 1, '\0');
        int written = llama_chat_apply_template(tmpl, llama_msgs.data(), llama_msgs.size(), add_ass, buf.data(), static_cast<int32_t>(buf.size()));
        if (written < 0) return false;
        out_rendered.assign(buf.data(), static_cast<size_t>(written));
        return true;
    };

    if (try_apply(active_tmpl)) {
        return true;
    }

    if (try_apply("chatml")) {
        return true;
    }

    std::string tmpl_name = active_tmpl ? active_tmpl : "<none>";
    if (tmpl_name.size() > 64) {
        tmpl_name = tmpl_name.substr(0, 64) + "...";
    }
    ctx->set_error("Chat template formatting failed for template: '" + tmpl_name + "'");
    return false;
}

int compute_system_keep_tokens(
    infer_ctx* ctx,
    const struct llama_vocab* vocab,
    const std::vector<struct llama_chat_message>& llama_msgs,
    bool add_bos
) {
    size_t sys_count = 0;
    while (sys_count < llama_msgs.size() &&
           (std::strcmp(llama_msgs[sys_count].role, "system") == 0 ||
            std::strcmp(llama_msgs[sys_count].role, "developer") == 0)) {
        sys_count++;
    }
    if (sys_count == 0) return 0;

    std::vector<struct llama_chat_message> sys_msgs(
        llama_msgs.begin(), llama_msgs.begin() + static_cast<std::ptrdiff_t>(sys_count));
    std::string sys_formatted;
    // Pass add_ass=false so n_keep counts exact system tokens without trailing assistant header
    if (render_chat_template_with_fallback(ctx, sys_msgs, sys_formatted, false)) {
        int32_t sys_toks = 0;
        if (tokenize_checked(vocab, sys_formatted.c_str(), sys_formatted.size(), add_bos, true, nullptr, &sys_toks) && sys_toks > 0) {
            return std::min<int>(sys_toks, static_cast<int>(ctx->n_ctx) / 2);
        }
    }
    return 0;
}

bool ensure_reusable_batch(infer_ctx* ctx, int32_t cap) {
    if (!ctx || cap <= 0) return false;
    if (ctx->reusable_batch_cap >= cap && ctx->reusable_batch.token && ctx->reusable_batch.pos &&
        ctx->reusable_batch.n_seq_id && ctx->reusable_batch.seq_id && ctx->reusable_batch.logits) {
        return true;
    }
    if (ctx->reusable_batch_cap > 0) {
        llama_batch_free(ctx->reusable_batch);
        ctx->reusable_batch = llama_batch{};
        ctx->reusable_batch_cap = 0;
    }
    struct llama_batch b = llama_batch_init(cap, 0, 1);
    if (!b.token || !b.pos || !b.n_seq_id || !b.seq_id || !b.logits) {
        llama_batch_free(b);
        return false;
    }
    for (int32_t k = 0; k < cap; ++k) {
        if (!b.seq_id[k]) {
            llama_batch_free(b);
            return false;
        }
    }
    ctx->reusable_batch     = b;
    ctx->reusable_batch_cap = cap;
    return true;
}

bool validate_chat_messages(infer_ctx* ctx, const infer_chat_msg* msgs, size_t num_msgs) {
    for (size_t i = 0; i < num_msgs; ++i) {
        if (!msgs[i].role || !msgs[i].content) {
            ctx->set_error("Message role or content cannot be null.");
            return false;
        }
        if (!is_valid_role(msgs[i].role)) {
            ctx->set_error("Invalid message role (allowed: system, user, assistant, tool, developer).");
            return false;
        }
    }
    return true;
}

void free_draft_resources_locked(infer_ctx* ctx) {
    if (!ctx) return;
    if (ctx->draft_batch_cap > 0) {
        llama_batch_free(ctx->draft_batch);
        ctx->draft_batch     = llama_batch{};
        ctx->draft_batch_cap = 0;
    }
    if (ctx->draft_sampler) {
        llama_sampler_free(ctx->draft_sampler);
        ctx->draft_sampler = nullptr;
    }
    if (ctx->draft_lctx) {
        llama_free(ctx->draft_lctx);
        ctx->draft_lctx = nullptr;
    }
    if (ctx->draft_model) {
        llama_model_free(ctx->draft_model);
        ctx->draft_model = nullptr;
    }
    ctx->draft_n_ctx = 0;
    ctx->draft_kv_tokens.clear();
}

void free_loras_locked(infer_ctx* ctx) {
    if (!ctx) return;
    if (ctx->lctx && !ctx->loras.empty()) {
        (void)llama_set_adapters_lora(ctx->lctx, nullptr, 0, nullptr);
    }
    for (auto& lora : ctx->loras) {
        if (lora.adapter) {
            llama_adapter_lora_free(lora.adapter);
            lora.adapter = nullptr;
        }
    }
    ctx->loras.clear();
}

bool apply_loras_to_lctx_locked(infer_ctx* ctx) {
    if (!ctx || !ctx->lctx) return false;
    if (ctx->loras.empty()) {
        return llama_set_adapters_lora(ctx->lctx, nullptr, 0, nullptr) >= 0;
    }
    std::vector<struct llama_adapter_lora*> adapters;
    std::vector<float> scales;
    adapters.reserve(ctx->loras.size());
    scales.reserve(ctx->loras.size());
    for (const auto& l : ctx->loras) {
        adapters.push_back(l.adapter);
        scales.push_back(l.scale);
    }
    return llama_set_adapters_lora(ctx->lctx, adapters.data(), adapters.size(), scales.data()) >= 0;
}

bool ensure_target_ctx_caps_locked(infer_ctx* ctx, uint32_t min_outputs_max, uint32_t min_seq_max) {
    if (!ctx || !ctx->model || !ctx->lctx) return false;
    const uint32_t cur_seq_max = llama_n_seq_max(ctx->lctx);
    if (ctx->n_outputs_max_active >= min_outputs_max && cur_seq_max >= min_seq_max) {
        return true;
    }
    const uint32_t new_out_max = std::max<uint32_t>(ctx->n_outputs_max_active, std::max<uint32_t>(16u, min_outputs_max));
    const uint32_t new_seq_max = std::max<uint32_t>(cur_seq_max, min_seq_max);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = ctx->n_ctx;
    cparams.n_batch         = std::max<uint32_t>(1u, ctx->n_batch_active);
    cparams.n_ubatch        = std::max<uint32_t>(1u, ctx->n_ubatch_active);
    cparams.n_seq_max       = new_seq_max;
    cparams.kv_unified      = true;
    cparams.type_k          = map_kv_type(ctx->loaded_model_params.kv_type_k);
    cparams.type_v          = map_kv_type(ctx->loaded_model_params.kv_type_v);
    cparams.n_threads       = std::max<int32_t>(1, ctx->n_threads_active);
    cparams.n_threads_batch = std::max<int32_t>(1, ctx->n_threads_batch_active);
    cparams.offload_kqv     = (ctx->loaded_model_params.offload_kqv != 0);
    cparams.no_perf         = !ctx->loaded_model_params.enable_perf;
    apply_flash_attn_mode_param(cparams, ctx->loaded_model_params.flash_attn_mode);
    apply_n_outputs_max_param(cparams, new_out_max);

    struct llama_context* new_lctx = llama_init_from_model(ctx->model, cparams);
    if (!new_lctx) {
        return false;
    }
    detach_and_free_threadpools_locked(ctx);
    llama_free(ctx->lctx);
    ctx->lctx = new_lctx;
    llama_set_abort_callback(ctx->lctx, internal_abort_cb, ctx);
    ctx->n_outputs_max_active = new_out_max;
    ctx->active_kv_tokens.clear();
    ctx->n_past.store(0, std::memory_order_relaxed);
    ctx->n_keep = 0;
    ctx->kv_shifted = false;
    (void)apply_loras_to_lctx_locked(ctx);

    const int32_t ml = llama_model_n_layer(ctx->model);
    const bool is_full_gpu = (ctx->loaded_gpu_layers != 0 && ctx->backend_name != "CPU" &&
                              ml > 0 && (ctx->loaded_gpu_layers > ml || ctx->loaded_gpu_layers < 0));
    attach_optimal_threadpools_locked(ctx, is_full_gpu);
    return true;
}

void free_model_resources_locked(infer_ctx* ctx) {
    detach_and_free_threadpools_locked(ctx);
    free_draft_resources_locked(ctx);
    free_loras_locked(ctx);
    if (ctx->reusable_batch_cap > 0) {
        llama_batch_free(ctx->reusable_batch);
        ctx->reusable_batch     = llama_batch{};
        ctx->reusable_batch_cap = 0;
    }
    if (ctx->sampler) {
        llama_sampler_free(ctx->sampler);
        ctx->sampler      = nullptr;
        ctx->penalty_smpl = nullptr;
    }
    if (ctx->lctx) {
        llama_free(ctx->lctx);
        ctx->lctx = nullptr;
    }
    ctx->shared_model.reset();
    ctx->model = nullptr;
    ctx->prompt_lookup_enabled  = false;
    ctx->special_lookup.clear();
    ctx->model_fingerprint      = 0;
    ctx->n_ctx                  = 0;
    ctx->n_keep                 = 0;
    ctx->kv_shifted             = false;
    ctx->n_past.store(0, std::memory_order_relaxed);
    ctx->chat_history.clear();
    ctx->active_kv_tokens.clear();
    ctx->loaded_model_path.clear();
    ctx->loaded_model_params    = make_default_model_params();
    ctx->loaded_gpu_layers      = 0;
    ctx->n_batch_active         = 0;
    ctx->n_ubatch_active        = 0;
    ctx->n_threads_active       = 0;
    ctx->n_threads_batch_active = 0;
    ctx->flash_attn_active      = false;
    ctx->model_size_bytes       = 0;
    ctx->kv_cache_bytes_est     = 0;
    ctx->backend_name           = "CPU";
    ctx->n_outputs_max_active   = 1;
}

bool ensure_draft_batch(infer_ctx* ctx, int32_t cap) {
    if (!ctx || cap <= 0) return false;
    if (ctx->draft_batch_cap >= cap && ctx->draft_batch.token && ctx->draft_batch.pos &&
        ctx->draft_batch.n_seq_id && ctx->draft_batch.seq_id && ctx->draft_batch.logits) {
        return true;
    }
    if (ctx->draft_batch_cap > 0) {
        llama_batch_free(ctx->draft_batch);
        ctx->draft_batch = llama_batch{};
        ctx->draft_batch_cap = 0;
    }
    struct llama_batch b = llama_batch_init(cap, 0, 1);
    if (!b.token || !b.pos || !b.n_seq_id || !b.seq_id || !b.logits) {
        llama_batch_free(b);
        return false;
    }
    for (int32_t k = 0; k < cap; ++k) {
        if (!b.seq_id[k]) {
            llama_batch_free(b);
            return false;
        }
    }
    ctx->draft_batch     = b;
    ctx->draft_batch_cap = cap;
    return true;
}

// Synchronizes draft KV cache to target's active_kv_tokens + tail_tok, then drafts up to max_draft tokens.
bool draft_speculate_tokens(
    infer_ctx* ctx,
    llama_token tail_tok,
    int32_t max_draft,
    std::vector<llama_token>& out_drafts
) {
    out_drafts.clear();
    if (!ctx || !ctx->draft_lctx || !ctx->draft_model || !ctx->draft_sampler || max_draft <= 0) {
        return false;
    }
    const size_t total_sync = ctx->active_kv_tokens.size() + 1;
    if (total_sync + static_cast<size_t>(max_draft) + 2 >= static_cast<size_t>(ctx->draft_n_ctx)) {
        return false;
    }
    const int32_t db_cap = static_cast<int32_t>(llama_n_batch(ctx->draft_lctx));
    if (db_cap <= 0 || !ensure_draft_batch(ctx, db_cap)) {
        return false;
    }

    // Find common prefix between draft_kv_tokens and [active_kv_tokens..., tail_tok]
    size_t prefix = 0;
    const size_t bound = std::min(ctx->draft_kv_tokens.size(), ctx->active_kv_tokens.size());
    while (prefix < bound && ctx->draft_kv_tokens[prefix] == ctx->active_kv_tokens[prefix]) {
        prefix++;
    }
    if (prefix == ctx->active_kv_tokens.size() &&
        ctx->draft_kv_tokens.size() > prefix &&
        ctx->draft_kv_tokens[prefix] == tail_tok) {
        prefix++;
    }
    // Keep at least 1 token to re-evaluate logits if exact full match
    if (prefix == total_sync && prefix > 0) {
        prefix--;
    }

    if (prefix < ctx->draft_kv_tokens.size()) {
        if (!llama_memory_seq_rm(llama_get_memory(ctx->draft_lctx), 0, static_cast<int>(prefix), -1)) {
            llama_memory_clear(llama_get_memory(ctx->draft_lctx), false);
            prefix = 0;
        }
        ctx->draft_kv_tokens.resize(prefix);
    }

    struct llama_batch& db = ctx->draft_batch;
    // Prefill missing tokens into draft_lctx
    for (size_t pos = prefix; pos < total_sync; ) {
        if (ctx->abort_flag.load(std::memory_order_relaxed)) return false;
        const int32_t chunk = std::min<int32_t>(db_cap, static_cast<int32_t>(total_sync - pos));
        db.n_tokens = chunk;
        for (int32_t j = 0; j < chunk; ++j) {
            const size_t idx = pos + static_cast<size_t>(j);
            const llama_token tk = (idx < ctx->active_kv_tokens.size()) ? ctx->active_kv_tokens[idx] : tail_tok;
            db.token[j]     = tk;
            db.pos[j]       = static_cast<llama_pos>(idx);
            db.n_seq_id[j]  = 1;
            db.seq_id[j][0] = 0;
            db.logits[j]    = (idx == total_sync - 1);
            ctx->draft_kv_tokens.push_back(tk);
        }
        if (llama_decode(ctx->draft_lctx, db) != 0) {
            llama_memory_clear(llama_get_memory(ctx->draft_lctx), false);
            ctx->draft_kv_tokens.clear();
            return false;
        }
        pos += static_cast<size_t>(chunk);
    }

    const struct llama_vocab* dv = llama_model_get_vocab(ctx->draft_model);
    int32_t d_cur = static_cast<int32_t>(total_sync);
    llama_sampler_reset(ctx->draft_sampler);

    for (int32_t k = 0; k < max_draft; ++k) {
        if (ctx->abort_flag.load(std::memory_order_relaxed)) break;
        const llama_token d_tok = llama_sampler_sample(ctx->draft_sampler, ctx->draft_lctx, -1);
        if (dv && llama_vocab_is_eog(dv, d_tok)) {
            break;
        }
        out_drafts.push_back(d_tok);
        if (k + 1 < max_draft) {
            db.token[0]     = d_tok;
            db.pos[0]       = static_cast<llama_pos>(d_cur);
            db.n_seq_id[0]  = 1;
            db.seq_id[0][0] = 0;
            db.logits[0]    = true;
            db.n_tokens     = 1;
            if (llama_decode(ctx->draft_lctx, db) != 0) {
                break;
            }
            ctx->draft_kv_tokens.push_back(d_tok);
            d_cur++;
        }
    }
    return !out_drafts.empty();
}

bool prompt_lookup_speculate(
    const infer_ctx* ctx,
    llama_token last_tok,
    int32_t max_draft,
    std::vector<llama_token>& out_drafts
) {
    out_drafts.clear();
    if (!ctx || !ctx->prompt_lookup_enabled || max_draft <= 0) return false;
    const auto& hist = ctx->active_kv_tokens;
    const size_t n = hist.size();
    const int32_t ng_min = std::clamp<int32_t>(ctx->prompt_lookup_ngram_min, 1, 8);
    const int32_t ng_max = std::clamp<int32_t>(ctx->prompt_lookup_ngram_max, ng_min, 16);
    if (n < static_cast<size_t>(ng_min)) return false;

    const struct llama_vocab* vocab = ctx->model ? llama_model_get_vocab(ctx->model) : nullptr;

    // Match longest suffix [hist[n-(ng-1) .. n-1], last_tok] earlier in hist
    for (int32_t ng = ng_max; ng >= ng_min; --ng) {
        if (n < static_cast<size_t>(ng)) continue;
        const size_t prefix_len = static_cast<size_t>(ng - 1);
        for (size_t i = n - 1; i >= prefix_len; --i) {
            if (hist[i] != last_tok) {
                if (i == prefix_len) break;
                continue;
            }
            bool match = true;
            for (size_t k = 0; k < prefix_len; ++k) {
                if (hist[i - prefix_len + k] != hist[n - prefix_len + k]) {
                    match = false;
                    break;
                }
            }
            if (match && i + 1 < n) {
                const size_t avail = n - (i + 1);
                const size_t take = std::min<size_t>(avail, static_cast<size_t>(max_draft));
                out_drafts.reserve(take);
                for (size_t t = 0; t < take; ++t) {
                    const llama_token tok = hist[i + 1 + t];
                    if (vocab && llama_vocab_is_eog(vocab, tok)) break;
                    out_drafts.push_back(tok);
                }
                if (!out_drafts.empty()) {
                    return true;
                }
            }
            if (i == prefix_len) break;
        }
    }
    return false;
}

bool execute_decode(
    infer_ctx* ctx,
    const std::vector<llama_token>& prompt_tokens,
    bool append_to_existing_past,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data,
    std::string* out_generated_text = nullptr
) {
    if (out_generated_text) out_generated_text->clear();
    ThreadpoolPauseGuard tp_pause_guard{ctx};

    const double t_call_start = monotonic_ms();
    ctx->last_prompt_eval_ms  = 0.0;
    ctx->last_eval_ms         = 0.0;
    ctx->last_ttft_ms         = 0.0;
    ctx->last_total_gen_ms    = 0.0;
    ctx->last_prompt_tokens   = 0;
    ctx->last_eval_tokens     = 0;

    const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
    const int effective_batch_cap = static_cast<int>(llama_n_batch(ctx->lctx));
    size_t prefix_len = 0;

    if (append_to_existing_past) {
        const size_t current_past_sz = static_cast<size_t>(std::max(0, ctx->n_past.load(std::memory_order_relaxed)));
        const size_t kv_bound = std::min(ctx->active_kv_tokens.size(), current_past_sz);

        while (prefix_len < kv_bound &&
               prefix_len < prompt_tokens.size() &&
               ctx->active_kv_tokens[prefix_len] == prompt_tokens[prefix_len]) {
            prefix_len++;
        }

        if (prefix_len == prompt_tokens.size() && prefix_len > 0) {
            prefix_len--;
        }

        const size_t tokens_to_add = prompt_tokens.size() - prefix_len;
        if (tokens_to_add >= static_cast<size_t>(ctx->n_ctx)) {
            ctx->set_error("Prompt tokens exceed context capacity.");
            return false;
        }

        if (prefix_len < current_past_sz || prefix_len < ctx->active_kv_tokens.size()) {
            if (!safe_kv_seq_rm(ctx, 0, static_cast<int>(prefix_len), -1)) {
                prefix_len = 0;
            } else {
                ctx->active_kv_tokens.resize(prefix_len);
                ctx->n_past.store(static_cast<int>(prefix_len), std::memory_order_relaxed);
            }
        }

        int current_past = ctx->n_past.load(std::memory_order_relaxed);
        const size_t actual_tokens_to_add = prompt_tokens.size() - prefix_len;

        while (static_cast<uint64_t>(current_past) + actual_tokens_to_add >= static_cast<uint64_t>(ctx->n_ctx)) {
            if (!llama_memory_can_shift(llama_get_memory(ctx->lctx))) {
                ctx->set_error("Context full and KV cache does not support shifting.");
                return false;
            }
            int keep_budget = (ctx->n_keep > 0) ? ctx->n_keep : 64;
            int n_keep = std::min<int>(keep_budget, static_cast<int>(ctx->n_ctx) / 4);
            if (n_keep <= 0) n_keep = 1;
            if (static_cast<int>(ctx->n_ctx) <= n_keep + 1) {
                ctx->set_error("Context capacity too small for shift management.");
                return false;
            }
            if (static_cast<uint64_t>(n_keep) + actual_tokens_to_add >= static_cast<uint64_t>(ctx->n_ctx)) {
                ctx->set_error("Prompt does not fit in context even after shifting.");
                return false;
            }
            int64_t needed_64 = static_cast<int64_t>(current_past) + static_cast<int64_t>(actual_tokens_to_add) -
                                static_cast<int64_t>(ctx->n_ctx) + 16;
            int needed = (needed_64 > static_cast<int64_t>(ctx->n_ctx))
                             ? static_cast<int>(ctx->n_ctx)
                             : static_cast<int>(std::max<int64_t>(1, needed_64));
            int n_discard = std::max(needed, (static_cast<int>(ctx->n_ctx) - n_keep) / 2);
            if (current_past - n_discard <= n_keep) {
                n_discard = current_past - n_keep;
            }
            if (n_discard <= 0) {
                ctx->set_error("Prompt does not fit in context even after shifting.");
                return false;
            }
            if (!safe_kv_seq_rm(ctx, 0, n_keep, n_keep + n_discard)) {
                ctx->set_error("KV sequence shift refused by memory architecture.");
                return false;
            }
            llama_memory_seq_add(llama_get_memory(ctx->lctx), 0, n_keep + n_discard, current_past, -n_discard);
            current_past -= n_discard;
            ctx->kv_shifted = true;

            if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_keep + n_discard)) {
                ctx->active_kv_tokens.erase(
                    ctx->active_kv_tokens.begin() + n_keep,
                    ctx->active_kv_tokens.begin() + n_keep + n_discard
                );
            } else if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_keep)) {
                ctx->active_kv_tokens.resize(static_cast<size_t>(n_keep));
            }

            ctx->n_past.store(current_past, std::memory_order_relaxed);
        }
    } else {
        if (prompt_tokens.size() >= static_cast<size_t>(ctx->n_ctx)) {
            ctx->set_error("Prompt tokens exceed context capacity.");
            return false;
        }
        invalidate_kv(ctx);
    }

    if (ctx->sampler) {
        llama_sampler_reset(ctx->sampler);
    }

    if (ctx->penalty_smpl && !prompt_tokens.empty()) {
        const int32_t max_window = (ctx->n_ctx > 0) ? static_cast<int32_t>(std::min<uint32_t>(ctx->n_ctx, 65536u)) : 4096;
        int32_t last_n = (ctx->sampler_params.repeat_last_n <= 0) ? 64 : ctx->sampler_params.repeat_last_n;
        last_n = std::min(last_n, max_window);
        const size_t window = static_cast<size_t>(std::max<int32_t>(1, last_n));
        const size_t start_idx = (prompt_tokens.size() > window) ? (prompt_tokens.size() - window) : 0;
        for (size_t i = start_idx; i < prompt_tokens.size(); ++i) {
            llama_sampler_accept(ctx->penalty_smpl, prompt_tokens[i]);
        }
    }

    int start_past = append_to_existing_past ? ctx->n_past.load(std::memory_order_relaxed) : 0;

    if (start_past == 0 && ctx->n_keep <= 0) {
        ctx->n_keep = std::min<int>(static_cast<int>(prompt_tokens.size()), static_cast<int>(ctx->n_ctx) / 4);
    }

    const size_t delta_size = prompt_tokens.size() - prefix_len;
    const llama_token* delta_ptr = prompt_tokens.data() + prefix_len;

    if (static_cast<uint64_t>(start_past) + delta_size >= static_cast<uint64_t>(ctx->n_ctx)) {
        ctx->set_error("Prompt tokens exceed context capacity.");
        return false;
    }

    if (effective_batch_cap <= 0 || !ensure_reusable_batch(ctx, effective_batch_cap)) {
        ctx->set_error("Failed to prepare reusable llama_batch buffers.");
        return false;
    }

    struct llama_batch& batch = ctx->reusable_batch;
    PrefillRollbackGuard prefill_guard{ctx, start_past, false};

    const double t_prefill_start = monotonic_ms();
    if (delta_size > 0) {
        for (size_t i = 0; i < delta_size; ) {
            if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                ctx->set_error("Generation aborted during prompt prefill.");
                return false;
            }

            const int chunk = std::min<int>(effective_batch_cap, static_cast<int>(delta_size - i));
            batch.n_tokens = chunk;

            for (int j = 0; j < chunk; ++j) {
                const size_t idx   = i + static_cast<size_t>(j);
                batch.token[j]     = delta_ptr[idx];
                batch.pos[j]       = static_cast<llama_pos>(start_past + static_cast<int>(idx));
                batch.n_seq_id[j]  = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j]    = (idx == delta_size - 1);
            }

            if (llama_decode(ctx->lctx, batch) != 0) {
                ctx->set_error("llama_decode failed during prompt prefill.");
                return false;
            }

            i += static_cast<size_t>(chunk);
        }

        ctx->active_kv_tokens.insert(ctx->active_kv_tokens.end(), delta_ptr, delta_ptr + delta_size);
    }
    const double t_prefill_end = monotonic_ms();
    ctx->last_prompt_eval_ms = t_prefill_end - t_prefill_start;
    ctx->last_prompt_tokens  = static_cast<uint32_t>(std::min<size_t>(delta_size, UINT32_MAX));

    prefill_guard.completed = true;

    const int prefill_end_past = start_past + static_cast<int>(delta_size);
    int n_cur = prefill_end_past;
    ctx->n_past.store(n_cur, std::memory_order_relaxed);

    std::vector<std::string> active_stops;
    {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        active_stops = ctx->stop_words;
    }

    StreamOutputBuffer out_buf(callback, user_data, active_stops);
    std::vector<char> piece_buf(256);

    std::vector<std::pair<int, size_t>> tok_log;
    size_t cum_bytes = 0;
    const bool track_stops = !active_stops.empty();
    bool rolled_back = false;

    int32_t generated_tokens  = 0;
    const int32_t default_cap = static_cast<int32_t>(std::min<uint32_t>(ctx->n_ctx, static_cast<uint32_t>(INT32_MAX)));
    const int32_t token_limit = (max_tokens > 0) ? max_tokens : default_cap;
    bool execution_success = true;
    double t_first_tok = 0.0;
    bool   have_first_tok = false;
    bool   has_pending_tok = false;
    llama_token pending_tok = LLAMA_TOKEN_NULL;
    const bool use_draft_model = (ctx->draft_lctx != nullptr &&
                                  ctx->draft_model != nullptr &&
                                  ctx->draft_sampler != nullptr &&
                                  ctx->n_draft_max > 0);
    const bool use_prompt_lookup = (!use_draft_model &&
                                    ctx->prompt_lookup_enabled &&
                                    ctx->prompt_lookup_draft_max > 0);
    const bool mem_supports_rollback =
        ctx->model && ctx->lctx &&
        !llama_model_is_recurrent(ctx->model) &&
        !llama_model_is_hybrid(ctx->model) &&
        llama_memory_can_shift(llama_get_memory(ctx->lctx));
    const bool use_speculative = (mem_supports_rollback &&
                                  (use_draft_model || use_prompt_lookup) &&
                                  ctx->n_outputs_max_active >= 2u &&
                                  ctx->grammar_gbnf.empty());
    std::vector<llama_token> draft_toks;

    auto rollback_stop_tokens = [&](size_t stop_byte_offset) {
        for (const auto& e : tok_log) {
            if (e.second > stop_byte_offset) {
                if (safe_kv_seq_rm(ctx, 0, e.first, -1)) {
                    n_cur = e.first;
                    if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_cur)) {
                        ctx->active_kv_tokens.resize(static_cast<size_t>(n_cur));
                    }
                    ctx->n_past.store(n_cur, std::memory_order_relaxed);
                } else {
                    n_cur = 0;
                }
                rolled_back = true;
                break;
            }
        }
    };

    while (generated_tokens < token_limit) {
        if (ctx->abort_flag.load(std::memory_order_relaxed)) {
            ctx->set_error("Generation aborted by caller.");
            execution_success = false;
            break;
        }

        if (n_cur >= static_cast<int>(ctx->n_ctx) - 4) {
            if (!llama_memory_can_shift(llama_get_memory(ctx->lctx))) {
                ctx->set_error("Context exhausted and KV cache does not support shifting.");
                execution_success = false;
                break;
            }

            int keep_budget = (ctx->n_keep > 0) ? ctx->n_keep : 64;
            int n_keep = std::min<int>(keep_budget, static_cast<int>(ctx->n_ctx) / 4);
            if (n_keep <= 0) n_keep = 1;
            int n_discard = (static_cast<int>(ctx->n_ctx) - n_keep) / 2;
            if (n_discard <= 0) n_discard = 1;

            if (!safe_kv_seq_rm(ctx, 0, n_keep, n_keep + n_discard)) {
                ctx->set_error("Context shift refused by memory architecture.");
                n_cur = 0;
                execution_success = false;
                break;
            }
            llama_memory_seq_add(llama_get_memory(ctx->lctx), 0, n_keep + n_discard, n_cur, -n_discard);
            n_cur -= n_discard;
            ctx->kv_shifted = true;

            if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_keep + n_discard)) {
                ctx->active_kv_tokens.erase(
                    ctx->active_kv_tokens.begin() + n_keep,
                    ctx->active_kv_tokens.begin() + n_keep + n_discard
                );
            } else if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_keep)) {
                ctx->active_kv_tokens.resize(static_cast<size_t>(n_keep));
            }

            if (track_stops) {
                std::vector<std::pair<int, size_t>> new_tok_log;
                new_tok_log.reserve(tok_log.size());
                for (const auto& e : tok_log) {
                    if (e.first < n_keep) {
                        new_tok_log.push_back(e);
                    } else if (e.first >= n_keep + n_discard) {
                        new_tok_log.emplace_back(e.first - n_discard, e.second);
                    }
                }
                tok_log = std::move(new_tok_log);
            }

            ctx->n_past.store(n_cur, std::memory_order_relaxed);
        }

        llama_token new_token_id = LLAMA_TOKEN_NULL;
        if (has_pending_tok) {
            new_token_id    = pending_tok;
            has_pending_tok = false;
        } else {
            new_token_id = llama_sampler_sample(ctx->sampler, ctx->lctx, -1);
        }

        auto emit_token = [&](llama_token tok, bool& out_halted) -> bool {
            out_halted = false;
            int n_chars = llama_token_to_piece(vocab, tok, piece_buf.data(), static_cast<int32_t>(piece_buf.size() - 1), 0, false);
            if (n_chars < 0) {
                if (n_chars == INT32_MIN) {
                    ctx->set_error("Token piece length overflow.");
                    execution_success = false;
                    return false;
                }
                piece_buf.resize(static_cast<size_t>(-n_chars) + 2);
                n_chars = llama_token_to_piece(vocab, tok, piece_buf.data(), static_cast<int32_t>(piece_buf.size() - 1), 0, false);
                if (n_chars < 0) {
                    ctx->set_error("Token piece translation failed repeatedly.");
                    execution_success = false;
                    return false;
                }
            }

            if (!have_first_tok) {
                t_first_tok = monotonic_ms();
                have_first_tok = true;
                ctx->last_ttft_ms = t_first_tok - t_call_start;
            }

            if (n_chars > 0) {
                piece_buf[static_cast<size_t>(n_chars)] = '\0';
                cum_bytes += static_cast<size_t>(n_chars);
                if (out_generated_text) {
                    out_generated_text->append(piece_buf.data(), static_cast<size_t>(n_chars));
                }

                if (!out_buf.append_and_flush(piece_buf.data(), static_cast<size_t>(n_chars))) {
                    if (out_buf.user_aborted()) {
                        ctx->abort_flag.store(true, std::memory_order_release);
                        ctx->set_error("Generation halted by stream callback.");
                        execution_success = false;
                    }
                    out_halted = true;
                }
            }
            generated_tokens++;
            return true;
        };

        auto append_term_if_needed = [&]() {
            if (append_to_existing_past && n_cur > 0 && !out_buf.user_aborted() && n_cur < static_cast<int>(ctx->n_ctx)) {
                llama_token term_token = llama_vocab_eot(vocab);
                if (term_token == LLAMA_TOKEN_NULL) {
                    term_token = llama_vocab_eos(vocab);
                }
                if (term_token != LLAMA_TOKEN_NULL) {
                    batch.token[0]     = term_token;
                    batch.pos[0]       = static_cast<llama_pos>(n_cur);
                    batch.n_seq_id[0]  = 1;
                    batch.seq_id[0][0] = 0;
                    batch.logits[0]    = false;
                    batch.n_tokens     = 1;
                    if (llama_decode(ctx->lctx, batch) == 0) {
                        ctx->active_kv_tokens.push_back(term_token);
                        n_cur++;
                    }
                }
            }
        };

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            if (append_to_existing_past && n_cur > 0 && n_cur < static_cast<int>(ctx->n_ctx)) {
                batch.token[0]     = new_token_id;
                batch.pos[0]       = static_cast<llama_pos>(n_cur);
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = false;
                batch.n_tokens     = 1;
                if (llama_decode(ctx->lctx, batch) == 0) {
                    ctx->active_kv_tokens.push_back(new_token_id);
                    n_cur++;
                }
            }
            break;
        }

        bool halted_by_stop_or_abort = false;
        if (!emit_token(new_token_id, halted_by_stop_or_abort)) {
            break;
        }
        if (halted_by_stop_or_abort) {
            if (out_buf.hit_stop() && track_stops && !rolled_back) {
                rollback_stop_tokens(out_buf.stop_offset());
            }
            append_term_if_needed();
            break;
        }

        // Avoid wasted logits computation / double llama_decode on the final token at token_limit
        if (generated_tokens >= token_limit) {
            if (append_to_existing_past && n_cur < static_cast<int>(ctx->n_ctx)) {
                llama_token term_token = llama_vocab_eot(vocab);
                if (term_token == LLAMA_TOKEN_NULL) {
                    term_token = llama_vocab_eos(vocab);
                }
                const bool can_append_term = (term_token != LLAMA_TOKEN_NULL) &&
                                             (effective_batch_cap >= 2) &&
                                             (n_cur + 1 < static_cast<int>(ctx->n_ctx));
                batch.token[0]     = new_token_id;
                batch.pos[0]       = static_cast<llama_pos>(n_cur);
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = false;
                batch.n_tokens     = 1;
                if (can_append_term) {
                    batch.token[1]     = term_token;
                    batch.pos[1]       = static_cast<llama_pos>(n_cur + 1);
                    batch.n_seq_id[1]  = 1;
                    batch.seq_id[1][0] = 0;
                    batch.logits[1]    = false;
                    batch.n_tokens     = 2;
                }
                if (llama_decode(ctx->lctx, batch) == 0) {
                    ctx->active_kv_tokens.push_back(new_token_id);
                    if (track_stops) tok_log.emplace_back(n_cur, cum_bytes);
                    n_cur++;
                    if (can_append_term) {
                        ctx->active_kv_tokens.push_back(term_token);
                        n_cur++;
                    }
                    ctx->n_past.store(n_cur, std::memory_order_relaxed);
                }
            }
            break;
        }

        // Speculative verification step when draft model or prompt-lookup is active
        if (use_speculative && !ctx->kv_shifted) {
            const int32_t spec_max = use_draft_model ? ctx->n_draft_max : ctx->prompt_lookup_draft_max;
            const int32_t max_k = std::min<int32_t>({
                spec_max,
                static_cast<int32_t>(ctx->n_outputs_max_active) - 1,
                token_limit - generated_tokens,
                static_cast<int32_t>(ctx->n_ctx) - n_cur - 5,
                effective_batch_cap - 1
            });
            const bool have_drafts = (max_k >= 1) && (use_draft_model
                ? draft_speculate_tokens(ctx, new_token_id, max_k, draft_toks)
                : prompt_lookup_speculate(ctx, new_token_id, max_k, draft_toks));
            if (have_drafts) {
                const int32_t m = static_cast<int32_t>(draft_toks.size());
                batch.token[0]     = new_token_id;
                batch.pos[0]       = static_cast<llama_pos>(n_cur);
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = true;
                for (int32_t j = 0; j < m; ++j) {
                    batch.token[j + 1]     = draft_toks[static_cast<size_t>(j)];
                    batch.pos[j + 1]       = static_cast<llama_pos>(n_cur + 1 + j);
                    batch.n_seq_id[j + 1]  = 1;
                    batch.seq_id[j + 1][0] = 0;
                    batch.logits[j + 1]    = true;
                }
                batch.n_tokens = m + 1;

                if (llama_decode(ctx->lctx, batch) != 0) {
                    out_buf.flush_remaining();
                    if (safe_kv_seq_rm(ctx, 0, n_cur, -1)) {
                        ctx->n_past.store(n_cur, std::memory_order_relaxed);
                    }
                    ctx->set_error(ctx->abort_flag.load(std::memory_order_relaxed)
                        ? "Generation aborted by caller."
                        : "llama_decode failed during speculative verification.");
                    const double t_fail = monotonic_ms();
                    ctx->last_total_gen_ms = t_fail - t_call_start;
                    ctx->last_eval_tokens  = static_cast<uint32_t>(generated_tokens);
                    ctx->last_eval_ms      = have_first_tok ? (t_fail - t_first_tok) : 0.0;
                    return false;
                }

                ctx->active_kv_tokens.push_back(new_token_id);
                if (track_stops) tok_log.emplace_back(n_cur, cum_bytes);
                n_cur++;

                bool spec_break = false;
                int32_t verified = 0;
                for (; verified <= m; ++verified) {
                    const llama_token target_tok = llama_sampler_sample(ctx->sampler, ctx->lctx, verified);
                    if (verified < m &&
                        target_tok == draft_toks[static_cast<size_t>(verified)] &&
                        !llama_vocab_is_eog(vocab, target_tok)) {
                        // Accepted draft token
                        ctx->active_kv_tokens.push_back(target_tok);
                        if (track_stops) tok_log.emplace_back(n_cur, cum_bytes);
                        n_cur++;

                        bool d_halt = false;
                        if (!emit_token(target_tok, d_halt)) {
                            spec_break = true;
                            if (verified + 1 < m) {
                                (void)safe_kv_seq_rm(ctx, 0, n_cur, -1);
                            }
                            break;
                        }
                        if (d_halt) {
                            if (verified + 1 < m) {
                                (void)safe_kv_seq_rm(ctx, 0, n_cur, -1);
                            }
                            if (out_buf.hit_stop() && track_stops && !rolled_back) {
                                rollback_stop_tokens(out_buf.stop_offset());
                            }
                            append_term_if_needed();
                            spec_break = true;
                            break;
                        }
                        if (generated_tokens >= token_limit) {
                            if (verified + 1 < m) {
                                (void)safe_kv_seq_rm(ctx, 0, n_cur, -1);
                            }
                            append_term_if_needed();
                            spec_break = true;
                            break;
                        }
                    } else {
                        // Either all m draft tokens accepted + bonus target_tok, or mismatch at verified
                        if (verified < m) {
                            if (!safe_kv_seq_rm(ctx, 0, n_cur, -1)) {
                                ctx->set_error("KV rollback failed during speculative rejection.");
                                execution_success = false;
                                spec_break = true;
                                break;
                            }
                        }
                        pending_tok     = target_tok;
                        has_pending_tok = true;
                        break;
                    }
                }
                ctx->n_past.store(n_cur, std::memory_order_relaxed);
                if (spec_break) break;
                continue;
            }
        }

        batch.token[0]     = new_token_id;
        batch.pos[0]       = static_cast<llama_pos>(n_cur);
        batch.n_seq_id[0]  = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0]    = true;
        batch.n_tokens     = 1;

        if (llama_decode(ctx->lctx, batch) != 0) {
            out_buf.flush_remaining();
            if (safe_kv_seq_rm(ctx, 0, n_cur, -1)) {
                ctx->n_past.store(n_cur, std::memory_order_relaxed);
            }
            if (ctx->abort_flag.load(std::memory_order_relaxed) || ctx->shutting_down.load(std::memory_order_relaxed)) {
                ctx->set_error("Generation aborted by caller.");
            } else {
                ctx->set_error("llama_decode failed during token generation.");
            }
            const double t_fail = monotonic_ms();
            ctx->last_total_gen_ms = t_fail - t_call_start;
            ctx->last_eval_tokens  = static_cast<uint32_t>(generated_tokens);
            ctx->last_eval_ms      = have_first_tok ? (t_fail - t_first_tok) : 0.0;
            return false;
        }

        ctx->active_kv_tokens.push_back(new_token_id);
        if (track_stops) tok_log.emplace_back(n_cur, cum_bytes);
        n_cur++;
        ctx->n_past.store(n_cur, std::memory_order_relaxed);
    }

    out_buf.flush_remaining();

    if (out_buf.hit_stop() && track_stops && !rolled_back) {
        rollback_stop_tokens(out_buf.stop_offset());
    }

    if (out_generated_text) {
        if (out_buf.hit_stop()) {
            if (out_buf.stop_offset() < out_generated_text->size()) {
                out_generated_text->resize(out_buf.stop_offset());
            }
        } else if (out_buf.total_flushed_bytes() < out_generated_text->size()) {
            out_generated_text->resize(out_buf.total_flushed_bytes());
        }
    }

    if (out_buf.user_aborted() && execution_success) {
        ctx->set_error("Generation halted by stream callback.");
        execution_success = false;
    }

    // Keep KV cache aligned with recorded history if aborted mid-generation:
    // drop partial assistant tokens after prefill_end_past so next turn never hits stale partial KV.
    if (!execution_success && append_to_existing_past && !ctx->kv_shifted && n_cur > prefill_end_past) {
        if (safe_kv_seq_rm(ctx, 0, prefill_end_past, -1)) {
            n_cur = prefill_end_past;
            if (ctx->active_kv_tokens.size() > static_cast<size_t>(n_cur)) {
                ctx->active_kv_tokens.resize(static_cast<size_t>(n_cur));
            }
        }
    }

    const double t_end = monotonic_ms();
    ctx->last_total_gen_ms = t_end - t_call_start;
    ctx->last_eval_tokens  = static_cast<uint32_t>(generated_tokens);
    ctx->last_eval_ms      = have_first_tok ? (t_end - t_first_tok) : 0.0;
    if (have_first_tok) {
        // On async GPU backends (CUDA/Vulkan/Metal), llama_decode() returns on submission and
        // synchronizes when the first token logits are read by llama_sampler_sample().
        ctx->last_prompt_eval_ms = t_first_tok - t_prefill_start;
    } else {
        ctx->last_prompt_eval_ms = t_end - t_prefill_start;
        ctx->last_ttft_ms = t_end - t_call_start;
    }

    ctx->n_past.store(n_cur, std::memory_order_relaxed);
    return execution_success;
}

bool infer_generate_chat_internal_owned(
    infer_ctx* ctx,
    std::vector<OwnedMsg>&& new_history,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);

    std::vector<struct llama_chat_message> llama_msgs;
    llama_msgs.reserve(new_history.size());
    for (const auto& m : new_history) {
        llama_msgs.push_back({ m.role.c_str(), m.content.c_str() });
    }

    std::string formatted;
    if (!render_chat_template_with_fallback(ctx, llama_msgs, formatted, true)) {
        return false;
    }

    bool add_bos = want_bos(vocab, formatted.c_str());
    std::vector<llama_token> prompt_tokens;
    if (!tokenize_checked(vocab, formatted.c_str(), formatted.size(), add_bos, true, &prompt_tokens) ||
        prompt_tokens.empty()) {
        ctx->set_error("Failed to tokenize rendered chat prompt.");
        return false;
    }

    ctx->n_keep = compute_system_keep_tokens(ctx, vocab, llama_msgs, add_bos);

    std::string generated_response;
    bool res = execute_decode(ctx, prompt_tokens, true, max_tokens, callback, user_data, &generated_response);
    if (ctx->n_past.load(std::memory_order_relaxed) > 0) {
        if (res) {
            std::string safe_response = neutralize_special_fast(generated_response.c_str(), ctx->special_lookup);
            new_history.push_back({ "assistant", std::move(safe_response) });
        }
        ctx->chat_history = std::move(new_history);
    }
    return res;
}

bool infer_generate_chat_internal(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    std::vector<OwnedMsg> new_history;
    new_history.reserve(num_msgs + 1);
    for (size_t i = 0; i < num_msgs; ++i) {
        new_history.push_back({
            msgs[i].role,
            neutralize_special_fast(msgs[i].content, ctx->special_lookup)
        });
    }
    return infer_generate_chat_internal_owned(ctx, std::move(new_history), max_tokens, callback, user_data);
}

bool start_async_chat_impl(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb v1_cb,
    infer_stream_cb_v2 v2_cb,
    void* user_data
) {
    if (!ctx || !msgs || num_msgs == 0 || (!v1_cb && !v2_cb)) return false;
    if (ctx->shutting_down.load(std::memory_order_acquire)) {
        ctx->set_error("Context is shutting down.");
        return false;
    }
    if (!validate_chat_messages(ctx, msgs, num_msgs)) return false;

    bool expected = false;
    if (!ctx->is_generating.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        ctx->set_error("Inference context is currently busy.");
        return false;
    }

    if (ctx->shutting_down.load(std::memory_order_acquire)) {
        release_gen(ctx);
        ctx->set_error("Context is shutting down.");
        return false;
    }

    if (!ctx->model || !ctx->lctx || !ctx->sampler) {
        ctx->set_error("Model and context are not initialized.");
        release_gen(ctx);
        return false;
    }

    try {
        AsyncChatTask task{};
        task.msgs.reserve(num_msgs + 1);
        for (size_t i = 0; i < num_msgs; ++i) {
            task.msgs.push_back({
                msgs[i].role,
                neutralize_special_fast(msgs[i].content, ctx->special_lookup)
            });
        }
        task.max_tokens = max_tokens;
        task.v1_cb      = v1_cb;
        task.v2_cb      = v2_cb;
        task.user_data  = user_data;

        std::unique_lock<std::mutex> wlock(ctx->worker_mutex);

        if (ctx->shutting_down.load(std::memory_order_acquire)) {
            wlock.unlock();
            release_gen(ctx);
            ctx->set_error("Context is shutting down.");
            return false;
        }

        ctx->abort_flag.store(false, std::memory_order_release);
        ctx->clear_error();
        const bool prev_success = ctx->last_success.load(std::memory_order_acquire);
        ctx->last_success.store(false, std::memory_order_release);

        try {
            if (!ctx->async_worker.joinable()) {
                ctx->worker_stop = false;
                ctx->async_worker = std::thread([ctx]() noexcept {
                    while (true) {
                        AsyncChatTask current_task{};
                        {
                            std::unique_lock<std::mutex> lk(ctx->worker_mutex);
                            ctx->worker_cv.wait(lk, [ctx]() {
                                return ctx->worker_has_task || ctx->worker_stop;
                            });
                            if (ctx->worker_stop && !ctx->worker_has_task) {
                                break;
                            }
                            current_task = std::move(ctx->worker_task);
                            ctx->worker_has_task = false;
                        }

                        struct WorkerFlagGuard {
                            infer_ctx* c;
                            ~WorkerFlagGuard() noexcept { release_gen(c); }
                        } flag_guard{ctx};

                        try {
                            ctx->active_gen_thread_id.store(std::this_thread::get_id(), std::memory_order_release);

                            if (ctx->shutting_down.load(std::memory_order_acquire)) {
                                ctx->last_success.store(false, std::memory_order_release);
                                ctx->set_error("Generation aborted due to context shutdown.");
                                continue;
                            }

                            bool res = false;
                            if (current_task.v2_cb) {
                                res = infer_generate_chat_internal_owned(
                                    ctx, std::move(current_task.msgs), current_task.max_tokens,
                                    current_task.v2_cb, current_task.user_data);
                            } else {
                                V1StreamThunk thunk{current_task.v1_cb, current_task.user_data};
                                res = infer_generate_chat_internal_owned(
                                    ctx, std::move(current_task.msgs), current_task.max_tokens,
                                    v1_stream_adapter, &thunk);
                            }
                            ctx->last_success.store(res, std::memory_order_release);
                        } catch (const std::exception& e) {
                            ctx->last_success.store(false, std::memory_order_release);
                            try { ctx->set_error(e.what()); } catch (...) {}
                        } catch (...) {
                            ctx->last_success.store(false, std::memory_order_release);
                            try { ctx->set_error("Unknown exception during async chat generation."); } catch (...) {}
                        }
                    }
                });
            }

            ctx->worker_task     = std::move(task);
            ctx->worker_has_task = true;
            wlock.unlock();
            ctx->worker_cv.notify_one();
        } catch (...) {
            ctx->worker_has_task = false;
            ctx->last_success.store(prev_success, std::memory_order_release);
            throw;
        }

        return true;
    } catch (const std::exception& e) {
        try { ctx->set_error(e.what()); } catch (...) {}
        release_gen(ctx);
        return false;
    } catch (...) {
        try { ctx->set_error("Unknown exception launching async thread."); } catch (...) {}
        release_gen(ctx);
        return false;
    }
}

} // anonymous namespace

/* ========================================================================== */
/* Public API Implementation                                                  */
/* ========================================================================== */

extern "C" {

uint32_t infer_version(void) {
    return INFER_VERSION_NUM;
}

void infer_set_log_callback(infer_log_cb callback, void* user_data) {
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_user_log_cb   = callback;
    g_user_log_data = user_data;
    if (callback) {
        llama_log_set(internal_ggml_log, nullptr);
    } else {
        llama_log_set(noop_ggml_log, nullptr);
    }
}

infer_sampler_params infer_sampler_default_params(void) {
    infer_sampler_params p{};
    p.struct_size    = sizeof(infer_sampler_params);
    p.temperature    = 0.70f;
    p.top_p          = 0.90f;
    p.top_k          = 40;
    p.min_p          = 0.05f;
    p.repeat_penalty     = 1.00f;
    p.repeat_last_n      = 64;
    p.seed               = 0;
    p.dry_multiplier     = 0.0f;
    p.dry_base           = 1.75f;
    p.dry_allowed_length = 2;
    p.dry_penalty_last_n = -1;
    return p;
}

// Legacy v2.3.0 binary-ABI export: returns exact v2.3.0 struct size so precompiled
// v2.3.0 binaries calling infer_model_default_params() never suffer sret stack overflow.
INFER_API infer_model_params_v230 infer_model_default_params(void) {
    infer_model_params_v230 p{};
    p.struct_size         = sizeof(infer_model_params_v230);
    p.requested_ctx       = 0;
    p.n_gpu_layers        = -1;
    p.use_mmap            = true;
    p.use_mlock           = false;
    p.flash_attn          = false;
    p.kv_type_k           = INFER_KV_TYPE_DEFAULT;
    p.kv_type_v           = INFER_KV_TYPE_DEFAULT;
    p.allow_ctx_reduction = false;
    p.chat_template       = nullptr;
    std::memset(p.tensor_split, 0, sizeof(p.tensor_split));
    p.main_gpu            = 0;
    p.split_mode          = 1;
    return p;
}

void infer_model_default_params_v2(infer_model_params* out_params, uint32_t struct_size) {
    if (!out_params || struct_size == 0) return;
    infer_model_params p = make_default_model_params();
    const size_t copy_sz = std::min<size_t>(struct_size, sizeof(infer_model_params));
    p.struct_size        = static_cast<uint32_t>(copy_sz);
    std::memcpy(out_params, &p, copy_sz);
}

bool infer_get_hardware_info(infer_hw_info* out_info) {
    if (!out_info || out_info->struct_size == 0) return false;
    bool reffed = false;
    try {
        std::string berr;
        if (!ref_llama_backend(berr)) {
            return false;
        }
        reffed = true;

        infer_hw_info tmp{};
        tmp.struct_size = sizeof(infer_hw_info);

        std::string cpu_brand, isa_str;
        uint32_t isa_flags = INFER_CPU_ISA_NONE;
        detect_cpu_brand_and_isa(cpu_brand, isa_flags, isa_str);
        copy_cstr_trunc(tmp.cpu_name, sizeof(tmp.cpu_name), cpu_brand.c_str());
        tmp.cpu_isa_flags = isa_flags;
        copy_cstr_trunc(tmp.cpu_isa_str, sizeof(tmp.cpu_isa_str), isa_str.c_str());

        const CpuTopology topo = detect_cpu_topology();
        tmp.physical_cores  = topo.physical_cores;
        tmp.perf_cores      = topo.perf_cores;
        tmp.logical_threads = topo.logical_threads;

        query_system_ram(tmp.ram_total_bytes, tmp.ram_available_bytes);

        tmp.has_cuda             = has_registered_gpu_backend_prefix("CUDA");
        tmp.has_vulkan           = has_registered_gpu_backend_prefix("Vulkan");
        tmp.has_metal            = has_registered_gpu_backend_prefix("Metal");
        tmp.has_opencl           = has_registered_gpu_backend_prefix("OpenCL");
        tmp.supports_mmap        = llama_supports_mmap();
        tmp.supports_mlock       = llama_supports_mlock();
        tmp.supports_gpu_offload = llama_supports_gpu_offload();

        const auto gpus = enumerate_unique_gpu_devices(INFER_BACKEND_AUTO);
        tmp.gpu_count = static_cast<uint32_t>(gpus.size());
        if (!gpus.empty()) {
            struct ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(gpus[0], &props);
            const char* gname = (props.description && props.description[0]) ? props.description
                              : ((props.name && props.name[0]) ? props.name : "GPU");
            copy_cstr_trunc(tmp.primary_gpu_name, sizeof(tmp.primary_gpu_name), gname);
            copy_cstr_trunc(tmp.primary_backend, sizeof(tmp.primary_backend), dev_backend_name(gpus[0]));

            size_t dgpu_count = 0;
            for (ggml_backend_dev_t d : gpus) {
                if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) dgpu_count++;
            }
            for (ggml_backend_dev_t d : gpus) {
                if (dgpu_count > 0 && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
                size_t df = 0, dt = 0;
                ggml_backend_dev_memory(d, &df, &dt);
                tmp.vram_total_bytes += static_cast<uint64_t>(dt);
                tmp.vram_free_bytes  += static_cast<uint64_t>(df);
            }
        } else {
            copy_cstr_trunc(tmp.primary_gpu_name, sizeof(tmp.primary_gpu_name), "None");
            copy_cstr_trunc(tmp.primary_backend, sizeof(tmp.primary_backend), "CPU");
        }

        const size_t copy_sz = std::min<size_t>(out_info->struct_size, sizeof(infer_hw_info));
        tmp.struct_size = static_cast<uint32_t>(copy_sz);
        std::memcpy(out_info, &tmp, copy_sz);
        unref_llama_backend();
        return true;
    } catch (...) {
        if (reffed) unref_llama_backend();
        return false;
    }
}

bool infer_inspect_gguf(const char* path, const infer_model_params* params, infer_gguf_plan* out_plan) {
    if (!path || !*path || !out_plan || out_plan->struct_size == 0) return false;
    bool reffed = false;
    try {
        std::string berr;
        if (!ref_llama_backend(berr)) return false;
        reffed = true;

        infer_model_params mparams = make_default_model_params();
        if (params && params->struct_size > 0) {
            size_t copy_sz = std::min<size_t>(params->struct_size, sizeof(infer_model_params));
            std::memcpy(&mparams, params, copy_sz);
            mparams.struct_size = sizeof(infer_model_params);
        }

        GgufModelMeta meta{};
        std::string err;
        std::string resolved_path;
        if (!resolve_gguf_first_split_path(path, resolved_path, err) ||
            !inspect_gguf_metadata(resolved_path.c_str(), meta, err)) {
            infer_gguf_plan fail_plan{};
            fail_plan.can_load = false;
            copy_cstr_trunc(fail_plan.reason, sizeof(fail_plan.reason), err.c_str());
            const size_t copy_sz = std::min<size_t>(out_plan->struct_size, sizeof(infer_gguf_plan));
            fail_plan.struct_size = static_cast<uint32_t>(copy_sz);
            std::memcpy(out_plan, &fail_plan, copy_sz);
            unref_llama_backend();
            return false;
        }

        infer_gguf_plan tmp{};
        compute_gguf_plan_internal(meta, mparams, tmp);
        const size_t copy_sz = std::min<size_t>(out_plan->struct_size, sizeof(infer_gguf_plan));
        tmp.struct_size = static_cast<uint32_t>(copy_sz);
        std::memcpy(out_plan, &tmp, copy_sz);
        unref_llama_backend();
        return true;
    } catch (...) {
        if (reffed) unref_llama_backend();
        return false;
    }
}

bool infer_recommend_model_params_ex(const char* model_path, infer_profile profile, infer_model_params* out_params) {
    if (!out_params || out_params->struct_size == 0) return false;
    try {
        infer_model_params p = make_default_model_params();
        p.profile            = static_cast<int32_t>(profile);
        p.flash_attn_mode    = INFER_FLASH_ATTN_AUTO;
        p.use_mmap           = true;
        p.use_mlock          = false;
        p.allow_ctx_reduction = true;
        p.allow_gpu_layer_reduction = true;

        switch (profile) {
            case INFER_PROFILE_MAX_SPEED:
                p.n_gpu_layers  = -1;
                p.n_batch       = 2048;
                p.n_ubatch      = 512;
                p.kv_type_k     = INFER_KV_TYPE_DEFAULT;
                p.kv_type_v     = INFER_KV_TYPE_DEFAULT;
                p.offload_kqv   = 1;
                p.prompt_lookup = true;
                break;
            case INFER_PROFILE_BALANCED:
                p.n_gpu_layers  = -1;
                p.n_batch       = 2048;
                p.n_ubatch      = 512;
                p.kv_type_k     = INFER_KV_TYPE_DEFAULT;
                p.kv_type_v     = INFER_KV_TYPE_DEFAULT;
                p.offload_kqv   = -1;
                break;
            case INFER_PROFILE_MAX_MODEL_SIZE:
                p.n_gpu_layers    = -1;
                p.n_batch         = 1024;
                p.n_ubatch        = 256;
                p.kv_type_k       = INFER_KV_TYPE_DEFAULT;
                p.kv_type_v       = INFER_KV_TYPE_DEFAULT;
                p.offload_kqv     = -1;
                p.moe_cpu_experts = false; // enabled automatically by planner if MoE exceeds VRAM
                break;
            case INFER_PROFILE_DEFAULT:
            default:
                break;
        }

        if (model_path && *model_path) {
            infer_gguf_plan plan{};
            plan.struct_size = sizeof(infer_gguf_plan);
            if (infer_inspect_gguf(model_path, &p, &plan)) {
                p.n_gpu_layers    = plan.recommended_gpu_layers;
                p.requested_ctx   = plan.recommended_ctx;
                p.kv_type_k       = plan.recommended_kv_type_k;
                p.kv_type_v       = plan.recommended_kv_type_v;
                p.flash_attn      = plan.recommended_flash_attn;
                p.flash_attn_mode = plan.recommended_flash_attn ? INFER_FLASH_ATTN_AUTO : INFER_FLASH_ATTN_DISABLED;
                p.moe_cpu_experts = plan.recommended_moe_cpu_experts;
                if (profile == INFER_PROFILE_MAX_SPEED && plan.fits_full_gpu) {
                    // Only bump ubatch to 1024 on high-VRAM GPUs (>2 GiB spare headroom);
                    // 512 is the speed/VRAM sweet spot on 6-8 GiB cards.
                    infer_hw_info hw{};
                    hw.struct_size = sizeof(infer_hw_info);
                    if (infer_get_hardware_info(&hw) &&
                        hw.vram_free_bytes > plan.est_vram_required_bytes + (2048ULL * 1024ULL * 1024ULL)) {
                        p.n_ubatch = 1024;
                    }
                }
            }
        }

        const size_t copy_sz = std::min<size_t>(out_params->struct_size, sizeof(infer_model_params));
        p.struct_size        = static_cast<uint32_t>(copy_sz);
        std::memcpy(out_params, &p, copy_sz);
        return true;
    } catch (...) {
        return false;
    }
}

bool infer_get_perf_metrics(infer_ctx* ctx, infer_perf_metrics* out_metrics) {
    if (!ctx || !out_metrics || out_metrics->struct_size == 0 ||
        ctx->shutting_down.load(std::memory_order_acquire)) {
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        infer_perf_metrics tmp{};
        tmp.struct_size            = sizeof(infer_perf_metrics);
        tmp.model_load_ms          = ctx->last_model_load_ms;
        tmp.prompt_eval_ms         = ctx->last_prompt_eval_ms;
        tmp.eval_ms                = ctx->last_eval_ms;
        tmp.ttft_ms                = ctx->last_ttft_ms;
        tmp.total_gen_ms           = ctx->last_total_gen_ms;
        tmp.prompt_tokens          = ctx->last_prompt_tokens;
        tmp.eval_tokens            = ctx->last_eval_tokens;
        tmp.prompt_tps             = (tmp.prompt_eval_ms > 0.0 && tmp.prompt_tokens > 0)
                                         ? (static_cast<double>(tmp.prompt_tokens) * 1000.0 / tmp.prompt_eval_ms)
                                         : 0.0;
        tmp.eval_tps               = (tmp.eval_ms > 0.0 && tmp.eval_tokens > 1)
                                         ? (static_cast<double>(tmp.eval_tokens - 1) * 1000.0 / tmp.eval_ms)
                                         : ((tmp.eval_ms > 0.0 && tmp.eval_tokens == 1)
                                                ? (1000.0 / tmp.eval_ms)
                                                : 0.0);
        tmp.kv_tokens_used         = static_cast<uint32_t>(std::max(0, ctx->n_past.load(std::memory_order_relaxed)));
        tmp.kv_tokens_capacity     = ctx->n_ctx;
        tmp.kv_cache_bytes_est     = ctx->kv_cache_bytes_est;
        tmp.process_rss_bytes      = query_process_rss_bytes();
        tmp.gpu_layers_offloaded   = ctx->loaded_gpu_layers;
        tmp.total_layers           = ctx->model ? llama_model_n_layer(ctx->model) : 0;
        tmp.active_n_batch         = ctx->n_batch_active;
        tmp.active_n_ubatch        = ctx->n_ubatch_active;
        tmp.active_n_threads       = ctx->n_threads_active;
        tmp.active_n_threads_batch = ctx->n_threads_batch_active;
        tmp.flash_attn_active      = ctx->flash_attn_active;
        copy_cstr_trunc(tmp.backend_name, sizeof(tmp.backend_name), ctx->backend_name.c_str());

        uint64_t tv = 0, fv = 0;
        query_effective_vram_budget(ctx->loaded_model_params, tv, fv);
        tmp.vram_total_bytes = tv;
        tmp.vram_used_bytes  = (tv >= fv) ? (tv - fv) : 0;

        const size_t copy_sz = std::min<size_t>(out_metrics->struct_size, sizeof(infer_perf_metrics));
        tmp.struct_size = static_cast<uint32_t>(copy_sz);
        std::memcpy(out_metrics, &tmp, copy_sz);
        return true;
    } catch (...) {
        return false;
    }
}

bool infer_set_threads(infer_ctx* ctx, int32_t n_threads, int32_t n_threads_batch) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot update thread counts while context is busy.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->lctx || !ctx->model) {
            ctx->set_error("Model and context must be active to update threads.");
            return false;
        }
        const int32_t model_layers = llama_model_n_layer(ctx->model);
        const bool has_gpu = (ctx->loaded_gpu_layers != 0) && infer_has_real_gpu(ctx->loaded_model_params.backend_pref);
        const bool full_gpu = has_gpu && (model_layers > 0) &&
                              (ctx->loaded_gpu_layers > model_layers || ctx->loaded_gpu_layers < 0);

        const int32_t tg = (n_threads > 0) ? std::min<int32_t>(n_threads, 256) : pick_threads(full_gpu, false);
        const int32_t tb = (n_threads_batch > 0) ? std::min<int32_t>(n_threads_batch, 256) : pick_threads(full_gpu, true);
        detach_and_free_threadpools_locked(ctx);
        llama_set_n_threads(ctx->lctx, tg, tb);
        ctx->n_threads_active       = tg;
        ctx->n_threads_batch_active = tb;
        ctx->loaded_model_params.n_threads       = tg;
        ctx->loaded_model_params.n_threads_batch = tb;
        attach_optimal_threadpools_locked(ctx, full_gpu);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_threads.");
        return false;
    }
}

bool infer_load_draft_model(infer_ctx* ctx, const char* draft_path, int32_t n_gpu_layers, int32_t n_draft_max) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot load draft model while context is busy.");
        return false;
    }
    if (!draft_path || !*draft_path) {
        ctx->set_error("Draft model path cannot be null or empty.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("Target model must be loaded before loading a draft model.");
            return false;
        }
        ctx->clear_error();

        GgufModelMeta dmeta{};
        std::string derr;
        std::string resolved_draft_path;
        if (!resolve_gguf_first_split_path(draft_path, resolved_draft_path, derr) ||
            !inspect_gguf_metadata(resolved_draft_path.c_str(), dmeta, derr)) {
            ctx->set_error("Draft model inspection failed: " + derr);
            return false;
        }
        draft_path = resolved_draft_path.c_str();

        const int32_t draft_max = (n_draft_max > 0) ? std::clamp<int32_t>(n_draft_max, 1, 15) : 5;
        const uint32_t needed_outputs = static_cast<uint32_t>(draft_max + 2);

        // If target context was created with n_outputs_max=1, recreate it with multi-output support
        // for batch speculative verification (still far smaller than n_batch=512).
        if (ctx->n_outputs_max_active < needed_outputs) {
            const uint32_t new_out_max = std::max<uint32_t>(16u, needed_outputs);
            struct llama_context_params cparams = llama_context_default_params();
            cparams.n_ctx           = ctx->n_ctx;
            cparams.n_batch         = std::max<uint32_t>(1u, ctx->n_batch_active);
            cparams.n_ubatch        = std::max<uint32_t>(1u, ctx->n_ubatch_active);
            cparams.n_seq_max       = 1;
            cparams.kv_unified      = true;
            cparams.type_k          = map_kv_type(ctx->loaded_model_params.kv_type_k);
            cparams.type_v          = map_kv_type(ctx->loaded_model_params.kv_type_v);
            cparams.n_threads       = std::max<int32_t>(1, ctx->n_threads_active);
            cparams.n_threads_batch = std::max<int32_t>(1, ctx->n_threads_batch_active);
            cparams.offload_kqv     = (ctx->loaded_model_params.offload_kqv != 0);
            cparams.no_perf         = !ctx->loaded_model_params.enable_perf;
            apply_flash_attn_mode_param(cparams, ctx->loaded_model_params.flash_attn_mode);
            apply_n_outputs_max_param(cparams, new_out_max);

            struct llama_context* new_lctx = llama_init_from_model(ctx->model, cparams);
            if (!new_lctx) {
                ctx->set_error("Failed to reallocate target context for speculative decoding outputs.");
                return false;
            }
            detach_and_free_threadpools_locked(ctx);
            llama_free(ctx->lctx);
            ctx->lctx = new_lctx;
            llama_set_abort_callback(ctx->lctx, internal_abort_cb, ctx);
            ctx->n_outputs_max_active = new_out_max;
            ctx->active_kv_tokens.clear();
            ctx->n_past.store(0, std::memory_order_relaxed);
            ctx->n_keep = 0;
            ctx->kv_shifted = false;

            const int32_t ml = llama_model_n_layer(ctx->model);
            const bool is_full_gpu = (ctx->loaded_gpu_layers != 0 && ctx->backend_name != "CPU" &&
                                      ml > 0 && (ctx->loaded_gpu_layers > ml || ctx->loaded_gpu_layers < 0));
            attach_optimal_threadpools_locked(ctx, is_full_gpu);
        }

        // Determine draft GPU layers automatically if n_gpu_layers < 0
        int32_t try_draft_ngl = n_gpu_layers;
        const auto gpu_devs = enumerate_unique_gpu_devices(ctx->loaded_model_params.backend_pref);
        if (try_draft_ngl < 0) {
            uint64_t tv = 0, fv = 0;
            query_effective_vram_budget(ctx->loaded_model_params, tv, fv);
            const uint64_t est_draft_need = dmeta.total_weight_bytes + (256ULL * 1024ULL * 1024ULL);
            try_draft_ngl = (!gpu_devs.empty() && fv > est_draft_need)
                                ? (static_cast<int32_t>(dmeta.n_layer) + 1)
                                : 0;
        }

        std::vector<ggml_backend_dev_t> dev_list;
        if (try_draft_ngl != 0 && !gpu_devs.empty()) {
            dev_list = gpu_devs;
            dev_list.push_back(nullptr);
        }

        struct llama_model_params dmparams = llama_model_default_params();
        dmparams.n_gpu_layers = try_draft_ngl;
        dmparams.main_gpu     = ctx->loaded_model_params.main_gpu;
        dmparams.split_mode   = static_cast<enum llama_split_mode>(ctx->loaded_model_params.split_mode);
        apply_model_load_params(dmparams, ctx->loaded_model_params.use_mmap, false);
        if constexpr (has_model_devices<struct llama_model_params>::value) {
            if (!dev_list.empty()) {
                dmparams.devices = dev_list.data();
            }
        }

        std::unique_ptr<llama_model, decltype(&llama_model_free)> dmodel(
            llama_model_load_from_file(draft_path, dmparams), &llama_model_free);
        if (!dmodel && try_draft_ngl != 0) {
            dmparams.n_gpu_layers = 0;
            dmodel.reset(llama_model_load_from_file(draft_path, dmparams));
            try_draft_ngl = 0;
        }
        if (!dmodel) {
            ctx->set_error("Failed to load draft GGUF model: " + std::string(draft_path));
            return false;
        }

        const struct llama_vocab* tvocab = llama_model_get_vocab(ctx->model);
        const struct llama_vocab* dvocab = llama_model_get_vocab(dmodel.get());
        if (!tvocab || !dvocab || llama_vocab_n_tokens(tvocab) != llama_vocab_n_tokens(dvocab)) {
            ctx->set_error("Draft model vocabulary is incompatible with target model.");
            return false;
        }

        const uint32_t d_ctx_len = std::min<uint32_t>(
            ctx->n_ctx,
            (dmeta.n_ctx_train > 0) ? dmeta.n_ctx_train : ctx->n_ctx
        );
        struct llama_context_params dcparams = llama_context_default_params();
        dcparams.n_ctx           = std::max<uint32_t>(256u, d_ctx_len);
        dcparams.n_batch         = std::min<uint32_t>(dcparams.n_ctx, 512u);
        dcparams.n_ubatch        = std::min<uint32_t>(dcparams.n_batch, 512u);
        dcparams.n_seq_max       = 1;
        dcparams.kv_unified      = true;
        dcparams.type_k          = GGML_TYPE_F16;
        dcparams.type_v          = GGML_TYPE_F16;
        dcparams.n_threads       = std::max<int32_t>(1, pick_threads(try_draft_ngl > 0, false));
        dcparams.n_threads_batch = std::max<int32_t>(1, pick_threads(try_draft_ngl > 0, true));
        dcparams.offload_kqv     = (try_draft_ngl != 0);
        dcparams.no_perf         = true;
        apply_flash_attn_mode_param(dcparams, INFER_FLASH_ATTN_AUTO);
        apply_n_outputs_max_param(dcparams, 1u);

        std::unique_ptr<llama_context, decltype(&llama_free)> dlctx(
            llama_init_from_model(dmodel.get(), dcparams), &llama_free);
        if (!dlctx) {
            ctx->set_error("Failed to initialize draft llama_context.");
            return false;
        }

        UniqueSampler dsampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), &llama_sampler_free);
        struct llama_sampler* g = llama_sampler_init_greedy();
        if (!dsampler || !g) {
            if (g) llama_sampler_free(g);
            ctx->set_error("Failed to allocate greedy draft sampler.");
            return false;
        }
        llama_sampler_chain_add(dsampler.get(), g);

        free_draft_resources_locked(ctx);
        ctx->draft_model   = dmodel.release();
        ctx->draft_lctx    = dlctx.release();
        ctx->draft_sampler = dsampler.release();
        ctx->draft_n_ctx   = llama_n_ctx_seq(ctx->draft_lctx);
        ctx->n_draft_max   = draft_max;
        (void)ensure_draft_batch(ctx, static_cast<int32_t>(llama_n_batch(ctx->draft_lctx)));
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_load_draft_model.");
        return false;
    }
}

bool infer_unload_draft_model(infer_ctx* ctx) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot unload draft model while context is busy.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        free_draft_resources_locked(ctx);
        return true;
    } catch (...) {
        return false;
    }
}

bool infer_set_speculative_params(infer_ctx* ctx, int32_t n_draft_max, float p_min) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot update speculative parameters while context is busy.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (n_draft_max > 0) {
            ctx->n_draft_max = std::clamp<int32_t>(n_draft_max, 1, 15);
        }
        if (!std::isnan(p_min) && !std::isinf(p_min) && p_min >= 0.0f && p_min <= 1.0f) {
            ctx->spec_p_min = p_min;
        }
        return true;
    } catch (...) {
        return false;
    }
}

bool infer_set_prompt_lookup(infer_ctx* ctx, bool enabled, int32_t ngram_min, int32_t ngram_max, int32_t n_draft_max) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot configure prompt-lookup while context is busy.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        const int32_t ng_min = (ngram_min > 0) ? std::clamp<int32_t>(ngram_min, 1, 8) : 2;
        const int32_t ng_max = (ngram_max > 0) ? std::clamp<int32_t>(ngram_max, ng_min, 16) : std::max(ng_min, 4);
        const int32_t d_max  = (n_draft_max > 0) ? std::clamp<int32_t>(n_draft_max, 1, 15) : ctx->prompt_lookup_draft_max;

        if (enabled && ctx->model && ctx->lctx) {
            if (!ensure_target_ctx_caps_locked(ctx, static_cast<uint32_t>(d_max + 2), 1u)) {
                ctx->set_error("Failed to reallocate context for prompt-lookup speculative outputs.");
                return false;
            }
        }
        ctx->prompt_lookup_enabled   = enabled;
        ctx->prompt_lookup_ngram_min = ng_min;
        ctx->prompt_lookup_ngram_max = ng_max;
        ctx->prompt_lookup_draft_max = d_max;
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_prompt_lookup.");
        return false;
    }
}

bool infer_load_lora(infer_ctx* ctx, const char* path, float scale) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot load LoRA adapter while context is busy.");
        return false;
    }
    if (!path || !*path) {
        ctx->set_error("LoRA path cannot be null or empty.");
        return false;
    }
    if (std::isnan(scale) || std::isinf(scale)) {
        ctx->set_error("Invalid LoRA scale.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("Model and context must be loaded before applying LoRA adapters.");
            return false;
        }
        for (auto& existing : ctx->loras) {
            if (existing.path == path) {
                const float prev_scale = existing.scale;
                existing.scale = scale;
                if (!apply_loras_to_lctx_locked(ctx)) {
                    existing.scale = prev_scale;
                    ctx->set_error("Failed to update LoRA adapter scale on context.");
                    return false;
                }
                invalidate_kv(ctx);
                return true;
            }
        }
        struct llama_adapter_lora* adapter = llama_adapter_lora_init(ctx->model, path);
        if (!adapter) {
            ctx->set_error(std::string("Failed to load LoRA adapter from path: ") + path);
            return false;
        }
        ctx->loras.push_back(LoadedLora{path, adapter, scale});
        if (!apply_loras_to_lctx_locked(ctx)) {
            ctx->loras.pop_back();
            llama_adapter_lora_free(adapter);
            (void)apply_loras_to_lctx_locked(ctx);
            ctx->set_error("Failed to attach LoRA adapter to context.");
            return false;
        }
        invalidate_kv(ctx);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_load_lora.");
        return false;
    }
}

bool infer_clear_loras(infer_ctx* ctx) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot clear LoRA adapters while context is busy.");
        return false;
    }
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        free_loras_locked(ctx);
        invalidate_kv(ctx);
        return true;
    } catch (...) {
        return false;
    }
}

infer_ctx* infer_init_ex(char* err_buf, size_t err_buf_size) {
    auto write_err = [err_buf, err_buf_size](const char* msg) {
        if (err_buf && err_buf_size > 0 && msg) {
            size_t len = std::min(err_buf_size - 1, std::strlen(msg));
            std::memcpy(err_buf, msg, len);
            err_buf[len] = '\0';
        }
    };

    if (err_buf && err_buf_size > 0) {
        err_buf[0] = '\0';
    }

    bool reffed = false;
    infer_ctx* ctx = nullptr;
    try {
        std::string backend_err;
        if (!ref_llama_backend(backend_err)) {
            write_err(backend_err.c_str());
            return nullptr;
        }
        reffed = true;
        ctx = new (std::nothrow) infer_ctx();
        if (!ctx) {
            unref_llama_backend();
            write_err("Out of memory allocating infer_ctx.");
            return nullptr;
        }
        ctx->sampler_params = infer_sampler_default_params();
        return ctx;
    } catch (const std::exception& e) {
        if (ctx) delete ctx;
        if (reffed) unref_llama_backend();
        write_err(e.what());
        return nullptr;
    } catch (...) {
        if (ctx) delete ctx;
        if (reffed) unref_llama_backend();
        write_err("Unknown exception in infer_init_ex.");
        return nullptr;
    }
}

infer_ctx* infer_init(void) {
    return infer_init_ex(nullptr, 0);
}

 

 bool infer_unload_model(infer_ctx* ctx) {
    if (!ctx) return false;
    if (ctx->shutting_down.load(std::memory_order_acquire)) {
        ctx->set_error("Cannot unload model while context is shutting down.");
        return false;
    }
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot unload model while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ctx->clear_error();
        free_model_resources_locked(ctx);
        ctx->loaded_model_path.clear();
        ctx->loaded_model_params = make_default_model_params();
        ctx->loaded_gpu_layers   = 0;
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_unload_model.");
        return false;
    }
}

bool infer_load_model_ex(infer_ctx* ctx, const char* path, const infer_model_params* params) {
    if (!ctx) return false;
    if (ctx->shutting_down.load(std::memory_order_acquire)) {
        ctx->set_error("Cannot load model while context is shutting down.");
        return false;
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot load model while context is busy.");
        return false;
    }

    if (!path || !*path || !params) {
        ctx->set_error("Null path or parameters in infer_load_model_ex.");
        return false;
    }
    if (params->struct_size == 0) {
        ctx->set_error("Invalid infer_model_params struct_size (must be non-zero).");
        return false;
    }

    const double t_load_start = monotonic_ms();

    infer_model_params mparams = make_default_model_params();
    size_t copy_sz = std::min<size_t>(params->struct_size, sizeof(infer_model_params));
    std::memcpy(&mparams, params, copy_sz);
    mparams.struct_size = sizeof(infer_model_params);

    // Preserve legacy v2.3.0 flash_attn=true behavior seamlessly alongside v2.4.0 flash_attn_mode
    if (mparams.flash_attn && mparams.flash_attn_mode == INFER_FLASH_ATTN_AUTO) {
        mparams.flash_attn_mode = INFER_FLASH_ATTN_ENABLED;
    }
    if (mparams.backend_pref == INFER_BACKEND_CPU) {
        mparams.n_gpu_layers = 0;
    }

    double split_weight_sum = 0.0;
    for (size_t i = 0; i < 128; ++i) {
        if (std::isnan(mparams.tensor_split[i]) || std::isinf(mparams.tensor_split[i]) || mparams.tensor_split[i] < 0.0f) {
            mparams.tensor_split[i] = 0.0f;
        }
        split_weight_sum += static_cast<double>(mparams.tensor_split[i]);
    }

    // If caller did not set custom tensor_split and both discrete GPU and slow iGPU exist,
    // automatically exclude the iGPU so it never bottlenecks the discrete GPU.
    if (split_weight_sum == 0.0 && mparams.split_mode != 0 && mparams.n_gpu_layers != 0) {
        size_t dgpu_count = 0;
        size_t igpu_count = 0;
        const auto unique_devs = enumerate_unique_gpu_devices(mparams.backend_pref);
        for (ggml_backend_dev_t dev : unique_devs) {
            auto dtype = ggml_backend_dev_type(dev);
            if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU)  dgpu_count++;
            if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) igpu_count++;
        }
        if (dgpu_count > 0 && igpu_count > 0) {
            size_t gpu_idx = 0;
            for (ggml_backend_dev_t dev : unique_devs) {
                if (gpu_idx >= 128) break;
                auto dtype = ggml_backend_dev_type(dev);
                if (dtype == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    mparams.tensor_split[gpu_idx++] = 1.0f;
                    split_weight_sum += 1.0;
                } else if (dtype == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    mparams.tensor_split[gpu_idx++] = 0.0f;
                }
            }
        }
    }

    if (mparams.requested_ctx != 0 && mparams.requested_ctx < 256) {
        ctx->set_error("Requested context size too small (minimum 256).");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (ctx->shutting_down.load(std::memory_order_acquire)) {
            ctx->set_error("Cannot load model while context is shutting down.");
            return false;
        }
        ctx->abort_flag.store(false, std::memory_order_release);
        ctx->clear_error();

        // Single-pass lightweight GGUF header inspection (no weight allocation, eliminates full double-load!)
        GgufModelMeta gmeta{};
        std::string inspect_err;
        std::string resolved_model_path;
        if (!resolve_gguf_first_split_path(path, resolved_model_path, inspect_err) ||
            !inspect_gguf_metadata(resolved_model_path.c_str(), gmeta, inspect_err)) {
            ctx->set_error(inspect_err);
            return false;
        }
        path = resolved_model_path.c_str();
        if (internal_abort_cb(ctx)) {
            ctx->set_error("Model loading aborted.");
            return false;
        }

        if (mparams.requested_ctx > 0 && gmeta.n_ctx_train > 0 &&
            mparams.requested_ctx > gmeta.n_ctx_train && !mparams.allow_ctx_reduction) {
            ctx->set_error("Requested context size (" + std::to_string(mparams.requested_ctx) +
                           ") exceeds model training length (" + std::to_string(gmeta.n_ctx_train) + ").");
            return false;
        }

        // Verify explicit GPU requirement upfront: never silently fall back to CPU when GPU was explicitly requested
        const bool explicit_gpu_requested =
            mparams.strict_gpu ||
            (mparams.n_gpu_layers > 0 && mparams.n_gpu_layers < 999) ||
            (mparams.backend_pref != INFER_BACKEND_AUTO && mparams.backend_pref != INFER_BACKEND_CPU);
        const auto selected_gpu_devs = (mparams.n_gpu_layers != 0 && mparams.backend_pref != INFER_BACKEND_CPU)
            ? enumerate_unique_gpu_devices(mparams.backend_pref)
            : std::vector<ggml_backend_dev_t>{};

        if (explicit_gpu_requested && selected_gpu_devs.empty()) {
            ctx->set_error("GPU acceleration explicitly requested (n_gpu_layers=" +
                           std::to_string(mparams.n_gpu_layers) + "), but no compatible GPU backend/device is available.");
            return false;
        }

        // Prepare optional explicit device list when a specific backend was prioritized/selected
        std::vector<ggml_backend_dev_t> device_list;
        if (!selected_gpu_devs.empty()) {
            device_list = selected_gpu_devs;
            device_list.push_back(nullptr);
        }

        auto build_model_and_context = [&](const char* load_path,
                                           const infer_model_params& lp_in,
                                           const GgufModelMeta& meta_ref,
                                           int32_t initial_gpu_layers,
                                           std::unique_ptr<llama_model, decltype(&llama_model_free)>& out_model,
                                           std::unique_ptr<llama_context, decltype(&llama_free)>& out_lctx,
                                           UniqueSampler& out_sampler,
                                           struct llama_sampler*& out_pen,
                                           uint32_t& out_n_ctx,
                                           int32_t& out_actual_gpu_layers,
                                           uint32_t& out_n_batch,
                                           uint32_t& out_n_ubatch,
                                           int32_t& out_n_threads,
                                           int32_t& out_n_threads_batch,
                                           bool& out_fa_active,
                                           uint64_t& out_kv_bytes,
                                           std::string& out_backend_name,
                                           std::string& err_msg) -> bool {
            infer_model_params lp = lp_in;
            bool lp_has_split = false;
            for (size_t i = 0; i < 128; ++i) {
                if (lp.tensor_split[i] > 0.0f) {
                    lp_has_split = true;
                    break;
                }
            }

            if (internal_abort_cb(ctx)) {
                err_msg = "Model loading aborted.";
                return false;
            }

            // Prepare optional CPU tensor buffer overrides (MoE routed experts + large N-gram/PLE embedding tables)
            std::vector<struct llama_model_tensor_buft_override> buft_overrides;
            const bool offload_ple_cpu = (meta_ref.per_layer_embd_bytes > 0) &&
                                         (lp.moe_cpu_experts || lp.profile == INFER_PROFILE_MAX_MODEL_SIZE);
            if ((lp.moe_cpu_experts && meta_ref.n_expert > 1 && meta_ref.moe_expert_bytes > 0) || offload_ple_cpu) {
                ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
                if (cpu_buft) {
                    if (lp.moe_cpu_experts && meta_ref.n_expert > 1 && meta_ref.moe_expert_bytes > 0) {
                        buft_overrides.push_back({ "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\..*", cpu_buft });
                    }
                    if (offload_ple_cpu) {
                        buft_overrides.push_back({ "per_layer_token_embd\\..*", cpu_buft });
                    }
                    buft_overrides.push_back({ nullptr, nullptr });
                }
            }

            const bool can_step_down_gpu = lp.allow_gpu_layer_reduction &&
                                           (lp.n_gpu_layers < 0 || lp.n_gpu_layers >= 999 || lp.profile == INFER_PROFILE_MAX_MODEL_SIZE);
            const int32_t min_gpu_layers = lp.strict_gpu ? 1 : 0;
            int32_t try_gpu_layers = initial_gpu_layers;

            const enum ggml_type tk = map_kv_type(lp.kv_type_k);
            const enum ggml_type tv = map_kv_type(lp.kv_type_v);
            int32_t resolved_fa_mode = lp.flash_attn_mode;
            if (lp.flash_attn && resolved_fa_mode == INFER_FLASH_ATTN_AUTO) {
                resolved_fa_mode = INFER_FLASH_ATTN_ENABLED;
            }
            if ((tv == GGML_TYPE_Q8_0 || tv == GGML_TYPE_Q4_0) && resolved_fa_mode == INFER_FLASH_ATTN_DISABLED) {
                resolved_fa_mode = INFER_FLASH_ATTN_AUTO;
            }

            const bool single_output_logits = !meta_ref.is_encoder_only;

            for (int attempt = 0; attempt < 6; ++attempt) {
                if (internal_abort_cb(ctx)) {
                    err_msg = "Model loading aborted.";
                    return false;
                }

                out_sampler.reset();
                out_lctx.reset();
                out_model.reset();

                struct llama_model_params llama_mparams = llama_model_default_params();
                llama_mparams.n_gpu_layers = try_gpu_layers;
                llama_mparams.main_gpu     = lp.main_gpu;
                llama_mparams.split_mode   = static_cast<enum llama_split_mode>(lp.split_mode);
                llama_mparams.tensor_split = lp_has_split ? lp.tensor_split : nullptr;
                llama_mparams.progress_callback           = internal_load_progress_cb;
                llama_mparams.progress_callback_user_data = ctx;
                apply_model_load_params(llama_mparams, lp.use_mmap, lp.use_mlock);

                if constexpr (has_tensor_buft_overrides<struct llama_model_params>::value) {
                    if (!buft_overrides.empty()) {
                        llama_mparams.tensor_buft_overrides = buft_overrides.data();
                    }
                }
                if constexpr (has_model_devices<struct llama_model_params>::value) {
                    if (try_gpu_layers != 0 && !device_list.empty()) {
                        llama_mparams.devices = device_list.data();
                    }
                }

                out_model.reset(llama_model_load_from_file(load_path, llama_mparams));
                if (!out_model) {
                    if (internal_abort_cb(ctx)) {
                        err_msg = "Model loading aborted.";
                        return false;
                    }
                    if (can_step_down_gpu && try_gpu_layers > min_gpu_layers) {
                        const int32_t step = std::max<int32_t>(2, try_gpu_layers / 5);
                        try_gpu_layers = std::max<int32_t>(min_gpu_layers, try_gpu_layers - step);
                        continue;
                    }
                    err_msg = "Failed to load model from path (possible VRAM/RAM exhaustion): " + std::string(load_path);
                    return false;
                }
                if (internal_abort_cb(ctx)) {
                    err_msg = "Model loading aborted.";
                    return false;
                }

                uint32_t safe_ctx = calculate_safe_n_ctx(
                    out_model.get(), lp.requested_ctx, try_gpu_layers, tk, tv, &lp);

                if (lp.requested_ctx > 0 && safe_ctx < lp.requested_ctx && !lp.allow_ctx_reduction) {
                    if (can_step_down_gpu && try_gpu_layers > min_gpu_layers) {
                        const int32_t step = std::max<int32_t>(2, try_gpu_layers / 6);
                        try_gpu_layers = std::max<int32_t>(min_gpu_layers, try_gpu_layers - step);
                        continue;
                    }
                    err_msg = "Requested context size (" + std::to_string(lp.requested_ctx) +
                              ") exceeds model training length or available memory budget (" +
                              std::to_string(safe_ctx) + ").";
                    return false;
                }

                if (safe_ctx < 256) {
                    if (can_step_down_gpu && try_gpu_layers > min_gpu_layers) {
                        const int32_t step = std::max<int32_t>(2, try_gpu_layers / 5);
                        try_gpu_layers = std::max<int32_t>(min_gpu_layers, try_gpu_layers - step);
                        continue;
                    }
                    err_msg = "Context size too small (minimum 256) after memory budgeting.";
                    return false;
                }

                const int32_t model_layers  = llama_model_n_layer(out_model.get());
                const bool has_gpu          = (try_gpu_layers != 0) && !selected_gpu_devs.empty();
                // Full GPU offload means ALL transformer blocks PLUS output.weight (n_layer + 1) are on GPU
                const bool full_gpu_offload = has_gpu && (model_layers > 0) &&
                                              (try_gpu_layers > model_layers || try_gpu_layers < 0);
                const int32_t threads_gen   = (lp.n_threads > 0)
                                                  ? std::min<int32_t>(lp.n_threads, 256)
                                                  : pick_threads(full_gpu_offload, false);
                const int32_t threads_batch = (lp.n_threads_batch > 0)
                                                  ? std::min<int32_t>(lp.n_threads_batch, 256)
                                                  : pick_threads(full_gpu_offload, true);

                const uint32_t desired_batch  = (lp.n_batch > 0)  ? lp.n_batch  : DEFAULT_BATCH_CAP;
                const uint32_t desired_ubatch = (lp.n_ubatch > 0) ? lp.n_ubatch : DEFAULT_UBATCH_CAP;

                uint32_t candidate_ctx = safe_ctx;
                const uint32_t target_outputs_max = (ctx->draft_lctx || lp.prompt_lookup)
                    ? static_cast<uint32_t>(std::max<int32_t>(16, ctx->n_draft_max + 2))
                    : 1u;

                // Compute safe MoE GPU LRU cache budget in spare free VRAM when experts are CPU-offloaded
                size_t auto_moe_cache_bytes = 0;
                if (has_gpu && lp.moe_cpu_experts && meta_ref.n_expert > 1 && meta_ref.moe_expert_bytes > 0) {
                    uint64_t tv_now = 0, fv_now = 0;
                    query_effective_vram_budget(lp, tv_now, fv_now);
                    const uint64_t safety = std::max<uint64_t>(256ULL * 1024ULL * 1024ULL, tv_now / 12ULL);
                    const uint64_t kv_est_tmp = static_cast<uint64_t>(candidate_ctx) *
                        calc_kv_bytes_per_layer_token(meta_ref.n_head_kv, meta_ref.head_dim_k, meta_ref.head_dim_v, tk, tv) *
                        static_cast<uint64_t>(std::max<int32_t>(1, model_layers));
                    const uint64_t scratch_tmp = estimate_compute_scratch_bytes(
                        meta_ref, candidate_ctx, std::min(candidate_ctx, desired_ubatch),
                        resolved_fa_mode != INFER_FLASH_ATTN_DISABLED, single_output_logits);
                    if (fv_now > safety + kv_est_tmp + scratch_tmp + (256ULL * 1024ULL * 1024ULL)) {
                        const uint64_t spare = fv_now - safety - kv_est_tmp - scratch_tmp;
                        const uint64_t capped = std::min<uint64_t>({ spare * 3ULL / 4ULL, meta_ref.moe_expert_bytes, 4ULL * 1024ULL * 1024ULL * 1024ULL });
                        if (capped >= 128ULL * 1024ULL * 1024ULL) {
                            auto_moe_cache_bytes = static_cast<size_t>(capped);
                        }
                    }
                }

                while (candidate_ctx >= 256) {
                    if (internal_abort_cb(ctx)) {
                        err_msg = "Model loading aborted.";
                        return false;
                    }
                    struct llama_context_params ctx_params = llama_context_default_params();
                    ctx_params.n_ctx           = candidate_ctx;
                    ctx_params.n_batch         = std::min<uint32_t>(candidate_ctx, desired_batch);
                    ctx_params.n_ubatch        = std::min<uint32_t>(ctx_params.n_batch, desired_ubatch);
                    ctx_params.n_seq_max       = 1;
                    ctx_params.kv_unified      = true;
                    ctx_params.type_k          = tk;
                    ctx_params.type_v          = tv;
                    ctx_params.n_threads       = threads_gen;
                    ctx_params.n_threads_batch = threads_batch;
                    ctx_params.offload_kqv     = (lp.offload_kqv != 0);
                    ctx_params.no_perf         = !lp.enable_perf;
                    apply_flash_attn_mode_param(ctx_params, resolved_fa_mode);
                    // Decoder-only models only read 1 output logit per decode (or 16 when speculative draft is active);
                    // avoids reserving n_ubatch * n_vocab * 4 bytes (~311+ MiB on Qwen2.5!) in compute VRAM.
                    if (single_output_logits) {
                        apply_n_outputs_max_param(ctx_params, target_outputs_max);
                    }
                    if (auto_moe_cache_bytes > 0) {
                        apply_moe_cache_size_param(ctx_params, auto_moe_cache_bytes);
                    }

                    out_lctx.reset(llama_init_from_model(out_model.get(), ctx_params));
                    if (!out_lctx && auto_moe_cache_bytes > 0) {
                        // Retry without MoE cache before shrinking context or layers
                        auto_moe_cache_bytes = 0;
                        apply_moe_cache_size_param(ctx_params, 0);
                        out_lctx.reset(llama_init_from_model(out_model.get(), ctx_params));
                    }
                    if (out_lctx) {
                        break;
                    }
                    if (lp.requested_ctx > 0 && !lp.allow_ctx_reduction) {
                        break;
                    }
                    if (candidate_ctx == 256) {
                        break;
                    }
                    candidate_ctx = std::max<uint32_t>(256u, candidate_ctx / 2);
                }

                if (!out_lctx) {
                    if (can_step_down_gpu && try_gpu_layers > min_gpu_layers) {
                        const int32_t step = std::max<int32_t>(2, try_gpu_layers / 5);
                        try_gpu_layers = std::max<int32_t>(min_gpu_layers, try_gpu_layers - step);
                        continue;
                    }
                    err_msg = "Failed to initialize llama_context (insufficient VRAM/RAM for KV cache or compute buffers).";
                    return false;
                }

                llama_set_abort_callback(out_lctx.get(), internal_abort_cb, ctx);

                out_n_ctx = llama_n_ctx_seq(out_lctx.get());
                if (lp.requested_ctx > 0 && out_n_ctx < lp.requested_ctx && !lp.allow_ctx_reduction) {
                    err_msg = "Allocated context size (" + std::to_string(out_n_ctx) +
                              ") is smaller than explicitly requested size (" +
                              std::to_string(lp.requested_ctx) + ").";
                    return false;
                }

                out_pen = nullptr;
                out_sampler = create_sampler(
                    ctx->sampler_params, out_model.get(), out_n_ctx, ctx->grammar_gbnf, err_msg, &out_pen);
                if (!out_sampler) {
                    return false;
                }

                out_actual_gpu_layers = (try_gpu_layers < 0)
                                            ? (model_layers + 1)
                                            : std::min<int32_t>(try_gpu_layers, model_layers + 1);
                out_n_batch           = llama_n_batch(out_lctx.get());
                out_n_ubatch          = llama_n_ubatch(out_lctx.get());
                out_n_threads         = threads_gen;
                out_n_threads_batch   = threads_batch;
                out_fa_active         = (resolved_fa_mode != INFER_FLASH_ATTN_DISABLED);
                out_backend_name      = (out_actual_gpu_layers > 0 && !selected_gpu_devs.empty())
                                            ? std::string(dev_backend_name(selected_gpu_devs[0]))
                                            : std::string("CPU");

                const uint64_t bpt = calc_kv_bytes_per_layer_token(
                    meta_ref.n_head_kv, meta_ref.head_dim_k, meta_ref.head_dim_v, tk, tv);
                out_kv_bytes = static_cast<uint64_t>(out_n_ctx) * bpt * static_cast<uint64_t>(std::max<int32_t>(0, model_layers));
                return true;
            }

            err_msg = "Exhausted GPU layer fallback retries during model initialization.";
            return false;
        };

        // Plan optimal placement against current free VRAM/RAM
        infer_gguf_plan plan{};
        compute_gguf_plan_internal(gmeta, mparams, plan);

        // Apply profile-selected KV/FA/MoE recommendations if caller left them at default
        infer_model_params effective_mparams = mparams;
        if (effective_mparams.profile != INFER_PROFILE_DEFAULT) {
            if (effective_mparams.kv_type_k == INFER_KV_TYPE_DEFAULT) effective_mparams.kv_type_k = plan.recommended_kv_type_k;
            if (effective_mparams.kv_type_v == INFER_KV_TYPE_DEFAULT) effective_mparams.kv_type_v = plan.recommended_kv_type_v;
            if (plan.recommended_moe_cpu_experts) effective_mparams.moe_cpu_experts = true;
            if (effective_mparams.requested_ctx == 0) effective_mparams.requested_ctx = plan.recommended_ctx;
            if (effective_mparams.n_batch == 0) {
                effective_mparams.n_batch = (effective_mparams.profile == INFER_PROFILE_MAX_MODEL_SIZE) ? 1024u : 2048u;
            }
            if (effective_mparams.n_ubatch == 0) {
                effective_mparams.n_ubatch = (effective_mparams.profile == INFER_PROFILE_MAX_MODEL_SIZE) ? 256u : 512u;
            }
        }

        const bool had_old_model = (ctx->model != nullptr);
        const std::string backup_path = ctx->loaded_model_path;
        const infer_model_params backup_params = ctx->loaded_model_params;
        const int32_t backup_gpu_layers = ctx->loaded_gpu_layers;
        const std::string backup_chat_tmpl = ctx->custom_chat_template;

        if (!had_old_model && !plan.can_load) {
            ctx->set_error(plan.reason);
            return false;
        }

        std::unique_ptr<llama_model, decltype(&llama_model_free)> new_model(nullptr, &llama_model_free);
        std::unique_ptr<llama_context, decltype(&llama_free)> new_lctx(nullptr, &llama_free);
        UniqueSampler new_sampler(nullptr, &llama_sampler_free);
        struct llama_sampler* new_pen = nullptr;
        uint32_t new_n_ctx = 0;
        int32_t  actual_gpu_layers = 0;
        uint32_t active_batch = 0, active_ubatch = 0;
        int32_t  active_tg = 0, active_tb = 0;
        bool     active_fa = false;
        uint64_t active_kv_bytes = 0;
        std::string active_backend = "CPU";
        std::string load_err;

        int32_t target_gpu_layers = plan.recommended_gpu_layers;
        bool needs_teardown_for_vram = had_old_model && (effective_mparams.n_gpu_layers != 0) && !plan.fits_full_gpu;

        bool loaded_ok = false;
        if (!needs_teardown_for_vram && plan.can_load) {
            loaded_ok = build_model_and_context(
                path, effective_mparams, gmeta, target_gpu_layers,
                new_model, new_lctx, new_sampler, new_pen, new_n_ctx,
                actual_gpu_layers, active_batch, active_ubatch,
                active_tg, active_tb, active_fa, active_kv_bytes, active_backend, load_err);
        }

        if (!loaded_ok && had_old_model && !internal_abort_cb(ctx)) {
            new_sampler.reset();
            new_lctx.reset();
            new_model.reset();

            free_model_resources_locked(ctx);

            compute_gguf_plan_internal(gmeta, effective_mparams, plan);
            if (!plan.can_load) {
                load_err = plan.reason;
            } else {
                target_gpu_layers = plan.recommended_gpu_layers;
                loaded_ok = build_model_and_context(
                    path, effective_mparams, gmeta, target_gpu_layers,
                    new_model, new_lctx, new_sampler, new_pen, new_n_ctx,
                    actual_gpu_layers, active_batch, active_ubatch,
                    active_tg, active_tb, active_fa, active_kv_bytes, active_backend, load_err);
            }

            if (!loaded_ok && !backup_path.empty() && !internal_abort_cb(ctx)) {
                GgufModelMeta rmeta{};
                std::string rerr;
                if (inspect_gguf_metadata(backup_path.c_str(), rmeta, rerr)) {
                    std::unique_ptr<llama_model, decltype(&llama_model_free)> r_model(nullptr, &llama_model_free);
                    std::unique_ptr<llama_context, decltype(&llama_free)> r_lctx(nullptr, &llama_free);
                    UniqueSampler r_sampler(nullptr, &llama_sampler_free);
                    struct llama_sampler* r_pen = nullptr;
                    uint32_t r_n_ctx = 0, r_b = 0, r_ub = 0;
                    int32_t  r_ngl = 0, r_tg = 0, r_tb = 0;
                    bool     r_fa = false;
                    uint64_t r_kv = 0;
                    std::string r_be = "CPU", restore_err;

                    if (build_model_and_context(
                            backup_path.c_str(), backup_params, rmeta, backup_gpu_layers,
                            r_model, r_lctx, r_sampler, r_pen, r_n_ctx,
                            r_ngl, r_b, r_ub, r_tg, r_tb, r_fa, r_kv, r_be, restore_err)) {
                        auto r_specials = collect_special_texts(llama_model_get_vocab(r_model.get()));
                        SpecialTokenLookup r_lookup;
                        r_lookup.build(r_specials);
                        auto r_shared = std::make_shared<SharedModel>();
                        r_shared->model             = r_model.release();
                        r_shared->path              = backup_path;
                        r_shared->params            = backup_params;
                        r_shared->is_encoder_only   = rmeta.is_encoder_only;
                        r_shared->n_head_kv         = rmeta.n_head_kv;
                        r_shared->head_dim_k        = rmeta.head_dim_k;
                        r_shared->head_dim_v        = rmeta.head_dim_v;
                        r_shared->actual_gpu_layers = r_ngl;
                        r_shared->backend_name      = r_be;
                        r_shared->model_size_bytes  = llama_model_size(r_shared->model);
                        r_shared->model_fingerprint = compute_model_fingerprint(r_shared->model);
                        r_shared->special_lookup    = std::move(r_lookup);
                        ctx->shared_model           = r_shared;
                        ctx->model                  = r_shared->model;
                        ctx->lctx                   = r_lctx.release();
                        ctx->sampler                = r_sampler.release();
                        ctx->penalty_smpl           = r_pen;
                        ctx->special_lookup         = r_shared->special_lookup;
                        ctx->model_fingerprint      = r_shared->model_fingerprint;
                        ctx->n_ctx                  = r_n_ctx;
                        ctx->loaded_model_path      = backup_path;
                        ctx->loaded_model_params    = backup_params;
                        ctx->loaded_gpu_layers      = r_ngl;
                        ctx->n_batch_active         = r_b;
                        ctx->n_ubatch_active        = r_ub;
                        ctx->n_threads_active       = r_tg;
                        ctx->n_threads_batch_active = r_tb;
                        ctx->flash_attn_active      = r_fa;
                        ctx->model_size_bytes       = r_shared->model_size_bytes;
                        ctx->kv_cache_bytes_est     = r_kv;
                        ctx->backend_name           = r_be;
                        ctx->custom_chat_template   = backup_chat_tmpl;
                        ctx->prompt_lookup_enabled  = backup_params.prompt_lookup;
                        const int32_t r_ml = llama_model_n_layer(ctx->model);
                        const bool r_full_gpu = (r_ngl != 0 && r_be != "CPU" && r_ml > 0 && (r_ngl > r_ml || r_ngl < 0));
                        attach_optimal_threadpools_locked(ctx, r_full_gpu);
                    }
                }
            }
        }

        if (!loaded_ok) {
            if (load_err.empty() && internal_abort_cb(ctx)) {
                load_err = "Model loading aborted.";
            }
            ctx->set_error(load_err);
            return false;
        }

        auto specials = collect_special_texts(llama_model_get_vocab(new_model.get()));
        SpecialTokenLookup new_lookup;
        new_lookup.build(specials);
        const uint64_t new_fingerprint = compute_model_fingerprint(new_model.get());
        const uint64_t model_bytes     = llama_model_size(new_model.get());

        free_model_resources_locked(ctx);

        auto new_shared = std::make_shared<SharedModel>();
        new_shared->model             = new_model.release();
        new_shared->path              = path;
        new_shared->params            = effective_mparams;
        new_shared->params.chat_template = nullptr;
        new_shared->is_encoder_only   = gmeta.is_encoder_only;
        new_shared->n_head_kv         = gmeta.n_head_kv;
        new_shared->head_dim_k        = gmeta.head_dim_k;
        new_shared->head_dim_v        = gmeta.head_dim_v;
        new_shared->actual_gpu_layers = actual_gpu_layers;
        new_shared->backend_name      = active_backend;
        new_shared->model_size_bytes  = model_bytes;
        new_shared->model_fingerprint = new_fingerprint;
        new_shared->special_lookup    = std::move(new_lookup);

        ctx->shared_model           = new_shared;
        ctx->model                  = new_shared->model;
        ctx->lctx                   = new_lctx.release();
        ctx->sampler                = new_sampler.release();
        ctx->penalty_smpl           = new_pen;
        ctx->special_lookup         = new_shared->special_lookup;
        ctx->model_fingerprint      = new_fingerprint;
        ctx->n_ctx                  = new_n_ctx;
        ctx->n_past.store(0, std::memory_order_relaxed);
        ctx->n_keep                 = 0;
        ctx->kv_shifted             = false;
        ctx->loaded_model_path      = path;
        ctx->loaded_model_params    = effective_mparams;
        ctx->loaded_model_params.chat_template = nullptr;
        ctx->loaded_gpu_layers      = actual_gpu_layers;
        ctx->n_batch_active         = active_batch;
        ctx->n_ubatch_active        = active_ubatch;
        ctx->n_threads_active       = active_tg;
        ctx->n_threads_batch_active = active_tb;
        ctx->flash_attn_active      = active_fa;
        ctx->model_size_bytes       = model_bytes;
        ctx->kv_cache_bytes_est     = active_kv_bytes;
        ctx->backend_name           = active_backend;
        ctx->n_outputs_max_active   = effective_mparams.prompt_lookup ? 16u : 1u;
        ctx->prompt_lookup_enabled  = effective_mparams.prompt_lookup;
        ctx->last_model_load_ms     = monotonic_ms() - t_load_start;

        // Pre-allocate reusable batch once at load time (zero per-turn allocation during inference)
        (void)ensure_reusable_batch(ctx, static_cast<int32_t>(std::max<uint32_t>(1u, active_batch)));

        // Attach big-core pinned CPU threadpool(s) on hybrid big.LITTLE / P+E CPUs
        {
            const int32_t ml = llama_model_n_layer(ctx->model);
            const bool is_full_gpu = (actual_gpu_layers != 0 && active_backend != "CPU" && ml > 0 &&
                                      (actual_gpu_layers > ml || actual_gpu_layers < 0));
            attach_optimal_threadpools_locked(ctx, is_full_gpu);
        }

        if (mparams.chat_template) {
            ctx->custom_chat_template = mparams.chat_template;
        } else {
            ctx->custom_chat_template = backup_chat_tmpl;
        }

        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_load_model_ex.");
        return false;
    }
}




bool infer_load_model(infer_ctx* ctx, const char* path, uint32_t requested_ctx) {
    infer_model_params params = make_default_model_params();
    params.requested_ctx       = requested_ctx;
    params.allow_ctx_reduction = (requested_ctx == 0);
    return infer_load_model_ex(ctx, path, &params);
}

infer_model* infer_model_load(const char* path, const infer_model_params* params, char* err_buf, size_t err_buf_size) {
    auto write_err = [err_buf, err_buf_size](const char* msg) {
        if (err_buf && err_buf_size > 0 && msg) {
            copy_cstr_trunc(err_buf, err_buf_size, msg);
        }
    };
    if (!path || !*path) {
        write_err("Model path cannot be null or empty.");
        return nullptr;
    }
    struct BackendRefGuard {
        bool reffed = false;
        ~BackendRefGuard() {
            if (reffed) unref_llama_backend();
        }
    } bref_guard;
    try {
        std::string backend_err;
        if (!ref_llama_backend(backend_err)) {
            write_err(backend_err.c_str());
            return nullptr;
        }
        bref_guard.reffed = true;

        infer_model_params mparams = make_default_model_params();
        if (params) {
            if (params->struct_size == 0) {
                write_err("Invalid infer_model_params struct_size (must be non-zero).");
                return nullptr;
            }
            const size_t copy_sz = std::min<size_t>(params->struct_size, sizeof(infer_model_params));
            std::memcpy(&mparams, params, copy_sz);
            mparams.struct_size = sizeof(infer_model_params);
        } else {
            mparams.struct_size = sizeof(infer_model_params);
            (void)infer_recommend_model_params_ex(path, INFER_PROFILE_BALANCED, &mparams);
        }

        if (mparams.flash_attn && mparams.flash_attn_mode == INFER_FLASH_ATTN_AUTO) {
            mparams.flash_attn_mode = INFER_FLASH_ATTN_ENABLED;
        }
        if (mparams.backend_pref == INFER_BACKEND_CPU) {
            mparams.n_gpu_layers = 0;
        }

        GgufModelMeta gmeta{};
        std::string inspect_err;
        std::string resolved_model_path;
        if (!resolve_gguf_first_split_path(path, resolved_model_path, inspect_err) ||
            !inspect_gguf_metadata(resolved_model_path.c_str(), gmeta, inspect_err)) {
            write_err(inspect_err.c_str());
            return nullptr;
        }
        path = resolved_model_path.c_str();

        infer_gguf_plan plan{};
        plan.struct_size = sizeof(infer_gguf_plan);
        compute_gguf_plan_internal(gmeta, mparams, plan);
        if (!plan.can_load) {
            write_err(plan.reason);
            return nullptr;
        }

        infer_model_params eff = mparams;
        if (eff.n_gpu_layers < 0 || eff.n_gpu_layers >= 999) {
            eff.n_gpu_layers = plan.recommended_gpu_layers;
        }
        if (eff.kv_type_k == INFER_KV_TYPE_DEFAULT) eff.kv_type_k = plan.recommended_kv_type_k;
        if (eff.kv_type_v == INFER_KV_TYPE_DEFAULT) eff.kv_type_v = plan.recommended_kv_type_v;
        if (plan.recommended_moe_cpu_experts) eff.moe_cpu_experts = true;
        if (eff.requested_ctx == 0) eff.requested_ctx = plan.recommended_ctx;
        if (eff.n_batch == 0) eff.n_batch = (eff.profile == INFER_PROFILE_MAX_MODEL_SIZE) ? 1024u : 2048u;
        if (eff.n_ubatch == 0) eff.n_ubatch = (eff.profile == INFER_PROFILE_MAX_MODEL_SIZE) ? 256u : 512u;

        const auto selected_gpu_devs = (eff.n_gpu_layers != 0 && eff.backend_pref != INFER_BACKEND_CPU)
            ? enumerate_unique_gpu_devices(eff.backend_pref)
            : std::vector<ggml_backend_dev_t>{};
        std::vector<ggml_backend_dev_t> device_list;
        if (!selected_gpu_devs.empty()) {
            device_list = selected_gpu_devs;
            device_list.push_back(nullptr);
        }

        bool has_split = false;
        for (size_t i = 0; i < 128; ++i) {
            if (eff.tensor_split[i] > 0.0f) { has_split = true; break; }
        }

        std::vector<struct llama_model_tensor_buft_override> buft_overrides;
        const bool offload_ple_cpu = (gmeta.per_layer_embd_bytes > 0) &&
                                     (eff.moe_cpu_experts || eff.profile == INFER_PROFILE_MAX_MODEL_SIZE);
        if ((eff.moe_cpu_experts && gmeta.n_expert > 1 && gmeta.moe_expert_bytes > 0) || offload_ple_cpu) {
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            if (cpu_buft) {
                if (eff.moe_cpu_experts && gmeta.n_expert > 1 && gmeta.moe_expert_bytes > 0) {
                    buft_overrides.push_back({ "blk\\.[0-9]+\\.ffn_(up|down|gate|gate_up)_exps\\..*", cpu_buft });
                }
                if (offload_ple_cpu) {
                    buft_overrides.push_back({ "per_layer_token_embd\\..*", cpu_buft });
                }
                buft_overrides.push_back({ nullptr, nullptr });
            }
        }

        const bool can_step_down = eff.allow_gpu_layer_reduction &&
                                   (eff.n_gpu_layers < 0 || eff.n_gpu_layers >= 999 || eff.profile == INFER_PROFILE_MAX_MODEL_SIZE);
        const int32_t min_ngl = eff.strict_gpu ? 1 : 0;
        int32_t try_ngl = plan.recommended_gpu_layers;

        std::unique_ptr<llama_model, decltype(&llama_model_free)> lm(nullptr, &llama_model_free);
        for (int attempt = 0; attempt < 6; ++attempt) {
            struct llama_model_params llama_mparams = llama_model_default_params();
            llama_mparams.n_gpu_layers = try_ngl;
            llama_mparams.main_gpu     = eff.main_gpu;
            llama_mparams.split_mode   = static_cast<enum llama_split_mode>(eff.split_mode);
            llama_mparams.tensor_split = has_split ? eff.tensor_split : nullptr;
            apply_model_load_params(llama_mparams, eff.use_mmap, eff.use_mlock);
            if constexpr (has_tensor_buft_overrides<struct llama_model_params>::value) {
                if (!buft_overrides.empty()) llama_mparams.tensor_buft_overrides = buft_overrides.data();
            }
            if constexpr (has_model_devices<struct llama_model_params>::value) {
                if (try_ngl != 0 && !device_list.empty()) llama_mparams.devices = device_list.data();
            }
            lm.reset(llama_model_load_from_file(path, llama_mparams));
            if (lm) break;
            if (can_step_down && try_ngl > min_ngl) {
                try_ngl = std::max<int32_t>(min_ngl, try_ngl - std::max<int32_t>(2, try_ngl / 5));
                continue;
            }
            break;
        }
        if (!lm) {
            write_err((std::string("Failed to load shared model from path: ") + path).c_str());
            return nullptr;
        }

        const int32_t ml = llama_model_n_layer(lm.get());
        auto specials = collect_special_texts(llama_model_get_vocab(lm.get()));
        SpecialTokenLookup lookup;
        lookup.build(specials);

        auto shared = std::make_shared<SharedModel>();
        shared->model             = lm.release();
        shared->path              = path;
        shared->params            = eff;
        shared->params.chat_template = nullptr;
        shared->is_encoder_only   = gmeta.is_encoder_only;
        shared->n_head_kv         = gmeta.n_head_kv;
        shared->head_dim_k        = gmeta.head_dim_k;
        shared->head_dim_v        = gmeta.head_dim_v;
        shared->actual_gpu_layers = (try_ngl < 0) ? (ml + 1) : std::min<int32_t>(try_ngl, ml + 1);
        shared->backend_name      = (shared->actual_gpu_layers > 0 && !selected_gpu_devs.empty())
                                        ? std::string(dev_backend_name(selected_gpu_devs[0]))
                                        : std::string("CPU");
        shared->model_size_bytes  = llama_model_size(shared->model);
        shared->model_fingerprint = compute_model_fingerprint(shared->model);
        shared->special_lookup    = std::move(lookup);
        shared->backend_reffed    = bref_guard.reffed;
        bref_guard.reffed         = false;

        auto* out = new infer_model();
        out->shared = std::move(shared);
        return out;
    } catch (const std::exception& e) {
        write_err(e.what());
        return nullptr;
    } catch (...) {
        write_err("Unknown exception in infer_model_load.");
        return nullptr;
    }
}

void infer_model_free(infer_model* model) {
    delete model;
}

infer_ctx* infer_ctx_create_from_model(infer_model* model, const infer_model_params* ctx_params, char* err_buf, size_t err_buf_size) {
    auto write_err = [err_buf, err_buf_size](const char* msg) {
        if (err_buf && err_buf_size > 0 && msg) {
            copy_cstr_trunc(err_buf, err_buf_size, msg);
        }
    };
    if (!model || !model->shared || !model->shared->model) {
        write_err("Invalid shared infer_model handle.");
        return nullptr;
    }

    infer_ctx* raw_ctx = infer_init_ex(err_buf, err_buf_size);
    if (!raw_ctx) return nullptr;
    std::unique_ptr<infer_ctx, decltype(&infer_free)> ctx_guard(raw_ctx, &infer_free);

    try {
        const double t0 = monotonic_ms();
        const auto& sm = model->shared;
        infer_model_params lp = sm->params;
        if (ctx_params) {
            if (ctx_params->struct_size == 0) {
                write_err("Invalid infer_model_params struct_size (must be non-zero).");
                return nullptr;
            }
            infer_model_params ov = make_default_model_params();
            const size_t copy_sz = std::min<size_t>(ctx_params->struct_size, sizeof(infer_model_params));
            std::memcpy(&ov, ctx_params, copy_sz);
            if (ov.requested_ctx != 0) lp.requested_ctx = ov.requested_ctx;
            if (ov.kv_type_k != INFER_KV_TYPE_DEFAULT) lp.kv_type_k = ov.kv_type_k;
            if (ov.kv_type_v != INFER_KV_TYPE_DEFAULT) lp.kv_type_v = ov.kv_type_v;
            if (ov.n_batch != 0) lp.n_batch = ov.n_batch;
            if (ov.n_ubatch != 0) lp.n_ubatch = ov.n_ubatch;
            if (ov.n_threads != 0) lp.n_threads = ov.n_threads;
            if (ov.n_threads_batch != 0) lp.n_threads_batch = ov.n_threads_batch;
            if (ov.flash_attn) lp.flash_attn_mode = INFER_FLASH_ATTN_ENABLED;
            else if (ov.flash_attn_mode != INFER_FLASH_ATTN_AUTO) lp.flash_attn_mode = ov.flash_attn_mode;
            if (ov.offload_kqv != -1) lp.offload_kqv = ov.offload_kqv;
            lp.enable_perf   = ov.enable_perf;
            lp.prompt_lookup = ov.prompt_lookup;
            lp.chat_template = ov.chat_template;
        }

        const enum ggml_type tk = map_kv_type(lp.kv_type_k);
        const enum ggml_type tv = map_kv_type(lp.kv_type_v);
        int32_t resolved_fa = lp.flash_attn_mode;
        if ((tv == GGML_TYPE_Q8_0 || tv == GGML_TYPE_Q4_0) && resolved_fa == INFER_FLASH_ATTN_DISABLED) {
            resolved_fa = INFER_FLASH_ATTN_AUTO;
        }

        const int32_t ml = llama_model_n_layer(sm->model);
        const bool has_gpu = (sm->actual_gpu_layers != 0) && (sm->backend_name != "CPU");
        const bool full_gpu = has_gpu && (ml > 0) && (sm->actual_gpu_layers > ml || sm->actual_gpu_layers < 0);
        const int32_t tg = (lp.n_threads > 0) ? std::min<int32_t>(lp.n_threads, 256) : pick_threads(full_gpu, false);
        const int32_t tb = (lp.n_threads_batch > 0) ? std::min<int32_t>(lp.n_threads_batch, 256) : pick_threads(full_gpu, true);

        const uint32_t req_ctx = calculate_safe_n_ctx(sm->model, lp.requested_ctx, sm->actual_gpu_layers, tk, tv, &lp);
        const uint32_t desired_batch = (lp.n_batch > 0) ? lp.n_batch : DEFAULT_BATCH_CAP;
        const uint32_t desired_ubatch = (lp.n_ubatch > 0) ? lp.n_ubatch : DEFAULT_UBATCH_CAP;
        const uint32_t out_max = lp.prompt_lookup ? 16u : 1u;

        struct llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = std::max<uint32_t>(256u, req_ctx);
        cparams.n_batch         = std::min<uint32_t>(cparams.n_ctx, desired_batch);
        cparams.n_ubatch        = std::min<uint32_t>(cparams.n_batch, desired_ubatch);
        cparams.n_seq_max       = 1;
        cparams.kv_unified      = true;
        cparams.type_k          = tk;
        cparams.type_v          = tv;
        cparams.n_threads       = tg;
        cparams.n_threads_batch = tb;
        cparams.offload_kqv     = (lp.offload_kqv != 0);
        cparams.no_perf         = !lp.enable_perf;
        apply_flash_attn_mode_param(cparams, resolved_fa);
        if (!sm->is_encoder_only) {
            apply_n_outputs_max_param(cparams, out_max);
        }

        std::unique_ptr<llama_context, decltype(&llama_free)> lctx(
            llama_init_from_model(sm->model, cparams), &llama_free);
        if (!lctx) {
            write_err("Failed to allocate llama_context from shared infer_model.");
            return nullptr;
        }
        llama_set_abort_callback(lctx.get(), internal_abort_cb, raw_ctx);

        const uint32_t actual_n_ctx = llama_n_ctx_seq(lctx.get());
        std::string serr;
        struct llama_sampler* pen = nullptr;
        UniqueSampler sampler = create_sampler(
            raw_ctx->sampler_params, sm->model, actual_n_ctx, raw_ctx->grammar_gbnf, serr, &pen);
        if (!sampler) {
            write_err(serr.c_str());
            return nullptr;
        }

        raw_ctx->shared_model           = sm;
        raw_ctx->model                  = sm->model;
        raw_ctx->lctx                   = lctx.release();
        raw_ctx->sampler                = sampler.release();
        raw_ctx->penalty_smpl           = pen;
        raw_ctx->special_lookup         = sm->special_lookup;
        raw_ctx->model_fingerprint      = sm->model_fingerprint;
        raw_ctx->n_ctx                  = actual_n_ctx;
        raw_ctx->loaded_model_path      = sm->path;
        raw_ctx->loaded_model_params    = lp;
        raw_ctx->loaded_model_params.chat_template = nullptr;
        raw_ctx->loaded_gpu_layers      = sm->actual_gpu_layers;
        raw_ctx->n_batch_active         = llama_n_batch(raw_ctx->lctx);
        raw_ctx->n_ubatch_active        = llama_n_ubatch(raw_ctx->lctx);
        raw_ctx->n_threads_active       = tg;
        raw_ctx->n_threads_batch_active = tb;
        raw_ctx->flash_attn_active      = (resolved_fa != INFER_FLASH_ATTN_DISABLED);
        raw_ctx->model_size_bytes       = sm->model_size_bytes;
        raw_ctx->kv_cache_bytes_est     = static_cast<uint64_t>(actual_n_ctx) *
            calc_kv_bytes_per_layer_token(sm->n_head_kv, sm->head_dim_k, sm->head_dim_v, tk, tv) *
            static_cast<uint64_t>(std::max<int32_t>(0, ml));
        raw_ctx->backend_name           = sm->backend_name;
        raw_ctx->n_outputs_max_active   = out_max;
        raw_ctx->prompt_lookup_enabled  = lp.prompt_lookup;
        raw_ctx->last_model_load_ms     = monotonic_ms() - t0;
        if (lp.chat_template) {
            raw_ctx->custom_chat_template = lp.chat_template;
        }
        (void)ensure_reusable_batch(raw_ctx, static_cast<int32_t>(std::max<uint32_t>(1u, raw_ctx->n_batch_active)));
        attach_optimal_threadpools_locked(raw_ctx, full_gpu);

        return ctx_guard.release();
    } catch (const std::exception& e) {
        write_err(e.what());
        return nullptr;
    } catch (...) {
        write_err("Unknown exception in infer_ctx_create_from_model.");
        return nullptr;
    }
}

bool infer_set_sampler(infer_ctx* ctx, const infer_sampler_params* params) {
    if (!ctx || !params) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot change sampler while context is busy.");
        return false;
    }

    if (params->struct_size == 0) {
        ctx->set_error("Invalid infer_sampler_params struct_size (must be non-zero).");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        infer_sampler_params safe_params{};
        size_t copy_sz = std::min<size_t>(params->struct_size, sizeof(infer_sampler_params));
        std::memcpy(&safe_params, params, copy_sz);
        safe_params.struct_size = sizeof(infer_sampler_params);

        std::string err;
        struct llama_sampler* new_pen = nullptr;
        UniqueSampler new_sampler = create_sampler(
            safe_params, ctx->model, ctx->n_ctx, ctx->grammar_gbnf, err, &new_pen);
        if (!new_sampler) {
            ctx->set_error(err);
            return false;
        }

        if (ctx->sampler) {
            llama_sampler_free(ctx->sampler);
        }
        ctx->sampler        = new_sampler.release();
        ctx->penalty_smpl   = new_pen;
        ctx->sampler_params = safe_params;
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_sampler.");
        return false;
    }
}

bool infer_set_chat_template(infer_ctx* ctx, const char* custom_template) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot change chat template while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ctx->custom_chat_template = custom_template ? custom_template : "";
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_chat_template.");
        return false;
    }
}


 
 
 bool infer_get_model_info(infer_ctx* ctx, infer_model_info* out_info) {
    if (!ctx || !out_info || ctx->shutting_down.load(std::memory_order_acquire)) return false;
    if (out_info->struct_size == 0) {
        ctx->set_error("Invalid infer_model_info struct_size (must be non-zero).");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("No active model loaded.");
            return false;
        }

        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        infer_model_info tmp{};
        tmp.struct_size         = sizeof(infer_model_info);
        tmp.n_ctx_train         = static_cast<uint32_t>(llama_model_n_ctx_train(ctx->model));
        tmp.n_embd              = static_cast<uint32_t>(llama_model_n_embd(ctx->model));
        tmp.n_layer             = static_cast<uint32_t>(llama_model_n_layer(ctx->model));
        tmp.n_head              = static_cast<uint32_t>(llama_model_n_head(ctx->model));
        tmp.vocab_size          = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0;
        tmp.n_ctx_active        = ctx->n_ctx;
        tmp.n_gpu_layers_active = ctx->loaded_gpu_layers;
        tmp.n_batch_active      = ctx->n_batch_active;
        tmp.n_ubatch_active     = ctx->n_ubatch_active;
        tmp.model_size_bytes    = ctx->model_size_bytes;
        tmp.kv_cache_bytes_est  = ctx->kv_cache_bytes_est;
        tmp.flash_attn_active   = ctx->flash_attn_active;
        copy_cstr_trunc(tmp.backend_name, sizeof(tmp.backend_name), ctx->backend_name.c_str());

        llama_model_desc(ctx->model, tmp.description, sizeof(tmp.description));

        size_t copy_sz = std::min<size_t>(out_info->struct_size, sizeof(infer_model_info));
        tmp.struct_size = static_cast<uint32_t>(copy_sz);
        std::memcpy(out_info, &tmp, copy_sz);
        return true;
    } catch (...) {
        return false;
    }
}

size_t infer_get_last_error(infer_ctx* ctx, char* out_buf, size_t buf_size) {
    if (!ctx) return 0;
    try {
        std::lock_guard<std::mutex> lock(ctx->err_mutex);
        const size_t full_len = ctx->last_error.size();
        if (out_buf && buf_size > 0) {
            size_t copy_len = std::min(buf_size - 1, full_len);
            std::memcpy(out_buf, ctx->last_error.c_str(), copy_len);
            out_buf[copy_len] = '\0';
        }
        return full_len;
    } catch (...) {
        return 0;
    }
}

bool infer_last_success(infer_ctx* ctx) {
    return ctx ? ctx->last_success.load(std::memory_order_acquire) : false;
}

int32_t infer_tokenize_count(infer_ctx* ctx, const char* text, bool add_special) {
    if (!ctx || !text || ctx->shutting_down.load(std::memory_order_acquire)) return -1;

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->model) return -1;
        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) return -1;

        std::string safe_text = neutralize_special_fast(text, ctx->special_lookup);
        int32_t count = 0;
        if (!tokenize_checked(vocab, safe_text.c_str(), safe_text.size(), add_special, true, nullptr, &count)) {
            return -1;
        }
        return count;
    } catch (...) {
        return -1;
    }
}

  

uint32_t infer_get_kv_cache_token_count(infer_ctx* ctx) {
    if (!ctx) return 0;
    return static_cast<uint32_t>(std::max(0, ctx->n_past.load(std::memory_order_relaxed)));
}

bool infer_set_stop_sequences(infer_ctx* ctx, const char* const* stop_words, size_t num_words) {
    if (!ctx) return false;
    if (num_words > 0 && !stop_words) {
        ctx->set_error("stop_words pointer cannot be null when num_words > 0.");
        return false;
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot change stop sequences while context is busy.");
        return false;
    }

    try {
        std::vector<std::string> validated;
        validated.reserve(num_words);
        for (size_t i = 0; i < num_words; ++i) {
            if (!stop_words[i]) {
                ctx->set_error("Stop sequence entry cannot be null.");
                return false;
            }
            size_t slen = std::strlen(stop_words[i]);
            if (slen == 0 || slen > 256) {
                ctx->set_error("Stop sequence length must be between 1 and 256 bytes.");
                return false;
            }
            validated.emplace_back(stop_words[i], slen);
        }

        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ctx->stop_words = std::move(validated);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_stop_sequences.");
        return false;
    }
}

bool infer_set_grammar(infer_ctx* ctx, const char* grammar_gbnf) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot change grammar while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        std::string new_grammar = grammar_gbnf ? grammar_gbnf : "";

        if (!ctx->model) {
            ctx->grammar_gbnf = std::move(new_grammar);
            return true;
        }

        std::string err;
        struct llama_sampler* new_pen = nullptr;
        UniqueSampler new_sampler = create_sampler(
            ctx->sampler_params, ctx->model, ctx->n_ctx, new_grammar, err, &new_pen);
        if (!new_sampler) {
            ctx->set_error(err);
            return false;
        }

        if (ctx->sampler) {
            llama_sampler_free(ctx->sampler);
        }
        ctx->sampler      = new_sampler.release();
        ctx->penalty_smpl = new_pen;
        ctx->grammar_gbnf = std::move(new_grammar);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_set_grammar.");
        return false;
    }
}

bool infer_memory_clear(infer_ctx* ctx) {
    if (!ctx) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot clear memory while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ctx->clear_error();
        invalidate_kv(ctx);
        if (ctx->sampler) {
            llama_sampler_reset(ctx->sampler);
        }
        ctx->chat_history.clear();
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception in infer_memory_clear.");
        return false;
    }
}

bool infer_state_save(infer_ctx* ctx, const char* filepath) {
    if (!ctx || !filepath) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot save state while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->lctx || !ctx->model) {
            ctx->set_error("Model and context must be active to save state.");
            return false;
        }

        size_t state_size = llama_state_seq_get_size(ctx->lctx, 0);
        if (state_size == 0 || static_cast<uint64_t>(state_size) > MAX_STATE_FILE_SIZE) {
            ctx->set_error("Invalid state size retrieved from context.");
            return false;
        }

        if (ctx->active_kv_tokens.size() > UINT32_MAX || ctx->chat_history.size() > UINT32_MAX) {
            ctx->set_error("History or token count exceeds serialization limit.");
            return false;
        }

        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        uint32_t vocab_size = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0;

        std::vector<uint8_t> kv_buffer(state_size);
        size_t written = llama_state_seq_get_data(ctx->lctx, kv_buffer.data(), kv_buffer.size(), 0);
        if (written == 0 || written > kv_buffer.size()) {
            ctx->set_error("Failed to extract sequence state data.");
            return false;
        }
        kv_buffer.resize(written);

        std::vector<uint8_t> hist_buf;
        uint32_t active_tok_count = static_cast<uint32_t>(ctx->active_kv_tokens.size());
        uint32_t msg_count        = static_cast<uint32_t>(ctx->chat_history.size());

        auto append_bytes = [&hist_buf](const void* src, size_t len) {
            const auto* p = static_cast<const uint8_t*>(src);
            hist_buf.insert(hist_buf.end(), p, p + len);
        };

        append_bytes(&active_tok_count, sizeof(active_tok_count));
        if (active_tok_count > 0) {
            append_bytes(ctx->active_kv_tokens.data(), static_cast<size_t>(active_tok_count) * sizeof(llama_token));
        }

        append_bytes(&msg_count, sizeof(msg_count));
        for (const auto& msg : ctx->chat_history) {
            if (msg.role.size() > UINT32_MAX || msg.content.size() > UINT32_MAX) {
                ctx->set_error("Chat message length exceeds uint32_t limit.");
                return false;
            }
            uint32_t rlen = static_cast<uint32_t>(msg.role.size());
            uint32_t clen = static_cast<uint32_t>(msg.content.size());
            append_bytes(&rlen, sizeof(rlen));
            append_bytes(msg.role.data(), rlen);
            append_bytes(&clen, sizeof(clen));
            append_bytes(msg.content.data(), clen);
        }

        if (hist_buf.size() > UINT32_MAX ||
            static_cast<uint64_t>(kv_buffer.size()) + static_cast<uint64_t>(hist_buf.size()) > MAX_STATE_FILE_SIZE) {
            ctx->set_error("Serialized history size exceeds state file limits.");
            return false;
        }

        std::string temp_filepath = make_tmp_path(filepath);
        TmpGuard tmp_guard{temp_filepath, false};

        ScopedFile f(open_tmp_exclusive(temp_filepath));
        if (!f) {
            ctx->set_error("Failed to open file for state write: " + temp_filepath);
            return false;
        }
        tmp_guard.armed = true;

        StateFileHeader header{};
        header.magic         = STATE_MAGIC;
        header.version       = STATE_VERSION;
        header.n_ctx         = ctx->n_ctx;
        header.n_past        = static_cast<uint32_t>(std::max(0, ctx->n_past.load(std::memory_order_relaxed)));
        header.vocab_size    = vocab_size;
        header.n_embd        = static_cast<uint32_t>(llama_model_n_embd(ctx->model));
        header.n_layer       = static_cast<uint32_t>(llama_model_n_layer(ctx->model));
        header.n_head        = static_cast<uint32_t>(llama_model_n_head(ctx->model));
        header.fingerprint   = ctx->model_fingerprint ? ctx->model_fingerprint : compute_model_fingerprint(ctx->model);
        header.payload_crc   = 0;
        header.history_bytes = static_cast<uint32_t>(hist_buf.size());
        header.data_size     = static_cast<uint64_t>(kv_buffer.size()) + static_cast<uint64_t>(hist_buf.size());

        uint32_t crc = update_crc32(0, &header, sizeof(header));
        crc = update_crc32(crc, kv_buffer.data(), kv_buffer.size());
        crc = update_crc32(crc, hist_buf.data(), hist_buf.size());
        header.payload_crc = crc;

        if (std::fwrite(&header, sizeof(header), 1, f.get()) != 1 ||
            (!kv_buffer.empty() && std::fwrite(kv_buffer.data(), 1, kv_buffer.size(), f.get()) != kv_buffer.size()) ||
            (!hist_buf.empty() && std::fwrite(hist_buf.data(), 1, hist_buf.size(), f.get()) != hist_buf.size())) {
            ctx->set_error("Failed to complete writing state data.");
            return false;
        }

        if (!sync_file(f.get()) || std::fclose(f.release()) != 0) {
            ctx->set_error("Failed to flush and close temporary state file.");
            return false;
        }

        bool rename_ok = false;
#if defined(_WIN32)
        int wtmp_len = MultiByteToWideChar(CP_UTF8, 0, temp_filepath.c_str(), -1, nullptr, 0);
        int wdst_len = MultiByteToWideChar(CP_UTF8, 0, filepath, -1, nullptr, 0);
        if (wtmp_len > 0 && wdst_len > 0) {
            std::vector<wchar_t> wtmp(static_cast<size_t>(wtmp_len));
            std::vector<wchar_t> wdst(static_cast<size_t>(wdst_len));
            MultiByteToWideChar(CP_UTF8, 0, temp_filepath.c_str(), -1, wtmp.data(), wtmp_len);
            MultiByteToWideChar(CP_UTF8, 0, filepath, -1, wdst.data(), wdst_len);
            rename_ok = (MoveFileExW(wtmp.data(), wdst.data(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0);
        }
#else
        rename_ok = (std::rename(temp_filepath.c_str(), filepath) == 0);
        if (rename_ok) {
            sync_parent_dir(filepath);
        }
#endif

        if (!rename_ok) {
            ctx->set_error("Atomic rename failed for saved state file.");
            return false;
        }

        tmp_guard.armed = false;
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception during infer_state_save.");
        return false;
    }
}

bool infer_state_load(infer_ctx* ctx, const char* filepath) {
    if (!ctx || !filepath) return false;
    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Cannot load state while context is busy.");
        return false;
    }

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        if (!ctx->lctx || !ctx->model) {
            ctx->set_error("Model and context must be active to load state.");
            return false;
        }

        ScopedFile f(open_file_utf8(filepath, "rb"));
        if (!f) {
            ctx->set_error("Failed to open state file for reading: " + std::string(filepath));
            return false;
        }

        uint64_t file_len = 0;
        if (!file_size_64(f.get(), file_len) || file_len < sizeof(StateFileHeader)) {
            ctx->set_error("State file corrupted or smaller than header.");
            return false;
        }

        StateFileHeader header{};
        if (std::fread(&header, sizeof(header), 1, f.get()) != 1) {
            ctx->set_error("Incomplete or missing state file header.");
            return false;
        }

        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        uint32_t current_vocab = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0;
        uint64_t current_fp = ctx->model_fingerprint ? ctx->model_fingerprint : compute_model_fingerprint(ctx->model);

        if (header.magic != STATE_MAGIC ||
            (header.version != STATE_VERSION && header.version != STATE_VERSION_V3) ||
            header.fingerprint != current_fp ||
            header.n_past > ctx->n_ctx ||
            header.vocab_size != current_vocab ||
            header.n_embd != static_cast<uint32_t>(llama_model_n_embd(ctx->model)) ||
            header.n_layer != static_cast<uint32_t>(llama_model_n_layer(ctx->model)) ||
            header.n_head != static_cast<uint32_t>(llama_model_n_head(ctx->model)) ||
            header.data_size == 0 ||
            header.data_size > MAX_STATE_FILE_SIZE ||
            header.history_bytes > header.data_size ||
            file_len != sizeof(StateFileHeader) + header.data_size) {
            ctx->set_error("Incompatible, corrupted, or truncated state file.");
            return false;
        }

        uint64_t kv_bytes = header.data_size - header.history_bytes;
        if (kv_bytes > static_cast<uint64_t>(SIZE_MAX)) {
            ctx->set_error("State file KV payload exceeds addressable memory.");
            return false;
        }

        std::vector<uint8_t> kv_buffer(static_cast<size_t>(kv_bytes));
        if (kv_bytes > 0 && std::fread(kv_buffer.data(), 1, static_cast<size_t>(kv_bytes), f.get()) != static_cast<size_t>(kv_bytes)) {
            ctx->set_error("Corrupted or truncated state payload in file.");
            return false;
        }

        std::vector<uint8_t> hist_buf(header.history_bytes);
        if (header.history_bytes > 0) {
            if (std::fread(hist_buf.data(), 1, header.history_bytes, f.get()) != header.history_bytes) {
                ctx->set_error("Corrupted chat history payload in state file.");
                return false;
            }
        }

        const uint32_t expected_crc = header.payload_crc;
        StateFileHeader header_for_crc = header;
        header_for_crc.payload_crc = 0;

        uint32_t computed_crc = update_crc32(0, &header_for_crc, sizeof(header_for_crc));
        computed_crc = update_crc32(computed_crc, kv_buffer.data(), kv_buffer.size());
        computed_crc = update_crc32(computed_crc, hist_buf.data(), hist_buf.size());

        if (computed_crc != expected_crc) {
            ctx->set_error("State file CRC32 checksum mismatch.");
            return false;
        }

        std::vector<llama_token> restored_kv;
        std::vector<OwnedMsg> restored_history;

        if (header.history_bytes > 0) {
            const uint8_t* ptr = hist_buf.data();
            const uint8_t* end = ptr + hist_buf.size();

            auto read_bytes = [&ptr, end](void* dst, size_t len) -> bool {
                if (len > static_cast<size_t>(end - ptr)) return false;
                std::memcpy(dst, ptr, len);
                ptr += len;
                return true;
            };

            uint32_t active_tok_count = 0;
            if (!read_bytes(&active_tok_count, sizeof(active_tok_count)) || active_tok_count > ctx->n_ctx) {
                ctx->set_error("Corrupted active token count in state file.");
                return false;
            }
            if (active_tok_count > 0) {
                restored_kv.resize(active_tok_count);
                if (!read_bytes(restored_kv.data(), static_cast<size_t>(active_tok_count) * sizeof(llama_token))) {
                    ctx->set_error("Truncated active tokens in state file.");
                    return false;
                }
            }

            uint32_t msg_count = 0;
            if (!read_bytes(&msg_count, sizeof(msg_count))) {
                ctx->set_error("Corrupted message count in state file.");
                return false;
            }
            for (uint32_t i = 0; i < msg_count; ++i) {
                uint32_t rlen = 0, clen = 0;
                if (!read_bytes(&rlen, sizeof(rlen)) || rlen > static_cast<size_t>(end - ptr)) {
                    ctx->set_error("Corrupted role length in state file.");
                    return false;
                }
                std::string r(rlen, '\0');
                if (!read_bytes(&r[0], rlen)) {
                    ctx->set_error("Truncated message role in state file.");
                    return false;
                }
                if (!is_valid_role(r.c_str())) {
                    ctx->set_error("Invalid message role in state file.");
                    return false;
                }

                if (!read_bytes(&clen, sizeof(clen)) || clen > static_cast<size_t>(end - ptr)) {
                    ctx->set_error("Corrupted content length in state file.");
                    return false;
                }
                std::string c(clen, '\0');
                if (!read_bytes(&c[0], clen)) {
                    ctx->set_error("Truncated message content in state file.");
                    return false;
                }
                c = neutralize_special_fast(c.c_str(), ctx->special_lookup);

                restored_history.push_back({ std::move(r), std::move(c) });
            }
        }

        size_t loaded = 0;
        if (header.version == STATE_VERSION) {
            invalidate_kv(ctx);
            loaded = llama_state_seq_set_data(ctx->lctx, kv_buffer.data(), kv_buffer.size(), 0);
        } else {
            loaded = llama_state_set_data(ctx->lctx, kv_buffer.data(), kv_buffer.size());
        }
        if (loaded == 0 || loaded != static_cast<size_t>(kv_bytes)) {
            invalidate_kv(ctx);
            if (ctx->sampler) llama_sampler_reset(ctx->sampler);
            ctx->chat_history.clear();
            ctx->set_error("Failed to restore context state data.");
            return false;
        }

        if (ctx->sampler) {
            llama_sampler_reset(ctx->sampler);
        }

        const llama_pos pmax = llama_memory_seq_pos_max(llama_get_memory(ctx->lctx), 0);
        const int restored_n_past = (pmax >= 0) ? static_cast<int>(pmax) + 1 : 0;

        if (restored_kv.size() != static_cast<size_t>(restored_n_past)) {
            invalidate_kv(ctx);
            ctx->chat_history.clear();
            ctx->set_error("State file active_kv_tokens count does not match restored KV cache positions.");
            return false;
        }

        ctx->n_past.store(restored_n_past, std::memory_order_relaxed);
        ctx->kv_shifted = false;
        ctx->chat_history = std::move(restored_history);
        ctx->active_kv_tokens = std::move(restored_kv);
        if (ctx->draft_lctx) {
            llama_memory_clear(llama_get_memory(ctx->draft_lctx), false);
        }
        ctx->draft_kv_tokens.clear();

        // Restore n_keep for leading system/developer messages so future shifts preserve them
        ctx->n_keep = 0;
        if (!ctx->chat_history.empty() && vocab) {
            std::vector<struct llama_chat_message> lmsgs;
            lmsgs.reserve(ctx->chat_history.size());
            for (const auto& m : ctx->chat_history) {
                lmsgs.push_back({ m.role.c_str(), m.content.c_str() });
            }
            ctx->n_keep = compute_system_keep_tokens(ctx, vocab, lmsgs, llama_vocab_get_add_bos(vocab));
        }
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception during infer_state_load.");
        return false;
    }
}



int32_t infer_get_embedding_dim(infer_ctx* ctx) {
    if (!ctx || ctx->shutting_down.load(std::memory_order_acquire)) return 0;
    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        return ctx->model ? llama_model_n_embd(ctx->model) : 0;
    } catch (...) {
        return 0;
    }
}
 

bool infer_get_embeddings_ex(infer_ctx* ctx, const char* text, float* out_vec, size_t vec_len, bool normalize) {
    if (!ctx) return false;
    if (!text || !out_vec) {
        ctx->set_error("Text and output buffer cannot be null.");
        ctx->last_success.store(false, std::memory_order_release);
        return false;
    }

    size_t text_len = std::strlen(text);
    if (text_len > static_cast<size_t>(INT32_MAX)) {
        ctx->set_error("Input text length exceeds maximum limit.");
        ctx->last_success.store(false, std::memory_order_release);
        return false;
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Context is busy.");
        return false;
    }

    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->clear_error();
    ctx->last_success.store(false, std::memory_order_release);

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ThreadpoolPauseGuard tp_pause_guard{ctx};
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("Model and context must be active to generate embeddings.");
            return false;
        }

        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) {
            ctx->set_error("Model has no vocabulary.");
            return false;
        }

        int n_embd = llama_model_n_embd(ctx->model);
        if (n_embd <= 0 || vec_len < static_cast<size_t>(n_embd)) {
            ctx->set_error("Output buffer smaller than model embedding dimensions.");
            return false;
        }

        bool add_bos = want_bos(vocab, text);
        std::vector<llama_token> tokens;
        if (!tokenize_checked(vocab, text, text_len, add_bos, false, &tokens) || tokens.empty()) {
            ctx->set_error("Embedding tokenization failed or text is empty.");
            return false;
        }

        invalidate_kv(ctx);

        const int effective_batch_cap = static_cast<int>(llama_n_batch(ctx->lctx));
        const bool is_pooled = (llama_pooling_type(ctx->lctx) != LLAMA_POOLING_TYPE_NONE);
        if (tokens.size() > static_cast<size_t>(effective_batch_cap) && is_pooled) {
            ctx->set_error("Input exceeds batch size; pooled embeddings cannot be chunked.");
            return false;
        }

        struct EmbeddingModeGuard {
            infer_ctx* c;
            ~EmbeddingModeGuard() {
                llama_set_embeddings(c->lctx, false);
                invalidate_kv(c);
            }
        } embd_guard{ctx};

        if (effective_batch_cap <= 0 || !ensure_reusable_batch(ctx, effective_batch_cap)) {
            ctx->set_error("Failed to prepare reusable llama_batch buffers for embeddings.");
            return false;
        }

        struct llama_batch& batch = ctx->reusable_batch;

        if (!is_pooled && tokens.size() > 1) {
            // For causal non-pooled models (which use n_outputs_max=1 to save 300+ MiB VRAM),
            // prefill tokens [0..N-2] with embeddings disabled and extract the final token's hidden state.
            llama_set_embeddings(ctx->lctx, false);
            const size_t prefix_count = tokens.size() - 1;
            for (size_t i = 0; i < prefix_count; ) {
                if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                    ctx->set_error("Embedding generation aborted.");
                    return false;
                }
                const int chunk = std::min<int>(effective_batch_cap, static_cast<int>(prefix_count - i));
                batch.n_tokens = chunk;
                for (int j = 0; j < chunk; ++j) {
                    const size_t idx   = i + static_cast<size_t>(j);
                    batch.token[j]     = tokens[idx];
                    batch.pos[j]       = static_cast<llama_pos>(idx);
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j]    = false;
                }
                if (llama_decode(ctx->lctx, batch) != 0) {
                    ctx->set_error("Failed to decode prompt prefix for embedding generation.");
                    return false;
                }
                i += static_cast<size_t>(chunk);
            }

            if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                ctx->set_error("Embedding generation aborted.");
                return false;
            }

            llama_set_embeddings(ctx->lctx, true);
            batch.n_tokens     = 1;
            batch.token[0]     = tokens.back();
            batch.pos[0]       = static_cast<llama_pos>(tokens.size() - 1);
            batch.n_seq_id[0]  = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0]    = true;
            if (llama_decode(ctx->lctx, batch) != 0) {
                ctx->set_error("Failed to decode final token for embedding generation.");
                return false;
            }
        } else {
            llama_set_embeddings(ctx->lctx, true);
            for (size_t i = 0; i < tokens.size(); ) {
                if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                    ctx->set_error("Embedding generation aborted.");
                    return false;
                }

                const int chunk = std::min<int>(effective_batch_cap, static_cast<int>(tokens.size() - i));
                batch.n_tokens = chunk;

                for (int j = 0; j < chunk; ++j) {
                    const size_t idx   = i + static_cast<size_t>(j);
                    batch.token[j]     = tokens[idx];
                    batch.pos[j]       = static_cast<llama_pos>(idx);
                    batch.n_seq_id[j]  = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j]    = (idx == tokens.size() - 1);
                }

                if (llama_decode(ctx->lctx, batch) != 0) {
                    ctx->set_error("Failed to decode prompt for embedding generation.");
                    return false;
                }

                i += static_cast<size_t>(chunk);
            }
        }

        const float* embd = llama_get_embeddings_seq(ctx->lctx, 0);
        if (!embd) embd = llama_get_embeddings_ith(ctx->lctx, -1);
        if (!embd) embd = llama_get_embeddings(ctx->lctx);

        if (!embd) {
            ctx->set_error("Failed to extract embeddings from context.");
            return false;
        }

        std::memcpy(out_vec, embd, static_cast<size_t>(n_embd) * sizeof(float));

        if (normalize) {
            double sum_sq = 0.0;
            for (int i = 0; i < n_embd; ++i) {
                sum_sq += static_cast<double>(out_vec[i]) * static_cast<double>(out_vec[i]);
            }
            if (sum_sq > 0.0) {
                const float inv_norm = static_cast<float>(1.0 / std::sqrt(sum_sq));
                for (int i = 0; i < n_embd; ++i) {
                    out_vec[i] *= inv_norm;
                }
            }
        }

        ctx->last_success.store(true, std::memory_order_release);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception during infer_get_embeddings.");
        return false;
    }
}

bool infer_get_embeddings(infer_ctx* ctx, const char* text, float* out_vec, size_t vec_len) {
    return infer_get_embeddings_ex(ctx, text, out_vec, vec_len, false);
}

bool infer_get_embeddings_batch(infer_ctx* ctx, const char* const* texts, size_t num_texts, float* out_vecs, size_t stride_floats, bool normalize) {
    if (!ctx) return false;
    if (num_texts == 0) return true;
    if (!texts || !out_vecs) {
        ctx->set_error("texts and out_vecs cannot be null.");
        ctx->last_success.store(false, std::memory_order_release);
        return false;
    }
    for (size_t i = 0; i < num_texts; ++i) {
        if (!texts[i]) {
            ctx->set_error("Input text entry cannot be null.");
            ctx->last_success.store(false, std::memory_order_release);
            return false;
        }
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Context is busy.");
        return false;
    }
    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->clear_error();
    ctx->last_success.store(false, std::memory_order_release);

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ThreadpoolPauseGuard tp_pause_guard{ctx};
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("Model and context must be active to generate embeddings.");
            return false;
        }
        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        const int n_embd = llama_model_n_embd(ctx->model);
        if (!vocab || n_embd <= 0) {
            ctx->set_error("Model has no vocabulary or invalid embedding dimension.");
            return false;
        }
        const size_t stride = (stride_floats == 0) ? static_cast<size_t>(n_embd) : stride_floats;
        if (stride < static_cast<size_t>(n_embd)) {
            ctx->set_error("Output stride smaller than model embedding dimension.");
            return false;
        }

        const bool is_pooled = (llama_pooling_type(ctx->lctx) != LLAMA_POOLING_TYPE_NONE);
        const int effective_batch_cap = static_cast<int>(llama_n_batch(ctx->lctx));
        if (effective_batch_cap <= 0 || !ensure_reusable_batch(ctx, effective_batch_cap)) {
            ctx->set_error("Failed to prepare reusable llama_batch buffers for batch embeddings.");
            return false;
        }

        std::vector<std::vector<llama_token>> tok_lists(num_texts);
        for (size_t i = 0; i < num_texts; ++i) {
            const size_t tlen = std::strlen(texts[i]);
            if (tlen > static_cast<size_t>(INT32_MAX) ||
                !tokenize_checked(vocab, texts[i], tlen, want_bos(vocab, texts[i]), false, &tok_lists[i]) ||
                tok_lists[i].empty()) {
                ctx->set_error("Batch embedding tokenization failed or text is empty.");
                return false;
            }
            if (is_pooled && tok_lists[i].size() > static_cast<size_t>(effective_batch_cap)) {
                ctx->set_error("Batch embedding input exceeds batch size; pooled embeddings cannot be chunked.");
                return false;
            }
        }

        if (is_pooled) {
            const uint32_t want_seqs = static_cast<uint32_t>(std::min<size_t>(num_texts, 32u));
            if (!ensure_target_ctx_caps_locked(ctx, want_seqs, want_seqs)) {
                ctx->set_error("Failed to configure multi-sequence context for batch embeddings.");
                return false;
            }
        }

        struct BatchEmbdGuard {
            infer_ctx* c;
            ~BatchEmbdGuard() {
                llama_set_embeddings(c->lctx, false);
                invalidate_kv(c);
            }
        } embd_guard{ctx};

        auto write_norm_vec = [&](const float* src, float* dst) {
            std::memcpy(dst, src, static_cast<size_t>(n_embd) * sizeof(float));
            if (normalize) {
                double norm_sq = 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    norm_sq += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                }
                const float inv = (norm_sq > 0.0) ? static_cast<float>(1.0 / std::sqrt(norm_sq)) : 0.0f;
                for (int d = 0; d < n_embd; ++d) dst[d] *= inv;
            }
        };

        struct llama_batch& batch = ctx->reusable_batch;
        const uint32_t seq_cap = std::max<uint32_t>(1u, llama_n_seq_max(ctx->lctx));

        if (is_pooled) {
            llama_set_embeddings(ctx->lctx, true);
            size_t idx = 0;
            while (idx < num_texts) {
                if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                    ctx->set_error("Batch embedding generation aborted.");
                    return false;
                }
                llama_memory_clear(llama_get_memory(ctx->lctx), false);
                int32_t total_toks = 0;
                size_t batch_end = idx;
                while (batch_end < num_texts &&
                       (batch_end - idx) < static_cast<size_t>(seq_cap) &&
                       total_toks + static_cast<int32_t>(tok_lists[batch_end].size()) <= effective_batch_cap) {
                    total_toks += static_cast<int32_t>(tok_lists[batch_end].size());
                    ++batch_end;
                }
                int32_t cursor = 0;
                for (size_t k = idx; k < batch_end; ++k) {
                    const llama_seq_id sid = static_cast<llama_seq_id>(k - idx);
                    const auto& tks = tok_lists[k];
                    for (size_t p = 0; p < tks.size(); ++p) {
                        batch.token[cursor]     = tks[p];
                        batch.pos[cursor]       = static_cast<llama_pos>(p);
                        batch.n_seq_id[cursor]  = 1;
                        batch.seq_id[cursor][0] = sid;
                        batch.logits[cursor]    = (p + 1 == tks.size());
                        ++cursor;
                    }
                }
                batch.n_tokens = cursor;
                if (llama_decode(ctx->lctx, batch) != 0) {
                    ctx->set_error("llama_decode failed during batch embedding generation.");
                    return false;
                }
                for (size_t k = idx; k < batch_end; ++k) {
                    const llama_seq_id sid = static_cast<llama_seq_id>(k - idx);
                    const float* emb = llama_get_embeddings_seq(ctx->lctx, sid);
                    if (!emb) {
                        ctx->set_error("Failed to retrieve pooled batch embedding.");
                        return false;
                    }
                    write_norm_vec(emb, out_vecs + k * stride);
                }
                idx = batch_end;
            }
        } else {
            for (size_t k = 0; k < num_texts; ++k) {
                if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                    ctx->set_error("Batch embedding generation aborted.");
                    return false;
                }
                llama_memory_clear(llama_get_memory(ctx->lctx), false);
                const auto& tks = tok_lists[k];
                if (tks.size() > 1) {
                    llama_set_embeddings(ctx->lctx, false);
                    const size_t prefix_count = tks.size() - 1;
                    for (size_t i = 0; i < prefix_count; ) {
                        const int chunk = std::min<int>(effective_batch_cap, static_cast<int>(prefix_count - i));
                        batch.n_tokens = chunk;
                        for (int j = 0; j < chunk; ++j) {
                            const size_t tidx  = i + static_cast<size_t>(j);
                            batch.token[j]     = tks[tidx];
                            batch.pos[j]       = static_cast<llama_pos>(tidx);
                            batch.n_seq_id[j]  = 1;
                            batch.seq_id[j][0] = 0;
                            batch.logits[j]    = false;
                        }
                        if (llama_decode(ctx->lctx, batch) != 0) {
                            ctx->set_error("Failed to decode prefix in batch embeddings.");
                            return false;
                        }
                        i += static_cast<size_t>(chunk);
                    }
                }
                llama_set_embeddings(ctx->lctx, true);
                batch.n_tokens     = 1;
                batch.token[0]     = tks.back();
                batch.pos[0]       = static_cast<llama_pos>(tks.size() - 1);
                batch.n_seq_id[0]  = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0]    = true;
                if (llama_decode(ctx->lctx, batch) != 0) {
                    ctx->set_error("Failed to decode final token in batch embeddings.");
                    return false;
                }
                const float* emb = llama_get_embeddings_ith(ctx->lctx, -1);
                if (!emb) {
                    ctx->set_error("Failed to retrieve causal batch embedding.");
                    return false;
                }
                write_norm_vec(emb, out_vecs + k * stride);
            }
        }

        ctx->last_success.store(true, std::memory_order_release);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception during infer_get_embeddings_batch.");
        return false;
    }
}

int32_t infer_get_pooling_type(infer_ctx* ctx) {
    if (!ctx || !ctx->lctx) return -1;
    std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
    return ctx->lctx ? static_cast<int32_t>(llama_pooling_type(ctx->lctx)) : -1;
}

bool infer_rerank(infer_ctx* ctx, const char* query, const char* const* documents, size_t num_docs, float* out_scores) {
    if (!ctx) return false;
    if (num_docs == 0) return true;
    if (!query || !documents || !out_scores) {
        ctx->set_error("query, documents, and out_scores cannot be null.");
        ctx->last_success.store(false, std::memory_order_release);
        return false;
    }
    for (size_t i = 0; i < num_docs; ++i) {
        if (!documents[i]) {
            ctx->set_error("Document entry cannot be null.");
            ctx->last_success.store(false, std::memory_order_release);
            return false;
        }
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Context is busy.");
        return false;
    }
    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->clear_error();
    ctx->last_success.store(false, std::memory_order_release);

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        ThreadpoolPauseGuard tp_pause_guard{ctx};
        if (!ctx->model || !ctx->lctx) {
            ctx->set_error("Model and context must be active for reranking.");
            return false;
        }
        if (llama_pooling_type(ctx->lctx) != LLAMA_POOLING_TYPE_RANK) {
            ctx->set_error("Loaded model is not a reranker (pooling_type != LLAMA_POOLING_TYPE_RANK).");
            return false;
        }
        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        if (!vocab) {
            ctx->set_error("Model has no vocabulary.");
            return false;
        }

        const int effective_batch_cap = static_cast<int>(llama_n_batch(ctx->lctx));
        if (effective_batch_cap <= 0 || !ensure_reusable_batch(ctx, effective_batch_cap)) {
            ctx->set_error("Failed to prepare batch buffers for reranking.");
            return false;
        }

        std::vector<llama_token> q_toks;
        if (!tokenize_checked(vocab, query, std::strlen(query), false, false, &q_toks)) {
            ctx->set_error("Failed to tokenize rerank query.");
            return false;
        }

        const llama_token bos = llama_vocab_bos(vocab);
        const llama_token sep = llama_vocab_sep(vocab);
        const llama_token eos = llama_vocab_eos(vocab);

        std::vector<std::vector<llama_token>> pair_toks(num_docs);
        for (size_t i = 0; i < num_docs; ++i) {
            std::vector<llama_token> d_toks;
            if (!tokenize_checked(vocab, documents[i], std::strlen(documents[i]), false, false, &d_toks)) {
                ctx->set_error("Failed to tokenize rerank document.");
                return false;
            }
            auto& pair = pair_toks[i];
            if (bos != LLAMA_TOKEN_NULL) pair.push_back(bos);
            pair.insert(pair.end(), q_toks.begin(), q_toks.end());
            if (sep != LLAMA_TOKEN_NULL) {
                pair.push_back(sep);
                pair.push_back(sep);
            } else if (eos != LLAMA_TOKEN_NULL) {
                pair.push_back(eos);
            }
            pair.insert(pair.end(), d_toks.begin(), d_toks.end());
            if (eos != LLAMA_TOKEN_NULL) pair.push_back(eos);
            if (pair.empty() || pair.size() > static_cast<size_t>(effective_batch_cap)) {
                ctx->set_error("Rerank query+document pair exceeds context batch size.");
                return false;
            }
        }

        const uint32_t want_seqs = static_cast<uint32_t>(std::min<size_t>(num_docs, 32u));
        if (!ensure_target_ctx_caps_locked(ctx, want_seqs, want_seqs)) {
            ctx->set_error("Failed to configure multi-sequence context for reranking.");
            return false;
        }

        struct RerankGuard {
            infer_ctx* c;
            ~RerankGuard() {
                llama_set_embeddings(c->lctx, false);
                invalidate_kv(c);
            }
        } rerank_guard{ctx};

        llama_set_embeddings(ctx->lctx, true);
        struct llama_batch& batch = ctx->reusable_batch;
        const uint32_t seq_cap = std::max<uint32_t>(1u, llama_n_seq_max(ctx->lctx));

        size_t idx = 0;
        while (idx < num_docs) {
            if (ctx->abort_flag.load(std::memory_order_relaxed)) {
                ctx->set_error("Reranking aborted.");
                return false;
            }
            llama_memory_clear(llama_get_memory(ctx->lctx), false);
            int32_t total_toks = 0;
            size_t batch_end = idx;
            while (batch_end < num_docs &&
                   (batch_end - idx) < static_cast<size_t>(seq_cap) &&
                   total_toks + static_cast<int32_t>(pair_toks[batch_end].size()) <= effective_batch_cap) {
                total_toks += static_cast<int32_t>(pair_toks[batch_end].size());
                ++batch_end;
            }
            int32_t cursor = 0;
            for (size_t k = idx; k < batch_end; ++k) {
                const llama_seq_id sid = static_cast<llama_seq_id>(k - idx);
                const auto& tks = pair_toks[k];
                for (size_t p = 0; p < tks.size(); ++p) {
                    batch.token[cursor]     = tks[p];
                    batch.pos[cursor]       = static_cast<llama_pos>(p);
                    batch.n_seq_id[cursor]  = 1;
                    batch.seq_id[cursor][0] = sid;
                    batch.logits[cursor]    = (p + 1 == tks.size());
                    ++cursor;
                }
            }
            batch.n_tokens = cursor;
            if (llama_decode(ctx->lctx, batch) != 0) {
                ctx->set_error("llama_decode failed during reranking.");
                return false;
            }
            for (size_t k = idx; k < batch_end; ++k) {
                const llama_seq_id sid = static_cast<llama_seq_id>(k - idx);
                const float* rank = llama_get_embeddings_seq(ctx->lctx, sid);
                if (!rank) {
                    ctx->set_error("Failed to retrieve reranker score.");
                    return false;
                }
                out_scores[k] = rank[0];
            }
            idx = batch_end;
        }

        ctx->last_success.store(true, std::memory_order_release);
        return true;
    } catch (const std::exception& e) {
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->set_error("Unknown exception during infer_rerank.");
        return false;
    }
}

void infer_abort(infer_ctx* ctx) {
    if (ctx) {
        ctx->abort_flag.store(true, std::memory_order_release);
    }
}

bool infer_is_generating(infer_ctx* ctx) {
    return ctx ? ctx->is_generating.load(std::memory_order_acquire) : false;
}

void infer_wait(infer_ctx* ctx) {
    if (!ctx || ctx->shutting_down.load(std::memory_order_acquire)) return;
    if (std::this_thread::get_id() == ctx->active_gen_thread_id.load(std::memory_order_acquire)) {
        ctx->set_error("Cannot call infer_wait from inside an active generation callback.");
        return;
    }

    try {
        std::unique_lock<std::mutex> lk(ctx->gen_mutex);
        ctx->cv_generating.wait(lk, [ctx]() {
            return !ctx->is_generating.load(std::memory_order_acquire) ||
                   ctx->shutting_down.load(std::memory_order_acquire);
        });
    } catch (...) {}
}

bool infer_generate_chat_v2(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    if (!ctx || !msgs || num_msgs == 0 || !callback) return false;
    if (!validate_chat_messages(ctx, msgs, num_msgs)) return false;

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Inference context is currently busy.");
        return false;
    }

    if (!ctx->model || !ctx->lctx || !ctx->sampler) {
        ctx->set_error("Model and context are not initialized.");
        return false;
    }

    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->last_success.store(false, std::memory_order_release);
    ctx->clear_error();

    try {
        bool res = infer_generate_chat_internal(ctx, msgs, num_msgs, max_tokens, callback, user_data);
        ctx->last_success.store(res, std::memory_order_release);
        return res;
    } catch (const std::exception& e) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error("Unknown exception during chat generation.");
        return false;
    }
}

bool infer_generate_chat(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb callback,
    void* user_data
) {
    if (!callback) return false;
    V1StreamThunk thunk{callback, user_data};
    return infer_generate_chat_v2(ctx, msgs, num_msgs, max_tokens, v1_stream_adapter, &thunk);
}

bool infer_generate_chat_async_v2(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    return start_async_chat_impl(ctx, msgs, num_msgs, max_tokens, nullptr, callback, user_data);
}

bool infer_generate_chat_async(
    infer_ctx* ctx,
    const infer_chat_msg* msgs,
    size_t num_msgs,
    int32_t max_tokens,
    infer_stream_cb callback,
    void* user_data
) {
    return start_async_chat_impl(ctx, msgs, num_msgs, max_tokens, callback, nullptr, user_data);
}




bool infer_generate_chat_turn_v2(
    infer_ctx* ctx,
    const char* role,
    const char* content,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    if (!ctx || !role || !content || !callback) return false;
    if (!is_valid_role(role)) {
        ctx->set_error("Invalid message role (allowed: system, user, assistant, tool, developer).");
        return false;
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Inference context is currently busy.");
        return false;
    }

    if (!ctx->model || !ctx->lctx || !ctx->sampler) {
        ctx->set_error("Model and context are not initialized.");
        return false;
    }

    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->last_success.store(false, std::memory_order_release);
    ctx->clear_error();

    // Lazy backup: avoid deep-copying the entire conversation on every turn unless pruning mutates older entries
    struct HistoryGuard {
        std::vector<OwnedMsg>& hist_ref;
        size_t                 orig_size = 0;
        std::vector<OwnedMsg>  backup;
        bool                   has_backup = false;
        bool                   armed      = true;

        explicit HistoryGuard(std::vector<OwnedMsg>& h) : hist_ref(h), orig_size(h.size()) {}

        void snapshot_before_prune() {
            if (!has_backup) {
                backup.assign(hist_ref.begin(), hist_ref.begin() + static_cast<std::ptrdiff_t>(orig_size));
                has_backup = true;
            }
        }

        ~HistoryGuard() {
            if (!armed) return;
            if (has_backup) {
                hist_ref = std::move(backup);
            } else if (hist_ref.size() > orig_size) {
                hist_ref.resize(orig_size);
            }
        }
    } hist_guard{ ctx->chat_history };

    try {
        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        std::string safe_content = neutralize_special_fast(content, ctx->special_lookup);
        ctx->chat_history.push_back({ role, std::move(safe_content) });

        const uint32_t safety_margin = 128;
        if (ctx->n_ctx <= safety_margin) {
            ctx->set_error("Context size too small for chat turn safety margin.");
            return false;
        }
        const uint32_t max_prompt_budget = ctx->n_ctx - safety_margin;

        auto estimate_msg_tokens = [vocab](const OwnedMsg& m) -> uint32_t {
            int32_t cnt = 0;
            if (tokenize_checked(vocab, m.content.c_str(), m.content.size(), false, true, nullptr, &cnt) && cnt > 0) {
                return static_cast<uint32_t>(cnt) + 8u;
            }
            return static_cast<uint32_t>(m.content.size() / 3) + 8u;
        };

        auto find_prune_start = [&]() -> size_t {
            size_t idx = 0;
            while (idx + 1 < ctx->chat_history.size() &&
                   (ctx->chat_history[idx].role == "system" || ctx->chat_history[idx].role == "developer")) {
                idx++;
            }
            return idx;
        };

        auto find_next_turn_boundary = [&](size_t start_idx) -> size_t {
            const size_t limit = ctx->chat_history.size() - 1;
            if (start_idx >= limit) return start_idx;
            size_t end_idx = start_idx + 1;
            while (end_idx < limit && ctx->chat_history[end_idx].role != "user") {
                end_idx++;
            }
            return end_idx;
        };

        while (true) {
            std::vector<struct llama_chat_message> llama_msgs;
            llama_msgs.reserve(ctx->chat_history.size());
            for (const auto& m : ctx->chat_history) {
                llama_msgs.push_back({ m.role.c_str(), m.content.c_str() });
            }

            std::string formatted;
            if (!render_chat_template_with_fallback(ctx, llama_msgs, formatted, true)) {
                return false;
            }

            bool add_bos = want_bos(vocab, formatted.c_str());
            std::vector<llama_token> prompt_tokens;
            int32_t n_tokens = 0;
            if (!tokenize_checked(vocab, formatted.c_str(), formatted.size(), add_bos, true, &prompt_tokens, &n_tokens) ||
                n_tokens <= 0 || prompt_tokens.empty()) {
                ctx->set_error("Tokenization calculation failed.");
                return false;
            }

            if (static_cast<uint32_t>(n_tokens) <= max_prompt_budget) {
                if (ctx->n_keep <= 0) {
                    ctx->n_keep = compute_system_keep_tokens(ctx, vocab, llama_msgs, add_bos);
                }

                const int prev_past = ctx->n_past.load(std::memory_order_relaxed);
                std::string generated_response;
                bool res = execute_decode(ctx, prompt_tokens, true, max_tokens, callback, user_data, &generated_response);

                if (res || ctx->n_past.load(std::memory_order_relaxed) > prev_past) {
                    hist_guard.armed = false;
                }
                if (res) {
                    std::string safe_response = neutralize_special_fast(generated_response.c_str(), ctx->special_lookup);
                    ctx->chat_history.push_back({ "assistant", std::move(safe_response) });
                }
                ctx->last_success.store(res, std::memory_order_release);
                return res;
            }

            const uint32_t excess_tokens = static_cast<uint32_t>(n_tokens) - max_prompt_budget;
            const size_t prune_start = find_prune_start();
            size_t prune_end = prune_start;
            uint32_t freed_estimate = 0;

            while (freed_estimate < excess_tokens) {
                size_t next_boundary = find_next_turn_boundary(prune_end);
                if (next_boundary == prune_end) {
                    break;
                }
                for (size_t i = prune_end; i < next_boundary; ++i) {
                    freed_estimate += estimate_msg_tokens(ctx->chat_history[i]);
                }
                prune_end = next_boundary;
            }

            if (prune_end > prune_start) {
                hist_guard.snapshot_before_prune();
                ctx->chat_history.erase(
                    ctx->chat_history.begin() + static_cast<std::ptrdiff_t>(prune_start),
                    ctx->chat_history.begin() + static_cast<std::ptrdiff_t>(prune_end)
                );
            } else {
                ctx->set_error("Single chat turn exceeds context capacity.");
                return false;
            }
        }
    } catch (const std::exception& e) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error("Unknown exception during turn execution.");
        return false;
    }
}

bool infer_generate_chat_turn(
    infer_ctx* ctx,
    const char* role,
    const char* content,
    int32_t max_tokens,
    infer_stream_cb callback,
    void* user_data
) {
    if (!callback) return false;
    V1StreamThunk thunk{callback, user_data};
    return infer_generate_chat_turn_v2(ctx, role, content, max_tokens, v1_stream_adapter, &thunk);
}

bool infer_generate_completion_ex_v2(
    infer_ctx* ctx,
    const char* raw_prompt,
    int32_t max_tokens,
    bool reuse_kv_prefix,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    if (!ctx || !raw_prompt || !callback) return false;

    size_t prompt_len = std::strlen(raw_prompt);
    if (prompt_len > static_cast<size_t>(INT32_MAX)) {
        ctx->set_error("Raw prompt length exceeds maximum limit.");
        return false;
    }

    GenAcquireGuard gen_guard(ctx);
    if (!gen_guard.acquired) {
        ctx->set_error("Inference context is currently busy.");
        return false;
    }

    if (!ctx->model || !ctx->lctx || !ctx->sampler) {
        ctx->set_error("Model and context are not initialized.");
        return false;
    }

    ctx->abort_flag.store(false, std::memory_order_release);
    ctx->last_success.store(false, std::memory_order_release);
    ctx->clear_error();

    try {
        ctx->chat_history.clear();
        if (!reuse_kv_prefix) {
            ctx->active_kv_tokens.clear();
        }

        const struct llama_vocab* vocab = llama_model_get_vocab(ctx->model);
        bool add_bos = want_bos(vocab, raw_prompt);
        std::vector<llama_token> prompt_tokens;
        if (!tokenize_checked(vocab, raw_prompt, prompt_len, add_bos, false, &prompt_tokens) ||
            prompt_tokens.empty()) {
            ctx->set_error("Prompt tokenization failed.");
            return false;
        }

        bool res = execute_decode(ctx, prompt_tokens, reuse_kv_prefix, max_tokens, callback, user_data);
        ctx->last_success.store(res, std::memory_order_release);
        return res;
    } catch (const std::exception& e) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error(e.what());
        return false;
    } catch (...) {
        ctx->last_success.store(false, std::memory_order_release);
        ctx->set_error("Unknown exception during prompt completion.");
        return false;
    }
}

bool infer_generate_completion_v2(
    infer_ctx* ctx,
    const char* raw_prompt,
    int32_t max_tokens,
    infer_stream_cb_v2 callback,
    void* user_data
) {
    return infer_generate_completion_ex_v2(ctx, raw_prompt, max_tokens, false, callback, user_data);
}

bool infer_generate_completion(
    infer_ctx* ctx,
    const char* raw_prompt,
    int32_t max_tokens,
    infer_stream_cb callback,
    void* user_data
) {
    if (!callback) return false;
    V1StreamThunk thunk{callback, user_data};
    return infer_generate_completion_v2(ctx, raw_prompt, max_tokens, v1_stream_adapter, &thunk);
}

void infer_free(infer_ctx* ctx) {
    if (!ctx) return;

    if (std::this_thread::get_id() == ctx->active_gen_thread_id.load(std::memory_order_acquire)) {
        ctx->abort_flag.store(true, std::memory_order_release);
        ctx->set_error("Cannot call infer_free from inside an active generation callback.");
        return;
    }

    bool expected_shutdown = false;
    if (!ctx->shutting_down.compare_exchange_strong(expected_shutdown, true, std::memory_order_acq_rel)) {
        return;
    }

    ctx->abort_flag.store(true, std::memory_order_release);

    try {
        std::unique_lock<std::mutex> lk(ctx->gen_mutex);
        ctx->cv_generating.notify_all();
        ctx->cv_generating.wait(lk, [ctx]() {
            return !ctx->is_generating.load(std::memory_order_acquire);
        });
    } catch (...) {}

    try {
        {
            std::lock_guard<std::mutex> wlock(ctx->worker_mutex);
            ctx->worker_stop = true;
        }
        ctx->worker_cv.notify_all();
        if (ctx->async_worker.joinable()) {
            ctx->async_worker.join();
        }
    } catch (...) {}

    try {
        std::unique_lock<std::mutex> lk(ctx->gen_mutex);
        ctx->cv_generating.wait(lk, [ctx]() {
            return !ctx->is_generating.load(std::memory_order_acquire);
        });
    } catch (...) {}

    try {
        std::lock_guard<std::mutex> lock(ctx->ctx_mutex);
        free_model_resources_locked(ctx);
    } catch (...) {}

    delete ctx;
    unref_llama_backend();
}

} // extern "C"
