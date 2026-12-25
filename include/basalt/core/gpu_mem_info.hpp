#include "hip/hip_runtime.h"
// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/dynlib.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cctype>
#include <mutex>

namespace basalt::core {

/// Whether the current device is an integrated GPU (cudaDevAttrIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (hipGetDevice(&d) != hipSuccess || hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, d) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return integrated != 0;
}

/// The current device's memory as NVML reports it; false where NVML gives it no size.
inline bool nvml_device_memory(size_t& free_bytes, size_t& total_bytes) {
    static const basalt::platform::DynLib lib = basalt::platform::DynLib::open_nvml();
    static const auto init = lib.sym<int (*)()>("nvmlInit_v2");
    static const bool ready = init != nullptr && init() == 0;
    const auto by_bus = lib.sym<int (*)(const char*, void**)>("nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem = lib.sym<int (*)(void*, unsigned long long*)>("nvmlDeviceGetMemoryInfo");
    int d = 0;
    char bus[32] = {};
    void* h = nullptr;
    unsigned long long m[3] = {};   // nvmlMemory_t: total, free, used
    if (!ready || !by_bus || !mem || hipGetDevice(&d) != hipSuccess || hipDeviceGetPCIBusId(bus, (int) sizeof bus, d) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    if (by_bus(bus, &h) != 0 || mem(h, m) != 0 || m[0] == 0) return false;
    total_bytes = (size_t) m[0];
    free_bytes = (size_t) m[1];
    return true;
}

/// An integrated GPU's free memory: the RAM this process can get (`host_available`, platform::available_memory), at
/// most the total; the runtime's own reading where the host gives none (0).
///
/// The runtime reports the host's MemFree, so the page cache counts as used: right after a large download or file read
/// it reports little free while most of the memory is available. Allocations take page cache back on demand, so the
/// host's available memory is what a plan can spend. That figure is also lowered to the room under the process's
/// cgroup memory limit, which the runtime's reading knows nothing of: a plan sized past it is killed or evicts the
/// page cache the engine reads its files through, so it is the bound even where it is below MemFree.
inline size_t integrated_free_bytes(size_t runtime_free, size_t total, uint64_t host_available) {
    if (host_available == 0) return std::min(runtime_free, total);
    return (size_t) std::min<uint64_t>(total, host_available);
}

/// cudaMemGetInfo, with an integrated GPU's free memory as the host's available memory (integrated_free_bytes).
///
/// A discrete card whose driver pages device memory out to system memory reports a per-process runtime budget rather
/// than the card's own free memory: it can underreport an idle card by the fallback reserve and overreport when other
/// processes already hold VRAM. NVML reports the card's own free memory, so that reading, at most the total, is what a
/// plan can spend; without NVML, and everywhere else, the card is reported as the runtime reports it.
///
/// An integrated GPU with a carve-out of its own, which the OS does not see, has its size in NVML: cudaMemGetInfo adds
/// a shared segment of the OS's RAM to it and leaves out what the virtual memory API maps, so each figure is at most NVML's.
/// gfx906 port, round 3: with peer access on, ROCm keeps what hipFree releases in the device's default memory pool and
/// hipMemGetInfo does not count it (an 8 GiB hipFree left the free figure unchanged; hipMemPoolTrimTo(pool, 0) gave it
/// back): the prompt path then sized its workspaces as if the expert tier's closed ext slots were still there.
/// Every query trims the pool first; BASALT_POOL_TRIM=0 turns it off.
inline void trim_default_pool() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_POOL_TRIM");
        return !(v && v[0] == '0');
    }();
    if (!on) return;
    int dev = 0;
    hipMemPool_t pool = nullptr;
    if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetDefaultMemPool(&pool, dev) != hipSuccess || !pool ||
        hipMemPoolTrimTo(pool, 0) != hipSuccess)
        (void) hipGetLastError();   // a runtime without pools: the query goes on as before
}

/// gfx906 port, round 4: the current device's free VRAM as the kernel driver counts it (sysfs mem_info_vram_total -
/// mem_info_vram_used of its PCI device; every process's allocations), or false where sysfs has no such files.
/// With peer access on, ROCm's hipMemGetInfo stays at its old figure after the expert tier closes its ext arena
/// (8.2 GiB hipFree'd; sysfs used drops by it, hipMemGetInfo and the pool trim show nothing): the prompt workspaces
/// were planned with 2.6 GiB instead of ~10.8 GiB free. BASALT_SYSFS_FREE=0: off (hipMemGetInfo only).
inline bool sysfs_vram_free(size_t& free_bytes) {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_SYSFS_FREE");
        return !(v && v[0] == '0');
    }();
    if (!on) return false;
    int dev = 0;
    char bus[64] = {};
    if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetPCIBusId(bus, (int) sizeof bus, dev) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    for (char* c = bus; *c; ++c) *c = (char) std::tolower((unsigned char) *c);
    auto rd = [&](const char* f, unsigned long long& v) {
        char path[160];
        std::snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/%s", bus, f);
        FILE* fp = std::fopen(path, "r");
        if (!fp) return false;
        const bool ok = std::fscanf(fp, "%llu", &v) == 1;
        std::fclose(fp);
        return ok;
    };
    unsigned long long tot = 0, used = 0;
    if (!rd("mem_info_vram_total", tot) || !rd("mem_info_vram_used", used) || tot == 0 || used > tot) return false;
    free_bytes = (size_t) (tot - used);
    return true;
}

/// gfx906 port, round 5: the expert tier's ext arena lent to a long prompt's workspaces (one pool a device). While it
/// is open, ws_malloc carves from it (hipMalloc once it is used up), ws_free of a carved pointer only counts it, and
/// gpu_mem_info counts what is left of it as free. lend_close succeeds once every carved buffer is freed.
struct LendPool {
    uint8_t* base = nullptr;
    size_t size = 0, used = 0;
    int live = 0;
    bool active = false;
};
inline std::mutex& lend_mutex() {
    static std::mutex m;
    return m;
}
inline LendPool& lend_pool(int dev) {
    static LendPool p[16];
    return p[(unsigned) dev & 15u];
}
inline void lend_open(int dev, void* base, size_t size) {
    std::lock_guard<std::mutex> lk(lend_mutex());
    LendPool& lp = lend_pool(dev);
    lp.base = (uint8_t*) base;
    lp.size = size;
    lp.used = 0;
    lp.live = 0;
    lp.active = base != nullptr && size > 0;
}
inline bool lend_close(int dev) {
    std::lock_guard<std::mutex> lk(lend_mutex());
    LendPool& lp = lend_pool(dev);
    if (lp.live > 0) return false;
    lp.active = false;
    lp.used = 0;
    return true;
}
inline size_t lend_avail(int dev) {
    std::lock_guard<std::mutex> lk(lend_mutex());
    const LendPool& lp = lend_pool(dev);
    return lp.active && lp.size > lp.used ? lp.size - lp.used : 0;
}
inline int lend_live(int dev) {
    std::lock_guard<std::mutex> lk(lend_mutex());
    return lend_pool(dev).live;
}
inline hipError_t ws_malloc(void** p, size_t bytes) {
    int dev = 0;
    if (hipGetDevice(&dev) == hipSuccess) {
        std::lock_guard<std::mutex> lk(lend_mutex());
        LendPool& lp = lend_pool(dev);
        const size_t off = (lp.used + 255) & ~(size_t) 255;
        if (lp.active && bytes > 0 && off + bytes <= lp.size) {
            *p = lp.base + off;
            lp.used = off + bytes;
            ++lp.live;
            return hipSuccess;
        }
    }
    return hipMalloc(p, bytes);
}
inline hipError_t ws_free(void* p) {
    if (p == nullptr) return hipSuccess;
    {
        std::lock_guard<std::mutex> lk(lend_mutex());
        for (int d = 0; d < 16; ++d) {
            LendPool& lp = lend_pool(d);
            if (lp.base != nullptr && (uint8_t*) p >= lp.base && (uint8_t*) p < lp.base + lp.size) {
                if (lp.live > 0) --lp.live;
                if (lp.live == 0) lp.used = 0;
                return hipSuccess;
            }
        }
    }
    return hipFree(p);
}

inline hipError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    trim_default_pool();
    const hipError_t e = hipMemGetInfo(free_bytes, total_bytes);
    if (e != hipSuccess) return e;
    {
        size_t sf = 0;
        if (sysfs_vram_free(sf)) *free_bytes = std::min(sf, *total_bytes);
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) *free_bytes = std::min(*free_bytes + lend_avail(dev), *total_bytes);
    }
    if (!current_device_integrated()) {
        if (basalt::platform::gpu_memory_pages()) {
            size_t nvml_free = 0, nvml_total = 0;
            if (nvml_device_memory(nvml_free, nvml_total)) {
                *free_bytes = std::min(nvml_free, *total_bytes);
            }
        }
        return e;
    }
    size_t own_free = 0, own_total = 0;
    if (nvml_device_memory(own_free, own_total)) {
        *total_bytes = std::min(*total_bytes, own_total);
        *free_bytes = std::min({*free_bytes, own_free, *total_bytes});
        return e;
    }
    *free_bytes = integrated_free_bytes(*free_bytes, *total_bytes, basalt::platform::available_memory());
    return e;
}

}  // namespace basalt::core
