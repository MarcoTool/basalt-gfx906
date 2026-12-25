#include "hip/hip_runtime.h"
// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <vector>

namespace basalt::core::vmm {
namespace {
// HIP port: the HIP runtime exports the VMM calls directly (no driver entry-point lookup). gfx906 (MI50) reports
// hipDeviceAttributeVirtualMemoryManagementSupported = 0, so supported() is false there and ElasticArray /
// ExpertCache fall back to one plain hipMalloc of the full size; the calls below stay for cards that do support it.
struct Fns {
    hipError_t (*device_get)(hipDevice_t*, int) = nullptr;
    hipError_t (*attribute)(int*, hipDeviceAttribute_t, int) = nullptr;
    hipError_t (*granularity)(size_t*, const hipMemAllocationProp*, hipMemAllocationGranularity_flags) = nullptr;
    hipError_t (*reserve)(void**, size_t, size_t, void*, unsigned long long) = nullptr;
    hipError_t (*address_free)(void*, size_t) = nullptr;
    hipError_t (*create)(hipMemGenericAllocationHandle_t*, size_t, const hipMemAllocationProp*,
                         unsigned long long) = nullptr;
    hipError_t (*release)(hipMemGenericAllocationHandle_t) = nullptr;
    hipError_t (*map)(void*, size_t, size_t, hipMemGenericAllocationHandle_t, unsigned long long) = nullptr;
    hipError_t (*unmap)(void*, size_t) = nullptr;
    hipError_t (*set_access)(void*, size_t, const hipMemAccessDesc*, size_t) = nullptr;
    hipError_t (*error_name)(hipError_t, const char**) = nullptr;   // optional: only the warnings use it
    bool ok = false;
};

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.device_get = &hipDeviceGet;
        x.attribute = &hipDeviceGetAttribute;
        x.granularity = &hipMemGetAllocationGranularity;
        x.reserve = &hipMemAddressReserve;
        x.address_free = &hipMemAddressFree;
        x.create = &hipMemCreate;
        x.release = &hipMemRelease;
        x.map = &hipMemMap;
        x.unmap = &hipMemUnmap;
        x.set_access = &hipMemSetAccess;
        x.error_name = &hipDrvGetErrorName;
        x.ok = true;
        return x;
    }();
    return v;
}

/// The driver's name for `r` (CUDA_ERROR_OUT_OF_MEMORY), or "unknown" when the driver gives none.
const char* error_name(hipError_t r) {
    const char* s = nullptr;
    const Fns& v = fns();
    return v.error_name && v.error_name(r, &s) == hipSuccess && s ? s : hipGetErrorName(r);
}

int current_device() {
    int dev = 0;
    hipGetDevice(&dev);
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    hipDevice_t cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == hipSuccess &&
           v.attribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, cu) == hipSuccess &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const hipMemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess) return 0;
    return (uint64_t) g;
}

namespace {
// Separate backing allocations avoid the driver's single-allocation limit while preserving one address range.
constexpr uint64_t kHostPieceBytes = 2ull << 30;

bool host_prop(hipMemAllocationProp&, size_t&) {
    return false;   // HIP port: no host-NUMA VMM allocations on ROCm; alloc_host returns null and the caller pins instead
}
}

uint64_t host_granularity() {
    hipMemAllocationProp prop{};
    size_t g = 0;
    return host_prop(prop, g) ? g : 0;
}

bool host_mappable(int) {
    return false;   // HIP port: see host_prop
}

namespace {
// Who may read and write a host VMM piece: the host, the current card, and every other card that can map host VMM
// memory.  The device aliases of a host VMM range are read by more than the card that made it: a layer split's later
// stage with experts out of VRAM stages its PCIe groups out of the experts' RAM copy with a copy kernel on its own
// card, and a card left out of the access list faults on that read (an illegal memory access that ends the engine).
std::vector<hipMemAccessDesc> host_access(const hipMemLocation& host, int dev) {
    std::vector<hipMemAccessDesc> a = {{host, hipMemAccessFlagsProtReadWrite},
                                      {{hipMemLocationTypeDevice, dev}, hipMemAccessFlagsProtReadWrite}};
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) { (void) hipGetLastError(); return a; }
    for (int d = 0; d < count; ++d)
        if (d != dev && host_mappable(d))
            a.push_back({{hipMemLocationTypeDevice, d}, hipMemAccessFlagsProtReadWrite});
    return a;
}
}  // namespace

uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped) {
    mapped = 0;
    const Fns& v = fns();
    hipMemAllocationProp prop{};
    size_t g = 0;
    if (!bytes || !host_prop(prop, g) || kHostPieceBytes % g != 0) return nullptr;
    const int dev = current_device();
    if (bytes > SIZE_MAX - (g - 1)) return nullptr;
    size_t n = (bytes + g - 1) / g * g;
    void* p = nullptr;
    const auto refused = [&](const char* op, hipError_t error, uint64_t off) {
        basalt::log::warn("basalt memory", "host VMM %s at %.2f of %.2f GiB on CUDA%d failed: %s (%d)",
                          op, off / 1073741824.0, n / 1073741824.0, dev, error_name(error), (int) error);
    };
    hipError_t error = v.reserve(&p, n, 0, 0, 0);
    if (error != hipSuccess) { refused("reserve", error, 0); return nullptr; }
    std::vector<hipMemAccessDesc> access = host_access(prop.location, dev);
    uint64_t off = 0;
    for (; off < n;) {
        const uint64_t piece = std::min<uint64_t>(kHostPieceBytes, n - off);
        hipMemGenericAllocationHandle_t h;
        const char* op = "create";
        error = v.create(&h, piece, &prop, 0);
        if (error == hipSuccess) {
            op = "map";
            error = v.map((uint8_t*) p + off, piece, 0, h, 0);
            v.release(h);   // a successful mapping owns the physical allocation
            if (error == hipSuccess) {
                op = "access";
                error = v.set_access((uint8_t*) p + off, piece, access.data(), access.size());
                if (error == hipSuccess) { off += piece; continue; }
                v.unmap((uint8_t*) p + off, piece);
            }
        }
        refused(op, error, off);
        for (uint64_t at = 0; at < off; at += kHostPieceBytes)
            v.unmap((uint8_t*) p + at, std::min<uint64_t>(kHostPieceBytes, off - at));
        v.address_free(p, n);
        return nullptr;
    }
    mapped = n;
    return reinterpret_cast<uint8_t*>(p);
}

void free_host(uint8_t* ptr, uint64_t mapped) {
    if (!ptr) return;
    auto p = ptr;
    for (uint64_t off = 0; off < mapped; off += kHostPieceBytes)
        fns().unmap(p + off, std::min<uint64_t>(kHostPieceBytes, mapped - off));
    fns().address_free(p, mapped);
}

uint8_t* reserve(uint64_t bytes) {
    const Fns& v = fns();
    void* va = nullptr;
    if (!v.ok || v.reserve(&va, (size_t) bytes, 0, 0, 0) != hipSuccess) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const hipError_t r = v.address_free(reinterpret_cast<void*>(va), (size_t) bytes);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemAddressFree failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    void* const p = reinterpret_cast<void*>(va);
    hipMemGenericAllocationHandle_t h = nullptr;
    if (const hipError_t r = v.create(&h, (size_t) bytes, &prop, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        return 0;
    }
    if (const hipError_t r = v.map(p, (size_t) bytes, 0, h, 0); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemMap failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.release(h);
        return 0;
    }
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = dev;
    access.flags = hipMemAccessFlagsProtReadWrite;
    if (const hipError_t r = v.set_access(p, (size_t) bytes, &access, 1); r != hipSuccess) {
        if (out_of_memory) *out_of_memory = r == hipErrorOutOfMemory;
        basalt::log::warn("basalt memory", "hipMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.unmap(p, (size_t) bytes);
        v.release(h);
        return 0;
    }
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0 || handle == 0) return false;
    const hipError_t ru = v.unmap(reinterpret_cast<void*>(va), (size_t) bytes);
    if (ru != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B", error_name(ru), (int) ru,
                          (unsigned long long) bytes);
        return false;
    }
    const hipError_t rr = v.release((hipMemGenericAllocationHandle_t) handle);
    if (rr != hipSuccess) {
        basalt::log::warn("basalt memory", "hipMemRelease failed: %s (%d) after unmapping %llu B", error_name(rr),
                          (int) rr, (unsigned long long) bytes);
    }
    return true;
}

unsigned long long create(uint64_t bytes) {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const hipMemAllocationProp prop = device_prop(current_device());
    hipMemGenericAllocationHandle_t h = nullptr;
    return v.create(&h, (size_t) bytes, &prop, 0) == hipSuccess ? (unsigned long long) h : 0;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || handle == 0) return false;
    void* const p = reinterpret_cast<void*>(va);
    if (v.map(p, (size_t) bytes, 0, (hipMemGenericAllocationHandle_t) handle, 0) != hipSuccess) return false;
    hipMemAccessDesc access{};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id = current_device();
    access.flags = hipMemAccessFlagsProtReadWrite;
    if (v.set_access(p, (size_t) bytes, &access, 1) == hipSuccess) return true;
    v.unmap(p, (size_t) bytes);
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const hipError_t r = v.unmap(reinterpret_cast<void*>(va), (size_t) bytes);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemUnmap failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const hipError_t r = v.release((hipMemGenericAllocationHandle_t) handle);
    if (r == hipSuccess) return true;
    basalt::log::error("basalt memory", "hipMemRelease failed: %s (%d)", error_name(r), (int) r);
    return false;
}

}  // namespace basalt::core::vmm
