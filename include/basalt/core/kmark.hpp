// include/basalt/core/kmark.hpp - gfx906 port, round 7: per-op GPU time of decode layers (BASALT_HEADBENCH).
// A bench pass records an event between the ops of an uncaptured head/tail on its one stream; outside a pass a mark is a
// single branch. Each card has its own events (an event belongs to the device it was created on).
#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

namespace basalt::kernels {
void tstamp(unsigned long long* buf, unsigned* idx, unsigned cap, unsigned tag, void* stream);
}

namespace basalt::kmark {

constexpr int kMaxMarks = 256;
inline bool g_on = false;
inline int g_dev = 0;
inline int g_n = 0;
inline hipEvent_t g_ev[8][kMaxMarks] = {};
inline const char* g_name[kMaxMarks] = {};
inline std::map<std::string, double> g_us;    // segment name -> summed microseconds
inline std::map<std::string, long> g_cnt;

/// Records the end of the segment `name` (the ops since the last mark) on `st`.
inline void mark(const char* name, void* st) {
    if (!g_on || g_n >= kMaxMarks) return;
    hipEvent_t& e = g_ev[g_dev][g_n];
    if (!e) (void) hipEventCreate(&e);
    (void) hipEventRecord(e, (hipStream_t) st);
    g_name[g_n++] = name;
}
/// Starts a pass on device `dev` (current) with its first mark.
inline void begin(int dev, void* st) {
    g_on = true;
    g_dev = dev;
    g_n = 0;
    mark("start", st);
}
/// Ends the pass: waits for its events and adds each segment to `prefix` + name.
inline void end(const std::string& prefix) {
    g_on = false;
    if (g_n == 0) return;
    (void) hipEventSynchronize(g_ev[g_dev][g_n - 1]);
    for (int i = 1; i < g_n; ++i) {
        float ms = 0.f;
        (void) hipEventElapsedTime(&ms, g_ev[g_dev][i - 1], g_ev[g_dev][i]);
        const std::string k = prefix + g_name[i];
        g_us[k] += 1000.0 * ms;
        g_cnt[k] += 1;
    }
    g_n = 0;
}
inline void print(const char* tag, double div) {
    for (const auto& kv : g_us)
        std::fprintf(stderr, "KMARK %s %-28s %9.1f us (%ld marks, /%.0f)\n", tag, kv.first.c_str(), kv.second / div,
                     g_cnt[kv.first], div);
}

// ---- BASALT_TSTAMP=path: GPU clock stamps in decode streams (tstamp kernels), host stamps beside them ------------------
// GPU tags: layer * 16 + kind; host records: (steady ns, layer * 16 + kind, extra). Dumped once to `path` (.gpu<dev>,
// .host) after BASALT_TSTAMP_STEPS single-token steps.
constexpr unsigned kTsCap = 1u << 16;
inline const char* ts_path() {
    static const char* p = [] {
        const char* e = std::getenv("BASALT_TSTAMP");
        return e && *e ? e : (const char*) nullptr;
    }();
    return p;
}
inline unsigned long long* g_ts_buf[8] = {};
inline unsigned* g_ts_idx[8] = {};
inline bool g_ts_live = true;   // false after the dump
struct HostTs { long long ns; int tag; int extra; };
inline HostTs* g_hts = nullptr;
inline unsigned g_hn = 0;
/// The current device's ring (outside a graph capture: the step calls it for each card before its layers).
inline void ts_alloc() {
    if (!ts_path()) return;
    int dev = 0;
    (void) hipGetDevice(&dev);
    if (!g_ts_buf[dev]) {
        (void) hipMalloc(&g_ts_buf[dev], (size_t) kTsCap * 16);
        (void) hipMalloc(&g_ts_idx[dev], 64);
        (void) hipMemset(g_ts_idx[dev], 0, 64);
    }
}
inline void ts(unsigned tag, void* st) {
    if (!ts_path() || !g_ts_live) return;
    int dev = 0;
    (void) hipGetDevice(&dev);
    if (g_ts_buf[dev]) basalt::kernels::tstamp(g_ts_buf[dev], g_ts_idx[dev], kTsCap, tag, st);
}
inline void hts(long long ns, int tag, int extra) {
    if (!ts_path() || !g_ts_live) return;
    if (!g_hts) g_hts = new HostTs[kTsCap];
    if (g_hn < kTsCap) g_hts[g_hn++] = {ns, tag, extra};
}
inline void ts_dump() {
    if (!ts_path() || !g_ts_live) return;
    g_ts_live = false;
    (void) hipDeviceSynchronize();
    for (int d = 0; d < 8; ++d) {
        if (!g_ts_buf[d]) continue;
        (void) hipSetDevice(d);
        (void) hipDeviceSynchronize();
        unsigned n = 0;
        (void) hipMemcpy(&n, g_ts_idx[d], 4, hipMemcpyDeviceToHost);
        if (n > kTsCap) n = kTsCap;
        std::string f = std::string(ts_path()) + ".gpu" + std::to_string(d);
        if (FILE* o = std::fopen(f.c_str(), "wb")) {
            unsigned long long* h = new unsigned long long[2 * (size_t) n + 2];
            (void) hipMemcpy(h, g_ts_buf[d], (size_t) n * 16, hipMemcpyDeviceToHost);
            std::fwrite(h, 16, n, o);
            std::fclose(o);
            delete[] h;
        }
    }
    std::string f = std::string(ts_path()) + ".host";
    if (FILE* o = std::fopen(f.c_str(), "wb")) {
        std::fwrite(g_hts, sizeof(HostTs), g_hn, o);
        std::fclose(o);
    }
    std::fprintf(stderr, "TSTAMP dumped to %s.*\n", ts_path());
}

}  // namespace basalt::kmark
