// include/basalt/core/dprof.hpp - gfx906 port: host-side decode step profile (BASALT_DPROF=1).
// Spans of the serving thread's decode step add their nanoseconds to fixed slots; counters count expert placements.
// Single-threaded by design (the decode step runs on one host thread); off unless BASALT_DPROF is set.
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace basalt::dprof {

enum Slot : int {
    step,          // whole decode_window
    head_launch,   // run_head / run_tail graph launches (host)
    ids_wait,      // await_ids spin: GPU head + D2H of the routing ids
    tier_host,     // lookup, fetch, CPU start, expert/sum launches
    cpu_join,      // join.now(): waiting for the CPU pool's share
    post,          // promote, pump, raise after the join
    handoff,       // split hand-off (card 0 drain + peer copy)
    final_sync,    // head logits + argmax + host sync at the end of the step
    cpu_job,       // pool batch start->finish wall time (cpu layers only)
    kSlots
};
enum Count : int { tok, layers, n_cpu, n_fetch, n_hit, n_peer, cpu_layers, cpu_bytes,
                   pred_layers, pred_ov, pred_miss, pred_misshit, pred_cand, pred_cand_used, kCounts };

inline const char* slot_name(int s) {
    static const char* n[] = {"step", "head_launch", "ids_wait", "tier_host", "cpu_join", "post", "handoff", "final_sync", "cpu_job"};
    return n[s];
}

inline int env_int_early(const char* k, int dflt) {
    const char* e = std::getenv(k);
    return e && *e ? std::atoi(e) : dflt;
}
inline bool on() {
    static const bool v = std::getenv("BASALT_DPROF") != nullptr;
    return v;
}
inline int64_t g_ns[kSlots] = {};
inline int64_t g_cnt[kCounts] = {};
inline int64_t g_cpu_hist[8] = {};   // layers by CPU expert count 0..7
inline bool g_seen[64] = {};
/// round 3: BASALT_PRED=1 runs the next layer's router on this layer's FFN input (stats; BASALT_PREF acts on it)
inline bool pred_on() {
    static const bool v = env_int_early("BASALT_PRED", 0) != 0;
    return v;
}        // layers whose CPU expert types were printed

// Runtime switches of the gfx906 port's decode changes (env defaults; BASALT_DPHASES cycles them within one run).
struct Cfg {
    int pre = 0;      // BASALT_PRELAUNCH=1: next head launched before the CPU join
    int lin = 0;      // BASALT_LINEAR: one-stream decode head graphs
    int graphs = 1;   // BASALT_NO_GRAPHS=1 -> 0
};
inline int env_int(const char* k, int dflt) {
    const char* e = std::getenv(k);
    return e && *e ? std::atoi(e) : dflt;
}
inline Cfg& cfg() {
    static Cfg c = [] {
        Cfg v;
        v.pre = env_int("BASALT_PRELAUNCH", 0);   // off by default: not yet measured end to end
        v.lin = env_int("BASALT_LINEAR", 1);   // round 2: one-stream decode head graphs, +9-20 % decode on gfx906 (BASALT_LINEAR=0: the forked graphs)
        v.graphs = env_int("BASALT_NO_GRAPHS", 0) ? 0 : 1;
        return v;
    }();
    return c;
}
inline int g_graph_gen = 0;   // bumped when a switch changes what the decode graphs capture
/// "pre=1,lin=0,graphs=1,fast=1": sets the named switches (fast: the IQ1_S CPU dot, set through `fast_hook`).
inline void (*fast_hook)(int) = nullptr;
inline void apply(const char* spec) {
    Cfg& c = cfg();
    const int lin0 = c.lin;
    for (const char* p = spec; p && *p;) {
        const char* eq = std::strchr(p, '=');
        if (!eq) break;
        const std::string k(p, (size_t) (eq - p));
        const int v = std::atoi(eq + 1);
        if (k == "pre") c.pre = v;
        else if (k == "lin") c.lin = v;
        else if (k == "graphs") c.graphs = v;
        else if (k == "fast" && fast_hook) fast_hook(v);
        p = std::strchr(eq, ',');
        if (p) ++p;
    }
    if (c.lin != lin0) ++g_graph_gen;
}

inline int64_t now_ns() {
    return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Span {
    int s;
    int64_t t0;
    explicit Span(int slot) : s(slot), t0(on() ? now_ns() : 0) {}
    ~Span() {
        if (on()) g_ns[s] += now_ns() - t0;
    }
};

inline void reset() {
    for (auto& x : g_ns) x = 0;
    for (auto& x : g_cnt) x = 0;
    for (auto& x : g_cpu_hist) x = 0;
}

inline void report(const char* label = "all") {
    if (!on() || g_cnt[tok] == 0) return;
    const double T = (double) g_cnt[tok];
    std::fprintf(stderr, "DPROF [%s] tokens %lld, layers/token %.1f, %.2f tok/s\n", label, (long long) g_cnt[tok], g_cnt[layers] / T,
                 1e9 * T / (double) g_ns[step]);
    for (int s = 0; s < kSlots; ++s) std::fprintf(stderr, "DPROF %-12s %8.3f ms/token\n", slot_name(s), g_ns[s] / 1e6 / T);
    std::fprintf(stderr, "DPROF experts/token: hit %.1f fetch %.1f cpu %.1f peer %.1f; cpu layers/token %.1f; hist(cpu experts per layer):",
                 g_cnt[n_hit] / T, g_cnt[n_fetch] / T, g_cnt[n_cpu] / T, g_cnt[n_peer] / T, g_cnt[cpu_layers] / T);
    for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %lld", (long long) g_cpu_hist[i]);
    std::fprintf(stderr, "\n");
    if (g_cnt[pred_layers] > 0) {
        const double L = (double) g_cnt[pred_layers];
        std::fprintf(stderr, "DPROF pred: %lld layers, %.2f of the experts predicted per layer, misses %.3f/layer of which "
                     "predicted %.1f%%; candidates (predicted, not in VRAM) %.3f/layer, used %.1f%%\n",
                     (long long) g_cnt[pred_layers], g_cnt[pred_ov] / L, g_cnt[pred_miss] / L,
                     g_cnt[pred_miss] ? 100.0 * g_cnt[pred_misshit] / g_cnt[pred_miss] : 0.0, g_cnt[pred_cand] / L,
                     g_cnt[pred_cand] ? 100.0 * g_cnt[pred_cand_used] / g_cnt[pred_cand] : 0.0);
    }
    if (g_ns[cpu_job] > 0)
        std::fprintf(stderr, "DPROF cpu pool: %.1f MB/token, %.2f GB/s while busy\n", g_cnt[cpu_bytes] / 1e6 / T,
                     (double) g_cnt[cpu_bytes] / (double) g_ns[cpu_job]);
}

}  // namespace basalt::dprof
