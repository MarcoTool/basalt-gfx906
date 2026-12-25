#include "hip/hip_runtime.h"
// src/models/deepseek41/attn_batch.cpp - attention of a chunk of prompt tokens for one layer.
//
// The dense projections (wkv, wq_a, wq_b, wo_a, wo_b) run over sub-chunks of kSub tokens as MMQ GEMMs. Between them
// the window, compressor and indexer run over the whole sub-chunk and the sparse attention in groups of kMqaT tokens,
// with the positions, window bounds and top-k ids of the whole chunk held on the device. The window rows of a
// sub-chunk are staged in a larger ring than the decode ring, which still receives the rows decode will read.
#include "models/deepseek41/attn_batch.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/attn_dense.hpp"
#include "models/deepseek41/model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace basalt::models::deepseek41 {
namespace {

int kv_source(int il) {
    if (il < 2) return -1;
    if (il < 8) return 2;
    if (il < 14) return 8;
    if (il < 20) return 14;
    return 20;
}
int index_source(int il) {
    int s = -1;
    for (int c : {2, 8, 14, 20, 24, 28, 32, 36})
        if (c <= il) s = c;
    return s;
}
IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

constexpr int kSub = 1024;   // tokens per dense sub-chunk
constexpr int kMqaT = kSub;  // single fused sparse-attention launch per sub-chunk (zero workspace)
constexpr int kStageSlots = kSub + kWindow;   // staged window ring: a sub-chunk plus the rows before it
constexpr size_t kIndexBudget = 160u << 20;   // bytes of indexer workspace

// Device bytes of the buffers that do not grow with the chunk, in the order init allocates them.
struct Sizes {
    size_t xq, kvraw, qr, q, attn, oa, ident, stage, mws, cws, iws, fixed;
};
Sizes sizes(CacheFormat f) {
    namespace mmq = basalt::prefill::mmq;
    const size_t S = kSub;
    Sizes z;
    z.xq = std::max({mmq::q8_bytes((int64_t) S, kAttnEmbd), mmq::q8_bytes((int64_t) S, kAttnQRank),
                     mmq::q8_bytes((int64_t) S * kAttnGroups, kAttnGroupIn),
                     mmq::q8_bytes((int64_t) S, kAttnGroups * kAttnOutRank), (size_t) 1 << 16});
    z.kvraw = S * kLatent * 4;
    z.qr = S * kAttnQRank * 4;
    z.q = z.attn = S * kAttnHeads * kAttnHeadDim * 4;
    z.oa = S * kAttnGroups * kAttnOutRank * 4;
    z.ident = S * 4;
    z.stage = (size_t) kStageSlots * win_row_bytes(f);
    // HIP port: sparse_mqa_tc runs the portable split-K kernels in groups of kAttnMaxTokens tokens, which need sparse_mqa's
    // workspace (upstream: 256 bytes, the fused tensor-core kernel needs none)
    z.mws = (sparse_mqa_workspace_floats(kAttnMaxTokens, kTopK) + 64) * 4;
    z.cws = compress_batch_workspace_bytes(kSub);
    z.iws = kIndexBudget;
    z.fixed = (size_t) (kAttnGroups * S + 16 + 4 * S + 8) * 4;   // each of the two sub-chunk sizes' index arrays (round 5: + the half)
    return z;
}
// per token of the chunk: positions, window bounds, both visible-row limits, top-k ids and count, candidates and count
constexpr size_t kTokenBytes = 4 * (5 + kTopK + 1 + kMaxCandBlocks + 1);

// gfx906 port, round 5: heads 32..63 of a split card's layers on the other card of the split, while this card runs heads
// 0..31 (BASALT_HEAD_SPLIT=0: off; chunks of fewer than BASALT_HEAD_SPLIT_MIN rows, default 512, stay on one card). Per
// 1024-row sub-chunk this card sends (through pinned host memory: the cards have no peer path) q_b's input (q8), the
// staged window rows, the top-k ids of an index-source layer and the compressed rows the other card has not seen; the
// other card runs q_b's second half, RoPE, the sparse MQA of its 32 heads and attn_output_a's groups 4..7, quantizes that
// half of attn_output_b's input and sends it back as column blocks 32..63 of the q8 layout ([64 blocks][S rows]). The
// same kernels and per-row arithmetic as the one-card path, so the result is bitwise the same. This card's half of the
// output projection waits one sub-chunk: sub-chunk s's attn_output_b runs after sub-chunk s+1's heads 0..31.
struct Helper {
    int home = -1, dev = -1;
    CacheFormat fmt = CacheFormat::Fp8;
    int cap = 0, max_pos = 0;
    hipStream_t hs = nullptr, hw = nullptr;   // the other card: work, weights in
    hipStream_t ho = nullptr, hi = nullptr;   // this card: sends out, results in
    hipEvent_t ev_a[2] = {}, ev_d2h[2] = {}, ev_in[2] = {}, ev_rfree[2] = {}, ev_xfree[2] = {}, ev_w[2] = {};   // this card's
    hipEvent_t ev_hfree[2] = {}, ev_ret[2] = {}, ev_wh2d[2] = {}, ev_wuse[2] = {}, ev_pos = nullptr;              // the other's
    uint8_t *hx[2] = {}, *hret[2] = {}, *hwb[2] = {};
    int32_t* hfix = nullptr;
    size_t hx_bytes = 0, hret_bytes = 0, w_bytes = 0, stage_bytes = 0;
    size_t off_stage = 0, off_ids = 0, off_comp = 0, comp_room = 0;
    std::vector<void*> dallocs;
    uint8_t* w1[2] = {};
    int w_layer[2] = {-1, -1};
    int qb_type = -1, oa_type = -1;
    size_t qb_bytes = 0, oa_bytes = 0, qb_src_off = 0, oa_src_off = 0, oa_w_off = 0, sk_w_off = 0;
    void *xqr1 = nullptr, *stage1 = nullptr, *xq1 = nullptr, *xqo1 = nullptr;
    int32_t *ids1 = nullptr, *pos1 = nullptr, *ident1 = nullptr, *fix1 = nullptr;
    int fix_S[2] = {-1, -1};
    float *q1 = nullptr, *attn1 = nullptr, *oa1 = nullptr;
    std::vector<uint8_t*> comp1;
    std::vector<int64_t> comp_hi;
    int pos_T = 0;
    std::unique_ptr<basalt::prefill::mmq::Context> ctx;
    hipError_t first_err = hipSuccess;

    static constexpr int kHalf = kAttnHeads / 2;                       // 32 heads a card
    static constexpr int64_t kQbRows = (int64_t) kHalf * kAttnHeadDim;  // 16384 rows of q_b
    static constexpr int kHalfGroups = kAttnGroups / 2;                // 4 groups of attn_output_a
    static constexpr int kHalfIn = kHalfGroups * kAttnOutRank;         // 4096 columns of attn_output_b
    static constexpr int kFixInts = 4 * kSub + 16;                     // a sub-chunk size's index arrays
    static size_t al(size_t b) { return (b + 255) & ~(size_t) 255; }
    void ck(hipError_t e) {
        if (e != hipSuccess && first_err == hipSuccess) first_err = e;
    }
    // bytes of one q8 block and of one half (32 column blocks) of S rows
    static size_t q8_block_bytes() {
        namespace mmq = basalt::prefill::mmq;
        return (mmq::q8_bytes(1, kHalfIn) - mmq::q8_bytes(0, kHalfIn)) / (size_t) mmq::q8_blocks(kHalfIn);
    }
    static size_t half_bytes(int S) { return (size_t) basalt::prefill::mmq::q8_blocks(kHalfIn) * (size_t) S * q8_block_bytes(); }

    bool dev_alloc(void** p, size_t b) {
        if (core::ws_malloc(p, b) != hipSuccess) return false;
        dallocs.push_back(*p);
        return hipMemset(*p, 0, b) == hipSuccess;
    }

    bool open(int home_dev, int other, CacheFormat f, int cap_rows, int max_positions, int n_layers, const DevTensor* qb,
              const DevTensor* oa, std::string& why) {
        namespace mmq = basalt::prefill::mmq;
        home = home_dev;
        dev = other;
        fmt = f;
        cap = cap_rows;
        max_pos = max_positions;
        qb_type = qb->type;
        oa_type = oa->type;
        qb_bytes = mmq::matrix_bytes(qb_type, kQbRows, kAttnQRank);
        qb_src_off = qb_bytes;   // rows kQbRows.. of q_b
        oa_bytes = (size_t) kHalfGroups * mmq::matrix_bytes(oa_type, kAttnOutRank, kAttnGroupIn);
        oa_src_off = oa_bytes;   // groups 4.. of attn_output_a
        oa_w_off = al(qb_bytes + mmq::read_past_bytes(qb_type, kAttnQRank));
        sk_w_off = al(oa_w_off + oa_bytes + mmq::read_past_bytes(oa_type, kAttnGroupIn));
        w_bytes = sk_w_off + 256;
        stage_bytes = (size_t) kStageSlots * win_row_bytes(fmt);
        off_stage = al(mmq::q8_bytes(kSub, kAttnQRank));
        off_ids = al(off_stage + stage_bytes);
        off_comp = al(off_ids + (size_t) kSub * kTopK * 4);
        comp_room = (size_t) (max_pos + 2) * comp_row_bytes(fmt);
        hx_bytes = al(off_comp + comp_room);
        hret_bytes = al(half_bytes(kSub));
        comp1.assign((size_t) n_layers, nullptr);
        comp_hi.assign((size_t) n_layers, 0);
        bool ok = true;
        {
            core::OnDevice od(dev);
            ok = hipStreamCreateWithFlags(&hs, hipStreamNonBlocking) == hipSuccess &&
                 hipStreamCreateWithFlags(&hw, hipStreamNonBlocking) == hipSuccess &&
                 hipEventCreateWithFlags(&ev_pos, hipEventDisableTiming) == hipSuccess;
            for (int b = 0; ok && b < 2; ++b)
                for (hipEvent_t* e : {&ev_hfree[b], &ev_ret[b], &ev_wh2d[b], &ev_wuse[b]})
                    ok = ok && hipEventCreateWithFlags(e, hipEventDisableTiming) == hipSuccess;
            ok = ok && dev_alloc((void**) &w1[0], w_bytes) && dev_alloc((void**) &w1[1], w_bytes) &&
                 dev_alloc(&xqr1, mmq::q8_bytes(kSub, kAttnQRank)) && dev_alloc(&stage1, stage_bytes) &&
                 dev_alloc((void**) &ids1, (size_t) cap * kTopK * 4) && dev_alloc((void**) &pos1, (size_t) 5 * cap * 4) &&
                 dev_alloc((void**) &ident1, (size_t) kSub * 4) && dev_alloc((void**) &fix1, (size_t) 2 * kFixInts * 4) &&
                 dev_alloc((void**) &q1, (size_t) kSub * kHalf * kAttnHeadDim * 4) &&
                 dev_alloc((void**) &attn1, (size_t) kSub * kHalf * kAttnHeadDim * 4) &&
                 dev_alloc(&xq1, mmq::q8_bytes((int64_t) kSub * kHalfGroups, kAttnGroupIn)) &&
                 dev_alloc((void**) &oa1, (size_t) kSub * kHalfIn * 4) && dev_alloc(&xqo1, mmq::q8_bytes(kSub, kHalfIn));
            if (ok) {
                ctx = std::make_unique<mmq::Context>();
                mmq::iota(ident1, kSub, hs);
                ok = hipStreamSynchronize(hs) == hipSuccess;
            }
        }
        {
            core::OnDevice od(home);
            ok = ok && hipStreamCreateWithFlags(&ho, hipStreamNonBlocking) == hipSuccess &&
                 hipStreamCreateWithFlags(&hi, hipStreamNonBlocking) == hipSuccess;
            for (int b = 0; ok && b < 2; ++b)
                for (hipEvent_t* e : {&ev_a[b], &ev_d2h[b], &ev_in[b], &ev_rfree[b], &ev_xfree[b], &ev_w[b]})
                    ok = ok && hipEventCreateWithFlags(e, hipEventDisableTiming) == hipSuccess;
        }
        for (int b = 0; ok && b < 2; ++b)
            ok = hipHostMalloc((void**) &hx[b], hx_bytes, hipHostMallocPortable) == hipSuccess &&
                 hipHostMalloc((void**) &hret[b], hret_bytes, hipHostMallocPortable) == hipSuccess &&
                 hipHostMalloc((void**) &hwb[b], w_bytes, hipHostMallocPortable) == hipSuccess;
        ok = ok && hipHostMalloc((void**) &hfix, (size_t) 2 * kFixInts * 4, hipHostMallocPortable) == hipSuccess;
        if (!ok) why = "out of memory for the head split";
        return ok;
    }

    ~Helper() {
        if (dev >= 0) {
            core::OnDevice od(dev);
            if (hs) hipStreamSynchronize(hs);
            if (hw) hipStreamSynchronize(hw);
        }
        if (home >= 0) {
            core::OnDevice od(home);
            if (ho) hipStreamSynchronize(ho);
            if (hi) hipStreamSynchronize(hi);
            for (int b = 0; b < 2; ++b)
                for (hipEvent_t e : {ev_a[b], ev_d2h[b], ev_in[b], ev_rfree[b], ev_xfree[b], ev_w[b]})
                    if (e) hipEventDestroy(e);
            if (ho) hipStreamDestroy(ho);
            if (hi) hipStreamDestroy(hi);
        }
        if (dev >= 0) {
            core::OnDevice od(dev);
            for (int b = 0; b < 2; ++b)
                for (hipEvent_t e : {ev_hfree[b], ev_ret[b], ev_wh2d[b], ev_wuse[b]})
                    if (e) hipEventDestroy(e);
            if (ev_pos) hipEventDestroy(ev_pos);
            ctx.reset();
            for (uint8_t* p : comp1)
                if (p) core::ws_free(p);
            for (void* p : dallocs) core::ws_free(p);
            if (hs) hipStreamDestroy(hs);
            if (hw) hipStreamDestroy(hw);
        }
        for (int b = 0; b < 2; ++b)
            for (uint8_t* p : {hx[b], hret[b], hwb[b]})
                if (p) hipHostFree(p);
        if (hfix) hipHostFree(hfix);
    }

    // The chunk's positions (Impl::upload_positions' host array, 5 arrays of T).
    void positions(const int32_t* h, int T) {
        core::OnDevice od(dev);
        ck(hipMemcpyAsync(pos1, h, (size_t) 5 * (size_t) T * 4, hipMemcpyHostToDevice, hs));
        ck(hipEventRecord(ev_pos, hs));
        pos_T = T;
    }
    void positions_done() {
        if (ev_pos) hipEventSynchronize(ev_pos);
    }

    // The index arrays of S rows on the other card: [4S] gather ids (t * 4 + g), {0, S}, {0, S, .., 4S}.
    int32_t* fixed(int S) {
        const int v = S == kSub ? 0 : 1;
        int32_t* d = fix1 + (size_t) v * kFixInts;
        if (fix_S[v] != S) {
            fix_S[v] = S;
            int32_t* h = hfix + (size_t) v * kFixInts;
            for (int g = 0; g < kHalfGroups; ++g)
                for (int t = 0; t < S; ++t) h[(size_t) g * S + t] = t * kHalfGroups + g;
            int32_t* bd = h + (size_t) kHalfGroups * S;
            bd[0] = 0;
            bd[1] = S;
            for (int g = 0; g <= kHalfGroups; ++g) bd[2 + g] = g * S;
            ck(hipMemcpyAsync(d, h, (size_t) kFixInts * 4, hipMemcpyHostToDevice, hs));
        }
        return d;
    }

    // Layer il's second halves of q_b and attn_output_a (and its sinks) onto the other card, unless already there.
    bool stage_weights(int il, const DevTensor* qb, const DevTensor* oa, const DevTensor* sk) {
        namespace mmq = basalt::prefill::mmq;
        const int p = il & 1;
        if (w_layer[p] == il) return true;
        if (qb->type != qb_type || oa->type != oa_type) return false;
        {
            core::OnDevice od(home);
            ck(hipStreamWaitEvent(ho, ev_wh2d[p], 0));   // the buffer's last copy out
            ck(hipMemcpyAsync(hwb[p], (const uint8_t*) qb->ptr + qb_src_off, qb_bytes, hipMemcpyDeviceToHost, ho));
            ck(hipMemcpyAsync(hwb[p] + oa_w_off, (const uint8_t*) oa->ptr + oa_src_off, oa_bytes, hipMemcpyDeviceToHost, ho));
            ck(hipMemcpyAsync(hwb[p] + sk_w_off, sk->ptr, (size_t) kAttnHeads * 4, hipMemcpyDeviceToHost, ho));
            ck(hipEventRecord(ev_w[p], ho));
        }
        {
            core::OnDevice od(dev);
            ck(hipStreamWaitEvent(hw, ev_w[p], 0));
            ck(hipStreamWaitEvent(hw, ev_wuse[p], 0));   // the layer that held this buffer is done with it
            ck(hipMemcpyAsync(w1[p], hwb[p], w_bytes, hipMemcpyHostToDevice, hw));
            ck(hipEventRecord(ev_wh2d[p], hw));
        }
        w_layer[p] = il;
        return true;
    }
    void layer_begin(int il) {
        core::OnDevice od(dev);
        ck(hipStreamWaitEvent(hs, ev_wh2d[il & 1], 0));
    }
    void layer_end(int il) {
        core::OnDevice od(dev);
        ck(hipEventRecord(ev_wuse[il & 1], hs));
    }

    // A sub-chunk out of this card, once its stream `st` has made it (recorded here); the copies on `ho`.
    void send(int par, hipStream_t st, int S, const void* xqr, const void* stage, const int32_t* ids, const uint8_t* comp,
              int64_t lo, int64_t hi_rows, size_t rb) {
        namespace mmq = basalt::prefill::mmq;
        core::OnDevice od(home);
        ck(hipEventRecord(ev_a[par], st));
        ck(hipStreamWaitEvent(ho, ev_a[par], 0));
        ck(hipStreamWaitEvent(ho, ev_hfree[par], 0));   // the other card has read this host buffer's last contents
        ck(hipMemcpyAsync(hx[par], xqr, mmq::q8_bytes(S, kAttnQRank), hipMemcpyDeviceToHost, ho));
        ck(hipMemcpyAsync(hx[par] + off_stage, stage, stage_bytes, hipMemcpyDeviceToHost, ho));
        if (ids) ck(hipMemcpyAsync(hx[par] + off_ids, ids, (size_t) S * kTopK * 4, hipMemcpyDeviceToHost, ho));
        if (comp && hi_rows > lo) ck(hipMemcpyAsync(hx[par] + off_comp, comp + (size_t) lo * rb, (size_t) (hi_rows - lo) * rb, hipMemcpyDeviceToHost, ho));
        ck(hipEventRecord(ev_d2h[par], ho));
    }

    // The other card's half of the sub-chunk at s0 (S rows) of layer il; its result into hret[par].
    bool compute(int par, int il, int S, int s0, int ratio, int ks, const RopeTable& rope, int ob_type, bool ids,
                 int64_t lo, int64_t hi_rows, size_t rb) {
        namespace mmq = basalt::prefill::mmq;
        core::OnDevice od(dev);
        const int T = pos_T;
        ck(hipStreamWaitEvent(hs, ev_d2h[par], 0));
        ck(hipMemcpyAsync(xqr1, hx[par], mmq::q8_bytes(S, kAttnQRank), hipMemcpyHostToDevice, hs));
        ck(hipMemcpyAsync(stage1, hx[par] + off_stage, stage_bytes, hipMemcpyHostToDevice, hs));
        if (ids) ck(hipMemcpyAsync(ids1 + (size_t) s0 * kTopK, hx[par] + off_ids, (size_t) S * kTopK * 4, hipMemcpyHostToDevice, hs));
        if (ratio) {
            uint8_t*& c = comp1[(size_t) ks];
            if (!c) {
                void* v = nullptr;
                // r6: a layer's compressed rows are max_pos / ratio (+ the partial one), not max_pos: sizing every layer's copy
                // for max_pos took (ratio - 1) / ratio of it for nothing and, at a 1M context, the second card's last ~1.4 GiB
                const size_t layer_room = (size_t) (max_pos / ratio + 2) * rb;
                if (core::ws_malloc(&v, std::min(layer_room, comp_room)) != hipSuccess) return false;
                c = (uint8_t*) v;
            }
            if (hi_rows > lo) ck(hipMemcpyAsync(c + (size_t) lo * rb, hx[par] + off_comp, (size_t) (hi_rows - lo) * rb, hipMemcpyHostToDevice, hs));
        }
        ck(hipEventRecord(ev_hfree[par], hs));
        int32_t* fx = fixed(S);
        int32_t *hid = fx, *bd = fx + (size_t) kHalfGroups * S, *hb = bd + 2;
        const uint8_t* w = w1[il & 1];
        mmq::Product p;
        p.w = w;
        p.type = qb_type;
        p.w_rows = kQbRows;
        p.w_cols = kAttnQRank;
        p.expert_bytes = qb_bytes;
        p.n = 1;
        p.xq = xqr1;
        p.bounds = bd;
        p.ids = ident1;
        p.total_rows = S;
        p.max_rows = S;
        p.dst = q1;
        p.ld_dst = kQbRows;
        ctx->run(p, hs);
        rope_rows(q1, S * kHalf, kAttnHeadDim, kHalf, pos1 + s0, rope, false, hs);
        MqaArgs a;
        a.n_tokens = S;
        a.q = q1;
        a.win = stage1;
        a.win_type = fmt == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kStageSlots;
        a.win_start = pos1 + T + s0;
        a.win_n = pos1 + 2 * T + s0;
        if (ratio) {
            a.comp = comp1[(size_t) ks];
            a.comp_type = fmt == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids1 + (size_t) s0 * kTopK;
            a.n_sel = kTopK;
            a.comp_limit = pos1 + (ratio == 2 ? 4 : 3) * T + s0;
        }
        a.sinks = (const float*) (w + sk_w_off);
        a.pos = pos1 + s0;
        a.rope = rope;
        a.out = attn1;
        a.head0 = kHalf;
        a.heads = kHalf;
        if (!sparse_mqa_g906(a, hs)) return false;
        mmq::quantize(attn1, hid, xq1, oa_type, kAttnGroupIn, kAttnGroupIn, (int64_t) kHalfGroups * S, hs);
        mmq::Product o;
        o.w = w + oa_w_off;
        o.type = oa_type;
        o.w_rows = kAttnOutRank;
        o.w_cols = kAttnGroupIn;
        o.expert_bytes = mmq::matrix_bytes(oa_type, kAttnOutRank, kAttnGroupIn);
        o.n = kHalfGroups;
        o.xq = xq1;
        o.bounds = hb;
        o.ids = hid;
        o.total_rows = (int64_t) kHalfGroups * S;
        o.max_rows = S;
        o.dst = oa1;
        o.ld_dst = kAttnOutRank;
        ctx->run(o, hs);
        mmq::quantize(oa1, nullptr, xqo1, ob_type, kHalfIn, kHalfIn, S, hs);
        ck(hipStreamWaitEvent(hs, ev_rfree[par], 0));   // this card has copied the host buffer's last result in
        ck(hipMemcpyAsync(hret[par], xqo1, half_bytes(S), hipMemcpyDeviceToHost, hs));
        ck(hipEventRecord(ev_ret[par], hs));
        ck(hipGetLastError());
        return true;
    }

    // The result into `dst` (this card), on `hi` once it is there and dst is free; `st` waits for it in wait().
    void receive(int par, void* dst, int S) {
        core::OnDevice od(home);
        ck(hipStreamWaitEvent(hi, ev_ret[par], 0));
        ck(hipStreamWaitEvent(hi, ev_xfree[par], 0));
        ck(hipMemcpyAsync(dst, hret[par], half_bytes(S), hipMemcpyHostToDevice, hi));
        ck(hipEventRecord(ev_in[par], hi));
        ck(hipEventRecord(ev_rfree[par], hi));
    }
    void wait(int par, hipStream_t st) { ck(hipStreamWaitEvent(st, ev_in[par], 0)); }
    void done(int par, hipStream_t st) { ck(hipEventRecord(ev_xfree[par], st)); }
};

class Impl final : public AttnBatch {
public:
    Impl(const DsModel& m, const AttnCaches& c, int cap, int max_pos) : m_(m), g_(m.geo()), c_(c), cap_(cap), max_pos_(max_pos) {}
    ~Impl() override {
        helper_.reset();
        core::OnDevice g(m_.device());
        if (pos_copied_) {
            if (pos_live_) hipEventSynchronize(pos_copied_);
            hipEventDestroy(pos_copied_);
        }
        if (h_pos_) hipHostFree(h_pos_);
        for (void* p : allocs_) core::ws_free(p);
        for (Fixed& f : fixed_)
            if (f.host) hipHostFree(f.host);
    }

    bool init(std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const size_t C = (size_t) cap_, S = kSub;
        const Sizes z = sizes(c_.format);
        bool ok = alloc(&xq_, z.xq) && alloc(&kvraw_, z.kvraw) && alloc(&qr_, z.qr) && alloc(&q_, z.q) &&
                  alloc(&attn_, z.attn) && alloc(&oa_, z.oa) && alloc(&ident_, z.ident) && alloc(&stage_, z.stage) &&
                  alloc(&mws_, z.mws) && alloc(&cws_, z.cws) && alloc(&iws_, z.iws) &&
                  alloc(&d_pos_buf_, 5 * C * 4) && alloc(&ids_, C * kTopK * 4) && alloc(&idn_, C * 4) &&
                  alloc(&cand_, C * kMaxCandBlocks * 4) && alloc(&cand_n_, C * 4) &&
                  hipHostAlloc((void**) &h_pos_, 5 * C * 4, hipHostMallocPortable) == hipSuccess &&
                  hipEventCreateWithFlags(&pos_copied_, hipEventDisableTiming) == hipSuccess;
        if (ok) {
            d_pos_ = d_pos_buf_;
            d_start_ = d_pos_ + C;
            d_n_ = d_start_ + C;
            d_lim_[0] = d_n_ + C;
            d_lim_[1] = d_lim_[0] + C;
        }
        // layer-independent index arrays of the full and the tail sub-chunk, uploaded once from pinned memory
        for (Fixed& f : fixed_) {
            f.dev = nullptr;
            ok = ok && alloc(&f.dev, z.fixed) && hipHostMalloc((void**) &f.host, z.fixed) == hipSuccess;
        }
        if (ok) {
            mmq::iota(ident_, (int64_t) S, nullptr);
            hipDeviceSynchronize();
        }
        if (!ok) err = "out of device memory for the batched attention";
        return ok;
    }

    bool run(int il, int64_t pos0, int T, const float* x, float* out, void* stream, std::string& err) override {
        hipStream_t st = (hipStream_t) stream;
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        if (il == 0 || chunk_pos0_ != pos0 || chunk_n_ != T) upload_positions(pos0, T, st);
        if (split_ready(il, T)) {
            const int r = run_split(il, pos0, T, x, out, st, err);
            if (r >= 0) return r == 1;   // -1: this layer on one card after all
        }
        for (int s0 = 0; s0 < T; s0 += kSub) {
            const int S = std::min(kSub, T - s0);
            const float* xs = x + (size_t) s0 * kAttnEmbd;
            select_fixed(S, stream);
            if (!dense_in(il, s0, S, xs, stream, err)) return false;
            if (!sub(il, pos0, s0, S, xs, stream, err)) return false;
            if (!dense_out(il, S, out + (size_t) s0 * kAttnEmbd, stream, err)) return false;
        }
        return true;
    }

    bool compress_only(int il, int64_t pos0, int T, const float* x, void* stream, std::string& err) override {
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        if (chunk_pos0_ != pos0 || chunk_n_ != T) upload_positions(pos0, T, (hipStream_t) stream);
        for (int s0 = 0; s0 < T; s0 += kSub)
            if (!compress_sub(il, x + (size_t) s0 * kAttnEmbd, d_pos_ + s0, std::min(kSub, T - s0), stream, err)) return false;
        return true;
    }

private:
    // positions, window bounds and visible compressed rows of the whole chunk
    void upload_positions(int64_t pos0, int T, hipStream_t st) {
        if (pos_live_) hipEventSynchronize(pos_copied_);
        if (helper_) helper_->positions_done();
        int32_t* pos = h_pos_;
        int32_t* start = pos + T;
        int32_t* n = start + T;
        int32_t* l1 = n + T;
        int32_t* l2 = l1 + T;
        for (int t = 0; t < T; ++t) {
            const int32_t p = (int32_t) (pos0 + t);
            pos[t] = p;
            start[t] = std::max<int32_t>(0, p - (kWindow - 1));
            n[t] = p - start[t] + 1;
            l1[t] = p + 1;
            l2[t] = (p + 1) / 2;
        }
        d_pos_ = d_pos_buf_;
        d_start_ = d_pos_ + T;
        d_n_ = d_start_ + T;
        d_lim_[0] = d_n_ + T;
        d_lim_[1] = d_lim_[0] + T;
        hipMemcpyAsync(d_pos_buf_, h_pos_, (size_t) 5 * (size_t) T * sizeof(int32_t), hipMemcpyHostToDevice, st);
        hipEventRecord(pos_copied_, st);
        if (helper_) helper_->positions(h_pos_, T);
        pos_live_ = true;
        chunk_pos0_ = pos0;
        chunk_n_ = T;
    }

    struct Fixed {
        int32_t *dev = nullptr, *host = nullptr;
        int S = -1;
    };

    // Points wo_ids_ / bounds_ at the arrays for S tokens, uploading them the first time S is seen.
    void select_fixed(int S, void* stream) {
        Fixed& f = fixed_[S == kSub ? 0 : 1];
        if (f.S != S) {
            f.S = S;
            int32_t* h = f.host;
            for (int g = 0; g < kAttnGroups; ++g)
                for (int t = 0; t < S; ++t) h[(size_t) g * S + t] = t * kAttnGroups + g;
            int32_t* bd = h + (size_t) kAttnGroups * S;
            bd[0] = 0;
            bd[1] = S;
            for (int g = 0; g <= kAttnGroups; ++g) bd[2 + g] = g * S;
            int32_t* hh = bd + 16;   // round 5: heads 0..31's groups 0..3 (t * 4 + g), then their bounds
            for (int g = 0; g < kAttnGroups / 2; ++g)
                for (int t = 0; t < S; ++t) hh[(size_t) g * S + t] = t * (kAttnGroups / 2) + g;
            int32_t* hbd = hh + (size_t) (kAttnGroups / 2) * S;
            for (int g = 0; g <= kAttnGroups / 2; ++g) hbd[g] = g * S;
            hipMemcpyAsync(f.dev, h, (size_t) (kAttnGroups * S + 16 + 4 * S + 8) * 4, hipMemcpyHostToDevice, (hipStream_t) stream);
        }
        wo_ids_ = f.dev;
        bounds_ = f.dev + (size_t) kAttnGroups * S;
        half_ids_ = bounds_ + 16;
        half_bounds_ = half_ids_ + (size_t) (kAttnGroups / 2) * S;
    }

    // y[S][rows] = x . W^T for one dense matrix (x already quantized for its type)
    void gemm(const DevTensor* w, int rows, int cols, const void* xq, int S, float* dst, void* stream) {
        namespace mmq = basalt::prefill::mmq;
        mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds_;
        p.ids = ident_;
        p.total_rows = S;
        p.max_rows = S;
        p.dst = dst;
        p.ld_dst = rows;
        p.w_static = true;
        ctx_.run(p, stream);
    }

    bool dense_in(int il, int s0, int S, const float* x, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        auto Tn = [&](const char* n) { return m_.tensor(il, n); };
        const DevTensor *wkv = Tn("attn_kv.weight"), *qa = Tn("attn_q_a.weight"), *qan = Tn("attn_q_a_norm.weight"),
                        *qb = Tn("attn_q_b.weight");
        if (!wkv || !qa || !qan || !qb) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        mmq::quantize(x, nullptr, xq_, wkv->type, kAttnEmbd, kAttnEmbd, S, stream);
        gemm(wkv, kLatent, kAttnEmbd, xq_, S, kvraw_, stream);
        if (qa->type != wkv->type) mmq::quantize(x, nullptr, xq_, qa->type, kAttnEmbd, kAttnEmbd, S, stream);
        gemm(qa, kAttnQRank, kAttnEmbd, xq_, S, qr_, stream);
        rms_norm_rows(qr_, (const float*) qan->ptr, kAttnQRank, g_.rms_eps, S, stream);
        mmq::quantize(qr_, nullptr, xq_, qb->type, kAttnQRank, kAttnQRank, S, stream);
        gemm(qb, kAttnHeads * kAttnHeadDim, kAttnQRank, xq_, S, q_, stream);
        rope_rows(q_, S * kAttnHeads, kAttnHeadDim, kAttnHeads, d_pos_ + s0, c_.rope[g_.compress_ratio[(size_t) il] ? 1 : 0],
                  false, stream);
        return true;
    }

    bool dense_out(int il, int S, float* out, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const DevTensor *oa = m_.tensor(il, "attn_output_a.weight"), *ob = m_.tensor(il, "attn_output_b.weight");
        if (!oa || !ob) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        // wo_a is block-diagonal: group g multiplies column g of every token's [8][4096] attention row
        mmq::quantize(attn_, wo_ids_, xq_, oa->type, kAttnGroupIn, kAttnGroupIn, (int64_t) kAttnGroups * S, stream);
        mmq::Product p;
        p.w = oa->ptr;
        p.type = oa->type;
        p.w_rows = kAttnOutRank;
        p.w_cols = kAttnGroupIn;
        p.expert_bytes = mmq::matrix_bytes(oa->type, kAttnOutRank, kAttnGroupIn);
        p.n = kAttnGroups;
        p.xq = xq_;
        p.bounds = bounds_ + 2;
        p.ids = wo_ids_;
        p.total_rows = (int64_t) kAttnGroups * S;
        p.max_rows = S;
        p.dst = oa_;
        p.ld_dst = kAttnOutRank;
        p.w_static = true;
        ctx_.run(p, stream);
        mmq::quantize(oa_, nullptr, xq_, ob->type, kAttnGroups * kAttnOutRank, kAttnGroups * kAttnOutRank, S, stream);
        gemm(ob, kAttnEmbd, kAttnGroups * kAttnOutRank, xq_, S, out, stream);
        return true;
    }

    // The compressed latents and index keys of S tokens of a kv-source layer.
    bool compress_sub(int il, const float* x, const int32_t* d_pos, int S, void* stream, std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *wc = Tn("attn_compressor_kv.weight"), *cn = Tn("attn_compressor_norm.weight");
        const DevTensor *wg = ratio == 2 ? Tn("attn_compressor_gate.weight") : nullptr;
        const DevTensor *ik = Tn("indexer.attn_k.weight"), *ikn = Tn("indexer.k_norm.weight");
        if (!wc || !cn || (ratio == 2 && !wg)) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
            return false;
        }
        CompressArgs ca;
        ca.ratio = ratio;
        ca.format = c_.format;
        ca.rms_eps = g_.rms_eps;
        ca.n_embd = kAttnEmbd;
        ca.w_kv = (const uint16_t*) wc->ptr;
        ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
        ca.norm_w = (const float*) cn->ptr;
        ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
        ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
        ca.rope_freq = c_.freq[1];
        ca.state_kv = (*c_.st_kv)[(size_t) il];
        ca.state_score = (*c_.st_sc)[(size_t) il];
        ca.comp_kv = (*c_.comp_kv)[(size_t) il];
        ca.comp_ik = (*c_.comp_ik)[(size_t) il];
        compress_batch(ca, x, d_pos, S, cws_, stream);
        return true;
    }

    // One sub-chunk of S tokens starting at token s0 of the chunk: window, compressor, indexer, sparse attention.
    bool sub(int il, int64_t pos0, int s0, int S, const float* x, void* stream, std::string& err, bool attend = true) {
        const int ratio = g_.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *kvn = Tn("attn_kv_a_norm.weight"), *sk = Tn("attn_sinks.weight");
        if (!kvn || !sk) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const int32_t *d_pos = d_pos_ + s0, *d_start = d_start_ + s0, *d_n = d_n_ + s0;
        const int32_t* d_lim = ratio ? d_lim_[ratio == 2 ? 1 : 0] + s0 : nullptr;
        const int64_t p0 = pos0 + s0, pos_last = p0 + S - 1;
        uint8_t* ring = (*c_.ring)[(size_t) il];

        const int64_t lo = std::max<int64_t>(0, p0 - (kWindow - 1));
        window_stage_copy(ring, (uint8_t*) stage_, kStageSlots, lo, (int) (p0 - lo), c_.format, stream);
        kv_window_stage(kvraw_, (const float*) kvn->ptr, d_pos, S, g_.rms_eps, c_.freq[kind], (uint8_t*) stage_, kStageSlots, ring,
                        std::max(0, S - kWindowSlots), c_.format, stream);

        int sel = 0;
        if (ratio) {
            const int ks = kv_source(il);
            if (ks == il) {
                if (!compress_sub(il, x, d_pos, S, stream, err)) return false;
            }
            if (index_source(il) == il) {
                const DevTensor *iqb = Tn("indexer.attn_q_b.weight"), *ipj = Tn("indexer.proj.weight");
                if (!iqb || !ipj) {
                    err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                    return false;
                }
                // tokens per indexer call: the score buffers of a call (rows x tokens) stay inside the workspace
                const size_t rows = (size_t) ((p0 + S) / ratio) + 1;
                const int index_tokens = (int) std::max<size_t>(16, std::min<size_t>(kSub, (kIndexBudget - 4096) /
                    ((kIdxHeads * kIdxDim + kIdxHeads) * 4 + rows * 9)));
                for (int g0 = 0; g0 < S; g0 += index_tokens) {
                    const int n = std::min(index_tokens, S - g0);
                    IndexerArgs ia;
                    ia.mode = index_mode(il);
                    ia.ratio = ratio;
                    ia.format = c_.format;
                    ia.n_embd = kAttnEmbd;
                    ia.n_comp = std::max<int>(1, (int) ((p0 + g0 + n) / ratio));
                    ia.w_q = (const uint16_t*) iqb->ptr;
                    ia.w_proj = (const uint16_t*) ipj->ptr;
                    ia.rope_freq = c_.freq[1];
                    ia.comp_ik = (*c_.comp_ik)[(size_t) ks];
                    ia.cand_ids = cand_ + (size_t) (s0 + g0) * kMaxCandBlocks;
                    ia.cand_n = cand_n_ + s0 + g0;
                    ia.out_ids = ids_ + (size_t) (s0 + g0) * kTopK;
                    ia.out_n = idn_ + s0 + g0;
                    indexer_select_batch(ia, qr_ + (size_t) g0 * kAttnQRank, x + (size_t) g0 * kAttnEmbd, d_pos + g0, n, iws_,
                                         stream);
                }
            }
            sel = kTopK;
        }
        (void) pos_last;
        if (!attend) return true;   // round 5: the head split runs the attention itself

        for (int l0 = 0; l0 < S; l0 += kMqaT) {
            MqaArgs a;
            a.n_tokens = std::min(kMqaT, S - l0);
            a.q = q_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            a.win = stage_;
            a.win_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            a.win_cap = kStageSlots;
            a.win_start = d_start + l0;
            a.win_n = d_n + l0;
            if (ratio) {
                a.comp = (*c_.comp_kv)[(size_t) kv_source(il)];
                a.comp_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                a.sel = ids_ + (size_t) (s0 + l0) * kTopK;
                a.n_sel = sel;
                a.comp_limit = d_lim + l0;
            }
            a.sinks = (const float*) sk->ptr;
            a.pos = d_pos + l0;
            a.rope = c_.rope[kind];
            a.out = attn_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            sparse_mqa_tc(a, mws_, stream);
        }
        return true;
    }

    template <class P>
    bool alloc(P** p, size_t bytes) {
        void* v = nullptr;
        if (core::ws_malloc(&v, bytes) != hipSuccess) return false;
        hipMemset(v, 0, bytes);
        allocs_.push_back(v);
        *p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    AttnCaches c_;
    int cap_, max_pos_;
    int64_t chunk_pos0_ = -1;
    int chunk_n_ = 0;
    Fixed fixed_[2];
    void* stage_ = nullptr;
    std::vector<void*> allocs_;
    void *xq_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    float *kvraw_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr, *mws_ = nullptr;
    int32_t *d_pos_buf_ = nullptr, *h_pos_ = nullptr;
    hipEvent_t pos_copied_ = nullptr;
    bool pos_live_ = false;
    int32_t *d_pos_ = nullptr, *d_start_ = nullptr, *d_n_ = nullptr, *d_lim_[2] = {nullptr, nullptr}, *ids_ = nullptr,
            *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr, *ident_ = nullptr, *wo_ids_ = nullptr, *bounds_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
    // round 5: the head split
    std::unique_ptr<Helper> helper_;
    bool helper_failed_ = false;
    int32_t *half_ids_ = nullptr, *half_bounds_ = nullptr;
    void* xqr_[2] = {nullptr, nullptr};   // q_b's input of the last two sub-chunks (what crosses)
    void* xqo_[2] = {nullptr, nullptr};   // attn_output_b's input of the last two sub-chunks (half from the other card)

    bool split_ready(int il, int T) {
        static const bool on = [] {
            const char* e = std::getenv("BASALT_HEAD_SPLIT");
            return !(e && e[0] == '0');
        }();
        static const int min_rows = [] {
            const char* e = std::getenv("BASALT_HEAD_SPLIT_MIN");
            return e && *e ? std::atoi(e) : 8192;
        }();
        static const bool g906 = [] {
            const char* v = std::getenv("BASALT_G906_ATTN");
            return !(v != nullptr && v[0] == '0');
        }();
        if (!on || !g906 || helper_failed_ || T < min_rows || m_.split_at() <= 0) return false;
        if (helper_) return true;
        helper_failed_ = true;   // until it opens
        int home = -1;
        if (hipGetDevice(&home) != hipSuccess) return false;
        const int other = m_.card_device(1 - m_.card_of(il));
        if (other == home || other < 0) return false;
        const DevTensor *qb = m_.tensor(il, "attn_q_b.weight"), *oa = m_.tensor(il, "attn_output_a.weight"),
                        *ob = m_.tensor(il, "attn_output_b.weight");
        if (!qb || !oa || !ob) return false;
        namespace mmq = basalt::prefill::mmq;
        if (!alloc(&xqr_[0], mmq::q8_bytes(kSub, kAttnQRank)) || !alloc(&xqr_[1], mmq::q8_bytes(kSub, kAttnQRank)) ||
            !alloc(&xqo_[0], mmq::q8_bytes(kSub, kAttnGroups * kAttnOutRank)) ||
            !alloc(&xqo_[1], mmq::q8_bytes(kSub, kAttnGroups * kAttnOutRank)))
            return false;
        auto h = std::make_unique<Helper>();
        std::string why;
        const bool opened = h->open(home, other, c_.format, cap_, max_pos_, g_.n_layers, qb, oa, why);
        (void) hipSetDevice(home);
        if (!opened) {
            basalt::log::warn("basalt deepseek41", "head split off: %s", why.c_str());
            return false;
        }
        helper_ = std::move(h);
        helper_->positions(h_pos_, chunk_n_);
        (void) hipSetDevice(home);
        helper_failed_ = false;
        if (std::getenv("BASALT_PREFILL_STATS"))
            basalt::log::info("basalt deepseek41", "head split: device %d runs heads 32..63 of device %d's layers (from layer %d, %d rows)",
                              other, home, il, T);
        return true;
    }

    // 1: done, 0: failed (err), -1: run this layer on one card (its weights do not fit the split's buffers)
    int run_split(int il, int64_t pos0, int T, const float* x, float* out, hipStream_t st, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        auto Tn = [&](int l, const char* n) { return m_.tensor(l, n); };
        const DevTensor *wkv = Tn(il, "attn_kv.weight"), *qa = Tn(il, "attn_q_a.weight"), *qan = Tn(il, "attn_q_a_norm.weight"),
                        *qb = Tn(il, "attn_q_b.weight"), *oa = Tn(il, "attn_output_a.weight"), *ob = Tn(il, "attn_output_b.weight"),
                        *sk = Tn(il, "attn_sinks.weight");
        if (!wkv || !qa || !qan || !qb || !oa || !ob || !sk) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return 0;
        }
        int home = 0;
        (void) hipGetDevice(&home);
        Helper& h = *helper_;
        if (!h.stage_weights(il, qb, oa, sk)) return -1;
        if (il + 1 < g_.n_layers && m_.card_of(il + 1) == m_.card_of(il)) {   // the next layer's halves while this one runs
            const DevTensor *qb2 = Tn(il + 1, "attn_q_b.weight"), *oa2 = Tn(il + 1, "attn_output_a.weight"),
                            *sk2 = Tn(il + 1, "attn_sinks.weight");
            if (qb2 && oa2 && sk2) (void) h.stage_weights(il + 1, qb2, oa2, sk2);
        }
        h.layer_begin(il);
        (void) hipSetDevice(home);
        const int ratio = g_.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        const int ks = ratio ? kv_source(il) : -1;
        const bool send_ids = ratio && index_source(il) == il;
        const size_t rb = (size_t) comp_row_bytes(c_.format);
        int pend_par = -1, pend_s0 = 0, pend_S = 0;
        int sidx = 0;
        for (int s0 = 0; s0 < T; s0 += kSub, ++sidx) {
            const int S = std::min(kSub, T - s0), par = sidx & 1;
            const float* xs = x + (size_t) s0 * kAttnEmbd;
            if (sidx > 0) hipStreamWaitEvent(st, h.ev_d2h[par ^ 1], 0);   // the staged window rows went out
            select_fixed(S, st);
            // projections in: kv, q_a, its norm, q_b's input (for both cards)
            mmq::quantize(xs, nullptr, xq_, wkv->type, kAttnEmbd, kAttnEmbd, S, st);
            gemm(wkv, kLatent, kAttnEmbd, xq_, S, kvraw_, st);
            if (qa->type != wkv->type) mmq::quantize(xs, nullptr, xq_, qa->type, kAttnEmbd, kAttnEmbd, S, st);
            gemm(qa, kAttnQRank, kAttnEmbd, xq_, S, qr_, st);
            rms_norm_rows(qr_, (const float*) qan->ptr, kAttnQRank, g_.rms_eps, S, st);
            mmq::quantize(qr_, nullptr, xqr_[par], qb->type, kAttnQRank, kAttnQRank, S, st);
            // window, compressor, indexer
            if (!sub(il, pos0, s0, S, xs, st, err, /*attend=*/false)) return 0;
            int64_t lo = 0, hi = 0;
            if (ratio) {
                lo = h.comp_hi[(size_t) ks];
                hi = std::max<int64_t>(lo, (pos0 + s0 + S) / ratio);
            }
            h.send(par, st, S, xqr_[par], stage_, send_ids ? ids_ + (size_t) s0 * kTopK : nullptr,
                   ratio ? (*c_.comp_kv)[(size_t) ks] : nullptr, lo, hi, rb);
            if (!h.compute(par, il, S, s0, ratio, ks, c_.rope[kind], ob->type, send_ids, lo, hi, rb)) {
                (void) hipSetDevice(home);
                err = "deepseek41: the head split's second card failed";
                return 0;
            }
            if (ratio) h.comp_hi[(size_t) ks] = hi;
            const size_t half = Helper::half_bytes(S);
            h.receive(par, (uint8_t*) xqo_[par] + half, S);
            (void) hipSetDevice(home);
            // heads 0..31 here
            gemm(qb, (int) Helper::kQbRows, kAttnQRank, xqr_[par], S, q_, st);
            rope_rows(q_, S * Helper::kHalf, kAttnHeadDim, Helper::kHalf, d_pos_ + s0, c_.rope[kind], false, st);
            MqaArgs a;
            a.n_tokens = S;
            a.q = q_;
            a.win = stage_;
            a.win_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            a.win_cap = kStageSlots;
            a.win_start = d_start_ + s0;
            a.win_n = d_n_ + s0;
            if (ratio) {
                a.comp = (*c_.comp_kv)[(size_t) ks];
                a.comp_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                a.sel = ids_ + (size_t) s0 * kTopK;
                a.n_sel = kTopK;
                a.comp_limit = d_lim_[ratio == 2 ? 1 : 0] + s0;
            }
            a.sinks = (const float*) sk->ptr;
            a.pos = d_pos_ + s0;
            a.rope = c_.rope[kind];
            a.out = attn_;
            a.head0 = 0;
            a.heads = Helper::kHalf;
            if (!sparse_mqa_g906(a, st)) {
                err = "deepseek41: the head split needs the gfx906 attention kernel";
                return 0;
            }
            mmq::quantize(attn_, half_ids_, xq_, oa->type, kAttnGroupIn, kAttnGroupIn, (int64_t) Helper::kHalfGroups * S, st);
            mmq::Product p;
            p.w = oa->ptr;
            p.type = oa->type;
            p.w_rows = kAttnOutRank;
            p.w_cols = kAttnGroupIn;
            p.expert_bytes = mmq::matrix_bytes(oa->type, kAttnOutRank, kAttnGroupIn);
            p.n = Helper::kHalfGroups;
            p.xq = xq_;
            p.bounds = half_bounds_;
            p.ids = half_ids_;
            p.total_rows = (int64_t) Helper::kHalfGroups * S;
            p.max_rows = S;
            p.dst = oa_ + (size_t) par * kSub * Helper::kHalfIn;
            p.ld_dst = kAttnOutRank;
            p.w_static = true;
            ctx_.run(p, st);
            if (pend_par >= 0) split_out(pend_par, pend_s0, pend_S, ob, out, st);
            pend_par = par;
            pend_s0 = s0;
            pend_S = S;
        }
        if (pend_par >= 0) split_out(pend_par, pend_s0, pend_S, ob, out, st);
        h.layer_end(il);
        (void) hipSetDevice(home);
        if (h.first_err != hipSuccess) {
            err = std::string("deepseek41: head split: ") + hipGetErrorString(h.first_err);
            return 0;
        }
        return 1;
    }

    // attn_output_b of a sub-chunk: this card's half quantized beside the other card's, then the product
    void split_out(int par, int s0, int S, const DevTensor* ob, float* out, hipStream_t st) {
        namespace mmq = basalt::prefill::mmq;
        select_fixed(S, st);
        helper_->wait(par, st);
        mmq::quantize(oa_ + (size_t) par * kSub * Helper::kHalfIn, nullptr, xqo_[par], ob->type, Helper::kHalfIn,
                      Helper::kHalfIn, S, st);
        gemm(ob, kAttnEmbd, kAttnGroups * kAttnOutRank, xqo_[par], S, out + (size_t) s0 * kAttnEmbd, st);
        helper_->done(par, st);
    }
};

}  // namespace

uint64_t attn_batch_fixed_bytes(CacheFormat format) {
    const Sizes z = sizes(format);
    return z.xq + z.kvraw + z.qr + z.q + z.attn + z.oa + z.ident + z.stage + z.mws + z.cws + z.iws + 2 * z.fixed;
}

uint64_t attn_batch_token_bytes() { return kTokenBytes; }

std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int max_positions,
                                           std::string& err) {
    auto p = std::make_unique<Impl>(model, caches, max_tokens, max_positions);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
