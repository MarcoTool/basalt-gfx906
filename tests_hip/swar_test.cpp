// tests_hip/swar_test.cpp - round 11: the SWAR byte-lane ops of hip_compat.h against the per-byte definitions
#include <cstdint>
#include <cstdio>
#include <random>
static unsigned bw(unsigned a, unsigned b, int op) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned x = (a >> (8 * i)) & 0xff, y = (b >> (8 * i)) & 0xff, v;
        v = op == 0 ? x + y : op == 1 ? x - y : op == 2 ? (x == y ? 0xff : 0) : (x != y ? 0xff : 0);
        r |= (v & 0xff) << (8 * i);
    }
    return r;
}
static unsigned ne0(unsigned x) { unsigned t = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u; return (t << 1) - (t >> 7); }
static unsigned sw(unsigned a, unsigned b, int op) {
    switch (op) {
        case 0: return ((a & 0x7f7f7f7fu) + (b & 0x7f7f7f7fu)) ^ ((a ^ b) & 0x80808080u);
        case 1: return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);
        case 2: return ~ne0(a ^ b);
        default: return ne0(a ^ b);
    }
}
int main() {
    std::mt19937 rng(7);
    long bad = 0, n = 0;
    for (int op = 0; op < 4; ++op)
        for (int lane = 0; lane < 4; ++lane)
            for (unsigned x = 0; x < 256; ++x)
                for (unsigned y = 0; y < 256; ++y)
                    for (int rep = 0; rep < 4; ++rep) {
                        unsigned a = rng(), b = rng();
                        a = (a & ~(0xffu << (8 * lane))) | (x << (8 * lane));
                        b = (b & ~(0xffu << (8 * lane))) | (y << (8 * lane));
                        bad += sw(a, b, op) != bw(a, b, op); ++n;
                    }
    for (long i = 0; i < 40000000; ++i) { unsigned a = rng(), b = rng(); int op = i & 3; bad += sw(a, b, op) != bw(a, b, op); ++n; }
    std::printf("swar_test: %ld of %ld differ -> %s\n", bad, n, bad ? "FAIL" : "PASSED");
    return bad != 0;
}
