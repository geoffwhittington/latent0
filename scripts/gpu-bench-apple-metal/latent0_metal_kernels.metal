// Latent0 Phase 14 — Native Apple Metal 3.1 Cryptographic & AI Compute Shaders
#include <metal_stdlib>
using namespace metal;

constant uint32_t NTT_Q = 1073707009u;

inline uint32_t splitmix32_mtl(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

inline uint32_t mod_mul_q(uint32_t a, uint32_t b) {
    return uint32_t((uint64_t(a) * uint64_t(b)) % uint64_t(NTT_Q));
}

struct MatMulParams { uint32_t rows; uint32_t cols; };
struct BeaverParams { uint32_t n; uint32_t party; };
struct PrepParams   { uint32_t count; uint32_t seed; };
struct NttParams    { uint32_t n; uint32_t half_len; };

// 1. Exact Q8 x Z_{2^64} Secret-Share MatMul (native 64-bit integer)
kernel void k_q8_z64_matmul(
    device const int8_t*   w [[buffer(0)]],
    device const uint64_t* x [[buffer(1)]],
    device uint64_t*       y [[buffer(2)]],
    constant MatMulParams& p [[buffer(3)]],
    uint r [[thread_position_in_grid]])
{
    if (r >= p.rows) return;
    uint64_t acc = 0;
    uint64_t base = uint64_t(r) * uint64_t(p.cols);
    for (uint32_t c = 0; c < p.cols; ++c) {
        acc += uint64_t(int64_t(w[base + c])) * x[c];
    }
    y[r] = acc;
}

// 2. Exact 2PC Beaver Triple Multiply in Z_{2^64}
kernel void k_beaver_mul_z64(
    device const uint64_t* d [[buffer(0)]],
    device const uint64_t* e [[buffer(1)]],
    device const uint64_t* a [[buffer(2)]],
    device const uint64_t* b [[buffer(3)]],
    device const uint64_t* c [[buffer(4)]],
    device uint64_t*       z [[buffer(5)]],
    constant BeaverParams& p [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    uint64_t acc = c[i] + d[i] * b[i] + e[i] * a[i];
    if (p.party == 1u) acc += d[i] * e[i];
    z[i] = acc;
}

// 3. Exact Z_{2^128} multiply via Metal native mulhi
kernel void k_z128_mul(
    device const uint64_t* a_lo [[buffer(0)]],
    device const uint64_t* a_hi [[buffer(1)]],
    device const uint64_t* b_lo [[buffer(2)]],
    device const uint64_t* b_hi [[buffer(3)]],
    device uint64_t*       c_lo [[buffer(4)]],
    device uint64_t*       c_hi [[buffer(5)]],
    constant BeaverParams& p    [[buffer(6)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    c_lo[i] = a_lo[i] * b_lo[i];
    c_hi[i] = mulhi(a_lo[i], b_lo[i]) + a_lo[i] * b_hi[i] + a_hi[i] * b_lo[i];
}

// 4. Cryptographic Preprocessing Beaver PRG
kernel void k_prep_beaver32(
    device uint32_t*     triples [[buffer(0)]],
    constant PrepParams& p       [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.count) return;
    uint32_t base = i * 6u;
    uint32_t a0 = splitmix32_mtl(p.seed ^ (base + 1u));
    uint32_t a1 = splitmix32_mtl(p.seed ^ (base + 2u));
    uint32_t b0 = splitmix32_mtl(p.seed ^ (base + 3u));
    uint32_t b1 = splitmix32_mtl(p.seed ^ (base + 4u));
    uint32_t c0 = splitmix32_mtl(p.seed ^ (base + 5u));
    uint32_t c1 = (a0 + a1) * (b0 + b1) - c0;
    triples[base + 0] = a0; triples[base + 1] = a1;
    triples[base + 2] = b0; triples[base + 3] = b1;
    triples[base + 4] = c0; triples[base + 5] = c1;
}

// 5. Negacyclic NTT Butterfly Stage mod NTT_Q
kernel void k_ntt_butterfly(
    device uint32_t*       a  [[buffer(0)]],
    device const uint32_t* tw [[buffer(1)]],
    constant NttParams&    p  [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.n / 2u) return;
    uint32_t blk = idx / p.half_len;
    uint32_t j = idx % p.half_len;
    uint32_t start = blk * (p.half_len * 2u);
    uint32_t u = a[start + j];
    uint32_t v = mod_mul_q(a[start + j + p.half_len], tw[j]);
    uint32_t s = u + v; if (s >= NTT_Q) s -= NTT_Q;
    uint32_t d = u + NTT_Q - v; if (d >= NTT_Q) d -= NTT_Q;
    a[start + j] = s;
    a[start + j + p.half_len] = d;
}
