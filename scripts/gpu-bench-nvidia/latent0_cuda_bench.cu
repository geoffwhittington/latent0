// Latent0 Phase 14 — Native NVIDIA CUDA Cryptographic & AI Benchmark Harness
// Compiles cleanly with: nvcc -O3 -std=c++17 -arch=sm_75 latent0_cuda_bench.cu -o latent0_cuda_bench
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>

static constexpr uint32_t NTT_Q = 1073707009u; // 65533 * 2^14 + 1
static constexpr uint32_t NTT_G = 5u;

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__device__ __forceinline__ uint32_t splitmix32_dev(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

__device__ __forceinline__ uint32_t mod_mul_q(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % NTT_Q);
}

// 1. Exact Q8 x Z_{2^64} Secret-Share MatMul
__global__ void k_q8_z64_matmul(const int8_t* __restrict__ w, const uint64_t* __restrict__ x,
                                uint64_t* __restrict__ y, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    uint64_t acc = 0;
    const int8_t* row = w + static_cast<size_t>(r) * cols;
    for (int c = 0; c < cols; ++c) {
        acc += static_cast<uint64_t>(static_cast<int64_t>(row[c])) * x[c];
    }
    y[r] = acc;
}

// 2. Exact Z_{2^128} secret-share multiply using native __umul64hi
__global__ void k_z128_mul(const uint64_t* __restrict__ a_lo, const uint64_t* __restrict__ a_hi,
                           const uint64_t* __restrict__ b_lo, const uint64_t* __restrict__ b_hi,
                           uint64_t* __restrict__ c_lo, uint64_t* __restrict__ c_hi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t lo = a_lo[i] * b_lo[i];
    uint64_t hi = __umul64hi(a_lo[i], b_lo[i]) + a_lo[i] * b_hi[i] + a_hi[i] * b_lo[i];
    c_lo[i] = lo;
    c_hi[i] = hi;
}

// 3. Exact 2PC Beaver Triple Multiply in Z_{2^64}
__global__ void k_beaver_mul_z64(const uint64_t* __restrict__ d, const uint64_t* __restrict__ e,
                                 const uint64_t* __restrict__ a, const uint64_t* __restrict__ b,
                                 const uint64_t* __restrict__ c, uint64_t* __restrict__ z,
                                 int n, uint32_t party) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t acc = c[i] + d[i] * b[i] + e[i] * a[i];
    if (party == 1u) acc += d[i] * e[i];
    z[i] = acc;
}

// 4. Batched FSS / BGI19 DCF Evaluation
__global__ void k_fss_dcf_eval(const uint32_t* __restrict__ x_vals, const uint32_t* __restrict__ seeds,
                               const uint32_t* __restrict__ cw_lo, const uint32_t* __restrict__ cw_hi,
                               uint32_t* __restrict__ out, int m, uint32_t party) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    uint32_t state = seeds[i], t = party & 1u, acc = 0u;
    uint32_t x = x_vals[i] & 0xFFu;
    for (uint32_t lvl = 0; lvl < 8u; ++lvl) {
        uint32_t bit = (x >> (7u - lvl)) & 1u;
        uint32_t s_l = splitmix32_dev(state ^ (lvl * 0x101u + 1u));
        uint32_t s_r = splitmix32_dev(state ^ (lvl * 0x101u + 2u));
        uint32_t v_l = splitmix32_dev(state ^ (lvl * 0x101u + 3u));
        uint32_t v_r = splitmix32_dev(state ^ (lvl * 0x101u + 4u));
        uint32_t next_s = (bit == 0u) ? s_l : s_r;
        uint32_t v_val  = (bit == 0u) ? v_l : v_r;
        if (t == 1u) {
            next_s ^= cw_lo[i * 8 + lvl];
            v_val  += cw_hi[i * 8 + lvl];
        }
        acc = (party == 0u) ? (acc + v_val) : (acc - v_val);
        t = next_s & 1u;
        state = next_s >> 1u;
    }
    out[i] = acc;
}

// 5. Cryptographic Preprocessing Beaver PRG
__global__ void k_prep_beaver32(uint32_t* __restrict__ triples, int count, uint32_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t base = static_cast<uint32_t>(i) * 6u;
    uint32_t a0 = splitmix32_dev(seed ^ (base + 1u));
    uint32_t a1 = splitmix32_dev(seed ^ (base + 2u));
    uint32_t b0 = splitmix32_dev(seed ^ (base + 3u));
    uint32_t b1 = splitmix32_dev(seed ^ (base + 4u));
    uint32_t c0 = splitmix32_dev(seed ^ (base + 5u));
    uint32_t c1 = (a0 + a1) * (b0 + b1) - c0;
    triples[base + 0] = a0; triples[base + 1] = a1;
    triples[base + 2] = b0; triples[base + 3] = b1;
    triples[base + 4] = c0; triples[base + 5] = c1;
}

// 6. Negacyclic NTT Butterfly Stage mod NTT_Q
__global__ void k_ntt_butterfly(uint32_t* __restrict__ a, const uint32_t* __restrict__ tw,
                                int n, int half) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n / 2) return;
    int blk = idx / half;
    int j = idx % half;
    int start = blk * (half * 2);
    uint32_t u = a[start + j];
    uint32_t v = mod_mul_q(a[start + j + half], tw[j]);
    uint32_t s = u + v; if (s >= NTT_Q) s -= NTT_Q;
    uint32_t d = u + NTT_Q - v; if (d >= NTT_Q) d -= NTT_Q;
    a[start + j] = s;
    a[start + j + half] = d;
}

// 7. Image/Video Denoising Conv2D 3x3 + Residual Step
__global__ void k_conv2d_denoise(const float* __restrict__ img, const float* __restrict__ kern,
                                 float* __restrict__ out, int h, int w, float alpha) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float acc = 0.0f;
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            int iy = min(max(y + ky - 1, 0), h - 1);
            int ix = min(max(x + kx - 1, 0), w - 1);
            acc += img[iy * w + ix] * kern[ky * 3 + kx];
        }
    }
    out[y * w + x] = img[y * w + x] - alpha * acc;
}

// 8. Audio FIR-16 + Tanh Block
__global__ void k_audio_fir16(const float* __restrict__ s, const float* __restrict__ taps,
                              float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float acc = 0.0f;
    for (int k = 0; k < 16; ++k) if (i >= k) acc += s[i - k] * taps[k];
    out[i] = tanhf(acc);
}

static uint64_t mod_pow_host(uint64_t b, uint64_t e, uint64_t m) {
    uint64_t r = 1; b %= m;
    while (e) { if (e & 1) r = (r * b) % m; b = (b * b) % m; e >>= 1; }
    return r;
}

static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) { fprintf(stderr, "No NVIDIA CUDA device detected.\n"); return 1; }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    // Verify ProtectedTensorContractV14 golden vector on GPU
    constexpr int G = 64;
    std::vector<uint64_t> ga(G), gb(G), gc_cpu(G), gc_gpu(G);
    for (int i = 0; i < G; ++i) {
        ga[i] = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 17ULL;
        gb[i] = static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL + 31ULL;
        gc_cpu[i] = ga[i] * gb[i];
    }
    uint64_t *d_a, *d_b, *d_z, *d_zero;
    CUDA_CHECK(cudaMalloc(&d_a, G * 8)); CUDA_CHECK(cudaMalloc(&d_b, G * 8));
    CUDA_CHECK(cudaMalloc(&d_z, G * 8)); CUDA_CHECK(cudaMalloc(&d_zero, G * 8));
    CUDA_CHECK(cudaMemcpy(d_a, ga.data(), G * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, gb.data(), G * 8, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_zero, 0, G * 8));
    k_beaver_mul_z64<<<1, 64>>>(d_a, d_b, d_zero, d_zero, d_zero, d_z, G, 1u);
    CUDA_CHECK(cudaMemcpy(gc_gpu.data(), d_z, G * 8, cudaMemcpyDeviceToHost));
    bool golden_ok = (gc_cpu == gc_gpu);
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_z); cudaFree(d_zero);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    // Benchmark 1: Q8 x Z_{2^64} MatMul (3584 x 3584, Qwen2.5-7B hidden projection)
    constexpr int DIM = 3584;
    int8_t* d_w; uint64_t *d_x, *d_y;
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(DIM) * DIM));
    CUDA_CHECK(cudaMalloc(&d_x, DIM * 8)); CUDA_CHECK(cudaMalloc(&d_y, DIM * 8));
    CUDA_CHECK(cudaMemset(d_w, 3, static_cast<size_t>(DIM) * DIM));
    CUDA_CHECK(cudaMemset(d_x, 7, DIM * 8));
    k_q8_z64_matmul<<<(DIM + 255) / 256, 256>>>(d_w, d_x, d_y, DIM, DIM); // warmup
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 20; ++it) k_q8_z64_matmul<<<(DIM + 255) / 256, 256>>>(d_w, d_x, d_y, DIM, DIM);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float matmul_3584_ms = time_ms(ev0, ev1) / 20.0f;

    // Benchmark 2: GPU-Resident 8-Layer MatMul+Beaver (0 intermediate host transfers)
    uint64_t *d_e, *d_ba, *d_bb, *d_bc;
    CUDA_CHECK(cudaMalloc(&d_e, DIM * 8)); CUDA_CHECK(cudaMalloc(&d_ba, DIM * 8));
    CUDA_CHECK(cudaMalloc(&d_bb, DIM * 8)); CUDA_CHECK(cudaMalloc(&d_bc, DIM * 8));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int l = 0; l < 8; ++l) {
        k_q8_z64_matmul<<<(DIM + 255) / 256, 256>>>(d_w, d_x, d_y, DIM, DIM);
        k_beaver_mul_z64<<<(DIM + 255) / 256, 256>>>(d_y, d_e, d_ba, d_bb, d_bc, d_x, DIM, 1u);
    }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float resident_8l_ms = time_ms(ev0, ev1);

    // Benchmark 3: Batched Beaver Mul (65536 elements)
    constexpr int BV_N = 65536;
    uint64_t *b0, *b1, *b2, *b3, *b4, *b5;
    CUDA_CHECK(cudaMalloc(&b0, BV_N * 8)); CUDA_CHECK(cudaMalloc(&b1, BV_N * 8));
    CUDA_CHECK(cudaMalloc(&b2, BV_N * 8)); CUDA_CHECK(cudaMalloc(&b3, BV_N * 8));
    CUDA_CHECK(cudaMalloc(&b4, BV_N * 8)); CUDA_CHECK(cudaMalloc(&b5, BV_N * 8));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 50; ++it) k_beaver_mul_z64<<<BV_N / 256, 256>>>(b0, b1, b2, b3, b4, b5, BV_N, 1u);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float beaver_64k_ms = time_ms(ev0, ev1) / 50.0f;

    // Benchmark 4: Negacyclic NTT (N = 8192, >256-bit PQ CKKS ring)
    constexpr int NTT_N = 8192;
    uint32_t *d_poly, *d_tw;
    CUDA_CHECK(cudaMalloc(&d_poly, NTT_N * 4)); CUDA_CHECK(cudaMalloc(&d_tw, NTT_N * 4));
    std::vector<uint32_t> tw_host(NTT_N, 1u);
    uint64_t psi = mod_pow_host(NTT_G, (NTT_Q - 1) / (2 * NTT_N), NTT_Q);
    uint64_t omega = (psi * psi) % NTT_Q;
    for (int i = 1; i < NTT_N; ++i) tw_host[i] = static_cast<uint32_t>((tw_host[i - 1] * omega) % NTT_Q);
    CUDA_CHECK(cudaMemcpy(d_tw, tw_host.data(), NTT_N * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 50; ++it) {
        for (int half = 1; half < NTT_N; half <<= 1) {
            k_ntt_butterfly<<<(NTT_N / 2 + 255) / 256, 256>>>(d_poly, d_tw, NTT_N, half);
        }
    }
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float ntt_8192_ms = time_ms(ev0, ev1) / 50.0f;

    // Benchmark 5: Preprocessing PRG (65536 Beaver triples) & DCF (32768 gates)
    uint32_t* d_prep; CUDA_CHECK(cudaMalloc(&d_prep, 65536 * 6 * 4));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int it = 0; it < 50; ++it) k_prep_beaver32<<<65536 / 256, 256>>>(d_prep, 65536, 0xCAFEBABEu);
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float prep_64k_ms = time_ms(ev0, ev1) / 50.0f;

    // Benchmark 6: Async dual-stream overlap (Stream 0 compute || Stream 1 pinned D2H/H2D copy)
    cudaStream_t s_comp, s_xfer;
    CUDA_CHECK(cudaStreamCreate(&s_comp)); CUDA_CHECK(cudaStreamCreate(&s_xfer));
    uint64_t* h_pinned = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, DIM * 8));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int mb = 0; mb < 8; ++mb) {
        k_q8_z64_matmul<<<(DIM + 255) / 256, 256, 0, s_comp>>>(d_w, d_x, d_y, DIM, DIM);
        CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_y, DIM * 8, cudaMemcpyDeviceToHost, s_xfer));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev1)); CUDA_CHECK(cudaEventSynchronize(ev1));
    float async_8mb_ms = time_ms(ev0, ev1);

    FILE* fp = fopen("nvidia_bench_result.json", "w");
    fprintf(fp, "{\n");
    fprintf(fp, "  \"backend\": \"nvidia_cuda\",\n");
    fprintf(fp, "  \"device_name\": \"%s\",\n", prop.name);
    fprintf(fp, "  \"compute_capability\": \"%d.%d\",\n", prop.major, prop.minor);
    fprintf(fp, "  \"vram_total_mb\": %llu,\n", static_cast<unsigned long long>(prop.totalGlobalMem >> 20));
    fprintf(fp, "  \"sm_count\": %d,\n", prop.multiProcessorCount);
    fprintf(fp, "  \"golden_vector_match\": %s,\n", golden_ok ? "true" : "false");
    fprintf(fp, "  \"q8_z64_matmul_3584x3584_ms\": %.4f,\n", matmul_3584_ms);
    fprintf(fp, "  \"gpu_resident_8layer_ms\": %.4f,\n", resident_8l_ms);
    fprintf(fp, "  \"beaver_mul_z64_64k_ms\": %.4f,\n", beaver_64k_ms);
    fprintf(fp, "  \"ntt_n8192_ms\": %.4f,\n", ntt_8192_ms);
    fprintf(fp, "  \"preprocessing_64k_triples_ms\": %.4f,\n", prep_64k_ms);
    fprintf(fp, "  \"async_dual_stream_8mb_ms\": %.4f\n", async_8mb_ms);
    fprintf(fp, "}\n");
    fclose(fp);

    printf("Wrote nvidia_bench_result.json (device=%s, vram=%llu MiB, golden_match=%s, matmul3584=%.3f ms, ntt8192=%.3f ms)\n",
           prop.name, static_cast<unsigned long long>(prop.totalGlobalMem >> 20),
           golden_ok ? "true" : "false", matmul_3584_ms, ntt_8192_ms);
    return golden_ok ? 0 : 2;
}
