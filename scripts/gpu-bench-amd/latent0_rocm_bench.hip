// Latent0 Phase 14 — Native AMD ROCm/HIP Cryptographic & AI Benchmark Harness
// Compiles cleanly with: hipcc -O3 -std=c++17 latent0_rocm_bench.hip -o latent0_rocm_bench
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

static constexpr uint32_t NTT_Q = 1073707009u;
static constexpr uint32_t NTT_G = 5u;

#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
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

static uint64_t mod_pow_host(uint64_t b, uint64_t e, uint64_t m) {
    uint64_t r = 1; b %= m;
    while (e) { if (e & 1) r = (r * b) % m; b = (b * b) % m; e >>= 1; }
    return r;
}

static float time_ms(hipEvent_t a, hipEvent_t b) {
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    return ms;
}

int main() {
    int count = 0;
    HIP_CHECK(hipGetDeviceCount(&count));
    if (count == 0) { fprintf(stderr, "No AMD ROCm/HIP device detected.\n"); return 1; }
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));

    // Golden vector verification matching NVIDIA CUDA, Apple Metal, Vulkan, and CPU
    constexpr int G = 64;
    std::vector<uint64_t> ga(G), gb(G), gc_cpu(G), gc_gpu(G);
    for (int i = 0; i < G; ++i) {
        ga[i] = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 17ULL;
        gb[i] = static_cast<uint64_t>(i) * 0xBF58476D1CE4E5B9ULL + 31ULL;
        gc_cpu[i] = ga[i] * gb[i];
    }
    uint64_t *d_a, *d_b, *d_z, *d_zero;
    HIP_CHECK(hipMalloc(&d_a, G * 8)); HIP_CHECK(hipMalloc(&d_b, G * 8));
    HIP_CHECK(hipMalloc(&d_z, G * 8)); HIP_CHECK(hipMalloc(&d_zero, G * 8));
    HIP_CHECK(hipMemcpy(d_a, ga.data(), G * 8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_b, gb.data(), G * 8, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_zero, 0, G * 8));
    hipLaunchKernelGGL(k_beaver_mul_z64, dim3(1), dim3(64), 0, 0, d_a, d_b, d_zero, d_zero, d_zero, d_z, G, 1u);
    HIP_CHECK(hipMemcpy(gc_gpu.data(), d_z, G * 8, hipMemcpyDeviceToHost));
    bool golden_ok = (gc_cpu == gc_gpu);
    hipFree(d_a); hipFree(d_b); hipFree(d_z); hipFree(d_zero);

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0)); HIP_CHECK(hipEventCreate(&ev1));

    constexpr int DIM = 3584;
    int8_t* d_w; uint64_t *d_x, *d_y, *d_e, *d_ba, *d_bb, *d_bc;
    HIP_CHECK(hipMalloc(&d_w, static_cast<size_t>(DIM) * DIM));
    HIP_CHECK(hipMalloc(&d_x, DIM * 8)); HIP_CHECK(hipMalloc(&d_y, DIM * 8));
    HIP_CHECK(hipMalloc(&d_e, DIM * 8)); HIP_CHECK(hipMalloc(&d_ba, DIM * 8));
    HIP_CHECK(hipMalloc(&d_bb, DIM * 8)); HIP_CHECK(hipMalloc(&d_bc, DIM * 8));
    HIP_CHECK(hipMemset(d_w, 3, static_cast<size_t>(DIM) * DIM));
    HIP_CHECK(hipMemset(d_x, 7, DIM * 8));

    hipLaunchKernelGGL(k_q8_z64_matmul, dim3((DIM + 255) / 256), dim3(256), 0, 0, d_w, d_x, d_y, DIM, DIM);
    HIP_CHECK(hipEventRecord(ev0));
    for (int it = 0; it < 20; ++it)
        hipLaunchKernelGGL(k_q8_z64_matmul, dim3((DIM + 255) / 256), dim3(256), 0, 0, d_w, d_x, d_y, DIM, DIM);
    HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1));
    float matmul_3584_ms = time_ms(ev0, ev1) / 20.0f;

    HIP_CHECK(hipEventRecord(ev0));
    for (int l = 0; l < 8; ++l) {
        hipLaunchKernelGGL(k_q8_z64_matmul, dim3((DIM + 255) / 256), dim3(256), 0, 0, d_w, d_x, d_y, DIM, DIM);
        hipLaunchKernelGGL(k_beaver_mul_z64, dim3((DIM + 255) / 256), dim3(256), 0, 0, d_y, d_e, d_ba, d_bb, d_bc, d_x, DIM, 1u);
    }
    HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1));
    float resident_8l_ms = time_ms(ev0, ev1);

    constexpr int NTT_N = 8192;
    uint32_t *d_poly, *d_tw;
    HIP_CHECK(hipMalloc(&d_poly, NTT_N * 4)); HIP_CHECK(hipMalloc(&d_tw, NTT_N * 4));
    std::vector<uint32_t> tw_host(NTT_N, 1u);
    uint64_t psi = mod_pow_host(NTT_G, (NTT_Q - 1) / (2 * NTT_N), NTT_Q);
    uint64_t omega = (psi * psi) % NTT_Q;
    for (int i = 1; i < NTT_N; ++i) tw_host[i] = static_cast<uint32_t>((tw_host[i - 1] * omega) % NTT_Q);
    HIP_CHECK(hipMemcpy(d_tw, tw_host.data(), NTT_N * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipEventRecord(ev0));
    for (int it = 0; it < 50; ++it) {
        for (int half = 1; half < NTT_N; half <<= 1) {
            hipLaunchKernelGGL(k_ntt_butterfly, dim3((NTT_N / 2 + 255) / 256), dim3(256), 0, 0, d_poly, d_tw, NTT_N, half);
        }
    }
    HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1));
    float ntt_8192_ms = time_ms(ev0, ev1) / 50.0f;

    uint32_t* d_prep; HIP_CHECK(hipMalloc(&d_prep, 65536 * 6 * 4));
    HIP_CHECK(hipEventRecord(ev0));
    for (int it = 0; it < 50; ++it)
        hipLaunchKernelGGL(k_prep_beaver32, dim3(65536 / 256), dim3(256), 0, 0, d_prep, 65536, 0xCAFEBABEu);
    HIP_CHECK(hipEventRecord(ev1)); HIP_CHECK(hipEventSynchronize(ev1));
    float prep_64k_ms = time_ms(ev0, ev1) / 50.0f;

    FILE* fp = fopen("amd_rocm_bench_result.json", "w");
    fprintf(fp, "{\n");
    fprintf(fp, "  \"backend\": \"amd_rocm_hip\",\n");
    fprintf(fp, "  \"device_name\": \"%s\",\n", prop.name);
    fprintf(fp, "  \"gcn_arch_name\": \"%s\",\n", prop.gcnArchName);
    fprintf(fp, "  \"vram_total_mb\": %llu,\n", static_cast<unsigned long long>(prop.totalGlobalMem >> 20));
    fprintf(fp, "  \"cu_count\": %d,\n", prop.multiProcessorCount);
    fprintf(fp, "  \"warp_size\": %d,\n", prop.warpSize);
    fprintf(fp, "  \"golden_vector_match\": %s,\n", golden_ok ? "true" : "false");
    fprintf(fp, "  \"q8_z64_matmul_3584x3584_ms\": %.4f,\n", matmul_3584_ms);
    fprintf(fp, "  \"gpu_resident_8layer_ms\": %.4f,\n", resident_8l_ms);
    fprintf(fp, "  \"ntt_n8192_ms\": %.4f,\n", ntt_8192_ms);
    fprintf(fp, "  \"preprocessing_64k_triples_ms\": %.4f\n", prep_64k_ms);
    fprintf(fp, "}\n");
    fclose(fp);

    printf("Wrote amd_rocm_bench_result.json (device=%s, arch=%s, golden_match=%s, matmul3584=%.3f ms, ntt8192=%.3f ms)\n",
           prop.name, prop.gcnArchName, golden_ok ? "true" : "false", matmul_3584_ms, ntt_8192_ms);
    return golden_ok ? 0 : 2;
}
