#!/usr/bin/env swift
// Latent0 Phase 14 — Standalone Apple Silicon Metal Benchmark Runner (Zero external deps!)
import Foundation
import Metal

guard let device = MTLCreateSystemDefaultDevice(),
      let queue = device.makeCommandQueue() else {
    fputs("No Apple Metal device found.\n", stderr)
    exit(1)
}

let src = try String(contentsOfFile: "latent0_metal_kernels.metal", encoding: .utf8)
let lib = try device.makeLibrary(source: src, options: nil)

func makePipe(_ name: String) -> MTLComputePipelineState {
    let fn = lib.makeFunction(name: name)!
    return try! device.makeComputePipelineState(function: fn)
}

let pMatmul = makePipe("k_q8_z64_matmul")
let pBeaver = makePipe("k_beaver_mul_z64")
let pPrep   = makePipe("k_prep_beaver32")
let pNtt    = makePipe("k_ntt_butterfly")

struct MatMulParams { var rows: UInt32; var cols: UInt32 }
struct BeaverParams { var n: UInt32; var party: UInt32 }
struct PrepParams   { var count: UInt32; var seed: UInt32 }
struct NttParams    { var n: UInt32; var half_len: UInt32 }

// 1. Verify ProtectedTensorContractV14 golden vector in Unified Memory (zero-copy!)
let G = 64
let bA = device.makeBuffer(length: G * 8, options: .storageModeShared)!
let bB = device.makeBuffer(length: G * 8, options: .storageModeShared)!
let bZ = device.makeBuffer(length: G * 8, options: .storageModeShared)!
let bZero = device.makeBuffer(length: G * 8, options: .storageModeShared)!
let pA = bA.contents().bindMemory(to: UInt64.self, capacity: G)
let pB = bB.contents().bindMemory(to: UInt64.self, capacity: G)
let pZ = bZ.contents().bindMemory(to: UInt64.self, capacity: G)
var expected = [UInt64](repeating: 0, count: G)
for i in 0..<G {
    pA[i] = UInt64(i) &* 0x9E3779B97F4A7C15 &+ 17
    pB[i] = UInt64(i) &* 0xBF58476D1CE4E5B9 &+ 31
    expected[i] = pA[i] &* pB[i]
}
do {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pBeaver)
    enc.setBuffer(bA, offset: 0, index: 0)
    enc.setBuffer(bB, offset: 0, index: 1)
    enc.setBuffer(bZero, offset: 0, index: 2)
    enc.setBuffer(bZero, offset: 0, index: 3)
    enc.setBuffer(bZero, offset: 0, index: 4)
    enc.setBuffer(bZ, offset: 0, index: 5)
    var bp = BeaverParams(n: UInt32(G), party: 1)
    enc.setBytes(&bp, length: MemoryLayout<BeaverParams>.size, index: 6)
    enc.dispatchThreads(MTLSize(width: G, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
}
var goldenMatch = true
for i in 0..<G { if pZ[i] != expected[i] { goldenMatch = false } }

// 2. Benchmark Q8 x Z_{2^64} MatMul (3584 x 3584) + GPU-Resident 8-Layer Pipeline
let DIM = 3584
let bW = device.makeBuffer(length: DIM * DIM, options: .storageModeShared)!
let bX = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
let bY = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
let bE = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
let bBa = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
let bBb = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
let bBc = device.makeBuffer(length: DIM * 8, options: .storageModeShared)!
memset(bW.contents(), 3, DIM * DIM)
memset(bX.contents(), 7, DIM * 8)

func benchMs(_ iters: Int, _ body: (MTLComputeCommandEncoder) -> Void) -> Double {
    let t0 = CFAbsoluteTimeGetCurrent()
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    for _ in 0..<iters { body(enc) }
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 / Double(iters)
}

var mp = MatMulParams(rows: UInt32(DIM), cols: UInt32(DIM))
var bpDim = BeaverParams(n: UInt32(DIM), party: 1)
let matmulMs = benchMs(20) { enc in
    enc.setComputePipelineState(pMatmul)
    enc.setBuffer(bW, offset: 0, index: 0)
    enc.setBuffer(bX, offset: 0, index: 1)
    enc.setBuffer(bY, offset: 0, index: 2)
    enc.setBytes(&mp, length: MemoryLayout<MatMulParams>.size, index: 3)
    enc.dispatchThreads(MTLSize(width: DIM, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}

let resident8LMs = benchMs(1) { enc in
    for _ in 0..<8 {
        enc.setComputePipelineState(pMatmul)
        enc.setBuffer(bW, offset: 0, index: 0)
        enc.setBuffer(bX, offset: 0, index: 1)
        enc.setBuffer(bY, offset: 0, index: 2)
        enc.setBytes(&mp, length: MemoryLayout<MatMulParams>.size, index: 3)
        enc.dispatchThreads(MTLSize(width: DIM, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.setComputePipelineState(pBeaver)
        enc.setBuffer(bY, offset: 0, index: 0)
        enc.setBuffer(bE, offset: 0, index: 1)
        enc.setBuffer(bBa, offset: 0, index: 2)
        enc.setBuffer(bBb, offset: 0, index: 3)
        enc.setBuffer(bBc, offset: 0, index: 4)
        enc.setBuffer(bX, offset: 0, index: 5)
        enc.setBytes(&bpDim, length: MemoryLayout<BeaverParams>.size, index: 6)
        enc.dispatchThreads(MTLSize(width: DIM, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }
}

// 3. Benchmark Negacyclic NTT (N = 8192)
let NTT_N = 8192
let bPoly = device.makeBuffer(length: NTT_N * 4, options: .storageModeShared)!
let bTw   = device.makeBuffer(length: NTT_N * 4, options: .storageModeShared)!
let nttMs = benchMs(50) { enc in
    enc.setComputePipelineState(pNtt)
    var half = 1
    while half < NTT_N {
        var np = NttParams(n: UInt32(NTT_N), half_len: UInt32(half))
        enc.setBuffer(bPoly, offset: 0, index: 0)
        enc.setBuffer(bTw, offset: 0, index: 1)
        enc.setBytes(&np, length: MemoryLayout<NttParams>.size, index: 2)
        enc.dispatchThreads(MTLSize(width: NTT_N / 2, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        half <<= 1
    }
}

// 4. Preprocessing PRG (65536 triples)
let bPrep = device.makeBuffer(length: 65536 * 6 * 4, options: .storageModeShared)!
var pp = PrepParams(count: 65536, seed: 0xCAFEBABE)
let prepMs = benchMs(50) { enc in
    enc.setComputePipelineState(pPrep)
    enc.setBuffer(bPrep, offset: 0, index: 0)
    enc.setBytes(&pp, length: MemoryLayout<PrepParams>.size, index: 1)
    enc.dispatchThreads(MTLSize(width: 65536, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}

let recMaxMb = device.recommendedMaxWorkingSetSize >> 20
let json = """
{
  "backend": "apple_metal",
  "device_name": "\(device.name)",
  "has_unified_memory": \(device.hasUnifiedMemory ? "true" : "false"),
  "recommended_max_working_set_mb": \(recMaxMb),
  "golden_vector_match": \(goldenMatch ? "true" : "false"),
  "q8_z64_matmul_3584x3584_ms": \(String(format: "%.4f", matmulMs)),
  "gpu_resident_8layer_ms": \(String(format: "%.4f", resident8LMs)),
  "ntt_n8192_ms": \(String(format: "%.4f", nttMs)),
  "preprocessing_64k_triples_ms": \(String(format: "%.4f", prepMs))
}
"""
try json.write(toFile: "apple_metal_bench_result.json", atomically: true, encoding: .utf8)
print(json)
exit(goldenMatch ? 0 : 2)
