//! §7 A1 & §19: Multi-domain calibration dataset and strictly disjoint held-out evaluation suite.
//!
//! Calibration domains (never used for evaluation):
//!   1. General English expository prose
//!   2. Programming (Rust & Python)
//!   3. Mathematics & algorithms
//!   4. Structured JSON & API schemas
//!   5. Step-by-step instructions
//!   6. Multi-turn conversation
//!   7. Long-context technical reasoning
//!   8. Multilingual (French, Spanish, German, Finnish)
//!
//! Held-out evaluation suite (strictly disjoint from calibration):
//!   - 4 diverse held-out perplexity passages (science, systems/code, math/logic, history)
//!   - Logit KL divergence D_KL(P_fp32 || P_cand), Top-1 & Top-5 token agreement
//!   - 5 structured capability probes (factual, arithmetic, JSON validity, code completion, instruction)

use serde::Serialize;

/// Diverse multi-domain calibration texts (~1,400 tokens total; strictly separate from held-out eval).
pub fn calibration_texts() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "english_prose",
            "In modern computer architecture, the gap between processor clock speed and main memory latency defines the primary bottleneck for data-intensive workloads. Multi-level cache hierarchies mitigate this latency by exploiting spatial and temporal locality, keeping frequently accessed instructions and working sets close to the arithmetic logic units. When an algorithm streams linearly through large arrays that exceed the last-level cache, effective performance becomes bounded by DRAM bandwidth rather than floating-point throughput.",
        ),
        (
            "programming_rust_python",
            "```rust\npub fn binary_search<T: Ord>(slice: &[T], target: &T) -> Option<usize> {\n    let (mut lo, mut hi) = (0usize, slice.len());\n    while lo < hi {\n        let mid = lo + (hi - lo) / 2;\n        match slice[mid].cmp(target) {\n            std::cmp::Ordering::Equal => return Some(mid),\n            std::cmp::Ordering::Less => lo = mid + 1,\n            std::cmp::Ordering::Greater => hi = mid,\n        }\n    }\n    None\n}\n```\n```python\ndef merge_intervals(intervals):\n    intervals.sort(key=lambda x: x[0])\n    merged = []\n    for start, end in intervals:\n        if not merged or merged[-1][1] < start:\n            merged.append([start, end])\n        else:\n            merged[-1][1] = max(merged[-1][1], end)\n    return merged\n```",
        ),
        (
            "mathematics",
            "Theorem (Orthogonal Invariance of Euclidean Norm): Let Q be an n by n real orthogonal matrix satisfying Q^T Q = I_n. For any vector x in R^n, ||Qx||_2^2 = x^T Q^T Q x = x^T x = ||x||_2^2. Consequently, RMSNorm(Qx) = Qx / sqrt((1/n)||Qx||_2^2 + eps) = Q * RMSNorm(x). For example, the normalized Walsh-Hadamard matrix H_n = (1/sqrt(n)) * H_2^{otimes k} is symmetric and orthogonal, and satisfies H_n^2 = I_n. Multiplying a vector of length 1024 by H_1024 requires only 10240 additions and subtractions.",
        ),
        (
            "structured_json",
            "{\"service\":\"latent0-compiler\",\"version\":\"2.0\",\"hardware\":{\"arch\":\"x86_64\",\"isa\":[\"avx2\",\"fma\",\"f16c\"],\"cores\":4,\"l1d_kib\":32,\"l2_kib\":256,\"l3_mib\":8},\"tensors\":[{\"name\":\"L0.q_proj\",\"shape\":[576,576],\"bits\":4.0,\"error_l2\":0.032},{\"name\":\"L15.gate_proj\",\"shape\":[1536,576],\"bits\":3.0,\"error_l2\":0.089}],\"verified\":true}",
        ),
        (
            "instructions",
            "How to debug a memory leak in a Linux service:\n1. Inspect resident set size over time using /proc/<pid>/status (VmRSS and VmHWM).\n2. Capture heap allocation profiles during steady-state traffic rather than startup.\n3. Verify that background worker threads drop temporary scratch buffers after completing each request.\n4. Compare peak allocations under single-threaded and multi-threaded load to detect per-thread arena fragmentation.\n5. Confirm the fix with an automated regression test that asserts bounded RSS across 1000 iterations.",
        ),
        (
            "conversation",
            "<|im_start|>user\nWhy do smaller language models lose more accuracy under 2-bit quantization than 70B models?<|im_end|>\n<|im_start|>assistant\nSmaller models have lower parameter redundancy per layer, so each weight carries more information and quantization noise propagates more strongly through the residual stream. In addition, tied input embeddings and output heads make up a much larger fraction of total parameters in a 135M model than in a 70B model.<|im_end|>\n<|im_start|>user\nHow can we mitigate that?<|im_end|>\n<|im_start|>assistant\nKeep sensitive tensors like embeddings and early attention at higher precision, apply orthogonal rotations to suppress outliers, and use activation-aware Hessian error compensation during quantization.<|im_end|>",
        ),
        (
            "long_context_systems",
            "Distributed inference over untrusted workers introduces strict constraints on weight representation and verification. Every linear transformation must be reproducible within bounded numerical tolerances, and storage formats must align cleanly with CPU cache lines to avoid strided memory stalls. When multiple projections consume the same normalized hidden state—such as query, key, and value in self-attention, or gate and up projections in gated feed-forward networks—reusing precomputed activation lookup tables amortizes preparation overhead across all downstream matrices. Furthermore, separating cold distribution compression from hot execution layout allows network transfers to benefit from entropy coding without incurring decompression latency inside inner decode loops.",
        ),
        (
            "multilingual",
            "La compression des modeles de langage repose sur l'equilibre entre la taille memoire, la vitesse de decodage et la qualite des predictions. En espanol, la cuantizacion de pesos permite ejecutar redes neuronales localmente en ordenadores portatiles sin necesidad de tarjetas graficas costosas. Auf Deutsch bedeutet dies, dass sorgfaltige Kalibrierung entscheidend ist. Suomeksi: Helsingin yliopisto ja suomalainen tutkimus painottavat toistettavuutta.",
        ),
        (
            "physics_chemistry",
            "Thermodynamics governs energy conservation and entropy growth in macroscopic physical systems. In an ideal gas undergoing an isothermal expansion, internal energy remains constant because temperature does not change, so all heat absorbed from the reservoir converts directly into mechanical work performed by the expanding piston. Meanwhile, chemical reaction rates follow the Arrhenius equation, where an exponential barrier determined by activation energy separates reactants from products.",
        ),
        (
            "systems_simd",
            "Vector instruction sets such as x86 AVX2 and ARM NEON process multiple narrow integers in parallel inside 128-bit or 256-bit registers. The byte shuffle instruction VPSHUFB performs sixteen independent 16-entry table lookups per 128-bit lane in a single clock cycle without touching data cache. By decomposing quantized neural network weights into binary bitplanes and precomputing activation subset sums once per block, table-lookup matrix multiplication eliminates explicit weight unpacking and general multipliers.",
        ),
        (
            "economics_history",
            "Central banks adjust short-term nominal interest rates to balance inflation expectations against employment stability. When aggregate demand exceeds productive capacity, rising prices erode purchasing power and distort long-term investment decisions. Conversely, sudden credit contractions can trigger liquidity spirals unless monetary authorities provide clear forward guidance and act as lenders of last resort.",
        ),
        (
            "code_algorithms_calib",
            "```python\ndef dijkstra(graph, source):\n    import heapq\n    dist = {source: 0.0}\n    pq = [(0.0, source)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n```",
        ),
    ]
}

/// Strictly HELD-OUT perplexity passages (disjoint from calibration_texts!).
pub fn heldout_ppl_passages() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "science_biology",
            "Photosynthesis is the biological process by which plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose. Inside chloroplasts, chlorophyll pigments absorb sunlight to split water molecules, releasing oxygen while generating ATP and NADPH. These energy carriers then drive the Calvin cycle, fixing atmospheric carbon dioxide into organic sugars that sustain nearly all ecosystems on Earth.",
        ),
        (
            "code_algorithms",
            "To sort an array in place using quicksort, choose a pivot element and partition the remaining elements into two contiguous subarrays: those less than the pivot and those greater than or equal to it. Recursively sort both partitions. Although worst-case time complexity is quadratic when the pivot is repeatedly extreme, randomized pivot selection yields expected O(n log n) comparisons with tiny constant factors and excellent cache locality.",
        ),
        (
            "math_probability",
            "Bayes' theorem relates the conditional probability of a hypothesis given observed evidence to its prior probability and the likelihood of the evidence under the hypothesis: P(H|E) = P(E|H) P(H) / P(E). When independent measurements accumulate, the posterior distribution sharpens around the true parameter value, and the variance of the maximum likelihood estimator approaches the inverse Fisher information bound.",
        ),
        (
            "history_geography",
            "The printing press with movable metal type, developed by Johannes Gutenberg in Mainz around 1440, dramatically reduced the cost of reproducing books across Europe. Within fifty years, workshops in over two hundred cities had printed millions of volumes, accelerating literacy, scientific correspondence, and the standardization of vernacular languages throughout the Renaissance.",
        ),
    ]
}

/// Task capability probes (strictly held-out) for qualitative + automated scoring (§19).
#[derive(Clone, Debug, Serialize)]
pub struct TaskProbe {
    pub name: &'static str,
    pub category: &'static str,
    pub prompt: &'static str,
    pub max_tokens: usize,
    pub expected_substrings: &'static [&'static str],
}

pub fn task_probes() -> Vec<TaskProbe> {
    vec![
        TaskProbe {
            name: "factual_finland",
            category: "factual",
            prompt: "<|im_start|>user\nWhat is the capital city of Finland? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n",
            max_tokens: 24,
            expected_substrings: &["Helsinki"],
        },
        TaskProbe {
            name: "math_arithmetic",
            category: "math",
            prompt: "<|im_start|>user\nWhat is 17 + 25? Reply with the number.<|im_end|>\n<|im_start|>assistant\n",
            max_tokens: 24,
            expected_substrings: &["42"],
        },
        TaskProbe {
            name: "json_output",
            category: "structured_json",
            prompt: "<|im_start|>user\nReturn a valid JSON object with keys \"city\" set to \"Paris\" and \"country\" set to \"France\".<|im_end|>\n<|im_start|>assistant\n",
            max_tokens: 36,
            expected_substrings: &["{", "Paris", "France", "}"],
        },
        TaskProbe {
            name: "code_python",
            category: "coding",
            prompt: "<|im_start|>user\nWrite a Python function named square(x) that returns x * x.<|im_end|>\n<|im_start|>assistant\n",
            max_tokens: 40,
            expected_substrings: &["def square", "return"],
        },
        TaskProbe {
            name: "science_explain",
            category: "instruction",
            prompt: "<|im_start|>user\nDefine a prime number in one clear sentence.<|im_end|>\n<|im_start|>assistant\n",
            max_tokens: 36,
            expected_substrings: &["1", "divisor"],
        },
    ]
}
