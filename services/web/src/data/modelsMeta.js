/**
 * Curated metadata and SEO copy for every model currently registered on Latent0.
 * Kept aligned with live `/v1/catalog/models` and `https://registry.latent0.com/aliases.json`
 * so model detail pages and internal links only reference available signed models.
 */

export const MODELS_META = [
  {
    key: 'smollm2-135m',
    model_id: 'HuggingFaceTB/SmolLM2-135M-Instruct',
    display_name: 'SmolLM2 135M Instruct',
    provider: 'Hugging Face',
    family: 'SmolLM2',
    architecture: 'Llama (fused)',
    parameter_count: '135M',
    active_parameters: '135M',
    quantization: 'int16-exact',
    context_length: 8192,
    modalities: ['Text'],
    capabilities: ['text', 'verified'],
    min_worker_memory_gib: 1,
    recommended_pieces: 1,
    recommended_parties: 3,
    tagline: 'Ultra-lightweight instruction model for instant private inference on any laptop or edge device.',
    summary:
      'SmolLM2 135M Instruct is a compact, fast instruction-tuned language model built by Hugging Face. On Latent0 it runs across everyday CPUs with Shamir or Ring32 secret-sharing privacy and Freivalds mathematical verification—ideal for quick smoke testing, routing, classification, and low-latency private workflows.',
    best_for: [
      'Instant local & pool smoke testing',
      'Ultra-low-latency text classification',
      'Lightweight summarization & rewriting',
      'Running on minimal RAM hardware (1 GiB)',
    ],
    faq: [
      {
        q: 'How much RAM do I need to run SmolLM2 135M Instruct?',
        a: 'Each worker only needs about 1 GiB of RAM, making SmolLM2 135M easy to run even on small VMs, laptops, or single-board computers.',
      },
      {
        q: 'Which execution backends work with SmolLM2 135M on Latent0?',
        a: 'SmolLM2 135M supports Shamir secret sharing (default), the 2-party Ring32 fast tier (cutting WAN traffic by up to 80% with compact receipts), and client-aided GPU execution (`ring32-gpu`).',
      },
    ],
  },
  {
    key: 'smollm2-360m',
    model_id: 'HuggingFaceTB/SmolLM2-360M-Instruct',
    display_name: 'SmolLM2 360M Instruct',
    provider: 'Hugging Face',
    family: 'SmolLM2',
    architecture: 'Llama (fused)',
    parameter_count: '360M',
    active_parameters: '360M',
    quantization: 'int16-exact',
    context_length: 8192,
    modalities: ['Text'],
    capabilities: ['text', 'verified'],
    min_worker_memory_gib: 1.5,
    recommended_pieces: 1,
    recommended_parties: 3,
    tagline: 'Compact 360M instruction model with stronger coherence while staying fast on modest CPUs.',
    summary:
      'SmolLM2 360M Instruct steps up output quality over 135M while remaining lightweight enough to stay fully RAM-resident on small contributor nodes (~1.5 GiB per worker). Runs with full Shamir or Ring32 secret sharing, 3-party DPF-PIR embeddings, and per-layer Freivalds verification.',
    best_for: [
      'Fast private chat & assistant testing',
      'Short-form drafting & summarization',
      'Low-RAM contributor pools (1.5 GiB/worker)',
      'Low-latency LAN & WAN private workflows',
    ],
    faq: [
      {
        q: 'How fast is SmolLM2 360M on Latent0?',
        a: 'In measured CPU-only benchmarks, SmolLM2 360M reached 4.62 tok/s locally and 4.07 tok/s over 104 ms RTT WAN with 0 B local weight shards on the client and 0 rejected receipts.',
      },
      {
        q: 'How much memory does each worker need?',
        a: 'About 1.5 GiB of RAM per worker to hold the fused int16-exact shards resident in memory.',
      },
    ],
  },
  {
    key: 'qwen2.5-1.5b',
    model_id: 'Qwen/Qwen2.5-1.5B-Instruct',
    display_name: 'Qwen 2.5 1.5B Instruct',
    provider: 'Qwen',
    family: 'Qwen 2.5',
    architecture: 'Qwen2 (fused)',
    parameter_count: '1.5B',
    active_parameters: '1.5B',
    quantization: 'int16-exact',
    context_length: 32768,
    modalities: ['Text'],
    capabilities: ['text', 'verified'],
    min_worker_memory_gib: 4,
    recommended_pieces: 1,
    recommended_parties: 3,
    tagline: 'Efficient 1.5B general-purpose model with 32K context—great speed/quality balance across consumer hardware.',
    summary:
      'Qwen 2.5 1.5B Instruct offers strong everyday instruction following, summarization, and lightweight coding with a 32K context window while fitting cleanly in ~4 GiB per worker. With Ring32 prefill seed precomputation and prefix caching, it achieves sub-2s warm-prefix TTFT and 2.1 tok/s local decode on CPU-only hardware.',
    best_for: [
      'Interactive private chat on consumer laptops',
      'Fast summarization, extraction & Q&A',
      'Small 2-worker Ring32 or 3–4-worker Shamir pools',
      'Long-context tasks up to 32K tokens',
    ],
    faq: [
      {
        q: 'How much faster is Ring32 than Shamir on Qwen 2.5 1.5B?',
        a: 'With Ring32 + prefill seed precomputation on a mixed near + 65 ms WAN topology, Qwen 2.5 1.5B cut TTFT from 28.27s (Shamir) to 7.88s (3.6× faster, or 1.69s with prefix cache hits) while reducing wire bytes by ~31%.',
      },
      {
        q: 'How much RAM do workers need for Qwen 2.5 1.5B?',
        a: 'Plan for at least 4 GiB of RAM per worker so the fused shards stay RAM-resident without LRU disk reloads.',
      },
    ],
  },
  {
    key: 'qwen2.5-7b',
    model_id: 'Qwen/Qwen2.5-7B-Instruct',
    display_name: 'Qwen 2.5 7B Instruct',
    provider: 'Qwen',
    family: 'Qwen 2.5',
    architecture: 'Qwen2 (unfused, sharded)',
    parameter_count: '7B',
    active_parameters: '7B',
    quantization: 'int16-exact',
    context_length: 32768,
    modalities: ['Text'],
    capabilities: ['text', 'verified'],
    min_worker_memory_gib: 6,
    recommended_pieces: 3,
    recommended_parties: 3,
    tagline: 'Balanced 7B general-purpose model with 32K context for coding, writing, and private team pools.',
    summary:
      'Qwen 2.5 7B Instruct delivers strong reasoning, structured JSON output, and coding quality in a footprint that shards cleanly across small team machines. On Latent0, layers are automatically partitioned across workers (typically 3 pieces per party) and run on either Shamir or the faster 2-party Ring32 tier (2.69× faster total wall time and 3.15× faster TTFT locally).',
    best_for: [
      'Private chat & assistant workflows',
      'Structured extraction & JSON generation',
      'Code review & scripting',
      'Long-context summarization up to 32K tokens',
    ],
    faq: [
      {
        q: 'Can I run Qwen 2.5 7B across machines that cannot hold the full model alone?',
        a: 'Yes. Latent0 automatically splits Qwen 2.5 7B into verified layer shards across workers in your pool, starting around 6 GiB per worker.',
      },
      {
        q: 'How long is the context window for Qwen 2.5 7B?',
        a: 'Qwen 2.5 7B Instruct supports up to 32,768 tokens of context.',
      },
    ],
  },
  {
    key: 'qwen2.5-72b',
    model_id: 'Qwen/Qwen2.5-72B-Instruct',
    display_name: 'Qwen 2.5 72B Instruct',
    provider: 'Qwen',
    family: 'Qwen 2.5',
    architecture: 'Qwen2 (unfused, sharded)',
    parameter_count: '72B',
    active_parameters: '72B',
    quantization: 'int16-exact',
    context_length: 32768,
    modalities: ['Text'],
    capabilities: ['text', 'verified'],
    min_worker_memory_gib: 32,
    recommended_pieces: 6,
    recommended_parties: 3,
    tagline: 'Flagship dense 72B model for demanding reasoning, synthesis, and multi-machine private pools.',
    summary:
      'Qwen 2.5 72B Instruct is a heavyweight dense transformer built for nuanced reasoning, long-form synthesis, and difficult coding tasks. Latent0 partitions its 72B weights into 6 layer shards per party across your pool so no single node holds your prompt or needs to fit the entire 143 GB checkpoint alone.',
    best_for: [
      'High-stakes reasoning & research synthesis',
      'Multi-machine private team pools',
      'Complex multilingual writing & translation',
      'Confidential document analysis on own hardware',
    ],
    faq: [
      {
        q: 'Why run a 72B model on Latent0 instead of a single cloud API?',
        a: 'Traditional cloud APIs receive your plaintext prompt on one provider’s server. With the local Latent0 private client, your prompt stays split across independent workers and every layer output is checked with Freivalds verification before tokens are decoded on your device.',
      },
      {
        q: 'What hardware is recommended for Qwen 2.5 72B?',
        a: 'Qwen 2.5 72B is partitioned into 6 layer shards per party (~32 GiB RAM per worker to avoid disk churn). Note: multi-host RAM-resident 72B WAN throughput has not been benchmarked yet.',
      },
    ],
  },
];

export function findModelMeta(slugOrId) {
  if (!slugOrId) return null;
  const target = decodeURIComponent(String(slugOrId)).trim().toLowerCase();
  return (
    MODELS_META.find(
      (m) =>
        m.key.toLowerCase() === target ||
        m.model_id.toLowerCase() === target
    ) || null
  );
}

export function formatContextLength(ctx) {
  if (!ctx) return '—';
  if (ctx >= 1000) {
    const k = ctx / 1024;
    return Number.isInteger(k) ? `${k}K tokens` : `${Math.round(ctx / 1000)}K tokens`;
  }
  return `${ctx} tokens`;
}
