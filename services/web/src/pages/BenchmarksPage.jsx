import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Cpu,
  Download,
  FileJson,
  Github,
  Globe,
  HardDrive,
  ShieldCheck,
} from 'lucide-react';

const SUMMARY_ROWS = [
  {
    model: 'SmolLM2-135M-Instruct',
    quant: 'i16',
    clientDl: '2.2 MB',
    local: '9.75 tok/s',
    wan: '7.01 tok/s',
    status: 'RAM-resident',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/135m_i16_t2n4_opt.json',
    traceLabel: '135m JSON',
  },
  {
    model: 'SmolLM2-360M-Instruct',
    quant: 'i16',
    clientDl: '2.2 MB',
    local: '4.62 tok/s',
    wan: '4.07 tok/s',
    status: 'RAM-resident',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/360m_i16_t2n4_opt.json',
    traceLabel: '360m JSON',
  },
  {
    model: 'Qwen2.5-1.5B-Instruct',
    quant: 'q4_g32',
    clientDl: '7.3 MB',
    local: '2.29 tok/s',
    wan: 'Not yet measured',
    status: '4-bit compact',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/1.5b_q4_t2n4_opt.json',
    traceLabel: '1.5b Q4 JSON',
  },
  {
    model: 'Qwen2.5-1.5B-Instruct',
    quant: 'i16',
    clientDl: '7.6 MB',
    local: '1.08 tok/s',
    wan: '0.54 tok/s (LRU)',
    status: 'WAN LRU-bound',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/1.5b_i16_t2n4_opt.json',
    traceLabel: '1.5b i16 JSON',
  },
  {
    model: 'Qwen2.5-7B-Instruct',
    quant: 'i16 (2 pieces)',
    clientDl: '8.2 MB',
    local: '0.35 tok/s',
    wan: 'Not yet measured',
    status: '8 workers on 1 host',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/7b_i16_t2n4_opt.json',
    traceLabel: '7b JSON',
  },
  {
    model: 'Qwen2.5-72B / GLM-4.5-Air 106B',
    quant: 'i16 (4 pieces)',
    clientDl: '16–77 MB',
    local: '~0.01 tok/s',
    wan: 'Not yet measured',
    status: 'Experimental · NVMe-bound',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/lightweight_client_validation.md',
    traceLabel: 'Validation MD',
  },
];

const LOCAL_DETAIL_ROWS = [
  {
    model: 'SmolLM2-135M-Instruct',
    quant: 'i16 (per-row)',
    workers: '4 × 1 = 4',
    verify: 't=2, n=4 · dist Freivalds · 3p DPF-PIR',
    clientRam: '81.8 MB',
    fvSetup: '2.21 s',
    prefill: '0.31 s',
    decode: '9.75 tok/s (102.6 ms/tok)',
    receipts: '4,500 / 0',
    bottleneck: 'Near 8-core AVX2 CPU ceiling across 3 active Shamir parties',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/135m_i16_t2n4_opt.json',
    traceName: '135m_i16_t2n4_opt.json',
  },
  {
    model: 'SmolLM2-360M-Instruct',
    quant: 'i16 (per-row)',
    workers: '4 × 1 = 4',
    verify: 't=2, n=4 · dist Freivalds · 3p DPF-PIR',
    clientRam: '115.4 MB',
    fvSetup: '5.62 s',
    prefill: '0.67 s',
    decode: '4.62 tok/s (216.5 ms/tok)',
    receipts: '4,800 / 0',
    bottleneck: 'CPU matmul + L3 cache contention across 3 active local workers',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/360m_i16_t2n4_opt.json',
    traceName: '360m_i16_t2n4_opt.json',
  },
  {
    model: 'Qwen2.5-1.5B-Instruct',
    quant: 'q4_g32 (4-bit)',
    workers: '4 × 1 = 4',
    verify: 't=2, n=4 · dist Freivalds · 3p DPF-PIR',
    clientRam: '146.3 MB',
    fvSetup: '12.38 s',
    prefill: '5.36 s',
    decode: '2.29 tok/s (437.3 ms/tok)',
    receipts: '5,460 / 0',
    bottleneck: 'Unfused Q4 dequant+matmul on CPU; 1.21 GB/worker storage (3.7× smaller than i16)',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/1.5b_q4_t2n4_opt.json',
    traceName: '1.5b_q4_t2n4_opt.json',
  },
  {
    model: 'Qwen2.5-1.5B-Instruct',
    quant: 'i16 (per-row)',
    workers: '4 × 1 = 4',
    verify: 't=2, n=4 · dist Freivalds · 3p DPF-PIR',
    clientRam: '251.1 MB',
    fvSetup: '15.60 s',
    prefill: '3.87 s',
    decode: '1.08 tok/s (928.7 ms/tok)',
    receipts: '2,820 / 0',
    bottleneck: 'DRAM bandwidth streaming 5.6 GB i16 weights across 3 active workers on 1 box',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/1.5b_i16_t2n4_opt.json',
    traceName: '1.5b_i16_t2n4_opt.json',
  },
  {
    model: 'Qwen2.5-7B-Instruct',
    quant: 'i16 (per-row)',
    workers: '4 × 2p = 8',
    verify: 't=2, n=4 · dist Freivalds · 3p DPF-PIR',
    clientRam: '235.6 MB',
    fvSetup: '36.64 s',
    prefill: '11.76 s',
    decode: '0.35 tok/s (2,819 ms/tok)',
    receipts: '2,748 / 0',
    bottleneck: '8 worker processes sharing 8 CPU cores + 30 GiB RAM; i16 memory bandwidth',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/e2e_live_runs/7b_i16_t2n4_opt.json',
    traceName: '7b_i16_t2n4_opt.json',
  },
  {
    model: 'Qwen2.5-72B-Instruct (experimental)',
    quant: 'i16 (per-row)',
    workers: '3 × 4p = 12 (1.5 GiB cap)',
    verify: 't=1, n=3 · dist Freivalds · 3p DPF-PIR',
    clientRam: '732.8 MiB',
    fvSetup: '339.35 s',
    prefill: '132.3 s',
    decode: '~0.01 tok/s',
    receipts: '2,592 / 0',
    bottleneck: 'Strictly NVMe LRU-streaming bound: 142.9 GB model on a single 30 GiB host',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/lightweight_client_validation.md',
    traceName: 'lightweight_client_validation.md',
  },
  {
    model: 'GLM-4.5-Air 106B MoE (experimental)',
    quant: 'i16 (per-row)',
    workers: '3 × 4p = 12 (1.5 GiB cap)',
    verify: 't=1, n=3 · dist Freivalds · 3p DPF-PIR',
    clientRam: '1,606 MiB',
    fvSetup: '610.55 s',
    prefill: '188.7 s',
    decode: '~0.007 tok/s',
    receipts: '1,504 / 0',
    bottleneck: 'Strictly NVMe LRU-streaming bound: 216.7 GB model on a single 30 GiB host',
    trace: 'https://github.com/latent0ai/latent0/blob/main/results/lightweight_client_validation.md',
    traceName: 'lightweight_client_validation.md',
  },
];

const WAN_DETAIL_ROWS = [
  {
    model: 'SmolLM2-135M (i16)',
    mode: 'Local private client via live api.latent0.com',
    topology: '1 local P2P anchor + 3 transatlantic wss://coord.latent0.com relay workers (4 accounts on 1 bench host)',
    rtt: '~104 ms',
    prep: '15.16 MB dist_fv (0.36 s)',
    pir: '192.0 ms (3p DPF-PIR)',
    prefill: '0.14 s',
    decode: '7.01 tok/s (143 ms/tok)',
    notes: 'Seed-party prefetch + lazy spare dispatch (4.6× faster than initial live baseline; 0 rejected receipts)',
  },
  {
    model: 'SmolLM2-360M (i16)',
    mode: 'Local private client via live api.latent0.com',
    topology: '1 local P2P anchor + 3 transatlantic wss://coord.latent0.com relay workers (4 accounts on 1 bench host)',
    rtt: '~104 ms',
    prep: '26.35 MB dist_fv',
    pir: '274.8 ms (3p DPF-PIR)',
    prefill: '0.30 s',
    decode: '4.07 tok/s (246 ms/tok)',
    notes: 'Sweet spot at --threads 4 across 3 active workers; 0 rejected receipts',
  },
  {
    model: 'Qwen2.5-1.5B (i16)',
    mode: 'Local private client via live api.latent0.com',
    topology: '4 × 4 GiB workers via live api.latent0.com (LRU-streaming 5.62 GB model)',
    rtt: '~104 ms',
    prep: '62.07 MB dist_fv',
    pir: '327.9 ms warm (151k vocab)',
    prefill: '9.75 s',
    decode: '0.54 tok/s (1,868 ms/tok)',
    notes: 'Slow because 5.62 GB exceeds 4 GiB worker RAM cap, causing per-token LRU reloads; Q4 WAN not yet measured',
  },
  {
    model: 'SmolLM2-135M (Hosted /v1 API)',
    mode: 'Hosted gateway daemon on latent0-stable (EU)',
    topology: 'Gateway talking to 4 workers across transatlantic relay (LATENT0_SS_COMPACT_PROFILE=wan)',
    rtt: '~104 ms',
    prep: 'Foreground batch=1',
    pir: 'Remote DPF-PIR',
    prefill: 'Cold 65.59 s total',
    decode: 'Warm 41.55 s (7 tok)',
    notes: 'Gateway sees plaintext prompt in hosted mode; Q8 neural draft accepts 6/7 in 1 pass; 0 rejected receipts',
  },
];

const RING32_ROWS = [
  {
    model: 'SmolLM2-135M (Live Public WAN)',
    mode: 'ring32 · draft=off vs shamir',
    topology: '3 local workers → live api.latent0.com / wss://relay.latent0.com (EU)',
    ttft: '12.42 s (1.75× vs 21.68 s)',
    decode: '0.211 tok/s (1.13 tok/s w/ draft)',
    traffic: '27.0 MB (-79.6% vs 132.2 MB)',
    receipts: '1,954 / 0 (181.5 KB, -90.4%)',
    notes: 'Commit 756666e live on latent0-stable; 99.8% precomputed rounds; draft=auto cuts wall 4.65× (89.9 s → 19.3 s) with 100% identical text',
  },
  {
    model: 'Qwen2.5-1.5B (All-Local)',
    mode: 'ring32 (2w) vs shamir (3w)',
    topology: '1 host (8-core AVX2, 30 GiB RAM, draft=off, 5 warm runs)',
    ttft: '7.34 s (2.97× vs 21.83 s)',
    decode: '2.10 tok/s (vs 1.68 tok/s)',
    traffic: '450.1 MB (-25.5% vs 604.3 MB)',
    receipts: '0 rejected (129.5 KB, -91.6%)',
    notes: 'Prefill seed precomputation + compact 0xC2 receipts cut p95 TTFT by 60% (18.84 s → 7.50 s)',
  },
  {
    model: 'Qwen2.5-1.5B (1 Near + 65 ms WAN)',
    mode: 'ring32 (2w) vs shamir (3w)',
    topology: '1 local worker + 65 ms emulated WAN worker (draft=off, 5 warm runs)',
    ttft: '7.88 s (3.59× vs 28.27 s)',
    decode: '1.52 tok/s (vs 1.09 tok/s)',
    traffic: '450.2 MB (-30.9% vs 651.6 MB)',
    receipts: '0 rejected (97.8% precomputed)',
    notes: 'Prefix cache hits drop TTFT to 1.69 s (4.7×); draft=auto reaches up to 2.91 tok/s',
  },
  {
    model: 'Qwen2.5-1.5B (All Workers 65 ms WAN)',
    mode: 'ring32 (2w) vs shamir (3w)',
    topology: 'All workers at 65 ms RTT (6–12 tok, 5 warm runs)',
    ttft: '21.74 s (1.82× vs 39.60 s)',
    decode: '0.208 tok/s (0.386 w/ draft)',
    traffic: '403.3 MB (-26.3% vs 547.3 MB)',
    receipts: '0 rejected (64.7 KB receipts)',
    notes: 'RTT-bound across 28 fused layers; speculative draft lifts decode 1.86× (up to 0.564 tok/s)',
  },
  {
    model: 'Qwen2.5-7B (All-Local)',
    mode: 'ring32 (2w) vs shamir (3w)',
    topology: '1 host (8-core AVX2, zero-copy mmap 14.7 GiB RSS, 8 tok, 5 warm runs)',
    ttft: '18.60 s (3.15× vs 58.59 s)',
    decode: '0.906 tok/s (1.32× vs 0.684)',
    traffic: '893.3 MB (-32.6% vs 1,325.9 MB)',
    receipts: '9,040 / 0 (168.1 KB, -93.6%)',
    notes: '2.69× faster total wall (65.59 s → 24.37 s); 98.8% precomputed rounds; 0 fallbacks',
  },
];

export default function BenchmarksPage() {
  const [detailTab, setDetailTab] = useState('ring32');

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 1080 }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">Measured Performance · Commits 756666e / 7518a61 / 1ce301e · 2026-12-02</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>Benchmarks</h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '66ch' }}>
              Real measured numbers from raw JSON traces — comparing Shamir and the new Ring32 fast
              tier across local ceilings, emulated 65 ms WAN, and live public-WAN runs on{' '}
              <code>api.latent0.com</code>, with bottlenecks and unmeasured hardware labeled clearly.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0/tree/main/results/e2e_live_runs"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <FileJson size={14} /> Raw JSON Traces
            </a>
            <a
              href="https://github.com/latent0ai/latent0/blob/main/results/e2e_live_benchmarks.md"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary btn-sm"
            >
              <Github size={14} /> Full Markdown Report
            </a>
          </div>
        </div>

        {/* 4-KPI Quick Scan Strip */}
        <div className="proof-strip proof-strip-4" style={{ marginTop: 0, marginBottom: 22 }}>
          <div className="proof-cell">
            <div className="proof-label">Best Measured WAN</div>
            <div className="proof-val mono" style={{ color: 'var(--purple)' }}>7.01 tok/s</div>
            <div className="proof-scope">SmolLM2-135M · 104 ms RTT</div>
          </div>
          <div className="proof-cell">
            <div className="proof-label">Best Local Ceiling</div>
            <div className="proof-val mono">9.75 tok/s</div>
            <div className="proof-scope">SmolLM2-135M · 1 host (8-core CPU)</div>
          </div>
          <div className="proof-cell">
            <div className="proof-label">Client Model Weights</div>
            <div className="proof-val mono" style={{ color: 'var(--mint)' }}>0 B</div>
            <div className="proof-scope">2.2–8.2 MB static bundle (135M–7B)</div>
          </div>
          <div className="proof-cell">
            <div className="proof-label">Rejected Receipts</div>
            <div className="proof-val mono" style={{ color: 'var(--mint)' }}>0</div>
            <div className="proof-scope">Distributed Freivalds + DPF-PIR on</div>
          </div>
        </div>

        {/* Clean 5-Second Summary Table */}
        <div className="card" style={{ marginBottom: 22 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
            <div>
              <h2 style={{ fontSize: '1.2rem', margin: '0 0 2px' }}>At-a-Glance Summary (Shamir 6-Scale Baseline)</h2>
              <div style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>
                Local Ceiling = 4–12 worker processes on one 8-core / 30 GiB CPU host (not separate operators). See the Ring32 tab below for commit <code>756666e</code> speedups (up to 3.15× TTFT &amp; -79.6% traffic).
              </div>
            </div>
            <span className="badge badge-gray mono">CPU-only measured · GPU shaders bit-exact</span>
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Quant</th>
                  <th>Client DL</th>
                  <th>Local Ceiling (1 Host)</th>
                  <th>Measured WAN (104 ms RTT)</th>
                  <th>Condition</th>
                  <th>Raw Trace</th>
                </tr>
              </thead>
              <tbody>
                {SUMMARY_ROWS.map((r) => (
                  <tr key={`${r.model}-${r.quant}`}>
                    <td><strong className="mono" style={{ fontSize: '0.82rem' }}>{r.model}</strong></td>
                    <td className="mono" style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>{r.quant}</td>
                    <td className="mono" style={{ fontSize: '0.8rem' }}>{r.clientDl}</td>
                    <td className="mono" style={{ fontWeight: 700, color: r.local.includes('0.01') ? 'var(--amber)' : 'var(--ink)' }}>
                      {r.local}
                    </td>
                    <td className="mono" style={{ fontWeight: r.wan.startsWith('Not') ? 400 : 700, color: r.wan.startsWith('Not') ? 'var(--ink-subtle)' : 'var(--purple)' }}>
                      {r.wan}
                    </td>
                    <td style={{ fontSize: '0.8rem', color: 'var(--ink-muted)' }}>{r.status}</td>
                    <td className="mono" style={{ fontSize: '0.78rem' }}>
                      <a href={r.trace} target="_blank" rel="noopener noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <Download size={12} /> {r.traceLabel}
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Tabbed Detailed Tables (Click to inspect deeper data without clutter) */}
        <div style={{ marginBottom: 14 }}>
          <div className="tabs" role="tablist" aria-label="Detailed benchmark views">
            <button
              type="button"
              role="tab"
              aria-selected={detailTab === 'ring32'}
              className={`tab-btn${detailTab === 'ring32' ? ' active' : ''}`}
              onClick={() => setDetailTab('ring32')}
            >
              <BarChart3 size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Ring32 Fast Tier (756666e)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={detailTab === 'wan'}
              className={`tab-btn${detailTab === 'wan' ? ' active' : ''}`}
              onClick={() => setDetailTab('wan')}
            >
              <Globe size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Shamir WAN Table
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={detailTab === 'local'}
              className={`tab-btn${detailTab === 'local' ? ' active' : ''}`}
              onClick={() => setDetailTab('local')}
            >
              <Cpu size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Shamir 6-Scale Local Table
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={detailTab === 'notes'}
              className={`tab-btn${detailTab === 'notes' ? ' active' : ''}`}
              onClick={() => setDetailTab('notes')}
            >
              <HardDrive size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
              Methodology &amp; Bottlenecks
            </button>
          </div>
        </div>

        {detailTab === 'ring32' && (
          <div className="card" style={{ marginBottom: 22 }}>
            <h2 style={{ fontSize: '1.16rem', margin: '0 0 8px' }}>
              Ring32 Fast Tier vs. Shamir (Commit <code>756666e</code> · 2026-12-02)
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.85rem', color: 'var(--ink-muted)' }}>
              2-party additive secret sharing over <code>Z_(2^32)</code> with AVX2{' '}
              <code>vpmaddwd</code>, lifted <code>F_(2^61-1)</code> Freivalds checks, compact{' '}
              <code>0xC2</code> binary Ed25519 receipts (-90%–94% receipt traffic), and prefill +
              decode seed precomputation. All runs CPU-only with <code>0</code> rejected receipts.
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model &amp; Topology</th>
                    <th>TTFT (Ring32 vs Shamir)</th>
                    <th>Decode</th>
                    <th>Wire Traffic</th>
                    <th>Verified Receipts</th>
                    <th>Measured Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {RING32_ROWS.map((row) => (
                    <tr key={row.model}>
                      <td>
                        <strong className="mono" style={{ fontSize: '0.8rem' }}>{row.model}</strong>
                        <div style={{ fontSize: '0.74rem', color: 'var(--ink-muted)' }}>{row.topology}</div>
                      </td>
                      <td className="mono" style={{ fontWeight: 700, color: 'var(--purple)', fontSize: '0.79rem' }}>{row.ttft}</td>
                      <td className="mono" style={{ fontWeight: 700, fontSize: '0.79rem' }}>{row.decode}</td>
                      <td className="mono" style={{ fontSize: '0.78rem' }}>{row.traffic}</td>
                      <td className="mono" style={{ color: 'var(--mint)', fontSize: '0.78rem' }}>{row.receipts}</td>
                      <td style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>{row.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {detailTab === 'wan' && (
          <div className="card" style={{ marginBottom: 22 }}>
            <h2 style={{ fontSize: '1.16rem', margin: '0 0 8px' }}>
              Live Control Plane WAN Details (~104 ms Transatlantic RTT · Commit <code>7518a61</code>)
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.85rem', color: 'var(--ink-muted)' }}>
              Executed through live <code>https://api.latent0.com</code> +{' '}
              <code>wss://coord.latent0.com</code> (<code>europe-west1-b</code>). Note: 4 accounts
              ran on 1 benchmark host (<code>operator_independence_verified: false</code>).
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Topology</th>
                    <th>RTT</th>
                    <th>Prep / DPF-PIR</th>
                    <th>Prefill</th>
                    <th>Decode</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {WAN_DETAIL_ROWS.map((row) => (
                    <tr key={row.model}>
                      <td><strong className="mono" style={{ fontSize: '0.8rem' }}>{row.model}</strong></td>
                      <td style={{ fontSize: '0.79rem', color: 'var(--ink-muted)' }}>
                        <div><strong style={{ color: 'var(--ink)' }}>{row.mode}</strong></div>
                        <div>{row.topology}</div>
                      </td>
                      <td className="mono">{row.rtt}</td>
                      <td className="mono" style={{ fontSize: '0.77rem' }}>
                        <div>{row.prep}</div>
                        <div style={{ color: 'var(--ink-muted)' }}>{row.pir}</div>
                      </td>
                      <td className="mono">{row.prefill}</td>
                      <td className="mono" style={{ fontWeight: 700, color: 'var(--purple)' }}>{row.decode}</td>
                      <td style={{ fontSize: '0.79rem', color: 'var(--ink-muted)' }}>{row.notes}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {detailTab === 'local' && (
          <div className="card" style={{ marginBottom: 22 }}>
            <h2 style={{ fontSize: '1.16rem', margin: '0 0 8px' }}>
              Single-Host 6-Scale Ceiling Details (135M to 106B · Commit <code>1ce301e</code>)
            </h2>
            <p style={{ margin: '0 0 12px', fontSize: '0.85rem', color: 'var(--ink-muted)' }}>
              All workers and the client ran on one 8-core x86_64 AVX2 / 30 GiB RAM host (0 ms WAN
              RTT, CPU-only, heavy runs capped at &le; 70% CPU/RAM via <code>scripts/capped.sh</code>).
            </p>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Quant &amp; Workers</th>
                    <th>Client VmHWM</th>
                    <th>FV Setup / Prefill</th>
                    <th>Decode</th>
                    <th>Receipts</th>
                    <th>Bottleneck &amp; Trace</th>
                  </tr>
                </thead>
                <tbody>
                  {LOCAL_DETAIL_ROWS.map((row) => (
                    <tr key={`${row.model}-${row.quant}`}>
                      <td>
                        <strong className="mono" style={{ fontSize: '0.8rem' }}>{row.model}</strong>
                        <div style={{ fontSize: '0.73rem', color: 'var(--ink-muted)' }}>{row.verify}</div>
                      </td>
                      <td className="mono" style={{ fontSize: '0.77rem' }}>
                        <div>{row.quant}</div>
                        <div style={{ color: 'var(--ink-muted)' }}>{row.workers}</div>
                      </td>
                      <td className="mono" style={{ fontSize: '0.78rem' }}>{row.clientRam}</td>
                      <td className="mono" style={{ fontSize: '0.77rem' }}>
                        <div>FV: {row.fvSetup}</div>
                        <div>Pre: {row.prefill}</div>
                      </td>
                      <td className="mono" style={{ fontWeight: 700, color: row.decode.includes('0.0') ? 'var(--amber)' : 'var(--ink)' }}>
                        {row.decode}
                      </td>
                      <td className="mono" style={{ color: 'var(--mint)' }}>{row.receipts}</td>
                      <td style={{ fontSize: '0.78rem', color: 'var(--ink-muted)' }}>
                        <div>{row.bottleneck}</div>
                        <a href={row.trace} target="_blank" rel="noopener noreferrer" style={{ display: 'inline-flex', alignItems: 'center', gap: 4, color: 'var(--purple)', fontWeight: 600, marginTop: 3 }}>
                          <Download size={12} /> {row.traceName}
                        </a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {detailTab === 'notes' && (
          <div className="grid-2" style={{ gap: 18, marginBottom: 22 }}>
            <div className="card">
              <h2 style={{ fontSize: '1.1rem', margin: '0 0 10px', display: 'flex', alignItems: 'center', gap: 8 }}>
                <AlertTriangle size={17} color="var(--amber)" /> Measurement Disclaimers &amp; Bottlenecks
              </h2>
              <ul style={{ margin: 0, paddingLeft: 18, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                <li><strong>Single-host &ne; independent operators:</strong> 4–12 processes on one 8-core / 30 GiB machine test protocol correctness and hardware ceilings, not geographically independent operators.</li>
                <li><strong>Discrete GPU &amp; hardware TEE unmeasured on physical silicon:</strong> The exact <code>u32</code> WGSL <code>ring32-gpu</code> compute shader passed bit-exact parity tests on Vulkan (<code>llvmpipe</code>), and AMD SEV-SNP attestation is implemented and unit-tested, but neither discrete GPU wall-time speedups nor physical SEV-SNP silicon attestation have been benchmarked yet.</li>
                <li><strong>72B / 106B disk churn:</strong> Fitting 143–217 GB of weights across 12 workers capped at 1.5 GiB RAM each on one 30 GiB box forces NVMe LRU streaming (<code>~0.01 tok/s</code>). Separate RAM-resident machines remove disk churn, but multi-host 72B WAN has not been benchmarked yet.</li>
                <li><strong>RTT floor &amp; dynamic 2-hop chaining:</strong> Every layer takes 2 (fused) or 4 (unfused) RTTs; on unfused models over <code>&ge; 40 ms</code> pure network RTT, Ring32 automatically engages 2-hop chaining (<code>RING64_CHAIN_CMD</code>) during decode to cut sequential rounds by ~50% while preserving dual <code>F_P</code> Freivalds checks.</li>
              </ul>
            </div>

            <div className="card">
              <h2 style={{ fontSize: '1.1rem', margin: '0 0 10px', display: 'flex', alignItems: 'center', gap: 8 }}>
                <BarChart3 size={17} color="var(--purple)" /> Versus Ollama / llama.cpp / vLLM
              </h2>
              <p style={{ margin: '0 0 10px', fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                When a model fits in one machine&apos;s RAM or VRAM, <strong>Ollama, llama.cpp, and vLLM are strictly faster</strong> — they pay zero network round trips, zero finite-field secret sharing, and zero verification overhead.
              </p>
              <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                Latent0 trades speed for <code>0 B</code> client model weights, pooling RAM across
                multiple smaller machines, and mathematically verified secret-shared linear layers.
              </p>
            </div>
          </div>
        )}

        {/* Footer links */}
        <div className="card-flat" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <span style={{ fontSize: '0.85rem', color: 'var(--ink-muted)' }}>
            <ShieldCheck size={15} color="var(--mint)" style={{ verticalAlign: 'middle', marginRight: 6 }} />
            All raw JSON reports and markdown analyses live in <code>results/</code> on GitHub.
          </span>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <Link to="/try" className="btn btn-primary btn-sm">
              How One Prompt Runs <ArrowRight size={14} />
            </Link>
            <Link to="/security" className="btn btn-secondary btn-sm">
              Security Model
            </Link>
            <Link to="/faq" className="btn btn-ghost btn-sm">
              Technical FAQ →
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}
