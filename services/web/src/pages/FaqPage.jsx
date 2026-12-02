import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ChevronDown,
  Github,
  HelpCircle,
  ShieldCheck,
} from 'lucide-react';

const COMPARISON_ROWS = [
  {
    approach: 'Federated / Distributed Training',
    difference:
      'Distributes model training (asynchronous gradient updates). Latent0 does not train models — it distributes inference over existing weights, where per-token latency and memory are the bottlenecks.',
  },
  {
    approach: 'Tensor / Pipeline-Parallel Inference (vLLM, Petals, exo, llama.cpp RPC)',
    difference:
      'Splits layers across machines with plaintext activations. Latent0 is not the first distributed inference system; it adds Shamir secret sharing (t=2, n=4), 3-party DPF-PIR embeddings, and Freivalds math verification — at a real speed and bandwidth cost.',
  },
  {
    approach: 'Single-Machine Local Inference (Ollama, llama.cpp)',
    difference:
      'Significantly faster whenever a model fits on one device. Latent0 trades speed for 0 B local weights on the client, multi-machine RAM pooling, and verifiable outsourced linear math.',
  },
  {
    approach: 'GPU Rental Marketplaces',
    difference:
      'Rents whole remote GPUs where the host sees plaintext prompts. Latent0 pools heterogeneous existing machines with multi-party secret sharing and verifiable linear projections.',
  },
  {
    approach: 'Hardware TEE Confidential Computing (SEV-SNP, TDX, H100 CC)',
    difference:
      'Relies solely on hardware enclaves. Latent0 treats TEE as an optional per-worker capability (never trusted without attestation; strictly CPU INT8 today and not yet verified on physical SEV-SNP silicon), while defaulting to cryptographic Shamir or Ring32 secret sharing that works on ordinary CPUs and consumer GPUs.',
  },
];

const FAQ_GROUPS = [
  {
    id: 'basics',
    title: 'Architecture & Comparisons',
    items: [
      {
        q: 'Training a model is not the same as running one — how does Latent0 differ from distributed training, Ollama, or vLLM?',
        a: 'Federated and distributed training systems coordinate gradient updates across machines. Latent0 distributes inference over already-trained weights so a lightweight client (2–8 MB static bundle, 0 B transformer weights for 135M–7B) can run models across multiple smaller machines. Every token takes ~2L+2 network round trips (fused) or ~4L+2 (unfused), so single-machine engines like Ollama or llama.cpp will always be faster when a model already fits locally. See the comparison table below.',
      },
      {
        q: 'Does Latent0 actually split a single model across multiple machines?',
        a: 'Yes. Models are sharded into layer pieces (`--shards` / automatic cell planning) and linear projections are split across Shamir parties (`t=2, n=4` default; `t=1, n=3` for experimental 72B/106B runs). In `results/e2e_live_benchmarks.md`, Qwen2.5-7B runs across 8 workers (4 parties × 2 pieces) and Qwen2.5-72B / GLM-4.5-Air 106B run across 12 workers capped at 1.5 GiB RAM each.',
      },
      {
        q: 'Is this a crypto / blockchain / token project?',
        a: 'No. No blockchain, no token, no wallet. Just Rust, threshold Shamir secret sharing over F_(2^61-1), BGI-15 DPF-PIR, Freivalds verification, Noise NK links, and plain internal accounting credits (with 0 credits spent inside your own private pool).',
      },
    ],
  },
  {
    id: 'security',
    title: 'Security, Privacy & Verification',
    items: [
      {
        q: 'What is the difference between the Local Private Client and the Hosted /v1 Gateway?',
        a: 'Running the local private client (`latent0 run --local`, local `http://127.0.0.1:8080/v1`, or Desktop) keeps prompts, embeddings, KV cache, non-linearities, and logits strictly on your device — workers see only secret shares. Calling `https://api.latent0.com/v1/chat/completions` (or the website browser demo) executes the client ON OUR GATEWAY SERVER, so the gateway sees plaintext prompts and outputs just like a standard hosted LLM API.',
      },
      {
        q: 'What does Shamir t=2, n=4 actually guarantee (and not guarantee)?',
        a: 'Under Latent0’s convention, t=2, n=4 provides TWO-share privacy and THREE-share reconstruction over F_P (P = 2^61 − 1). Up to 2 colluding workers learn nothing about activations; 3+ colluding workers can reconstruct them. It is NOT FHE. Distinct accounts on an open public network do not cryptographically prove independent real-world entities (Sybil resistance requires private or known-operator pools today).',
      },
      {
        q: 'What does Freivalds verify, and what do signed receipts prove?',
        a: 'Freivalds checks ONLY the outsourced finite-field linear matrix-vector multiplications (`<= 2^-61` cheat pass probability per F_P check under fresh secret client challenges and non-wrapping arithmetic) bound to coordinator-signed weight fingerprints `SHA256(s^T W mod P)`. Non-linearities run locally. Ed25519 receipts prove worker ATTRIBUTION (who returned which digest), NOT mathematical correctness by themselves.',
      },
      {
        q: 'Has Latent0 had an independent security audit?',
        a: 'No. No external cryptographic or systems audit has been completed yet. Do not use Latent0 for regulated or high-stakes secrets without reviewing the code yourself or restricting execution to hardware you solely control. See `/security` and `SECURITY.md` for full details and reproducible fault-injection tests.',
      },
    ],
  },
  {
    id: 'worker',
    title: 'Running a Worker Safely',
    items: [
      {
        q: 'Can remote users execute arbitrary code on my computer if I run a worker?',
        a: 'No arbitrary code execution path exists in the protocol: workers run fixed Rust quantized matrix-vector multiply kernels (`QMatrix`) over Ed25519-signed, SHA-256-verified weight shards (no Python, pickle, or eval). However, as an unaudited native binary, parser/dependency bugs remain a residual risk.',
      },
      {
        q: 'Is the worker sandboxed? Does it open listening ports?',
        a: 'Honest answer: the worker binary does NOT enforce a built-in OS sandbox (seccomp/Landlock) yet — for kernel-level isolation today, wrap it with `systemd-run --user` or a read-only Docker container (copyable commands on `/worker-security`). By default `latent0 contribute` also binds an ephemeral TCP port (`0.0.0.0:0`) for optional LAN direct Noise-NK links; set `LATENT0_AUTO_DIRECT=0` for strictly 100% outbound-only operation.',
      },
      {
        q: 'How do I pause or completely uninstall everything?',
        a: 'Press `Ctrl+C` (or Pause in the Desktop tray) to stop immediately. To remove everything cleanly: run `latent0 contribute --uninstall-service`, delete `~/.local/bin/latent0` (and `latent0-desktop`), and delete `~/.config/latent0` (which contains all keys, config, and downloaded model shards). Full OS-specific commands are on `/worker-security`.',
      },
    ],
  },
  {
    id: 'performance',
    title: 'Performance, Pools & Credits',
    items: [
      {
        q: 'Why are 7B and 72B models slow in the current benchmarks?',
        a: 'Two real bottlenecks: (1) every layer requires 2 (fused) or 4 (unfused) network round trips plus finite-field verification — our new `ring32` fast tier with prefill seed precomputation, compact binary receipts, and dynamic 2-hop WAN chaining cuts Qwen2.5-7B local TTFT by 3.15× (58.6s → 18.6s) and total wall by 2.69× (65.6s → 24.4s) over Shamir, and cuts live WAN 135M traffic by ~80%; and (2) our 72B/106B single-host runs put 143–217 GB of weights across 12 workers capped at 1.5 GiB RAM each on one 30 GiB NVMe host (`~0.01 tok/s`, disk-churn bound). Multi-host RAM-resident 7B/72B WAN speed and physical discrete GPU (`ring32-gpu`) speedups are not yet benchmarked. See `/benchmarks` for all raw numbers.',
      },
      {
        q: 'How do community pools and the 80% contributor credit split work?',
        a: 'Running inference inside your own private pool always costs 0 credits. When paid external public-pool workloads settle, 80% of the settled credit charge goes to the workers that returned client-verified replies (`services/api/src/credits.rs`; anonymous `--public` runs earn 0 credits; credits are internal inference accounting units, not cash). Open-source projects can embed live GitHub README badges (`/community`) so supporters donate idle compute via an OAuth-style consent screen.',
      },
      {
        q: 'What is the current status of the project?',
        a: 'Latent0 is an independently built open-source Rust engineering experiment licensed under GNU AGPLv3 (development began Nov 2026). Operational today: Rust CLI, Linux GPUI tray app, Shamir (`t=2/n=4` & `t=1/n=3`) + Ring32 fast tier (`Z_2^32` + lifted `F_P` Freivalds + compact 0xC2 receipts + prefill seed precomputation + dynamic 2-hop WAN chaining) + exact `u32` WGSL GPU shaders (`ring32-gpu`) + fail-closed `privacy_policy` enforcement (`crypto_only`, `tee_attested`, `any_approved`), 3-party DPF-PIR, private LAN pools, Noise NK transport, and 5 signed models (135M–72B). Still experimental/unverified: physical SEV-SNP silicon attestation, discrete hardware GPU throughput benchmarks, OS worker sandboxing, cryptographic Sybil resistance on public pools, macOS/Windows GUI builds, and an external security audit.',
      },
    ],
  },
];

export default function FaqPage() {
  const [openKey, setOpenKey] = useState('basics-0');

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 920 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 24 }}>
          <div>
            <div className="eyebrow">Technical FAQ &amp; Honest Answers</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>
              Frequently Asked Technical Questions
            </h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '64ch' }}>
              Straight answers on architecture, how Latent0 differs from distributed training and
              local engines, security assumptions, worker safety, benchmarks, and project provenance.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <Link to="/security" className="btn btn-primary btn-sm">
              <ShieldCheck size={14} /> Security Model
            </Link>
            <Link to="/worker-security" className="btn btn-secondary btn-sm">
              Worker Safety
            </Link>
            <Link to="/benchmarks" className="btn btn-secondary btn-sm">
              Benchmarks
            </Link>
          </div>
        </div>

        {/* Category Jump Pills */}
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 24 }}>
          {FAQ_GROUPS.map((g) => (
            <a
              key={g.id}
              href={`#${g.id}`}
              className="btn btn-secondary btn-sm"
              style={{ textDecoration: 'none' }}
            >
              {g.title}
            </a>
          ))}
          <a href="#comparison" className="btn btn-ghost btn-sm" style={{ textDecoration: 'none' }}>
            Comparison Table ↓
          </a>
        </div>

        {/* Collapsible FAQ Groups */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 22, marginBottom: 28 }}>
          {FAQ_GROUPS.map((group) => (
            <div key={group.id} id={group.id} className="card">
              <h2 style={{ fontSize: '1.18rem', margin: '0 0 12px', display: 'flex', alignItems: 'center', gap: 8 }}>
                <HelpCircle size={18} color="var(--purple)" />
                {group.title}
              </h2>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {group.items.map((item, idx) => {
                  const key = `${group.id}-${idx}`;
                  const isOpen = openKey === key;
                  return (
                    <div
                      key={key}
                      className="card-flat"
                      style={{
                        padding: 0,
                        overflow: 'hidden',
                        borderColor: isOpen ? 'var(--purple-border)' : 'var(--border)',
                      }}
                    >
                      <button
                        type="button"
                        aria-expanded={isOpen}
                        onClick={() => setOpenKey(isOpen ? '' : key)}
                        style={{
                          width: '100%',
                          textAlign: 'left',
                          background: isOpen ? 'var(--surface-soft)' : 'transparent',
                          border: 'none',
                          padding: '13px 16px',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'space-between',
                          gap: 12,
                          cursor: 'pointer',
                          color: 'var(--ink)',
                          fontWeight: 600,
                          fontSize: '0.94rem',
                        }}
                      >
                        <span>{item.q}</span>
                        <ChevronDown
                          size={16}
                          color="var(--ink-muted)"
                          style={{
                            flexShrink: 0,
                            transform: isOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                            transition: 'transform 0.16s',
                          }}
                        />
                      </button>
                      {isOpen && (
                        <div
                          style={{
                            padding: '12px 16px 14px',
                            borderTop: '1px solid var(--border)',
                            fontSize: '0.88rem',
                            color: 'var(--ink-muted)',
                            lineHeight: 1.6,
                          }}
                        >
                          {item.a}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        {/* Comparison Table */}
        <div id="comparison" className="card" style={{ marginBottom: 24 }}>
          <div className="eyebrow">Technical Context</div>
          <h2 style={{ fontSize: '1.25rem', margin: '0 0 12px' }}>
            Training a model is not the same as running one
          </h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>System Category</th>
                  <th>How Latent0 Differs (Tradeoffs Included)</th>
                </tr>
              </thead>
              <tbody>
                {COMPARISON_ROWS.map((r) => (
                  <tr key={r.approach}>
                    <td><strong>{r.approach}</strong></td>
                    <td style={{ color: 'var(--ink-muted)', fontSize: '0.85rem' }}>{r.difference}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Deep-link footer */}
        <div className="card-flat" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <span style={{ fontSize: '0.86rem', color: 'var(--ink-muted)' }}>
            Want to audit the implementation directly or open a critique?
          </span>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <Github size={14} /> Source on GitHub (AGPLv3)
            </a>
            <Link to="/try" className="btn btn-secondary btn-sm">
              How One Prompt Runs <ArrowRight size={14} />
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}
