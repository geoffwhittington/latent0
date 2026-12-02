import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  CheckCircle2,
  FlaskConical,
  Github,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Terminal,
} from 'lucide-react';

const GUARANTEES_TABLE = [
  {
    area: 'Shamir privacy threshold (t=2, n=4 or t=1, n=3)',
    guarantee:
      'Threshold privacy over F_P (P = 2^61 − 1): t=2, n=4 gives two-share privacy and three-share reconstruction; t=1, n=3 gives one-share privacy and two-share reconstruction.',
    doesNot:
      't+1 colluding operators can reconstruct activations. Not FHE. Seed-compressed shares rely on ChaCha20 (set LATENT0_SS_FULL_SHARES=1 for full IT vector shares).',
    source: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/src/ss.rs',
    sourceLabel: 'ss.rs',
  },
  {
    area: 'Ring32 fast tier (n=2 additive over Z_2^32)',
    guarantee:
      '2-party additive secret sharing over Z_(2^32) with AVX2 vpmaddwd, lifted F_P (P = 2^61 − 1) Freivalds checks (<= 2^-61 cheat pass probability, including wraparound detection), compact 0xC2 binary Ed25519 receipts, and prefill/decode seed precomputation.',
    doesNot:
      '2-of-2 collusion recovers activations (1-party privacy vs t=2 for Shamir n=4). Optional dynamic 2-hop WAN chaining (RING64_CHAIN_CMD) activates only on unfused decode rounds when pure network RTT >= 40 ms.',
    source: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-kernel/src/ring32.rs',
    sourceLabel: 'ring32.rs',
  },
  {
    area: 'Client-aided private GPU (ring32-gpu)',
    guarantee:
      'Untrusted consumer GPUs (NVIDIA Vulkan, AMD Vulkan/ROCm, Apple Metal) evaluate exact u32 WGSL matmuls on masked shares W·(x+r) mod 2^32 with zero floating-point approximation; outputs are checked with lifted F_P Freivalds.',
    doesNot:
      '2-party non-collusion assumption (same as ring32). Bit-exact parity verified on Vulkan (llvmpipe); discrete hardware GPU wall-time throughput has not been benchmarked yet.',
    source: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-gpu/src/lib.rs',
    sourceLabel: 'latent0-gpu',
  },
  {
    area: 'Per-worker / per-shard TEE & fail-closed policies',
    guarantee:
      'TEE is a per-worker capability, never trusted from self-reports. AMD SEV-SNP verification checks pinned ARK→ASK→VCEK→Report chains, DEBUG=0, and Noise NK key + nonce binding (strictly CPU INT8, tee_gpu_offload: false). Fail-closed privacy_policy (crypto_only, tee_attested, any_approved) rejects contradictory placements with HTTP 400.',
    doesNot:
      'NOT YET VERIFIED ON PHYSICAL SEV-SNP SILICON (implementation & strict API rejection of unattested workers are unit/E2E tested; hardware enclave runs are pending real SEV-SNP hardware).',
    source: 'https://github.com/latent0ai/latent0/blob/main/docs/ADAPTIVE_EXECUTION.md',
    sourceLabel: 'ADAPTIVE_EXECUTION.md',
  },
  {
    area: 'Operator non-collusion & Sybil limits',
    guarantee:
      'Scheduler never assigns two shares of one session to the same authenticated operator account on the public pool.',
    doesNot:
      'Distinct public accounts do NOT cryptographically prove independent real-world entities (/stats reports operator_independence_verified: false). Guaranteed isolation requires private or known-operator pools.',
    source: 'https://github.com/latent0ai/latent0/blob/main/services/api/src/scheduler.rs',
    sourceLabel: 'scheduler.rs',
  },
  {
    area: '3-party DPF-PIR embeddings',
    guarantee:
      'Clients fetch embeddings privately with 0 B local model weights downloaded.',
    doesNot:
      'Colluding embedding servers beyond threshold can recover queried token indices; sequence length and model ID remain visible.',
    source: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/lightweight_client.rs',
    sourceLabel: 'lightweight_client.rs',
  },
  {
    area: 'Freivalds linear verification',
    guarantee:
      'Verifies outsourced finite-field matrix-vector multiplications y = W·x mod P. Under fresh independent secret challenges and non-wrapping arithmetic (|W_q x_q| < P/2), a tampered reply passes a single F_P check with probability <= 1/P ≈ 2^-61.',
    doesNot:
      'Checks linear projections only (non-linearities stay local on the client). Breaks if challenge vector r leaks to workers (verified by our positive-control test).',
    source: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/src/dist_fv.rs',
    sourceLabel: 'dist_fv.rs',
  },
  {
    area: 'Weight fingerprints & adaptive collusion',
    guarantee:
      'Distributed Freivalds binds checks to Ed25519-signed manifests and coordinator-signed per-tensor weight fingerprints SHA256(s^T W mod P), catching non-adaptive wrong-weight substitution even across all n workers.',
    doesNot:
      'Does NOT defeat adaptive n-of-n collusion deliberately forging W’ to collide with the public fingerprint (use --verify-mode centralized or future succinct PCS/FRI proofs).',
    source: 'https://github.com/latent0ai/latent0/blob/main/SECURITY.md',
    sourceLabel: 'SECURITY.md',
  },
  {
    area: 'Ed25519 signed receipts',
    guarantee:
      'Cryptographically binds a worker key to (job_id, round, layer, blake3(payload)) for cheater quarantine and credit settlement.',
    doesNot:
      'Receipts establish ATTRIBUTION, NOT CORRECTNESS. A worker can validly sign a wrong result — correctness comes from Freivalds + weight binding.',
    source: 'https://github.com/latent0ai/latent0/tree/main/crates/latent0-verify/src',
    sourceLabel: 'latent0-verify',
  },
  {
    area: 'Legacy research crate (Experiment 1)',
    guarantee:
      'Production runs Shamir + Freivalds; Experiment 1 is never used in production.',
    doesNot:
      'crates/latent0-research (keyed orthogonal transforms) is NOT cryptographically secure — broken by Gram-matrix attack B1 and key recovery D2 (documented in results/REPORT.md).',
    source: 'https://github.com/latent0ai/latent0/blob/main/results/REPORT.md',
    sourceLabel: 'REPORT.md',
  },
];

const FAULT_INJECTION_RESULTS = [
  {
    attack: 'Modified model weights (valid Ed25519 receipts)',
    observed: 'Caught by Freivalds on first active round; worker blocked & replaced (6.3 s cold cache preload); bit-identical honest logits recovered.',
    test: 'definition_of_done_cold_warm_and_malicious_weights',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/verified.rs#L170',
  },
  {
    attack: '2,000 randomized wrong outputs on real 576×576 tensor',
    observed: 'Full-field r: 0 / 2,000 accepted (<= 1/P). Weak {0,1} control: 985 / 2,000. Known-r control: null-space forgery accepted (proving r secrecy).',
    test: 'freivalds_false_acceptance_trials',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/verified.rs#L522',
  },
  {
    attack: 'Two conflicting bad workers (n=4, t=2) or bad sharded cell',
    observed: 'Both bad workers attributed per-party; cheating cell pinned & replaced alone; honest logits preserved.',
    test: 'malicious_workers_are_rejected_and_replaced',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/verified.rs#L214',
  },
  {
    attack: 'Corrupted DPF-PIR reply or forged dist_fv preprocessing share',
    observed: 'Rejected immediately; cheating party attributed and excluded.',
    test: 'dpf_pir_end_to_end_exact_and_malicious_rejected',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/lightweight_client.rs#L113',
  },
  {
    attack: 'Replayed receipt, altered job_id, or corrupted CDN shard',
    observed: 'Rejected before execution ("attempt id mismatch", "signature invalid", "does not match signed digest").',
    test: 'manifests_are_canonical_signed_and_tamper_evident',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/verified.rs#L423',
  },
  {
    attack: 'Ring32 single-share embedding inversion, Z_2^32 wraparound, & tampered 2-hop / hybrid shards',
    observed: 'Single Ring32 share is uniform mod 2^32 (defeats embedding inversion); wraparound & tampered replies caught immediately by lifted F_P Freivalds across Ring32, 2-hop WAN chaining, and hybrid TEE+Ring32 shard boundaries.',
    test: 'ring32 (5/5 adversarial tests)',
    file: 'https://github.com/latent0ai/latent0/blob/main/crates/latent0-engine/tests/ring32.rs',
  },
];

export default function SecurityTrustPage() {
  const [tab, setTab] = useState('guarantees');

  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 980 }}>
        {/* Header */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 22 }}>
          <div>
            <div className="eyebrow">Technical Trust &amp; Limitations</div>
            <h1 className="hero-title" style={{ marginBottom: 8 }}>
              What Latent0 Guarantees — and What It Doesn&apos;t
            </h1>
            <p className="lead" style={{ marginBottom: 0, maxWidth: '68ch' }}>
              Exact mathematical assumptions, failure boundaries, and reproducible adversarial tests
              linked straight to source.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <a
              href="https://github.com/latent0ai/latent0/blob/main/SECURITY.md"
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-primary btn-sm"
            >
              <Github size={14} /> SECURITY.md
            </a>
            <Link to="/worker-security" className="btn btn-secondary btn-sm">
              Before You Run a Worker
            </Link>
          </div>
        </div>

        {/* Audit Status Banner */}
        <div
          className="card-flat"
          style={{
            marginBottom: 18,
            borderColor: 'rgba(245, 158, 11, 0.5)',
            background: 'rgba(245, 158, 11, 0.06)',
            display: 'flex',
            alignItems: 'flex-start',
            gap: 10,
          }}
        >
          <ShieldAlert size={19} color="var(--amber)" style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ fontSize: '0.87rem', color: 'var(--ink-muted)', lineHeight: 1.55 }}>
            <strong style={{ color: 'var(--ink)' }}>Not yet externally audited:</strong> No
            independent cryptographic or systems audit has been completed. Do not rely on Latent0
            for regulated or high-stakes secrets without auditing the code yourself or restricting
            execution to hardware you solely control.
          </div>
        </div>

        {/* Local vs Hosted Matrix */}
        <div className="card" style={{ marginBottom: 20 }}>
          <h2 style={{ fontSize: '1.14rem', margin: '0 0 10px', display: 'flex', alignItems: 'center', gap: 8 }}>
            <Lock size={17} color="var(--purple)" /> Local Private Client vs. Hosted <code>/v1</code> Gateway
          </h2>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Mode</th>
                  <th>Endpoint</th>
                  <th>Who Sees Plaintext Prompts?</th>
                  <th>Who Sees Secret Shares?</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td><strong>Local Private Client</strong> (<code>latent0 run</code>, local server, Desktop)</td>
                  <td className="mono">http://127.0.0.1:8080/v1</td>
                  <td><strong style={{ color: 'var(--mint)' }}>Only your device</strong></td>
                  <td>Workers only (privacy while &le; t collude)</td>
                </tr>
                <tr>
                  <td><strong>Hosted <code>/v1</code> Gateway</strong> (<code>api.latent0.com</code>, web demo)</td>
                  <td className="mono">https://api.latent0.com/v1</td>
                  <td><strong style={{ color: 'var(--amber)' }}>Hosted gateway operator</strong> (not E2E private from gateway)</td>
                  <td>Workers only</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        {/* Tab Switcher */}
        <div className="tabs" role="tablist" aria-label="Security details" style={{ marginBottom: 16 }}>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'guarantees'}
            className={`tab-btn${tab === 'guarantees' ? ' active' : ''}`}
            onClick={() => setTab('guarantees')}
          >
            <ShieldCheck size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Guarantees &amp; Assumptions
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'faults'}
            className={`tab-btn${tab === 'faults' ? ' active' : ''}`}
            onClick={() => setTab('faults')}
          >
            <FlaskConical size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Fault-Injection Tests
          </button>
        </div>

        {tab === 'guarantees' ? (
          <div className="card" style={{ marginBottom: 20 }}>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Mechanism</th>
                    <th>What It Establishes</th>
                    <th>Limitations &amp; Assumptions</th>
                    <th>Source</th>
                  </tr>
                </thead>
                <tbody>
                  {GUARANTEES_TABLE.map((row) => (
                    <tr key={row.area}>
                      <td><strong>{row.area}</strong></td>
                      <td style={{ fontSize: '0.83rem' }}>{row.guarantee}</td>
                      <td style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>{row.doesNot}</td>
                      <td className="mono" style={{ fontSize: '0.76rem' }}>
                        <a href={row.source} target="_blank" rel="noopener noreferrer">{row.sourceLabel}</a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        ) : (
          <div className="card" style={{ marginBottom: 20 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10, marginBottom: 12 }}>
              <h2 style={{ fontSize: '1.14rem', margin: 0 }}>Real Adversarial &amp; Fault-Injection Outcomes</h2>
              <a
                href="https://github.com/latent0ai/latent0/blob/main/results/experiment6.md"
                target="_blank"
                rel="noopener noreferrer"
                className="btn btn-secondary btn-sm"
              >
                results/experiment6.md →
              </a>
            </div>
            <div className="table-wrap" style={{ marginBottom: 14 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Injected Fault</th>
                    <th>Observed Outcome</th>
                    <th>Test</th>
                  </tr>
                </thead>
                <tbody>
                  {FAULT_INJECTION_RESULTS.map((f) => (
                    <tr key={f.attack}>
                      <td><strong>{f.attack}</strong></td>
                      <td style={{ fontSize: '0.82rem', color: 'var(--ink-muted)' }}>{f.observed}</td>
                      <td className="mono" style={{ fontSize: '0.75rem' }}>
                        <a href={f.file} target="_blank" rel="noopener noreferrer">{f.test}</a>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card-flat" style={{ background: 'var(--surface-soft)' }}>
              <div style={{ fontSize: '0.76rem', fontWeight: 700, textTransform: 'uppercase', color: 'var(--ink-muted)', marginBottom: 6 }}>
                <Terminal size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} /> Reproduce locally
              </div>
              <pre className="code-block" style={{ margin: 0, fontSize: '0.78rem' }}>{`cargo test --release -p latent0-engine --test verified freivalds_false_acceptance_trials -- --nocapture
cargo test --release -p latent0-engine --test verified malicious_workers_are_rejected_and_replaced -- --nocapture
cargo test --release -p latent0-engine --test ring32 -- --nocapture
cargo test --release -p latent0-engine --test lightweight_client -- --nocapture`}</pre>
            </div>
          </div>
        )}

        <div className="card-flat" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <span style={{ fontSize: '0.84rem', color: 'var(--ink-muted)' }}>
            <CheckCircle2 size={14} color="var(--mint)" style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Report vulnerabilities privately to <strong>security@latent0.com</strong> or via GitHub Security Advisories.
          </span>
          <Link to="/worker-security" className="btn btn-primary btn-sm">
            Before You Run a Worker <ArrowRight size={14} />
          </Link>
        </div>
      </div>
    </section>
  );
}
