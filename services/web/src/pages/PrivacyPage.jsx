import React from 'react';

export default function PrivacyPage() {
  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 820 }}>
        <div className="eyebrow">Legal</div>
        <h1 className="hero-title" style={{ fontSize: '2.1rem', marginBottom: 12 }}>
          Privacy Policy
        </h1>
        <p style={{ color: 'var(--ink-muted)', marginBottom: 28 }}>
          Effective date: November 29, 2026
        </p>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>1. Scope &amp; system architecture</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              This Privacy Policy describes how Latent0 collects, processes, and stores information
              across the Latent0 hosted control plane (web dashboard, API, coordinator relay, model
              registry, and CDN), the official Latent0 CLI and Desktop applications, and
              contributor worker nodes. Data handling differs significantly depending on whether you
              run inference through the <strong>local private client</strong> or through the{' '}
              <strong>hosted OpenAI-compatible gateway</strong>.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>2. Account, authentication &amp; credential data</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              To create and secure your account, manage compute pools, and authenticate clients and
              workers, Latent0 stores:
            </p>
            <ul style={{ color: 'var(--ink-muted)', marginTop: 8, paddingLeft: 20, lineHeight: 1.6 }}>
              <li>
                <strong>Account identity:</strong> Your email address (for password + 2FA sign-in
                or organization SAML SSO), PBKDF2-HMAC-SHA256 password hash, TOTP 2FA secret,
                generated account UUID, and pool membership roles.
              </li>
              <li>
                <strong>Credentials &amp; hashes:</strong> One-way SHA-256 digests of account user
                tokens (<code>l0_user_*</code>), pool API keys (<code>l0_api_*</code>), worker
                credentials (<code>l0_wrk_*</code>), and temporary login challenges. Built-in pool
                contribution keys (<code>l0_pcontrib_*</code>) are stored so authorized pool
                managers can copy or rotate them from the pool dashboard.
              </li>
              <li>
                <strong>Cryptographic node keys:</strong> Ed25519 worker signing public keys and
                Noise NK static public keys used to authenticate worker receipts and encrypted
                client-to-worker channels.
              </li>
            </ul>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>3. Inference prompts, activations &amp; metadata</h2>
            <ul style={{ color: 'var(--ink-muted)', marginTop: 6, paddingLeft: 20, lineHeight: 1.6 }}>
              <li>
                <strong>Local Private Client (CLI, Desktop, SDK):</strong> Your plaintext prompt,
                tokenizer, embeddings, KV cache, RMSNorm, RoPE, softmax, and SiLU computations
                remain on your device. Outsourced linear layers run on fresh secret shares over
                operator-distinct workers via pinned Noise NK links — either Shamir secret sharing
                over <code>F_p</code> (<code>p = 2⁶¹−1</code>; <code>t=2, n=4</code> or{' '}
                <code>t=1, n=3</code>) or 2-party additive <code>ring32</code> /{' '}
                <code>ring32-gpu</code> sharing over <code>Z_(2³²)</code> checked with lifted{' '}
                <code>F_p</code> Freivalds verification (1-party mode permitted strictly on your own
                account or private pool). Confidentiality of activations relies on non-collusion
                below the sharing threshold, or on independently verified hardware TEE attestation
                when explicitly permitted by your <code>privacy_policy</code>.
              </li>
              <li>
                <strong>Hosted Gateway (<code>/v1/chat/completions</code>):</strong> When you call
                the hosted OpenAI-compatible endpoint directly instead of running the local client,
                our gateway executes the client protocol on your behalf and processes your request
                content and generated output in memory to fulfill the request. Use the local private
                client whenever you require prompt confidentiality from the hosted gateway.
              </li>
              <li>
                <strong>Operational metadata:</strong> In both local and hosted modes, the control
                plane processes operational metadata required to schedule, verify, and bill sessions,
                including requested model ID, pool ID, routing mode, approximate token counts,
                timestamps, latency/RTT measurements, Freivalds verification outcomes, and signed
                worker receipts. Public model weights and shard manifests are non-confidential.
              </li>
            </ul>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>4. Pools, workers &amp; network telemetry</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              When you enroll a machine via the CLI or Desktop app, Latent0 records worker IDs,
              display names, primary and connected pool authorizations, hardware capabilities (CPU
              architecture/ISA, threads, RAM/VRAM/disk cache budgets, GPU backend, supported
              cryptographic protocols, and claimed vs independently verified TEE attestation status),
              software version, heartbeat
              timestamps, reputation/verification scores, and optional RFC1918 local LAN address
              hints (shared strictly within the same pool to enable direct zero-STUN LAN links).
              The coordinator&apos;s adaptive residency planner aggregates historical request demand
              per model, region, and pool to preload warm shards; it never stores prompt text. Public
              statistics pages (<code>/stats</code>) display only coarse anonymous aggregates without
              worker identifiers, IP addresses, or account emails.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>5. Credits, ledger &amp; contributor payouts</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Latent0 maintains an idempotent per-pool credit ledger recording reservations,
              settlements, cross-pool transfers, and contributor credit earnings from verified
              public-network jobs. If you configure contributor payouts, we store the payout details
              you provide (account holder name, IBAN, optional BIC/SWIFT, and bank name) to process
              settlements and satisfy accounting and tax compliance obligations.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>6. Local storage, cookies &amp; client files</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              The web dashboard stores your active session token in browser{' '}
              <code>localStorage</code> solely to maintain your signed-in session. We do not embed
              third-party advertising networks or cross-site tracking pixels. The CLI and Desktop
              applications store local preferences, Ed25519 worker identity keys, exposure and
              checkpoint ledgers, and content-addressed signed model shard caches on your local
              machine.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>7. Retention, controls &amp; deletion</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Passwordless login challenges expire automatically after 15 minutes. You can revoke
              API keys, rotate pool contribution keys, remove pool members, revoke cross-pool grants,
              stop or unenroll workers, and sign out at any time from your dashboard. We retain
              account, audit, verification, and financial ledger records for as long as your account
              is active or as necessary to prevent abuse, resolve disputes, maintain billing
              integrity, and comply with applicable law.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
