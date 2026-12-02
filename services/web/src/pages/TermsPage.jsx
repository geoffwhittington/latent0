import React from 'react';

export default function TermsPage() {
  return (
    <section className="section">
      <div className="container" style={{ maxWidth: 820 }}>
        <div className="eyebrow">Legal</div>
        <h1 className="hero-title" style={{ fontSize: '2.1rem', marginBottom: 12 }}>
          Terms of Service
        </h1>
        <p style={{ color: 'var(--ink-muted)', marginBottom: 28 }}>
          Effective date: November 30, 2026
        </p>

        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>1. The Latent0 service &amp; AGPLv3 open-source license</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Latent0 operates a distributed AI inference platform comprising a hosted control plane
              (API, coordinator relay, model registry, web dashboard, and CDN), native CLI and
              Desktop clients, and a contributor compute network. The Latent0 source code is open
              source under the{' '}
              <strong>GNU Affero General Public License v3.0 (AGPL-3.0-only)</strong>, available at{' '}
              <a
                href="https://github.com/latent0ai/latent0"
                target="_blank"
                rel="noopener noreferrer"
              >
                github.com/latent0ai/latent0
              </a>
              . Nothing in these Terms restricts your rights under the GNU AGPLv3 to inspect,
              compile, modify, or redistribute the software, provided you comply with the license
              (including AGPLv3 Section 13 network source-code disclosure obligations). These Terms
              govern your access to the hosted <code>latent0.com</code> control plane, public
              network participation, and Latent0 trademarks; when connecting to the hosted public
              network, workers must adhere to protocol verification, integrity, and anti-abuse rules.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>2. Accounts, credentials &amp; key security</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              You are responsible for safeguarding your account user tokens (<code>l0_user_*</code>),
              pool API/inference keys (<code>l0_api_*</code>), and pool contribution keys (
              <code>l0_pcontrib_*</code>), as well as all activity, inference usage, and credit
              charges incurred under them. Rotate or revoke any compromised key immediately from the
              pool dashboard.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>3. Compute pools, roles, routing &amp; grants</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Compute pools are the primary administrative, policy, and credit-accounting boundary on
              Latent0. Pool owners and administrators control member access and roles (
              <code>owner</code>, <code>administrator</code>, <code>operator</code>,{' '}
              <code>developer</code>, <code>viewer</code>), enabled models, routing modes,
              outbound public overflow (<code>public_network_enabled</code>), inbound public serving
              (<code>allow_public_serving</code>), daily external spend caps, and bilateral
              non-transitive cross-pool grants. Pool-level policies govern worker participation and
              cannot be overridden by CLI or Desktop flags.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>4. Confidentiality model, verification scope &amp; user responsibilities</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              <strong>Local Private Client vs. Hosted Gateway:</strong> End-to-end prompt
              confidentiality applies <em>only</em> when you run the Latent0 client locally (CLI,
              local server at <code>127.0.0.1:8080/v1</code>, or Desktop). Calling the hosted{' '}
              <code>https://api.latent0.com/v1/chat/completions</code> gateway places the client on
              our server, meaning the gateway sees plaintext prompts and responses (workers still
              receive only secret shares). In local private-client mode, outsourced linear layers
              execute over secret shares across operator-distinct workers via pinned Noise NK
              channels — either Shamir shares in <code>F_P</code> (<code>P = 2⁶¹−1</code>) or
              2-party additive <code>ring32</code> / <code>ring32-gpu</code> shares in{' '}
              <code>Z_(2³²)</code> — or inside independently attested hardware TEEs when explicitly
              permitted by your <code>privacy_policy</code>. Randomized Freivalds checks over{' '}
              <code>F_P</code> verify those outsourced linear projections (soundness failure ≤{' '}
              <code>1/P ≈ 2⁻⁶¹</code> per check under independently sampled secret challenges and
              non-wrapping finite-field arithmetic), bound to coordinator-signed weight manifests
              and per-tensor fingerprints; Ed25519-signed receipts provide cryptographic attribution
              and non-repudiation for quarantine and settlement rather than proving correctness on
              their own. You acknowledge that activation confidentiality relies on non-collusion
              below the sharing threshold (or hardware enclave attestation where selected) and that
              operational metadata (model ID, token counts, timing) remains visible to the control
              plane.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>5. Contributors, verification, quarantine &amp; credits</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Contributor worker nodes connecting to the hosted public network must run
              protocol-compliant Latent0 worker software, execute assigned model shards honestly,
              and pass Freivalds verification and signed-receipt attribution checks. Workers
              returning tampered or invalid results are automatically quarantined, penalized in
              reputation, and ineligible for credit settlement. Own-pool inference neither spends
              nor earns credits. For verified public-network inference, 80% of settled credit
              charges are distributed to contributing workers&apos; accounts in proportion to
              verified replies (subject to anchor weighting and a 20% network fee). Anonymous{' '}
              <code>--public</code> contribution without a signed-in account or token is permitted
              on a volunteer basis and cannot earn credits. Where fiat payouts are enabled,
              contributors are solely responsible for accurate payout information and all applicable
              taxes.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>6. Community pools &amp; compute donations</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              When you authorize your pool or device to contribute idle compute to a community or
              third-party pool, the scheduler prioritizes your own pool first and allocates spare
              idle capacity to connected pools. You may revoke any community contribution or
              cross-pool grant at any time from your dashboard or by disconnecting your worker.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>7. Acceptable use &amp; network integrity</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              You may not use Latent0 to violate any applicable law, abuse or disrupt the
              coordinator/API/worker network, bypass rate limits or spend caps, create multiple
              colluding operator accounts (Sybil attacks) to defeat operator-independence guarantees,
              attempt to reconstruct or extract other users&apos; secret shares or prompts, forge
              receipts or shard digests, or interfere with other users&apos; workloads.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>8. Signed updates &amp; version compatibility</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Official worker binaries support optional Ed25519-verified automatic upgrades (which
              you may disable via <code>--no-auto-upgrade</code> or Desktop settings). To protect
              protocol integrity, the coordinator may refuse connections from deprecated, unverified,
              or incompatible worker versions.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>9. Third-party models &amp; generated outputs</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Third-party AI models registered in the Latent0 catalog remain subject to their
              respective upstream licenses and usage restrictions. AI-generated outputs are
              probabilistic and may be inaccurate, incomplete, or inappropriate; you are solely
              responsible for reviewing and validating outputs before relying on them.
            </p>
          </div>

          <div>
            <h2 style={{ fontSize: '1.15rem', marginBottom: 6 }}>10. Availability, liability &amp; termination</h2>
            <p style={{ margin: 0, color: 'var(--ink-muted)' }}>
              Latent0 is provided on an &ldquo;as is&rdquo; and &ldquo;as available&rdquo; basis
              without warranties of any kind, whether express, implied, or statutory, including
              uninterrupted availability, accuracy, or fitness for a particular purpose. To the
              maximum extent permitted by law, Latent0 is not liable for indirect, incidental,
              special, consequential, or lost-profit damages arising out of or related to your use of
              the service. We may suspend or terminate accounts, pools, API keys, or workers that
              violate these Terms or pose a security or stability risk to the network. Continued use
              of Latent0 following updates to these Terms constitutes acceptance of the revised Terms.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
