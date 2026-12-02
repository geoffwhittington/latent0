# Latent0 — Distributed Private AI Compute Network

**Domain:** latent0.com  
**Status:** Long-term product vision  
**Implementation language:** Rust  
**Initial target:** OpenAI-compatible inference API  
**Core concept:** A decentralized marketplace for AI computation on untrusted hardware.

## 1. Vision

Latent0 is a distributed AI inference network where anyone can contribute computing resources and anyone can submit AI workloads.

Instead of relying on centralized GPU datacenters, Latent0 distributes inference jobs across independent workers running on personal computers, workstations, servers, and eventually dedicated GPU clusters.

The defining ambition is that workers can process requests without accessing their underlying private content.

A developer should be able to configure an existing AI application, such as OpenCode, to use Latent0 as an OpenAI-compatible API provider.

From the application's perspective, Latent0 behaves like a normal AI inference service.

Behind the API, requests are scheduled across independently operated workers.

The long-term objective is to make distributed private inference practical on ordinary, untrusted hardware without requiring specialized trusted execution environments.

This confidentiality property remains a research objective. The initial keyed latent-space approach does not yet provide a proven cryptographic security guarantee.

---

## 2. The end-user experience

The user configures an AI application once.

For example, an OpenAI-compatible client uses:

```text
Base URL: https://api.latent0.com/v1
API Key: <user-api-key>
Model: latent0/auto
```

The user can then interact with the application normally.

For OpenCode, this means:

- Asking questions
- Writing and modifying code
- Running multi-step agent workflows
- Using tool calls
- Processing long conversations
- Streaming generated responses

The user should not need to know which physical machine performs the inference.

Latent0 handles model selection, worker discovery, scheduling, execution, verification, and result delivery.

### Example API request

```bash
curl https://api.latent0.com/v1/chat/completions \
  -H "Authorization: Bearer $LATENT0_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "latent0/auto",
    "messages": [
      {
        "role": "user",
        "content": "Explain this Rust compiler error."
      }
    ],
    "stream": true
  }'
```

The request enters the Latent0 network, is assigned to an available worker, and returns through the same API connection.

The client does not interact directly with workers unless an optional peer-to-peer mode is enabled.

---

## 3. High-level architecture

```text
                     AI APPLICATIONS
                 OpenCode / SDKs / Agents
                           |
                           |
                  OpenAI-Compatible API
                           |
                           v
                 +--------------------+
                 |   LATENT0 GATEWAY  |
                 |                    |
                 | Authentication     |
                 | Model routing      |
                 | Request validation |
                 | Usage accounting   |
                 | Streaming          |
                 +--------------------+
                           |
                           v
                 +--------------------+
                 |   JOB SCHEDULER    |
                 |                    |
                 | Worker discovery   |
                 | Capability matching|
                 | Job allocation     |
                 | Timeouts/retries   |
                 | Result validation  |
                 +--------------------+
                           |
             +-------------+-------------+
             |             |             |
             v             v             v
        +---------+   +---------+   +---------+
        | WORKER A|   | WORKER B|   | WORKER C|
        |         |   |         |   |         |
        | CPU     |   | GPU     |   | GPU     |
        | 8 GB    |   | 24 GB   |   | 80 GB   |
        +---------+   +---------+   +---------+
             |             |             |
             +-------------+-------------+
                           |
                           v
                    RESULT DELIVERY
                           |
                           v
                     AI APPLICATION
```

The gateway and scheduler may initially be centralized.

The worker network is distributed.

The architecture should allow scheduling and discovery to become more decentralized later without changing the external API.

---

## 4. Core design principles

### 4.1 OpenAI compatibility

Existing AI clients should work without custom integrations wherever possible.

The public API must follow OpenAI-compatible request and response structures.

### 4.2 Untrusted workers

Workers are not assumed to be honest.

They may inspect their own memory, modify execution, submit incorrect results, disconnect, or attempt to recover private information.

### 4.3 Privacy by design

The desired end state is that workers cannot recover the original prompt or generated output.

The system must distinguish between:

- Transport encryption
- Keyed latent obfuscation
- Confidential execution
- Cryptographically private computation

These are not equivalent security guarantees.

### 4.4 Hardware independence

The network should support:

- Consumer CPUs
- Consumer GPUs
- Workstations
- Dedicated inference servers
- Multi-GPU systems

Different worker classes should advertise their actual capabilities.

### 4.5 Model independence

Latent0 should eventually support multiple model architectures and sizes.

The network should not depend permanently on one model or transformation technique.

### 4.6 Verifiable work

The network must have mechanisms to detect incorrect or fraudulent results.

Worker identity alone is insufficient to establish correctness.

### 4.7 Economic efficiency

Jobs must be priced and scheduled according to actual compute costs.

Privacy overhead must be measurable and economically justified.

---

## 5. Request lifecycle

A typical inference request follows this sequence.

### Step 1 — Client submits request

An application sends an OpenAI-compatible request to Latent0.

The gateway authenticates the client, validates the request, and determines the requested model and capabilities.

### Step 2 — Privacy preparation

The system applies the confidentiality mechanism selected for the job.

For keyed latent inference, trusted client-side preparation may be required.

A normal OpenAI-compatible client does not perform such preparation itself. Therefore, the gateway must either be explicitly trusted with plaintext or the client must use a Latent0-compatible local adapter.

A gateway that receives ordinary plaintext requests cannot truthfully provide end-to-end confidentiality from the gateway itself.

### Step 3 — Job creation

Latent0 creates a job containing:

- Job identifier
- Model identifier
- Model version
- Required hardware capabilities
- Input representation
- Privacy mode
- Context length
- Maximum output tokens
- Streaming requirements
- Deadline
- Pricing information
- Verification requirements

### Step 4 — Worker selection

The scheduler finds a compatible worker.

Selection factors include:

- Available memory
- Model availability
- Compute performance
- Current load
- Historical reliability
- Network latency
- Price
- Supported privacy mechanism
- Required verification level

### Step 5 — Execution

The worker processes the request.

For protected inference, it must not need access to the private decryption key.

If generation requires client-side token selection, the execution protocol must support repeated interactions between requester and worker.

### Step 6 — Result verification

Latent0 validates the result according to the job's verification policy.

Possible mechanisms include:

- Redundant execution
- Randomized verification tasks
- Deterministic result comparison
- Trusted execution attestation
- Cryptographic proofs where practical

No single mechanism should be assumed sufficient for every workload.

### Step 7 — Response delivery

The gateway returns the result using the OpenAI-compatible response format.

Streaming requests should receive incremental responses when the selected execution protocol supports them.

### Step 8 — Settlement

The network records completed work and calculates worker compensation.

Workers are paid for accepted work according to the applicable pricing and verification rules.

---

## 6. OpenAI-compatible API

The public API should initially support the following endpoints.

| Endpoint | Purpose |
|---|---|
| `GET /v1/models` | List available models |
| `POST /v1/chat/completions` | Chat and agent inference |
| `POST /v1/completions` | Legacy text completion, if needed |
| `POST /v1/embeddings` | Embedding generation |
| `GET /v1/usage` | Latent0-specific usage reporting |

Long-term compatibility should include the Responses API where needed by supported clients.

### Chat completions

Support:

- System, developer, user and assistant messages
- Multi-turn conversations
- Streaming and non-streaming responses
- Temperature
- Top-p
- Maximum output tokens
- Stop sequences
- Tool definitions
- Tool calls
- Tool-call results
- Structured JSON outputs
- Usage accounting
- Model selection

The exact compatibility requirements should be tested against real client applications.

### Tool calling

Tool calling is essential for agentic workflows.

A worker generates a tool-call request using the standard OpenAI-compatible format.

The client application executes the tool locally or through its configured environment.

The tool result is submitted as a subsequent inference request.

Latent0 does not automatically execute arbitrary client tools.

The network must preserve tool-call identifiers and conversation state.

### Streaming

Support server-sent events compatible with OpenAI-style streaming.

The gateway must translate worker execution events into the expected stream format.

Streaming must account for:

- Worker startup delays
- Token-generation latency
- Worker disconnections
- Request cancellation
- Partial responses
- Timeout handling
- Billing for partially completed jobs

A worker should normally retain a multi-token generation session rather than requiring a new worker allocation for every token.

---

## 7. Model routing

Latent0 should expose both specific models and an automatic model selector.

Examples:

```text
latent0/auto
latent0/fast
latent0/code
latent0/reasoning
latent0/smollm2-135m
```

The exact names and available models may change.

### Automatic routing

For `latent0/auto`, the scheduler chooses a model based on:

- Request type
- Required capabilities
- Context length
- Expected quality
- Latency target
- Available compute
- Price constraints
- Privacy requirements

A coding agent may require stronger models and reliable tool calling.

A simple classification task may run on a smaller CPU model.

Model routing must not silently select a model lacking required capabilities.

---

## 8. Worker software

Workers run a lightweight Rust executable.

Example:

```bash
latent0 worker start
```

The worker connects to the network and advertises its capabilities.

Example:

```text
LATENT0 WORKER

Worker ID: worker-7f2a
Device: NVIDIA RTX 4090
VRAM: 24 GB
System RAM: 64 GB

Available models:
  - model-a
  - model-b

Privacy modes:
  - transformed-latent

Status: AVAILABLE

Waiting for jobs...
```

Workers should be able to configure:

- Maximum CPU usage
- Maximum GPU usage
- Maximum RAM
- Maximum VRAM
- Accepted model families
- Minimum job price
- Maximum concurrent jobs
- Network bandwidth limits
- Availability schedule

The worker should download supported model weights automatically.

Model files should be cached locally.

Worker software must validate all incoming jobs and enforce resource limits.

Because jobs originate from untrusted network participants, workers must not execute arbitrary submitted code by default.

---

## 9. Worker registration and identity

Every worker needs a persistent identity.

The network should support:

- Worker registration
- Public-key identity
- Signed job claims
- Signed completion receipts
- Worker reputation
- Capability declarations
- Key rotation
- Revocation

LukuID could eventually provide the identity and signing infrastructure.

However, the first Latent0 implementation should not depend on LukuID.

Identity and attestation should be replaceable components.

A signed receipt proves that a worker signed a statement. It does not prove that the model computation was correct.

---

## 10. Privacy architecture

Privacy is the central research challenge.

Latent0 should support multiple privacy modes with explicit guarantees.

### Mode A — Standard inference

The worker receives ordinary model inputs.

This is useful for establishing the network and testing scheduling economics.

It provides no confidentiality against the worker.

### Mode B — Keyed latent transformation

The requester transforms model representations using a private key.

The worker receives transformed inputs and a compatible transformed model.

The requester reverses the output.

This is the initial Latent0 research direction.

Important unresolved problems:

- Public model weights may reveal the transformation.
- Token identities may be recoverable.
- Latent geometry may leak semantic information.
- Each requester may require separate transformed weights.
- Autoregressive generation may require requester participation for every token.
- Different model architectures may require different transformations.

This mode must remain labeled experimental until its security properties are established.

### Mode C — Trusted execution

Workers execute inference inside a supported trusted execution environment.

Remote attestation can help requesters establish which software is running inside the protected environment.

This approach requires compatible hardware and trust in the hardware security model.

### Mode D — Cryptographic private inference

Use techniques such as:

- Fully homomorphic encryption
- Secure multiparty computation
- Secret sharing
- Verifiable computation

These approaches may provide stronger security guarantees but can introduce substantial overhead.

### Privacy policy

The API must expose the actual privacy mode.

It must never silently downgrade a request from a stronger confidentiality mode to standard plaintext inference.

The client must explicitly authorize any fallback.

---

## 11. The transformed-model distribution problem

This is a major architectural challenge.

Suppose a worker downloads a public model.

A requester generates a secret transformation.

If the worker needs a transformed copy of the model, the network must determine how to prepare and distribute it without revealing the secret.

Possible approaches to investigate:

1. Trusted client prepares and transfers transformed weights.
2. Worker uses a reusable transformation-compatible model architecture.
3. Model is trained to operate under a family of transformations.
4. Privacy-preserving model preparation is performed through a cryptographic protocol.
5. A trusted execution environment prepares the model.

Each approach has different security and performance implications.

If every short request requires transferring an entire transformed model, the marketplace may be economically impractical.

The research must prioritize model reuse and key isolation.

---

## 12. Distributed scheduling

The scheduler maintains a live view of available worker capacity.

Workers advertise:

```json
{
  "worker_id": "worker-7f2a",
  "cpu_cores": 16,
  "ram_gb": 64,
  "gpu": "RTX 4090",
  "vram_gb": 24,
  "supported_models": ["model-a", "model-b"],
  "privacy_modes": ["transformed-latent"],
  "available": true
}
```

Scheduling objectives:

- Minimize time to first token
- Minimize total completion time
- Reduce model-loading overhead
- Prefer workers with cached models
- Respect privacy requirements
- Respect requester budgets
- Avoid overloaded workers
- Recover from failed jobs

The initial scheduler can be centralized.

Later versions may use regional schedulers or distributed worker discovery.

### Session affinity

Autoregressive generation requires maintaining model state and KV caches.

A generation session should normally remain on the same worker.

Moving a session between workers may require transferring substantial state.

Do not schedule each generated token as an unrelated job.

---

## 13. Job verification

The network must assume some workers will return incorrect results.

Potential causes include:

- Hardware faults
- Incorrect model versions
- Software bugs
- Deliberately fraudulent workers
- Incomplete execution
- Fabricated outputs

Possible verification mechanisms:

### Redundant execution

Assign the same job to multiple workers.

Compare results within appropriate numerical tolerances.

This increases cost and does not protect against collusion.

### Random challenge jobs

Submit jobs with known expected outputs.

Use these to measure worker reliability.

### Trusted execution attestation

Verify the execution environment when supported.

### Cryptographic verification

Investigate proofs of inference correctness.

These may be too expensive for some workloads.

### Reputation

Track historical reliability.

Reputation helps scheduling but is not proof of correctness.

Verification policy should depend on job value and risk.

---

## 14. Marketplace economics

Latent0 eventually needs two-sided pricing.

### Requester pricing

Possible billing units:

- Input tokens
- Output tokens
- Compute time
- Memory reservation
- Model-loading overhead
- Privacy overhead
- Verification level

### Worker compensation

Worker earnings should reflect:

- Completed useful computation
- Hardware performance
- Model availability
- Reliability
- Latency
- Energy cost
- Verification cost

### Platform revenue

Latent0 can charge a percentage of accepted job value or a service fee for gateway, scheduling, verification and billing.

No token or cryptocurrency is required.

Conventional billing and payouts should be the initial design.

### Economic constraints

The network must account for:

- Electricity costs
- Worker idle time
- Model downloads
- Model preparation
- Network transfers
- Worker churn
- Verification overhead
- Payment processing
- Fraud
- Privacy computation overhead

Consumer hardware is not automatically cheaper than centralized inference.

The economics must be measured.

---

## 15. Reliability

The gateway must remain compatible with clients expecting a normal inference service.

Required behaviors:

- Request timeouts
- Worker health checks
- Job leases
- Retry policies
- Cancellation
- Backpressure
- Rate limiting
- Partial completion handling
- Session affinity
- Idempotent job identifiers
- Usage accounting

A worker can disappear at any time.

For generation sessions, restarting on another worker may require replaying the conversation and recomputing the KV cache.

The system should distinguish between failures that can be retried safely and failures that require restarting the generation.

---

## 16. Security

Latent0 has two separate security problems.

### Protecting requesters

The system must protect requesters from:

- Worker data extraction
- Malicious model execution
- Incorrect results
- Prompt reconstruction
- Unauthorized disclosure
- Cross-request information leakage
- Metadata correlation

### Protecting workers

The system must protect workers from:

- Malformed tensors
- Memory exhaustion
- Resource abuse
- Malicious model files
- Arbitrary code execution
- Excessive job sizes
- Denial-of-service attacks
- Fraudulent payment claims

Workers should execute a fixed set of supported model operations.

Do not allow requesters to upload arbitrary executable workloads without a separate sandboxed execution design.

---

## 17. Developer experience

Latent0 should be easy to use without understanding the underlying network.

### API-first

A developer should only need:

```text
LATENT0_API_KEY
LATENT0_BASE_URL
LATENT0_MODEL
```

### OpenCode compatibility

OpenCode is a primary integration target.

Acceptance tests should verify:

- Model discovery
- Ordinary chat
- Streaming
- Tool calls
- Tool results
- Multi-turn conversations
- Long-running agent workflows
- Cancellation
- Structured responses
- Error handling

The goal is for a developer to replace an existing OpenAI-compatible provider configuration with Latent0.

### Rust SDK and CLI

Eventually provide:

```bash
latent0 login
latent0 models
latent0 chat
latent0 worker start
latent0 worker status
latent0 usage
```

Other language SDKs can follow.

---

## 18. Development roadmap

### Phase 0 — Validate keyed latent inference

Build the local Rust experiment.

Deliverables:

- `encrypt.sh`
- `latent0 process`
- `decrypt.sh`
- In-memory model transformation
- Real CPU inference
- Functional equivalence tests
- Privacy attacks
- Performance benchmarks

Exit criterion:

Determine whether the approach is functionally correct and whether it offers meaningful confidentiality against an untrusted worker.

A functional round trip alone is not sufficient.

### Phase 1 — Local OpenAI-compatible inference

Build a local API using a normal model.

Deliverables:

- Chat completions
- Streaming
- Model discovery
- Tool calling
- OpenCode integration tests

Exit criterion:

OpenCode can complete a real coding workflow through Latent0.

This phase may use plaintext inference for compatibility testing, but must clearly label its privacy mode.

### Phase 2 — Remote worker execution

Separate gateway and worker.

Deliverables:

- Worker registration
- Job scheduling
- Remote inference
- Streaming result relay
- Worker failure handling
- Session affinity

Exit criterion:

OpenCode sends requests through the gateway and receives responses generated by an independently operated worker.

### Phase 3 — Private inference integration

Integrate the strongest viable confidentiality mechanism demonstrated by research.

Deliverables:

- Privacy-mode negotiation
- Key management
- Client-side preparation where required
- Worker confidentiality tests
- Explicit fallback policies
- Security documentation

Exit criterion:

A defined privacy mode passes its documented security and functional acceptance tests.

### Phase 4 — Multiple independent workers

Support a small volunteer network.

Deliverables:

- Worker discovery
- Hardware capability reporting
- Model caching
- Scheduling
- Replicated execution
- Basic worker reputation

Exit criterion:

Jobs are completed across multiple independently operated machines with measurable reliability.

### Phase 5 — Marketplace

Introduce economic incentives.

Deliverables:

- Usage metering
- Job pricing
- Worker compensation
- Billing
- Payouts
- Fraud detection
- Dispute handling

Exit criterion:

Independent workers can earn money for accepted inference jobs, and requester pricing covers operating costs.

### Phase 6 — Production network

Improve scale and reliability.

Deliverables:

- Regional scheduling
- High availability
- Larger model support
- GPU optimization
- Multi-model routing
- Stronger verification
- Operational monitoring
- Public developer onboarding

Exit criterion:

Latent0 supports sustained third-party application traffic with predictable latency, availability and pricing.

---

## 19. Key research questions

These questions determine whether Latent0 can become a differentiated platform.

### Confidentiality

Can a public model be transformed so that an untrusted worker performs inference without recovering the original input?

Can the transformation resist attacks using the original public weights?

Can generated tokens remain hidden throughout autoregressive inference?

### Model compatibility

Can one privacy mechanism support different transformer architectures?

Can existing pretrained models be adapted without expensive retraining?

### Efficiency

Can transformed models be reused across requesters?

Can model-preparation overhead be amortized?

Can protected inference approach ordinary GPU inference throughput?

### Distributed execution

Can workers join and leave without disrupting application sessions?

Can inference jobs be scheduled efficiently across heterogeneous hardware?

### Verification

Can the network detect fraudulent computation without doubling every job's cost?

Can correctness be verified without revealing private inputs?

### Economics

Can independently operated consumer hardware compete with centralized inference providers?

What workload types benefit most from distributed execution?

---

## 20. Success metrics

Track these metrics as the project develops.

| Category | Metric |
|---|---|
| Compatibility | OpenCode workflows completed |
| Compatibility | OpenAI API conformance tests passed |
| Performance | Time to first token |
| Performance | Output tokens per second |
| Performance | End-to-end request latency |
| Performance | Model preparation overhead |
| Reliability | Successful job completion rate |
| Reliability | Worker failure recovery rate |
| Privacy | Prompt reconstruction attack success |
| Privacy | Transformation recovery attack success |
| Privacy | Intermediate token leakage |
| Economics | Cost per million tokens |
| Economics | Worker earnings per compute hour |
| Economics | Verification overhead |
| Network | Active workers |
| Network | Available CPU/GPU capacity |
| Network | Completed jobs |

Avoid setting commercial performance targets until real measurements exist.

---

## 21. Non-goals for the initial prototype

Do not build these during Phase 0:

- Public website
- User accounts
- Payment processing
- Cryptocurrency
- Blockchain
- Distributed consensus
- Worker reputation
- Kubernetes orchestration
- Multi-region infrastructure
- Full OpenAI API
- Model marketplace
- GPU optimization
- Production key management

The immediate priority is proving or disproving the privacy-preserving computation hypothesis.

---

## 22. Product positioning

**Latent0 is an OpenAI-compatible distributed inference network powered by independently operated compute.**

Its long-term differentiator would be the ability to execute private AI workloads on hardware the requester does not need to trust.

The network should support ordinary AI applications, especially coding agents and automated workflows, without requiring developers to understand worker scheduling or the underlying compute topology.

The most important technical milestone is not the marketplace itself.

It is demonstrating that untrusted hardware can perform useful AI inference without recovering sensitive input or output data, at a cost and latency that make distributed execution practical.

Until that property is demonstrated, Latent0 should be presented as an experimental distributed inference platform with a privacy-preserving computation research track.

---

## 23. Ultimate acceptance test

The long-term system is successful when the following scenario works:

1. A developer configures OpenCode to use `https://api.latent0.com/v1`.
2. OpenCode sends a normal chat-completion request.
3. Latent0 authenticates the request and identifies a compatible model.
4. The scheduler assigns the inference session to an independent worker.
5. The worker executes the model and returns its result.
6. Latent0 streams the response back to OpenCode in the expected format.
7. OpenCode performs tool calls and continues the workflow normally.
8. The worker receives compensation for accepted computation.
9. The network records the job, usage and verification outcome.
10. Where a private inference mode is selected, the worker cannot recover the protected input or output under that mode's defined and validated threat model.

The developer should experience a normal AI provider.

The worker should experience a straightforward way to contribute compute.

The network should coordinate the two without requiring either party to trust the other beyond the explicitly documented security assumptions.

**Latent0's end goal: make independent computing resources available as one interoperable AI inference network, with privacy-preserving execution as its defining technical ambition.**
