# Latent0 — Rust Keyed Latent-Space Inference Experiment

Build a complete, minimal Rust experiment called **Latent0**.

Website: https://latent0.com

The purpose is to investigate whether a language model can process a secret-key-transformed latent representation without learning the original input.

This is a research prototype, not a production encryption system.

## 1. What to build

Build exactly three user-facing commands:

```bash
./encrypt.sh "The capital of Finland is"

./latent0 process input.latent0 output.latent0

./decrypt.sh output.latent0
```

The workflow must be file-based.

No HTTP server, API, broker, database, Docker, Kubernetes, distributed networking, web UI, or background daemon.

The Rust executable should load a small Hugging Face model, transform the model in memory, process the transformed payload, and write the transformed result to a file.

The original model files must never be modified.

The processor must not receive the private transformation key.

## 2. Technology

Use Rust throughout.

Preferred libraries:

- `candle-core`
- `candle-nn`
- `candle-transformers`
- `hf-hub`
- `tokenizers`
- `safetensors`
- `serde`
- `serde_json`
- `clap`
- `rand`
- `rand_chacha`
- `zeroize`

Use CPU inference only.

Default model:

`HuggingFaceTB/SmolLM2-135M-Instruct`

Hugging Face repository:

https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

The experiment must run on Linux and macOS without Python, PyTorch, CUDA or cloud inference.

Use FP32 initially.

## 3. Project structure

```text
latent0/
├── Cargo.toml
├── Cargo.lock
├── README.md
├── setup.sh
├── encrypt.sh
├── decrypt.sh
├── src/
│   ├── main.rs
│   ├── model.rs
│   ├── transform.rs
│   ├── key.rs
│   ├── payload.rs
│   ├── inference.rs
│   └── attacks.rs
├── tests/
│   ├── equivalence.rs
│   ├── roundtrip.rs
│   └── privacy.rs
└── results/
    └── REPORT.md
```

Create the actual compiled executable at `./latent0`, using a small shell wrapper if necessary.

## 4. Command 1: Encrypt

```bash
./encrypt.sh "The capital of Finland is"
```

This command must:

1. Accept arbitrary UTF-8 text.
2. Load the tokenizer and any required trusted model components.
3. Generate a private transformation key if one does not exist.
4. Tokenize the input locally.
5. Construct the input embeddings.
6. Transform the embeddings using the private key.
7. Serialize the transformed representation.
8. Write the result to `input.latent0`.

Example output:

```text
Latent0 Encrypt

Input tokens: 7
Transformation: keyed-permutation
Payload size: 16.2 KB

Written: input.latent0
```

The numbers above are illustrative; print actual measurements.

Support an explicit output path:

```bash
./encrypt.sh "Hello world" --output request.latent0
```

Support stdin:

```bash
echo "Hello world" | ./encrypt.sh
```

The private key must be stored separately from the payload, with restrictive permissions where supported.

The key must never be embedded in `input.latent0`.

Do not persist plaintext prompts or plaintext embedding tensors.

The `.latent0` file must contain the transformed input, not merely Base64-encoded plaintext.

## 5. Command 2: Process

```bash
./latent0 process input.latent0 output.latent0
```

This is the main experiment.

The processor must:

1. Read `input.latent0`.
2. Validate the payload.
3. Load the original Hugging Face model from the local cache.
4. Construct the corresponding transformed model entirely in memory.
5. Perform actual model inference on the transformed input.
6. Produce a transformed output representation.
7. Write that representation to `output.latent0`.
8. Exit.

The original model files must never be modified.

Never write transformed model weights to disk.

Never save plaintext prompts or plaintext model outputs.

Do not call a hosted inference API.

Do not silently use the ordinary model as a fallback.

Example output:

```text
Latent0 Processor

Model: SmolLM2-135M-Instruct
Device: CPU

Loading model...
Preparing transformed model...
Loading encrypted payload...
Running transformed inference...

Input: input.latent0
Output: output.latent0

Processing time: 420 ms
Peak RAM: 1.2 GB

Complete.
```

Print actual values rather than these illustrative numbers.

### Critical key-isolation requirement

The processor must not load the private transformation key.

If it needs transformed model weights, these must be prepared by a separate trusted step.

A processor that loads the private key and transforms the model itself is not an untrusted processor.

Implement the smallest correct arrangement that preserves this boundary.

For example, a trusted preparation command may construct a transformed model in memory and launch the processor as a separate child process, transferring the prepared model through an anonymous pipe.

That is acceptable.

The preparation process may have the key. The processor may not.

Do not save transformed weights to disk.

If the exact three-command workflow cannot meet this requirement without additional trusted preparation, explain the limitation and implement the smallest necessary preparation step. Do not silently weaken the isolation claim.

## 6. Command 3: Decrypt

```bash
./decrypt.sh output.latent0
```

This command must:

1. Read the transformed output file.
2. Load the private transformation key.
3. Reverse the output transformation.
4. Recover the model's output.
5. Display the recovered result.

Example:

```text
Latent0 Decrypt

Recovered prediction:
Helsinki
```

This example is illustrative.

For the initial forward-pass implementation, recovering the next-token prediction is sufficient.

Do not claim to generate complete responses if only one forward pass is implemented.

Support:

```bash
./decrypt.sh output.latent0 --output response.txt
```

The decrypted output file is optional and should only be written when explicitly requested.

## 7. Latent0 payload format

Use a versioned binary format with the extension `.latent0`.

The payload should include:

- Magic bytes identifying Latent0
- Format version
- Model identifier
- Transformation identifier
- Tensor shape
- Tensor datatype
- Transformed tensor data
- Required non-secret inference metadata

Do not include:

- Plaintext prompt
- Original token IDs
- Private transformation key
- Plaintext embeddings
- Plaintext output

Use deterministic serialization where practical.

Reject malformed payloads and unreasonable tensor sizes.

Do not call the format cryptographically encrypted unless the experiment demonstrates an appropriate security guarantee.

The words `encrypt` and `decrypt` are convenient CLI names for the experiment.

## 8. Model transformation

Investigate mathematically valid reversible transformations of transformer hidden states.

Start with:

- Hidden-dimension permutations
- Signed permutations where compatible
- Restricted orthogonal transformations
- Architecture-compatible changes of basis

For a linear operation:

```text
y = W x

z = R x

W' = R W R^-1

z' = W' z

y = R^-1 z'
```

This identity does not automatically apply to an entire transformer.

Inspect the model architecture and handle:

- Token embeddings
- Attention projections
- RoPE
- RMSNorm
- MLP layers
- Nonlinear activations
- Residual connections
- KV cache
- Output projections
- Logits

Do not assume arbitrary rotations commute with nonlinear operations.

Use transformations that preserve actual model computation.

Document the mathematical justification.

## 9. Mandatory forward-pass experiment

The first implementation only needs to predict the next token.

Example input:

```text
The capital of Finland is
```

The trusted encryption step converts this into transformed embeddings.

The processor runs a genuine model forward pass.

The processor writes transformed output representations.

The trusted decryption step reverses the transformation and recovers the next-token prediction.

Compare the result against normal inference using the original model.

Measure:

- Maximum absolute numerical error
- Mean absolute error
- Top-1 prediction agreement
- Top-10 prediction agreement

The recovered result should match the ordinary model within documented tolerances.

Do not implement fake inference or random output tensors.

## 10. Optional complete-response generation

Only after forward-pass mode works, investigate multi-token generation.

A possible approach is an iterative file-based protocol:

```text
Requester -> transformed input
Processor -> transformed output
Requester -> selects next token
Requester -> transformed next input
Processor -> continues inference
```

This would require preserving or reconstructing KV-cache state between processing steps.

Do not add this complexity until the single forward pass is correct.

If complete-response generation is not implemented, document that limitation.

The processor must not generate plaintext tokens and merely encode them afterward.

## 11. Privacy attacks

Implement a research command:

```bash
./latent0 attack input.latent0
```

It must attempt to recover private information from the processor-visible state.

At minimum, test:

### Attack A: Embedding inversion

Try to recover the original tokens by comparing transformed embeddings against the public model vocabulary.

### Attack B: Geometry leakage

Measure whether vector norms, pairwise distances and cosine similarities reveal information.

### Attack C: Known-plaintext alignment

Attempt to recover the transformation from known plaintext/transformed representation pairs.

### Attack D: Public-weight recovery

Assume the attacker can download the original Hugging Face model and inspect the transformed model weights.

Attempt to recover the transformation using linear algebra.

For example:

```text
E' = E R
```

If E and E' are known and E has sufficient rank, R may be recoverable.

This is a critical attack.

Do not omit it.

### Attack E: Token recovery

Once a transformation or approximation has been recovered, attempt to reconstruct the complete prompt.

Report actual token-recovery accuracy.

Do not claim confidentiality simply because the processor never receives the literal prompt string.

## 12. Baseline comparison

Implement:

```bash
./latent0 baseline "The capital of Finland is"
```

This runs ordinary inference.

Compare its output against:

```bash
./encrypt.sh "The capital of Finland is"
./latent0 process input.latent0 output.latent0
./decrypt.sh output.latent0
```

Both should produce equivalent next-token predictions.

## 13. Benchmark

Implement:

```bash
./latent0 benchmark
```

Measure:

- Model download size
- Model loading time
- Transformation preparation time
- Payload file size
- Processing latency
- Peak RAM
- Numerical error
- Token recovery accuracy
- Key recovery success

Run tests with short, medium and long prompts.

Write results to `results/`.

## 14. Test cases

Use real model weights.

Test these inputs:

```text
The capital of Finland is
```

```text
Explain why the sky appears blue.
```

```text
A customer has a balance of 85000 euros.
```

The third case tests whether sensitive numerical content can be reconstructed.

Use only synthetic information.

Test multiple independent transformation keys.

Verify that different keys produce different transformed representations while recovering equivalent model outputs.

## 15. Research questions

Investigate existing work on:

- Transformer gauge symmetries
- Orthogonally equivariant transformers
- ConjFormer
- Embedding inversion
- Known-plaintext alignment
- Public-weight attacks
- Split inference

Starting references:

Candle:
https://github.com/huggingface/candle

SmolLM2:
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct

Document which mathematical transformations are supported by the selected model architecture.

Do not assume the approach is novel or secure.

## 16. Report

Generate:

`results/REPORT.md`

Answer these questions with measured evidence:

1. Did the transformed model produce the same result as ordinary inference?
2. Were the original model files left unchanged?
3. Were transformed weights kept entirely in memory?
4. Did the processor receive the private key?
5. Did the processor receive original token IDs?
6. Could the processor reconstruct the plaintext?
7. Could the processor recover the transformation from public model weights?
8. How much slower was transformed inference?
9. How large were the input and output files?
10. Could this eventually support untrusted distributed workers?

Classify the outcome:

- **A — Promising:** Functional inference works, and tested attacks do not recover private information under the stated threat model.
- **B — Functional but insecure:** Inference works, but the private information or transformation can be recovered.
- **C — Functionally limited:** Only some model operations can be transformed correctly.
- **D — Not viable:** The approach cannot perform useful inference or has prohibitive overhead.

Do not equate failure of the tested attacks with proof of security.

## 17. Implementation sequence

Follow this order:

1. Create the Rust project.
2. Download and load SmolLM2 on CPU.
3. Implement ordinary baseline inference.
4. Implement a mathematically valid transformation.
5. Verify individual transformed layers.
6. Implement in-memory transformed model preparation.
7. Implement the `.latent0` binary format.
8. Implement `encrypt.sh`.
9. Implement `latent0 process`.
10. Implement `decrypt.sh`.
11. Verify the full round trip.
12. Implement privacy attacks.
13. Benchmark.
14. Write the report.

Do not build networking or marketplace functionality.

## 18. Definition of done

The experiment is complete when these commands work:

```bash
./setup.sh

./encrypt.sh "The capital of Finland is"

./latent0 process input.latent0 output.latent0

./decrypt.sh output.latent0

./latent0 attack input.latent0

./latent0 benchmark
```

The processor must execute real model computation, not merely transform and reverse input tensors.

All transformations of model weights must occur in memory.

The original Hugging Face files must remain unchanged.

The research report must state clearly whether the processor could recover the input.

If the privacy mechanism fails, do not hide it or substitute an unrelated cryptographic scheme.

Explain the failure and recommend the smallest next experiment.

**Build the working Rust prototype, run the tests, attack the transformation, and report the results.**
