# Latent0 Release Candidate v1.0.0-rc1 — Reproducible Multi-Stage Ubuntu 24.04 Build
FROM rust:1.86-bookworm AS builder
WORKDIR /src
COPY . .
RUN cargo build --release -p latent0-cli

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 10001 latent0
COPY --from=builder /src/target/release/latent0 /usr/local/bin/latent0
USER latent0
WORKDIR /home/latent0
EXPOSE 8080 9090
HEALTHCHECK --interval=15s --timeout=3s --retries=3 CMD curl -fsS http://127.0.0.1:8080/healthz || exit 1
ENTRYPOINT ["/usr/local/bin/latent0"]
CMD ["serve", "--bind", "0.0.0.0:8080"]
