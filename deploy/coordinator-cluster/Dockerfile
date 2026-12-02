# Example image for the coordinator cluster examples (not published anywhere).
# Build from the repository root:
#   docker build -f deploy/coordinator-cluster/Dockerfile -t latent0-coordinator .
FROM rust:1.90-bookworm AS build
WORKDIR /src
COPY crates/latent0-proto crates/latent0-proto
COPY services/coordinator services/coordinator
RUN cargo build --release --locked --manifest-path services/coordinator/Cargo.toml

FROM debian:bookworm-slim
RUN useradd --system --uid 10001 latent0 && mkdir -p /var/lib/latent0 && chown latent0 /var/lib/latent0
COPY --from=build /src/services/coordinator/target/release/latent0-coordinator /usr/local/bin/
USER latent0
WORKDIR /var/lib/latent0
ENV LATENT0_COORDINATOR_STATE=/var/lib/latent0/workers.json
# SIGTERM starts a drain (cluster mode); give the container at least the drain timeout.
STOPSIGNAL SIGTERM
ENTRYPOINT ["latent0-coordinator", "--bind", "0.0.0.0:8790", "--allow-non-loopback"]
