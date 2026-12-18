# syntax=docker/dockerfile:1

FROM --platform=$BUILDPLATFORM node:22-slim AS web-builder
WORKDIR /web
COPY web/package.json web/package-lock.json* ./
RUN npm ci 2>/dev/null || npm install
COPY web ./
RUN npm run build

FROM rust:1-bookworm AS builder
WORKDIR /src

# Build dependencies first for layer caching.
COPY Cargo.toml ./
RUN mkdir -p src web/dist && \
    printf 'fn main() {}\n' > src/main.rs && \
    printf '<html></html>\n' > web/dist/index.html && \
    cargo build --release && \
    rm -rf src

COPY src ./src
COPY --from=web-builder /web/dist ./web/dist
RUN touch src/main.rs src/lib.rs && \
    cargo build --release

FROM debian:bookworm-slim AS runtime
LABEL org.opencontainers.image.source="https://github.com/joey-zhou/wyoming-one" \
      org.opencontainers.image.description="Single-binary Rust CPU ONNX voice engine for Home Assistant 2026.12 & Wyoming" \
      org.opencontainers.image.licenses="Apache-2.0"
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl libstdc++6 libjemalloc2 && \
    ln -s /usr/lib/*-linux-gnu/libjemalloc.so.2 /usr/local/lib/libjemalloc.so.2 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=builder /src/target/release/wyoming-one /usr/local/bin/wyoming-one

ENV WYOMING_ONE_HOST=0.0.0.0 \
    WYOMING_PORT=10400 \
    VOICE_SUPPORT_PORT=10900 \
    HUD_PORT=8090 \
    WYOMING_ONE_MODELS_DIR=/app/models \
    WYOMING_ONE_DATA_DIR=/app/data \
    WYOMING_ONE_SPEAKER_THRESHOLD=0.62 \
    WYOMING_ONE_SEMANTIC_TURN=true \
    LD_PRELOAD=/usr/local/lib/libjemalloc.so.2 \
    MALLOC_CONF="background_thread:true,dirty_decay_ms:500,muzzy_decay_ms:500,narenas:2"

EXPOSE 10400 10900 8090

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -fsS http://127.0.0.1:10900/health || exit 1

ENTRYPOINT ["wyoming-one"]
CMD ["serve"]
