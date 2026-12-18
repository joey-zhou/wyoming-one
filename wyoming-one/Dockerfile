ARG BUILD_FROM=ghcr.io/joey-zhou/wyoming-one:latest
FROM ${BUILD_FROM}

LABEL org.opencontainers.image.source="https://github.com/joey-zhou/wyoming-one" \
      org.opencontainers.image.description="Home Assistant Add-on for wyoming-one single-binary Rust voice engine" \
      org.opencontainers.image.licenses="Apache-2.0"

RUN apt-get update && \
    apt-get install -y --no-install-recommends jq && \
    rm -rf /var/lib/apt/lists/*

COPY rootfs/usr/bin/run-addon.sh /usr/bin/run-addon.sh
RUN chmod +x /usr/bin/run-addon.sh

ENTRYPOINT ["/usr/bin/run-addon.sh"]
