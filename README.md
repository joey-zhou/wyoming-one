# wyoming-one

<p align="center">
  <strong>All-in-One Single-Binary Rust CPU ONNX Voice Engine for Home Assistant 2026.12 Next-Gen Voice &amp; Wyoming Protocol — Fast ASR, Studio-Grade Kokoro-82M TTS, Household Voiceprint Guard, and Live Millisecond Latency Waterfall HUD in Under 200 MB RAM.</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <img alt="Rust" src="https://img.shields.io/badge/Rust-1.82%2B-orange?logo=rust" />
  <img alt="Memory" src="https://img.shields.io/badge/RAM-%3C200MB-0F766E" />
  <img alt="Home Assistant" src="https://img.shields.io/badge/Home%20Assistant-2026.12%20Voice-18BCF2?logo=homeassistant" />
  <img alt="ONNX CPU" src="https://img.shields.io/badge/Inference-Pure%20CPU%20ONNX-2563EB" />
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue" />
</p>

---

> **Community Project Notice**: `wyoming-one` is an **independent open-source voice engine** built to interoperate with Home Assistant `2026.12` and Open Home Foundation `Wyoming` / `Voice Support` protocols (not affiliated with or endorsed by Nabu Casa or the Open Home Foundation).  
> **Project Status**: `v0.2.0-dev` — Core `1+1+1` engine (`:10400` Wyoming, `:10900` HA `2026.12` Voice Support, pure-CPU Clean-Room ONNX ASR + Kokoro-82M TTS + household voiceprint gate), **embedded Vue 3 real-time waveform & browser mic enrollment HUD (`:8090`)**, and optional **Clean-Room semantic end-of-turn (`joey-zhou/openturn-zh-onnx`)** are implemented and end-to-end verified. Home Assistant Add-on packaging (`v0.3`) is next.

## Why `wyoming-one`?

Home Assistant **2026.12** introduced Next-Generation Voice (server-side wake verification via `Voice Support` on port `10900` + one-breath commands), and local satellites (ESP32-S3 / Voice PE / repurposed Echo Dots / Android tablets) are booming. Yet running a full local voice stack still suffers from four major headaches:

1. **5-Container Python Memory Tax**: Stitching together `wyoming-faster-whisper`, `wyoming-piper`, `wyoming-openwakeword`, speaker-match proxies, and `app-voice-support` routinely consumes **3–4 GB RAM** on Raspberry Pi, N100 mini-PCs, and home NAS boxes.
2. **Dated Robotic TTS**: Default local Piper voices sound noticeably robotic compared to modern Apache-2.0 neural TTS such as **Kokoro-82M** (which runs cleanly on CPU at sub-200ms latency).
3. **Zero Household Speaker Identity**: Stock local voice pipelines cannot tell *who* is speaking—making it impossible to allow parents to unlock doors or query personal calendars while blocking guests or young children from restricted actions.
4. **Blind Latency & Mid-Pause Cutoffs**: When a local voice command takes 3–5 seconds or gets cut off mid-hesitation (*"Hey Nabu, turn off the... uh... kitchen light"*), there is no real-time audio waveform & millisecond stage flamegraph to pinpoint the bottleneck.

`wyoming-one` collapses the entire local voice pipeline into **one `<200MB` RAM Rust binary / single Docker container** speaking both **Wyoming (`:10400`)** and **Home Assistant 2026.12 Voice Support (`:10900`)**, powered strictly by **clean-room Apache-2.0 / MIT CPU ONNX models** with an **embedded Vue 3 live latency waterfall debugger**.

### Comparison vs. Fragmented Python Wyoming Stack

| Dimension | 5-Container Python Wyoming Stack | `wyoming-one` |
|---|---|---|
| **Deployment & RAM** | 4–5 Python containers (~3.5–4.0 GB RAM) | **1 single Rust binary / 1 Docker container (<200 MB typical RAM)** |
| **Protocols Supported** | Split services across multiple ports | **Unified Wyoming TCP (`:10400`) + HA 2026.12 Voice Support (`:10900`)** |
| **Speech-to-Text (ASR)** | Heavy Python Faster-Whisper | **Pure-CPU ONNX streaming ASR (`sherpa-rs` / `ort`)** |
| **Text-to-Speech (TTS)** | Legacy robotic Piper VITS | **Studio-grade Kokoro-82M neural TTS (Apache-2.0, CPU real-time)** |
| **Speaker Recognition** | None (or unmaintained Python proxy) | **Built-in household voiceprint ID & role policy (Admin / Member / Child / Guest)** |
| **End-of-Turn Detection** | Raw energy/VAD cutoff on hesitation | **Optional semantic end-of-turn (`joey-zhou/openturn-zh-onnx`, planned v0.2)** |
| **Debugging & Tuning** | Text trace logs only | **Embedded Vue 3 Live Waveform & Millisecond Latency Waterfall HUD (`:8090`)** |

---

## Architecture

```mermaid
flowchart LR
    subgraph Satellites["Local Voice Satellites"]
        ESP["ESP32-S3 / Voice PE (ESPHome)"]
        AND["Android HA Companion / Kiosk"]
        ECHO["Local Linux / Echo Satellites"]
    end

    HA["Home Assistant 2026.12\nAssist Pipeline + Voice Support"]

    subgraph Engine["wyoming-one (Single Rust Binary, <200MB RAM)"]
        WYO["Wyoming TCP (:10400)\nSTT + TTS + Audio Events"]
        VS["Voice Support HTTP (:10900)\n/info, /run, /health"]
        POOL["Bounded CPU ONNX Thread Pool\nClean-Room Apache-2.0 / MIT Weights"]
        ASR["Streaming ONNX ASR"]
        TTS["Kokoro-82M Neural TTS"]
        SPK["Household Voiceprint Gate\nAdmin / Member / Child / Guest"]
        TURN["Semantic Turn Detector (v0.2)\nopenturn-zh-onnx"]
        HUD["Embedded Vue 3 HUD (:8090)\nLive Waveform + ms Waterfall + Enrollment"]
    end

    ESP & AND & ECHO <--> HA
    HA <--> WYO & VS
    WYO & VS --> POOL
    POOL --> ASR & TTS & SPK & TURN
    POOL -.->|Live Traces & Audio| HUD
```

For wire protocol specs, bounded CPU ONNX thread-pool design, clean-room model licensing invariants, and voiceprint role enforcement, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Planned Features

- [x] **Unified Protocol Core**: Native Wyoming TCP (`:10400`) STT/TTS framing plus Home Assistant `2026.12` Voice Support (`:10900`) `/info`, `/run`, and `/health` endpoints.
- [x] **Focused Minimal Core (`1 + 1 + 1`)**: 1 fast pure-CPU ONNX ASR backend + 1 studio-grade Kokoro-82M TTS engine + 1 local household voiceprint verifier—lean, predictable, zero bloat.
- [x] **Household Speaker Policy Gate**: Matches incoming speech against locally enrolled voiceprints (`Admin`, `Member`, `Child`, `Guest`) and exposes speaker tags/policy verdicts to block restricted commands from guests or children.
- [x] **Embedded Millisecond Latency Waterfall HUD (`:8090`)**: Embedded Vue 3 console (`rust-embed`) visualizing real-time SVG waveforms, exact per-stage breakdown (`WakeVerify -> SemanticTurn -> Endpoint -> SpeakerID -> ASR -> TTS`), red-badge rejection tags, and 1-click browser microphone voiceprint enrollment & live verification.
- [x] **Clean-Room Open Licensing**: Strictly uses Apache-2.0 / MIT / CC0 audio models with zero non-commercial (`CC-BY-NC-ND`) training weights.
- [x] **Semantic Turn-Taking Extension**: Pure-Rust `tract-onnx` plug-in for Apache-2.0 `joey-zhou/openturn-zh-onnx` (with bounded grace hold) to prevent premature cutoffs when speakers pause mid-sentence.
- [ ] **1-Click Docker & Home Assistant Add-on**: Drop-in `docker-compose.yml` for local testing with Home Assistant `2026.12` plus official Add-on repository support.

---

## Quick Start

```bash
git clone https://github.com/joey-zhou/wyoming-one.git
cd wyoming-one
cargo build --release
./target/release/wyoming-one pull-models
./target/release/wyoming-one doctor
./target/release/wyoming-one enroll Dad admin /path/to/dad.wav
./target/release/wyoming-one serve
```

Local development with Home Assistant `2026.12` via Docker Compose:

```bash
docker compose up -d --build
```

Default local endpoints:
- Home Assistant Dev UI: `http://localhost:8123`
- Wyoming Protocol TCP: `localhost:10400`
- Home Assistant Voice Support HTTP: `http://localhost:10900`
- Embedded Latency Waterfall & Voiceprint HUD: `http://127.0.0.1:8090`

---

## Repository Structure

```text
wyoming-one/
├── Cargo.toml              # Standalone Rust crate (edition 2021, size-optimized release profile)
├── Dockerfile              # Multi-stage Linux build with jemalloc low-RSS page reclamation
├── src/
│   ├── main.rs             # Zero-unsafe CLI entrypoint (serve, pull-models, enroll, doctor)
│   ├── config.rs           # Environment config & restricted-intent policy defaults
│   ├── audio.rs            # PCM16/WAV decoding, anti-aliased resampling & waveform peaks
│   ├── speaker/            # Household voiceprint cosine matcher, role gate & JSON store
│   ├── trace.rs            # Millisecond waterfall stage aggregator & broadcast hub
│   ├── onnx/               # Bounded CPU ONNX pool & Clean-Room Apache-2.0/MIT model loader
│   ├── turn/               # Optional Clean-Room semantic end-of-turn (`openturn-zh-onnx`)
│   ├── wyoming/            # Wyoming TCP (:10400) JSONL+PCM framing, ASR & Kokoro TTS
│   ├── voice_support/      # HA 2026.12 (:10900) /info, /health & /run WebSocket engine
│   └── hud/                # Embedded Vue 3 latency waterfall HUD (:8090) via rust-embed
├── web/                    # Vue 3 + TypeScript real-time waveform, waterfall & mic enrollment HUD
├── docker-compose.yml      # Local Home Assistant 2026.12 + wyoming-one dev stack
├── docs/
│   └── ARCHITECTURE.md     # Wyoming / Voice Support protocol, ONNX pool & clean-room spec
├── README.md
├── README_CN.md
└── LICENSE                 # Apache License 2.0
```

---

## Roadmap

- **v0.1 (Focused `1+1+1` Core)**: Wyoming `:10400` + HA 2026.12 Voice Support `:10900`, 1 CPU ONNX ASR + Kokoro-82M TTS + household voiceprint verifier, verified with Home Assistant `2026.12` + ESP32-S3 ESPHome satellite.
- **v0.2 (Waterfall HUD & Semantic Turn)**: Embedded Vue 3 waveform & millisecond waterfall debugger, 1-click browser voiceprint enrollment, and optional `joey-zhou/openturn-zh-onnx` semantic endpointing.
- **v0.3 (Home Assistant Add-on & ARM64 Polish)**: Official Home Assistant Add-on repository manifest, Raspberry Pi 5 / N100 optimized `arm64`/`amd64` container images, and multi-satellite acoustic profiling.

---

## Acknowledgments & License

- Built for the [Home Assistant](https://www.home-assistant.io/) and [Open Home Foundation Voice](https://github.com/OHF-Voice) local voice community.
- Released under the [Apache License 2.0](LICENSE).
