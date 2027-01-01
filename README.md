# wyoming-one

<p align="center">
  <strong>29MB Drop-in Wyoming + OpenAI Audio Server — Single-Binary Rust CPU ONNX Voice Engine for Home Assistant 2026.12, Open WebUI, LibreChat, omi-ai &amp; SillyTavern (ASR, Kokoro-82M TTS, Household Voiceprint Guard &amp; Quick Voice Playground).</strong>
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README_CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/joey-zhou/wyoming-one/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/joey-zhou/wyoming-one/actions/workflows/ci.yml/badge.svg" /></a>
  <a href="https://github.com/joey-zhou/wyoming-one/actions/workflows/docker.yml"><img alt="Multi-Arch Docker" src="https://github.com/joey-zhou/wyoming-one/actions/workflows/docker.yml/badge.svg" /></a>
  <a href="https://github.com/joey-zhou/wyoming-one/releases/latest"><img alt="Release" src="https://img.shields.io/github/v/release/joey-zhou/wyoming-one?color=0F766E" /></a>
  <img alt="Rust" src="https://img.shields.io/badge/Rust-1.82%2B-orange?logo=rust" />
  <img alt="Memory" src="https://img.shields.io/badge/RAM-%3C200MB-0F766E" />
  <img alt="Home Assistant" src="https://img.shields.io/badge/Home%20Assistant-2026.12%20Voice-18BCF2?logo=homeassistant" />
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-blue" />
</p>

<p align="center">
  <img alt="wyoming-one vs 5-container Python Wyoming stack demo" src="docs/assets/demo.gif" width="100%" />
</p>

---

> **Community Project Notice**: `wyoming-one` is an **independent open-source voice engine** built to interoperate with Home Assistant `2026.12` and Open Home Foundation `Wyoming` / `Voice Support` protocols (not affiliated with or endorsed by Nabu Casa or the Open Home Foundation).  
> **Release `v0.3.0`**: Tackles the top upstream satellite pain points (`OHF-Voice/linux-voice-assistant` `#290`, `#747`, `#765`)! Adds configurable **Peak/RMS loudness normalization + soft-clipper** and **built-in/custom WAV chimes** across Wyoming and OpenAI `/v1/audio/speech`, **per-pipeline timeout & circuit-breaker recovery** with structured `GET /api/diagnostics`, and upgrades the Vue 3 HUD with an interactive **Voiceprint Gate Live Simulator** (Cosine vs Threshold meter & denial card). Steady-state RSS on default `whisper` profile remains **29 MB** (15.8 MB idle).

## Why `wyoming-one`?

Home Assistant **2026.12** introduced Next-Generation Voice (server-side wake verification via `Voice Support` on port `10900` + one-breath commands), and local satellites (ESP32-S3 / Voice PE / repurposed Echo Dots / Android tablets) are booming. Yet running a full local voice stack still suffers from four major headaches:

1. **5-Container Python Memory Tax**: Stitching together `wyoming-faster-whisper`, `wyoming-piper`, `wyoming-openwakeword`, speaker-match proxies, and `app-voice-support` routinely consumes **3–4 GB RAM** on Raspberry Pi, N100 mini-PCs, and home NAS boxes.
2. **Dated Robotic TTS**: Default local Piper voices sound noticeably robotic compared to modern Apache-2.0 neural TTS such as **Kokoro-82M** (which runs cleanly on CPU at real-time speed).
3. **Zero Household Speaker Identity**: Stock local voice pipelines cannot tell *who* is speaking—making it impossible to allow parents to unlock doors or query personal calendars while blocking guests or young children from restricted actions.
4. **Blind Latency & Mid-Pause Cutoffs**: When a local voice command takes 3–5 seconds or gets cut off mid-hesitation (*"Hey Nabu, turn off the... uh... kitchen light"*), there is no real-time audio waveform & millisecond stage waterfall to pinpoint the bottleneck.

`wyoming-one` collapses the entire local voice pipeline into **one `<200MB` RAM Rust binary / single Docker container** speaking both **Wyoming (`:10400`)** and **Home Assistant 2026.12 Voice Support (`:10900`)**, powered strictly by **clean-room Apache-2.0 / MIT CPU ONNX models** with an **embedded Vue 3 live latency waterfall debugger**.

### Comparison vs. Fragmented Python Wyoming Stack

| Dimension | 5-Container Python Wyoming Stack | `wyoming-one` |
|---|---|---|
| **Deployment & RAM** | 4–5 Python containers (~3.5–4.0 GB RAM) | **1 single Rust binary / 1 Docker container (29–60 MB measured, <200 MB cap)** |
| **Protocols Supported** | Split services across multiple ports | **Unified Wyoming (`:10400`) + HA 2026.12 Voice Support (`:10900`) + OpenAI Audio API (`:8090/v1`)** |
| **Speech-to-Text (ASR)** | Heavy Python Faster-Whisper | **Clean-Room CPU ONNX (`whisper`, `sensevoice`, or `parakeet` profiles)** |
| **Text-to-Speech (TTS)** | Legacy robotic Piper VITS | **Studio-grade Kokoro-82M neural TTS (Apache-2.0, 24 kHz CPU real-time)** |
| **Speaker Recognition** | None (or unmaintained Python proxy) | **Built-in NeMo TitaNet household voiceprint gate (Admin / Member / Child / Guest)** |
| **End-of-Turn & Pause Grace** | Raw energy/VAD cutoff on hesitation | **1.5s post-wake grace (`app-voice-support` PR #51) + `tract-onnx` semantic turn hold** |
| **Debugging & Playground** | Text trace logs only | **Embedded Vue 3 Quick Voice Playground, Waveform Waterfall & Mic Enrollment (`:8090`)** |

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
        ASR["Bilingual ONNX ASR"]
        TTS["Kokoro-82M Neural TTS"]
        SPK["Household Voiceprint Gate\nAdmin / Member / Child / Guest"]
        TURN["Semantic Turn Detector\nopenturn-zh-onnx / Prosodic Hold"]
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

## Key Features

- [x] **Drop-in OpenAI Audio Server (`:8090/v1`)**: `GET /v1/models`, `POST /v1/audio/transcriptions` (multipart WAV/PCM, `language`, JSON/text/verbose_json + optional `X-Speaker-*` role headers), and `POST /v1/audio/speech` (Kokoro-82M WAV/PCM with `voice`, `speed`, `normalize`, `target_dbfs`, `gain_db`, and `chime`) with CORS enabled for Open WebUI, LibreChat, `omi-ai`, and SillyTavern.
- [x] **Loudness Normalization & Custom Chimes**: Pure-Rust Peak/RMS normalization with smooth soft-clipper (fixes quiet voice satellites without clipping) plus synthesized or custom WAV wake/response/error earcons (`GET /api/chime`).
- [x] **Resilient Pipelines & Self-Check Diagnostics**: Per-pipeline timeouts, circuit breakers, silent/sample-rate guards, and structured `GET /api/diagnostics` reporting so one bad turn never wedges a Wyoming TCP connection.
- [x] **Unified Home Assistant Protocol Core**: Native Wyoming TCP (`:10400`) STT/TTS framing plus Home Assistant `2026.12` Voice Support (`:10900`) `/info`, `/run`, and `/health` with **`1.5s` post-wake no-speech grace** (`stt-vad-waiting`, aligned with `OHF-Voice/app-voice-support` PR #51).
- [x] **Selectable Clean-Room ASR Profiles**: Switch between `--asr-profile whisper` (default `<200 MB` RAM), `sensevoice` (fast ZH/EN/JA/KO/YUE int8), and `parakeet` (fast EN + 24 EU languages TDT) without overwriting model folders.
- [x] **Household Speaker Policy Gate**: Matches incoming speech against locally enrolled voiceprints (`Admin`, `Member`, `Child`, `Guest`) and suppresses restricted commands from guests or children before Home Assistant executes intents.
- [x] **Quick Voice Playground & Waterfall HUD (`:8090`)**: Embedded Vue 3 console (`rust-embed`, HA Ingress compatible) with zero-HA hold-to-talk testing (ASR → SpeakerID → Kokoro playback → ms waterfall), loudness/chime controls, interactive **Voiceprint Gate Live Simulator** (Cosine vs Threshold meter), live diagnostics panel, real-time SVG waveforms, rejection tags, and 1-click browser microphone voiceprint enrollment.
- [x] **Clean-Room Open Licensing**: Commercial-friendly weights only (`Whisper int8` MIT, `Kokoro-82M` Apache-2.0, `NeMo TitaNet` Apache-2.0, `Silero VAD` MIT, `SenseVoice-Small` FunASR-1.1/Apache-2.0 export, `Parakeet-TDT-0.6B-v3` CC-BY-4.0) — strictly zero `CC-BY-NC-ND` (`ST-CMDS`/`RAMC`) weights.
- [x] **Semantic Turn-Taking Extension**: Pure-Rust `tract-onnx` plug-in for Apache-2.0 `zzq980308/openturn-zh-onnx` (with bounded grace hold and prosodic fallback) to prevent premature cutoffs when speakers pause mid-sentence.
- [x] **1-Click Home Assistant Add-on & Multi-Arch GHCR**: Official Add-on manifest (`amd64` + `aarch64` with Sidebar Ingress) plus prebuilt `linux/amd64` & `linux/arm64` containers for Raspberry Pi 5, Intel N100, and home NAS boxes.

---

## 1-Line OpenAI Audio Integration

Point **Open WebUI**, **LibreChat**, **`omi-ai`**, **SillyTavern**, or any OpenAI SDK client straight at port `8090`:

```text
Base URL: http://<your-host>:8090/v1
API Key:  any-non-empty-string (ignored locally)
STT:      whisper-1  (or wyoming-one-sensevoice / wyoming-one-parakeet)
TTS:      tts-1 / kokoro-82m  (voices: alloy, kokoro-en-heart, kokoro-en-adam, kokoro-zh-xiaobei, kokoro-zh-yunjian)
```

```bash
# List available STT & TTS models
curl http://127.0.0.1:8090/v1/models

# Transcribe WAV/PCM (returns JSON, text, or verbose_json + optional X-Speaker-* headers)
curl -X POST http://127.0.0.1:8090/v1/audio/transcriptions \
  -F "file=@sample.wav" -F "model=whisper-1" -F "language=en" -D -

# Synthesize Kokoro-82M speech (WAV or raw 24 kHz PCM, with optional loudness norm, gain & chime)
curl -X POST http://127.0.0.1:8090/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Hello from wyoming-one!","voice":"kokoro-en-heart","speed":1.0,"normalize":"peak","gain_db":3.0,"chime":true,"response_format":"wav"}' \
  --output reply.wav
```

### Clean-Room ASR Profiles (`--asr-profile`)

| Profile | Model Package | Languages | License | RAM Tier |
|---|---|---|---|---|
| `whisper` *(default)* | `sherpa-onnx-whisper-tiny` int8 | Multilingual (ZH/EN+) | MIT | **<200 MB (29 MB steady)** |
| `sensevoice` | `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` int8 | ZH / EN / JA / KO / YUE | FunASR-1.1 / Apache-2.0 export | High-speed (~512 MB+) |
| `parakeet` | `sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` | EN + 24 European langs | CC-BY-4.0 | High-speed (~1 GB+) |

```bash
wyoming-one pull-models --asr-profile sensevoice
wyoming-one serve --asr-profile sensevoice --no-speech-grace-ms 1500
```

---

## Quick Start

### Option 1: Home Assistant Add-on (Recommended)

[![Open your Home Assistant instance and show the add add-on repository dialog with a specific repository URL pre-filled.](https://my.home-assistant.io/badges/supervisor_add_addon_repository.svg)](https://my.home-assistant.io/redirect/supervisor_add_addon_repository/?repository_url=https%3A%2F%2Fgithub.com%2Fjoey-zhou%2Fwyoming-one)

1. Click the button above (or go to **Settings → Add-ons → Add-on Store → ⋮ → Repositories** and add `https://github.com/joey-zhou/wyoming-one`).
2. Find **wyoming-one**, click **Install**, then **Start**.
3. Open the **wyoming-one** sidebar tab (Ingress) to enroll household voices via your browser microphone and inspect live millisecond latency waterfalls.
4. Add the **Wyoming Protocol** integration pointing to `wyoming-one` on port `10400`, and optionally point **Voice Support** to port `10900`.

### Option 2: Prebuilt Multi-Arch Docker (`linux/amd64` & `linux/arm64`)

```bash
docker run -d \
  --name wyoming-one \
  --restart unless-stopped \
  -p 10400:10400 \
  -p 10900:10900 \
  -p 8090:8090 \
  -v ./models:/app/models \
  -v ./data:/app/data \
  -e WYOMING_ONE_AUTO_PULL_MODELS=true \
  ghcr.io/joey-zhou/wyoming-one:latest
```

Or launch a full local dev stack with Home Assistant `2026.12` via Docker Compose:

```bash
docker compose up -d --build
```

### Option 3: Prebuilt Single Binary (`linux-x86_64` / `linux-aarch64`)

Download the standalone binary from [GitHub Releases](https://github.com/joey-zhou/wyoming-one/releases/latest) (no Docker or Rust toolchain required):

```bash
# Example for Linux x86_64 (use linux-aarch64 for Raspberry Pi 5 / ARM64)
curl -fLO https://github.com/joey-zhou/wyoming-one/releases/latest/download/wyoming-one-v0.3.0-linux-x86_64.tar.gz
tar -xzf wyoming-one-v0.3.0-linux-x86_64.tar.gz
cd wyoming-one-v0.3.0-linux-x86_64
./wyoming-one pull-models
./wyoming-one serve
```

### Option 4: Build Single Binary from Source

```bash
git clone https://github.com/joey-zhou/wyoming-one.git
cd wyoming-one
(cd web && npm ci && npm run build)
cargo build --release
./target/release/wyoming-one pull-models
./target/release/wyoming-one doctor
./target/release/wyoming-one enroll Dad admin /path/to/dad.wav
./target/release/wyoming-one serve
```

Default endpoints:
- Wyoming Protocol TCP: `localhost:10400`
- Home Assistant `2026.12` Voice Support HTTP: `http://localhost:10900`
- Embedded Quick Voice Playground, Waterfall HUD & OpenAI Audio API (`/v1`): `http://127.0.0.1:8090`
- Local HA Dev UI (when using `docker-compose.yml`): `http://localhost:8123`

---

## Repository Structure

```text
wyoming-one/
├── Cargo.toml                 # Standalone Rust crate (edition 2021, size-optimized release profile)
├── Dockerfile                 # Multi-stage Linux build with jemalloc low-RSS page reclamation
├── repository.yaml            # Home Assistant Add-on repository manifest
├── wyoming-one/               # Home Assistant Add-on package (config.yaml, Ingress, i18n, DOCS)
├── .github/workflows/         # CI (fmt/clippy/test) & native amd64 + arm64 GHCR release workflows
├── src/
│   ├── main.rs                # Zero-unsafe CLI entrypoint (serve, pull-models, enroll, doctor)
│   ├── config.rs              # Environment config & restricted-intent policy defaults
│   ├── audio.rs               # PCM16/WAV decoding, anti-aliased resampling & waveform peaks
│   ├── speaker/               # Household voiceprint cosine matcher, role gate & JSON store
│   ├── trace.rs               # Millisecond waterfall stage aggregator & broadcast hub
│   ├── onnx/                  # Bounded CPU ONNX pool & Clean-Room Apache-2.0/MIT model loader
│   ├── turn/                  # Optional Clean-Room semantic end-of-turn (`openturn-zh-onnx`)
│   ├── wyoming/               # Wyoming TCP (:10400) JSONL+PCM framing, ASR & Kokoro TTS
│   ├── voice_support/         # HA 2026.12 (:10900) /info, /health & /run WebSocket engine
│   └── hud/                   # Embedded Vue 3 HUD, Playground & OpenAI /v1 audio API (:8090)
├── web/                       # Vue 3 + TypeScript real-time waveform, waterfall & mic enrollment HUD
├── docker-compose.yml         # Local Home Assistant 2026.12 + wyoming-one dev stack
├── docs/
│   ├── ARCHITECTURE.md        # Wyoming / Voice Support protocol, ONNX pool & clean-room spec
│   └── assets/demo.gif        # 15s split-screen benchmark & voiceprint gate demo
├── README.md
├── README_CN.md
└── LICENSE                    # Apache License 2.0
```

---

## Roadmap

- **v0.1.0 (Released)**: Unified Wyoming `:10400` + HA 2026.12 Voice Support `:10900`, `1+1+1` Clean-Room CPU ONNX core (Whisper int8 + Kokoro-82M + NeMo TitaNet), embedded Vue 3 millisecond waterfall & mic enrollment HUD (`:8090` + Ingress), `tract-onnx` semantic turn-taking hook, Home Assistant Add-on, and native `amd64`/`arm64` GHCR images.
- **v0.2.0 (Released)**: 29 MB drop-in OpenAI Audio Server (`/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech` with optional `X-Speaker-*` headers), selectable Clean-Room ASR profiles (`--asr-profile whisper|sensevoice|parakeet`), `1.5s` post-wake no-speech grace (`app-voice-support` PR #51), and browser **Quick Voice Playground** for zero-HA testing.
- **v0.3.0 (Released)**: Peak/RMS loudness normalization + soft-clipper & built-in/custom WAV chimes (`GET /api/chime`, OpenAI `/v1/audio/speech` `normalize`/`gain_db`/`chime`), per-pipeline timeouts & circuit breakers with structured `GET /api/diagnostics`, and Vue 3 **Voiceprint Gate Live Simulator**.
- **v0.4 (Multi-Satellite Smart Routing)**: Room-aware wake arbitration across multiple ESP32-S3 / Voice PE satellites, streaming partial ASR transcripts, and customizable voiceprint automation webhooks.

---

## Acknowledgments & License

- Built for the [Home Assistant](https://www.home-assistant.io/) and [Open Home Foundation Voice](https://github.com/OHF-Voice) local voice community.
- Released under the [Apache License 2.0](LICENSE).
