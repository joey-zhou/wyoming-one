# Architecture & Protocol Specification

## 1. Design Goals

`wyoming-one` is a single-binary, pure-CPU Rust ONNX voice engine built for **Home Assistant `2026.12` Next-Generation Voice** and the **Wyoming** protocol.

Core architectural invariants:

1. **Single-Container Efficiency (`<200MB` Typical RSS)**: Replaces 4–5 separate Python containers (`faster-whisper`, `piper`, `openwakeword`, speaker-match proxy, `app-voice-support`) with one statically optimized Rust binary (`#![forbid(unsafe_code)]`) and shared ONNX Runtime sessions.
2. **Focused `1 + 1 + 1` Minimal Core (v0.1)**: Keeps the initial architecture razor-sharp—**1 fast pure-CPU ONNX ASR engine + 1 Kokoro-82M neural TTS engine + 1 local household voiceprint verifier**—before layering optional extensions.
3. **Dual Protocol Native Support**:
   - **Wyoming TCP (`:10400`)**: Standard JSONL event headers + optional payload + binary 16 kHz 16-bit mono PCM chunks for `transcribe` (ASR) and `synthesize` (TTS), plus `describe` auto-discovery.
   - **Home Assistant `2026.12` Voice Support HTTP (`:10900`)**: Exposes `/info`, `/run`, and `/health` to verify rolling-buffer wake audio and detect speech boundaries without forcing artificial beep delays.
4. **Clean-Room Open Licensing**: Only Apache-2.0, MIT, or CC0 neural weights are supported or downloaded. Models trained on non-commercial (`CC-BY-NC-ND`) datasets are strictly excluded.
5. **100% Standalone Single-Repository Build**: All Rust (`crates.io`) and Vue HUD (`npm`) dependencies resolve cleanly from public registries with zero private artifacts.

---

## 2. Audio & Inference Pipeline

### 2.1 Bounded CPU ONNX Thread Pool

Async network I/O (Wyoming TCP sockets, Voice Support HTTP requests, and WebSocket HUD trace streams) runs on a Tokio async runtime, while all CPU-intensive ONNX Runtime (`ort` / `sherpa-rs`) sessions run inside a bounded blocking inference pool. This prevents long ASR or TTS forward passes from starving socket heartbeats or delaying satellite audio framing.

### 2.2 Household Voiceprint Verification & Role Gate

During each utterance:
1. Normalized 16 kHz PCM speech frames are sliced by VAD and passed concurrently to the streaming ASR decoder and the clean-room speaker embedding extractor.
2. Cosine similarity scores against locally enrolled household embeddings classify the speaker into one of four roles (`Admin`, `Member`, `Child`, `Guest`) using a configurable threshold (`WYOMING_ONE_SPEAKER_THRESHOLD`).
3. Speaker identity and authorization verdict are emitted in trace events and optional metadata headers so Home Assistant automations can restrict sensitive intents (e.g., door locks, alarm disarming) to `Admin`/`Member` voices while rejecting `Child`/`Guest` voices.

### 2.3 Semantic Turn-Taking Extension (Planned v0.2)

To prevent premature cutoffs when users pause mid-command, v0.2 integrates an optional Apache-2.0 semantic end-of-turn ONNX model (`joey-zhou/openturn-zh-onnx`) alongside the rolling-buffer Voice Support verification stage.

---

## 3. Embedded Latency Waterfall & Enrollment HUD (`:8090`)

A lightweight Vue 3 web console compiled directly into the Rust binary serves two operational workflows with zero external web server setup:
- **Live Utterance Waterfall**: Displays the captured microphone waveform alongside a millisecond bar breakdown (`WakeVerify -> SpeakerID -> ASR -> TTS -> Total`) and rejection reasons (`WAKE_REJECTED`, `SPEAKER_DENIED`) for immediate acoustic tuning.
- **Household Voiceprint Enrollment**: Browser microphone capture or WAV upload to enroll, test, and revoke local speaker profiles stored exclusively in `./data` on the host machine.

---

## 4. Module Layout

```text
src/
  ├── main.rs            # CLI entrypoint, port config & speaker role invariants
  ├── wyoming/           # (M1) Wyoming JSONL + PCM framing & describe/ASR/TTS handlers
  ├── voice_support/     # (M1) HA 2026.12 :10900 /info, /run, /health server
  ├── onnx/              # (M1) Bounded CPU inference pool (ASR + Kokoro-82M + Voiceprint)
  ├── turn/              # (M2) Optional semantic end-of-turn (openturn-zh-onnx)
  └── hud/               # (M2) Live trace WebSocket & embedded Vue 3 static assets

web/                     # Embedded Vue 3 waveform, ms waterfall & enrollment HUD
docker-compose.yml       # Local Home Assistant 2026.12 + wyoming-one dev stack
```
