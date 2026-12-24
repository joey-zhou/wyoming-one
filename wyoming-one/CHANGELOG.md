# Changelog

## 0.2.0

- Added OpenAI-compatible audio HTTP endpoints on `:8090` (`GET /v1/models`, `POST /v1/audio/transcriptions`, `POST /v1/audio/speech`) with CORS and optional speaker role response headers.
- Added selectable Clean-Room ASR profiles (`--asr-profile whisper|sensevoice|parakeet` and add-on option `asr_profile`) with isolated model subdirectories.
- Aligned post-wake no-speech grace with upstream `OHF-Voice/app-voice-support` PR #51 (`no_speech_grace_ms: 1500`, `stt-vad-waiting` event).
- Added the browser-based **Quick Voice Playground** card in the HUD for zero-HA hold-to-talk ASR + Voiceprint + Kokoro TTS + waterfall testing.

## 0.1.0

- Initial release of the `wyoming-one` Home Assistant Add-on (`amd64` + `aarch64`).
- Unified Wyoming TCP (`:10400`) ASR + Kokoro-82M streaming neural TTS and Home Assistant `2026.12` Voice Support (`:10900`) `/info`, `/run`, `/health`.
- Built-in Clean-Room household voiceprint verification (`Admin` / `Member` / `Child` / `Guest`) with restricted-command blocking.
- Embedded Vue 3 real-time waveform, millisecond latency waterfall & browser microphone enrollment HUD via Home Assistant Ingress (`:8090`).
- Optional Clean-Room semantic end-of-turn detector (`joey-zhou/openturn-zh-onnx`) via pure-Rust `tract-onnx`.
