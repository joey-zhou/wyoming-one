# Changelog

## 0.3.0

- Added configurable pure-Rust Peak/RMS loudness normalization and smooth soft-clipper for TTS and chime playback (`WYOMING_ONE_TTS_NORMALIZE`, `WYOMING_ONE_TTS_TARGET_DBFS`, `WYOMING_ONE_TTS_GAIN_DB`, and optional OpenAI `/v1/audio/speech` fields `normalize`, `target_dbfs`, `gain_db`, `chime`), addressing quiet satellite playback (`OHF-Voice/linux-voice-assistant#290`).
- Added built-in click-free wake/response/error chime synthesis and custom WAV chime loading (`WYOMING_ONE_CHIME_ENABLED`, `WYOMING_ONE_CHIME_WAKE_WAV`, `WYOMING_ONE_CHIME_RESPONSE_WAV`, and `GET /api/chime`), addressing custom notification sounds (`#747`).
- Added per-pipeline inference timeouts, circuit breakers, structured error codes (`MODEL_MISSING`, `AUDIO_SILENT`, `SAMPLE_RATE_INVALID`, `INFERENCE_TIMEOUT`, `CIRCUIT_OPEN`), and `GET /api/diagnostics` self-check reporting so single faults never drop persistent Wyoming TCP connections (`#765`).
- Upgraded the embedded Vue 3 HUD with an interactive **Voiceprint Gate Live Simulator** (Cosine vs Threshold meter + restricted command denial card), playground loudness/chime controls, and live diagnostics panel.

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
- Optional Clean-Room semantic end-of-turn detector (`zzq980308/openturn-zh-onnx`) via pure-Rust `tract-onnx`.
