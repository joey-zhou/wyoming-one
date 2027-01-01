# wyoming-one Home Assistant Add-on

Single-binary Rust CPU ONNX voice engine unifying **Wyoming (`:10400`)**, **Home Assistant `2026.12` Voice Support (`:10900`)**, **Kokoro-82M neural TTS**, **household speaker verification**, and the **embedded millisecond latency waterfall HUD (`:8090`, Ingress)**.

> Independent community add-on built to interoperate with Home Assistant `2026.12` and Open Home Foundation protocols (not affiliated with or endorsed by Nabu Casa or the Open Home Foundation).

## Quick Setup

1. Install and start the **wyoming-one** add-on. On first boot (`auto_pull_models: true`), Clean-Room Apache-2.0 / MIT ONNX models (~281 MB total) download automatically into `/data/models`.
2. In Home Assistant, go to **Settings → Devices & services → Add integration → Wyoming Protocol** and connect to `localhost:10400` (or the add-on hostname) to discover both STT and Kokoro-82M TTS.
3. For Home Assistant `2026.12` Next-Gen Voice second-opinion wake verification & endpointing, add **Voice Support** pointing to port `10900`.
4. Open **wyoming-one** in the Home Assistant sidebar (Ingress) to run the zero-HA **Quick Voice Playground**, view live audio waveforms and millisecond waterfall latency breakdowns, and enroll household voiceprints (`Admin` / `Member` / `Child`).
5. Point OpenAI-compatible apps (Open WebUI, LibreChat, `omi-ai`, SillyTavern) to `http://<host>:8090/v1` for drop-in Whisper ASR + Kokoro-82M TTS.

## Options

- `auto_pull_models`: Automatically download Clean-Room weights on startup if missing.
- `asr_profile`: Choose `whisper` (default, <200 MB RSS), `sensevoice` (fast ZH/EN/JA/KO/YUE int8), or `parakeet` (fast EN + 24 EU languages TDT).
- `no_speech_grace_ms`: Post-wake wait window before emitting `stt-vad-waiting` (default `1500` ms, aligned with `OHF-Voice/app-voice-support` PR #51; `0` disables).
- `speaker_threshold`: Cosine similarity threshold (`0.1`–`0.99`, default `0.62`) for household voiceprint identification.
- `onnx_threads`: CPU threads allocated per ONNX session (recommended `2` on Raspberry Pi 5 / N100).
- `keep_warm`: Keep all ONNX sessions resident simultaneously (`false` by default to keep steady-state RAM well under 200 MB).
- `semantic_turn`: Hold mid-sentence hesitation pauses before firing `stt-vad-end` (supports `zzq980308/openturn-zh-onnx` placed in `/data/models/turn`).
- `tts_normalize` / `tts_target_dbfs` / `tts_gain_db`: Peak/RMS loudness normalization and soft-clipper gain boost for quiet voice satellites (also exposed per request on `POST /v1/audio/speech`).
- `chime_enabled` / `chime_wake_wav` / `chime_response_wav`: Built-in synthesized earcons or custom WAV chimes previewable at `GET /api/chime?kind=wake|response|error`.
- `inference_timeout_secs`: Per-call ONNX timeout and circuit breaker protection surfaced in `GET /api/diagnostics`.
- `restricted_keywords`: Comma-separated phrases blocked for `Child` and `Guest` speakers (e.g. door locks, alarm disarming).
