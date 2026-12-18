# Changelog

## 0.1.0

- Initial release of the `wyoming-one` Home Assistant Add-on (`amd64` + `aarch64`).
- Unified Wyoming TCP (`:10400`) ASR + Kokoro-82M streaming neural TTS and Home Assistant `2026.12` Voice Support (`:10900`) `/info`, `/run`, `/health`.
- Built-in Clean-Room household voiceprint verification (`Admin` / `Member` / `Child` / `Guest`) with restricted-command blocking.
- Embedded Vue 3 real-time waveform, millisecond latency waterfall & browser microphone enrollment HUD via Home Assistant Ingress (`:8090`).
- Optional Clean-Room semantic end-of-turn detector (`joey-zhou/openturn-zh-onnx`) via pure-Rust `tract-onnx`.
