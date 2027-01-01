#!/bin/sh
set -eu

OPTIONS_FILE="/data/options.json"

read_opt() {
  key="$1"
  default="$2"
  if [ -f "$OPTIONS_FILE" ]; then
    val="$(jq -r --arg k "$key" 'if .[$k] == null then "" else (.[$k] | tostring) end' "$OPTIONS_FILE")"
    if [ -n "$val" ]; then
      printf '%s' "$val"
      return
    fi
  fi
  printf '%s' "$default"
}

export WYOMING_ONE_MODELS_DIR="/data/models"
export WYOMING_ONE_DATA_DIR="/data/speakers"
export WYOMING_ONE_ASR_PROFILE="$(read_opt asr_profile whisper)"
export WYOMING_ONE_NO_SPEECH_GRACE_MS="$(read_opt no_speech_grace_ms 1500)"
export WYOMING_ONE_SPEAKER_THRESHOLD="$(read_opt speaker_threshold 0.62)"
export WYOMING_ONE_ONNX_THREADS="$(read_opt onnx_threads 2)"
export WYOMING_ONE_KEEP_WARM="$(read_opt keep_warm false)"
export WYOMING_ONE_SEMANTIC_TURN="$(read_opt semantic_turn true)"
export WYOMING_ONE_TURN_THRESHOLD="$(read_opt turn_threshold 0.55)"
export WYOMING_ONE_TURN_GRACE_MS="$(read_opt turn_grace_ms 1200)"
export WYOMING_ONE_ASR_LANG="$(read_opt asr_language "")"
export WYOMING_ONE_TTS_SID="$(read_opt default_tts_sid 3)"
export WYOMING_ONE_TTS_NORMALIZE="$(read_opt tts_normalize peak)"
export WYOMING_ONE_TTS_TARGET_DBFS="$(read_opt tts_target_dbfs -1.5)"
export WYOMING_ONE_TTS_GAIN_DB="$(read_opt tts_gain_db 0.0)"
export WYOMING_ONE_CHIME_ENABLED="$(read_opt chime_enabled false)"
export WYOMING_ONE_CHIME_WAKE_WAV="$(read_opt chime_wake_wav "")"
export WYOMING_ONE_CHIME_RESPONSE_WAV="$(read_opt chime_response_wav "")"
export WYOMING_ONE_INFERENCE_TIMEOUT_SECS="$(read_opt inference_timeout_secs 30)"
export WYOMING_ONE_RESTRICTED_KEYWORDS="$(read_opt restricted_keywords "")"

mkdir -p "$WYOMING_ONE_MODELS_DIR" "$WYOMING_ONE_DATA_DIR"

AUTO_PULL="$(read_opt auto_pull_models true)"
if [ "$AUTO_PULL" = "true" ]; then
  if ! wyoming-one --asr-profile "$WYOMING_ONE_ASR_PROFILE" doctor >/dev/null 2>&1; then
    echo "[wyoming-one add-on] Pulling Clean-Room ONNX models (asr_profile=$WYOMING_ONE_ASR_PROFILE) into $WYOMING_ONE_MODELS_DIR ..."
    wyoming-one --asr-profile "$WYOMING_ONE_ASR_PROFILE" pull-models
  fi
fi

exec wyoming-one serve --asr-profile "$WYOMING_ONE_ASR_PROFILE" --no-speech-grace-ms "$WYOMING_ONE_NO_SPEECH_GRACE_MS"
