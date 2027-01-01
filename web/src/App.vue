<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';
import type {
  DiagnosticsResponse,
  LoudnessMode,
  PlaygroundResult,
  SpeakerMatch,
  SpeakerRole,
  SpeakerSummary,
  StageTiming,
  StatusResponse,
  UtteranceTrace,
  VerboseTranscription,
} from './types';
import { startMicWavRecording, type MicRecordingHandle } from './utils/wav';

const status = ref<StatusResponse | null>(null);
const diagnostics = ref<DiagnosticsResponse | null>(null);
const diagBusy = ref(false);
const traces = ref<UtteranceTrace[]>([]);
const speakers = ref<SpeakerSummary[]>([]);
const wsConnected = ref(false);
const filterMode = ref<'all' | 'blocked' | 'wyoming' | 'voice_support' | 'openai'>('all');

// Quick Voice Playground (zero-HA end-to-end test via OpenAI /v1/audio/*)
const pgVoice = ref('alloy');
const pgLang = ref('');
const pgSpeed = ref(1.0);
const pgNorm = ref<LoudnessMode>('peak');
const pgGainDb = ref(0);
const pgChime = ref(false);
const pgState = ref<'idle' | 'recording' | 'running'>('idle');
const pgLevel = ref(0);
const pgStatus = ref('');
const pgResult = ref<PlaygroundResult | null>(null);
const pgFileInput = ref<HTMLInputElement | null>(null);
const pgAudioEl = ref<HTMLAudioElement | null>(null);
let pgRec: MicRecordingHandle | null = null;
let pgRecStartedAt = 0;

// Voiceprint Gate Live Simulator state
const SIM_COMMANDS = [
  { id: 'lock_zh', label: '打开前门锁', restricted: true, zh: true },
  { id: 'lock_en', label: 'Unlock front door', restricted: true, zh: false },
  { id: 'alarm_zh', label: '关闭安防警报', restricted: true, zh: true },
  { id: 'light_zh', label: '打开客厅灯', restricted: false, zh: true },
] as const;

const simSource = ref<'simulated' | 'live'>('simulated');
const simName = ref('Stranger');
const simRole = ref<SpeakerRole>('guest');
const simScore = ref(0.31);
const simCommandId = ref<(typeof SIM_COMMANDS)[number]['id']>('lock_zh');
const simPlaying = ref(false);
const simNote = ref('');
let chimeAudio: HTMLAudioElement | null = null;

// Household speaker enrollment & live verification state
const speakerName = ref('');
const speakerRole = ref<Exclude<SpeakerRole, 'guest'>>('admin');
const busyMode = ref<'idle' | 'rec_enroll' | 'rec_verify' | 'uploading'>('idle');
const micLevel = ref(0);
const feedbackText = ref('');
const feedbackTone = ref<'neutral' | 'ok' | 'bad'>('neutral');
const fileInput = ref<HTMLInputElement | null>(null);

let activeRec: MicRecordingHandle | null = null;
let recTimer: number | null = null;
let ws: WebSocket | null = null;
let reconnectTimer: number | null = null;

const simThreshold = computed(() => status.value?.speaker_threshold ?? 0.62);
const simCommand = computed(
  () => SIM_COMMANDS.find((c) => c.id === simCommandId.value) ?? SIM_COMMANDS[0],
);
const simMatched = computed(() => simScore.value >= simThreshold.value);
const simEffectiveRole = computed<SpeakerRole>(() => (simMatched.value ? simRole.value : 'guest'));
const simEffectiveName = computed(() => (simMatched.value ? simName.value : 'Guest'));
const simAllowed = computed(
  () =>
    !simCommand.value.restricted ||
    simEffectiveRole.value === 'admin' ||
    simEffectiveRole.value === 'member',
);
const simRefusalText = computed(() =>
  simCommand.value.zh
    ? '抱歉，当前说话人没有执行该受限操作的权限。'
    : 'Sorry, your voice is not authorized for that restricted action.',
);
const diagIssues = computed(
  () => diagnostics.value?.checks.filter((c) => c.status !== 'ok') ?? [],
);

function applySimPreset(name: string, role: SpeakerRole, score: number) {
  simSource.value = 'simulated';
  simName.value = name;
  simRole.value = role;
  simScore.value = score;
  simNote.value = '';
}

function onSimSliderInput() {
  simSource.value = 'simulated';
  if (simRole.value === 'guest' && simScore.value >= simThreshold.value) {
    simName.value = 'Dad';
    simRole.value = 'admin';
  }
}

async function previewChime(kind: 'wake' | 'response' | 'error') {
  try {
    const url = `./api/chime?kind=${kind}&normalize=${encodeURIComponent(pgNorm.value)}&gain_db=${pgGainDb.value}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(await res.text());
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    chimeAudio?.pause();
    chimeAudio = new Audio(objUrl);
    chimeAudio.onended = () => URL.revokeObjectURL(objUrl);
    await chimeAudio.play();
  } catch (err) {
    simNote.value = err instanceof Error ? err.message : String(err);
  }
}

async function playSimDenial() {
  if (simPlaying.value) return;
  simPlaying.value = true;
  simNote.value = '';
  try {
    await previewChime(simAllowed.value ? 'response' : 'error');
    const text = simAllowed.value
      ? simCommand.value.zh
        ? `声纹验证通过，正在执行：${simCommand.value.label}`
        : `Voice verified. Executing: ${simCommand.value.label}`
      : simRefusalText.value;
    const res = await fetch('./v1/audio/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: 'tts-1',
        input: text,
        voice: simCommand.value.zh ? 'kokoro-zh-xiaobei' : 'kokoro-en-heart',
        normalize: pgNorm.value,
        target_dbfs: pgNorm.value === 'rms' ? -16.0 : -1.5,
        gain_db: pgGainDb.value,
        response_format: 'wav',
      }),
    });
    if (!res.ok) {
      throw new Error(await extractApiError(res));
    }
    const blob = await res.blob();
    const objUrl = URL.createObjectURL(blob);
    const audio = new Audio(objUrl);
    audio.onended = () => URL.revokeObjectURL(objUrl);
    await audio.play();
  } catch (err) {
    simNote.value = `TTS preview unavailable: ${err instanceof Error ? err.message : String(err)}`;
  } finally {
    simPlaying.value = false;
  }
}

async function refreshDiagnostics() {
  diagBusy.value = true;
  try {
    const res = await fetch('./api/diagnostics');
    if (res.ok) diagnostics.value = await res.json();
  } catch {
    // Preserve last diagnostics snapshot during reconnect.
  } finally {
    diagBusy.value = false;
  }
}

const filteredTraces = computed(() =>
  traces.value.filter((t) => {
    if (filterMode.value === 'blocked') return t.verdict !== 'OK';
    if (filterMode.value === 'wyoming') return t.protocol === 'wyoming';
    if (filterMode.value === 'voice_support') return t.protocol === 'voice_support';
    if (filterMode.value === 'openai') return t.protocol === 'openai';
    return true;
  }),
);

async function refreshMeta() {
  try {
    const [stRes, spkRes, diagRes] = await Promise.all([
      fetch('./api/status'),
      fetch('./api/speakers'),
      fetch('./api/diagnostics'),
    ]);
    if (stRes.ok) status.value = await stRes.json();
    if (spkRes.ok) speakers.value = await spkRes.json();
    if (diagRes.ok) diagnostics.value = await diagRes.json();
  } catch {
    // Keep last known snapshot during brief reconnects.
  }
}

function connectWs() {
  // Resolve relative to current page URL so both standalone :8090 and Home Assistant Ingress subpaths work.
  const wsUrl = new URL('./ws/traces', window.location.href);
  wsUrl.protocol = wsUrl.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(wsUrl.toString());
  ws.onopen = () => {
    wsConnected.value = true;
  };
  ws.onmessage = (event) => {
    try {
      const trace: UtteranceTrace = JSON.parse(event.data);
      const existsIdx = traces.value.findIndex((t) => t.id === trace.id);
      if (existsIdx >= 0) {
        traces.value[existsIdx] = trace;
      } else {
        traces.value.unshift(trace);
        if (traces.value.length > 80) traces.value.pop();
      }
      refreshMeta();
    } catch {
      // Ignore malformed frames.
    }
  };
  ws.onclose = () => {
    wsConnected.value = false;
    reconnectTimer = window.setTimeout(connectWs, 1500);
  };
  ws.onerror = () => {
    ws?.close();
  };
}

function setFeedback(text: string, tone: 'neutral' | 'ok' | 'bad' = 'neutral') {
  feedbackText.value = text;
  feedbackTone.value = tone;
}

async function toggleMicEnroll() {
  if (busyMode.value === 'rec_enroll') {
    await finishMicEnroll();
    return;
  }
  const name = speakerName.value.trim();
  if (!name) {
    setFeedback('Enter a household member name before recording.', 'bad');
    return;
  }
  try {
    busyMode.value = 'rec_enroll';
    setFeedback(`Recording 3s voice sample for ${name} (${speakerRole.value})... Speak naturally.`);
    activeRec = await startMicWavRecording((lvl) => {
      micLevel.value = lvl;
    });
    recTimer = window.setTimeout(() => {
      void finishMicEnroll();
    }, 3000);
  } catch (err) {
    busyMode.value = 'idle';
    setFeedback(err instanceof Error ? err.message : String(err), 'bad');
  }
}

async function finishMicEnroll() {
  if (recTimer !== null) {
    window.clearTimeout(recTimer);
    recTimer = null;
  }
  if (!activeRec) return;
  const handle = activeRec;
  activeRec = null;
  busyMode.value = 'uploading';
  try {
    const wav = await handle.stop();
    await uploadEnrollWav(speakerName.value.trim(), speakerRole.value, wav);
  } catch (err) {
    setFeedback(err instanceof Error ? err.message : String(err), 'bad');
  } finally {
    busyMode.value = 'idle';
    micLevel.value = 0;
  }
}

async function toggleMicVerify() {
  if (busyMode.value === 'rec_verify') {
    await finishMicVerify();
    return;
  }
  try {
    busyMode.value = 'rec_verify';
    setFeedback('Recording 2.5s sample to verify speaker identity...');
    activeRec = await startMicWavRecording((lvl) => {
      micLevel.value = lvl;
    });
    recTimer = window.setTimeout(() => {
      void finishMicVerify();
    }, 2500);
  } catch (err) {
    busyMode.value = 'idle';
    setFeedback(err instanceof Error ? err.message : String(err), 'bad');
  }
}

async function finishMicVerify() {
  if (recTimer !== null) {
    window.clearTimeout(recTimer);
    recTimer = null;
  }
  if (!activeRec) return;
  const handle = activeRec;
  activeRec = null;
  busyMode.value = 'uploading';
  try {
    const wav = await handle.stop();
    const res = await fetch('./api/speakers/verify', {
      method: 'POST',
      headers: { 'Content-Type': 'audio/wav' },
      body: wav,
    });
    if (!res.ok) {
      throw new Error(await res.text());
    }
    const matched: SpeakerMatch = await res.json();
    simSource.value = 'live';
    simName.value = matched.speaker_name;
    simRole.value = matched.role;
    simScore.value = matched.score;
    const allowed = matched.role === 'admin' || matched.role === 'member';
    setFeedback(
      `Matched: ${matched.speaker_name} (${matched.role}) · cosine=${matched.score.toFixed(3)} (threshold ${matched.threshold})`,
      allowed ? 'ok' : 'bad',
    );
  } catch (err) {
    setFeedback(err instanceof Error ? err.message : String(err), 'bad');
  } finally {
    busyMode.value = 'idle';
    micLevel.value = 0;
  }
}

function triggerWavUpload() {
  if (!speakerName.value.trim()) {
    setFeedback('Enter a household member name before uploading a WAV.', 'bad');
    return;
  }
  fileInput.value?.click();
}

async function onFileSelected(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  busyMode.value = 'uploading';
  try {
    await uploadEnrollWav(speakerName.value.trim(), speakerRole.value, file);
  } catch (err) {
    setFeedback(err instanceof Error ? err.message : String(err), 'bad');
  } finally {
    busyMode.value = 'idle';
  }
}

async function uploadEnrollWav(name: string, role: string, wav: Blob) {
  const url = `./api/speakers/enroll?name=${encodeURIComponent(name)}&role=${encodeURIComponent(role)}`;
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'audio/wav' },
    body: wav,
  });
  if (!res.ok) {
    throw new Error(await res.text());
  }
  const saved: SpeakerSummary = await res.json();
  setFeedback(
    `Enrolled ${saved.name} (${saved.role}, ${saved.embedding_dim}d, ${saved.sample_count}x) in local ./data.`,
    'ok',
  );
  speakerName.value = '';
  await refreshMeta();
}

async function revokeSpeaker(id: string, name: string) {
  const res = await fetch(`./api/speakers/${encodeURIComponent(id)}`, { method: 'DELETE' });
  if (res.ok) {
    setFeedback(`Revoked local voiceprint "${name}".`, 'neutral');
    await refreshMeta();
  }
}

function revokePgAudioUrl() {
  if (pgResult.value?.ttsUrl) {
    URL.revokeObjectURL(pgResult.value.ttsUrl);
  }
}

async function startPlaygroundHold() {
  if (pgState.value !== 'idle' || busyMode.value !== 'idle') return;
  try {
    pgState.value = 'recording';
    pgStatus.value = 'Listening… release to run ASR → SpeakerID → Kokoro TTS.';
    pgRecStartedAt = performance.now();
    window.addEventListener('pointerup', onWindowPointerUp, { once: true });
    window.addEventListener('pointercancel', onWindowPointerUp, { once: true });
    pgRec = await startMicWavRecording((lvl) => {
      pgLevel.value = lvl;
    });
  } catch (err) {
    window.removeEventListener('pointerup', onWindowPointerUp);
    window.removeEventListener('pointercancel', onWindowPointerUp);
    pgState.value = 'idle';
    pgLevel.value = 0;
    pgStatus.value = err instanceof Error ? err.message : String(err);
  }
}

function onWindowPointerUp() {
  window.removeEventListener('pointerup', onWindowPointerUp);
  window.removeEventListener('pointercancel', onWindowPointerUp);
  void finishPlaygroundHold();
}

async function finishPlaygroundHold() {
  if (!pgRec) {
    pgState.value = 'idle';
    return;
  }
  const elapsedMs = performance.now() - pgRecStartedAt;
  const handle = pgRec;
  pgRec = null;
  pgLevel.value = 0;
  try {
    const wav = await handle.stop();
    if (elapsedMs < 250) {
      pgState.value = 'idle';
      pgStatus.value = 'Hold the button for at least 0.3s while speaking.';
      return;
    }
    await runPlaygroundPipeline(wav, 'playground.wav');
  } catch (err) {
    pgState.value = 'idle';
    pgStatus.value = err instanceof Error ? err.message : String(err);
  }
}

function triggerPlaygroundUpload() {
  if (pgState.value !== 'idle') return;
  pgFileInput.value?.click();
}

async function onPlaygroundFile(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = '';
  if (!file) return;
  await runPlaygroundPipeline(file, file.name || 'sample.wav');
}

async function runPlaygroundPipeline(wav: Blob, filename: string) {
  pgState.value = 'running';
  pgStatus.value = 'Running OpenAI /v1/audio/transcriptions + /v1/audio/speech…';
  revokePgAudioUrl();

  try {
    const form = new FormData();
    form.append('file', wav, filename);
    form.append('model', 'whisper-1');
    form.append('response_format', 'verbose_json');
    if (pgLang.value) {
      form.append('language', pgLang.value);
    }

    const t0 = performance.now();
    const asrRes = await fetch('./v1/audio/transcriptions', {
      method: 'POST',
      body: form,
    });
    if (!asrRes.ok) {
      throw new Error(await extractApiError(asrRes));
    }
    const tr: VerboseTranscription = await asrRes.json();
    const stages: StageTiming[] = [...tr.stages];
    const asrSpanMs = Math.max(tr.total_ms, Math.round(performance.now() - t0));

    const speakText =
      tr.speaker && !tr.speaker.authorized && tr.speaker.refusal_text
        ? tr.speaker.refusal_text
        : tr.text.trim();

    let ttsUrl: string | null = null;
    let ttsTtfbMs: number | null = null;
    let totalMs = asrSpanMs;

    if (speakText) {
      const ttsStart = performance.now();
      const ttsRes = await fetch('./v1/audio/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: 'tts-1',
          input: speakText,
          voice: pgVoice.value,
          speed: pgSpeed.value,
          normalize: pgNorm.value,
          target_dbfs: pgNorm.value === 'rms' ? -16.0 : -1.5,
          gain_db: pgGainDb.value,
          chime: pgChime.value,
          response_format: 'wav',
        }),
      });
      if (!ttsRes.ok) {
        throw new Error(await extractApiError(ttsRes));
      }
      const ttsBlob = await ttsRes.blob();
      const measuredTts = Math.round(performance.now() - ttsStart);
      const headerTts = Number(ttsRes.headers.get('X-TTS-Ms'));
      const headerTtfb = Number(ttsRes.headers.get('X-TTS-TTFB-Ms'));
      const ttsDur = Number.isFinite(headerTts) && headerTts > 0 ? headerTts : measuredTts;
      ttsTtfbMs = Number.isFinite(headerTtfb) && headerTtfb > 0 ? headerTtfb : ttsDur;
      stages.push({
        stage: 'TTS',
        start_ms: asrSpanMs,
        duration_ms: ttsDur,
        status: 'ok',
        detail: `Kokoro (${pgVoice.value}) TTFB=${ttsTtfbMs}ms`,
      });
      totalMs = asrSpanMs + ttsDur;
      ttsUrl = URL.createObjectURL(ttsBlob);
    }

    pgResult.value = {
      transcript: tr.text,
      durationSec: tr.duration,
      speaker: tr.speaker ?? null,
      ttsUrl,
      ttsTtfbMs,
      stages,
      totalMs,
      waveform: tr.waveform,
    };
    if (tr.speaker) {
      simSource.value = 'live';
      simName.value = tr.speaker.name;
      simRole.value = tr.speaker.role;
      simScore.value = tr.speaker.score;
    }
    pgStatus.value = '';
    if (ttsUrl) {
      window.setTimeout(() => {
        void pgAudioEl.value?.play().catch(() => {});
      }, 40);
    }
    void refreshMeta();
  } catch (err) {
    pgResult.value = {
      transcript: '',
      durationSec: 0,
      speaker: null,
      ttsUrl: null,
      ttsTtfbMs: null,
      stages: [],
      totalMs: 0,
      waveform: [],
      error: err instanceof Error ? err.message : String(err),
    };
    pgStatus.value = '';
  } finally {
    pgState.value = 'idle';
  }
}

async function extractApiError(res: Response): Promise<string> {
  const txt = await res.text();
  try {
    const parsed = JSON.parse(txt);
    return parsed?.error?.message || txt || `HTTP ${res.status}`;
  } catch {
    return txt || `HTTP ${res.status}`;
  }
}

function barStyle(startMs: number, durMs: number, totalMs: number) {
  const span = Math.max(totalMs, 1);
  const left = Math.min(95, (startMs / span) * 100);
  const width = Math.max(2, Math.min(100 - left, (durMs / span) * 100));
  return { left: `${left.toFixed(1)}%`, width: `${width.toFixed(1)}%` };
}

function formatTime(tsMs: number) {
  const d = new Date(tsMs);
  return d.toTimeString().slice(0, 8);
}

onMounted(() => {
  void refreshMeta();
  connectWs();
});

onBeforeUnmount(() => {
  if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
  if (recTimer !== null) window.clearTimeout(recTimer);
  window.removeEventListener('pointerup', onWindowPointerUp);
  window.removeEventListener('pointercancel', onWindowPointerUp);
  revokePgAudioUrl();
  ws?.close();
});
</script>

<template>
  <div class="shell">
    <header class="topbar">
      <div class="brand-wrap">
        <span class="brand-dot" :class="{ live: wsConnected }" />
        <div>
          <div class="brand-title">wyoming-one · Live Millisecond Waterfall HUD</div>
          <div class="brand-sub">
            Wyoming :{{ status?.wyoming_port ?? 10400 }} · HA 2026.12 Voice Support :{{
              status?.voice_support_port ?? 10900
            }} · OpenAI Audio API :{{ status?.hud_port ?? 8090 }}/v1
          </div>
        </div>
      </div>

      <div v-if="status" class="pills">
        <span class="pill">v<b>{{ status.version }}</b></span>
        <span class="pill">ASR <b>{{ status.asr_profile.toUpperCase() }}</b></span>
        <span class="pill">Grace <b>{{ (status.no_speech_grace_ms / 1000).toFixed(1) }}s</b></span>
        <span
          class="pill"
          :class="{ 'rss-ok': status.rss_mb != null && status.rss_mb < 200 }"
        >
          RSS <b>{{ status.rss_mb != null ? `${status.rss_mb} MB` : 'host' }}</b>
        </span>
        <span class="pill">p50 <b>{{ status.summary.p50_total_ms }}ms</b></span>
        <span class="pill">p95 <b>{{ status.summary.p95_total_ms }}ms</b></span>
        <span class="pill">Blocked <b>{{ status.summary.blocked_traces }}</b></span>
        <span class="pill">Threshold <b>{{ status.speaker_threshold }}</b></span>
        <span class="pill" :class="{ 'turn-on': status.semantic_turn_enabled }">
          SemanticTurn
          <b>
            {{
              !status.semantic_turn_enabled
                ? 'OFF'
                : status.semantic_turn_onnx_loaded
                  ? 'ONNX'
                  : 'ON'
            }}
          </b>
        </span>
      </div>
    </header>

    <div class="layout">
      <div>
        <section class="panel playground-panel">
          <div class="panel-head">
            <h2 class="panel-title">Quick Voice Playground (Zero-HA · OpenAI /v1/audio/*)</h2>
            <span class="pg-api-hint">
              Drop-in URL: <code>/v1</code>
            </span>
          </div>

          <div class="pg-controls">
            <button
              class="btn hold-talk"
              :class="{ recording: pgState === 'recording' }"
              :disabled="pgState === 'running' || busyMode !== 'idle'"
              @pointerdown.prevent="startPlaygroundHold"
            >
              {{
                pgState === 'recording'
                  ? 'Release to Run…'
                  : pgState === 'running'
                    ? 'Processing…'
                    : 'Hold to Talk'
              }}
            </button>
            <button
              class="btn"
              :disabled="pgState !== 'idle'"
              @click="triggerPlaygroundUpload"
            >
              Upload WAV
            </button>
            <select v-model="pgVoice" class="pg-select" aria-label="Kokoro voice">
              <option value="alloy">Voice: Auto (EN Heart / ZH Xiaobei)</option>
              <option value="kokoro-en-heart">EN · af_heart</option>
              <option value="kokoro-en-bella">EN · af_bella</option>
              <option value="kokoro-en-adam">EN · am_adam</option>
              <option value="kokoro-zh-xiaobei">ZH · zf_xiaobei</option>
              <option value="kokoro-zh-xiaoxiao">ZH · zf_xiaoxiao</option>
              <option value="kokoro-zh-yunjian">ZH · zm_yunjian</option>
            </select>
            <select v-model="pgLang" class="pg-select" aria-label="ASR language">
              <option value="">Lang: Auto</option>
              <option value="en">EN</option>
              <option value="zh">ZH</option>
            </select>
            <select v-model.number="pgSpeed" class="pg-select" aria-label="TTS speed">
              <option :value="0.85">0.85x</option>
              <option :value="1.0">1.0x</option>
              <option :value="1.15">1.15x</option>
              <option :value="1.25">1.25x</option>
            </select>
          </div>

          <input
            ref="pgFileInput"
            type="file"
            accept=".wav,audio/wav,.pcm"
            style="display: none"
            @change="onPlaygroundFile"
          />

          <div class="pg-audio-row">
            <select v-model="pgNorm" class="pg-select" aria-label="Loudness normalization">
              <option value="peak">Norm: Peak (-1.5 dBFS)</option>
              <option value="rms">Norm: RMS (-16 dBFS)</option>
              <option value="off">Norm: Off</option>
            </select>
            <select v-model.number="pgGainDb" class="pg-select" aria-label="Output gain">
              <option :value="0">Gain: 0 dB</option>
              <option :value="3">Gain: +3 dB</option>
              <option :value="6">Gain: +6 dB</option>
              <option :value="9">Gain: +9 dB</option>
            </select>
            <label class="pg-check">
              <input v-model="pgChime" type="checkbox" />
              Prepend Chime
            </label>
            <button class="btn mini" @click="previewChime('wake')">Test Wake Chime</button>
            <button class="btn mini" @click="previewChime('response')">Test Reply Chime</button>
          </div>

          <div class="meter">
            <div class="meter-fill" :style="{ width: `${Math.round(pgLevel * 100)}%` }" />
          </div>

          <div v-if="pgStatus" class="feedback">{{ pgStatus }}</div>

          <div
            v-if="pgResult"
            class="pg-result"
            :class="{
              blocked:
                !!pgResult.error || (pgResult.speaker != null && !pgResult.speaker.authorized),
            }"
          >
            <div v-if="pgResult.error" class="rejection-banner">
              {{ pgResult.error }}
            </div>
            <template v-else>
              <div class="pg-result-head">
                <div>
                  <span
                    v-if="pgResult.speaker"
                    class="badge"
                    :class="pgResult.speaker.authorized ? 'ok' : 'bad'"
                  >
                    {{ pgResult.speaker.name }} · {{ pgResult.speaker.role.toUpperCase() }} ({{
                      pgResult.speaker.score.toFixed(2)
                    }})
                  </span>
                  <span v-else class="badge opt">NO VOICEPRINTS ENROLLED</span>
                </div>
                <span class="meta-dim">
                  Audio {{ pgResult.durationSec.toFixed(2) }}s · Total
                  <b>{{ pgResult.totalMs }}ms</b>
                </span>
              </div>

              <div class="transcript">
                {{ pgResult.transcript ? `“${pgResult.transcript}”` : '(No speech detected)' }}
              </div>
              <div
                v-if="pgResult.speaker && !pgResult.speaker.authorized && pgResult.speaker.blocked_reason"
                class="rejection-banner"
              >
                {{ pgResult.speaker.blocked_reason }}
              </div>

              <audio
                v-if="pgResult.ttsUrl"
                ref="pgAudioEl"
                class="pg-audio"
                :src="pgResult.ttsUrl"
                controls
              />

              <div v-if="pgResult.stages.length" class="wf-rows">
                <div v-for="(st, idx) in pgResult.stages" :key="idx" class="wf-row">
                  <span class="wf-label">{{ st.stage }}</span>
                  <div class="wf-track">
                    <div
                      class="wf-bar"
                      :class="st.stage"
                      :style="barStyle(st.start_ms, st.duration_ms, pgResult.totalMs)"
                    />
                  </div>
                  <span class="wf-ms">{{ st.duration_ms }}ms</span>
                  <span v-if="st.detail" class="wf-detail">{{ st.detail }}</span>
                </div>
              </div>
            </template>
          </div>
        </section>

        <section class="panel gate-panel">
          <div class="panel-head">
            <h2 class="panel-title">Voiceprint Gate Live Simulator (Cosine vs Threshold)</h2>
            <span class="badge" :class="simSource === 'live' ? 'ok' : 'opt'">
              {{ simSource === 'live' ? 'LIVE MIC' : 'SIMULATED' }}
            </span>
          </div>

          <div class="gate-controls">
            <button class="chip" @click="applySimPreset('Dad', 'admin', 0.86)">
              Admin · Dad (0.86)
            </button>
            <button class="chip" @click="applySimPreset('Kid', 'child', 0.71)">
              Child · Kid (0.71)
            </button>
            <button class="chip" @click="applySimPreset('Stranger', 'guest', 0.31)">
              Guest · Stranger (0.31)
            </button>
            <select v-model="simCommandId" class="pg-select" aria-label="Test command">
              <option v-for="cmd in SIM_COMMANDS" :key="cmd.id" :value="cmd.id">
                {{ cmd.label }} ({{ cmd.restricted ? 'Restricted' : 'Open' }})
              </option>
            </select>
          </div>

          <div class="gate-meter-box">
            <div class="gate-meter-head">
              <span>
                Candidate: <b>{{ simEffectiveName }}</b>
                <span class="meta-dim"> ({{ simEffectiveRole.toUpperCase() }})</span>
              </span>
              <span class="gate-score-num" :class="simMatched ? 'pass' : 'fail'">
                {{ simScore.toFixed(3) }}
              </span>
            </div>

            <div class="gate-track">
              <div
                class="gate-fill"
                :class="simMatched ? 'pass' : 'fail'"
                :style="{ width: `${Math.round(Math.min(1, Math.max(0, simScore)) * 100)}%` }"
              />
              <div
                class="gate-threshold-line"
                :style="{ left: `${(simThreshold * 100).toFixed(1)}%` }"
              >
                <span class="gate-threshold-tag">TH {{ simThreshold.toFixed(2) }}</span>
              </div>
              <div
                class="gate-thumb"
                :style="{ left: `${(Math.min(1, Math.max(0, simScore)) * 100).toFixed(1)}%` }"
              />
            </div>

            <input
              v-model.number="simScore"
              type="range"
              min="0"
              max="1"
              step="0.01"
              class="gate-slider"
              aria-label="Simulated cosine similarity score"
              @input="onSimSliderInput"
            />
            <div class="gate-scale">
              <span>0.00 Stranger</span>
              <span>Threshold {{ simThreshold.toFixed(2) }}</span>
              <span>1.00 Exact Match</span>
            </div>
          </div>

          <div class="gate-verdict-card" :class="{ blocked: !simAllowed }">
            <div class="gate-verdict-top">
              <span class="badge" :class="simAllowed ? 'ok' : 'bad'">
                {{ simAllowed ? 'ALLOWED' : 'BLOCKED' }}
              </span>
              <span class="gate-verdict-title">
                {{ simAllowed ? `“${simCommand.label}” PERMITTED` : `Speaker: ${simEffectiveName} -> “${simCommand.label}” DENIED` }}
              </span>
              <button class="btn mini" :disabled="simPlaying" @click="playSimDenial">
                {{ simPlaying ? 'Playing…' : simAllowed ? 'Play Confirm' : 'Play Refusal' }}
              </button>
            </div>
            <div class="gate-verdict-sub">
              {{
                simAllowed
                  ? `Score ${simScore.toFixed(2)} ${simMatched ? '>=' : '<'} ${simThreshold.toFixed(2)} · role=${simEffectiveRole.toUpperCase()} passes local policy.`
                  : `Refusal TTS: “${simRefusalText}” (suppressed before Home Assistant executes intent).`
              }}
            </div>
            <div v-if="simNote" class="diag-hint">{{ simNote }}</div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Live Utterance Waveform &amp; Millisecond Waterfall</h2>
            <div class="filter-bar">
              <button
                class="chip"
                :class="{ active: filterMode === 'all' }"
                @click="filterMode = 'all'"
              >
                All ({{ traces.length }})
              </button>
              <button
                class="chip"
                :class="{ active: filterMode === 'blocked' }"
                @click="filterMode = 'blocked'"
              >
                Blocked
              </button>
              <button
                class="chip"
                :class="{ active: filterMode === 'wyoming' }"
                @click="filterMode = 'wyoming'"
              >
                Wyoming
              </button>
              <button
                class="chip"
                :class="{ active: filterMode === 'voice_support' }"
                @click="filterMode = 'voice_support'"
              >
                Voice Support
              </button>
              <button
                class="chip"
                :class="{ active: filterMode === 'openai' }"
                @click="filterMode = 'openai'"
              >
                OpenAI
              </button>
            </div>
          </div>

        <div class="legend">
          <span><i style="background: var(--stage-wake)" />WakeVerify</span>
          <span><i style="background: var(--stage-turn)" />SemanticTurn</span>
          <span><i style="background: var(--stage-endpoint)" />Endpoint</span>
          <span><i style="background: var(--stage-spk)" />SpeakerID</span>
          <span><i style="background: var(--stage-asr)" />ASR</span>
          <span><i style="background: var(--stage-tts)" />TTS</span>
        </div>

        <div v-if="!filteredTraces.length" class="empty-hint">
          Waiting for voice interactions on Wyoming :10400, HA Voice Support :10900, or OpenAI /v1/audio/*…
        </div>

        <div v-else class="trace-list">
          <article
            v-for="t in filteredTraces.slice(0, 40)"
            :key="t.id"
            class="trace-card"
            :class="{ rejected: t.verdict !== 'OK' }"
          >
            <div class="trace-top">
              <div class="trace-left">
                <span class="badge" :class="t.verdict === 'OK' ? 'ok' : 'bad'">
                  {{ t.verdict }}
                </span>
                <b>{{ t.protocol }}</b>
                <span v-if="t.satellite_id" class="meta-dim">{{ t.satellite_id }}</span>
                <span class="meta-dim">{{ formatTime(t.timestamp_ms) }}</span>
              </div>
              <div class="trace-right">
                <span v-if="t.speaker_name">
                  Speaker: <b>{{ t.speaker_name }}</b>
                  <span class="meta-dim">
                    ({{ t.speaker_role }}, {{ t.speaker_score ?? 0 }})
                  </span>
                </span>
                <span>Total <b>{{ t.total_ms }}ms</b></span>
              </div>
            </div>

            <div v-if="t.transcript" class="transcript">“{{ t.transcript }}”</div>
            <div v-if="t.rejection_reason" class="rejection-banner">
              {{ t.rejection_reason }}
            </div>

            <svg
              v-if="t.waveform && t.waveform.length"
              class="waveform-svg"
              :viewBox="`0 0 ${t.waveform.length * 6} 36`"
              preserveAspectRatio="none"
            >
              <rect
                v-for="(v, idx) in t.waveform"
                :key="idx"
                :x="idx * 6 + 1"
                :y="18 - Math.max(1.5, v * 17)"
                width="4"
                :height="Math.max(3, v * 34)"
                rx="1"
                :fill="t.verdict === 'OK' ? '#38bdf8' : '#f87171'"
                fill-opacity="0.72"
              />
            </svg>

            <div class="wf-rows">
              <template v-for="(st, sIdx) in t.stages" :key="sIdx">
                <div class="wf-row">
                  <span class="wf-label">{{ st.stage }}</span>
                  <div class="wf-track">
                    <div
                      class="wf-bar"
                      :class="st.stage"
                      :style="barStyle(st.start_ms, st.duration_ms, t.total_ms)"
                    />
                  </div>
                  <span class="wf-ms">{{ st.duration_ms }}ms</span>
                  <span v-if="st.detail" class="wf-detail">{{ st.detail }}</span>
                </div>
              </template>
            </div>
          </article>
        </div>
        </section>
      </div>

      <aside>
        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Household Voiceprint Enrollment (./data)</h2>
          </div>

          <div class="form-row">
            <input
              v-model="speakerName"
              class="input"
              placeholder="Name (e.g. Dad, Mom, Kid)"
              maxlength="32"
            />
          </div>

          <div class="role-group">
            <button
              v-for="r in (['admin', 'member', 'child'] as const)"
              :key="r"
              class="chip"
              :class="{ active: speakerRole === r }"
              @click="speakerRole = r"
            >
              {{ r.toUpperCase() }}
            </button>
          </div>

          <div class="btn-row">
            <button
              class="btn"
              :class="busyMode === 'rec_enroll' ? 'recording' : 'primary'"
              :disabled="busyMode === 'rec_verify' || busyMode === 'uploading'"
              @click="toggleMicEnroll"
            >
              {{ busyMode === 'rec_enroll' ? 'Stop & Save' : 'Record Mic (3s)' }}
            </button>
            <button
              class="btn"
              :disabled="busyMode !== 'idle'"
              @click="triggerWavUpload"
            >
              Upload WAV
            </button>
            <button
              class="btn"
              :class="busyMode === 'rec_verify' ? 'recording' : ''"
              :disabled="busyMode === 'rec_enroll' || busyMode === 'uploading'"
              @click="toggleMicVerify"
            >
              {{ busyMode === 'rec_verify' ? 'Stop Verify' : 'Test Mic' }}
            </button>
          </div>

          <input
            ref="fileInput"
            type="file"
            accept=".wav,audio/wav"
            style="display: none"
            @change="onFileSelected"
          />

          <div class="meter">
            <div class="meter-fill" :style="{ width: `${Math.round(micLevel * 100)}%` }" />
          </div>

          <div v-if="feedbackText" class="feedback" :class="feedbackTone">
            {{ feedbackText }}
          </div>

          <div style="margin-top: 12px">
            <div v-if="!speakers.length" class="empty-hint">
              No enrolled household speakers yet.
            </div>
            <div v-for="spk in speakers" :key="spk.id" class="item-row">
              <div>
                <b>{{ spk.name }}</b>
                <span class="meta-dim">
                  · {{ spk.role }} · {{ spk.embedding_dim }}d · {{ spk.sample_count }}x
                </span>
              </div>
              <button class="btn danger" @click="revokeSpeaker(spk.id, spk.name)">
                Revoke
              </button>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Clean-Room Model Slots (Apache-2.0 / MIT)</h2>
          </div>
          <div v-if="status">
            <div v-for="m in status.models" :key="m.slot" class="item-row">
              <div class="slot-info">
                <b class="slot-tag">{{ m.slot.toUpperCase() }}</b>
                <span class="meta-dim">{{ m.model_name }} ({{ m.license }})</span>
              </div>
              <span
                class="badge"
                :class="m.present ? 'ok' : m.optional ? 'opt' : 'bad'"
              >
                {{ m.present ? `${m.total_mb} MB` : m.optional ? 'OPTIONAL' : 'MISSING' }}
              </span>
            </div>
          </div>
        </section>

        <section class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Pipeline Diagnostics (/api/diagnostics)</h2>
            <button class="btn mini" :disabled="diagBusy" @click="refreshDiagnostics">
              {{ diagBusy ? 'Checking…' : 'Self-Check' }}
            </button>
          </div>

          <div v-if="diagnostics">
            <div class="item-row" style="margin-bottom: 8px">
              <span class="meta-dim">Overall Health · Timeout {{ status?.inference_timeout_secs ?? 30 }}s</span>
              <span
                class="badge"
                :class="
                  diagnostics.overall_status === 'ok'
                    ? 'ok'
                    : diagnostics.overall_status === 'degraded'
                      ? 'warn'
                      : 'bad'
                "
              >
                {{ diagnostics.overall_status.toUpperCase() }}
              </span>
            </div>

            <div v-for="p in diagnostics.pipelines" :key="p.name" class="item-row">
              <div class="slot-info">
                <b class="slot-tag">{{ p.name.toUpperCase() }}</b>
                <span class="meta-dim">
                  {{ p.circuit_state.toUpperCase()
                  }}{{ p.last_error_code ? ` · ${p.last_error_code}` : '' }}
                </span>
              </div>
              <span
                class="badge"
                :class="
                  p.status === 'ready'
                    ? 'ok'
                    : p.status === 'degraded'
                      ? 'warn'
                      : 'bad'
                "
              >
                {{ p.status.replace('_', ' ').toUpperCase() }}
              </span>
            </div>

            <div v-for="chk in diagIssues" :key="chk.id" class="diag-check" :class="chk.status">
              <div>
                <b>{{ chk.code }}</b> · {{ chk.message }}
              </div>
              <div v-if="chk.hint" class="diag-hint">{{ chk.hint }}</div>
            </div>
          </div>
        </section>
      </aside>
    </div>
  </div>
</template>
