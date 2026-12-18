<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue';
import type {
  SpeakerMatch,
  SpeakerRole,
  SpeakerSummary,
  StatusResponse,
  UtteranceTrace,
} from './types';
import { startMicWavRecording, type MicRecordingHandle } from './utils/wav';

const status = ref<StatusResponse | null>(null);
const traces = ref<UtteranceTrace[]>([]);
const speakers = ref<SpeakerSummary[]>([]);
const wsConnected = ref(false);
const filterMode = ref<'all' | 'blocked' | 'wyoming' | 'voice_support'>('all');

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

const filteredTraces = computed(() =>
  traces.value.filter((t) => {
    if (filterMode.value === 'blocked') return t.verdict !== 'OK';
    if (filterMode.value === 'wyoming') return t.protocol === 'wyoming';
    if (filterMode.value === 'voice_support') return t.protocol === 'voice_support';
    return true;
  }),
);

async function refreshMeta() {
  try {
    const [stRes, spkRes] = await Promise.all([fetch('./api/status'), fetch('./api/speakers')]);
    if (stRes.ok) status.value = await stRes.json();
    if (spkRes.ok) speakers.value = await spkRes.json();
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
            }}
          </div>
        </div>
      </div>

      <div v-if="status" class="pills">
        <span class="pill">v<b>{{ status.version }}</b></span>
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
          Waiting for voice interactions on Wyoming :10400 or HA Voice Support :10900…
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
      </aside>
    </div>
  </div>
</template>
