use std::io;
use std::str::FromStr;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::{Html, IntoResponse};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tracing::info;

use crate::audio::decode_wav_bytes_to_16k_mono;
use crate::config::{Config, VERSION};
use crate::onnx::models::{audit_models, ModelAuditItem};
use crate::onnx::OnnxPool;
use crate::speaker::{SpeakerRole, SpeakerStore, SpeakerSummary};
use crate::trace::{current_process_rss_mb, TraceHub, UtteranceTrace, WaterfallSummary};

pub struct HudState {
    pub config: Config,
    pub onnx: Arc<OnnxPool>,
    pub speakers: Arc<SpeakerStore>,
    pub traces: Arc<TraceHub>,
}

#[derive(Serialize)]
struct StatusResponse {
    name: &'static str,
    version: &'static str,
    wyoming_port: u16,
    voice_support_port: u16,
    hud_port: u16,
    speaker_threshold: f32,
    speaker_count: usize,
    rss_mb: Option<f32>,
    models: Vec<ModelAuditItem>,
    summary: WaterfallSummary,
}

#[derive(Serialize)]
struct TracesResponse {
    summary: WaterfallSummary,
    traces: Vec<UtteranceTrace>,
}

#[derive(Deserialize)]
struct EnrollQuery {
    name: String,
    role: String,
}

pub fn build_router(state: Arc<HudState>) -> Router {
    Router::new()
        .route("/", get(index_html))
        .route("/api/status", get(status_handler))
        .route("/api/traces", get(traces_handler))
        .route("/ws/traces", get(ws_traces_upgrade))
        .route("/api/speakers", get(list_speakers))
        .route("/api/speakers/enroll", post(enroll_speaker_wav))
        .route("/api/speakers/{id}", delete(delete_speaker))
        .with_state(state)
}

/// Runs the embedded millisecond latency waterfall HUD server (`:8090`).
pub async fn serve(state: Arc<HudState>, listener: TcpListener) -> io::Result<()> {
    let local_addr = listener.local_addr()?;
    info!(%local_addr, "Latency Waterfall HUD listening");
    axum::serve(listener, build_router(state)).await
}

async fn index_html() -> Html<&'static str> {
    Html(HUD_INDEX_HTML)
}

async fn status_handler(State(state): State<Arc<HudState>>) -> Json<StatusResponse> {
    Json(StatusResponse {
        name: "wyoming-one",
        version: VERSION,
        wyoming_port: state.config.wyoming_port,
        voice_support_port: state.config.voice_support_port,
        hud_port: state.config.hud_port,
        speaker_threshold: state.config.speaker_threshold,
        speaker_count: state.speakers.list().len(),
        rss_mb: current_process_rss_mb(),
        models: audit_models(&state.config.models_dir),
        summary: state.traces.summarize(),
    })
}

async fn traces_handler(State(state): State<Arc<HudState>>) -> Json<TracesResponse> {
    Json(TracesResponse {
        summary: state.traces.summarize(),
        traces: state.traces.recent(),
    })
}

async fn list_speakers(State(state): State<Arc<HudState>>) -> Json<Vec<SpeakerSummary>> {
    Json(state.speakers.list())
}

async fn enroll_speaker_wav(
    State(state): State<Arc<HudState>>,
    Query(params): Query<EnrollQuery>,
    body: Bytes,
) -> Result<Json<SpeakerSummary>, (StatusCode, String)> {
    let role = SpeakerRole::from_str(&params.role).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let samples = decode_wav_bytes_to_16k_mono(&body)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("invalid WAV upload: {e}")))?;
    let embedding = state
        .onnx
        .extract_speaker_embedding(samples)
        .await
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let summary = state
        .speakers
        .enroll(&params.name, role, &embedding)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(summary))
}

async fn delete_speaker(
    State(state): State<Arc<HudState>>,
    Path(id): Path<String>,
) -> Result<StatusCode, (StatusCode, String)> {
    match state.speakers.remove(&id) {
        Ok(true) => Ok(StatusCode::NO_CONTENT),
        Ok(false) => Err((StatusCode::NOT_FOUND, format!("speaker '{id}' not found"))),
        Err(e) => Err((StatusCode::INTERNAL_SERVER_ERROR, e.to_string())),
    }
}

async fn ws_traces_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<Arc<HudState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws_traces(socket, state))
}

async fn handle_ws_traces(socket: WebSocket, state: Arc<HudState>) {
    let (mut tx, mut rx) = socket.split();
    let mut sub = state.traces.subscribe();

    // Send recent backlog oldest-to-newest so the HUD renders immediately on connect.
    let backlog = state.traces.recent();
    for trace in backlog.into_iter().rev() {
        if let Ok(json) = serde_json::to_string(&trace) {
            if tx.send(Message::Text(json.into())).await.is_err() {
                return;
            }
        }
    }

    loop {
        tokio::select! {
            recv = sub.recv() => {
                match recv {
                    Ok(trace) => {
                        if let Ok(json) = serde_json::to_string(&trace) {
                            if tx.send(Message::Text(json.into())).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(_) => break,
                }
            }
            msg = rx.next() => {
                match msg {
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                    Some(Ok(Message::Ping(p))) => {
                        if tx.send(Message::Pong(p)).await.is_err() {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

const HUD_INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>wyoming-one · Live Latency Waterfall HUD</title>
<style>
:root{--bg:#0b0f17;--card:#121926;--border:#1f2a3d;--fg:#e5edf7;--muted:#8da0bc;--ok:#10b981;--warn:#f59e0b;--bad:#ef4444;--asr:#3b82f6;--tts:#8b5cf6;--spk:#14b8a6;--wake:#f59e0b;}
*{box-sizing:border-box;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
body{margin:0;background:var(--bg);color:var(--fg);padding:20px;}
header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--border);padding-bottom:12px;margin-bottom:18px;flex-wrap:wrap;gap:12px;}
.brand{font-size:18px;font-weight:700;letter-spacing:.4px;}
.pills{display:flex;gap:8px;flex-wrap:wrap;}
.pill{background:var(--card);border:1px solid var(--border);padding:4px 10px;border-radius:999px;font-size:12px;color:var(--muted);}
.pill b{color:var(--fg);}
.grid{display:grid;grid-template-columns:2fr 1fr;gap:16px;}
@media(max-width:960px){.grid{grid-template-columns:1fr;}}
.panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;}
.panel h2{margin:0 0 12px 0;font-size:13px;color:var(--muted);text-transform:uppercase;letter-spacing:1px;}
.trace{border:1px solid var(--border);border-radius:8px;padding:10px;margin-bottom:10px;background:#0f1522;}
.trace.bad{border-color:#7f1d1d;background:#1c1015;}
.trace-head{display:flex;justify-content:space-between;gap:8px;font-size:12px;margin-bottom:6px;flex-wrap:wrap;}
.badge{padding:2px 7px;border-radius:4px;font-weight:700;font-size:11px;}
.badge.ok{background:#064e3b;color:#6ee7b7;}
.badge.bad{background:#7f1d1d;color:#fecaca;}
.wave{display:flex;align-items:flex-end;height:28px;gap:2px;margin:6px 0;}
.wave span{flex:1;background:#334155;border-radius:1px;min-height:2px;}
.wf-row{display:grid;grid-template-columns:88px 1fr 58px;align-items:center;gap:8px;font-size:11px;margin:4px 0;}
.bar-bg{height:12px;background:#1e293b;border-radius:3px;position:relative;overflow:hidden;}
.bar{height:100%;position:absolute;border-radius:3px;}
.bar.WakeVerify,.bar.Endpoint{background:var(--wake);}
.bar.SpeakerID{background:var(--spk);}
.bar.ASR{background:var(--asr);}
.bar.TTS{background:var(--tts);}
.spk-item{display:flex;justify-content:space-between;align-items:center;padding:8px;border:1px solid var(--border);border-radius:6px;margin-bottom:8px;font-size:12px;}
button{background:#1e293b;color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:4px 8px;cursor:pointer;font-size:11px;}
button:hover{background:#334155;}
</style>
</head>
<body>
<header>
  <div class="brand">wyoming-one · Live Millisecond Waterfall HUD</div>
  <div class="pills" id="status-pills"><span class="pill">Connecting…</span></div>
</header>
<div class="grid">
  <div class="panel">
    <h2>Live Utterance Waterfall (:10400 Wyoming · :10900 Voice Support)</h2>
    <div id="traces"><div style="color:var(--muted);font-size:12px;">Waiting for voice interactions…</div></div>
  </div>
  <div class="panel">
    <h2>Household Voiceprints &amp; Clean-Room Models</h2>
    <div id="speakers"></div>
    <h2 style="margin-top:16px;">Model Slots</h2>
    <div id="models"></div>
  </div>
</div>
<script>
const traces = [];
async function refreshStatus() {
  const s = await (await fetch('/api/status')).json();
  document.getElementById('status-pills').innerHTML = [
    `<span class="pill">v<b>${s.version}</b></span>`,
    `<span class="pill">RSS <b>${s.rss_mb != null ? s.rss_mb + ' MB' : 'host'}</b></span>`,
    `<span class="pill">p50 <b>${s.summary.p50_total_ms}ms</b></span>`,
    `<span class="pill">Blocked <b>${s.summary.blocked_traces}</b></span>`,
    `<span class="pill">Threshold <b>${s.speaker_threshold}</b></span>`
  ].join('');
  document.getElementById('models').innerHTML = s.models.map(m =>
    `<div class="spk-item"><span><b>${m.slot.toUpperCase()}</b> ${m.model_name} (${m.license})</span><span class="badge ${m.present?'ok':'bad'}">${m.present ? m.total_mb+' MB' : 'MISSING'}</span></div>`
  ).join('');
  const spks = await (await fetch('/api/speakers')).json();
  document.getElementById('speakers').innerHTML = spks.length ? spks.map(p =>
    `<div class="spk-item"><span><b>${p.name}</b> · ${p.role} (${p.sample_count}x)</span><button onclick="delSpeaker('${p.id}')">Revoke</button></div>`
  ).join('') : '<div style="color:var(--muted);font-size:12px;">No enrolled speakers yet (use CLI <code>wyoming-one enroll</code>).</div>';
}
async function delSpeaker(id){ await fetch('/api/speakers/' + encodeURIComponent(id), {method:'DELETE'}); refreshStatus(); }
function renderTraces() {
  const el = document.getElementById('traces');
  if (!traces.length) return;
  el.innerHTML = traces.slice(0, 30).map(t => {
    const isBad = t.verdict !== 'OK';
    const maxMs = Math.max(t.total_ms || 1, 1);
    const wave = (t.waveform || []).map(v => `<span style="height:${Math.max(8, Math.round(v*100))}%"></span>`).join('');
    const rows = (t.stages || []).map(st => {
      const left = Math.min(95, (st.start_ms / maxMs) * 100);
      const width = Math.max(2, Math.min(100 - left, (st.duration_ms / maxMs) * 100));
      return `<div class="wf-row"><span>${st.stage}</span><div class="bar-bg"><div class="bar ${st.stage}" style="left:${left}%;width:${width}%"></div></div><span>${st.duration_ms}ms</span></div>`;
    }).join('');
    const spk = t.speaker_name ? `Speaker: <b>${t.speaker_name}</b> (${t.speaker_role}, ${t.speaker_score})` : '';
    const txt = t.transcript ? `<div style="margin:4px 0;font-size:13px;">“${t.transcript}”</div>` : '';
    const rej = t.rejection_reason ? `<div style="color:#fca5a5;font-size:12px;font-weight:700;margin:4px 0;">${t.rejection_reason}</div>` : '';
    return `<div class="trace ${isBad?'bad':''}">
      <div class="trace-head">
        <span><span class="badge ${isBad?'bad':'ok'}">${t.verdict}</span> <b>${t.protocol}</b> ${t.satellite_id||''}</span>
        <span>${spk} · Total <b>${t.total_ms}ms</b></span>
      </div>
      ${txt}${rej}
      ${wave ? `<div class="wave">${wave}</div>` : ''}
      ${rows}
    </div>`;
  }).join('');
}
function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const ws = new WebSocket(`${proto}//${location.host}/ws/traces`);
  ws.onmessage = (e) => { traces.unshift(JSON.parse(e.data)); if (traces.length > 60) traces.pop(); renderTraces(); refreshStatus(); };
  ws.onclose = () => setTimeout(connectWs, 1500);
}
refreshStatus();
connectWs();
</script>
</body>
</html>
"##;
