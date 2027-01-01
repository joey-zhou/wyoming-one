pub mod openai;

use std::io;
use std::str::FromStr;
use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path, Query, State};
use axum::http::{header, Response, StatusCode, Uri};
use axum::response::IntoResponse;
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use tokio::net::TcpListener;
use tracing::info;

use crate::audio::{
    decode_wav_bytes_to_16k_mono, encode_wav_pcm16, load_chime_pcm16, read_wav_mono, ChimeKind,
    LoudnessMode, TARGET_SAMPLE_RATE,
};
use crate::config::{AsrProfile, Config, VERSION};
use crate::onnx::models::{audit_models_for_profile, scan_prohibited_models, ModelAuditItem};
use crate::onnx::{OnnxPool, PipelineHealth};
use crate::speaker::{SpeakerMatch, SpeakerRole, SpeakerStore, SpeakerSummary};
use crate::trace::{
    current_process_rss_mb, StageStatus, TraceHub, UtteranceTrace, WaterfallSummary,
};
use crate::turn::{SemanticTurnDetector, TurnPrediction};

/// Embedded production Vue 3 HUD bundle compiled from `web/dist/` into the single Rust binary.
#[derive(Embed)]
#[folder = "web/dist/"]
struct HudAssets;

pub struct HudState {
    pub config: Config,
    pub onnx: Arc<OnnxPool>,
    pub turn: Arc<SemanticTurnDetector>,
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
    asr_profile: AsrProfile,
    no_speech_grace_ms: u64,
    openai_api: bool,
    speaker_threshold: f32,
    speaker_count: usize,
    rss_mb: Option<f32>,
    tts_normalize_mode: LoudnessMode,
    tts_target_dbfs: f32,
    tts_gain_db: f32,
    chime_enabled: bool,
    inference_timeout_secs: u64,
    semantic_turn_enabled: bool,
    semantic_turn_onnx_loaded: bool,
    semantic_turn_threshold: f32,
    semantic_turn_grace_ms: u64,
    models: Vec<ModelAuditItem>,
    summary: WaterfallSummary,
}

#[derive(Serialize)]
struct AudioDiagnosticsConfig {
    sample_rate: u32,
    tts_normalize_mode: LoudnessMode,
    tts_target_dbfs: f32,
    tts_gain_db: f32,
    chime_enabled: bool,
    custom_wake_chime: Option<String>,
    custom_response_chime: Option<String>,
}

#[derive(Serialize)]
struct DiagnosticCheck {
    id: String,
    status: &'static str,
    code: &'static str,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    hint: Option<String>,
}

#[derive(Serialize)]
struct DiagnosticsResponse {
    name: &'static str,
    version: &'static str,
    overall_status: &'static str,
    rss_mb: Option<f32>,
    audio_config: AudioDiagnosticsConfig,
    pipelines: Vec<PipelineHealth>,
    checks: Vec<DiagnosticCheck>,
}

#[derive(Deserialize)]
struct ChimeQuery {
    #[serde(default = "default_chime_kind")]
    kind: String,
    #[serde(default)]
    gain_db: Option<f32>,
    #[serde(default)]
    normalize: Option<String>,
}

fn default_chime_kind() -> String {
    "wake".to_string()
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
        .route("/api/status", get(status_handler))
        .route("/api/diagnostics", get(diagnostics_handler))
        .route("/api/chime", get(chime_handler))
        .route("/api/traces", get(traces_handler))
        .route("/ws/traces", get(ws_traces_upgrade))
        .route("/api/speakers", get(list_speakers))
        .route("/api/speakers/enroll", post(enroll_speaker_wav))
        .route("/api/speakers/verify", post(verify_speaker_wav))
        .route("/api/speakers/{id}", delete(delete_speaker))
        .route("/api/turn/check", post(check_turn_wav))
        .merge(openai::openai_router())
        .fallback(static_asset_handler)
        .with_state(state)
}

/// Runs the embedded Vue 3 millisecond latency waterfall HUD server (`:8090`).
pub async fn serve(state: Arc<HudState>, listener: TcpListener) -> io::Result<()> {
    let local_addr = listener.local_addr()?;
    info!(%local_addr, "Embedded Vue 3 Latency Waterfall HUD listening");
    axum::serve(listener, build_router(state)).await
}

async fn static_asset_handler(uri: Uri) -> impl IntoResponse {
    let raw_path = uri.path().trim_start_matches('/');
    let path = if raw_path.is_empty() {
        "index.html"
    } else {
        raw_path
    };

    if let Some(asset) = HudAssets::get(path) {
        return asset_response(path, asset.data.into_owned());
    }
    // SPA history fallback for non-API routes.
    if !path.starts_with("api/") && !path.starts_with("ws/") && !path.starts_with("v1/") {
        if let Some(index) = HudAssets::get("index.html") {
            return asset_response("index.html", index.data.into_owned());
        }
    }
    Response::builder()
        .status(StatusCode::NOT_FOUND)
        .body(Body::from("not found"))
        .expect("static 404 response")
}

fn asset_response(path: &str, bytes: Vec<u8>) -> Response<Body> {
    let mime = mime_guess::from_path(path)
        .first_or_octet_stream()
        .essence_str()
        .to_string();
    let cache_ctrl = if path.starts_with("assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header(header::CACHE_CONTROL, cache_ctrl)
        .body(Body::from(bytes))
        .expect("static asset response")
}

async fn status_handler(State(state): State<Arc<HudState>>) -> Json<StatusResponse> {
    Json(StatusResponse {
        name: "wyoming-one",
        version: VERSION,
        wyoming_port: state.config.wyoming_port,
        voice_support_port: state.config.voice_support_port,
        hud_port: state.config.hud_port,
        asr_profile: state.config.asr_profile,
        no_speech_grace_ms: state.config.no_speech_grace_ms,
        openai_api: true,
        speaker_threshold: state.config.speaker_threshold,
        speaker_count: state.speakers.list().len(),
        rss_mb: current_process_rss_mb(),
        tts_normalize_mode: state.config.tts_normalize_mode,
        tts_target_dbfs: state.config.tts_target_dbfs,
        tts_gain_db: state.config.tts_gain_db,
        chime_enabled: state.config.chime_enabled,
        inference_timeout_secs: state.config.inference_timeout_secs,
        semantic_turn_enabled: state.turn.is_enabled(),
        semantic_turn_onnx_loaded: state.turn.has_onnx_model(),
        semantic_turn_threshold: state.turn.threshold(),
        semantic_turn_grace_ms: state.turn.grace_ms(),
        models: audit_models_for_profile(&state.config.models_dir, state.config.asr_profile),
        summary: state.traces.summarize(),
    })
}

async fn diagnostics_handler(State(state): State<Arc<HudState>>) -> Json<DiagnosticsResponse> {
    let models = audit_models_for_profile(&state.config.models_dir, state.config.asr_profile);
    let pipelines = state.onnx.pipeline_health();
    let mut checks = Vec::with_capacity(8);
    let mut has_error = false;
    let mut has_warn = false;

    for m in &models {
        if m.present {
            checks.push(DiagnosticCheck {
                id: format!("model.{}", m.slot),
                status: "ok",
                code: "MODEL_READY",
                message: format!("{} ({:.1} MB, {})", m.model_name, m.total_mb, m.license),
                hint: None,
            });
        } else if m.optional {
            checks.push(DiagnosticCheck {
                id: format!("model.{}", m.slot),
                status: "ok",
                code: "MODEL_OPTIONAL",
                message: format!("{} not installed (prosodic fallback active)", m.model_name),
                hint: Some("wyoming-one pull-models --with-turn".to_string()),
            });
        } else {
            has_error = true;
            checks.push(DiagnosticCheck {
                id: format!("model.{}", m.slot),
                status: "error",
                code: "MODEL_MISSING",
                message: format!("missing required {} weights at {}", m.slot, m.path),
                hint: Some(format!(
                    "wyoming-one pull-models --asr-profile {}",
                    state.config.asr_profile
                )),
            });
        }
    }

    let prohibited = scan_prohibited_models(&state.config.models_dir);
    if prohibited.is_empty() {
        checks.push(DiagnosticCheck {
            id: "license.clean_room".to_string(),
            status: "ok",
            code: "CLEAN_ROOM_OK",
            message: "zero prohibited NC-ND model weights detected".to_string(),
            hint: None,
        });
    } else {
        has_error = true;
        checks.push(DiagnosticCheck {
            id: "license.clean_room".to_string(),
            status: "error",
            code: "PROHIBITED_MODEL",
            message: format!("detected {} non-commercial NC-ND file(s)", prohibited.len()),
            hint: Some("Remove ST-CMDS/RAMC/3DSpeaker/CN-Celeb weights immediately.".to_string()),
        });
    }

    for (label, path_opt) in [
        ("chime.wake", state.config.chime_wake_wav.as_deref()),
        ("chime.response", state.config.chime_response_wav.as_deref()),
    ] {
        if let Some(p) = path_opt {
            match read_wav_mono(p, 24_000) {
                Ok(samples) if !samples.is_empty() => checks.push(DiagnosticCheck {
                    id: label.to_string(),
                    status: "ok",
                    code: "CHIME_CUSTOM_OK",
                    message: format!("custom chime ready ({})", p.display()),
                    hint: None,
                }),
                Ok(_) => {
                    has_warn = true;
                    checks.push(DiagnosticCheck {
                        id: label.to_string(),
                        status: "warn",
                        code: "CHIME_EMPTY",
                        message: format!("custom chime '{}' contains no audio", p.display()),
                        hint: Some("Replace with a valid mono/stereo PCM16 WAV file.".to_string()),
                    });
                }
                Err(err) => {
                    has_warn = true;
                    checks.push(DiagnosticCheck {
                        id: label.to_string(),
                        status: "warn",
                        code: "CHIME_LOAD_FAILED",
                        message: format!("custom chime '{}' unreadable: {err}", p.display()),
                        hint: Some("Check path and WAV format (PCM16 or Float32).".to_string()),
                    });
                }
            }
        }
    }

    let speaker_count = state.speakers.list().len();
    checks.push(DiagnosticCheck {
        id: "speakers.store".to_string(),
        status: if speaker_count > 0 { "ok" } else { "warn" },
        code: if speaker_count > 0 {
            "SPEAKERS_ENROLLED"
        } else {
            "SPEAKERS_EMPTY"
        },
        message: if speaker_count > 0 {
            format!("{speaker_count} household voiceprint(s) enrolled")
        } else {
            "no household voiceprints enrolled (speaker gate skipped)".to_string()
        },
        hint: if speaker_count == 0 {
            Some("Enroll Admin/Member voices via HUD or `wyoming-one enroll`.".to_string())
        } else {
            None
        },
    });
    if speaker_count == 0 {
        has_warn = true;
    }

    let recent_traces = state.traces.recent();
    let silent_count = recent_traces
        .iter()
        .flat_map(|t| t.stages.iter())
        .filter(|s| {
            s.status == StageStatus::Skipped
                && s.detail
                    .as_deref()
                    .is_some_and(|d| d.contains("AUDIO_SILENT"))
        })
        .count();
    let timeout_count = recent_traces
        .iter()
        .filter(|t| {
            t.rejection_reason
                .as_deref()
                .is_some_and(|r| r.contains("INFERENCE_TIMEOUT"))
        })
        .count();
    let rate_err_count = recent_traces
        .iter()
        .filter(|t| {
            t.rejection_reason
                .as_deref()
                .is_some_and(|r| r.contains("SAMPLE_RATE_INVALID"))
        })
        .count();
    if silent_count > 0 || timeout_count > 0 || rate_err_count > 0 {
        if timeout_count > 0 || rate_err_count > 0 {
            has_warn = true;
        }
        checks.push(DiagnosticCheck {
            id: "traces.anomalies".to_string(),
            status: if timeout_count > 0 || rate_err_count > 0 {
                "warn"
            } else {
                "ok"
            },
            code: if timeout_count > 0 {
                "RECENT_TIMEOUTS"
            } else if rate_err_count > 0 {
                "RECENT_SAMPLE_RATE_ERRORS"
            } else {
                "RECENT_SILENT_AUDIO"
            },
            message: format!(
                "recent window: {silent_count} silent, {timeout_count} timeout, {rate_err_count} sample-rate error(s)"
            ),
            hint: (timeout_count > 0).then(|| {
                "Increase WYOMING_ONE_INFERENCE_TIMEOUT_SECS or switch to --asr-profile sensevoice."
                    .to_string()
            }),
        });
    }

    if pipelines.iter().any(|p| p.status == "circuit_open") {
        has_error = true;
    } else if pipelines.iter().any(|p| p.status == "degraded") {
        has_warn = true;
    }

    let overall_status = if has_error {
        "error"
    } else if has_warn {
        "degraded"
    } else {
        "ok"
    };

    Json(DiagnosticsResponse {
        name: "wyoming-one",
        version: VERSION,
        overall_status,
        rss_mb: current_process_rss_mb(),
        audio_config: AudioDiagnosticsConfig {
            sample_rate: TARGET_SAMPLE_RATE,
            tts_normalize_mode: state.config.tts_normalize_mode,
            tts_target_dbfs: state.config.tts_target_dbfs,
            tts_gain_db: state.config.tts_gain_db,
            chime_enabled: state.config.chime_enabled,
            custom_wake_chime: state
                .config
                .chime_wake_wav
                .as_ref()
                .map(|p| p.display().to_string()),
            custom_response_chime: state
                .config
                .chime_response_wav
                .as_ref()
                .map(|p| p.display().to_string()),
        },
        pipelines,
        checks,
    })
}

async fn chime_handler(
    State(state): State<Arc<HudState>>,
    Query(q): Query<ChimeQuery>,
) -> Result<Response<Body>, (StatusCode, String)> {
    let kind = ChimeKind::from_str(&q.kind).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let mode = match q.normalize.as_deref() {
        Some(raw) => LoudnessMode::from_str(raw).map_err(|e| (StatusCode::BAD_REQUEST, e))?,
        None => state.config.tts_normalize_mode,
    };
    let gain_db = q
        .gain_db
        .unwrap_or(state.config.tts_gain_db)
        .clamp(-24.0, 24.0);
    let custom = match kind {
        ChimeKind::Wake => state.config.chime_wake_wav.as_deref(),
        ChimeKind::Response => state.config.chime_response_wav.as_deref(),
        ChimeKind::Error => None,
    };
    let source = if custom.is_some() {
        "custom"
    } else {
        "builtin"
    };
    let sample_rate = 24_000u32;
    let pcm = load_chime_pcm16(
        custom,
        kind,
        sample_rate,
        mode,
        state.config.tts_target_dbfs,
        gain_db,
    )
    .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
    let wav = encode_wav_pcm16(&pcm, sample_rate);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "audio/wav")
        .header("X-Chime-Kind", kind.as_str())
        .header("X-Chime-Source", source)
        .header("X-Loudness-Mode", mode.as_str())
        .header("X-Gain-Db", format!("{gain_db:.1}"))
        .body(Body::from(wav))
        .expect("chime response"))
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
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let summary = state
        .speakers
        .enroll(&params.name, role, &embedding)
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(summary))
}

async fn verify_speaker_wav(
    State(state): State<Arc<HudState>>,
    body: Bytes,
) -> Result<Json<SpeakerMatch>, (StatusCode, String)> {
    let samples = decode_wav_bytes_to_16k_mono(&body)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("invalid WAV upload: {e}")))?;
    let embedding = state
        .onnx
        .extract_speaker_embedding(samples)
        .await
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))?;
    let matched = state
        .speakers
        .identify(&embedding, state.config.speaker_threshold);
    Ok(Json(matched))
}

async fn check_turn_wav(
    State(state): State<Arc<HudState>>,
    body: Bytes,
) -> Result<Json<TurnPrediction>, (StatusCode, String)> {
    let samples = decode_wav_bytes_to_16k_mono(&body)
        .map_err(|e| (StatusCode::BAD_REQUEST, format!("invalid WAV upload: {e}")))?;
    let turn = Arc::clone(&state.turn);
    let pred = tokio::task::spawn_blocking(move || turn.predict(&samples, None))
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(pred))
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
