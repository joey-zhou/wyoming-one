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

use crate::audio::decode_wav_bytes_to_16k_mono;
use crate::config::{AsrProfile, Config, VERSION};
use crate::onnx::models::{audit_models_for_profile, ModelAuditItem};
use crate::onnx::OnnxPool;
use crate::speaker::{SpeakerMatch, SpeakerRole, SpeakerStore, SpeakerSummary};
use crate::trace::{current_process_rss_mb, TraceHub, UtteranceTrace, WaterfallSummary};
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
    semantic_turn_enabled: bool,
    semantic_turn_onnx_loaded: bool,
    semantic_turn_threshold: f32,
    semantic_turn_grace_ms: u64,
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
        .route("/api/status", get(status_handler))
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
        semantic_turn_enabled: state.turn.is_enabled(),
        semantic_turn_onnx_loaded: state.turn.has_onnx_model(),
        semantic_turn_threshold: state.turn.threshold(),
        semantic_turn_grace_ms: state.turn.grace_ms(),
        models: audit_models_for_profile(&state.config.models_dir, state.config.asr_profile),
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
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e))?;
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
