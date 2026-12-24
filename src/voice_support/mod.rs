pub mod state;

use std::io;
use std::sync::Arc;
use std::time::Instant;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::State;
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use serde::Serialize;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, Mutex, Notify};
use tracing::{debug, info, warn};

use crate::audio::{pcm16_le_bytes_to_f32, waveform_peaks};
use crate::config::{Config, WakeWordSpec, VERSION};
use crate::onnx::OnnxPool;
use crate::trace::{StageStatus, TraceBuilder, TraceHub};
use crate::turn::SemanticTurnDetector;
use crate::voice_support::state::{
    adaptive_rms_is_speech, InboundMessage, OutboundEvent, RollingAudioBuffer, RunPhase,
    SatelliteArbiter, VoiceSupportMachine,
};

pub const VOICE_SUPPORT_API_VERSION: u32 = 1;

pub struct VoiceSupportState {
    pub config: Config,
    pub onnx: Arc<OnnxPool>,
    pub turn: Arc<SemanticTurnDetector>,
    pub traces: Arc<TraceHub>,
    pub arbiter: Arc<SatelliteArbiter>,
}

#[derive(Debug, Serialize)]
struct AppInfoResponse {
    name: &'static str,
    version: &'static str,
    api_version: u32,
    wake_words: Vec<WakeWordSpec>,
    max_run_ms: u64,
    no_speech_grace_ms: u64,
    pause_seconds: f32,
}

pub fn build_router(state: Arc<VoiceSupportState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/info", get(info_handler))
        .route("/run", get(run_ws_upgrade))
        .with_state(state)
}

/// Runs the Home Assistant `2026.12` Voice Support HTTP + WebSocket server (`:10900`).
pub async fn serve(state: Arc<VoiceSupportState>, listener: TcpListener) -> io::Result<()> {
    let local_addr = listener.local_addr()?;
    info!(%local_addr, "HA 2026.12 Voice Support HTTP/WS server listening");
    axum::serve(listener, build_router(state)).await
}

async fn health() -> &'static str {
    "ok"
}

async fn info_handler(State(state): State<Arc<VoiceSupportState>>) -> Json<AppInfoResponse> {
    Json(AppInfoResponse {
        name: "wyoming-one",
        version: VERSION,
        api_version: VOICE_SUPPORT_API_VERSION,
        wake_words: state.config.wake_words.clone(),
        max_run_ms: state.config.max_run_ms,
        no_speech_grace_ms: state.config.no_speech_grace_ms,
        pause_seconds: state.config.no_speech_grace_ms as f32 / 1000.0,
    })
}

async fn run_ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<Arc<VoiceSupportState>>,
) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_run_socket(socket, state))
}

async fn handle_run_socket(socket: WebSocket, state: Arc<VoiceSupportState>) {
    let (mut ws_tx, mut ws_rx) = socket.split();

    // First message must be `run-start`.
    let run_start = loop {
        match ws_rx.next().await {
            Some(Ok(Message::Text(txt))) => match serde_json::from_str::<InboundMessage>(&txt) {
                Ok(InboundMessage::RunStart(rs)) => break rs,
                Ok(InboundMessage::AudioEnd) => return,
                Err(err) => {
                    warn!(%err, "invalid Voice Support run-start JSON");
                    let _ = send_event(
                        &mut ws_tx,
                        &OutboundEvent::Error {
                            code: "invalid_run_start".to_string(),
                            message: err.to_string(),
                        },
                    )
                    .await;
                    return;
                }
            },
            Some(Ok(Message::Ping(p))) => {
                let _ = ws_tx.send(Message::Pong(p)).await;
            }
            Some(Ok(Message::Close(_))) | None => return,
            Some(Err(err)) => {
                debug!(%err, "Voice Support WebSocket error before run-start");
                return;
            }
            _ => {}
        }
    };

    let buffer = Arc::new(Mutex::new(RollingAudioBuffer::new(state.config.max_run_ms)));
    let notify = Arc::new(Notify::new());
    let (out_tx, mut out_rx) = mpsc::unbounded_channel::<OutboundEvent>();

    // Writer task serializing outbound HA pipeline events promptly.
    let writer_task = tokio::spawn(async move {
        while let Some(evt) = out_rx.recv().await {
            if send_event(&mut ws_tx, &evt).await.is_err() {
                break;
            }
        }
        let _ = ws_tx.close().await;
    });

    // Reader task strictly drains WebSocket frames into the bounded rolling buffer so analysis never stalls I/O.
    let reader_buf = Arc::clone(&buffer);
    let reader_notify = Arc::clone(&notify);
    let reader_task = tokio::spawn(async move {
        while let Some(frame) = ws_rx.next().await {
            match frame {
                Ok(Message::Binary(pcm)) => {
                    let mut guard = reader_buf.lock().await;
                    guard.push(&pcm);
                    reader_notify.notify_one();
                }
                Ok(Message::Text(txt)) => {
                    if let Ok(InboundMessage::AudioEnd) = serde_json::from_str(&txt) {
                        let mut guard = reader_buf.lock().await;
                        guard.mark_closed();
                        reader_notify.notify_one();
                        break;
                    }
                }
                Ok(Message::Close(_)) | Err(_) => {
                    let mut guard = reader_buf.lock().await;
                    guard.mark_closed();
                    reader_notify.notify_one();
                    break;
                }
                _ => {}
            }
        }
        let mut guard = reader_buf.lock().await;
        guard.mark_closed();
        reader_notify.notify_one();
    });

    // Analyzer task consumes the rolling buffer, runs wake verification + VAD + optional SemanticTurn.
    let mut trace = TraceBuilder::start("voice_support", run_start.satellite_id.clone());
    let mut machine = VoiceSupportMachine::new(
        &run_start,
        &state.config.wake_words,
        state.config.max_run_ms,
    )
    .with_default_pause_grace(
        state.config.no_speech_grace_ms,
        run_start.pause_seconds.is_some(),
    );
    let silero_vad = run_start
        .silence_seconds
        .and_then(|s| state.onnx.create_silero_vad(s));
    let mut wake_stage_t0 = Instant::now();
    let mut endpoint_stage_start: Option<(u64, Instant)> = None;

    loop {
        if machine.phase == RunPhase::Finished {
            break;
        }
        notify.notified().await;

        let guard = buffer.lock().await;
        if machine.phase == RunPhase::VerifyWake {
            if let Some((evt, snr_db)) =
                machine.step_wake_verify(&guard, &state.arbiter, run_start.satellite_id.as_deref())
            {
                let dur = wake_stage_t0.elapsed().as_millis() as u64;
                match &evt {
                    OutboundEvent::WakeWordEnd { wake_word_output } => {
                        trace.push_stage(
                            "WakeVerify",
                            0,
                            dur,
                            StageStatus::Ok,
                            Some(format!(
                                "{} @{}ms (SNR {:.1}dB)",
                                wake_word_output.wake_word_phrase,
                                wake_word_output.wake_word_audio_ms,
                                snr_db
                            )),
                        );
                        endpoint_stage_start = Some((trace.elapsed_ms(), Instant::now()));
                    }
                    OutboundEvent::WakeWordRejected { wake_word_output } => {
                        let reason = format!(
                            "WAKE_REJECTED: {} ({})",
                            wake_word_output.wake_word_phrase, wake_word_output.reason
                        );
                        trace.set_verdict("WAKE_REJECTED", Some(reason.clone()));
                        trace.push_stage("WakeVerify", 0, dur, StageStatus::Rejected, Some(reason));
                    }
                    _ => {}
                }
                let _ = out_tx.send(evt);
                wake_stage_t0 = Instant::now();
            }
        }

        if machine.phase == RunPhase::Endpointing {
            if endpoint_stage_start.is_none() {
                endpoint_stage_start = Some((trace.elapsed_ms(), Instant::now()));
            }
            let turn_enabled = state.turn.is_enabled();
            let grace_ms = if turn_enabled {
                state.turn.grace_ms()
            } else {
                0
            };
            let turn_detector = Arc::clone(&state.turn);
            let step_start_ms = trace.elapsed_ms();
            let step_out = machine.step_endpointing_with_turn(
                &guard,
                grace_ms,
                |frame, noise_floor| {
                    if let Some(vad) = &silero_vad {
                        vad.accept_waveform(frame);
                        vad.detected()
                    } else {
                        adaptive_rms_is_speech(frame, noise_floor)
                    }
                },
                |cmd_samples| {
                    if !turn_enabled {
                        return None;
                    }
                    Some(turn_detector.predict(cmd_samples, None))
                },
            );

            for pred in step_out.turn_predictions {
                let action = if pred.is_complete { "END" } else { "HOLD" };
                trace.push_stage(
                    "SemanticTurn",
                    step_start_ms,
                    pred.latency_ms,
                    StageStatus::Ok,
                    Some(format!(
                        "{} p={:.2} ({})",
                        action,
                        pred.complete_prob,
                        pred.backend.as_str()
                    )),
                );
            }
            for evt in step_out.events {
                let _ = out_tx.send(evt);
            }
            if machine.phase == RunPhase::Finished {
                if let Some((start_offset, t0)) = endpoint_stage_start.take() {
                    trace.push_stage(
                        "Endpoint",
                        start_offset,
                        t0.elapsed().as_millis() as u64,
                        StageStatus::Ok,
                        Some(format!("buffered {}ms", guard.buffered_ms())),
                    );
                }
            }
        }

        if guard.is_closed() && machine.phase == RunPhase::Finished {
            break;
        }
    }

    // Record waveform snapshot into HUD trace hub.
    {
        let guard = buffer.lock().await;
        let samples = pcm16_le_bytes_to_f32(guard.all_bytes());
        trace.set_waveform(waveform_peaks(&samples, 64));
    }
    state.traces.record(trace.finish());

    drop(out_tx);
    let _ = reader_task.await;
    let _ = writer_task.await;
}

async fn send_event(
    tx: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    event: &OutboundEvent,
) -> Result<(), ()> {
    let payload = serde_json::to_string(event).map_err(|_| ())?;
    tx.send(Message::Text(payload.into())).await.map_err(|_| ())
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use super::*;

    #[tokio::test]
    async fn voice_support_http_serves_health_and_info_contract() {
        let cfg = Config::default();
        let turn = Arc::new(SemanticTurnDetector::new(
            cfg.semantic_turn_enabled,
            cfg.semantic_turn_threshold,
            cfg.semantic_turn_grace_ms,
            cfg.models_dir.clone(),
        ));
        let state = Arc::new(VoiceSupportState {
            onnx: OnnxPool::new(cfg.clone()),
            turn,
            traces: Arc::new(TraceHub::default()),
            arbiter: Arc::new(SatelliteArbiter::default()),
            config: cfg,
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(serve(state, listener));

        let mut s1 = TcpStream::connect(addr).await.expect("connect health");
        s1.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .expect("write");
        let mut resp1 = String::new();
        s1.read_to_string(&mut resp1).await.expect("read health");
        assert!(resp1.contains("200 OK"));
        assert!(resp1.ends_with("ok"));

        let mut s2 = TcpStream::connect(addr).await.expect("connect info");
        s2.write_all(b"GET /info HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .expect("write");
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).await.expect("read info");
        let body = resp2.split("\r\n\r\n").nth(1).expect("http body");
        let parsed: serde_json::Value = serde_json::from_str(body).expect("valid json");
        assert_eq!(parsed["api_version"], 1);
        assert_eq!(parsed["max_run_ms"], 30000);
        assert_eq!(parsed["no_speech_grace_ms"], 1500);
        assert_eq!(parsed["pause_seconds"], 1.5);
        assert!(!parsed["wake_words"]
            .as_array()
            .expect("wake_words")
            .is_empty());

        server.abort();
    }
}
