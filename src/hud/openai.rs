use std::collections::HashMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Query, State};
use axum::http::{header, HeaderMap, HeaderValue, Method, Request, Response, StatusCode};
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;
use tracing::warn;

use crate::audio::{
    decode_pcm_to_16k_mono, decode_wav_bytes_to_16k_mono, encode_wav_pcm16, load_chime_pcm16,
    normalize_pcm16_le, waveform_peaks, ChimeKind, LoudnessMode, TARGET_SAMPLE_RATE,
};
use crate::config::AsrProfile;
use crate::hud::HudState;
use crate::onnx::models::resolve_asr_files_for_profile;
use crate::speaker::{evaluate_policy, now_unix_ms, SpeakerMatch, SpeakerRole};
use crate::trace::{StageStatus, StageTiming, TraceBuilder};

const MAX_OPENAI_AUDIO_BYTES: usize = 25 * 1024 * 1024;

#[derive(Debug, Default, Deserialize)]
struct TranscriptionQuery {
    language: Option<String>,
    response_format: Option<String>,
    sample_rate: Option<u32>,
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    #[allow(dead_code)]
    model: Option<String>,
    input: String,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    normalize: Option<String>,
    #[serde(default)]
    target_dbfs: Option<f32>,
    #[serde(default)]
    gain_db: Option<f32>,
    #[serde(default)]
    chime: Option<bool>,
}

#[derive(Debug, Serialize)]
struct OpenAiModelObject {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: &'static str,
}

#[derive(Debug, Serialize)]
struct OpenAiModelsList {
    object: &'static str,
    data: Vec<OpenAiModelObject>,
}

#[derive(Debug, Serialize)]
struct VerboseSpeakerInfo {
    name: String,
    role: SpeakerRole,
    score: f32,
    threshold: f32,
    authorized: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    blocked_reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    refusal_text: Option<String>,
}

#[derive(Debug, Serialize)]
struct VerboseTranscription {
    task: &'static str,
    language: String,
    duration: f64,
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<VerboseSpeakerInfo>,
    stages: Vec<StageTiming>,
    total_ms: u64,
    waveform: Vec<f32>,
}

/// Parsed multipart form payload preserving raw binary audio bytes without UTF-8 loss.
#[derive(Debug, Default)]
struct ParsedMultipart<'a> {
    fields: HashMap<String, String>,
    file_bytes: Option<&'a [u8]>,
    file_name: Option<String>,
    file_content_type: Option<String>,
}

/// Mounts OpenAI-compatible audio routes (`/v1/models`, `/v1/audio/transcriptions`, `/v1/audio/speech`)
/// onto the shared Axum server with permissive CORS headers for direct browser/client integration.
pub fn openai_router() -> Router<Arc<HudState>> {
    Router::new()
        .route("/v1/models", get(list_models))
        .route(
            "/v1/audio/transcriptions",
            post(create_transcription).layer(DefaultBodyLimit::max(MAX_OPENAI_AUDIO_BYTES)),
        )
        .route("/v1/audio/speech", post(create_speech))
        .layer(middleware::from_fn(openai_cors_middleware))
}

async fn openai_cors_middleware(req: Request<Body>, next: Next) -> Response<Body> {
    if req.method() == Method::OPTIONS {
        let mut resp = Response::new(Body::empty());
        *resp.status_mut() = StatusCode::NO_CONTENT;
        attach_cors_headers(resp.headers_mut());
        return resp;
    }
    let mut resp = next.run(req).await;
    attach_cors_headers(resp.headers_mut());
    resp
}

fn attach_cors_headers(headers: &mut HeaderMap) {
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_METHODS,
        HeaderValue::from_static("GET, POST, OPTIONS"),
    );
    headers.insert(
        header::ACCESS_CONTROL_ALLOW_HEADERS,
        HeaderValue::from_static("Authorization, Content-Type, X-Requested-With"),
    );
    headers.insert(
        header::ACCESS_CONTROL_EXPOSE_HEADERS,
        HeaderValue::from_static(
            "X-Speaker-Name, X-Speaker-Role, X-Speaker-Score, X-Speaker-Authorized, X-Speaker-Reason, X-Sample-Rate, X-Audio-Channels, X-TTS-Ms, X-TTS-TTFB-Ms, X-Loudness-Mode, X-Gain-Db, X-Chime-Applied",
        ),
    );
}

fn openai_error(
    status: StatusCode,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> Response<Body> {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "param": param,
            "code": code,
        }
    });
    (status, Json(body)).into_response()
}

async fn list_models(State(state): State<Arc<HudState>>) -> Json<OpenAiModelsList> {
    let created = now_unix_ms() / 1000;
    let mut ids = vec!["whisper-1".to_string()];
    let active = state.config.asr_profile;
    ids.push(format!("wyoming-one-{}", active.as_str()));
    for (profile, id) in [
        (AsrProfile::SenseVoice, "sensevoice-small"),
        (AsrProfile::Parakeet, "parakeet-tdt"),
    ] {
        if profile == active
            || resolve_asr_files_for_profile(&state.config.models_dir, profile).is_some()
        {
            ids.push(id.to_string());
        }
    }
    ids.extend([
        "tts-1".to_string(),
        "tts-1-hd".to_string(),
        "kokoro-82m".to_string(),
    ]);

    let data = ids
        .into_iter()
        .map(|id| OpenAiModelObject {
            id,
            object: "model",
            created,
            owned_by: "wyoming-one",
        })
        .collect();
    Json(OpenAiModelsList {
        object: "list",
        data,
    })
}

async fn create_transcription(
    State(state): State<Arc<HudState>>,
    headers: HeaderMap,
    Query(query): Query<TranscriptionQuery>,
    body: Bytes,
) -> Response<Body> {
    let content_type = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let (audio_bytes, file_name, part_ct, language_hint, response_format, sample_rate) =
        if let Some(boundary) = extract_multipart_boundary(content_type) {
            let parsed = match parse_multipart(&body, &boundary) {
                Ok(p) => p,
                Err(msg) => {
                    return openai_error(
                        StatusCode::BAD_REQUEST,
                        msg,
                        "invalid_request_error",
                        Some("file"),
                        "invalid_multipart",
                    );
                }
            };
            let Some(bytes) = parsed.file_bytes else {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    "missing multipart audio field 'file'",
                    "invalid_request_error",
                    Some("file"),
                    "missing_file",
                );
            };
            let lang = parsed
                .fields
                .get("language")
                .cloned()
                .or(query.language)
                .filter(|s| !s.trim().is_empty());
            let fmt = parsed
                .fields
                .get("response_format")
                .cloned()
                .or(query.response_format)
                .unwrap_or_else(|| "json".to_string());
            let sr = parsed
                .fields
                .get("sample_rate")
                .and_then(|s| s.trim().parse::<u32>().ok())
                .or(query.sample_rate)
                .unwrap_or(TARGET_SAMPLE_RATE);
            (
                bytes,
                parsed.file_name,
                parsed.file_content_type,
                lang,
                fmt,
                sr,
            )
        } else {
            let lang = query.language.filter(|s| !s.trim().is_empty());
            let fmt = query.response_format.unwrap_or_else(|| "json".to_string());
            let sr = query.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
            (
                body.as_ref(),
                None,
                Some(content_type.to_string()),
                lang,
                fmt,
                sr,
            )
        };

    let samples = match decode_openai_audio(
        audio_bytes,
        file_name.as_deref(),
        part_ct.as_deref(),
        sample_rate,
    ) {
        Ok(s) => s,
        Err(msg) => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                msg,
                "invalid_request_error",
                Some("file"),
                "unsupported_audio_format",
            );
        }
    };

    let duration_sec =
        ((samples.len() as f64 / f64::from(TARGET_SAMPLE_RATE)) * 100.0).round() / 100.0;
    let peaks = waveform_peaks(&samples, 64);
    let mut trace = TraceBuilder::start("openai", Some("http-api".to_string()));
    trace.set_waveform(peaks.clone());

    // Run household speaker identification when voiceprints are enrolled locally.
    let mut stages = Vec::with_capacity(2);
    let speaker_match = if !state.speakers.is_empty() {
        let spk_start = trace.elapsed_ms();
        let spk_t0 = Instant::now();
        match state.onnx.extract_speaker_embedding(samples.clone()).await {
            Ok(embedding) => {
                let matched = state
                    .speakers
                    .identify(&embedding, state.config.speaker_threshold);
                let dur = spk_t0.elapsed().as_millis() as u64;
                let detail = format!(
                    "{} ({}) {:.2}",
                    matched.speaker_name, matched.role, matched.score
                );
                trace.set_speaker(&matched.speaker_name, matched.role, matched.score);
                trace.push_stage(
                    "SpeakerID",
                    spk_start,
                    dur,
                    StageStatus::Ok,
                    Some(detail.clone()),
                );
                stages.push(StageTiming {
                    stage: "SpeakerID".to_string(),
                    start_ms: spk_start,
                    duration_ms: dur,
                    status: StageStatus::Ok,
                    detail: Some(detail),
                });
                Some(matched)
            }
            Err(err) => {
                let dur = spk_t0.elapsed().as_millis() as u64;
                let detail = err.to_string();
                let guest = SpeakerMatch {
                    speaker_id: None,
                    speaker_name: "Guest".to_string(),
                    role: SpeakerRole::Guest,
                    score: 0.0,
                    threshold: state.config.speaker_threshold,
                };
                trace.set_speaker(&guest.speaker_name, guest.role, 0.0);
                trace.push_stage(
                    "SpeakerID",
                    spk_start,
                    dur,
                    StageStatus::Error,
                    Some(detail.clone()),
                );
                stages.push(StageTiming {
                    stage: "SpeakerID".to_string(),
                    start_ms: spk_start,
                    duration_ms: dur,
                    status: StageStatus::Error,
                    detail: Some(detail),
                });
                Some(guest)
            }
        }
    } else {
        None
    };

    let asr_start = trace.elapsed_ms();
    let asr_t0 = Instant::now();
    let transcript = match state.onnx.transcribe(samples, language_hint.clone()).await {
        Ok(text) => {
            let dur = asr_t0.elapsed().as_millis() as u64;
            let detail = format!(
                "{} · {} chars",
                state.config.asr_profile.as_str(),
                text.chars().count()
            );
            trace.set_transcript(&text);
            trace.push_stage("ASR", asr_start, dur, StageStatus::Ok, Some(detail.clone()));
            stages.push(StageTiming {
                stage: "ASR".to_string(),
                start_ms: asr_start,
                duration_ms: dur,
                status: StageStatus::Ok,
                detail: Some(detail),
            });
            text
        }
        Err(err) if err.code == "AUDIO_SILENT" => {
            let dur = asr_t0.elapsed().as_millis() as u64;
            let detail = err.to_string();
            trace.push_stage(
                "ASR",
                asr_start,
                dur,
                StageStatus::Skipped,
                Some(detail.clone()),
            );
            stages.push(StageTiming {
                stage: "ASR".to_string(),
                start_ms: asr_start,
                duration_ms: dur,
                status: StageStatus::Skipped,
                detail: Some(detail),
            });
            String::new()
        }
        Err(err) => {
            let dur = asr_t0.elapsed().as_millis() as u64;
            let detail = err.to_string();
            warn!(%err, "OpenAI transcription ASR failed");
            trace.set_verdict("ERROR", Some(detail.clone()));
            trace.push_stage("ASR", asr_start, dur, StageStatus::Error, Some(detail));
            state.traces.record(trace.finish());
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.message,
                "server_error",
                None,
                err.code,
            );
        }
    };

    let speaker_info = speaker_match.map(|matched| {
        let decision = evaluate_policy(&matched, &transcript, &state.config.restricted_keywords);
        if !decision.allowed {
            trace.set_verdict("SPEAKER_DENIED", decision.reason.clone());
        }
        VerboseSpeakerInfo {
            name: matched.speaker_name,
            role: matched.role,
            score: (matched.score * 1000.0).round() / 1000.0,
            threshold: matched.threshold,
            authorized: decision.allowed,
            blocked_reason: decision.reason,
            refusal_text: decision.refusal_text,
        }
    });

    let finished = trace.finish();
    let total_ms = finished.total_ms;
    state.traces.record(finished);

    let mut resp = match response_format.trim().to_ascii_lowercase().as_str() {
        "text" => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            transcript,
        )
            .into_response(),
        "verbose_json" => Json(VerboseTranscription {
            task: "transcribe",
            language: language_hint
                .or_else(|| {
                    (!state.config.asr_language.is_empty())
                        .then(|| state.config.asr_language.clone())
                })
                .unwrap_or_else(|| "auto".to_string()),
            duration: duration_sec,
            text: transcript,
            speaker: speaker_info.as_ref().map(|s| VerboseSpeakerInfo {
                name: s.name.clone(),
                role: s.role,
                score: s.score,
                threshold: s.threshold,
                authorized: s.authorized,
                blocked_reason: s.blocked_reason.clone(),
                refusal_text: s.refusal_text.clone(),
            }),
            stages,
            total_ms,
            waveform: peaks,
        })
        .into_response(),
        _ => Json(json!({ "text": transcript })).into_response(),
    };

    if let Some(info) = speaker_info {
        attach_speaker_headers(resp.headers_mut(), &info);
    }
    resp
}

async fn create_speech(
    State(state): State<Arc<HudState>>,
    Json(req): Json<SpeechRequest>,
) -> Response<Body> {
    let text = req.input.trim().to_string();
    if text.is_empty() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "'input' must not be empty",
            "invalid_request_error",
            Some("input"),
            "invalid_input",
        );
    }
    let fmt = req
        .response_format
        .as_deref()
        .unwrap_or("wav")
        .trim()
        .to_ascii_lowercase();
    if fmt != "wav" && fmt != "pcm" {
        return openai_error(
            StatusCode::BAD_REQUEST,
            format!("unsupported response_format '{fmt}'; supported formats: wav, pcm"),
            "invalid_request_error",
            Some("response_format"),
            "unsupported_response_format",
        );
    }

    let norm_mode = match req.normalize.as_deref() {
        Some(raw) => match LoudnessMode::from_str(raw) {
            Ok(m) => m,
            Err(msg) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("normalize"),
                    "invalid_normalize_mode",
                );
            }
        },
        None => state.config.tts_normalize_mode,
    };
    let target_dbfs = req
        .target_dbfs
        .unwrap_or(state.config.tts_target_dbfs)
        .clamp(-36.0, -0.1);
    let gain_db = req
        .gain_db
        .unwrap_or(state.config.tts_gain_db)
        .clamp(-24.0, 24.0);
    let chime_enabled = req.chime.unwrap_or(state.config.chime_enabled);

    let mut trace = TraceBuilder::start("openai", Some("http-api".to_string()));
    trace.set_transcript(&text);
    let tts_start = trace.elapsed_ms();
    let t0 = Instant::now();

    let (tx, mut rx) = mpsc::unbounded_channel();
    let onnx = Arc::clone(&state.onnx);
    let synth_text = text.clone();
    let voice = req.voice.clone();
    let speed = req.speed;
    let synth_task = tokio::spawn(async move {
        onnx.synthesize_streaming(synth_text, voice, speed, tx)
            .await
    });

    let mut pcm_bytes = Vec::new();
    let mut ttfb_ms: Option<u64> = None;
    while let Some(chunk) = rx.recv().await {
        if ttfb_ms.is_none() {
            ttfb_ms = Some(t0.elapsed().as_millis() as u64);
        }
        pcm_bytes.extend_from_slice(&chunk.pcm16_le);
    }

    let synth_res = synth_task.await;
    let total_tts_ms = t0.elapsed().as_millis() as u64;
    let first_ms = ttfb_ms.unwrap_or(total_tts_ms);

    let sample_rate = match synth_res {
        Ok(Ok((sr, samples))) => {
            trace.push_stage(
                "TTS",
                tts_start,
                total_tts_ms,
                StageStatus::Ok,
                Some(format!(
                    "Kokoro {sr}Hz TTFB={first_ms}ms norm={norm_mode}{}{} ({samples} samples)",
                    if gain_db.abs() > 0.01 {
                        format!(" {gain_db:+.1}dB")
                    } else {
                        String::new()
                    },
                    if chime_enabled { " +chime" } else { "" }
                )),
            );
            state.traces.record(trace.finish());
            sr
        }
        Ok(Err(err)) => {
            let detail = err.to_string();
            warn!(%err, "OpenAI speech Kokoro TTS failed");
            trace.set_verdict("ERROR", Some(detail.clone()));
            trace.push_stage(
                "TTS",
                tts_start,
                total_tts_ms,
                StageStatus::Error,
                Some(detail),
            );
            state.traces.record(trace.finish());
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                err.message,
                "server_error",
                None,
                err.code,
            );
        }
        Err(join_err) => {
            let msg = format!("TTS task join error: {join_err}");
            warn!(%msg, "OpenAI speech Kokoro TTS task failed");
            trace.set_verdict("ERROR", Some(msg.clone()));
            trace.push_stage(
                "TTS",
                tts_start,
                total_tts_ms,
                StageStatus::Error,
                Some(msg.clone()),
            );
            state.traces.record(trace.finish());
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                msg,
                "server_error",
                None,
                "WORKER_PANIC",
            );
        }
    };

    // Normalize the complete utterance together so sentence endings stay level without sudden jumps.
    let leveled_speech = normalize_pcm16_le(&pcm_bytes, norm_mode, target_dbfs, gain_db, 18.0);
    let mut final_pcm = Vec::with_capacity(leveled_speech.len());
    let mut chime_applied = false;
    if chime_enabled {
        match load_chime_pcm16(
            state.config.chime_response_wav.as_deref(),
            ChimeKind::Response,
            sample_rate,
            norm_mode,
            target_dbfs,
            gain_db,
        ) {
            Ok(chime_pcm) => {
                final_pcm.extend_from_slice(&chime_pcm);
                chime_applied = true;
            }
            Err(err) => warn!(%err, "skipping response chime for /v1/audio/speech"),
        }
    }
    final_pcm.extend_from_slice(&leveled_speech);

    let (mime, payload) = if fmt == "pcm" {
        ("audio/pcm", final_pcm)
    } else {
        ("audio/wav", encode_wav_pcm16(&final_pcm, sample_rate))
    };

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime)
        .header("X-Sample-Rate", sample_rate.to_string())
        .header("X-Audio-Channels", "1")
        .header("X-TTS-Ms", total_tts_ms.to_string())
        .header("X-TTS-TTFB-Ms", first_ms.to_string())
        .header("X-Loudness-Mode", norm_mode.as_str())
        .header("X-Gain-Db", format!("{gain_db:.1}"))
        .header(
            "X-Chime-Applied",
            if chime_applied { "true" } else { "false" },
        )
        .body(Body::from(payload))
        .expect("speech response")
}

fn attach_speaker_headers(headers: &mut HeaderMap, info: &VerboseSpeakerInfo) {
    insert_encoded_header(headers, "x-speaker-name", &info.name);
    insert_encoded_header(
        headers,
        "x-speaker-role",
        &info.role.to_string().to_ascii_lowercase(),
    );
    insert_encoded_header(headers, "x-speaker-score", &format!("{:.3}", info.score));
    insert_encoded_header(
        headers,
        "x-speaker-authorized",
        if info.authorized { "true" } else { "false" },
    );
    if let Some(reason) = &info.blocked_reason {
        insert_encoded_header(headers, "x-speaker-reason", reason);
    }
}

/// Percent-encodes non-ASCII or control bytes so UTF-8 speaker names never fail HTTP header validation.
fn insert_encoded_header(headers: &mut HeaderMap, name: &'static str, raw: &str) {
    let encoded = percent_encode_header_value(raw);
    if let Ok(val) = HeaderValue::from_str(&encoded) {
        headers.insert(name, val);
    }
}

fn percent_encode_header_value(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw.as_bytes() {
        if (0x20..=0x7E).contains(&b) && b != b'%' {
            out.push(b as char);
        } else {
            out.push('%');
            out.push_str(&format!("{b:02X}"));
        }
    }
    out
}

fn decode_openai_audio(
    bytes: &[u8],
    file_name: Option<&str>,
    content_type: Option<&str>,
    sample_rate: u32,
) -> Result<Vec<f32>, String> {
    if bytes.is_empty() {
        return Err("audio payload is empty".to_string());
    }
    let is_wav = bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE";
    if is_wav {
        return decode_wav_bytes_to_16k_mono(bytes).map_err(|e| format!("invalid WAV audio: {e}"));
    }

    let lower_name = file_name.unwrap_or("").to_ascii_lowercase();
    let lower_ct = content_type.unwrap_or("").to_ascii_lowercase();
    let is_pcm = lower_name.ends_with(".pcm")
        || lower_name.ends_with(".raw")
        || lower_name.ends_with(".l16")
        || lower_ct.contains("audio/pcm")
        || lower_ct.contains("audio/l16")
        || lower_ct.contains("application/octet-stream");
    if is_pcm {
        if bytes.len() < 2 {
            return Err("PCM audio payload too short".to_string());
        }
        return Ok(decode_pcm_to_16k_mono(
            bytes,
            sample_rate.clamp(8_000, 48_000),
            2,
            1,
        ));
    }

    Err(format!(
        "unsupported audio format (file='{lower_name}', content-type='{lower_ct}'); send WAV or 16-bit mono PCM"
    ))
}

fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    if !content_type
        .to_ascii_lowercase()
        .starts_with("multipart/form-data")
    {
        return None;
    }
    for param in content_type.split(';').skip(1) {
        let trimmed = param.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            if k.trim().eq_ignore_ascii_case("boundary") {
                let val = v.trim().trim_matches('"');
                if !val.is_empty() {
                    return Some(val.to_string());
                }
            }
        }
    }
    None
}

fn parse_multipart<'a>(body: &'a [u8], boundary: &str) -> Result<ParsedMultipart<'a>, String> {
    let marker = format!("--{boundary}").into_bytes();
    let mut parsed = ParsedMultipart::default();
    let mut pos = find_subslice(body, &marker, 0)
        .ok_or_else(|| "multipart boundary not found in request body".to_string())?;

    loop {
        pos += marker.len();
        if body[pos..].starts_with(b"--") {
            break;
        }
        if body[pos..].starts_with(b"\r\n") {
            pos += 2;
        } else if body[pos..].starts_with(b"\n") {
            pos += 1;
        } else {
            return Err("malformed multipart boundary delimiter".to_string());
        }

        let next = find_subslice(body, &marker, pos)
            .ok_or_else(|| "unterminated multipart section".to_string())?;
        let mut part = &body[pos..next];
        if let Some(stripped) = part.strip_suffix(b"\r\n") {
            part = stripped;
        } else if let Some(stripped) = part.strip_suffix(b"\n") {
            part = stripped;
        }

        let (head_bytes, content, _) = split_part_headers(part)
            .ok_or_else(|| "multipart section missing header separator".to_string())?;
        let head_str = std::str::from_utf8(head_bytes)
            .map_err(|_| "multipart headers contain invalid UTF-8".to_string())?;

        let mut name = None;
        let mut filename = None;
        let mut part_ct = None;
        for line in head_str.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_ascii_lowercase();
                if key == "content-disposition" {
                    name = extract_header_param(v, "name");
                    filename = extract_header_param(v, "filename");
                } else if key == "content-type" {
                    part_ct = Some(v.trim().to_string());
                }
            }
        }

        if let Some(field_name) = name {
            if field_name == "file" || filename.is_some() && parsed.file_bytes.is_none() {
                parsed.file_bytes = Some(content);
                parsed.file_name = filename;
                parsed.file_content_type = part_ct;
            } else if let Ok(text) = std::str::from_utf8(content) {
                parsed.fields.insert(field_name, text.trim().to_string());
            }
        }
        pos = next;
    }

    Ok(parsed)
}

fn split_part_headers(part: &[u8]) -> Option<(&[u8], &[u8], usize)> {
    if let Some(idx) = find_subslice(part, b"\r\n\r\n", 0) {
        return Some((&part[..idx], &part[idx + 4..], 4));
    }
    if let Some(idx) = find_subslice(part, b"\n\n", 0) {
        return Some((&part[..idx], &part[idx + 2..], 2));
    }
    None
}

fn extract_header_param(header_val: &str, target: &str) -> Option<String> {
    for part in header_val.split(';') {
        if let Some((k, v)) = part.trim().split_once('=') {
            if k.trim().eq_ignore_ascii_case(target) {
                return Some(v.trim().trim_matches('"').to_string());
            }
        }
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8], start: usize) -> Option<usize> {
    if needle.is_empty() || start + needle.len() > haystack.len() {
        return None;
    }
    haystack[start..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|rel| start + rel)
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    use super::*;
    use crate::audio::f32_to_pcm16_le_bytes;
    use crate::config::Config;
    use crate::onnx::OnnxPool;
    use crate::speaker::SpeakerStore;
    use crate::trace::TraceHub;
    use crate::turn::SemanticTurnDetector;

    #[test]
    fn multipart_parser_preserves_binary_audio_and_decodes_wav_and_pcm() {
        let ct = r#"multipart/form-data; boundary="----TestBound123"; charset=utf-8"#;
        let boundary = extract_multipart_boundary(ct).expect("boundary");
        assert_eq!(boundary, "----TestBound123");

        // Include raw non-UTF-8 bytes and CRLF sequences inside the binary payload.
        let mut raw_pcm = vec![0x00, 0xFF, 0x0D, 0x0A, 0x80, 0x7F];
        raw_pcm.extend_from_slice(&f32_to_pcm16_le_bytes(&[0.25, -0.25, 0.5]));
        let wav = encode_wav_pcm16(&raw_pcm, 16_000);

        let mut body = Vec::new();
        body.extend_from_slice(
            b"------TestBound123\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nzh\r\n",
        );
        body.extend_from_slice(
            b"------TestBound123\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n",
        );
        body.extend_from_slice(
            b"------TestBound123\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(b"\r\n------TestBound123--\r\n");

        let parsed = parse_multipart(&body, &boundary).expect("parse multipart");
        assert_eq!(
            parsed.fields.get("language").map(String::as_str),
            Some("zh")
        );
        assert_eq!(
            parsed.fields.get("response_format").map(String::as_str),
            Some("verbose_json")
        );
        assert_eq!(parsed.file_name.as_deref(), Some("clip.wav"));
        assert_eq!(parsed.file_bytes, Some(wav.as_slice()));

        let decoded_wav = decode_openai_audio(
            parsed.file_bytes.unwrap(),
            parsed.file_name.as_deref(),
            parsed.file_content_type.as_deref(),
            16_000,
        )
        .expect("decode wav");
        assert_eq!(decoded_wav.len(), raw_pcm.len() / 2);

        let decoded_pcm =
            decode_openai_audio(&raw_pcm, Some("sample.pcm"), Some("audio/pcm"), 16_000)
                .expect("decode pcm");
        assert_eq!(decoded_pcm.len(), raw_pcm.len() / 2);
        assert!(
            decode_openai_audio(b"not-audio", Some("x.mp3"), Some("audio/mpeg"), 16_000).is_err()
        );

        // Non-ASCII speaker names percent-encode cleanly for HTTP headers.
        assert_eq!(percent_encode_header_value("Dad"), "Dad");
        assert!(percent_encode_header_value("爸爸").starts_with('%'));
    }

    #[tokio::test]
    async fn openai_routes_serve_models_cors_and_reject_invalid_speech_format() {
        let cfg = Config::default();
        let dir = std::env::temp_dir().join(format!("wyoming-one-oai-{}", now_unix_ms()));
        let turn = Arc::new(SemanticTurnDetector::new(
            cfg.semantic_turn_enabled,
            cfg.semantic_turn_threshold,
            cfg.semantic_turn_grace_ms,
            cfg.models_dir.clone(),
        ));
        let state = Arc::new(HudState {
            onnx: OnnxPool::new(cfg.clone()),
            turn,
            speakers: Arc::new(
                SpeakerStore::load_or_empty(dir.join("speakers.json")).expect("store"),
            ),
            traces: Arc::new(TraceHub::default()),
            config: cfg,
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(crate::hud::serve(state, listener));

        let mut s1 = TcpStream::connect(addr).await.expect("connect models");
        s1.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .expect("write");
        let mut resp1 = String::new();
        s1.read_to_string(&mut resp1).await.expect("read models");
        assert!(resp1.contains("200 OK"));
        assert!(resp1
            .to_ascii_lowercase()
            .contains("access-control-allow-origin: *"));
        let body1 = resp1.split("\r\n\r\n").nth(1).expect("models body");
        let json1: serde_json::Value = serde_json::from_str(body1).expect("valid json");
        let ids: Vec<&str> = json1["data"]
            .as_array()
            .expect("data array")
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(ids.contains(&"whisper-1"));
        assert!(ids.contains(&"kokoro-82m"));
        assert!(ids.contains(&"tts-1"));

        let bad_req = r#"{"model":"tts-1","input":"hi","response_format":"ogg"}"#;
        let mut s2 = TcpStream::connect(addr).await.expect("connect speech");
        s2.write_all(
            format!(
                "POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                bad_req.len(),
                bad_req
            )
            .as_bytes(),
        )
        .await
        .expect("write speech");
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).await.expect("read speech");
        assert!(resp2.contains("400 Bad Request"));
        assert!(resp2.contains("unsupported_response_format"));

        let mut s3 = TcpStream::connect(addr).await.expect("connect diag");
        s3.write_all(
            b"GET /api/diagnostics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await
        .expect("write diag");
        let mut resp3 = String::new();
        s3.read_to_string(&mut resp3).await.expect("read diag");
        assert!(resp3.contains("200 OK"));
        let diag_json: serde_json::Value =
            serde_json::from_str(resp3.split("\r\n\r\n").nth(1).expect("diag body"))
                .expect("valid diag json");
        assert_eq!(
            diag_json["pipelines"].as_array().expect("pipelines").len(),
            3
        );
        assert!(diag_json["audio_config"]["tts_normalize_mode"].is_string());

        let mut s4 = TcpStream::connect(addr).await.expect("connect chime");
        s4.write_all(b"GET /api/chime?kind=wake&gain_db=3 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .expect("write chime");
        let mut resp4 = Vec::new();
        s4.read_to_end(&mut resp4).await.expect("read chime");
        let split_at = find_subslice(&resp4, b"\r\n\r\n", 0).expect("header split") + 4;
        assert!(String::from_utf8_lossy(&resp4[..split_at]).contains("200 OK"));
        assert!(resp4[split_at..].starts_with(b"RIFF"));

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
