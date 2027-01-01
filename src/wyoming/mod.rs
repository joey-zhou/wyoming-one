pub mod protocol;

use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Map, Value};
use tokio::io::BufReader;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

use crate::audio::{
    decode_pcm_to_16k_mono, is_valid_sample_rate, load_chime_pcm16, normalize_pcm16_le,
    waveform_peaks, ChimeKind, MONO_CHANNELS, PCM16_WIDTH_BYTES, TARGET_SAMPLE_RATE,
};
use crate::config::{Config, VERSION};
use crate::onnx::{OnnxPool, KOKORO_VOICES};
use crate::speaker::{evaluate_policy, SpeakerStore};
use crate::trace::{StageStatus, TraceBuilder, TraceHub};
use crate::wyoming::protocol::{read_event, write_event, WyomingEvent};

/// Shared services injected into each Wyoming TCP connection.
pub struct WyomingState {
    pub config: Config,
    pub onnx: Arc<OnnxPool>,
    pub speakers: Arc<SpeakerStore>,
    pub traces: Arc<TraceHub>,
}

/// Runs the Wyoming TCP server (`:10400`) serving `describe`, ASR (`transcribe`), and Kokoro TTS (`synthesize`).
pub async fn serve(state: Arc<WyomingState>, listener: TcpListener) -> io::Result<()> {
    let local_addr = listener.local_addr()?;
    info!(%local_addr, "Wyoming TCP server listening");
    loop {
        let (stream, peer) = listener.accept().await?;
        let conn_state = Arc::clone(&state);
        tokio::spawn(async move {
            if let Err(err) = handle_connection(stream, peer, conn_state).await {
                debug!(%peer, %err, "Wyoming TCP connection closed with error");
            }
        });
    }
}

struct AudioFormat {
    rate: u32,
    width: u16,
    channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            rate: TARGET_SAMPLE_RATE,
            width: PCM16_WIDTH_BYTES,
            channels: MONO_CHANNELS,
        }
    }
}

async fn handle_connection(
    stream: TcpStream,
    peer: SocketAddr,
    state: Arc<WyomingState>,
) -> io::Result<()> {
    let _ = stream.set_nodelay(true);
    let (read_half, mut writer) = stream.into_split();
    let mut reader = BufReader::new(read_half);

    let mut format = AudioFormat::default();
    let mut asr_samples: Vec<f32> = Vec::new();
    let mut asr_lang: Option<String> = None;
    let mut invalid_rate: Option<u32> = None;
    let mut active_trace: Option<TraceBuilder> = None;

    // Streaming TTS accumulator for `synthesize-start` -> `synthesize-chunk`* -> `synthesize-stop`.
    let mut tts_stream_voice: Option<String> = None;
    let mut tts_stream_buf = String::new();
    let mut tts_streaming_active = false;

    let max_samples = (state.config.max_run_ms as usize) * (TARGET_SAMPLE_RATE as usize) / 1000;

    while let Some(event) = read_event(&mut reader).await? {
        match event.event_type.as_str() {
            "describe" => {
                let info_evt = build_info_event(&state.config);
                write_event(&mut writer, &info_evt).await?;
            }
            "ping" => {
                write_event(&mut writer, &WyomingEvent::new("pong")).await?;
            }
            "transcribe" => {
                asr_samples.clear();
                invalid_rate = None;
                asr_lang = event.data_str("language").map(str::to_string);
                let satellite_id = event
                    .data_str("satellite_id")
                    .or_else(|| event.data_str("name"))
                    .map(str::to_string);
                active_trace = Some(TraceBuilder::start("wyoming", satellite_id));
                debug!(%peer, lang = ?asr_lang, "Wyoming transcribe started");
            }
            "audio-start" => {
                let rate = event.data_u32("rate").unwrap_or(TARGET_SAMPLE_RATE);
                invalid_rate = (!is_valid_sample_rate(rate)).then_some(rate);
                if let Some(bad) = invalid_rate {
                    warn!(%peer, rate = bad, "Wyoming audio-start reported invalid sample rate");
                }
                format = AudioFormat {
                    rate,
                    width: event.data_u16("width").unwrap_or(PCM16_WIDTH_BYTES),
                    channels: event.data_u16("channels").unwrap_or(MONO_CHANNELS),
                };
                if active_trace.is_none() {
                    asr_samples.clear();
                    active_trace = Some(TraceBuilder::start("wyoming", None));
                }
            }
            "audio-chunk" => {
                let rate = event.data_u32("rate").unwrap_or(format.rate);
                let width = event.data_u16("width").unwrap_or(format.width);
                let channels = event.data_u16("channels").unwrap_or(format.channels);
                if !is_valid_sample_rate(rate) {
                    invalid_rate = Some(rate);
                    continue;
                }
                if !event.payload.is_empty() && asr_samples.len() < max_samples {
                    let converted = decode_pcm_to_16k_mono(&event.payload, rate, width, channels);
                    let remaining = max_samples.saturating_sub(asr_samples.len());
                    asr_samples.extend_from_slice(&converted[..converted.len().min(remaining)]);
                }
            }
            "audio-stop" => {
                let samples = std::mem::take(&mut asr_samples);
                let lang = asr_lang.take();
                let bad_rate = invalid_rate.take();
                let trace = active_trace
                    .take()
                    .unwrap_or_else(|| TraceBuilder::start("wyoming", None));
                let resp = if let Some(rate) = bad_rate {
                    record_invalid_rate_response(&state, rate, trace)
                } else {
                    process_asr_and_speaker(&state, samples, lang, trace).await
                };
                write_event(&mut writer, &resp).await?;
            }
            "synthesize" => {
                let text = event.data_str("text").unwrap_or("").to_string();
                let voice_name = extract_voice_name(&event.data);
                handle_synthesize(&state, &mut writer, text, voice_name, false).await?;
            }
            "synthesize-start" => {
                tts_stream_buf.clear();
                tts_stream_voice = extract_voice_name(&event.data);
                tts_streaming_active = true;
            }
            "synthesize-chunk" => {
                if let Some(chunk) = event.data_str("text") {
                    tts_stream_buf.push_str(chunk);
                }
            }
            "synthesize-stop" => {
                if tts_streaming_active {
                    let text = std::mem::take(&mut tts_stream_buf);
                    let voice_name = tts_stream_voice.take();
                    tts_streaming_active = false;
                    handle_synthesize(&state, &mut writer, text, voice_name, true).await?;
                }
            }
            other => {
                debug!(%peer, event_type = other, "ignoring unsupported Wyoming event");
            }
        }
    }

    Ok(())
}

fn record_invalid_rate_response(
    state: &Arc<WyomingState>,
    rate: u32,
    mut trace: TraceBuilder,
) -> WyomingEvent {
    let msg = format!("unsupported sample rate {rate} Hz (expected 8000..=96000 Hz)");
    trace.set_verdict("ERROR", Some(format!("SAMPLE_RATE_INVALID: {msg}")));
    trace.push_stage(
        "ASR",
        trace.elapsed_ms(),
        0,
        StageStatus::Error,
        Some(format!("SAMPLE_RATE_INVALID: {msg}")),
    );
    state.traces.record(trace.finish());
    let mut ctx = Map::new();
    ctx.insert("error_code".to_string(), json!("SAMPLE_RATE_INVALID"));
    ctx.insert("error".to_string(), json!(msg));
    let mut data = Map::new();
    data.insert("text".to_string(), json!(""));
    data.insert("context".to_string(), Value::Object(ctx));
    WyomingEvent::with_data("transcript", data)
}

async fn process_asr_and_speaker(
    state: &Arc<WyomingState>,
    samples: Vec<f32>,
    language_hint: Option<String>,
    mut trace: TraceBuilder,
) -> WyomingEvent {
    trace.set_waveform(waveform_peaks(&samples, 64));

    // 1. Household Speaker Identification (runs only when local voiceprints are enrolled).
    let speaker_match = if !state.speakers.is_empty() {
        let spk_start_offset = trace.elapsed_ms();
        let spk_t0 = Instant::now();
        match state.onnx.extract_speaker_embedding(samples.clone()).await {
            Ok(embedding) => {
                let matched = state
                    .speakers
                    .identify(&embedding, state.config.speaker_threshold);
                let dur = spk_t0.elapsed().as_millis() as u64;
                trace.set_speaker(&matched.speaker_name, matched.role, matched.score);
                trace.push_stage(
                    "SpeakerID",
                    spk_start_offset,
                    dur,
                    StageStatus::Ok,
                    Some(format!(
                        "{} ({}) {:.2}",
                        matched.speaker_name, matched.role, matched.score
                    )),
                );
                Some(matched)
            }
            Err(err) => {
                let dur = spk_t0.elapsed().as_millis() as u64;
                warn!(%err, "speaker embedding extraction failed; treating as Guest");
                let guest = crate::speaker::SpeakerMatch {
                    speaker_id: None,
                    speaker_name: "Guest".to_string(),
                    role: crate::speaker::SpeakerRole::Guest,
                    score: 0.0,
                    threshold: state.config.speaker_threshold,
                };
                trace.set_speaker(&guest.speaker_name, guest.role, 0.0);
                trace.push_stage(
                    "SpeakerID",
                    spk_start_offset,
                    dur,
                    StageStatus::Error,
                    Some(err.to_string()),
                );
                Some(guest)
            }
        }
    } else {
        trace.push_stage(
            "SpeakerID",
            trace.elapsed_ms(),
            0,
            StageStatus::Skipped,
            Some("no household voiceprints enrolled".to_string()),
        );
        None
    };

    // 2. Pure-CPU ONNX ASR transcription.
    let asr_start_offset = trace.elapsed_ms();
    let asr_t0 = Instant::now();
    let transcript = match state.onnx.transcribe(samples, language_hint).await {
        Ok(text) => {
            let dur = asr_t0.elapsed().as_millis() as u64;
            trace.set_transcript(&text);
            trace.push_stage(
                "ASR",
                asr_start_offset,
                dur,
                StageStatus::Ok,
                Some(format!("{} chars", text.chars().count())),
            );
            text
        }
        Err(err) => {
            let dur = asr_t0.elapsed().as_millis() as u64;
            let detail = err.to_string();
            let is_silent = err.code == "AUDIO_SILENT";
            if is_silent {
                debug!(%err, "skipping ASR for silent utterance");
                trace.push_stage(
                    "ASR",
                    asr_start_offset,
                    dur,
                    StageStatus::Skipped,
                    Some(detail),
                );
            } else {
                warn!(%err, "ASR inference failed");
                trace.set_verdict("ERROR", Some(detail.clone()));
                trace.push_stage(
                    "ASR",
                    asr_start_offset,
                    dur,
                    StageStatus::Error,
                    Some(detail),
                );
            }
            state.traces.record(trace.finish());
            let mut ctx = Map::new();
            ctx.insert("error_code".to_string(), json!(err.code));
            if !is_silent {
                ctx.insert("error".to_string(), json!(err.message));
            }
            let mut data = Map::new();
            data.insert("text".to_string(), json!(""));
            data.insert("context".to_string(), Value::Object(ctx));
            return WyomingEvent::with_data("transcript", data);
        }
    };

    // 3. Household role authorization gate for restricted commands.
    let mut ctx = Map::new();
    let mut final_text = transcript.clone();
    if let Some(matched) = speaker_match {
        let decision = evaluate_policy(&matched, &transcript, &state.config.restricted_keywords);
        ctx.insert("speaker".to_string(), json!(matched.speaker_name));
        ctx.insert(
            "speaker_role".to_string(),
            json!(matched.role.to_string().to_ascii_lowercase()),
        );
        ctx.insert(
            "speaker_score".to_string(),
            json!((matched.score * 1000.0).round() / 1000.0),
        );
        ctx.insert("authorized".to_string(), json!(decision.allowed));

        if !decision.allowed {
            // Suppress transcript text so Home Assistant will not trigger the restricted intent.
            final_text.clear();
            ctx.insert("blocked_transcript".to_string(), json!(transcript));
            if let Some(reason) = &decision.reason {
                ctx.insert("blocked_reason".to_string(), json!(reason));
            }
            if let Some(refusal) = &decision.refusal_text {
                ctx.insert("refusal_text".to_string(), json!(refusal));
            }
            trace.set_verdict("SPEAKER_DENIED", decision.reason);
        }
    }

    state.traces.record(trace.finish());

    let mut data = Map::new();
    data.insert("text".to_string(), json!(final_text));
    if !ctx.is_empty() {
        data.insert("context".to_string(), Value::Object(ctx));
    }
    WyomingEvent::with_data("transcript", data)
}

async fn handle_synthesize<W>(
    state: &Arc<WyomingState>,
    writer: &mut W,
    text: String,
    voice_name: Option<String>,
    emit_stopped: bool,
) -> io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    let mut trace = TraceBuilder::start("wyoming", None);
    trace.set_transcript(&text);
    let tts_start_offset = trace.elapsed_ms();
    let t0 = Instant::now();

    let (chunk_tx, mut chunk_rx) = mpsc::unbounded_channel();
    let onnx = Arc::clone(&state.onnx);
    let synth_text = text.clone();
    let synth_voice = voice_name.clone();
    let synth_task = tokio::spawn(async move {
        onnx.synthesize_streaming(synth_text, synth_voice, None, chunk_tx)
            .await
    });

    let mut started = false;
    let mut first_chunk_ms: Option<u64> = None;

    while let Some(chunk) = chunk_rx.recv().await {
        let sample_rate = chunk.sample_rate;
        let frame_bytes = ((sample_rate as usize) * usize::from(PCM16_WIDTH_BYTES) / 10).max(640);
        if !started {
            first_chunk_ms = Some(t0.elapsed().as_millis() as u64);
            let mut start_data = Map::new();
            start_data.insert("rate".to_string(), json!(sample_rate));
            start_data.insert("width".to_string(), json!(PCM16_WIDTH_BYTES));
            start_data.insert("channels".to_string(), json!(MONO_CHANNELS));
            write_event(writer, &WyomingEvent::with_data("audio-start", start_data)).await?;
            started = true;

            if state.config.chime_enabled {
                match load_chime_pcm16(
                    state.config.chime_response_wav.as_deref(),
                    ChimeKind::Response,
                    sample_rate,
                    state.config.tts_normalize_mode,
                    state.config.tts_target_dbfs,
                    state.config.tts_gain_db,
                ) {
                    Ok(chime_pcm) => {
                        write_pcm_chunks(writer, sample_rate, &chime_pcm, frame_bytes).await?;
                    }
                    Err(err) => {
                        warn!(%err, "skipping response chime due to load error");
                    }
                }
            }
        }
        let leveled = normalize_pcm16_le(
            &chunk.pcm16_le,
            state.config.tts_normalize_mode,
            state.config.tts_target_dbfs,
            state.config.tts_gain_db,
            18.0,
        );
        // Stream ~100ms PCM frames so Home Assistant satellites begin playback immediately.
        write_pcm_chunks(writer, sample_rate, &leveled, frame_bytes).await?;
    }

    let synth_result = synth_task
        .await
        .map_err(|e| io::Error::other(e.to_string()))?;
    let total_tts_ms = t0.elapsed().as_millis() as u64;

    match synth_result {
        Ok((sr, samples)) => {
            if !started {
                let mut start_data = Map::new();
                start_data.insert("rate".to_string(), json!(sr));
                start_data.insert("width".to_string(), json!(PCM16_WIDTH_BYTES));
                start_data.insert("channels".to_string(), json!(MONO_CHANNELS));
                write_event(writer, &WyomingEvent::with_data("audio-start", start_data)).await?;
            }
            write_event(writer, &WyomingEvent::new("audio-stop")).await?;
            if emit_stopped {
                write_event(writer, &WyomingEvent::new("synthesize-stopped")).await?;
            }
            trace.push_stage(
                "TTS",
                tts_start_offset,
                total_tts_ms,
                StageStatus::Ok,
                Some(format!(
                    "Kokoro {}Hz TTFB={}ms norm={}{} ({} samples)",
                    sr,
                    first_chunk_ms.unwrap_or(total_tts_ms),
                    state.config.tts_normalize_mode,
                    if state.config.tts_gain_db.abs() > 0.01 {
                        format!(" {:+.1}dB", state.config.tts_gain_db)
                    } else {
                        String::new()
                    },
                    samples
                )),
            );
        }
        Err(err) => {
            warn!(%err, "Kokoro TTS synthesis failed");
            if started {
                write_event(writer, &WyomingEvent::new("audio-stop")).await?;
            } else {
                let mut err_data = Map::new();
                err_data.insert("text".to_string(), json!(err.message));
                err_data.insert("code".to_string(), json!(err.code));
                write_event(writer, &WyomingEvent::with_data("error", err_data)).await?;
            }
            let detail = err.to_string();
            trace.set_verdict("ERROR", Some(detail.clone()));
            trace.push_stage(
                "TTS",
                tts_start_offset,
                total_tts_ms,
                StageStatus::Error,
                Some(detail),
            );
        }
    }

    state.traces.record(trace.finish());
    Ok(())
}

async fn write_pcm_chunks<W>(
    writer: &mut W,
    sample_rate: u32,
    pcm16_le: &[u8],
    frame_bytes: usize,
) -> io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    for slice in pcm16_le.chunks(frame_bytes) {
        let mut chunk_data = Map::new();
        chunk_data.insert("rate".to_string(), json!(sample_rate));
        chunk_data.insert("width".to_string(), json!(PCM16_WIDTH_BYTES));
        chunk_data.insert("channels".to_string(), json!(MONO_CHANNELS));
        write_event(
            writer,
            &WyomingEvent::with_payload("audio-chunk", chunk_data, slice.to_vec()),
        )
        .await?;
    }
    Ok(())
}

fn extract_voice_name(data: &Map<String, Value>) -> Option<String> {
    let voice = data.get("voice")?.as_object()?;
    voice
        .get("name")
        .or_else(|| voice.get("speaker"))
        .and_then(Value::as_str)
        .map(str::to_string)
}

/// Builds the Wyoming `info` event declaring `wyoming-one` ASR and Kokoro-82M TTS capabilities.
pub fn build_info_event(_config: &Config) -> WyomingEvent {
    let attribution = json!({
        "name": "wyoming-one",
        "url": "https://github.com/joey-zhou/wyoming-one"
    });

    let voices: Vec<Value> = KOKORO_VOICES
        .iter()
        .map(|v| {
            json!({
                "name": v.id,
                "description": v.description,
                "attribution": attribution,
                "installed": true,
                "version": VERSION,
                "languages": [v.language],
                "speakers": []
            })
        })
        .collect();

    let mut data = Map::new();
    data.insert("version".to_string(), json!("1.5.3"));
    data.insert(
        "asr".to_string(),
        json!([
            {
                "name": "wyoming-one",
                "description": "Single-binary pure-CPU ONNX ASR with household speaker gate",
                "attribution": attribution,
                "installed": true,
                "version": VERSION,
                "models": [
                    {
                        "name": "wyoming-one-asr",
                        "description": "Clean-Room CPU ONNX bilingual ASR (ZH + EN)",
                        "attribution": attribution,
                        "installed": true,
                        "version": VERSION,
                        "languages": ["en", "zh"]
                    }
                ]
            }
        ]),
    );
    data.insert(
        "tts".to_string(),
        json!([
            {
                "name": "wyoming-one",
                "description": "Kokoro-82M pure-CPU neural TTS (Apache-2.0)",
                "attribution": attribution,
                "installed": true,
                "version": VERSION,
                "supports_synthesize_streaming": true,
                "voices": voices
            }
        ]),
    );
    data.insert("handle".to_string(), json!([]));
    data.insert("intent".to_string(), json!([]));
    data.insert("wake".to_string(), json!([]));
    data.insert("mic".to_string(), json!([]));
    data.insert("snd".to_string(), json!([]));
    data.insert("satellite".to_string(), json!(null));

    WyomingEvent::with_data("info", data)
}

#[cfg(test)]
mod tests {
    use tokio::io::BufReader;
    use tokio::net::{TcpListener, TcpStream};

    use super::*;

    #[tokio::test]
    async fn wyoming_tcp_server_responds_to_describe_and_ping() {
        let cfg = Config::default();
        let dir =
            std::env::temp_dir().join(format!("wyoming-one-wyo-{}", crate::speaker::now_unix_ms()));
        let state = Arc::new(WyomingState {
            onnx: OnnxPool::new(cfg.clone()),
            speakers: Arc::new(
                SpeakerStore::load_or_empty(dir.join("speakers.json")).expect("store"),
            ),
            traces: Arc::new(TraceHub::default()),
            config: cfg,
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let server = tokio::spawn(serve(state, listener));

        let stream = TcpStream::connect(addr).await.expect("connect");
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);

        write_event(&mut w, &WyomingEvent::new("describe"))
            .await
            .expect("send describe");
        let info = read_event(&mut reader)
            .await
            .expect("read info")
            .expect("some info");
        assert_eq!(info.event_type, "info");
        assert!(info.data.get("asr").and_then(Value::as_array).is_some());
        assert!(info.data.get("tts").and_then(Value::as_array).is_some());

        // Single malformed sample-rate turn must return a structured error code without dropping TCP.
        let mut bad_start = Map::new();
        bad_start.insert("rate".to_string(), json!(0));
        write_event(&mut w, &WyomingEvent::with_data("audio-start", bad_start))
            .await
            .expect("send bad audio-start");
        write_event(&mut w, &WyomingEvent::new("audio-stop"))
            .await
            .expect("send audio-stop");
        let err_tx = read_event(&mut reader)
            .await
            .expect("read transcript")
            .expect("some transcript");
        assert_eq!(err_tx.event_type, "transcript");
        assert_eq!(
            err_tx
                .data
                .get("context")
                .and_then(|c| c.get("error_code"))
                .and_then(Value::as_str),
            Some("SAMPLE_RATE_INVALID")
        );

        write_event(&mut w, &WyomingEvent::new("ping"))
            .await
            .expect("send ping");
        let pong = read_event(&mut reader)
            .await
            .expect("read pong")
            .expect("some pong");
        assert_eq!(pong.event_type, "pong");

        server.abort();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
