use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::audio::{
    ms_to_pcm16_16k_bytes, pcm16_16k_bytes_to_ms, pcm16_le_bytes_to_f32, rms_energy,
};
use crate::config::WakeWordSpec;
use crate::turn::TurnPrediction;

/// 32ms window at 16 kHz = 512 samples (matches Silero VAD native window size).
pub const VAD_WINDOW_SAMPLES: usize = 512;
pub const VAD_WINDOW_MS: u64 = 32;

/// Inbound text control message from Home Assistant on `/run`.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type")]
pub enum InboundMessage {
    #[serde(rename = "run-start")]
    RunStart(RunStart),
    #[serde(rename = "audio-end")]
    AudioEnd,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RunStart {
    #[serde(default)]
    pub satellite_id: Option<String>,
    #[serde(default)]
    pub wake_word_phrase: Option<String>,
    #[serde(default)]
    pub wake_word_audio_ms: u64,
    #[serde(default)]
    pub silence_seconds: Option<f32>,
    /// Optional per-run override (seconds) before emitting `stt-vad-waiting` when no speech starts.
    #[serde(default)]
    pub pause_seconds: Option<f32>,
}

/// Outbound Home Assistant pipeline events emitted over `/run`.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(tag = "type")]
pub enum OutboundEvent {
    #[serde(rename = "wake-word-end")]
    WakeWordEnd {
        wake_word_output: WakeWordAcceptedOutput,
    },
    #[serde(rename = "wake-word-rejected")]
    WakeWordRejected {
        wake_word_output: WakeWordRejectedOutput,
    },
    #[serde(rename = "stt-vad-waiting")]
    SttVadWaiting { timestamp: u64 },
    #[serde(rename = "stt-vad-start")]
    SttVadStart { timestamp: u64 },
    #[serde(rename = "stt-vad-end")]
    SttVadEnd { timestamp: u64 },
    #[serde(rename = "error")]
    Error { code: String, message: String },
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct WakeWordAcceptedOutput {
    pub wake_word_phrase: String,
    pub wake_word_audio_ms: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct WakeWordRejectedOutput {
    pub wake_word_phrase: String,
    pub reason: String,
}

/// Bounded audio buffer decoupling WebSocket socket draining from acoustic analysis.
#[derive(Debug)]
pub struct RollingAudioBuffer {
    bytes: Vec<u8>,
    max_bytes: usize,
    total_received_bytes: usize,
    closed: bool,
    hit_cap: bool,
}

impl RollingAudioBuffer {
    pub fn new(max_run_ms: u64) -> Self {
        let max_bytes = ms_to_pcm16_16k_bytes(max_run_ms.max(1_000));
        Self {
            bytes: Vec::with_capacity(max_bytes.min(256 * 1024)),
            max_bytes,
            total_received_bytes: 0,
            closed: false,
            hit_cap: false,
        }
    }

    /// Appends PCM bytes up to `max_bytes`, silently dropping overflow per HA Voice Support spec.
    pub fn push(&mut self, chunk: &[u8]) {
        self.total_received_bytes = self.total_received_bytes.saturating_add(chunk.len());
        let remaining = self.max_bytes.saturating_sub(self.bytes.len());
        if remaining == 0 {
            self.hit_cap = true;
            return;
        }
        let take = chunk.len().min(remaining);
        self.bytes.extend_from_slice(&chunk[..take]);
        if self.bytes.len() >= self.max_bytes {
            self.hit_cap = true;
        }
    }

    pub fn mark_closed(&mut self) {
        self.closed = true;
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn hit_cap(&self) -> bool {
        self.hit_cap
    }

    pub fn buffered_ms(&self) -> u64 {
        pcm16_16k_bytes_to_ms(self.bytes.len())
    }

    pub fn slice_bytes(&self, start: usize, end: usize) -> &[u8] {
        let s = start.min(self.bytes.len());
        let e = end.min(self.bytes.len()).max(s);
        &self.bytes[s..e]
    }

    pub fn all_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Matches a satellite phrase against offered wake words per `OHF-Voice/app-voice-support` rules:
/// whole words in exact order, case- and separator-insensitive, longest word count wins.
pub fn match_wake_word_phrase<'a>(
    phrase: &str,
    offered: &'a [WakeWordSpec],
) -> Option<&'a WakeWordSpec> {
    let haystack = tokenize_words(phrase);
    if haystack.is_empty() {
        return None;
    }
    let mut best: Option<(&WakeWordSpec, usize)> = None;
    for spec in offered {
        let needle = tokenize_words(&spec.phrase);
        if needle.is_empty() || needle.len() > haystack.len() {
            continue;
        }
        let matched = haystack
            .windows(needle.len())
            .any(|win| win == needle.as_slice());
        if matched && best.map(|(_, len)| needle.len() > len).unwrap_or(true) {
            best = Some((spec, needle.len()));
        }
    }
    best.map(|(spec, _)| spec)
}

fn tokenize_words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.to_ascii_lowercase())
        .collect()
}

/// Measures signal-to-noise ratio in dB for wake-word acoustic second-opinion & satellite arbitration.
pub fn estimate_wake_snr_db(samples: &[f32]) -> (f32, f32) {
    if samples.len() < VAD_WINDOW_SAMPLES {
        return (0.0, rms_energy(samples));
    }
    let mut energies: Vec<f32> = samples
        .chunks_exact(VAD_WINDOW_SAMPLES)
        .map(rms_energy)
        .collect();
    let peak = energies.iter().copied().fold(0.0_f32, f32::max);
    energies.sort_by(|a, b| a.total_cmp(b));
    let floor_idx = (energies.len() / 5).min(energies.len().saturating_sub(1));
    let noise_floor = energies[floor_idx].max(1e-4);
    let active_idx = ((energies.len() * 85) / 100).min(energies.len().saturating_sub(1));
    let signal = energies[active_idx].max(noise_floor);
    let snr_db = 20.0 * (signal / noise_floor).log10();
    (snr_db, peak)
}

/// Groups simultaneous runs from multiple satellites hearing the same wake word within 1 second.
/// The satellite with the highest wake SNR answers; weaker satellites are rejected with `answered_elsewhere`.
pub struct SatelliteArbiter {
    window: Duration,
    groups: Mutex<HashMap<String, ArbiterGroup>>,
}

struct ArbiterGroup {
    started_at: Instant,
    winner_satellite: Option<String>,
    winner_snr_db: f32,
    refused_by_strongest: bool,
}

impl Default for SatelliteArbiter {
    fn default() -> Self {
        Self {
            window: Duration::from_secs(1),
            groups: Mutex::new(HashMap::new()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArbitrationVerdict {
    Proceed,
    AnsweredElsewhere,
    RefusedElsewhere,
}

impl SatelliteArbiter {
    pub fn evaluate(
        &self,
        wake_id: &str,
        satellite_id: Option<&str>,
        snr_db: f32,
        locally_accepted: bool,
    ) -> ArbitrationVerdict {
        let sat = satellite_id.unwrap_or("anonymous").to_string();
        let now = Instant::now();
        let mut groups = self.groups.lock().expect("arbiter lock poisoned");
        groups.retain(|_, g| now.duration_since(g.started_at) <= self.window);

        if let Some(group) = groups.get_mut(wake_id) {
            if group.winner_satellite.as_deref() == Some(sat.as_str()) {
                return ArbitrationVerdict::Proceed;
            }
            if group.refused_by_strongest && (group.winner_snr_db - snr_db) >= 6.0 {
                return ArbitrationVerdict::RefusedElsewhere;
            }
            if group.winner_satellite.is_some() && snr_db <= group.winner_snr_db {
                return ArbitrationVerdict::AnsweredElsewhere;
            }
            if locally_accepted {
                group.winner_satellite = Some(sat);
                group.winner_snr_db = snr_db;
                group.refused_by_strongest = false;
            }
            return ArbitrationVerdict::Proceed;
        }

        groups.insert(
            wake_id.to_string(),
            ArbiterGroup {
                started_at: now,
                winner_satellite: locally_accepted.then_some(sat),
                winner_snr_db: snr_db,
                refused_by_strongest: !locally_accepted,
            },
        );
        ArbitrationVerdict::Proceed
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunPhase {
    VerifyWake,
    Endpointing,
    Finished,
}

/// Deterministic state machine driving Home Assistant 2026.12 Voice Support `/run` rolling-buffer
/// wake verification and speech start/end boundary detection.
pub struct VoiceSupportMachine {
    pub phase: RunPhase,
    pub matched_wake_id: Option<String>,
    pub original_phrase: Option<String>,
    pub wake_word_audio_ms: u64,
    pub silence_ms: Option<u64>,
    pub max_run_ms: u64,
    pub vad_cursor_bytes: usize,
    pub command_start_bytes: usize,
    pub speech_started: bool,
    pub speech_frames: u32,
    pub silence_accum_ms: u64,
    pub turn_checked_this_pause: bool,
    pub turn_hold_grace_ms: u64,
    /// Post-wake wait budget (ms) before emitting `stt-vad-waiting` (0 disables; default 1500 ms).
    pub pause_grace_ms: u64,
    pub waiting_emitted: bool,
    pub noise_floor_rms: f32,
}

/// Output of one endpointing step including any semantic turn predictions executed on pause boundaries.
#[derive(Debug, Default)]
pub struct EndpointStepOutput {
    pub events: Vec<OutboundEvent>,
    pub turn_predictions: Vec<TurnPrediction>,
}

impl VoiceSupportMachine {
    pub fn new(start: &RunStart, offered_wake_words: &[WakeWordSpec], max_run_ms: u64) -> Self {
        let matched = start
            .wake_word_phrase
            .as_deref()
            .filter(|_| start.wake_word_audio_ms > 0)
            .and_then(|phrase| match_wake_word_phrase(phrase, offered_wake_words));

        let (phase, matched_wake_id, original_phrase) = match matched {
            Some(spec) => (
                RunPhase::VerifyWake,
                Some(spec.id.clone()),
                start.wake_word_phrase.clone(),
            ),
            None => (RunPhase::Endpointing, None, None),
        };

        let silence_ms = start
            .silence_seconds
            .map(|s| (s.clamp(0.15, 10.0) * 1000.0).round() as u64);

        let pause_grace_ms = start
            .pause_seconds
            .map(|s| (s.clamp(0.0, 5.0) * 1000.0).round() as u64)
            .unwrap_or(0);

        Self {
            phase,
            matched_wake_id,
            original_phrase,
            wake_word_audio_ms: start.wake_word_audio_ms,
            silence_ms,
            max_run_ms,
            vad_cursor_bytes: ms_to_pcm16_16k_bytes(start.wake_word_audio_ms),
            command_start_bytes: ms_to_pcm16_16k_bytes(start.wake_word_audio_ms),
            speech_started: false,
            speech_frames: 0,
            silence_accum_ms: 0,
            turn_checked_this_pause: false,
            turn_hold_grace_ms: 0,
            pause_grace_ms,
            waiting_emitted: false,
            noise_floor_rms: 0.008,
        }
    }

    /// Sets the default post-wake no-speech wait window (ms) when `run-start.pause_seconds` is omitted.
    pub fn with_default_pause_grace(mut self, default_ms: u64, explicit_override: bool) -> Self {
        if !explicit_override && self.matched_wake_id.is_some() {
            self.pause_grace_ms = default_ms.min(5_000);
        }
        self
    }

    /// Evaluates wake-word verification once enough audio is buffered (or stream closed).
    /// Returns `(Some(event), snr_db)` when a verdict is ready; `None` means wait for more audio.
    pub fn step_wake_verify(
        &mut self,
        buf: &RollingAudioBuffer,
        arbiter: &SatelliteArbiter,
        satellite_id: Option<&str>,
    ) -> Option<(OutboundEvent, f32)> {
        if self.phase != RunPhase::VerifyWake {
            return None;
        }
        if buf.buffered_ms() < self.wake_word_audio_ms && !buf.is_closed() && !buf.hit_cap() {
            return None;
        }

        let wake_end_bytes = ms_to_pcm16_16k_bytes(self.wake_word_audio_ms);
        let wake_pcm = buf.slice_bytes(0, wake_end_bytes);
        let samples = pcm16_le_bytes_to_f32(wake_pcm);
        let (snr_db, peak_rms) = estimate_wake_snr_db(&samples);

        // Reject near-silent or flat-noise accidental triggers; accept genuine speech bursts.
        let locally_accepted = peak_rms >= 0.015 && snr_db >= 2.5;
        let wake_id = self.matched_wake_id.as_deref().unwrap_or("unknown");
        let phrase = self
            .original_phrase
            .clone()
            .unwrap_or_else(|| wake_id.to_string());

        let arbitration = arbiter.evaluate(wake_id, satellite_id, snr_db, locally_accepted);
        match arbitration {
            ArbitrationVerdict::AnsweredElsewhere => {
                self.phase = RunPhase::Finished;
                return Some((
                    OutboundEvent::WakeWordRejected {
                        wake_word_output: WakeWordRejectedOutput {
                            wake_word_phrase: phrase,
                            reason: "answered_elsewhere".to_string(),
                        },
                    },
                    snr_db,
                ));
            }
            ArbitrationVerdict::RefusedElsewhere => {
                self.phase = RunPhase::Finished;
                return Some((
                    OutboundEvent::WakeWordRejected {
                        wake_word_output: WakeWordRejectedOutput {
                            wake_word_phrase: phrase,
                            reason: "refused_elsewhere".to_string(),
                        },
                    },
                    snr_db,
                ));
            }
            ArbitrationVerdict::Proceed => {}
        }

        if !locally_accepted {
            self.phase = RunPhase::Finished;
            let reason = if peak_rms < 0.015 {
                "no_speech"
            } else {
                "low_snr"
            };
            return Some((
                OutboundEvent::WakeWordRejected {
                    wake_word_output: WakeWordRejectedOutput {
                        wake_word_phrase: phrase,
                        reason: reason.to_string(),
                    },
                },
                snr_db,
            ));
        }

        // Calibrate baseline noise floor for subsequent command endpointing.
        self.noise_floor_rms = (peak_rms * 0.15).clamp(0.005, 0.04);
        let refined_ms = buf.buffered_ms().min(self.wake_word_audio_ms);
        self.vad_cursor_bytes = ms_to_pcm16_16k_bytes(refined_ms);
        self.phase = RunPhase::Endpointing;

        Some((
            OutboundEvent::WakeWordEnd {
                wake_word_output: WakeWordAcceptedOutput {
                    wake_word_phrase: phrase,
                    wake_word_audio_ms: refined_ms,
                },
            },
            snr_db,
        ))
    }

    /// Consumes newly arrived 32ms frames from `buf` and emits `stt-vad-start` / `stt-vad-end`.
    /// `speech_classifier` allows plugging in Silero VAD or the built-in adaptive RMS detector.
    pub fn step_endpointing<F>(
        &mut self,
        buf: &RollingAudioBuffer,
        speech_classifier: F,
    ) -> Vec<OutboundEvent>
    where
        F: FnMut(&[f32], f32) -> bool,
    {
        self.step_endpointing_with_turn(buf, 0, speech_classifier, |_| None)
            .events
    }

    /// Endpointing step with optional semantic end-of-turn gating.
    /// When VAD trailing silence hits `silence_seconds`, `turn_checker` evaluates whether the speaker
    /// paused mid-sentence; if incomplete, `stt-vad-end` is held up to `turn_grace_ms` so continued
    /// speech is captured seamlessly instead of truncated.
    pub fn step_endpointing_with_turn<F, T>(
        &mut self,
        buf: &RollingAudioBuffer,
        turn_grace_ms: u64,
        mut speech_classifier: F,
        mut turn_checker: T,
    ) -> EndpointStepOutput
    where
        F: FnMut(&[f32], f32) -> bool,
        T: FnMut(&[f32]) -> Option<TurnPrediction>,
    {
        let mut out = EndpointStepOutput::default();
        if self.phase != RunPhase::Endpointing {
            return out;
        }
        let Some(silence_limit_ms) = self.silence_ms else {
            if buf.is_closed() || buf.hit_cap() {
                self.phase = RunPhase::Finished;
            }
            return out;
        };

        let window_bytes = VAD_WINDOW_SAMPLES * 2;
        let available = buf.all_bytes().len();

        while self.vad_cursor_bytes + window_bytes <= available {
            let slice =
                buf.slice_bytes(self.vad_cursor_bytes, self.vad_cursor_bytes + window_bytes);
            let samples = pcm16_le_bytes_to_f32(slice);
            let is_speech = speech_classifier(&samples, self.noise_floor_rms);
            self.vad_cursor_bytes += window_bytes;
            let current_ms = pcm16_16k_bytes_to_ms(self.vad_cursor_bytes);

            if is_speech {
                self.silence_accum_ms = 0;
                self.turn_checked_this_pause = false;
                self.turn_hold_grace_ms = 0;
                self.speech_frames = self.speech_frames.saturating_add(1);
                // Require 3 consecutive voiced windows (96ms) to suppress single-click transients.
                if !self.speech_started && self.speech_frames >= 3 {
                    self.speech_started = true;
                    let start_ts = current_ms.saturating_sub(VAD_WINDOW_MS * 3);
                    self.command_start_bytes = ms_to_pcm16_16k_bytes(start_ts);
                    out.events.push(OutboundEvent::SttVadStart {
                        timestamp: start_ts,
                    });
                }
            } else if !self.speech_started {
                let frame_rms = rms_energy(&samples);
                self.noise_floor_rms = self.noise_floor_rms * 0.9 + frame_rms * 0.1;
                self.speech_frames = 0;
                // Wait `pause_grace_ms` (default 1.5s, aligned with app-voice-support PR #51)
                // before emitting `stt-vad-waiting` so commands spoken right after wake aren't cut off.
                if self.pause_grace_ms > 0
                    && !self.waiting_emitted
                    && current_ms.saturating_sub(self.wake_word_audio_ms) >= self.pause_grace_ms
                {
                    self.waiting_emitted = true;
                    out.events.push(OutboundEvent::SttVadWaiting {
                        timestamp: current_ms,
                    });
                }
            } else {
                self.silence_accum_ms = self.silence_accum_ms.saturating_add(VAD_WINDOW_MS);
                if self.silence_accum_ms >= silence_limit_ms && !self.turn_checked_this_pause {
                    self.turn_checked_this_pause = true;
                    let cmd_pcm = buf.slice_bytes(self.command_start_bytes, self.vad_cursor_bytes);
                    let cmd_samples = pcm16_le_bytes_to_f32(cmd_pcm);
                    if let Some(pred) = turn_checker(&cmd_samples) {
                        let hold = !pred.is_complete && turn_grace_ms > 0;
                        out.turn_predictions.push(pred);
                        if hold {
                            self.turn_hold_grace_ms = turn_grace_ms;
                            continue;
                        }
                    }
                    self.phase = RunPhase::Finished;
                    out.events.push(OutboundEvent::SttVadEnd {
                        timestamp: current_ms,
                    });
                    return out;
                }

                let effective_limit = silence_limit_ms.saturating_add(self.turn_hold_grace_ms);
                if self.turn_checked_this_pause && self.silence_accum_ms >= effective_limit {
                    self.phase = RunPhase::Finished;
                    out.events.push(OutboundEvent::SttVadEnd {
                        timestamp: current_ms,
                    });
                    return out;
                }
            }
        }

        // Per HA Voice Support spec, hitting `max_run_ms` or `audio-end` terminates cleanly with `stt-vad-end`.
        if buf.hit_cap() || buf.is_closed() {
            let end_ms = buf.buffered_ms().min(self.max_run_ms);
            if self.speech_started {
                out.events
                    .push(OutboundEvent::SttVadEnd { timestamp: end_ms });
            } else if buf.hit_cap() {
                out.events.push(OutboundEvent::SttVadStart {
                    timestamp: self.wake_word_audio_ms.min(end_ms),
                });
                out.events
                    .push(OutboundEvent::SttVadEnd { timestamp: end_ms });
            }
            self.phase = RunPhase::Finished;
        }

        out
    }
}

/// Default adaptive energy classifier used when Silero VAD ONNX is unavailable or in unit tests.
pub fn adaptive_rms_is_speech(frame: &[f32], noise_floor_rms: f32) -> bool {
    let energy = rms_energy(frame);
    let threshold = (noise_floor_rms * 2.4).clamp(0.018, 0.15);
    energy >= threshold
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::f32_to_pcm16_le_bytes;

    fn tone_pcm(ms: u64, amp: f32) -> Vec<u8> {
        let count = (ms as usize) * 16;
        let samples: Vec<f32> = (0..count).map(|i| (i as f32 * 0.12).sin() * amp).collect();
        f32_to_pcm16_le_bytes(&samples)
    }

    fn silence_pcm(ms: u64) -> Vec<u8> {
        vec![0u8; ms_to_pcm16_16k_bytes(ms)]
    }

    #[test]
    fn wake_phrase_matching_enforces_whole_word_order_and_longest_match() {
        let offered = vec![
            WakeWordSpec {
                id: "okay_nabu".to_string(),
                phrase: "okay nabu".to_string(),
            },
            WakeWordSpec {
                id: "okay_nabu_pro".to_string(),
                phrase: "okay nabu pro".to_string(),
            },
        ];

        assert_eq!(
            match_wake_word_phrase("Internal - MWW - Okay Nabu 2", &offered).map(|s| s.id.as_str()),
            Some("okay_nabu")
        );
        assert_eq!(
            match_wake_word_phrase("okay nabu pro!", &offered).map(|s| s.id.as_str()),
            Some("okay_nabu_pro")
        );
        assert!(match_wake_word_phrase("okaynabu", &offered).is_none());
        assert!(match_wake_word_phrase("nokay nabu", &offered).is_none());
    }

    #[test]
    fn rolling_buffer_verifies_wake_word_endpoints_speech_and_rejects_silent_false_wakes() {
        let offered = vec![WakeWordSpec {
            id: "okay_nabu".to_string(),
            phrase: "okay nabu".to_string(),
        }];
        let arbiter = SatelliteArbiter::default();

        // 1. Valid wake word (background + voiced wake burst) followed by command + 500ms silence.
        let start = RunStart {
            satellite_id: Some("assist_satellite.kitchen".to_string()),
            wake_word_phrase: Some("Internal - Okay Nabu".to_string()),
            wake_word_audio_ms: 600,
            silence_seconds: Some(0.4),
            pause_seconds: None,
        };
        let mut machine = VoiceSupportMachine::new(&start, &offered, 30_000);
        let mut buf = RollingAudioBuffer::new(30_000);

        // 200ms quiet floor + 400ms voiced wake word -> SNR >> 2.5 dB.
        buf.push(&tone_pcm(200, 0.002));
        buf.push(&tone_pcm(400, 0.35));

        let (wake_evt, _) = machine
            .step_wake_verify(&buf, &arbiter, start.satellite_id.as_deref())
            .expect("wake verdict ready");
        assert_eq!(
            wake_evt,
            OutboundEvent::WakeWordEnd {
                wake_word_output: WakeWordAcceptedOutput {
                    wake_word_phrase: "Internal - Okay Nabu".to_string(),
                    wake_word_audio_ms: 600,
                }
            }
        );

        // Stream 100ms pause + 300ms command + 500ms trailing silence -> emits vad-start then vad-end.
        buf.push(&silence_pcm(100));
        buf.push(&tone_pcm(300, 0.30));
        buf.push(&silence_pcm(500));

        let vad_events = machine.step_endpointing(&buf, adaptive_rms_is_speech);
        assert_eq!(vad_events.len(), 2);
        assert!(matches!(vad_events[0], OutboundEvent::SttVadStart { .. }));
        assert!(matches!(vad_events[1], OutboundEvent::SttVadEnd { .. }));
        assert_eq!(machine.phase, RunPhase::Finished);

        // 2. Second weaker satellite hearing same wake word within 1s is rejected as `answered_elsewhere`.
        let mut weak_machine = VoiceSupportMachine::new(&start, &offered, 30_000);
        let mut weak_buf = RollingAudioBuffer::new(30_000);
        weak_buf.push(&tone_pcm(200, 0.01));
        weak_buf.push(&tone_pcm(400, 0.06));
        let (weak_evt, _) = weak_machine
            .step_wake_verify(&weak_buf, &arbiter, Some("assist_satellite.hallway"))
            .expect("arbiter rejection");
        assert_eq!(
            weak_evt,
            OutboundEvent::WakeWordRejected {
                wake_word_output: WakeWordRejectedOutput {
                    wake_word_phrase: "Internal - Okay Nabu".to_string(),
                    reason: "answered_elsewhere".to_string(),
                }
            }
        );

        // Verify `1.5s` post-wake no-speech grace (aligned with OHF-Voice/app-voice-support PR #51):
        // speech starting at 0.8s suppresses `stt-vad-waiting`, while >=1.5s silence emits it once.
        assert_eq!(crate::config::Config::default().no_speech_grace_ms, 1_500);
        let wake_start = RunStart {
            satellite_id: Some("assist_satellite.desk".to_string()),
            wake_word_phrase: Some("okay nabu".to_string()),
            wake_word_audio_ms: 600,
            silence_seconds: Some(0.4),
            pause_seconds: None,
        };
        let mut early_cmd = VoiceSupportMachine::new(&wake_start, &offered, 30_000)
            .with_default_pause_grace(1_500, false);
        let mut early_buf = RollingAudioBuffer::new(30_000);
        early_buf.push(&tone_pcm(200, 0.002));
        early_buf.push(&tone_pcm(400, 0.35));
        let fresh_arb = SatelliteArbiter::default();
        assert!(early_cmd
            .step_wake_verify(&early_buf, &fresh_arb, wake_start.satellite_id.as_deref())
            .is_some());
        early_buf.push(&silence_pcm(800));
        early_buf.push(&tone_pcm(300, 0.30));
        let early_events = early_cmd.step_endpointing(&early_buf, adaptive_rms_is_speech);
        assert!(early_events
            .iter()
            .all(|e| !matches!(e, OutboundEvent::SttVadWaiting { .. })));
        assert!(early_events
            .iter()
            .any(|e| matches!(e, OutboundEvent::SttVadStart { .. })));

        let mut silent_wait = VoiceSupportMachine::new(&wake_start, &offered, 30_000)
            .with_default_pause_grace(1_500, false);
        let mut wait_buf = RollingAudioBuffer::new(30_000);
        wait_buf.push(&tone_pcm(200, 0.002));
        wait_buf.push(&tone_pcm(400, 0.35));
        assert!(silent_wait
            .step_wake_verify(&wait_buf, &SatelliteArbiter::default(), Some("sat.wait"))
            .is_some());
        wait_buf.push(&silence_pcm(1_600));
        let wait_events = silent_wait.step_endpointing(&wait_buf, adaptive_rms_is_speech);
        assert_eq!(wait_events.len(), 1);
        assert!(matches!(
            wait_events[0],
            OutboundEvent::SttVadWaiting { timestamp } if timestamp >= 2_100
        ));

        // 3. Silent false wake is rejected cleanly without entering endpointing.
        let fresh_arbiter = SatelliteArbiter::default();
        let mut false_machine = VoiceSupportMachine::new(&start, &offered, 30_000);
        let mut silent_buf = RollingAudioBuffer::new(30_000);
        silent_buf.push(&silence_pcm(600));
        let (rej, _) = false_machine
            .step_wake_verify(&silent_buf, &fresh_arbiter, Some("assist_satellite.bed"))
            .expect("reject silent wake");
        assert!(matches!(rej, OutboundEvent::WakeWordRejected { .. }));
        assert_eq!(false_machine.phase, RunPhase::Finished);
    }

    #[test]
    fn semantic_turn_holds_mid_sentence_hesitation_pause_until_utterance_completes() {
        use crate::turn::TurnBackend;

        let start = RunStart {
            satellite_id: Some("assist_satellite.living_room".to_string()),
            wake_word_phrase: None,
            wake_word_audio_ms: 0,
            silence_seconds: Some(0.35),
            pause_seconds: None,
        };
        let mut machine = VoiceSupportMachine::new(&start, &[], 30_000);
        let mut buf = RollingAudioBuffer::new(30_000);

        // Part 1 ("把那个…") + 450ms hesitation pause + Part 2 ("客厅灯关一下") + 450ms final pause.
        buf.push(&tone_pcm(300, 0.30));
        buf.push(&silence_pcm(450));
        buf.push(&tone_pcm(600, 0.30));
        buf.push(&silence_pcm(450));

        let mut call_idx = 0usize;
        let out = machine.step_endpointing_with_turn(&buf, 900, adaptive_rms_is_speech, |_| {
            call_idx += 1;
            let is_complete = call_idx >= 2;
            Some(TurnPrediction {
                complete_prob: if is_complete { 0.91 } else { 0.24 },
                threshold: 0.55,
                is_complete,
                backend: TurnBackend::OnnxAudio,
                latency_ms: 4,
            })
        });

        // Must have queried semantic turn twice (HOLD on first pause, END on final pause)
        // and emitted `stt-vad-end` AFTER Part 2 (> 1400ms), not after Part 1 (~650ms).
        assert_eq!(out.turn_predictions.len(), 2);
        assert!(!out.turn_predictions[0].is_complete);
        assert!(out.turn_predictions[1].is_complete);
        assert_eq!(out.events.len(), 2);
        match (&out.events[0], &out.events[1]) {
            (
                OutboundEvent::SttVadStart { timestamp: s },
                OutboundEvent::SttVadEnd { timestamp: e },
            ) => {
                assert!(*s <= 128);
                assert!(
                    *e >= 1400,
                    "expected end after Part 2 (>=1400ms), got {e}ms"
                );
            }
            other => panic!("unexpected events: {other:?}"),
        }
    }
}
