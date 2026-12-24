pub mod models;

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sherpa_onnx::{
    GenerationConfig, OfflineRecognizer, OfflineRecognizerConfig, OfflineTts, OfflineTtsConfig,
    OfflineTtsKokoroModelConfig, OfflineTtsModelConfig, OnlineRecognizer, OnlineRecognizerConfig,
    SileroVadModelConfig, SpeakerEmbeddingExtractor, SpeakerEmbeddingExtractorConfig,
    VadModelConfig, VoiceActivityDetector,
};
use tokio::sync::{mpsc, Semaphore};
use tracing::{info, warn};

use crate::audio::{f32_to_pcm16_le_bytes, TARGET_SAMPLE_RATE};
use crate::config::{AsrProfile, Config};
use crate::onnx::models::{
    resolve_asr_files_for_profile, resolve_kokoro_files, resolve_speaker_model, resolve_vad_model,
    AsrModelFiles,
};

/// Canonical Kokoro-82M multi-lang v1.0 voice metadata exposed to Wyoming `describe`.
#[derive(Debug, Clone, Copy)]
pub struct KokoroVoice {
    pub id: &'static str,
    pub description: &'static str,
    pub language: &'static str,
    pub sid: i32,
}

pub const KOKORO_VOICES: &[KokoroVoice] = &[
    KokoroVoice {
        id: "kokoro-en-heart",
        description: "Kokoro-82M US English Female (af_heart)",
        language: "en",
        sid: 3,
    },
    KokoroVoice {
        id: "kokoro-en-bella",
        description: "Kokoro-82M US English Female (af_bella)",
        language: "en",
        sid: 2,
    },
    KokoroVoice {
        id: "kokoro-en-adam",
        description: "Kokoro-82M US English Male (am_adam)",
        language: "en",
        sid: 11,
    },
    KokoroVoice {
        id: "kokoro-zh-xiaobei",
        description: "Kokoro-82M Mandarin Female (zf_xiaobei)",
        language: "zh",
        sid: 45,
    },
    KokoroVoice {
        id: "kokoro-zh-xiaoxiao",
        description: "Kokoro-82M Mandarin Female (zf_xiaoxiao)",
        language: "zh",
        sid: 47,
    },
    KokoroVoice {
        id: "kokoro-zh-yunjian",
        description: "Kokoro-82M Mandarin Male (zm_yunjian)",
        language: "zh",
        sid: 49,
    },
];

/// Resolves a Wyoming or OpenAI voice name + target text into a Kokoro speaker ID (`sid`).
pub fn resolve_kokoro_sid(voice_name: Option<&str>, text: &str, default_sid: i32) -> i32 {
    let has_cjk = text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    if let Some(name) = voice_name {
        let lower = name.trim().to_ascii_lowercase();
        if let Some(v) = KOKORO_VOICES.iter().find(|v| v.id == lower) {
            return v.sid;
        }
        if let Ok(parsed) = lower.parse::<i32>() {
            return parsed.clamp(0, 52);
        }
        if lower.starts_with("zh") || lower.contains("xiaobei") {
            return 45;
        }
        if lower.contains("xiaoxiao") {
            return 47;
        }
        if lower.contains("yunjian") {
            return 49;
        }
        if lower.contains("heart") {
            return 3;
        }
        if lower.contains("bella") {
            return 2;
        }
        if lower.contains("adam") {
            return 11;
        }
        // Map common OpenAI TTS voice presets while letting CJK text auto-select Mandarin voices.
        if !has_cjk {
            match lower.as_str() {
                "alloy" | "nova" | "shimmer" => return 3,
                "coral" | "sage" => return 2,
                "echo" | "onyx" | "fable" | "ash" => return 11,
                _ => {}
            }
        }
    }
    if has_cjk {
        45
    } else if default_sid > 0 {
        default_sid
    } else {
        3
    }
}

/// Output chunk emitted during streaming Kokoro-82M synthesis.
#[derive(Debug, Clone)]
pub struct TtsAudioChunk {
    pub sample_rate: u32,
    pub pcm16_le: Vec<u8>,
}

/// Unified ASR backend wrapping a single Sherpa-ONNX recognizer instance.
enum AsrSession {
    Offline {
        recognizer: OfflineRecognizer,
        language: String,
        supports_lang_hint: bool,
    },
    Online(OnlineRecognizer),
}

struct TimedSlot<T> {
    session: Option<T>,
    last_used: Instant,
}

impl<T> Default for TimedSlot<T> {
    fn default() -> Self {
        Self {
            session: None,
            last_used: Instant::now(),
        }
    }
}

/// Bounded CPU ONNX inference pool isolating heavy model execution from Tokio network I/O.
///
/// In default low-memory mode (`keep_warm = false`), ASR and Kokoro TTS share one mutually
/// exclusive heavy memory slot and auto-evict after `idle_unload_secs`, keeping container RSS <200MB.
pub struct OnnxPool {
    config: Config,
    permits: Arc<Semaphore>,
    asr: Arc<Mutex<TimedSlot<AsrSession>>>,
    tts: Arc<Mutex<TimedSlot<OfflineTts>>>,
    speaker: Arc<Mutex<TimedSlot<SpeakerEmbeddingExtractor>>>,
}

impl OnnxPool {
    pub fn new(config: Config) -> Arc<Self> {
        let permits = Arc::new(Semaphore::new(config.onnx_max_concurrent.max(1)));
        Arc::new(Self {
            config,
            permits,
            asr: Arc::new(Mutex::new(TimedSlot::default())),
            tts: Arc::new(Mutex::new(TimedSlot::default())),
            speaker: Arc::new(Mutex::new(TimedSlot::default())),
        })
    }

    pub fn models_dir(&self) -> &std::path::Path {
        &self.config.models_dir
    }

    pub fn asr_profile(&self) -> AsrProfile {
        self.config.asr_profile
    }

    /// Periodically releases idle heavy ONNX sessions in low-memory mode to keep baseline RSS small.
    pub fn spawn_idle_reaper(self: &Arc<Self>) {
        if self.config.keep_warm {
            return;
        }
        let pool = Arc::clone(self);
        let ttl = Duration::from_secs(self.config.idle_unload_secs);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(5));
            loop {
                interval.tick().await;
                let now = Instant::now();
                if let Ok(mut guard) = pool.asr.lock() {
                    if guard.session.is_some() && now.duration_since(guard.last_used) >= ttl {
                        guard.session = None;
                        info!("unloaded idle ASR ONNX session to preserve <200MB RSS budget");
                    }
                }
                if let Ok(mut guard) = pool.tts.lock() {
                    if guard.session.is_some() && now.duration_since(guard.last_used) >= ttl {
                        guard.session = None;
                        info!(
                            "unloaded idle Kokoro TTS ONNX session to preserve <200MB RSS budget"
                        );
                    }
                }
                if let Ok(mut guard) = pool.speaker.lock() {
                    if guard.session.is_some() && now.duration_since(guard.last_used) >= ttl {
                        guard.session = None;
                        info!("unloaded idle SpeakerID ONNX session to preserve <200MB RSS budget");
                    }
                }
            }
        });
    }

    /// Runs 16 kHz mono ASR on the bounded CPU blocking pool.
    pub async fn transcribe(
        self: &Arc<Self>,
        samples_16k: Vec<f32>,
        language_hint: Option<String>,
    ) -> Result<String, String> {
        if samples_16k.is_empty() {
            return Ok(String::new());
        }
        let _permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| "inference pool closed".to_string())?;
        let pool = Arc::clone(self);
        tokio::task::spawn_blocking(move || pool.transcribe_blocking(&samples_16k, language_hint))
            .await
            .map_err(|e| format!("ASR worker panicked: {e}"))?
    }

    /// Extracts a normalized speaker embedding vector from 16 kHz mono speech samples.
    pub async fn extract_speaker_embedding(
        self: &Arc<Self>,
        samples_16k: Vec<f32>,
    ) -> Result<Vec<f32>, String> {
        if samples_16k.len() < (TARGET_SAMPLE_RATE as usize / 4) {
            return Err("audio too short for speaker embedding (need >= 250ms)".to_string());
        }
        let _permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| "inference pool closed".to_string())?;
        let pool = Arc::clone(self);
        tokio::task::spawn_blocking(move || pool.extract_speaker_blocking(&samples_16k))
            .await
            .map_err(|e| format!("speaker worker panicked: {e}"))?
    }

    /// Streams Kokoro-82M neural TTS chunks onto `chunk_tx` as each sentence finishes synthesizing.
    /// Returns `(sample_rate, total_samples)`.
    pub async fn synthesize_streaming(
        self: &Arc<Self>,
        text: String,
        voice_name: Option<String>,
        speed: Option<f32>,
        chunk_tx: mpsc::UnboundedSender<TtsAudioChunk>,
    ) -> Result<(u32, usize), String> {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return Ok((24_000, 0));
        }
        let _permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| "inference pool closed".to_string())?;
        let pool = Arc::clone(self);
        tokio::task::spawn_blocking(move || {
            pool.synthesize_blocking(&trimmed, voice_name.as_deref(), speed, chunk_tx)
        })
        .await
        .map_err(|e| format!("TTS worker panicked: {e}"))?
    }

    /// Creates a per-stream Silero VAD frame detector if `silero_vad.int8.onnx` is present on disk.
    /// Keeps internal hangover short so [`VoiceSupportMachine`] owns exact `silence_seconds` and
    /// `SemanticTurn` hold timing without double-counting silence.
    pub fn create_silero_vad(&self, _min_silence_secs: f32) -> Option<VoiceActivityDetector> {
        let model_path = resolve_vad_model(&self.config.models_dir)?;
        let cfg = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(path_to_string(&model_path)),
                threshold: 0.45,
                min_silence_duration: 0.08,
                min_speech_duration: 0.06,
                window_size: 512,
                max_speech_duration: (self.config.max_run_ms as f32 / 1000.0).max(5.0),
            },
            sample_rate: TARGET_SAMPLE_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".to_string()),
            debug: false,
            ..Default::default()
        };
        VoiceActivityDetector::create(&cfg, 30.0)
    }

    fn transcribe_blocking(
        &self,
        samples_16k: &[f32],
        language_hint: Option<String>,
    ) -> Result<String, String> {
        // Evict Kokoro TTS before loading ASR in low-memory mode so peak RSS stays <200MB.
        if !self.config.keep_warm {
            if let Ok(mut tts) = self.tts.lock() {
                if tts.session.is_some() {
                    tts.session = None;
                }
            }
        }

        let target_lang = language_hint
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(normalize_whisper_lang)
            .or_else(|| {
                (!self.config.asr_language.is_empty())
                    .then(|| normalize_whisper_lang(&self.config.asr_language))
            })
            .unwrap_or_default();

        let mut guard = self
            .asr
            .lock()
            .map_err(|_| "ASR session lock poisoned".to_string())?;
        let needs_reload = match guard.session.as_ref() {
            None => true,
            Some(AsrSession::Offline {
                language,
                supports_lang_hint,
                ..
            }) => *supports_lang_hint && *language != target_lang,
            Some(AsrSession::Online(_)) => false,
        };
        if needs_reload {
            guard.session = None;
            let loaded = self.load_asr_session(&target_lang)?;
            guard.session = Some(loaded);
        }
        guard.last_used = Instant::now();

        match guard.session.as_ref().expect("ASR session initialized") {
            AsrSession::Offline {
                recognizer: rec, ..
            } => {
                let stream = rec.create_stream();
                stream.accept_waveform(TARGET_SAMPLE_RATE as i32, samples_16k);
                rec.decode(&stream);
                let text = stream
                    .get_result()
                    .map(|r| r.text.trim().to_string())
                    .unwrap_or_default();
                Ok(text)
            }
            AsrSession::Online(rec) => {
                let stream = rec.create_stream();
                stream.accept_waveform(TARGET_SAMPLE_RATE as i32, samples_16k);
                // Append 0.4s trailing silence to flush streaming Zipformer lookahead context.
                let tail = vec![0.0_f32; (TARGET_SAMPLE_RATE as usize) * 2 / 5];
                stream.accept_waveform(TARGET_SAMPLE_RATE as i32, &tail);
                stream.input_finished();
                while rec.is_ready(&stream) {
                    rec.decode(&stream);
                }
                let text = rec
                    .get_result(&stream)
                    .map(|r| r.text.trim().to_string())
                    .unwrap_or_default();
                Ok(text)
            }
        }
    }

    pub fn extract_speaker_blocking(&self, samples_16k: &[f32]) -> Result<Vec<f32>, String> {
        // Evict Kokoro TTS before loading SpeakerID in low-memory mode to prevent combined RSS spikes.
        if !self.config.keep_warm {
            if let Ok(mut tts) = self.tts.lock() {
                tts.session = None;
            }
        }
        let mut guard = self
            .speaker
            .lock()
            .map_err(|_| "speaker session lock poisoned".to_string())?;
        if guard.session.is_none() {
            let model_path = resolve_speaker_model(&self.config.models_dir).ok_or_else(|| {
                format!(
                    "speaker embedding model missing in {}; run `wyoming-one pull-models`",
                    self.config.models_dir.join("speaker").display()
                )
            })?;
            let cfg = SpeakerEmbeddingExtractorConfig {
                model: Some(path_to_string(&model_path)),
                num_threads: self.config.onnx_threads.min(2),
                debug: false,
                provider: Some("cpu".to_string()),
            };
            let extractor = SpeakerEmbeddingExtractor::create(&cfg).ok_or_else(|| {
                format!(
                    "failed to create speaker extractor from {}",
                    model_path.display()
                )
            })?;
            info!(model = %model_path.display(), dim = extractor.dim(), "loaded Clean-Room speaker embedding model");
            guard.session = Some(extractor);
        }
        guard.last_used = Instant::now();
        let extractor = guard
            .session
            .as_ref()
            .expect("speaker extractor initialized");
        let stream = extractor
            .create_stream()
            .ok_or_else(|| "failed to create speaker embedding stream".to_string())?;
        stream.accept_waveform(TARGET_SAMPLE_RATE as i32, samples_16k);
        stream.input_finished();
        if !extractor.is_ready(&stream) {
            return Err("insufficient voiced audio for speaker embedding".to_string());
        }
        extractor
            .compute(&stream)
            .ok_or_else(|| "speaker embedding inference returned empty vector".to_string())
    }

    fn synthesize_blocking(
        &self,
        text: &str,
        voice_name: Option<&str>,
        speed: Option<f32>,
        chunk_tx: mpsc::UnboundedSender<TtsAudioChunk>,
    ) -> Result<(u32, usize), String> {
        // Evict ASR & Speaker sessions before loading Kokoro TTS in low-memory mode to stay <200MB RSS.
        if !self.config.keep_warm {
            if let Ok(mut asr) = self.asr.lock() {
                asr.session = None;
            }
            if let Ok(mut spk) = self.speaker.lock() {
                spk.session = None;
            }
        }

        let mut guard = self
            .tts
            .lock()
            .map_err(|_| "TTS session lock poisoned".to_string())?;
        if guard.session.is_none() {
            let loaded = self.load_kokoro_session()?;
            guard.session = Some(loaded);
        }
        guard.last_used = Instant::now();

        let tts = guard.session.as_ref().expect("Kokoro TTS initialized");
        let sample_rate = tts.sample_rate().max(8_000) as u32;
        let sid = resolve_kokoro_sid(voice_name, text, self.config.default_tts_sid);
        let gen_cfg = GenerationConfig {
            sid,
            speed: speed
                .unwrap_or(self.config.default_tts_speed)
                .clamp(0.5, 2.0),
            ..Default::default()
        };

        let streamed_chunks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let streamed_ref = Arc::clone(&streamed_chunks);
        let tx_clone = chunk_tx.clone();

        let audio = tts
            .generate_with_config(
                text,
                &gen_cfg,
                Some(move |samples: &[f32], _progress: f32| -> bool {
                    if samples.is_empty() {
                        return true;
                    }
                    let pcm16_le = f32_to_pcm16_le_bytes(samples);
                    streamed_ref.fetch_add(samples.len(), std::sync::atomic::Ordering::Relaxed);
                    tx_clone
                        .send(TtsAudioChunk {
                            sample_rate,
                            pcm16_le,
                        })
                        .is_ok()
                }),
            )
            .ok_or_else(|| "Kokoro-82M synthesis failed to produce audio".to_string())?;

        // Fallback if backend did not invoke progress callback for a very short phrase.
        let total = audio.samples().len();
        if streamed_chunks.load(std::sync::atomic::Ordering::Relaxed) == 0 && total > 0 {
            let _ = chunk_tx.send(TtsAudioChunk {
                sample_rate,
                pcm16_le: f32_to_pcm16_le_bytes(audio.samples()),
            });
        }
        Ok((sample_rate, total))
    }

    fn load_asr_session(&self, target_lang: &str) -> Result<AsrSession, String> {
        let profile = self.config.asr_profile;
        let files =
            resolve_asr_files_for_profile(&self.config.models_dir, profile).ok_or_else(|| {
                format!(
                    "ASR model for profile '{profile}' missing in {}; run `wyoming-one pull-models --asr-profile {profile}`",
                    self.config.models_dir.join("asr").display()
                )
            })?;

        match files {
            AsrModelFiles::Whisper {
                encoder,
                decoder,
                tokens,
            } => {
                let mut cfg = OfflineRecognizerConfig::default();
                cfg.model_config.whisper.encoder = Some(path_to_string(&encoder));
                cfg.model_config.whisper.decoder = Some(path_to_string(&decoder));
                cfg.model_config.whisper.task = Some("transcribe".to_string());
                // Empty string instructs Sherpa-ONNX Whisper to auto-detect language per utterance.
                cfg.model_config.whisper.language = Some(target_lang.to_string());
                cfg.model_config.tokens = Some(path_to_string(&tokens));
                cfg.model_config.num_threads = self.config.onnx_threads;
                cfg.model_config.provider = Some("cpu".to_string());

                let rec = OfflineRecognizer::create(&cfg).ok_or_else(|| {
                    format!(
                        "failed to initialize Whisper ASR from {}",
                        encoder.display()
                    )
                })?;
                info!(encoder = %encoder.display(), lang = %target_lang, "loaded Clean-Room Whisper ASR session");
                Ok(AsrSession::Offline {
                    recognizer: rec,
                    language: target_lang.to_string(),
                    supports_lang_hint: true,
                })
            }
            AsrModelFiles::SenseVoice { model, tokens } => {
                let lang = if target_lang.is_empty() {
                    "auto"
                } else {
                    target_lang
                };
                let mut cfg = OfflineRecognizerConfig::default();
                cfg.model_config.sense_voice.model = Some(path_to_string(&model));
                cfg.model_config.sense_voice.language = Some(lang.to_string());
                cfg.model_config.sense_voice.use_itn = true;
                cfg.model_config.tokens = Some(path_to_string(&tokens));
                cfg.model_config.num_threads = self.config.onnx_threads;
                cfg.model_config.provider = Some("cpu".to_string());

                let rec = OfflineRecognizer::create(&cfg).ok_or_else(|| {
                    format!(
                        "failed to initialize SenseVoice ASR from {}",
                        model.display()
                    )
                })?;
                info!(model = %model.display(), lang, "loaded Clean-Room SenseVoice-Small ASR session");
                Ok(AsrSession::Offline {
                    recognizer: rec,
                    language: target_lang.to_string(),
                    supports_lang_hint: true,
                })
            }
            AsrModelFiles::ParakeetTdt {
                encoder,
                decoder,
                joiner,
                tokens,
            } => {
                let mut cfg = OfflineRecognizerConfig::default();
                cfg.model_config.transducer.encoder = Some(path_to_string(&encoder));
                cfg.model_config.transducer.decoder = Some(path_to_string(&decoder));
                cfg.model_config.transducer.joiner = Some(path_to_string(&joiner));
                cfg.model_config.tokens = Some(path_to_string(&tokens));
                cfg.model_config.model_type = Some("nemo_transducer".to_string());
                cfg.model_config.num_threads = self.config.onnx_threads;
                cfg.model_config.provider = Some("cpu".to_string());

                let rec = OfflineRecognizer::create(&cfg).ok_or_else(|| {
                    format!(
                        "failed to initialize Parakeet-TDT ASR from {}",
                        encoder.display()
                    )
                })?;
                info!(encoder = %encoder.display(), "loaded Clean-Room Parakeet-TDT ASR session");
                Ok(AsrSession::Offline {
                    recognizer: rec,
                    language: String::new(),
                    supports_lang_hint: false,
                })
            }
            AsrModelFiles::StreamingTransducer {
                encoder,
                decoder,
                joiner,
                tokens,
            } => {
                let mut cfg = OnlineRecognizerConfig::default();
                cfg.model_config.transducer.encoder = Some(path_to_string(&encoder));
                cfg.model_config.transducer.decoder = Some(path_to_string(&decoder));
                cfg.model_config.transducer.joiner = Some(path_to_string(&joiner));
                cfg.model_config.tokens = Some(path_to_string(&tokens));
                cfg.model_config.num_threads = self.config.onnx_threads;
                cfg.model_config.provider = Some("cpu".to_string());
                cfg.decoding_method = Some("greedy_search".to_string());
                cfg.enable_endpoint = true;

                let rec = OnlineRecognizer::create(&cfg).ok_or_else(|| {
                    format!(
                        "failed to initialize streaming transducer ASR from {}",
                        encoder.display()
                    )
                })?;
                info!(encoder = %encoder.display(), "loaded Clean-Room Streaming Zipformer ASR session");
                Ok(AsrSession::Online(rec))
            }
            AsrModelFiles::StreamingZipformerCtc { model, tokens } => {
                let mut cfg = OnlineRecognizerConfig::default();
                cfg.model_config.zipformer2_ctc.model = Some(path_to_string(&model));
                cfg.model_config.tokens = Some(path_to_string(&tokens));
                cfg.model_config.num_threads = self.config.onnx_threads;
                cfg.model_config.provider = Some("cpu".to_string());
                cfg.decoding_method = Some("greedy_search".to_string());
                cfg.enable_endpoint = true;

                let rec = OnlineRecognizer::create(&cfg).ok_or_else(|| {
                    format!(
                        "failed to initialize streaming CTC ASR from {}",
                        model.display()
                    )
                })?;
                info!(model = %model.display(), "loaded Clean-Room Streaming Zipformer CTC ASR session");
                Ok(AsrSession::Online(rec))
            }
        }
    }

    fn load_kokoro_session(&self) -> Result<OfflineTts, String> {
        let files = resolve_kokoro_files(&self.config.models_dir).ok_or_else(|| {
            format!(
                "Kokoro-82M TTS model missing in {}; run `wyoming-one pull-models`",
                self.config.models_dir.join("tts").display()
            )
        })?;
        let lexicon = (!files.lexicons.is_empty()).then(|| {
            files
                .lexicons
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(",")
        });
        let rule_fsts = (!files.rule_fsts.is_empty()).then(|| {
            files
                .rule_fsts
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join(",")
        });
        let cfg = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                kokoro: OfflineTtsKokoroModelConfig {
                    model: Some(path_to_string(&files.model)),
                    voices: Some(path_to_string(&files.voices)),
                    tokens: Some(path_to_string(&files.tokens)),
                    lexicon,
                    length_scale: 1.0,
                    ..Default::default()
                },
                num_threads: self.config.onnx_threads,
                debug: false,
                provider: Some("cpu".to_string()),
                ..Default::default()
            },
            rule_fsts,
            max_num_sentences: 1,
            ..Default::default()
        };
        let tts = OfflineTts::create(&cfg).ok_or_else(|| {
            warn!(model = %files.model.display(), "Kokoro-82M initialization failed");
            format!(
                "failed to initialize Kokoro-82M TTS from {}",
                files.model.display()
            )
        })?;
        info!(
            model = %files.model.display(),
            sample_rate = tts.sample_rate(),
            speakers = tts.num_speakers(),
            "loaded Clean-Room Kokoro-82M TTS session"
        );
        Ok(tts)
    }
}

fn normalize_whisper_lang(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some((prefix, _)) = lower.split_once(['-', '_']) {
        prefix.to_string()
    } else {
        lower
    }
}

fn path_to_string(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}
