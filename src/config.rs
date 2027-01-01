use std::env;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use crate::audio::LoudnessMode;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Selectable Clean-Room ASR model profile (`--asr-profile` / `WYOMING_ONE_ASR_PROFILE`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AsrProfile {
    #[default]
    Whisper,
    SenseVoice,
    Parakeet,
}

impl AsrProfile {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Whisper => "whisper",
            Self::SenseVoice => "sensevoice",
            Self::Parakeet => "parakeet",
        }
    }
}

impl fmt::Display for AsrProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AsrProfile {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "whisper" | "whisper-tiny" | "tiny" => Ok(Self::Whisper),
            "sensevoice" | "sense-voice" | "sensevoice-small" => Ok(Self::SenseVoice),
            "parakeet" | "parakeet-tdt" | "nemo-parakeet" => Ok(Self::Parakeet),
            other => Err(format!(
                "invalid asr profile '{other}', expected one of: whisper, sensevoice, parakeet"
            )),
        }
    }
}

/// Runtime configuration parsed from environment variables with safe local defaults.
#[derive(Debug, Clone)]
pub struct Config {
    pub bind_host: String,
    pub wyoming_port: u16,
    pub voice_support_port: u16,
    pub hud_port: u16,
    pub models_dir: PathBuf,
    pub data_dir: PathBuf,
    /// Cosine similarity threshold required to match an enrolled household speaker.
    pub speaker_threshold: f32,
    /// Number of threads assigned to each ONNX Runtime session.
    pub onnx_threads: i32,
    /// Maximum concurrent blocking ONNX tasks allowed in the bounded inference pool.
    pub onnx_max_concurrent: usize,
    /// When false (default), heavy ASR and TTS sessions evict each other or unload after idle to stay <200MB RSS.
    pub keep_warm: bool,
    /// Seconds of inactivity before unloading heavy ASR/TTS sessions in low-memory mode.
    pub idle_unload_secs: u64,
    /// Default Kokoro speaker id (e.g. 0 = af_heart / default voice).
    pub default_tts_sid: i32,
    /// Default Kokoro speaking speed multiplier.
    pub default_tts_speed: f32,
    /// Loudness normalization mode applied to TTS and chime playback (`off`, `peak`, or `rms`).
    pub tts_normalize_mode: LoudnessMode,
    /// Target peak/RMS loudness level in dBFS when normalization is enabled.
    pub tts_target_dbfs: f32,
    /// Manual post-normalization output gain adjustment in dB (`-24.0..=24.0`).
    pub tts_gain_db: f32,
    /// Prepend a synthesized or custom WAV cue before Wyoming TTS playback when enabled.
    pub chime_enabled: bool,
    /// Optional custom WAV file replacing the synthesized wake confirmation chime.
    pub chime_wake_wav: Option<PathBuf>,
    /// Optional custom WAV file replacing the synthesized response prompt chime.
    pub chime_response_wav: Option<PathBuf>,
    /// Per-call ONNX inference timeout (seconds) preventing stalled jobs from wedging connections.
    pub inference_timeout_secs: u64,
    /// Active Clean-Room ASR model profile (`whisper`, `sensevoice`, or `parakeet`).
    pub asr_profile: AsrProfile,
    /// Optional explicit language hint for ASR ("zh", "en", or empty for auto).
    pub asr_language: String,
    /// Wait window (ms) after an accepted wake word before emitting `stt-vad-waiting` (0 disables).
    /// Defaults to 1500 ms to align with upstream `OHF-Voice/app-voice-support` PR #51.
    pub no_speech_grace_ms: u64,
    /// Maximum audio duration (ms) buffered per HA 2026.12 Voice Support `/run` session.
    pub max_run_ms: u64,
    /// Optional semantic end-of-turn extension (`zzq980308/openturn-zh-onnx`, Apache-2.0).
    pub semantic_turn_enabled: bool,
    /// Completion probability threshold above which a pause ends the user's turn.
    pub semantic_turn_threshold: f32,
    /// Extra hold budget (ms) granted when semantic turn predicts mid-sentence hesitation.
    pub semantic_turn_grace_ms: u64,
    /// Hugging Face repo hosting Clean-Room Apache-2.0 semantic end-of-turn weights.
    pub semantic_turn_repo: String,
    /// Wake-word phrases advertised by `/info` for second-opinion verification.
    pub wake_words: Vec<WakeWordSpec>,
    /// Keywords treated as restricted actions blocked for Child/Guest speakers.
    pub restricted_keywords: Vec<String>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq, Eq)]
pub struct WakeWordSpec {
    pub id: String,
    pub phrase: String,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            bind_host: "0.0.0.0".to_string(),
            wyoming_port: 10400,
            voice_support_port: 10900,
            hud_port: 8090,
            models_dir: PathBuf::from("./models"),
            data_dir: PathBuf::from("./data"),
            speaker_threshold: 0.62,
            onnx_threads: std::thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 4) as i32)
                .unwrap_or(2),
            onnx_max_concurrent: 2,
            keep_warm: false,
            idle_unload_secs: 20,
            default_tts_sid: 0,
            default_tts_speed: 1.0,
            tts_normalize_mode: LoudnessMode::Peak,
            tts_target_dbfs: -1.5,
            tts_gain_db: 0.0,
            chime_enabled: false,
            chime_wake_wav: None,
            chime_response_wav: None,
            inference_timeout_secs: 30,
            asr_profile: AsrProfile::Whisper,
            asr_language: String::new(),
            no_speech_grace_ms: 1_500,
            max_run_ms: 30_000,
            semantic_turn_enabled: true,
            semantic_turn_threshold: 0.55,
            semantic_turn_grace_ms: 1_200,
            semantic_turn_repo: "zzq980308/openturn-zh-onnx".to_string(),
            wake_words: vec![
                WakeWordSpec {
                    id: "okay_nabu".to_string(),
                    phrase: "okay nabu".to_string(),
                },
                WakeWordSpec {
                    id: "hey_jarvis".to_string(),
                    phrase: "hey jarvis".to_string(),
                },
                WakeWordSpec {
                    id: "hey_mycroft".to_string(),
                    phrase: "hey mycroft".to_string(),
                },
            ],
            restricted_keywords: default_restricted_keywords(),
        }
    }
}

impl Config {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(v) = env::var("WYOMING_ONE_HOST") {
            if !v.trim().is_empty() {
                cfg.bind_host = v;
            }
        }
        if let Some(p) = parse_env("WYOMING_PORT").or_else(|| parse_env("WYOMING_ONE_WYOMING_PORT"))
        {
            cfg.wyoming_port = p;
        }
        if let Some(p) =
            parse_env("VOICE_SUPPORT_PORT").or_else(|| parse_env("WYOMING_ONE_VOICE_SUPPORT_PORT"))
        {
            cfg.voice_support_port = p;
        }
        if let Some(p) = parse_env("HUD_PORT").or_else(|| parse_env("WYOMING_ONE_HUD_PORT")) {
            cfg.hud_port = p;
        }
        if let Ok(v) = env::var("WYOMING_ONE_MODELS_DIR") {
            if !v.trim().is_empty() {
                cfg.models_dir = PathBuf::from(v);
            }
        }
        if let Ok(v) = env::var("WYOMING_ONE_DATA_DIR") {
            if !v.trim().is_empty() {
                cfg.data_dir = PathBuf::from(v);
            }
        }
        if let Some(t) = parse_env::<f32>("WYOMING_ONE_SPEAKER_THRESHOLD") {
            cfg.speaker_threshold = t.clamp(0.1, 0.99);
        }
        if let Some(n) = parse_env::<i32>("WYOMING_ONE_ONNX_THREADS") {
            cfg.onnx_threads = n.clamp(1, 16);
        }
        if let Some(n) = parse_env::<usize>("WYOMING_ONE_ONNX_MAX_CONCURRENT") {
            cfg.onnx_max_concurrent = n.clamp(1, 8);
        }
        if let Ok(v) = env::var("WYOMING_ONE_KEEP_WARM") {
            cfg.keep_warm = matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes");
        }
        if let Some(s) = parse_env::<u64>("WYOMING_ONE_IDLE_UNLOAD_SECS") {
            cfg.idle_unload_secs = s.max(1);
        }
        if let Some(sid) = parse_env::<i32>("WYOMING_ONE_TTS_SID") {
            cfg.default_tts_sid = sid.max(0);
        }
        if let Some(speed) = parse_env::<f32>("WYOMING_ONE_TTS_SPEED") {
            cfg.default_tts_speed = speed.clamp(0.5, 2.0);
        }
        if let Ok(v) = env::var("WYOMING_ONE_TTS_NORMALIZE") {
            if let Ok(mode) = LoudnessMode::from_str(&v) {
                cfg.tts_normalize_mode = mode;
            }
        }
        if let Some(target) = parse_env::<f32>("WYOMING_ONE_TTS_TARGET_DBFS") {
            cfg.tts_target_dbfs = target.clamp(-36.0, -0.1);
        }
        if let Some(gain) = parse_env::<f32>("WYOMING_ONE_TTS_GAIN_DB") {
            cfg.tts_gain_db = gain.clamp(-24.0, 24.0);
        }
        if let Ok(v) = env::var("WYOMING_ONE_CHIME_ENABLED") {
            cfg.chime_enabled =
                matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on");
        }
        if let Ok(v) = env::var("WYOMING_ONE_CHIME_WAKE_WAV") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.chime_wake_wav = Some(PathBuf::from(trimmed));
            }
        }
        if let Ok(v) = env::var("WYOMING_ONE_CHIME_RESPONSE_WAV") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.chime_response_wav = Some(PathBuf::from(trimmed));
            }
        }
        if let Some(secs) = parse_env::<u64>("WYOMING_ONE_INFERENCE_TIMEOUT_SECS") {
            cfg.inference_timeout_secs = secs.clamp(1, 300);
        }
        if let Ok(v) = env::var("WYOMING_ONE_ASR_PROFILE") {
            if let Ok(profile) = AsrProfile::from_str(&v) {
                cfg.asr_profile = profile;
            }
        }
        if let Ok(v) = env::var("WYOMING_ONE_ASR_LANG") {
            cfg.asr_language = v.trim().to_string();
        }
        if let Some(ms) = parse_env::<u64>("WYOMING_ONE_NO_SPEECH_GRACE_MS") {
            cfg.no_speech_grace_ms = ms.min(5_000);
        } else if let Some(secs) = parse_env::<f32>("WYOMING_ONE_PAUSE_SECONDS") {
            cfg.no_speech_grace_ms = (secs.clamp(0.0, 5.0) * 1000.0).round() as u64;
        }
        if let Some(ms) = parse_env::<u64>("WYOMING_ONE_MAX_RUN_MS") {
            cfg.max_run_ms = ms.clamp(5_000, 120_000);
        }
        if let Ok(v) = env::var("WYOMING_ONE_SEMANTIC_TURN") {
            cfg.semantic_turn_enabled = !matches!(
                v.to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
        if let Some(t) = parse_env::<f32>("WYOMING_ONE_TURN_THRESHOLD") {
            cfg.semantic_turn_threshold = t.clamp(0.1, 0.95);
        }
        if let Some(ms) = parse_env::<u64>("WYOMING_ONE_TURN_GRACE_MS") {
            cfg.semantic_turn_grace_ms = ms.clamp(200, 4_000);
        }
        if let Ok(v) = env::var("WYOMING_ONE_TURN_REPO") {
            if !v.trim().is_empty() {
                cfg.semantic_turn_repo = v.trim().to_string();
            }
        }
        if let Ok(v) = env::var("WYOMING_ONE_RESTRICTED_KEYWORDS") {
            let list: Vec<String> = v
                .split(',')
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if !list.is_empty() {
                cfg.restricted_keywords = list;
            }
        }
        cfg
    }

    pub fn speakers_file(&self) -> PathBuf {
        self.data_dir.join("speakers.json")
    }
}

fn parse_env<T: std::str::FromStr>(key: &str) -> Option<T> {
    env::var(key).ok()?.trim().parse::<T>().ok()
}

/// Default security-sensitive smart-home intent phrases blocked for Guest/Child speakers.
fn default_restricted_keywords() -> Vec<String> {
    [
        "unlock",
        "open the door",
        "open front door",
        "open garage",
        "disarm",
        "disable alarm",
        "turn off alarm",
        "开锁",
        "解锁",
        "打开门锁",
        "打开大门",
        "打开车库",
        "撤防",
        "关闭警报",
        "关闭安防",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}
