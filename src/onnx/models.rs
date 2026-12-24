use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::config::AsrProfile;

/// Clean-room model manifest strictly restricted to Apache-2.0 / MIT / CC0 weights.
/// Non-commercial (CC-BY-NC-ND) corpora such as ST-CMDS and RAMC are strictly excluded.
#[derive(Debug, Clone, Serialize)]
pub struct ModelAuditItem {
    pub slot: &'static str,
    pub model_name: &'static str,
    pub license: &'static str,
    pub optional: bool,
    pub present: bool,
    pub path: String,
    pub total_mb: f64,
}

#[derive(Debug, Clone)]
pub struct ModelArtifact {
    pub rel_path: &'static str,
    pub hf_repo: Option<&'static str>,
    pub hf_file: Option<&'static str>,
    pub direct_url: &'static str,
    pub license: &'static str,
}

/// Default Clean-Room `1+1+1` + VAD model files (Apache-2.0 / MIT only).
pub const CLEAN_ROOM_ARTIFACTS: &[ModelArtifact] = &[
    // 1. ASR: OpenAI Whisper Tiny int8 (MIT, ~98.8 MB total, bilingual ZH + EN + multilingual)
    ModelArtifact {
        rel_path: "asr/tiny-encoder.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-whisper-tiny"),
        hf_file: Some("tiny-encoder.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/resolve/main/tiny-encoder.int8.onnx",
        license: "MIT",
    },
    ModelArtifact {
        rel_path: "asr/tiny-decoder.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-whisper-tiny"),
        hf_file: Some("tiny-decoder.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/resolve/main/tiny-decoder.int8.onnx",
        license: "MIT",
    },
    ModelArtifact {
        rel_path: "asr/tiny-tokens.txt",
        hf_repo: Some("csukuangfj/sherpa-onnx-whisper-tiny"),
        hf_file: Some("tiny-tokens.txt"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-tiny/resolve/main/tiny-tokens.txt",
        license: "MIT",
    },
    // 2. TTS: Kokoro-82M int8 multi-lang v1.0 (Apache-2.0, ZH + EN studio voices)
    ModelArtifact {
        rel_path: "tts/model.int8.onnx",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("model.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/model.int8.onnx",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/voices.bin",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("voices.bin"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/voices.bin",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/tokens.txt",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("tokens.txt"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/tokens.txt",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/lexicon-us-en.txt",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("lexicon-us-en.txt"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/lexicon-us-en.txt",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/lexicon-zh.txt",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("lexicon-zh.txt"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/lexicon-zh.txt",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/phone-zh.fst",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("phone-zh.fst"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/phone-zh.fst",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/date-zh.fst",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("date-zh.fst"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/date-zh.fst",
        license: "Apache-2.0",
    },
    ModelArtifact {
        rel_path: "tts/number-zh.fst",
        hf_repo: Some("csukuangfj/kokoro-int8-multi-lang-v1_0"),
        hf_file: Some("number-zh.fst"),
        direct_url: "https://huggingface.co/csukuangfj/kokoro-int8-multi-lang-v1_0/resolve/main/number-zh.fst",
        license: "Apache-2.0",
    },
    // 3. Speaker Embedding: NVIDIA NeMo TitaNet-Small (Apache-2.0, 38.4 MB)
    ModelArtifact {
        rel_path: "speaker/nemo_en_titanet_small.onnx",
        hf_repo: None,
        hf_file: None,
        direct_url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx",
        license: "Apache-2.0",
    },
    // 4. VAD: Silero VAD int8 (MIT, 0.2 MB)
    ModelArtifact {
        rel_path: "vad/silero_vad.int8.onnx",
        hf_repo: None,
        hf_file: None,
        direct_url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx",
        license: "MIT",
    },
];

/// Optional Clean-Room SenseVoice-Small int8 ASR weights (~228 MB, ZH/EN/JA/KO/YUE).
/// Upstream weights follow FunASR Model Open Source License v1.1 (commercial-friendly, non-NC-ND);
/// sherpa-onnx export scripts are Apache-2.0. Stored under `models/asr/sensevoice/` to stay isolated.
pub const SENSEVOICE_ASR_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        rel_path: "asr/sensevoice/model.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
        hf_file: Some("model.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/model.int8.onnx",
        license: "Apache-2.0/FunASR-1.1",
    },
    ModelArtifact {
        rel_path: "asr/sensevoice/tokens.txt",
        hf_repo: Some("csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
        hf_file: Some("tokens.txt"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/tokens.txt",
        license: "Apache-2.0/FunASR-1.1",
    },
];

/// Optional Clean-Room NVIDIA NeMo Parakeet-TDT-0.6B-v3 int8 ASR weights (~640 MB, EN + 24 EU langs).
/// Upstream weights are CC-BY-4.0 (commercial-friendly, non-NC-ND). Stored under `models/asr/parakeet/`.
pub const PARAKEET_ASR_ARTIFACTS: &[ModelArtifact] = &[
    ModelArtifact {
        rel_path: "asr/parakeet/encoder.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
        hf_file: Some("encoder.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/encoder.int8.onnx",
        license: "CC-BY-4.0",
    },
    ModelArtifact {
        rel_path: "asr/parakeet/decoder.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
        hf_file: Some("decoder.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/decoder.int8.onnx",
        license: "CC-BY-4.0",
    },
    ModelArtifact {
        rel_path: "asr/parakeet/joiner.int8.onnx",
        hf_repo: Some("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
        hf_file: Some("joiner.int8.onnx"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/joiner.int8.onnx",
        license: "CC-BY-4.0",
    },
    ModelArtifact {
        rel_path: "asr/parakeet/tokens.txt",
        hf_repo: Some("csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"),
        hf_file: Some("tokens.txt"),
        direct_url: "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/tokens.txt",
        license: "CC-BY-4.0",
    },
];

/// Prohibited non-commercial model identifiers rejected by clean-room verification.
const PROHIBITED_NC_PATTERNS: &[&str] = &["st-cmds", "st_cmds", "ramc", "3dspeaker", "cn-celeb"];

/// Returns the manifest list for the selected ASR profile plus shared TTS/Speaker/VAD artifacts.
pub fn artifacts_for_profile(profile: AsrProfile) -> Vec<&'static ModelArtifact> {
    let mut out = Vec::with_capacity(CLEAN_ROOM_ARTIFACTS.len() + 2);
    match profile {
        AsrProfile::Whisper => {
            out.extend(CLEAN_ROOM_ARTIFACTS.iter());
            return out;
        }
        AsrProfile::SenseVoice => out.extend(SENSEVOICE_ASR_ARTIFACTS.iter()),
        AsrProfile::Parakeet => out.extend(PARAKEET_ASR_ARTIFACTS.iter()),
    }
    out.extend(
        CLEAN_ROOM_ARTIFACTS
            .iter()
            .filter(|a| !a.rel_path.starts_with("asr/")),
    );
    out
}

/// Resolved ASR model files inside `models/asr/` (or profile subdirectories).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AsrModelFiles {
    Whisper {
        encoder: PathBuf,
        decoder: PathBuf,
        tokens: PathBuf,
    },
    SenseVoice {
        model: PathBuf,
        tokens: PathBuf,
    },
    ParakeetTdt {
        encoder: PathBuf,
        decoder: PathBuf,
        joiner: PathBuf,
        tokens: PathBuf,
    },
    StreamingTransducer {
        encoder: PathBuf,
        decoder: PathBuf,
        joiner: PathBuf,
        tokens: PathBuf,
    },
    StreamingZipformerCtc {
        model: PathBuf,
        tokens: PathBuf,
    },
}

/// Resolved Kokoro-82M TTS files inside `models/tts/`.
#[derive(Debug, Clone)]
pub struct KokoroModelFiles {
    pub model: PathBuf,
    pub voices: PathBuf,
    pub tokens: PathBuf,
    pub lexicons: Vec<PathBuf>,
    pub rule_fsts: Vec<PathBuf>,
}

/// Backward-compatible default resolver (uses the `whisper` profile).
pub fn resolve_asr_files(models_dir: &Path) -> Option<AsrModelFiles> {
    resolve_asr_files_for_profile(models_dir, AsrProfile::Whisper)
}

/// Resolves ASR weights for the requested `profile`, isolating SenseVoice and Parakeet under
/// dedicated subdirectories while keeping legacy root `models/asr/` Whisper layouts working.
pub fn resolve_asr_files_for_profile(
    models_dir: &Path,
    profile: AsrProfile,
) -> Option<AsrModelFiles> {
    let root = models_dir.join("asr");
    if !root.is_dir() {
        return None;
    }

    match profile {
        AsrProfile::Whisper => {
            let sub = root.join("whisper");
            if sub.is_dir() {
                if let Some(found) = resolve_whisper_or_streaming_dir(&sub) {
                    return Some(found);
                }
            }
            resolve_whisper_or_streaming_dir(&root)
        }
        AsrProfile::SenseVoice => {
            let sub = root.join("sensevoice");
            if let Some(found) = resolve_sensevoice_dir(&sub) {
                return Some(found);
            }
            // Allow manually dropped SenseVoice files in `models/asr/` only when clearly named.
            let tokens = find_file(&root, &["tokens.txt"])?;
            let model = find_matching(&root, |n| {
                n.to_ascii_lowercase().contains("sense")
                    && (n.ends_with(".int8.onnx") || n.ends_with(".onnx"))
            })?;
            Some(AsrModelFiles::SenseVoice { model, tokens })
        }
        AsrProfile::Parakeet => {
            let sub = root.join("parakeet");
            if let Some(found) = resolve_parakeet_dir(&sub) {
                return Some(found);
            }
            // Fallback to root only when filenames clearly indicate a NeMo Parakeet TDT set.
            let has_parakeet_tag = find_matching(&root, |n| {
                let l = n.to_ascii_lowercase();
                (l.contains("parakeet") || l.contains("tdt")) && l.ends_with(".onnx")
            })
            .is_some();
            if has_parakeet_tag {
                resolve_parakeet_dir(&root)
            } else {
                None
            }
        }
    }
}

fn resolve_sensevoice_dir(dir: &Path) -> Option<AsrModelFiles> {
    if !dir.is_dir() {
        return None;
    }
    let tokens = find_file(dir, &["tokens.txt"])?;
    let model = find_file(dir, &["model.int8.onnx", "model.onnx"]).or_else(|| {
        find_matching(dir, |n| {
            n.to_ascii_lowercase().contains("sense") && n.ends_with(".onnx")
        })
    })?;
    Some(AsrModelFiles::SenseVoice { model, tokens })
}

fn resolve_parakeet_dir(dir: &Path) -> Option<AsrModelFiles> {
    if !dir.is_dir() {
        return None;
    }
    let tokens = find_file(dir, &["tokens.txt"])?;
    let encoder = find_matching(dir, |n| n.contains("encoder") && n.ends_with(".int8.onnx"))
        .or_else(|| find_matching(dir, |n| n.contains("encoder") && n.ends_with(".onnx")))?;
    let decoder = find_matching(dir, |n| n.contains("decoder") && n.ends_with(".int8.onnx"))
        .or_else(|| find_matching(dir, |n| n.contains("decoder") && n.ends_with(".onnx")))?;
    let joiner = find_matching(dir, |n| n.contains("joiner") && n.ends_with(".int8.onnx"))
        .or_else(|| find_matching(dir, |n| n.contains("joiner") && n.ends_with(".onnx")))?;
    Some(AsrModelFiles::ParakeetTdt {
        encoder,
        decoder,
        joiner,
        tokens,
    })
}

fn resolve_whisper_or_streaming_dir(dir: &Path) -> Option<AsrModelFiles> {
    let tokens = find_file(dir, &["tiny-tokens.txt", "tokens.txt"])?;

    // Whisper int8 / fp32
    if let (Some(encoder), Some(decoder)) = (
        find_matching(dir, |n| n.contains("encoder") && n.ends_with(".int8.onnx"))
            .or_else(|| find_matching(dir, |n| n.contains("encoder") && n.ends_with(".onnx"))),
        find_matching(dir, |n| n.contains("decoder") && n.ends_with(".int8.onnx"))
            .or_else(|| find_matching(dir, |n| n.contains("decoder") && n.ends_with(".onnx"))),
    ) {
        if let Some(joiner) =
            find_matching(dir, |n| n.contains("joiner") && n.ends_with(".int8.onnx"))
                .or_else(|| find_matching(dir, |n| n.contains("joiner") && n.ends_with(".onnx")))
        {
            return Some(AsrModelFiles::StreamingTransducer {
                encoder,
                decoder,
                joiner,
                tokens,
            });
        }
        return Some(AsrModelFiles::Whisper {
            encoder,
            decoder,
            tokens,
        });
    }

    // Single-file streaming Zipformer2 CTC
    if let Some(model) = find_file(dir, &["model.int8.onnx", "model.onnx"]) {
        return Some(AsrModelFiles::StreamingZipformerCtc { model, tokens });
    }

    None
}

/// Inspects `models_dir/tts` for Kokoro-82M ONNX files.
pub fn resolve_kokoro_files(models_dir: &Path) -> Option<KokoroModelFiles> {
    let dir = models_dir.join("tts");
    if !dir.is_dir() {
        return None;
    }
    let model = find_file(&dir, &["model.int8.onnx", "model.onnx"])?;
    let voices = find_file(&dir, &["voices.bin"])?;
    let tokens = find_file(&dir, &["tokens.txt"])?;
    let mut lexicons = Vec::new();
    for name in ["lexicon-us-en.txt", "lexicon-zh.txt", "lexicon-gb-en.txt"] {
        let p = dir.join(name);
        if p.is_file() {
            lexicons.push(p);
        }
    }
    let mut rule_fsts = Vec::new();
    for name in ["phone-zh.fst", "date-zh.fst", "number-zh.fst"] {
        let p = dir.join(name);
        if p.is_file() {
            rule_fsts.push(p);
        }
    }
    Some(KokoroModelFiles {
        model,
        voices,
        tokens,
        lexicons,
        rule_fsts,
    })
}

/// Inspects `models_dir/speaker` for Clean-Room NeMo speaker embedding ONNX model.
pub fn resolve_speaker_model(models_dir: &Path) -> Option<PathBuf> {
    let dir = models_dir.join("speaker");
    find_file(
        &dir,
        &[
            "nemo_en_titanet_small.onnx",
            "nemo_en_speakerverification_speakernet.onnx",
        ],
    )
    .or_else(|| {
        find_matching(&dir, |n| {
            n.ends_with(".onnx") && !is_prohibited_model_name(n)
        })
    })
}

/// Inspects `models_dir/vad` for Silero VAD ONNX model.
pub fn resolve_vad_model(models_dir: &Path) -> Option<PathBuf> {
    let dir = models_dir.join("vad");
    find_file(
        &dir,
        &[
            "silero_vad.int8.onnx",
            "silero_vad.onnx",
            "silero_vad_v5.onnx",
        ],
    )
}

/// Inspects `models_dir/turn` for optional Clean-Room semantic turn-taking ONNX model
/// (`joey-zhou/openturn-zh-onnx`, Apache-2.0).
pub fn resolve_turn_model(models_dir: &Path) -> Option<PathBuf> {
    let dir = models_dir.join("turn");
    find_file(&dir, &["model.int8.onnx", "model.onnx"]).or_else(|| {
        find_matching(&dir, |n| {
            n.ends_with(".onnx") && !is_prohibited_model_name(n)
        })
    })
}

/// Returns true if a model filename matches a prohibited non-commercial (CC-BY-NC-ND) corpus pattern.
pub fn is_prohibited_model_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    PROHIBITED_NC_PATTERNS.iter().any(|pat| lower.contains(pat))
}

/// Scans `models_dir` and returns any prohibited non-commercial model filenames found.
pub fn scan_prohibited_models(models_dir: &Path) -> Vec<PathBuf> {
    let mut flagged = Vec::new();
    collect_prohibited(models_dir, &mut flagged);
    flagged
}

fn collect_prohibited(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_prohibited(&path, out);
        } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if is_prohibited_model_name(name) {
                out.push(path);
            }
        }
    }
}

/// Audits clean-room model slots for the default `whisper` profile.
pub fn audit_models(models_dir: &Path) -> Vec<ModelAuditItem> {
    audit_models_for_profile(models_dir, AsrProfile::Whisper)
}

/// Audits clean-room model slots (4 required `1+1+1`+VAD + 1 optional semantic turn slot)
/// for the specified `asr_profile`.
pub fn audit_models_for_profile(models_dir: &Path, profile: AsrProfile) -> Vec<ModelAuditItem> {
    let asr = resolve_asr_files_for_profile(models_dir, profile);
    let tts = resolve_kokoro_files(models_dir);
    let spk = resolve_speaker_model(models_dir);
    let vad = resolve_vad_model(models_dir);
    let turn = resolve_turn_model(models_dir);

    let (default_name, default_license, asr_dir) = match profile {
        AsrProfile::Whisper => (
            "sherpa-onnx-whisper-tiny-int8",
            "MIT",
            models_dir.join("asr"),
        ),
        AsrProfile::SenseVoice => (
            "sherpa-onnx-sense-voice-int8",
            "Apache-2.0/FunASR-1.1",
            models_dir.join("asr").join("sensevoice"),
        ),
        AsrProfile::Parakeet => (
            "sherpa-onnx-parakeet-tdt-0.6b-v3-int8",
            "CC-BY-4.0",
            models_dir.join("asr").join("parakeet"),
        ),
    };

    let (model_name, license) = match asr {
        Some(AsrModelFiles::SenseVoice { .. }) => {
            ("sherpa-onnx-sense-voice-int8", "Apache-2.0/FunASR-1.1")
        }
        Some(AsrModelFiles::ParakeetTdt { .. }) => {
            ("sherpa-onnx-parakeet-tdt-0.6b-v3-int8", "CC-BY-4.0")
        }
        Some(AsrModelFiles::StreamingTransducer { .. }) => {
            ("sherpa-onnx-streaming-zipformer", "Apache-2.0")
        }
        Some(AsrModelFiles::StreamingZipformerCtc { .. }) => {
            ("sherpa-onnx-streaming-zipformer-ctc", "Apache-2.0")
        }
        Some(AsrModelFiles::Whisper { .. }) => ("sherpa-onnx-whisper-tiny-int8", "MIT"),
        None => (default_name, default_license),
    };

    let asr_mb = dir_size_mb(&asr_dir);
    let asr_total_mb = if asr_mb > 0.0 {
        asr_mb
    } else {
        dir_size_mb(&models_dir.join("asr"))
    };

    vec![
        ModelAuditItem {
            slot: "asr",
            model_name,
            license,
            optional: false,
            present: asr.is_some(),
            path: asr_dir.display().to_string(),
            total_mb: asr_total_mb,
        },
        ModelAuditItem {
            slot: "tts",
            model_name: "kokoro-int8-multi-lang-v1_0",
            license: "Apache-2.0",
            optional: false,
            present: tts.is_some(),
            path: models_dir.join("tts").display().to_string(),
            total_mb: dir_size_mb(&models_dir.join("tts")),
        },
        ModelAuditItem {
            slot: "speaker",
            model_name: "nemo_en_titanet_small",
            license: "Apache-2.0",
            optional: false,
            present: spk.is_some(),
            path: models_dir.join("speaker").display().to_string(),
            total_mb: dir_size_mb(&models_dir.join("speaker")),
        },
        ModelAuditItem {
            slot: "vad",
            model_name: "silero_vad.int8",
            license: "MIT",
            optional: false,
            present: vad.is_some(),
            path: models_dir.join("vad").display().to_string(),
            total_mb: dir_size_mb(&models_dir.join("vad")),
        },
        ModelAuditItem {
            slot: "turn",
            model_name: "openturn-zh-onnx",
            license: "Apache-2.0",
            optional: true,
            present: turn.is_some(),
            path: models_dir.join("turn").display().to_string(),
            total_mb: dir_size_mb(&models_dir.join("turn")),
        },
    ]
}

/// Optionally downloads Clean-Room Apache-2.0 semantic end-of-turn weights from `repo` into `models/turn/`.
pub fn pull_turn_model(models_dir: &Path, repo: &str) -> io::Result<()> {
    let hf_base = env::var("WYOMING_ONE_HF_ENDPOINT")
        .or_else(|_| env::var("HF_ENDPOINT"))
        .unwrap_or_else(|_| "https://huggingface.co".to_string());
    let hf_base = hf_base.trim_end_matches('/');

    let ua = concat!("wyoming-one/", env!("CARGO_PKG_VERSION"));
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(15))
        .timeout_read(std::time::Duration::from_secs(120))
        .user_agent(ua)
        .build();

    let dir = models_dir.join("turn");
    fs::create_dir_all(&dir)?;

    let mut fetched_onnx = false;
    for candidate in ["model.int8.onnx", "model.onnx"] {
        let dest = dir.join(candidate);
        if dest.is_file() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            println!("  [cached]  turn/{candidate} (Apache-2.0)");
            fetched_onnx = true;
            break;
        }
        let url = format!("{hf_base}/{repo}/resolve/main/{candidate}");
        if let Ok(resp) = agent.get(&url).call() {
            let tmp = dest.with_extension("part");
            let mut out = File::create(&tmp)?;
            let written = io::copy(&mut resp.into_reader(), &mut out)?;
            out.flush()?;
            drop(out);
            if written > 0 {
                fs::rename(&tmp, &dest)?;
                println!(
                    "  [saved]   turn/{candidate} ({:.1} MB, Apache-2.0)",
                    written as f64 / 1_048_576.0
                );
                fetched_onnx = true;
                break;
            }
            let _ = fs::remove_file(&tmp);
        }
    }
    if !fetched_onnx {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!(
                "could not download model.int8.onnx or model.onnx from {hf_base}/{repo}; verify repo visibility or place ONNX weights manually in {}",
                dir.display()
            ),
        ));
    }

    for extra in ["vocab.txt", "tokens.txt", "config.json"] {
        let dest = dir.join(extra);
        if dest.is_file() {
            continue;
        }
        let url = format!("{hf_base}/{repo}/resolve/main/{extra}");
        if let Ok(resp) = agent.get(&url).call() {
            let tmp = dest.with_extension("part");
            if let Ok(mut out) = File::create(&tmp) {
                if io::copy(&mut resp.into_reader(), &mut out).unwrap_or(0) > 0 {
                    let _ = fs::rename(&tmp, &dest);
                } else {
                    let _ = fs::remove_file(&tmp);
                }
            }
        }
    }
    Ok(())
}

/// Downloads all missing default (`whisper` profile) Clean-Room ONNX artifacts atomically.
pub fn pull_clean_room_models(models_dir: &Path) -> io::Result<()> {
    pull_clean_room_models_for_profile(models_dir, AsrProfile::Whisper)
}

/// Downloads all missing Clean-Room ONNX artifacts for the selected `profile` atomically.
pub fn pull_clean_room_models_for_profile(
    models_dir: &Path,
    profile: AsrProfile,
) -> io::Result<()> {
    let hf_base = env::var("WYOMING_ONE_HF_ENDPOINT")
        .or_else(|_| env::var("HF_ENDPOINT"))
        .unwrap_or_else(|_| "https://huggingface.co".to_string());
    let hf_base = hf_base.trim_end_matches('/');

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(15))
        .timeout_read(std::time::Duration::from_secs(300))
        .user_agent(concat!("wyoming-one/", env!("CARGO_PKG_VERSION")))
        .build();

    for item in artifacts_for_profile(profile) {
        let dest = models_dir.join(item.rel_path);
        if dest.is_file() && fs::metadata(&dest).map(|m| m.len() > 0).unwrap_or(false) {
            println!("  [cached]  {} ({})", item.rel_path, item.license);
            continue;
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let url = match (item.hf_repo, item.hf_file) {
            (Some(repo), Some(file)) => format!("{hf_base}/{repo}/resolve/main/{file}"),
            _ => item.direct_url.to_string(),
        };
        println!(
            "  [pull]    {} ({}) <- {}",
            item.rel_path, item.license, url
        );

        let resp = agent
            .get(&url)
            .call()
            .map_err(|e| io::Error::other(format!("download {url}: {e}")))?;
        let mut reader = resp.into_reader();
        let tmp = dest.with_extension("part");
        let mut out = File::create(&tmp)?;
        let written = io::copy(&mut reader, &mut out)?;
        out.flush()?;
        drop(out);
        if written == 0 {
            let _ = fs::remove_file(&tmp);
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("empty response downloading {url}"),
            ));
        }
        fs::rename(&tmp, &dest)?;
        println!(
            "  [saved]   {} ({:.1} MB)",
            item.rel_path,
            written as f64 / 1_048_576.0
        );
    }
    Ok(())
}

fn find_file(dir: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for name in candidates {
        let p = dir.join(name);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn find_matching(dir: &Path, pred: impl Fn(&str) -> bool) -> Option<PathBuf> {
    let entries = fs::read_dir(dir).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(&pred)
                    .unwrap_or(false)
        })
        .collect();
    matches.sort();
    matches.into_iter().next()
}

fn dir_size_mb(dir: &Path) -> f64 {
    let bytes = dir_size_bytes(dir);
    ((bytes as f64 / 1_048_576.0) * 10.0).round() / 10.0
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .map(|e| {
            let path = e.path();
            if path.is_dir() {
                dir_size_bytes(&path)
            } else {
                e.metadata().map(|m| m.len()).unwrap_or(0)
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn asr_profiles_resolve_isolated_subdirs_and_audit_clean_room_rules() {
        let dir = std::env::temp_dir().join(format!(
            "wyoming-one-models-{}",
            crate::speaker::now_unix_ms()
        ));
        let asr_root = dir.join("asr");
        let sv_dir = asr_root.join("sensevoice");
        let pk_dir = asr_root.join("parakeet");
        fs::create_dir_all(&sv_dir).expect("mkdir sensevoice");
        fs::create_dir_all(&pk_dir).expect("mkdir parakeet");

        // Legacy root Whisper files remain resolved for the default profile.
        fs::write(asr_root.join("tiny-encoder.int8.onnx"), b"wenc").expect("wenc");
        fs::write(asr_root.join("tiny-decoder.int8.onnx"), b"wdec").expect("wdec");
        fs::write(asr_root.join("tiny-tokens.txt"), b"tok").expect("wtok");

        fs::write(sv_dir.join("model.int8.onnx"), b"sv").expect("sv");
        fs::write(sv_dir.join("tokens.txt"), b"tok").expect("svtok");

        fs::write(pk_dir.join("encoder.int8.onnx"), b"penc").expect("penc");
        fs::write(pk_dir.join("decoder.int8.onnx"), b"pdec").expect("pdec");
        fs::write(pk_dir.join("joiner.int8.onnx"), b"pjoin").expect("pjoin");
        fs::write(pk_dir.join("tokens.txt"), b"tok").expect("ptok");

        assert!(matches!(
            resolve_asr_files_for_profile(&dir, AsrProfile::Whisper),
            Some(AsrModelFiles::Whisper { .. })
        ));
        assert!(matches!(
            resolve_asr_files_for_profile(&dir, AsrProfile::SenseVoice),
            Some(AsrModelFiles::SenseVoice { .. })
        ));
        assert!(matches!(
            resolve_asr_files_for_profile(&dir, AsrProfile::Parakeet),
            Some(AsrModelFiles::ParakeetTdt { .. })
        ));

        // Manifest swapping keeps TTS/Speaker/VAD shared while replacing only ASR files.
        let sv_artifacts = artifacts_for_profile(AsrProfile::SenseVoice);
        assert!(sv_artifacts
            .iter()
            .any(|a| a.rel_path == "asr/sensevoice/model.int8.onnx"));
        assert!(sv_artifacts
            .iter()
            .all(|a| !a.rel_path.contains("tiny-encoder")));
        assert!(sv_artifacts
            .iter()
            .any(|a| a.rel_path == "tts/model.int8.onnx"));

        let pk_audit = audit_models_for_profile(&dir, AsrProfile::Parakeet);
        let asr_slot = pk_audit.iter().find(|i| i.slot == "asr").expect("asr slot");
        assert!(asr_slot.present);
        assert_eq!(asr_slot.license, "CC-BY-4.0");
        assert!(asr_slot.model_name.contains("parakeet"));

        // Profile parser and prohibited NC-ND scanner.
        assert_eq!(
            AsrProfile::from_str("sense-voice").unwrap(),
            AsrProfile::SenseVoice
        );
        assert_eq!(
            AsrProfile::from_str("parakeet-tdt").unwrap(),
            AsrProfile::Parakeet
        );
        assert!(AsrProfile::from_str("st-cmds").is_err());
        assert!(is_prohibited_model_name("sherpa-st-cmds-int8.onnx"));
        assert!(is_prohibited_model_name("ramc-speaker.onnx"));
        assert!(!is_prohibited_model_name("nemo_en_titanet_small.onnx"));

        let _ = fs::remove_dir_all(&dir);
    }
}
