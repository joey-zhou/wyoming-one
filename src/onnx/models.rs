use std::env;
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;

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

/// Prohibited non-commercial model identifiers rejected by clean-room verification.
const PROHIBITED_NC_PATTERNS: &[&str] = &["st-cmds", "st_cmds", "ramc", "3dspeaker", "cn-celeb"];

/// Resolved ASR model files inside `models/asr/`.
#[derive(Debug, Clone)]
pub enum AsrModelFiles {
    Whisper {
        encoder: PathBuf,
        decoder: PathBuf,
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

/// Inspects `models_dir` and returns discovered ASR files, preferring int8 quantized weights.
pub fn resolve_asr_files(models_dir: &Path) -> Option<AsrModelFiles> {
    let dir = models_dir.join("asr");
    if !dir.is_dir() {
        return None;
    }

    let tokens = find_file(&dir, &["tiny-tokens.txt", "tokens.txt"])?;

    // Whisper int8 / fp32
    if let (Some(encoder), Some(decoder)) = (
        find_matching(&dir, |n| n.contains("encoder") && n.ends_with(".int8.onnx"))
            .or_else(|| find_matching(&dir, |n| n.contains("encoder") && n.ends_with(".onnx"))),
        find_matching(&dir, |n| n.contains("decoder") && n.ends_with(".int8.onnx"))
            .or_else(|| find_matching(&dir, |n| n.contains("decoder") && n.ends_with(".onnx"))),
    ) {
        if let Some(joiner) =
            find_matching(&dir, |n| n.contains("joiner") && n.ends_with(".int8.onnx"))
                .or_else(|| find_matching(&dir, |n| n.contains("joiner") && n.ends_with(".onnx")))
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
    if let Some(model) = find_file(&dir, &["model.int8.onnx", "model.onnx"]) {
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

/// Audits clean-room model slots (4 required `1+1+1`+VAD + 1 optional semantic turn slot).
pub fn audit_models(models_dir: &Path) -> Vec<ModelAuditItem> {
    let asr = resolve_asr_files(models_dir);
    let tts = resolve_kokoro_files(models_dir);
    let spk = resolve_speaker_model(models_dir);
    let vad = resolve_vad_model(models_dir);
    let turn = resolve_turn_model(models_dir);

    vec![
        ModelAuditItem {
            slot: "asr",
            model_name: match asr {
                Some(AsrModelFiles::StreamingTransducer { .. }) => {
                    "sherpa-onnx-streaming-zipformer"
                }
                Some(AsrModelFiles::StreamingZipformerCtc { .. }) => {
                    "sherpa-onnx-streaming-zipformer-ctc"
                }
                _ => "sherpa-onnx-whisper-tiny-int8",
            },
            license: match asr {
                Some(AsrModelFiles::Whisper { .. }) | None => "MIT",
                _ => "Apache-2.0",
            },
            optional: false,
            present: asr.is_some(),
            path: models_dir.join("asr").display().to_string(),
            total_mb: dir_size_mb(&models_dir.join("asr")),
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

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(15))
        .timeout_read(std::time::Duration::from_secs(120))
        .user_agent("wyoming-one/0.1.0")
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

/// Downloads all missing Clean-Room ONNX artifacts into `models_dir` atomically.
pub fn pull_clean_room_models(models_dir: &Path) -> io::Result<()> {
    let hf_base = env::var("WYOMING_ONE_HF_ENDPOINT")
        .or_else(|_| env::var("HF_ENDPOINT"))
        .unwrap_or_else(|_| "https://huggingface.co".to_string());
    let hf_base = hf_base.trim_end_matches('/');

    let agent = ureq::AgentBuilder::new()
        .timeout_connect(std::time::Duration::from_secs(15))
        .timeout_read(std::time::Duration::from_secs(180))
        .user_agent("wyoming-one/0.1.0")
        .build();

    for item in CLEAN_ROOM_ARTIFACTS {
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
    let Ok(entries) = fs::read_dir(dir) else {
        return 0.0;
    };
    let bytes: u64 = entries
        .flatten()
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum();
    ((bytes as f64 / 1_048_576.0) * 10.0).round() / 10.0
}
