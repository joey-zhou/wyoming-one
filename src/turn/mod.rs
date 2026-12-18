use std::collections::HashMap;
use std::fs;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use tract_onnx::prelude::*;
use tract_onnx::tract_hir::infer::Factoid;

use crate::audio::{rms_energy, TARGET_SAMPLE_RATE};
use crate::onnx::models::resolve_turn_model;

const DEFAULT_AUDIO_WINDOW_SAMPLES: usize = (TARGET_SAMPLE_RATE as usize) * 4;
const DEFAULT_MAX_TOKENS: usize = 64;

/// Inference backend used by [`SemanticTurnDetector`] for a turn-completion check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnBackend {
    OnnxAudio,
    OnnxText,
    ProsodicFallback,
}

impl TurnBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OnnxAudio => "onnx_audio",
            Self::OnnxText => "onnx_text",
            Self::ProsodicFallback => "prosodic_fallback",
        }
    }
}

/// Decision returned when evaluating whether a speaker finished their turn or paused mid-utterance.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TurnPrediction {
    pub complete_prob: f32,
    pub threshold: f32,
    pub is_complete: bool,
    pub backend: TurnBackend,
    pub latency_ms: u64,
}

#[derive(Debug, Default, Deserialize)]
struct TurnModelMeta {
    #[serde(default)]
    output_is_probability: bool,
    #[serde(default)]
    audio_window_samples: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
}

type RunnablePlan = SimplePlan<TypedFact, Box<dyn TypedOp>, Graph<TypedFact, Box<dyn TypedOp>>>;

enum LoadedTurnOnnx {
    Audio {
        plan: RunnablePlan,
        window_samples: usize,
        output_is_probability: bool,
    },
    Text {
        plan: RunnablePlan,
        vocab: HashMap<String, i64>,
        max_tokens: usize,
        has_attention_mask: bool,
        output_is_probability: bool,
    },
}

/// Optional Clean-Room semantic end-of-turn detector targeting `joey-zhou/openturn-zh-onnx`
/// (Apache-2.0) via pure-Rust `tract-onnx`, avoiding premature VAD cutoffs during mid-utterance pauses.
pub struct SemanticTurnDetector {
    enabled: bool,
    threshold: f32,
    grace_ms: u64,
    models_dir: PathBuf,
    loaded: Mutex<Option<LoadedTurnOnnx>>,
    attempted_load: Mutex<bool>,
}

impl SemanticTurnDetector {
    pub fn new(enabled: bool, threshold: f32, grace_ms: u64, models_dir: PathBuf) -> Self {
        Self {
            enabled,
            threshold: threshold.clamp(0.1, 0.95),
            grace_ms: grace_ms.clamp(200, 4_000),
            models_dir,
            loaded: Mutex::new(None),
            attempted_load: Mutex::new(false),
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    pub fn grace_ms(&self) -> u64 {
        self.grace_ms
    }

    pub fn has_onnx_model(&self) -> bool {
        resolve_turn_model(&self.models_dir).is_some()
    }

    /// Evaluates end-of-turn probability from trailing 16 kHz audio and optional partial transcript.
    pub fn predict(&self, samples_16k: &[f32], partial_text: Option<&str>) -> TurnPrediction {
        let t0 = Instant::now();
        self.ensure_loaded();

        let guard = self.loaded.lock().expect("turn detector lock poisoned");
        if let Some(model) = guard.as_ref() {
            let res = match model {
                LoadedTurnOnnx::Audio {
                    plan,
                    window_samples,
                    output_is_probability,
                } => run_audio_onnx(plan, samples_16k, *window_samples, *output_is_probability)
                    .map(|p| (p, TurnBackend::OnnxAudio)),
                LoadedTurnOnnx::Text {
                    plan,
                    vocab,
                    max_tokens,
                    has_attention_mask,
                    output_is_probability,
                } => {
                    if let Some(text) = partial_text.filter(|t| !t.trim().is_empty()) {
                        run_text_onnx(
                            plan,
                            vocab,
                            text,
                            *max_tokens,
                            *has_attention_mask,
                            *output_is_probability,
                        )
                        .map(|p| (p, TurnBackend::OnnxText))
                    } else {
                        Ok((
                            prosodic_complete_probability(samples_16k),
                            TurnBackend::ProsodicFallback,
                        ))
                    }
                }
            };

            match res {
                Ok((prob, backend)) => {
                    let complete_prob = prob.clamp(0.0, 1.0);
                    return TurnPrediction {
                        complete_prob,
                        threshold: self.threshold,
                        is_complete: complete_prob >= self.threshold,
                        backend,
                        latency_ms: t0.elapsed().as_millis() as u64,
                    };
                }
                Err(err) => {
                    warn!(%err, "semantic turn ONNX inference failed; falling back to prosodic estimator");
                }
            }
        }
        drop(guard);

        let complete_prob = prosodic_complete_probability(samples_16k);
        TurnPrediction {
            complete_prob,
            threshold: self.threshold,
            is_complete: complete_prob >= self.threshold,
            backend: TurnBackend::ProsodicFallback,
            latency_ms: t0.elapsed().as_millis() as u64,
        }
    }

    fn ensure_loaded(&self) {
        let mut attempted = self
            .attempted_load
            .lock()
            .expect("turn load flag lock poisoned");
        if *attempted {
            return;
        }
        *attempted = true;

        let Some(model_path) = resolve_turn_model(&self.models_dir) else {
            return;
        };
        let meta = load_model_meta(&model_path);
        match load_turn_onnx_from_path(&model_path, &meta) {
            Ok(loaded) => {
                let kind = match &loaded {
                    LoadedTurnOnnx::Audio { .. } => "audio",
                    LoadedTurnOnnx::Text { .. } => "text",
                };
                info!(
                    model = %model_path.display(),
                    kind,
                    "loaded Clean-Room semantic end-of-turn ONNX model"
                );
                *self.loaded.lock().expect("turn detector lock poisoned") = Some(loaded);
            }
            Err(err) => {
                warn!(
                    model = %model_path.display(),
                    %err,
                    "failed to load semantic turn ONNX model; using prosodic fallback"
                );
            }
        }
    }
}

/// Pure acoustic/prosodic turn-completion estimator used when `openturn-zh-onnx` weights are not installed.
/// Short fragments with sustained or rising trailing energy receive lower completion probability so
/// mid-utterance hesitation pauses trigger the bounded grace window instead of premature truncation.
pub fn prosodic_complete_probability(samples_16k: &[f32]) -> f32 {
    if samples_16k.is_empty() {
        return 1.0;
    }
    let duration_sec = samples_16k.len() as f32 / TARGET_SAMPLE_RATE as f32;
    let frame_len = 320usize; // 20ms frames at 16 kHz
    let energies: Vec<f32> = samples_16k
        .chunks(frame_len)
        .filter(|c| !c.is_empty())
        .map(rms_energy)
        .collect();
    if energies.len() < 4 {
        return 0.35;
    }

    // Trim trailing silence frames to inspect the prosodic energy contour at the end of speech.
    let peak = energies.iter().copied().fold(0.0_f32, f32::max).max(1e-4);
    let voice_floor = (peak * 0.12).max(0.01);
    let last_voiced = energies
        .iter()
        .rposition(|&e| e >= voice_floor)
        .unwrap_or(energies.len().saturating_sub(1));
    let voiced_slice = &energies[..=last_voiced];
    let voiced_frames = voiced_slice.iter().filter(|&&e| e >= voice_floor).count();
    let voiced_sec = voiced_frames as f32 * 0.02;

    // Compare final 160ms of speech energy against preceding 320ms to detect falling final cadence.
    let tail_n = 8.min(voiced_slice.len());
    let tail_start = voiced_slice.len().saturating_sub(tail_n);
    let prev_start = tail_start.saturating_sub(16);
    let tail_rms = mean(&voiced_slice[tail_start..]);
    let prev_rms = if prev_start < tail_start {
        mean(&voiced_slice[prev_start..tail_start]).max(1e-4)
    } else {
        tail_rms.max(1e-4)
    };
    let decay_ratio = (tail_rms / prev_rms).clamp(0.0, 2.0);

    // Combine utterance completeness cues smoothly into [0.05, 0.96].
    let mut score = 0.25_f32;
    score += (voiced_sec / 1.4).min(1.0) * 0.45;
    if decay_ratio < 0.78 {
        // Natural phrase-final energy fall indicates completed clause.
        score += 0.22;
    } else if decay_ratio > 1.05 {
        // Sustained or rising intonation on trailing syllables indicates mid-sentence hesitation.
        score -= 0.18;
    }
    if duration_sec < 0.55 {
        score -= 0.15;
    }
    score.clamp(0.05, 0.96)
}

fn mean(vals: &[f32]) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    vals.iter().sum::<f32>() / vals.len() as f32
}

fn load_model_meta(model_path: &Path) -> TurnModelMeta {
    let Some(dir) = model_path.parent() else {
        return TurnModelMeta::default();
    };
    let meta_path = dir.join("config.json");
    fs::read_to_string(meta_path)
        .ok()
        .and_then(|raw| serde_json::from_str(&raw).ok())
        .unwrap_or_default()
}

fn load_turn_onnx_from_path(path: &Path, meta: &TurnModelMeta) -> TractResult<LoadedTurnOnnx> {
    let bytes = fs::read(path)?;
    let vocab_path = path.parent().and_then(|d| {
        ["vocab.txt", "tokens.txt"]
            .iter()
            .map(|n| d.join(n))
            .find(|p| p.is_file())
    });
    let vocab = vocab_path
        .as_deref()
        .and_then(|p| load_vocab(p).ok())
        .unwrap_or_default();
    load_turn_onnx_from_bytes(&bytes, meta, vocab)
}

fn load_turn_onnx_from_bytes(
    bytes: &[u8],
    meta: &TurnModelMeta,
    vocab: HashMap<String, i64>,
) -> TractResult<LoadedTurnOnnx> {
    let mut cursor = Cursor::new(bytes);
    let mut model = tract_onnx::onnx().model_for_read(&mut cursor)?;
    let input_count = model.inputs.len();
    let input0_dt = model
        .input_fact(0)
        .ok()
        .and_then(|f| f.datum_type.concretize())
        .unwrap_or(DatumType::F32);

    if matches!(input0_dt, DatumType::I64 | DatumType::I32) {
        let max_tokens = meta.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS).clamp(8, 256);
        model.set_input_fact(0, InferenceFact::dt_shape(input0_dt, tvec!(1, max_tokens)))?;
        let has_attention_mask = input_count >= 2;
        if has_attention_mask {
            let dt1 = model
                .input_fact(1)
                .ok()
                .and_then(|f| f.datum_type.concretize())
                .unwrap_or(input0_dt);
            model.set_input_fact(1, InferenceFact::dt_shape(dt1, tvec!(1, max_tokens)))?;
        }
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(LoadedTurnOnnx::Text {
            plan,
            vocab,
            max_tokens,
            has_attention_mask,
            output_is_probability: meta.output_is_probability,
        })
    } else {
        let concrete_len = model
            .input_fact(0)
            .ok()
            .and_then(|f| f.shape.concretize())
            .and_then(|dims| {
                dims.last()
                    .and_then(|d| d.to_i64().ok())
                    .and_then(|v| usize::try_from(v).ok())
            })
            .filter(|&n| n > 0);
        let window_samples = meta
            .audio_window_samples
            .or(concrete_len)
            .unwrap_or(DEFAULT_AUDIO_WINDOW_SAMPLES);
        model.set_input_fact(0, f32::fact([1, window_samples]).into())?;
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(LoadedTurnOnnx::Audio {
            plan,
            window_samples,
            output_is_probability: meta.output_is_probability,
        })
    }
}

fn run_audio_onnx(
    plan: &RunnablePlan,
    samples_16k: &[f32],
    window_samples: usize,
    output_is_probability: bool,
) -> TractResult<f32> {
    // Left-pad or keep the trailing window so the end-of-turn boundary stays aligned at the tail.
    let mut buf = vec![0.0_f32; window_samples];
    if samples_16k.len() >= window_samples {
        let start = samples_16k.len() - window_samples;
        buf.copy_from_slice(&samples_16k[start..]);
    } else {
        let offset = window_samples - samples_16k.len();
        buf[offset..].copy_from_slice(samples_16k);
    }
    let input = tract_ndarray::Array2::from_shape_vec((1, window_samples), buf)?.into_tensor();
    let outputs = plan.run(tvec!(input.into()))?;
    extract_complete_prob(&outputs[0], output_is_probability)
}

fn run_text_onnx(
    plan: &RunnablePlan,
    vocab: &HashMap<String, i64>,
    text: &str,
    max_tokens: usize,
    has_attention_mask: bool,
    output_is_probability: bool,
) -> TractResult<f32> {
    let (ids, mask) = tokenize_turn_text(text, vocab, max_tokens);
    let ids_tensor = tract_ndarray::Array2::from_shape_vec((1, max_tokens), ids)?.into_tensor();
    let outputs = if has_attention_mask {
        let mask_tensor =
            tract_ndarray::Array2::from_shape_vec((1, max_tokens), mask)?.into_tensor();
        plan.run(tvec!(ids_tensor.into(), mask_tensor.into()))?
    } else {
        plan.run(tvec!(ids_tensor.into()))?
    };
    extract_complete_prob(&outputs[0], output_is_probability)
}

/// Converts 1-class logit or 2-class `[incomplete, complete]` logits into a completion probability.
fn extract_complete_prob(tensor: &Tensor, output_is_probability: bool) -> TractResult<f32> {
    let slice = tensor.as_slice::<f32>()?;
    if slice.is_empty() {
        return Ok(0.5);
    }
    if slice.len() == 1 {
        let v = slice[0];
        return Ok(if output_is_probability { v } else { sigmoid(v) }.clamp(0.0, 1.0));
    }
    let a = slice[0];
    let b = slice[1];
    if output_is_probability || (a >= 0.0 && b >= 0.0 && ((a + b) - 1.0).abs() < 1e-3) {
        return Ok(b.clamp(0.0, 1.0));
    }
    // Numerically stable 2-class softmax returning P(complete).
    let max = a.max(b);
    let ea = (a - max).exp();
    let eb = (b - max).exp();
    Ok((eb / (ea + eb)).clamp(0.0, 1.0))
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load_vocab(path: &Path) -> std::io::Result<HashMap<String, i64>> {
    let content = fs::read_to_string(path)?;
    let mut map = HashMap::new();
    for (idx, line) in content.lines().enumerate() {
        let token = line.trim();
        if !token.is_empty() {
            map.insert(token.to_string(), idx as i64);
        }
    }
    Ok(map)
}

/// Minimal BERT/WordPiece-compatible tokenizer supporting Chinese characters and ASCII words.
fn tokenize_turn_text(
    text: &str,
    vocab: &HashMap<String, i64>,
    max_tokens: usize,
) -> (Vec<i64>, Vec<i64>) {
    let cls_id = vocab.get("[CLS]").copied().unwrap_or(101);
    let sep_id = vocab.get("[SEP]").copied().unwrap_or(102);
    let unk_id = vocab.get("[UNK]").copied().unwrap_or(100);
    let pad_id = vocab.get("[PAD]").copied().unwrap_or(0);

    let mut ids = Vec::with_capacity(max_tokens);
    ids.push(cls_id);

    let mut ascii_word = String::new();
    let flush_ascii = |word: &mut String, out: &mut Vec<i64>| {
        if word.is_empty() || out.len() + 1 >= max_tokens {
            word.clear();
            return;
        }
        let lower = word.to_ascii_lowercase();
        let id = vocab.get(&lower).copied().unwrap_or(unk_id);
        out.push(id);
        word.clear();
    };

    for ch in text.chars() {
        if ids.len() + 1 >= max_tokens {
            break;
        }
        if ch.is_ascii_alphanumeric() {
            ascii_word.push(ch);
        } else {
            flush_ascii(&mut ascii_word, &mut ids);
            if !ch.is_whitespace() && ids.len() + 1 < max_tokens {
                let s = ch.to_string();
                let id = vocab.get(&s).copied().unwrap_or(unk_id);
                ids.push(id);
            }
        }
    }
    flush_ascii(&mut ascii_word, &mut ids);
    if ids.len() < max_tokens {
        ids.push(sep_id);
    }

    let active_len = ids.len();
    let mut mask = vec![1i64; active_len];
    ids.resize(max_tokens, pad_id);
    mask.resize(max_tokens, 0);
    (ids, mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prosodic_turn_estimator_holds_short_hesitation_and_completes_falling_utterance() {
        // Short 300ms rising hesitation fragment -> low completion probability (<0.55 => HOLD).
        let hesitation: Vec<f32> = (0..4800)
            .map(|i| {
                let env = 0.08 + 0.30 * (i as f32 / 4800.0);
                (i as f32 * 0.08).sin() * env
            })
            .collect();
        let p_hold = prosodic_complete_probability(&hesitation);
        assert!(
            p_hold < 0.55,
            "short rising hesitation should yield HOLD prob < 0.55, got {p_hold}"
        );

        // Longer 1.5s utterance with natural falling trailing energy -> high completion prob (>=0.55 => END).
        let complete: Vec<f32> = (0..24000)
            .map(|i| {
                let env = if i < 20000 { 0.35 } else { 0.12 };
                (i as f32 * 0.08).sin() * env
            })
            .collect();
        let p_end = prosodic_complete_probability(&complete);
        assert!(
            p_end >= 0.55,
            "completed falling utterance should yield END prob >= 0.55, got {p_end}"
        );
    }

    #[test]
    fn tract_onnx_runner_executes_real_onnx_graph_and_converts_logits() {
        // Build a minimal valid ONNX graph (ReduceMean over audio window [1, 16] -> scalar logit)
        // using protobuf wire encoding to verify real pure-Rust `tract-onnx` execution.
        let onnx_bytes = build_minimal_reduce_mean_onnx(16);
        let meta = TurnModelMeta {
            output_is_probability: false,
            audio_window_samples: Some(16),
            max_tokens: None,
        };
        let loaded = load_turn_onnx_from_bytes(&onnx_bytes, &meta, HashMap::new())
            .expect("load minimal ONNX graph");

        let LoadedTurnOnnx::Audio {
            plan,
            window_samples,
            output_is_probability,
        } = loaded
        else {
            panic!("expected audio ONNX backend");
        };

        // Positive mean (+3.0) -> sigmoid(+3.0) ~= 0.952 -> complete.
        let p_high = run_audio_onnx(&plan, &[3.0; 16], window_samples, output_is_probability)
            .expect("run high");
        assert!(p_high > 0.90, "expected p_high > 0.90, got {p_high}");

        // Negative mean (-3.0) -> sigmoid(-3.0) ~= 0.047 -> incomplete (HOLD).
        let p_low = run_audio_onnx(&plan, &[-3.0; 16], window_samples, output_is_probability)
            .expect("run low");
        assert!(p_low < 0.10, "expected p_low < 0.10, got {p_low}");
    }

    /// Encodes a tiny valid ONNX ModelProto (ir_version=7, opset=11): `y = ReduceMean(x)`.
    fn build_minimal_reduce_mean_onnx(len: i64) -> Vec<u8> {
        fn varint(mut v: u64, out: &mut Vec<u8>) {
            loop {
                let mut byte = (v & 0x7F) as u8;
                v >>= 7;
                if v != 0 {
                    byte |= 0x80;
                }
                out.push(byte);
                if v == 0 {
                    break;
                }
            }
        }
        fn field_varint(field: u32, v: u64, out: &mut Vec<u8>) {
            varint((field as u64) << 3, out);
            varint(v, out);
        }
        fn field_bytes(field: u32, data: &[u8], out: &mut Vec<u8>) {
            varint(((field as u64) << 3) | 2, out);
            varint(data.len() as u64, out);
            out.extend_from_slice(data);
        }
        fn value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
            let mut shape = Vec::new();
            for &d in dims {
                let mut dim = Vec::new();
                field_varint(1, d as u64, &mut dim);
                field_bytes(1, &dim, &mut shape);
            }
            let mut tensor_type = Vec::new();
            field_varint(1, 1, &mut tensor_type); // FLOAT
            field_bytes(2, &shape, &mut tensor_type);
            let mut type_proto = Vec::new();
            field_bytes(1, &tensor_type, &mut type_proto);
            let mut vi = Vec::new();
            field_bytes(1, name.as_bytes(), &mut vi);
            field_bytes(2, &type_proto, &mut vi);
            vi
        }

        // NodeProto: ReduceMean(x) -> y with keepdims=0
        let mut attr = Vec::new();
        field_bytes(1, b"keepdims", &mut attr);
        field_varint(3, 0, &mut attr); // i = 0
        field_varint(20, 2, &mut attr); // type = INT

        let mut node = Vec::new();
        field_bytes(1, b"x", &mut node);
        field_bytes(2, b"y", &mut node);
        field_bytes(4, b"ReduceMean", &mut node);
        field_bytes(5, &attr, &mut node);

        let mut graph = Vec::new();
        field_bytes(1, &node, &mut graph);
        field_bytes(2, b"test_turn", &mut graph);
        field_bytes(11, &value_info_f32("x", &[1, len]), &mut graph);
        field_bytes(12, &value_info_f32("y", &[]), &mut graph);

        let mut opset = Vec::new();
        field_varint(2, 11, &mut opset);

        let mut model = Vec::new();
        field_varint(1, 7, &mut model); // ir_version = 7
        field_bytes(7, &graph, &mut model);
        field_bytes(8, &opset, &mut model);
        model
    }
}
