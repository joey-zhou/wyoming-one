use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Standard sample rate expected by Wyoming ASR, Voice Support `:10900`, and ONNX audio frontends.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
/// Valid PCM sample rate bounds accepted from network clients and WAV headers.
pub const MIN_SAMPLE_RATE: u32 = 8_000;
pub const MAX_SAMPLE_RATE: u32 = 96_000;
/// 16-bit mono PCM takes 2 bytes per sample.
pub const PCM16_WIDTH_BYTES: u16 = 2;
pub const MONO_CHANNELS: u16 = 1;
/// Below this RMS floor audio is treated as silence to avoid amplifying background hiss.
pub const SILENCE_RMS_FLOOR: f32 = 0.002;
const SOFT_CLIP_KNEE: f32 = 0.85;

/// Output loudness normalization strategy applied to TTS speech and chime audio.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LoudnessMode {
    Off,
    #[default]
    Peak,
    Rms,
}

impl LoudnessMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Peak => "peak",
            Self::Rms => "rms",
        }
    }
}

impl fmt::Display for LoudnessMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for LoudnessMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "false" | "0" => Ok(Self::Off),
            "peak" => Ok(Self::Peak),
            "rms" => Ok(Self::Rms),
            other => Err(format!(
                "invalid loudness mode '{other}', expected one of: off, peak, rms"
            )),
        }
    }
}

/// Built-in synthesized earcon chime variants for wake confirmation and response cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ChimeKind {
    Wake,
    Response,
    Error,
}

impl ChimeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wake => "wake",
            Self::Response => "response",
            Self::Error => "error",
        }
    }
}

impl FromStr for ChimeKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "wake" | "awake" => Ok(Self::Wake),
            "response" | "done" | "tts" | "prompt" => Ok(Self::Response),
            "error" | "denied" | "blocked" => Ok(Self::Error),
            other => Err(format!(
                "invalid chime kind '{other}', expected one of: wake, response, error"
            )),
        }
    }
}

/// Quick signal sanity classification used for diagnostics and silent-input short-circuiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioHealth {
    Ok,
    Empty,
    InvalidSampleRate,
    Silent,
    Clipped,
}

/// Returns true when `rate` falls inside the supported PCM range (`8 kHz..=96 kHz`).
pub const fn is_valid_sample_rate(rate: u32) -> bool {
    rate >= MIN_SAMPLE_RATE && rate <= MAX_SAMPLE_RATE
}

/// Classifies sample rate validity, silence, and severe clipping for diagnostic reporting.
pub fn check_audio_health(samples: &[f32], sample_rate: u32) -> AudioHealth {
    if !is_valid_sample_rate(sample_rate) {
        return AudioHealth::InvalidSampleRate;
    }
    if samples.is_empty() {
        return AudioHealth::Empty;
    }
    let rms = rms_energy(samples);
    if rms < SILENCE_RMS_FLOOR {
        return AudioHealth::Silent;
    }
    let clipped = samples.iter().filter(|&&s| s.abs() >= 0.995).count();
    if clipped * 20 >= samples.len() {
        return AudioHealth::Clipped;
    }
    AudioHealth::Ok
}

/// Smooth soft-clipper keeping small signals linear and gently saturating peaks inside `(-1, 1)`.
pub fn soft_clip(x: f32) -> f32 {
    let abs = x.abs();
    if abs <= SOFT_CLIP_KNEE {
        return x;
    }
    let headroom = 1.0 - SOFT_CLIP_KNEE;
    let excess = (abs - SOFT_CLIP_KNEE) / headroom;
    (x.signum() * (SOFT_CLIP_KNEE + headroom * excess.tanh())).clamp(-1.0, 1.0)
}

/// Applies peak or RMS loudness normalization plus optional manual gain (dB) and soft-clipping.
/// Near-silent buffers skip automatic boost so background noise is never amplified.
pub fn normalize_loudness(
    samples: &[f32],
    mode: LoudnessMode,
    target_dbfs: f32,
    gain_db: f32,
    max_gain_db: f32,
) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }
    if mode == LoudnessMode::Off && gain_db.abs() < 1e-3 {
        return samples.to_vec();
    }

    let target_lin = db_to_linear(target_dbfs.clamp(-36.0, -0.1));
    let max_auto_lin = db_to_linear(max_gain_db.clamp(0.0, 30.0));
    let auto_gain = match mode {
        LoudnessMode::Off => 1.0,
        LoudnessMode::Peak => {
            let peak = samples.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
            if peak < SILENCE_RMS_FLOOR {
                1.0
            } else {
                (target_lin / peak).clamp(0.1, max_auto_lin)
            }
        }
        LoudnessMode::Rms => {
            let rms = rms_energy(samples);
            if rms < SILENCE_RMS_FLOOR {
                1.0
            } else {
                (target_lin / rms).clamp(0.1, max_auto_lin)
            }
        }
    };

    let manual_gain = db_to_linear(gain_db.clamp(-24.0, 24.0));
    let total_gain = auto_gain * manual_gain;
    samples.iter().map(|&s| soft_clip(s * total_gain)).collect()
}

/// Normalizes little-endian PCM16 mono bytes using the same soft-clipping loudness pipeline.
pub fn normalize_pcm16_le(
    pcm16_le: &[u8],
    mode: LoudnessMode,
    target_dbfs: f32,
    gain_db: f32,
    max_gain_db: f32,
) -> Vec<u8> {
    if pcm16_le.is_empty() || (mode == LoudnessMode::Off && gain_db.abs() < 1e-3) {
        return pcm16_le.to_vec();
    }
    let samples = pcm16_le_bytes_to_f32(pcm16_le);
    let out = normalize_loudness(&samples, mode, target_dbfs, gain_db, max_gain_db);
    f32_to_pcm16_le_bytes(&out)
}

fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// Synthesizes a click-free stereo-neutral mono earcon chime at `sample_rate`.
pub fn synthesize_chime(kind: ChimeKind, sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE);
    let tones: &[(f32, u64, f32)] = match kind {
        // Gentle rising fifth (C5 -> G5) for wake confirmation.
        ChimeKind::Wake => &[(523.25, 65, 0.30), (0.0, 18, 0.0), (783.99, 95, 0.34)],
        // Subtle prompt cue (D5 -> A5) before TTS playback.
        ChimeKind::Response => &[(587.33, 55, 0.24), (0.0, 15, 0.0), (880.0, 75, 0.26)],
        // Descending alert (F4 -> C4) for denied commands or pipeline errors.
        ChimeKind::Error => &[(349.23, 85, 0.32), (0.0, 25, 0.0), (261.63, 120, 0.30)],
    };

    let mut out = Vec::new();
    for &(freq, dur_ms, amp) in tones {
        let n = ((sr as u64) * dur_ms / 1000) as usize;
        if freq <= 0.0 || n == 0 {
            out.resize(out.len() + n, 0.0);
            continue;
        }
        // Apply 8ms cosine fade-in/fade-out envelope so tone boundaries never click.
        let fade = ((sr as usize) * 8 / 1000).max(1).min(n / 2);
        for i in 0..n {
            let phase = 2.0 * std::f32::consts::PI * freq * (i as f32) / (sr as f32);
            let env = if i < fade {
                0.5 * (1.0 - (std::f32::consts::PI * i as f32 / fade as f32).cos())
            } else if i >= n - fade {
                let rem = n - 1 - i;
                0.5 * (1.0 - (std::f32::consts::PI * rem as f32 / fade as f32).cos())
            } else {
                1.0
            };
            out.push((phase.sin() * amp * env).clamp(-1.0, 1.0));
        }
    }
    out
}

/// Loads a custom WAV chime (resampled to `target_rate`) or synthesizes the built-in chime,
/// then applies loudness normalization and soft clipping so earcons stay audible without clipping.
pub fn load_chime_pcm16(
    custom_path: Option<&Path>,
    kind: ChimeKind,
    target_rate: u32,
    mode: LoudnessMode,
    target_dbfs: f32,
    gain_db: f32,
) -> Result<Vec<u8>, String> {
    let raw = if let Some(path) = custom_path {
        read_wav_mono(path, target_rate)
            .map_err(|e| format!("failed to load custom chime '{}': {e}", path.display()))?
    } else {
        synthesize_chime(kind, target_rate)
    };
    let leveled = normalize_loudness(&raw, mode, target_dbfs, gain_db, 18.0);
    Ok(f32_to_pcm16_le_bytes(&leveled))
}

/// Converts little-endian signed 16-bit PCM bytes into normalized `[-1.0, 1.0]` f32 samples.
/// Trailing odd bytes (if a stream split mid-sample) are safely ignored.
pub fn pcm16_le_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for chunk in bytes.chunks_exact(2) {
        let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
        out.push(f32::from(sample) / 32768.0);
    }
    out
}

/// Converts normalized `[-1.0, 1.0]` f32 samples into little-endian signed 16-bit PCM bytes.
pub fn f32_to_pcm16_le_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        let scaled = (clamped * 32767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    out
}

/// Downmixes interleaved multi-channel audio to mono by averaging channels per frame.
pub fn to_mono(samples: &[f32], channels: u16) -> Vec<f32> {
    if channels <= 1 {
        return samples.to_vec();
    }
    let ch = usize::from(channels);
    let mut mono = Vec::with_capacity(samples.len() / ch);
    for frame in samples.chunks_exact(ch) {
        let sum: f32 = frame.iter().copied().sum();
        mono.push(sum / ch as f32);
    }
    mono
}

/// Resamples mono f32 audio from `src_rate` to `dst_rate`, applying a 3-tap low-pass
/// anti-aliasing prefilter before downsampling higher-rate streams into 16 kHz ASR features.
pub fn resample_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }
    let filtered: Vec<f32>;
    let src: &[f32] = if src_rate > dst_rate && samples.len() >= 3 {
        filtered = (0..samples.len())
            .map(|i| {
                let prev = samples[i.saturating_sub(1)];
                let cur = samples[i];
                let next = samples[(i + 1).min(samples.len() - 1)];
                0.25 * prev + 0.5 * cur + 0.25 * next
            })
            .collect();
        &filtered
    } else {
        samples
    };

    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((src.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last = src.len() - 1;
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(last);
        let next = (idx + 1).min(last);
        let frac = (pos - idx as f64) as f32;
        out.push(src[idx] * (1.0 - frac) + src[next] * frac);
    }
    out
}

/// Converts raw PCM bytes with arbitrary sample rate/width/channels into 16 kHz mono f32 samples.
pub fn decode_pcm_to_16k_mono(bytes: &[u8], rate: u32, width: u16, channels: u16) -> Vec<f32> {
    let raw = match width {
        2 => pcm16_le_bytes_to_f32(bytes),
        1 => bytes
            .iter()
            .map(|&b| (f32::from(b) - 128.0) / 128.0)
            .collect(),
        4 => bytes
            .chunks_exact(4)
            .map(|c| {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                (v as f64 / 2_147_483_648.0) as f32
            })
            .collect(),
        _ => pcm16_le_bytes_to_f32(bytes),
    };
    let mono = to_mono(&raw, channels);
    resample_linear(&mono, rate, TARGET_SAMPLE_RATE)
}

/// Computes root-mean-square energy of a sample slice in `[0.0, 1.0]`.
pub fn rms_energy(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = samples.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
    (sum_sq / samples.len() as f64).sqrt() as f32
}

/// Computes a compact peak-amplitude envelope (`bins` points in `[0.0, 1.0]`) for HUD waveform rendering.
pub fn waveform_peaks(samples: &[f32], bins: usize) -> Vec<f32> {
    if samples.is_empty() || bins == 0 {
        return Vec::new();
    }
    let step = (samples.len() as f64 / bins as f64).max(1.0);
    let mut peaks = Vec::with_capacity(bins);
    for i in 0..bins {
        let start = (i as f64 * step) as usize;
        if start >= samples.len() {
            break;
        }
        let end = (((i + 1) as f64 * step) as usize)
            .max(start + 1)
            .min(samples.len());
        let peak = samples[start..end]
            .iter()
            .fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        peaks.push((peak * 1000.0).round() / 1000.0);
    }
    peaks
}

/// Reads an uncompressed PCM16 or IEEE float32 WAV file and returns mono f32 samples at `dst_rate`.
pub fn read_wav_mono(path: &Path, dst_rate: u32) -> io::Result<Vec<f32>> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    decode_wav_bytes_to_mono(&data, dst_rate)
}

/// Reads an uncompressed PCM16 or IEEE float32 WAV file and returns 16 kHz mono f32 samples.
pub fn read_wav_16k_mono(path: &Path) -> io::Result<Vec<f32>> {
    read_wav_mono(path, TARGET_SAMPLE_RATE)
}

/// Decodes an in-memory RIFF/WAVE payload into 16 kHz mono f32 samples.
pub fn decode_wav_bytes_to_16k_mono(data: &[u8]) -> io::Result<Vec<f32>> {
    decode_wav_bytes_to_mono(data, TARGET_SAMPLE_RATE)
}

/// Decodes an in-memory RIFF/WAVE payload into mono f32 samples resampled to `dst_rate`.
pub fn decode_wav_bytes_to_mono(data: &[u8], dst_rate: u32) -> io::Result<Vec<f32>> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a valid RIFF/WAVE file",
        ));
    }
    let mut cursor = 12usize;
    let mut audio_format = 1u16;
    let mut channels = 1u16;
    let mut sample_rate = TARGET_SAMPLE_RATE;
    let mut bits_per_sample = 16u16;
    let mut pcm_data: Option<&[u8]> = None;

    while cursor + 8 <= data.len() {
        let chunk_id = &data[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes([
            data[cursor + 4],
            data[cursor + 5],
            data[cursor + 6],
            data[cursor + 7],
        ]) as usize;
        cursor += 8;
        let end = cursor.saturating_add(chunk_size).min(data.len());
        if chunk_id == b"fmt " && end - cursor >= 16 {
            audio_format = u16::from_le_bytes([data[cursor], data[cursor + 1]]);
            channels = u16::from_le_bytes([data[cursor + 2], data[cursor + 3]]);
            sample_rate = u32::from_le_bytes([
                data[cursor + 4],
                data[cursor + 5],
                data[cursor + 6],
                data[cursor + 7],
            ]);
            bits_per_sample = u16::from_le_bytes([data[cursor + 14], data[cursor + 15]]);
        } else if chunk_id == b"data" {
            pcm_data = Some(&data[cursor..end]);
            break;
        }
        // RIFF chunks are word-aligned (padded to even byte boundary).
        cursor = end + (chunk_size & 1);
    }

    if !is_valid_sample_rate(sample_rate) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported WAV sample rate {sample_rate} Hz"),
        ));
    }

    let raw = pcm_data
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "WAV file missing data chunk"))?;

    let samples = match (audio_format, bits_per_sample) {
        (1, 16) => pcm16_le_bytes_to_f32(raw),
        (3, 32) => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unsupported WAV format={audio_format} bits={bits_per_sample}"),
            ));
        }
    };
    let mono = to_mono(&samples, channels);
    Ok(resample_linear(&mono, sample_rate, dst_rate))
}

/// Encodes mono 16-bit PCM bytes into a standard RIFF/WAVE container.
pub fn encode_wav_pcm16(pcm16_le: &[u8], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm16_le.len() as u32;
    let byte_rate = sample_rate * u32::from(PCM16_WIDTH_BYTES) * u32::from(MONO_CHANNELS);
    let block_align = PCM16_WIDTH_BYTES * MONO_CHANNELS;
    let mut wav = Vec::with_capacity(44 + pcm16_le.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&MONO_CHANNELS.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(pcm16_le);
    wav
}

/// Converts PCM byte count at 16 kHz 16-bit mono into milliseconds.
pub const fn pcm16_16k_bytes_to_ms(bytes: usize) -> u64 {
    // 16000 samples/sec * 2 bytes/sample = 32 bytes/ms.
    (bytes as u64) / 32
}

/// Converts milliseconds at 16 kHz 16-bit mono into byte count.
pub const fn ms_to_pcm16_16k_bytes(ms: u64) -> usize {
    (ms as usize).saturating_mul(32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_roundtrip_and_wav_resample_preserve_signal_bounds() {
        let orig = vec![-1.0_f32, -0.5, 0.0, 0.5, 1.0];
        let bytes = f32_to_pcm16_le_bytes(&orig);
        let decoded = pcm16_le_bytes_to_f32(&bytes);
        assert_eq!(decoded.len(), orig.len());
        for (a, b) in orig.iter().zip(decoded.iter()) {
            assert!((a - b).abs() < 1e-3);
        }

        // Verify trailing odd byte is ignored safely.
        let mut odd = bytes.clone();
        odd.push(0xAB);
        assert_eq!(pcm16_le_bytes_to_f32(&odd).len(), orig.len());

        // Verify WAV encode -> decode + 24kHz -> 16kHz resample.
        let tone_24k: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let wav = encode_wav_pcm16(&f32_to_pcm16_le_bytes(&tone_24k), 24_000);
        let resampled = decode_wav_bytes_to_16k_mono(&wav).expect("decode wav");
        assert_eq!(resampled.len(), 1600);
        assert!(rms_energy(&resampled) > 0.2);

        // Verify peak/RMS loudness normalization boosts quiet audio without amplifying silence.
        let quiet: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.1).sin() * 0.08).collect();
        let peak_norm = normalize_loudness(&quiet, LoudnessMode::Peak, -1.5, 0.0, 18.0);
        let max_peak = peak_norm.iter().fold(0.0_f32, |a, &s| a.max(s.abs()));
        assert!(max_peak > 0.5 && max_peak < 1.0);

        let rms_norm = normalize_loudness(&quiet, LoudnessMode::Rms, -14.0, 3.0, 18.0);
        assert!(rms_energy(&rms_norm) > rms_energy(&quiet) * 2.0);
        assert!(rms_norm.iter().all(|&s| s.abs() < 1.0));

        let silent = vec![0.0005_f32; 800];
        let silent_out = normalize_loudness(&silent, LoudnessMode::Rms, -14.0, 0.0, 18.0);
        assert!((rms_energy(&silent_out) - rms_energy(&silent)).abs() < 1e-5);
        assert_eq!(check_audio_health(&silent, 16_000), AudioHealth::Silent);
        assert_eq!(
            check_audio_health(&quiet, 0),
            AudioHealth::InvalidSampleRate
        );

        // Verify soft clipper keeps extreme overs bounded while staying linear below knee.
        assert!((soft_clip(0.5) - 0.5).abs() < 1e-6);
        assert!(soft_clip(1.0) > 0.95 && soft_clip(1.0) < 1.0);
        assert!(soft_clip(8.0) > 0.99 && soft_clip(8.0) <= 1.0);
        assert!(soft_clip(-8.0) < -0.99 && soft_clip(-8.0) >= -1.0);

        // Verify synthesized chime and custom WAV chime resampling to 24 kHz.
        let wake_pcm =
            load_chime_pcm16(None, ChimeKind::Wake, 24_000, LoudnessMode::Peak, -3.0, 0.0)
                .expect("synth wake chime");
        assert!(wake_pcm.len() > 2400);
        assert_eq!(
            check_audio_health(&pcm16_le_bytes_to_f32(&wake_pcm), 24_000),
            AudioHealth::Ok
        );

        let chime_path = std::env::temp_dir().join(format!(
            "wyoming-one-chime-{}.wav",
            crate::speaker::now_unix_ms()
        ));
        std::fs::write(&chime_path, &wav).expect("write chime wav");
        let custom_pcm = load_chime_pcm16(
            Some(&chime_path),
            ChimeKind::Response,
            24_000,
            LoudnessMode::Peak,
            -2.0,
            0.0,
        )
        .expect("load custom chime");
        assert_eq!(custom_pcm.len(), tone_24k.len() * 2);
        let _ = std::fs::remove_file(&chime_path);
    }
}
