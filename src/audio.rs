use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

/// Standard sample rate expected by Wyoming ASR, Voice Support `:10900`, and ONNX audio frontends.
pub const TARGET_SAMPLE_RATE: u32 = 16_000;
/// 16-bit mono PCM takes 2 bytes per sample.
pub const PCM16_WIDTH_BYTES: u16 = 2;
pub const MONO_CHANNELS: u16 = 1;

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

/// Reads an uncompressed PCM16 or IEEE float32 WAV file and returns 16 kHz mono f32 samples.
pub fn read_wav_16k_mono(path: &Path) -> io::Result<Vec<f32>> {
    let mut data = Vec::new();
    File::open(path)?.read_to_end(&mut data)?;
    decode_wav_bytes_to_16k_mono(&data)
}

/// Decodes an in-memory RIFF/WAVE payload into 16 kHz mono f32 samples.
pub fn decode_wav_bytes_to_16k_mono(data: &[u8]) -> io::Result<Vec<f32>> {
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
    Ok(resample_linear(&mono, sample_rate, TARGET_SAMPLE_RATE))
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
    }
}
