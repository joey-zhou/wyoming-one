const TARGET_SAMPLE_RATE = 16000;

export interface MicRecordingHandle {
  stop: () => Promise<Blob>;
}

/**
 * Captures mono audio from the browser microphone and encodes a clean 16 kHz 16-bit PCM WAV Blob.
 * Emits normalized RMS level `[0, 1]` via `onLevel` for live meter rendering.
 */
export async function startMicWavRecording(
  onLevel: (level: number) => void,
): Promise<MicRecordingHandle> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      'Microphone API unavailable in this browser context. Use localhost/HTTPS or upload a WAV file.',
    );
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });

  const ctx = new AudioContext();
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(4096, 1, 1);
  const chunks: Float32Array[] = [];

  processor.onaudioprocess = (event: AudioProcessingEvent) => {
    const input = event.inputBuffer.getChannelData(0);
    const copy = new Float32Array(input.length);
    copy.set(input);
    chunks.push(copy);

    let sumSq = 0;
    for (let i = 0; i < input.length; i += 1) {
      sumSq += input[i] * input[i];
    }
    const rms = Math.sqrt(sumSq / Math.max(input.length, 1));
    onLevel(Math.min(1, rms * 4.5));
  };

  source.connect(processor);
  processor.connect(ctx.destination);

  let stopped = false;
  return {
    stop: async () => {
      if (stopped) {
        return encodeWav16k(new Float32Array(0));
      }
      stopped = true;
      processor.disconnect();
      source.disconnect();
      stream.getTracks().forEach((t) => t.stop());
      const srcRate = ctx.sampleRate;
      await ctx.close();
      onLevel(0);

      const merged = concatFloat32(chunks);
      const resampled = resampleTo16k(merged, srcRate);
      return encodeWav16k(resampled);
    },
  };
}

function concatFloat32(chunks: Float32Array[]): Float32Array {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Float32Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.length;
  }
  return out;
}

function resampleTo16k(samples: Float32Array, srcRate: number): Float32Array {
  if (!samples.length || srcRate === TARGET_SAMPLE_RATE) {
    return samples;
  }
  const ratio = srcRate / TARGET_SAMPLE_RATE;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  const last = samples.length - 1;
  for (let i = 0; i < outLen; i += 1) {
    const pos = i * ratio;
    const idx = Math.min(Math.floor(pos), last);
    const next = Math.min(idx + 1, last);
    const frac = pos - idx;
    out[i] = samples[idx] * (1 - frac) + samples[next] * frac;
  }
  return out;
}

function encodeWav16k(samples: Float32Array): Blob {
  const dataLen = samples.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const view = new DataView(buf);

  writeAscii(view, 0, 'RIFF');
  view.setUint32(4, 36 + dataLen, true);
  writeAscii(view, 8, 'WAVE');
  writeAscii(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, TARGET_SAMPLE_RATE, true);
  view.setUint32(28, TARGET_SAMPLE_RATE * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeAscii(view, 36, 'data');
  view.setUint32(40, dataLen, true);

  let offset = 44;
  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, Math.round(clamped * 32767), true);
    offset += 2;
  }
  return new Blob([buf], { type: 'audio/wav' });
}

function writeAscii(view: DataView, offset: number, text: string) {
  for (let i = 0; i < text.length; i += 1) {
    view.setUint8(offset + i, text.charCodeAt(i));
  }
}
