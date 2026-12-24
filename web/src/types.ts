export type SpeakerRole = 'admin' | 'member' | 'child' | 'guest';

export interface StageTiming {
  stage: string;
  start_ms: number;
  duration_ms: number;
  status: 'ok' | 'rejected' | 'skipped' | 'error';
  detail?: string | null;
}

export interface UtteranceTrace {
  id: string;
  timestamp_ms: number;
  protocol: string;
  satellite_id?: string | null;
  transcript?: string | null;
  speaker_name?: string | null;
  speaker_role?: SpeakerRole | null;
  speaker_score?: number | null;
  verdict: string;
  rejection_reason?: string | null;
  stages: StageTiming[];
  total_ms: number;
  waveform: number[];
  rss_mb?: number | null;
}

export interface WaterfallSummary {
  total_traces: number;
  blocked_traces: number;
  p50_total_ms: number;
  p95_total_ms: number;
  avg_stage_ms: Record<string, number>;
}

export interface ModelAuditItem {
  slot: string;
  model_name: string;
  license: string;
  optional: boolean;
  present: boolean;
  path: string;
  total_mb: number;
}

export interface StatusResponse {
  name: string;
  version: string;
  wyoming_port: number;
  voice_support_port: number;
  hud_port: number;
  asr_profile: 'whisper' | 'sensevoice' | 'parakeet';
  no_speech_grace_ms: number;
  openai_api: boolean;
  speaker_threshold: number;
  speaker_count: number;
  rss_mb?: number | null;
  semantic_turn_enabled: boolean;
  semantic_turn_onnx_loaded: boolean;
  semantic_turn_threshold: number;
  semantic_turn_grace_ms: number;
  models: ModelAuditItem[];
  summary: WaterfallSummary;
}

export interface VerboseSpeakerInfo {
  name: string;
  role: SpeakerRole;
  score: number;
  threshold: number;
  authorized: boolean;
  blocked_reason?: string | null;
  refusal_text?: string | null;
}

export interface VerboseTranscription {
  task: string;
  language: string;
  duration: number;
  text: string;
  speaker?: VerboseSpeakerInfo | null;
  stages: StageTiming[];
  total_ms: number;
  waveform: number[];
}

export interface PlaygroundResult {
  transcript: string;
  durationSec: number;
  speaker: VerboseSpeakerInfo | null;
  ttsUrl: string | null;
  ttsTtfbMs: number | null;
  stages: StageTiming[];
  totalMs: number;
  waveform: number[];
  error?: string | null;
}

export interface SpeakerSummary {
  id: string;
  name: string;
  role: SpeakerRole;
  embedding_dim: number;
  sample_count: number;
  enrolled_at_ms: number;
}

export interface SpeakerMatch {
  speaker_id?: string | null;
  speaker_name: string;
  role: SpeakerRole;
  score: number;
  threshold: number;
}
