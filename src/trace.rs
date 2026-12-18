use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;

use crate::speaker::{now_unix_ms, SpeakerRole};

const MAX_RETAINED_TRACES: usize = 100;
const TRACE_CHANNEL_CAPACITY: usize = 64;

static TRACE_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StageStatus {
    Ok,
    Rejected,
    Skipped,
    Error,
}

/// One timed pipeline stage inside an utterance latency waterfall (`WakeVerify`, `SpeakerID`, `ASR`, `TTS`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StageTiming {
    pub stage: String,
    pub start_ms: u64,
    pub duration_ms: u64,
    pub status: StageStatus,
    pub detail: Option<String>,
}

/// Complete millisecond waterfall record emitted for each voice interaction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UtteranceTrace {
    pub id: String,
    pub timestamp_ms: u64,
    pub protocol: String,
    pub satellite_id: Option<String>,
    pub transcript: Option<String>,
    pub speaker_name: Option<String>,
    pub speaker_role: Option<SpeakerRole>,
    pub speaker_score: Option<f32>,
    pub verdict: String,
    pub rejection_reason: Option<String>,
    pub stages: Vec<StageTiming>,
    pub total_ms: u64,
    pub waveform: Vec<f32>,
    pub rss_mb: Option<f32>,
}

/// Aggregated waterfall statistics across recent retained traces.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterfallSummary {
    pub total_traces: usize,
    pub blocked_traces: usize,
    pub p50_total_ms: u64,
    pub p95_total_ms: u64,
    pub avg_stage_ms: BTreeMap<String, f64>,
}

/// Incremental builder that measures monotonic millisecond offsets per pipeline stage.
pub struct TraceBuilder {
    id: String,
    started_at: Instant,
    timestamp_ms: u64,
    protocol: String,
    satellite_id: Option<String>,
    transcript: Option<String>,
    speaker_name: Option<String>,
    speaker_role: Option<SpeakerRole>,
    speaker_score: Option<f32>,
    verdict: String,
    rejection_reason: Option<String>,
    stages: Vec<StageTiming>,
    waveform: Vec<f32>,
}

impl TraceBuilder {
    pub fn start(protocol: impl Into<String>, satellite_id: Option<String>) -> Self {
        let seq = TRACE_SEQ.fetch_add(1, Ordering::Relaxed);
        Self {
            id: format!("utt-{seq}"),
            started_at: Instant::now(),
            timestamp_ms: now_unix_ms(),
            protocol: protocol.into(),
            satellite_id,
            transcript: None,
            speaker_name: None,
            speaker_role: None,
            speaker_score: None,
            verdict: "OK".to_string(),
            rejection_reason: None,
            stages: Vec::with_capacity(4),
            waveform: Vec::new(),
        }
    }

    pub fn elapsed_ms(&self) -> u64 {
        self.started_at.elapsed().as_millis() as u64
    }

    pub fn push_stage(
        &mut self,
        stage: impl Into<String>,
        start_ms: u64,
        duration_ms: u64,
        status: StageStatus,
        detail: Option<String>,
    ) {
        self.stages.push(StageTiming {
            stage: stage.into(),
            start_ms,
            duration_ms,
            status,
            detail,
        });
    }

    pub fn set_transcript(&mut self, transcript: impl Into<String>) {
        self.transcript = Some(transcript.into());
    }

    pub fn set_speaker(&mut self, name: impl Into<String>, role: SpeakerRole, score: f32) {
        self.speaker_name = Some(name.into());
        self.speaker_role = Some(role);
        self.speaker_score = Some((score * 1000.0).round() / 1000.0);
    }

    pub fn set_verdict(&mut self, verdict: impl Into<String>, reason: Option<String>) {
        self.verdict = verdict.into();
        self.rejection_reason = reason;
    }

    pub fn set_waveform(&mut self, peaks: Vec<f32>) {
        self.waveform = peaks;
    }

    pub fn finish(self) -> UtteranceTrace {
        let stage_span_ms = self
            .stages
            .iter()
            .map(|s| s.start_ms.saturating_add(s.duration_ms))
            .max()
            .unwrap_or(0);
        let total_ms = self.started_at.elapsed().as_millis() as u64;
        UtteranceTrace {
            id: self.id,
            timestamp_ms: self.timestamp_ms,
            protocol: self.protocol,
            satellite_id: self.satellite_id,
            transcript: self.transcript,
            speaker_name: self.speaker_name,
            speaker_role: self.speaker_role,
            speaker_score: self.speaker_score,
            verdict: self.verdict,
            rejection_reason: self.rejection_reason,
            stages: self.stages,
            total_ms: total_ms.max(stage_span_ms),
            waveform: self.waveform,
            rss_mb: current_process_rss_mb(),
        }
    }
}

/// Bounded in-memory trace buffer and broadcast hub feeding the `:8090` Latency Waterfall HUD.
pub struct TraceHub {
    capacity: usize,
    traces: RwLock<VecDeque<UtteranceTrace>>,
    tx: broadcast::Sender<UtteranceTrace>,
}

impl Default for TraceHub {
    fn default() -> Self {
        Self::with_capacity(MAX_RETAINED_TRACES)
    }
}

impl TraceHub {
    pub fn with_capacity(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(TRACE_CHANNEL_CAPACITY);
        Self {
            capacity: capacity.max(1),
            traces: RwLock::new(VecDeque::with_capacity(capacity.max(1))),
            tx,
        }
    }

    pub fn record(&self, trace: UtteranceTrace) {
        {
            let mut guard = self.traces.write().expect("trace hub lock poisoned");
            if guard.len() >= self.capacity {
                guard.pop_front();
            }
            guard.push_back(trace.clone());
        }
        let _ = self.tx.send(trace);
    }

    /// Returns traces ordered newest-first for the HUD timeline.
    pub fn recent(&self) -> Vec<UtteranceTrace> {
        let guard = self.traces.read().expect("trace hub lock poisoned");
        guard.iter().rev().cloned().collect()
    }

    pub fn subscribe(&self) -> broadcast::Receiver<UtteranceTrace> {
        self.tx.subscribe()
    }

    pub fn summarize(&self) -> WaterfallSummary {
        let guard = self.traces.read().expect("trace hub lock poisoned");
        aggregate_waterfall(guard.iter())
    }
}

/// Pure aggregation function computing p50/p95 total latency, rejection counts, and per-stage averages.
pub fn aggregate_waterfall<'a>(
    traces: impl Iterator<Item = &'a UtteranceTrace>,
) -> WaterfallSummary {
    let mut totals = Vec::new();
    let mut blocked = 0usize;
    let mut stage_sums: BTreeMap<String, (u64, usize)> = BTreeMap::new();

    for t in traces {
        totals.push(t.total_ms);
        if t.verdict != "OK" {
            blocked += 1;
        }
        for s in &t.stages {
            let entry = stage_sums.entry(s.stage.clone()).or_insert((0, 0));
            entry.0 = entry.0.saturating_add(s.duration_ms);
            entry.1 += 1;
        }
    }

    totals.sort_unstable();
    let p50_total_ms = percentile(&totals, 50);
    let p95_total_ms = percentile(&totals, 95);
    let avg_stage_ms = stage_sums
        .into_iter()
        .map(|(k, (sum, count))| {
            let avg = ((sum as f64 / count as f64) * 10.0).round() / 10.0;
            (k, avg)
        })
        .collect();

    WaterfallSummary {
        total_traces: totals.len(),
        blocked_traces: blocked,
        p50_total_ms,
        p95_total_ms,
        avg_stage_ms,
    }
}

fn percentile(sorted: &[u64], pct: usize) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = (sorted.len().saturating_sub(1) * pct) / 100;
    sorted[idx]
}

/// Reads Linux `/proc/self/status` VmRSS in MiB without unsafe FFI; returns `None` on non-Linux hosts.
pub fn current_process_rss_mb() -> Option<f32> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kb: f32 = rest.split_whitespace().next()?.parse().ok()?;
                return Some(((kb / 1024.0) * 10.0).round() / 10.0);
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterfall_aggregation_percentiles_and_ring_buffer_bounds() {
        let hub = TraceHub::with_capacity(3);
        let samples = [
            (100u64, "OK", 15u64, 85u64),
            (200u64, "SPEAKER_DENIED", 25u64, 175u64),
            (300u64, "OK", 35u64, 265u64),
            (400u64, "WAKE_REJECTED", 45u64, 355u64),
        ];

        for (i, (total, verdict, spk, asr)) in samples.into_iter().enumerate() {
            hub.record(UtteranceTrace {
                id: format!("t-{i}"),
                timestamp_ms: i as u64,
                protocol: "wyoming".to_string(),
                satellite_id: None,
                transcript: None,
                speaker_name: None,
                speaker_role: None,
                speaker_score: None,
                verdict: verdict.to_string(),
                rejection_reason: None,
                stages: vec![
                    StageTiming {
                        stage: "SpeakerID".to_string(),
                        start_ms: 0,
                        duration_ms: spk,
                        status: StageStatus::Ok,
                        detail: None,
                    },
                    StageTiming {
                        stage: "ASR".to_string(),
                        start_ms: spk,
                        duration_ms: asr,
                        status: StageStatus::Ok,
                        detail: None,
                    },
                ],
                total_ms: total,
                waveform: vec![],
                rss_mb: None,
            });
        }

        // Capacity=3 evicted t-0, keeping t-1 (200ms), t-2 (300ms), t-3 (400ms).
        let recent = hub.recent();
        assert_eq!(recent.len(), 3);
        assert_eq!(recent[0].id, "t-3");

        let summary = hub.summarize();
        assert_eq!(summary.total_traces, 3);
        assert_eq!(summary.blocked_traces, 2);
        assert_eq!(summary.p50_total_ms, 300);
        assert_eq!(summary.p95_total_ms, 300);
        assert_eq!(summary.avg_stage_ms.get("SpeakerID"), Some(&35.0));
        assert_eq!(summary.avg_stage_ms.get("ASR"), Some(&265.0));
    }
}
