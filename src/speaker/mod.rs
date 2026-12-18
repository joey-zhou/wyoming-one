use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::sync::RwLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Household speaker authorization role paired with local ASR transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeakerRole {
    Admin,
    Member,
    Child,
    Guest,
}

impl SpeakerRole {
    /// Only Admin and Member voices may trigger restricted actions (e.g. door locks, alarm disarm).
    pub const fn can_execute_restricted_action(self) -> bool {
        matches!(self, Self::Admin | Self::Member)
    }
}

impl fmt::Display for SpeakerRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let label = match self {
            Self::Admin => "Admin",
            Self::Member => "Member",
            Self::Child => "Child",
            Self::Guest => "Guest",
        };
        f.write_str(label)
    }
}

impl FromStr for SpeakerRole {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "admin" => Ok(Self::Admin),
            "member" => Ok(Self::Member),
            "child" => Ok(Self::Child),
            "guest" => Ok(Self::Guest),
            other => Err(format!(
                "invalid role '{other}', expected one of: admin, member, child, guest"
            )),
        }
    }
}

/// Enrolled household voiceprint record persisted in `./data/speakers.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: String,
    pub name: String,
    pub role: SpeakerRole,
    pub embedding: Vec<f32>,
    pub sample_count: u32,
    pub enrolled_at_ms: u64,
}

/// Lightweight metadata view returned by HUD/CLI listing APIs without raw float embeddings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerSummary {
    pub id: String,
    pub name: String,
    pub role: SpeakerRole,
    pub embedding_dim: usize,
    pub sample_count: u32,
    pub enrolled_at_ms: u64,
}

/// Result of matching an utterance embedding against local household profiles.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerMatch {
    pub speaker_id: Option<String>,
    pub speaker_name: String,
    pub role: SpeakerRole,
    pub score: f32,
    pub threshold: f32,
}

/// Authorization outcome for a transcribed command under household role policy.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PolicyDecision {
    pub allowed: bool,
    pub restricted_intent: bool,
    pub reason: Option<String>,
    pub refusal_text: Option<String>,
}

/// Returns unit-length L2 normalized vector (empty/zero vectors stay unchanged).
pub fn l2_normalize(vec: &[f32]) -> Vec<f32> {
    let norm = vec
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    if norm <= f64::EPSILON {
        return vec.to_vec();
    }
    vec.iter().map(|&x| (f64::from(x) / norm) as f32).collect()
}

/// Computes cosine similarity in `[-1.0, 1.0]`; returns `0.0` for empty, mismatched, or zero vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= f64::EPSILON {
        return 0.0;
    }
    (dot / denom).clamp(-1.0, 1.0) as f32
}

/// Checks whether a transcript matches any configured security-sensitive keyword.
pub fn is_restricted_transcript(transcript: &str, restricted_keywords: &[String]) -> bool {
    let normalized = transcript.trim().to_lowercase();
    if normalized.is_empty() {
        return false;
    }
    restricted_keywords
        .iter()
        .any(|kw| !kw.is_empty() && normalized.contains(kw.as_str()))
}

/// Evaluates whether the matched household speaker is permitted to execute `transcript`.
pub fn evaluate_policy(
    matched: &SpeakerMatch,
    transcript: &str,
    restricted_keywords: &[String],
) -> PolicyDecision {
    let restricted = is_restricted_transcript(transcript, restricted_keywords);
    if restricted && !matched.role.can_execute_restricted_action() {
        let has_cjk = transcript
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        let refusal = if has_cjk {
            "抱歉，当前说话人没有执行该受限操作的权限。".to_string()
        } else {
            "Sorry, your voice is not authorized for that restricted action.".to_string()
        };
        PolicyDecision {
            allowed: false,
            restricted_intent: true,
            reason: Some(format!(
                "Speaker: {} ({}) -> Restricted Action BLOCKED",
                matched.speaker_name, matched.role
            )),
            refusal_text: Some(refusal),
        }
    } else {
        PolicyDecision {
            allowed: true,
            restricted_intent: restricted,
            reason: None,
            refusal_text: None,
        }
    }
}

/// Thread-safe local store of enrolled household voiceprints backed by a JSON file.
pub struct SpeakerStore {
    path: PathBuf,
    profiles: RwLock<Vec<SpeakerProfile>>,
}

impl SpeakerStore {
    pub fn load_or_empty(path: impl Into<PathBuf>) -> io::Result<Self> {
        let path = path.into();
        let profiles = if path.exists() {
            let raw = fs::read_to_string(&path)?;
            if raw.trim().is_empty() {
                Vec::new()
            } else {
                serde_json::from_str(&raw).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid speakers store {}: {e}", path.display()),
                    )
                })?
            }
        } else {
            Vec::new()
        };
        Ok(Self {
            path,
            profiles: RwLock::new(profiles),
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_empty(&self) -> bool {
        self.profiles.read().map(|p| p.is_empty()).unwrap_or(true)
    }

    pub fn list(&self) -> Vec<SpeakerSummary> {
        let guard = self.profiles.read().expect("speaker store lock poisoned");
        guard
            .iter()
            .map(|p| SpeakerSummary {
                id: p.id.clone(),
                name: p.name.clone(),
                role: p.role,
                embedding_dim: p.embedding.len(),
                sample_count: p.sample_count,
                enrolled_at_ms: p.enrolled_at_ms,
            })
            .collect()
    }

    /// Enrolls or updates a speaker profile by averaging L2-normalized embeddings across samples.
    pub fn enroll(
        &self,
        name: &str,
        role: SpeakerRole,
        raw_embedding: &[f32],
    ) -> io::Result<SpeakerSummary> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "speaker name must not be empty",
            ));
        }
        if raw_embedding.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "speaker embedding must not be empty",
            ));
        }
        let unit = l2_normalize(raw_embedding);
        let now = now_unix_ms();

        let summary = {
            let mut guard = self.profiles.write().expect("speaker store lock poisoned");
            if let Some(existing) = guard
                .iter_mut()
                .find(|p| p.name.eq_ignore_ascii_case(trimmed))
            {
                if existing.embedding.len() == unit.len() {
                    let prev_w = existing.sample_count.max(1) as f32;
                    let merged: Vec<f32> = existing
                        .embedding
                        .iter()
                        .zip(unit.iter())
                        .map(|(&old, &new_v)| (old * prev_w + new_v) / (prev_w + 1.0))
                        .collect();
                    existing.embedding = l2_normalize(&merged);
                    existing.sample_count = existing.sample_count.saturating_add(1);
                } else {
                    // Embedding dimension changed (e.g. model swap); replace cleanly.
                    existing.embedding = unit;
                    existing.sample_count = 1;
                }
                existing.role = role;
                existing.enrolled_at_ms = now;
                SpeakerSummary {
                    id: existing.id.clone(),
                    name: existing.name.clone(),
                    role: existing.role,
                    embedding_dim: existing.embedding.len(),
                    sample_count: existing.sample_count,
                    enrolled_at_ms: existing.enrolled_at_ms,
                }
            } else {
                let id = slugify(trimmed);
                let profile = SpeakerProfile {
                    id: id.clone(),
                    name: trimmed.to_string(),
                    role,
                    embedding: unit,
                    sample_count: 1,
                    enrolled_at_ms: now,
                };
                let summary = SpeakerSummary {
                    id,
                    name: profile.name.clone(),
                    role: profile.role,
                    embedding_dim: profile.embedding.len(),
                    sample_count: profile.sample_count,
                    enrolled_at_ms: profile.enrolled_at_ms,
                };
                guard.push(profile);
                summary
            }
        };

        self.save()?;
        Ok(summary)
    }

    pub fn remove(&self, id_or_name: &str) -> io::Result<bool> {
        let removed = {
            let mut guard = self.profiles.write().expect("speaker store lock poisoned");
            let before = guard.len();
            guard.retain(|p| {
                !p.id.eq_ignore_ascii_case(id_or_name) && !p.name.eq_ignore_ascii_case(id_or_name)
            });
            guard.len() < before
        };
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    /// Identifies the closest enrolled household speaker above `threshold`; defaults to `Guest`.
    pub fn identify(&self, embedding: &[f32], threshold: f32) -> SpeakerMatch {
        let guard = self.profiles.read().expect("speaker store lock poisoned");
        let mut best: Option<(&SpeakerProfile, f32)> = None;
        for profile in guard.iter() {
            let score = cosine_similarity(embedding, &profile.embedding);
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((profile, score));
            }
        }
        match best {
            Some((profile, score)) if score >= threshold => SpeakerMatch {
                speaker_id: Some(profile.id.clone()),
                speaker_name: profile.name.clone(),
                role: profile.role,
                score,
                threshold,
            },
            Some((_, score)) => SpeakerMatch {
                speaker_id: None,
                speaker_name: "Guest".to_string(),
                role: SpeakerRole::Guest,
                score,
                threshold,
            },
            None => SpeakerMatch {
                speaker_id: None,
                speaker_name: "Guest".to_string(),
                role: SpeakerRole::Guest,
                score: 0.0,
                threshold,
            },
        }
    }

    fn save(&self) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let guard = self.profiles.read().expect("speaker store lock poisoned");
        let json = serde_json::to_string_pretty(&*guard).map_err(io::Error::other)?;
        let tmp = self.path.with_extension("json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(&tmp, &self.path)?;
        Ok(())
    }
}

fn slugify(name: &str) -> String {
    let mut slug = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
        } else if !slug.ends_with('-') && !slug.is_empty() {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        format!("spk-{}", now_unix_ms())
    } else {
        slug
    }
}

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_and_household_threshold_matching_invariants() {
        assert!((cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&[1.0, 0.0], &[0.0, 1.0]).abs() < 1e-6);
        assert!((cosine_similarity(&[1.0, 0.0], &[-1.0, 0.0]) + 1.0).abs() < 1e-6);
        assert_eq!(cosine_similarity(&[1.0], &[1.0, 2.0]), 0.0);
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]), 0.0);

        let dir = std::env::temp_dir().join(format!("wyoming-one-spk-{}", now_unix_ms()));
        let store = SpeakerStore::load_or_empty(dir.join("speakers.json")).expect("load store");
        store
            .enroll("Dad", SpeakerRole::Admin, &[1.0, 0.0, 0.0])
            .expect("enroll dad");
        store
            .enroll("Kid", SpeakerRole::Child, &[0.0, 1.0, 0.0])
            .expect("enroll kid");

        // Multi-sample update averages and re-normalizes Dad's embedding.
        let updated = store
            .enroll("Dad", SpeakerRole::Admin, &[0.9, 0.1, 0.0])
            .expect("update dad");
        assert_eq!(updated.sample_count, 2);

        let m_dad = store.identify(&[0.98, 0.04, 0.0], 0.62);
        assert_eq!(m_dad.speaker_name, "Dad");
        assert_eq!(m_dad.role, SpeakerRole::Admin);
        assert!(m_dad.score > 0.95);

        // Orthogonal stranger falls below threshold and resolves to Guest.
        let m_guest = store.identify(&[0.0, 0.0, 1.0], 0.62);
        assert_eq!(m_guest.role, SpeakerRole::Guest);
        assert_eq!(m_guest.speaker_name, "Guest");
        assert!(m_guest.score < 0.1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn speaker_role_gate_blocks_guest_and_child_only_on_restricted_intents() {
        let keywords = vec!["unlock".to_string(), "开锁".to_string()];

        let make_match = |name: &str, role: SpeakerRole| SpeakerMatch {
            speaker_id: Some(name.to_lowercase()),
            speaker_name: name.to_string(),
            role,
            score: 0.9,
            threshold: 0.62,
        };

        assert!(
            evaluate_policy(
                &make_match("Dad", SpeakerRole::Admin),
                "unlock front door",
                &keywords
            )
            .allowed
        );
        assert!(
            evaluate_policy(
                &make_match("Mom", SpeakerRole::Member),
                "打开门锁请开锁",
                &keywords
            )
            .allowed
        );

        let child_blocked = evaluate_policy(
            &make_match("Kid", SpeakerRole::Child),
            "unlock front door",
            &keywords,
        );
        assert!(!child_blocked.allowed);
        assert!(child_blocked.restricted_intent);
        assert!(child_blocked.reason.unwrap_or_default().contains("BLOCKED"));

        let guest_blocked_zh = evaluate_policy(
            &make_match("Guest", SpeakerRole::Guest),
            "请帮我开锁",
            &keywords,
        );
        assert!(!guest_blocked_zh.allowed);
        assert!(guest_blocked_zh
            .refusal_text
            .unwrap_or_default()
            .contains("权限"));

        // Non-restricted commands remain allowed for Guest and Child.
        assert!(
            evaluate_policy(
                &make_match("Guest", SpeakerRole::Guest),
                "turn on living room light",
                &keywords
            )
            .allowed
        );
        assert!(
            evaluate_policy(
                &make_match("Kid", SpeakerRole::Child),
                "打开客厅灯",
                &keywords
            )
            .allowed
        );
    }
}
