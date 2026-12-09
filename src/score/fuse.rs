//! Text-routed, reliability-weighted fusion of calibrated components into `S[e, f]`.
//!
//! Port of `hcmai/retrieval/evidence/fusion.py` (`EventModalityRouter`,
//! `TemporalFusionScorer.fuse_profiles`, mode `adaptive_p0`). Per event, each
//! component's base weight is boosted by text cues (speech → ASR, visual →
//! visual/context), multiplied by its calibrated reliability, and the weighted
//! mean is taken per frame over the components that cover that frame. Frames no
//! component covers fall back to calibrated visual evidence. OCR/title routes no
//! longer exist; the `robust_calibration`, `confidence_gating` and
//! `event_routing` switches (all on in Python) are not ported.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use super::calibrate::{calibrate, Calibrated, CalibrationConfig, ReliabilityMode, Support};
use super::{Component, ComponentKind, Matrix, ScoreError};

/// Base weight of `visual_dense`.
pub const DEFAULT_WEIGHT_VISUAL_DENSE: f32 = 0.35;
/// Base weight of `context_dense`.
pub const DEFAULT_WEIGHT_CONTEXT_DENSE: f32 = 0.35;
/// Base weight of `visual_image`.
pub const DEFAULT_WEIGHT_VISUAL_IMAGE: f32 = 0.35;
/// Base weight of `asr_dense`.
pub const DEFAULT_WEIGHT_ASR_DENSE: f32 = 0.08;
/// Base weight of `bm25_context`.
pub const DEFAULT_WEIGHT_BM25_CONTEXT: f32 = 0.10;
/// Base weight of `bm25_asr`.
pub const DEFAULT_WEIGHT_BM25_ASR: f32 = 0.06;
/// Multiplier on visual/context weights when the event text has a visual cue.
pub const DEFAULT_VISUAL_BOOST: f32 = 1.4;
/// Multiplier on ASR weights when the event text has a speech cue.
pub const DEFAULT_SPEECH_BOOST: f32 = 5.0;

/// Speech cues (Vietnamese and English), verbatim from the Python router.
pub const SPEECH_CUES: &[&str] = &[
    "nói",
    "hỏi",
    "trả lời",
    "đối thoại",
    "phỏng vấn",
    "cho biết",
    "giới thiệu",
    "says",
    "asks",
    "answers",
    "talks",
    "speaks",
    "interview",
    "announces",
];

/// Visual cues (Vietnamese and English), verbatim from the Python router.
pub const VISUAL_CUES: &[&str] = &[
    "mặc", "cầm", "đặt", "đứng", "ngồi", "chạy", "xe", "đĩa", "màu", "wearing", "holds", "places",
    "stands", "sits", "runs", "plate", "color",
];

/// Phrase separator: multi-word cues are matched as whole phrases.
const SPACE: char = ' ';

/// Base fusion weight per component (`[search.fusion.weights]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ComponentWeights {
    /// See [`DEFAULT_WEIGHT_VISUAL_DENSE`].
    pub visual_dense: f32,
    /// See [`DEFAULT_WEIGHT_CONTEXT_DENSE`].
    pub context_dense: f32,
    /// See [`DEFAULT_WEIGHT_VISUAL_IMAGE`].
    pub visual_image: f32,
    /// See [`DEFAULT_WEIGHT_ASR_DENSE`].
    pub asr_dense: f32,
    /// See [`DEFAULT_WEIGHT_BM25_CONTEXT`].
    pub bm25_context: f32,
    /// See [`DEFAULT_WEIGHT_BM25_ASR`].
    pub bm25_asr: f32,
}

impl Default for ComponentWeights {
    fn default() -> Self {
        Self {
            visual_dense: DEFAULT_WEIGHT_VISUAL_DENSE,
            context_dense: DEFAULT_WEIGHT_CONTEXT_DENSE,
            visual_image: DEFAULT_WEIGHT_VISUAL_IMAGE,
            asr_dense: DEFAULT_WEIGHT_ASR_DENSE,
            bm25_context: DEFAULT_WEIGHT_BM25_CONTEXT,
            bm25_asr: DEFAULT_WEIGHT_BM25_ASR,
        }
    }
}

impl ComponentWeights {
    /// Base weight of one component.
    pub fn get(&self, kind: ComponentKind) -> f32 {
        match kind {
            ComponentKind::VisualDense => self.visual_dense,
            ComponentKind::ContextDense => self.context_dense,
            ComponentKind::VisualImage => self.visual_image,
            ComponentKind::AsrDense => self.asr_dense,
            ComponentKind::Bm25Context => self.bm25_context,
            ComponentKind::Bm25Asr => self.bm25_asr,
        }
    }
}

/// Fusion parameters (`[search.fusion]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FusionConfig {
    /// Calibration hyperparameters.
    pub calibration: CalibrationConfig,
    /// Base component weights.
    pub weights: ComponentWeights,
    /// See [`DEFAULT_VISUAL_BOOST`].
    pub visual_boost: f32,
    /// See [`DEFAULT_SPEECH_BOOST`].
    pub speech_boost: f32,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self {
            calibration: CalibrationConfig::default(),
            weights: ComponentWeights::default(),
            visual_boost: DEFAULT_VISUAL_BOOST,
            speech_boost: DEFAULT_SPEECH_BOOST,
        }
    }
}

/// What one event offers to fusion.
#[derive(Debug, Clone, PartialEq)]
pub struct EventProfile {
    /// Event text; `None` for image-only events (text components get weight 0).
    pub text: Option<String>,
    /// Whether the event has reference images (enables `visual_image`).
    pub has_images: bool,
}

/// NFKC, lowercase, punctuation → space, collapsed whitespace (Python `\w` semantics).
pub fn normalize_text(text: &str) -> String {
    let lowered = text.nfkc().collect::<String>().to_lowercase();
    let cleaned: String = lowered
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '_' || c.is_whitespace() {
                c
            } else {
                SPACE
            }
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn cue_matches(text: &str, tokens: &HashSet<&str>, cue: &str) -> bool {
    if cue.contains(SPACE) {
        format!(" {text} ").contains(&format!(" {cue} "))
    } else {
        tokens.contains(cue)
    }
}

/// Unnormalized per-component weights for one event (the Python router).
pub fn multipliers(profile: &EventProfile, cfg: &FusionConfig) -> HashMap<ComponentKind, f32> {
    let mut weights: HashMap<ComponentKind, f32> = ComponentKind::ALL
        .into_iter()
        .map(|kind| (kind, cfg.weights.get(kind)))
        .collect();
    if !profile.has_images {
        weights.insert(ComponentKind::VisualImage, 0.0);
    }

    let Some(text) = profile.text.as_deref() else {
        // Image-only event: only reference-image evidence can speak for it.
        for (kind, weight) in weights.iter_mut() {
            if *kind != ComponentKind::VisualImage {
                *weight = 0.0;
            }
        }
        return weights;
    };

    let cleaned = normalize_text(text);
    if cleaned.is_empty() {
        return weights;
    }
    let tokens: HashSet<&str> = cleaned.split(SPACE).collect();

    if SPEECH_CUES
        .iter()
        .any(|cue| cue_matches(&cleaned, &tokens, cue))
    {
        for kind in [ComponentKind::AsrDense, ComponentKind::Bm25Asr] {
            *weights.get_mut(&kind).expect("all kinds present") *= cfg.speech_boost;
        }
    }
    if VISUAL_CUES
        .iter()
        .any(|cue| cue_matches(&cleaned, &tokens, cue))
    {
        for kind in [ComponentKind::VisualDense, ComponentKind::ContextDense] {
            *weights.get_mut(&kind).expect("all kinds present") *= cfg.visual_boost;
        }
    }
    weights
}

/// Fused scores plus the calibrated components they came from (kept for debugging/UI).
#[derive(Debug, Clone, PartialEq)]
pub struct Fused {
    /// `[event_count, frame_count]` fused `S`.
    pub scores: Matrix,
    /// Calibrated components, in input order.
    pub calibrated: Vec<(ComponentKind, Calibrated)>,
}

/// Calibrate every component and fuse them per event; see the module docs.
pub fn fuse(
    profiles: &[EventProfile],
    components: &[Component],
    cfg: &FusionConfig,
) -> Result<Fused, ScoreError> {
    let first = components
        .first()
        .ok_or_else(|| ScoreError::Shape("no components to fuse".into()))?;
    let (events, frames) = (first.raw.rows(), first.raw.cols());
    validate_shapes(profiles.len(), events, frames, components)?;

    let calibrated: Vec<(ComponentKind, Calibrated)> = components
        .iter()
        .map(|c| (c.kind, calibrate_component(c, &cfg.calibration)))
        .collect();

    let mut fused = Matrix::zeros(events, frames);
    for (e, profile) in profiles.iter().enumerate() {
        let weights = multipliers(profile, cfg);
        let mut numerator = vec![0.0_f32; frames];
        let mut denominator = vec![0.0_f32; frames];

        for (component, (_, cal)) in components.iter().zip(&calibrated) {
            let base = weights[&component.kind];
            if base <= 0.0 {
                continue;
            }
            let weight = base * cal.reliability[e];
            if weight <= 0.0 {
                continue;
            }
            let scores = cal.scores.row(e);
            for f in 0..frames {
                // Uncovered frames were never evaluated: they must not pull the
                // weighted mean towards zero.
                let covered = component.coverage.as_ref().is_none_or(|c| c[f]);
                if covered {
                    numerator[f] += weight * scores[f];
                    denominator[f] += weight;
                }
            }
        }

        let fallback = fallback_row(e, profile, &calibrated);
        let out = fused.row_mut(e);
        for f in 0..frames {
            if denominator[f] > 0.0 {
                out[f] = numerator[f] / denominator[f];
            } else if let Some(row) = fallback {
                out[f] = row[f];
            }
        }
    }

    Ok(Fused {
        scores: fused,
        calibrated,
    })
}

fn validate_shapes(
    profile_count: usize,
    events: usize,
    frames: usize,
    components: &[Component],
) -> Result<(), ScoreError> {
    if profile_count != events {
        return Err(ScoreError::Shape(format!(
            "{profile_count} profiles for {events} event rows"
        )));
    }
    for c in components {
        if c.raw.rows() != events || c.raw.cols() != frames {
            return Err(ScoreError::Shape(format!(
                "{} is {}x{}, expected {events}x{frames}",
                c.kind.name(),
                c.raw.rows(),
                c.raw.cols()
            )));
        }
        if c.coverage.as_ref().is_some_and(|cov| cov.len() != frames) {
            return Err(ScoreError::Shape(format!(
                "{} coverage length differs from {frames} frames",
                c.kind.name()
            )));
        }
    }
    Ok(())
}

fn calibrate_component(component: &Component, cfg: &CalibrationConfig) -> Calibrated {
    let support = match &component.coverage {
        Some(coverage) => Support::Coverage(coverage),
        None if component.kind.is_bm25() => Support::Positive,
        None => Support::All,
    };
    let mode = if component.kind.is_bm25() {
        ReliabilityMode::Binary
    } else {
        ReliabilityMode::Contrast
    };
    calibrate(&component.raw, support, mode, cfg)
}

/// Python: `visual_dense` if the event has text, else `visual_image` if it has images.
fn fallback_row<'a>(
    event: usize,
    profile: &EventProfile,
    calibrated: &'a [(ComponentKind, Calibrated)],
) -> Option<&'a [f32]> {
    let find = |kind: ComponentKind| {
        calibrated
            .iter()
            .find(|(k, _)| *k == kind)
            .map(|(_, c)| c.scores.row(event))
    };
    match (
        find(ComponentKind::VisualDense),
        find(ComponentKind::VisualImage),
    ) {
        (Some(row), _) if profile.text.is_some() => Some(row),
        (_, Some(row)) if profile.has_images => Some(row),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{assert_close, bools, load, matrix};

    fn fixture_components(case: &serde_json::Value) -> Vec<Component> {
        case["components"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| Component {
                kind: ComponentKind::from_name(c["name"].as_str().unwrap()).unwrap(),
                raw: matrix(&c["raw"]),
                coverage: c["coverage"].as_array().map(|_| bools(&c["coverage"])),
            })
            .collect()
    }

    fn fixture_profiles(case: &serde_json::Value) -> Vec<EventProfile> {
        case["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| EventProfile {
                text: p["text"].as_str().map(str::to_string),
                has_images: p["has_images"].as_bool().unwrap(),
            })
            .collect()
    }

    #[test]
    fn text_normalization_strips_punctuation_and_case() {
        assert_eq!(normalize_text("  Cô gái, TRẢ lời!  "), "cô gái trả lời");
    }

    #[test]
    fn multipliers_match_python_reference() {
        let fixture = load("fuse.json");
        let cfg = FusionConfig::default();
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            for (e, (profile, expected)) in fixture_profiles(case)
                .iter()
                .zip(case["multipliers"].as_array().unwrap())
                .enumerate()
            {
                let actual = multipliers(profile, &cfg);
                for (key, value) in expected.as_object().unwrap() {
                    let kind = ComponentKind::from_name(key).unwrap();
                    assert_close(
                        &[actual[&kind]],
                        &[value.as_f64().unwrap() as f32],
                        &format!("{name} event {e} {key}"),
                    );
                }
            }
        }
    }

    #[test]
    fn fuse_matches_python_reference() {
        let fixture = load("fuse.json");
        let cfg = FusionConfig::default();
        for case in fixture["cases"].as_array().unwrap() {
            let name = case["name"].as_str().unwrap();
            let fused = fuse(&fixture_profiles(case), &fixture_components(case), &cfg).unwrap();
            let expected = matrix(&case["fused"]);
            for e in 0..expected.rows() {
                assert_close(
                    fused.scores.row(e),
                    expected.row(e),
                    &format!("{name} row {e}"),
                );
            }
        }
    }

    #[test]
    fn mismatched_event_count_is_rejected() {
        let component = Component {
            kind: ComponentKind::VisualDense,
            raw: Matrix::zeros(2, 3),
            coverage: None,
        };
        let one_profile = [EventProfile {
            text: Some("a dog".into()),
            has_images: false,
        }];
        assert!(fuse(&one_profile, &[component], &FusionConfig::default()).is_err());
    }
}
