//! Verifier distillation pipeline (paper Section 4.3, Appendix B.3):
//!
//! 1. **Collect**: a frontier teacher labels pairwise comparisons
//!    (reasoning, scores 1-10, A/B/TIE preference) over states harvested
//!    from generator trajectories.
//! 2. **Balance**: deterministic majority-class downsampling of displayed
//!    A/B winners with seed 42, retaining all TIE examples.
//! 3. **Train**: LoRA SFT of a verifier initialized from the generator
//!    backbone (rank 64 / alpha 128, lr 1e-4, 2 epochs — Table 5). The
//!    trainer itself is `scripts/train_lora.py` (PyTorch/PEFT); this module
//!    builds/validates the dataset and emits the exact training config.
//! 4. **Analyze**: offline teacher agreement — score MAE, pairwise
//!    agreement, and verification (top-candidate) agreement (Section 5).

use crate::backend::LlmBackend;
use crate::prompts;
use crate::rng::Rng;
use crate::types::{MidHarnessConfig, StepContext, Usage};
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One teacher-labelled pairwise comparison (dataset row).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TeacherExample {
    pub pair_id: String,
    pub state_id: String,
    pub goal: String,
    pub history_section: String,
    pub state: String,
    /// Original candidate indices (sampling order) for candidates A and B.
    pub candidate_a_id: usize,
    pub candidate_b_id: usize,
    pub candidate_a: String,
    pub candidate_b: String,
    pub reasoning: String,
    pub score_a: i64,
    pub score_b: i64,
    /// "A" | "B" | "TIE"
    pub winner: String,
}

/// Decision-only teacher row: winner only, reasoning removed (B.3).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionExample {
    pub pair_id: String,
    pub goal: String,
    pub history_section: String,
    pub state: String,
    pub candidate_a: String,
    pub candidate_b: String,
    /// "A" | "B"
    pub winner: String,
}

/// A state harvested from a trajectory, awaiting teacher labels.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StateExample {
    pub state_id: String,
    pub goal: String,
    pub history_section: String,
    pub state: String,
    /// Candidate commands in sampling order (valid, deduplicated).
    pub candidates: Vec<String>,
}

/// Collects teacher labels for ring-adjacent pairs at each state.
pub fn collect_teacher<B: LlmBackend>(
    backend: &B,
    states: &[StateExample],
    cfg: &MidHarnessConfig,
) -> Result<(Vec<TeacherExample>, Usage)> {
    let mut examples = Vec::new();
    let mut total_usage = Usage::default();
    for state in states {
        let m = state.candidates.len();
        if m < 2 {
            continue;
        }
        let ctx = StepContext {
            goal: state.goal.clone(),
            history_section: state.history_section.clone(),
            state: state.state.clone(),
            step_index: 0,
        };
        // Ring pairs: (0,1), (1,2), ..., (m-1,0) in sampling order.
        for i in 0..m {
            let j = (i + 1) % m;
            let prompt = prompts::pairwise_prompt(&ctx, &state.candidates[i], &state.candidates[j]);
            if let Some((judgement, usage)) = crate::verifiers::judge_pair(backend, &prompt, cfg) {
                total_usage.add(usage);
                let winner = match judgement.winner {
                    crate::verifiers::Winner::A => "A",
                    crate::verifiers::Winner::B => "B",
                    crate::verifiers::Winner::Tie => "TIE",
                }
                .to_string();
                examples.push(TeacherExample {
                    pair_id: format!("{}:{i}-{j}", state.state_id),
                    state_id: state.state_id.clone(),
                    goal: state.goal.clone(),
                    history_section: state.history_section.clone(),
                    state: state.state.clone(),
                    candidate_a_id: i,
                    candidate_b_id: j,
                    candidate_a: state.candidates[i].clone(),
                    candidate_b: state.candidates[j].clone(),
                    reasoning: String::new(),
                    score_a: judgement.score_a,
                    score_b: judgement.score_b,
                    winner,
                });
            }
        }
    }
    Ok((examples, total_usage))
}

/// Deterministic majority downsampling (seed 42): balances displayed A/B
/// winners to the minority count and retains all TIE examples, then
/// shuffles deterministically. Mirrors Appendix B.3.
pub fn balance_examples(examples: Vec<TeacherExample>) -> Vec<TeacherExample> {
    let mut a_idx: Vec<usize> = Vec::new();
    let mut b_idx: Vec<usize> = Vec::new();
    let mut tie_idx: Vec<usize> = Vec::new();
    for (i, e) in examples.iter().enumerate() {
        match e.winner.as_str() {
            "A" => a_idx.push(i),
            "B" => b_idx.push(i),
            _ => tie_idx.push(i),
        }
    }
    let target = a_idx.len().min(b_idx.len());
    let mut rng = Rng::new(42);
    rng.shuffle(&mut a_idx);
    rng.shuffle(&mut b_idx);
    let mut keep: Vec<usize> = Vec::new();
    keep.extend(&a_idx[..target]);
    keep.extend(&b_idx[..target]);
    keep.extend(&tie_idx);
    rng.shuffle(&mut keep);
    let mut by_index: Vec<Option<TeacherExample>> = examples.into_iter().map(Some).collect();
    keep.into_iter()
        .map(|i| by_index[i].take().unwrap())
        .collect()
}

/// Converts a reasoning corpus to the decision-only corpus: keeps the
/// winner, drops reasoning and TIE rows (B.3 decision-only distillation).
pub fn to_decision_examples(examples: &[TeacherExample]) -> Vec<DecisionExample> {
    examples
        .iter()
        .filter(|e| e.winner == "A" || e.winner == "B")
        .map(|e| DecisionExample {
            pair_id: e.pair_id.clone(),
            goal: e.goal.clone(),
            history_section: e.history_section.clone(),
            state: e.state.clone(),
            candidate_a: e.candidate_a.clone(),
            candidate_b: e.candidate_b.clone(),
            winner: e.winner.clone(),
        })
        .collect()
}

/// LoRA training configuration (Table 5).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoraTrainConfig {
    pub lora_rank: u64,
    pub lora_alpha: u64,
    pub lora_dropout: f64,
    pub learning_rate: f64,
    pub epochs: u64,
    pub per_device_batch_size: u64,
    pub gradient_accumulation_steps: u64,
    pub training_devices: u64,
    pub base_model: String,
}

impl Default for LoraTrainConfig {
    fn default() -> Self {
        Self {
            lora_rank: 64,
            lora_alpha: 128,
            lora_dropout: 0.05,
            learning_rate: 1e-4,
            epochs: 2,
            per_device_batch_size: 8,
            gradient_accumulation_steps: 1,
            training_devices: 4,
            base_model: String::new(),
        }
    }
}

fn validate_examples(examples: &[TeacherExample]) -> Result<()> {
    for e in examples {
        if !(1..=10).contains(&e.score_a) || !(1..=10).contains(&e.score_b) {
            bail!("pair {}: scores out of range 1-10", e.pair_id);
        }
        if !matches!(e.winner.as_str(), "A" | "B" | "TIE") {
            bail!("pair {}: invalid winner {:?}", e.pair_id, e.winner);
        }
    }
    Ok(())
}

/// Validates a dataset and returns the training config to persist next to
/// the distilled adapter. Pure: safe to dry-run without a GPU.
#[allow(clippy::field_reassign_with_default)]
pub fn prepare_training(examples: &[TeacherExample], base_model: &str) -> Result<LoraTrainConfig> {
    validate_examples(examples)?;
    if examples.is_empty() {
        bail!("empty training dataset");
    }
    let mut cfg = LoraTrainConfig::default();
    cfg.base_model = base_model.to_string();
    Ok(cfg)
}

/// Offline agreement report (Section 5 / Appendix D.1.1).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgreementReport {
    pub common_pairs: usize,
    pub score_mae: f64,
    pub pairwise_agreement: f64,
    pub verification_agreement: f64,
    pub states_compared: usize,
}

/// Compares student verifier output against the teacher on matched pairs.
/// - Pairwise agreement: fraction with matching A/B/TIE preferences.
/// - Verification agreement: per state, wins are counted separately for
///   teacher and student (A/B preference gives one win, TIE none); the
///   top candidate (ties -> earliest original index) must match.
pub fn analyze_agreement(
    teacher: &[TeacherExample],
    student: &[TeacherExample],
) -> Result<AgreementReport> {
    validate_examples(teacher)?;
    validate_examples(student)?;
    let student_by_id: BTreeMap<&str, &TeacherExample> =
        student.iter().map(|e| (e.pair_id.as_str(), e)).collect();
    let mut mae_sum = 0.0;
    let mut agree = 0usize;
    let mut common = 0usize;
    let mut teacher_by_state: BTreeMap<String, Vec<&TeacherExample>> = BTreeMap::new();
    let mut student_by_state: BTreeMap<String, Vec<&TeacherExample>> = BTreeMap::new();
    for t in teacher {
        if let Some(s) = student_by_id.get(t.pair_id.as_str()) {
            common += 1;
            mae_sum += (t.score_a - s.score_a).abs() as f64 + (t.score_b - s.score_b).abs() as f64;
            if t.winner == s.winner {
                agree += 1;
            }
            teacher_by_state
                .entry(t.state_id.clone())
                .or_default()
                .push(t);
            student_by_state
                .entry(s.state_id.clone())
                .or_default()
                .push(s);
        }
    }
    if common == 0 {
        bail!("no common pair_ids between teacher and student files");
    }
    let top_candidate = |examples: &[&TeacherExample]| -> Option<usize> {
        let mut wins: BTreeMap<usize, usize> = BTreeMap::new();
        for e in examples {
            match e.winner.as_str() {
                "A" => *wins.entry(e.candidate_a_id).or_default() += 1,
                "B" => *wins.entry(e.candidate_b_id).or_default() += 1,
                _ => {}
            }
        }
        // Most wins; ties -> earliest original candidate index.
        wins.into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(id, _)| id)
    };
    let mut states = 0usize;
    let mut state_agree = 0usize;
    for (sid, t_ex) in &teacher_by_state {
        if let Some(s_ex) = student_by_state.get(sid) {
            states += 1;
            if top_candidate(t_ex) == top_candidate(s_ex) {
                state_agree += 1;
            }
        }
    }
    Ok(AgreementReport {
        common_pairs: common,
        score_mae: mae_sum / (2.0 * common as f64),
        pairwise_agreement: agree as f64 / common as f64,
        verification_agreement: if states == 0 {
            0.0
        } else {
            state_agree as f64 / states as f64
        },
        states_compared: states,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex(
        pair: &str,
        state: &str,
        a_id: usize,
        b_id: usize,
        winner: &str,
        sa: i64,
        sb: i64,
    ) -> TeacherExample {
        TeacherExample {
            pair_id: pair.into(),
            state_id: state.into(),
            goal: "g".into(),
            history_section: "h".into(),
            state: "s".into(),
            candidate_a_id: a_id,
            candidate_b_id: b_id,
            candidate_a: "cmd-a".into(),
            candidate_b: "cmd-b".into(),
            reasoning: "r".into(),
            score_a: sa,
            score_b: sb,
            winner: winner.into(),
        }
    }

    #[test]
    fn balancing_equalizes_a_b_and_keeps_ties() {
        let mut v: Vec<_> = (0..10)
            .map(|i| ex(&format!("a{i}"), "s", 0, 1, "A", 8, 3))
            .collect();
        v.extend((0..4).map(|i| ex(&format!("b{i}"), "s", 0, 1, "B", 3, 8)));
        v.extend((0..2).map(|i| ex(&format!("t{i}"), "s", 0, 1, "TIE", 5, 5)));
        let balanced = balance_examples(v);
        let (a, b, t) = balanced
            .iter()
            .fold((0, 0, 0), |(a, b, t), e| match e.winner.as_str() {
                "A" => (a + 1, b, t),
                "B" => (a, b + 1, t),
                _ => (a, b, t + 1),
            });
        assert_eq!((a, b, t), (4, 4, 2));
        assert_eq!(balanced.len(), 10);
    }

    #[test]
    fn balancing_is_deterministic() {
        let v: Vec<_> = (0..12)
            .map(|i| {
                ex(
                    &format!("p{i}"),
                    "s",
                    0,
                    1,
                    if i % 3 == 0 { "B" } else { "A" },
                    7,
                    4,
                )
            })
            .collect();
        let b1 = balance_examples(v.clone());
        let b2 = balance_examples(v);
        assert_eq!(
            b1.iter().map(|e| e.pair_id.clone()).collect::<Vec<_>>(),
            b2.iter().map(|e| e.pair_id.clone()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn agreement_metrics_on_fixture() {
        let teacher = vec![
            ex("p1", "s1", 0, 1, "A", 8, 3),
            ex("p2", "s1", 1, 2, "B", 4, 7),
            ex("p3", "s2", 0, 1, "TIE", 5, 5),
        ];
        let student = vec![
            ex("p1", "s1", 0, 1, "A", 7, 4),   // agrees, MAE contribution (1+1)
            ex("p2", "s1", 1, 2, "A", 6, 5),   // disagrees (2+2)
            ex("p3", "s2", 0, 1, "TIE", 5, 5), // agrees (0)
        ];
        let r = analyze_agreement(&teacher, &student).unwrap();
        assert_eq!(r.common_pairs, 3);
        assert!((r.score_mae - (2.0 + 4.0 + 0.0) / 6.0).abs() < 1e-12);
        assert!((r.pairwise_agreement - 2.0 / 3.0).abs() < 1e-12);
        // s1: teacher top = candidate 1 (wins: 0->A win, 1->loss+B win... counts:
        // p1 A win -> id0; p2 B win -> id2 => top by wins tie 0 vs 2 -> earliest 0
        // student: p1 id0, p2 id1 => top tie -> 0. agree.
        // s2: both no wins -> None == None counts agree.
        assert_eq!(r.verification_agreement, 1.0);
        assert_eq!(r.states_compared, 2);
    }

    #[test]
    fn decision_conversion_drops_ties_and_reasoning() {
        let v = vec![
            ex("p1", "s", 0, 1, "A", 9, 2),
            ex("p2", "s", 0, 1, "TIE", 5, 5),
        ];
        let d = to_decision_examples(&v);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].winner, "A");
    }
}
