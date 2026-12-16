//! Verification mechanisms (paper Section 2.2, Appendix B.2/B.6):
//! listwise, pointwise, pairwise, and decision-only pairwise.
//!
//! All mechanisms return exactly one of the retained candidates. Invalid
//! verifier responses are retried up to `repair_attempts` times and then
//! excluded (never counted as ties).

use crate::aggregation::{decision_prob, margin_weight, rank_positions};
use crate::backend::LlmBackend;
use crate::prompts;
use crate::rng::Rng;
use crate::tournament::{run_tournament, RawJudgement, Stage};
use crate::types::{
    Candidate, Completion, CompletionRequest, Mechanism, MidHarnessConfig, StepContext, Usage,
};
use anyhow::Result;
use std::cell::RefCell;
use std::collections::HashMap;

/// Outcome of one verification round.
#[derive(Clone, Debug)]
pub struct VerifierOutcome {
    /// Position in the retained candidate list of the chosen candidate.
    pub chosen_position: usize,
    pub comparisons: Vec<crate::types::ComparisonRecord>,
    pub usage: Usage,
    /// Max output tokens per sequential stage ("full", "pointwise",
    /// "listwise", or "ring"/"pivot" for the two-stage tournament).
    pub stage_maxes: Vec<u64>,
    pub verifier_calls: usize,
}

#[derive(Default)]
struct Tracker {
    usage: Usage,
    stage_max: HashMap<String, u64>,
    stage_order: Vec<String>,
    calls: usize,
}

impl Tracker {
    fn record(&mut self, stage: &str, completion: &Completion) {
        self.calls += 1;
        self.usage.add(completion.usage);
        let out = completion.usage.output_tokens;
        let entry = self.stage_max.entry(stage.to_string()).or_insert(0);
        if *entry == 0 {
            self.stage_order.push(stage.to_string());
        }
        if out > *entry {
            *entry = out;
        }
    }
    fn stage_maxes(&self) -> Vec<u64> {
        self.stage_order
            .iter()
            .map(|s| self.stage_max.get(s).copied().unwrap_or(0))
            .collect()
    }
}

fn call<B: LlmBackend>(
    backend: &B,
    prompt: &str,
    cfg: &MidHarnessConfig,
    logprob_ab: bool,
    max_tokens: u64,
) -> Result<Completion> {
    let req = CompletionRequest {
        messages: vec![crate::types::Message::user(prompt.to_string())],
        n: 1,
        temperature: cfg.verifier_temperature,
        max_tokens,
        logprob_ab,
        // Paper Table 4: verifier thinking Off (temperature 0 calls).
        disable_thinking: true,
    };
    backend.complete(&req)
}

/// Extracts the first balanced JSON object substring from model text.
pub fn extract_json_object(text: &str) -> Option<String> {
    let start = text.find('{')?;
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for (i, ch) in text[start..].char_indices() {
        if in_str {
            if esc {
                esc = false;
            } else if ch == '\\' {
                esc = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=start + i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}

fn parse_json(text: &str) -> Option<serde_json::Value> {
    let obj = extract_json_object(text)?;
    serde_json::from_str(&obj).ok()
}

/// Calls the verifier, parsing with `parse_fn`; retries with a repair
/// suffix up to `cfg.repair_attempts` times on parse failure.
#[allow(clippy::too_many_arguments)]
fn call_and_parse<B: LlmBackend, T>(
    backend: &B,
    prompt: &str,
    cfg: &MidHarnessConfig,
    logprob_ab: bool,
    max_tokens: u64,
    stage: &str,
    tracker: &RefCell<Tracker>,
    mut parse_fn: impl FnMut(&Completion) -> Option<T>,
) -> Option<T> {
    let mut current_prompt = prompt.to_string();
    for attempt in 0..=cfg.repair_attempts {
        if attempt > 0 {
            current_prompt = format!("{prompt}\n\nYour previous reply was not valid. Return ONLY the required JSON object, with no extra text.");
        }
        let Ok(completion) = call(backend, &current_prompt, cfg, logprob_ab, max_tokens) else {
            return None;
        };
        let parsed = parse_fn(&completion);
        tracker.borrow_mut().record(stage, &completion);
        if parsed.is_some() {
            return parsed;
        }
        if attempt >= cfg.repair_attempts {
            return None;
        }
    }
    None
}

// ---------- pairwise judgement parsing ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Winner {
    A,
    B,
    Tie,
}

#[derive(Clone, Copy, Debug)]
pub struct PairwiseJudgement {
    pub score_a: i64,
    pub score_b: i64,
    pub winner: Winner,
}

/// Validates a pairwise response (Appendix B.2): scores are integers
/// 1..=10; a preference contradicting unequal scores invalidates the
/// response; equal scores permit A, B, or TIE.
pub fn validate_pairwise(value: &serde_json::Value) -> Option<PairwiseJudgement> {
    let scores = value.get("scores")?;
    let sa = scores.get("A")?.as_i64()?;
    let sb = scores.get("B")?.as_i64()?;
    if !(1..=10).contains(&sa) || !(1..=10).contains(&sb) {
        return None;
    }
    let winner = match value.get("winner")?.as_str()? {
        "A" => Winner::A,
        "B" => Winner::B,
        "TIE" => Winner::Tie,
        _ => return None,
    };
    let consistent = if sa > sb {
        winner == Winner::A
    } else if sb > sa {
        winner == Winner::B
    } else {
        true // equal scores permit any preference, including TIE
    };
    if !consistent {
        return None;
    }
    Some(PairwiseJudgement {
        score_a: sa,
        score_b: sb,
        winner,
    })
}

/// One pairwise comparison through the full prompt (used for trajectory
/// verification and teacher-label collection). Returns the parsed
/// judgement and token usage, or None when invalid after repairs.
pub fn judge_pair<B: LlmBackend>(
    backend: &B,
    prompt: &str,
    cfg: &MidHarnessConfig,
) -> Option<(PairwiseJudgement, Usage)> {
    let tracker = RefCell::new(Tracker::default());
    let parsed = call_and_parse(
        backend,
        prompt,
        cfg,
        false,
        cfg.verifier_max_tokens,
        "pairwise",
        &tracker,
        |c| {
            let text = c.choices.first()?;
            let v = parse_json(text)?;
            validate_pairwise(&v)
        },
    );
    let usage = tracker.borrow().usage;
    parsed.map(|j| (j, usage))
}

// ---------- mechanisms ----------

pub fn verify<B: LlmBackend>(
    backend: &B,
    mechanism: Mechanism,
    ctx: &StepContext,
    retained: &[Candidate],
    cfg: &MidHarnessConfig,
    decision_seed: u64,
) -> VerifierOutcome {
    match mechanism {
        Mechanism::Listwise => verify_listwise(backend, ctx, retained, cfg, decision_seed),
        Mechanism::Pointwise => verify_pointwise(backend, ctx, retained, cfg),
        Mechanism::Pairwise => verify_pairwise(backend, ctx, retained, cfg, decision_seed, false),
        Mechanism::DecisionOnlyPairwise => {
            verify_pairwise(backend, ctx, retained, cfg, decision_seed, true)
        }
        Mechanism::Base | Mechanism::FirstRunnable => VerifierOutcome {
            chosen_position: 0,
            comparisons: Vec::new(),
            usage: Usage::default(),
            stage_maxes: Vec::new(),
            verifier_calls: 0,
        },
    }
}

fn verify_listwise<B: LlmBackend>(
    backend: &B,
    ctx: &StepContext,
    retained: &[Candidate],
    cfg: &MidHarnessConfig,
    decision_seed: u64,
) -> VerifierOutcome {
    let tracker = RefCell::new(Tracker::default());
    // Seeded shuffle: candidates are anonymized and shuffled (B.6.1).
    let mut rng = Rng::new(decision_seed ^ 0x_4C49_5354);
    let mut order: Vec<usize> = (0..retained.len()).collect();
    rng.shuffle(&mut order);
    let commands: Vec<String> = order
        .iter()
        .map(|&p| retained[p].action.command.clone())
        .collect();
    let prompt = prompts::listwise_prompt(ctx, &commands);
    let parsed = call_and_parse(
        backend,
        &prompt,
        cfg,
        false,
        cfg.verifier_max_tokens,
        "listwise",
        &tracker,
        |c| {
            let text = c.choices.first()?;
            let v = parse_json(text)?;
            let best = v.get("best")?.as_str()?.trim().to_uppercase();
            // Map letter back to a shuffled position.
            commands
                .iter()
                .enumerate()
                .map(|(pos, _)| pos)
                .find(|&pos| prompts::letter(pos) == best)
        },
    );
    let t = tracker.borrow();
    let mut chosen = 0usize;
    if let Some(shuffled_pos) = parsed {
        chosen = order[shuffled_pos];
    }
    VerifierOutcome {
        chosen_position: chosen,
        comparisons: Vec::new(),
        usage: t.usage,
        stage_maxes: t.stage_maxes(),
        verifier_calls: t.calls,
    }
}

fn verify_pointwise<B: LlmBackend>(
    backend: &B,
    ctx: &StepContext,
    retained: &[Candidate],
    cfg: &MidHarnessConfig,
) -> VerifierOutcome {
    let tracker = RefCell::new(Tracker::default());
    let mut best_pos: Option<usize> = None;
    let mut best_score: i64 = i64::MIN;
    for (pos, cand) in retained.iter().enumerate() {
        let prompt = prompts::pointwise_prompt(ctx, &cand.action.command);
        let score = call_and_parse(
            backend,
            &prompt,
            cfg,
            false,
            cfg.verifier_max_tokens,
            "pointwise",
            &tracker,
            |c| {
                let text = c.choices.first()?;
                let v = parse_json(text)?;
                let s = v.get("score")?.as_i64()?;
                if (0..=10).contains(&s) {
                    Some(s)
                } else {
                    None
                }
            },
        );
        // Ties keep the earliest retained candidate (documented choice;
        // the paper does not specify a pointwise tie-break).
        if let Some(s) = score {
            if s > best_score {
                best_score = s;
                best_pos = Some(pos);
            }
        }
    }
    let t = tracker.borrow();
    VerifierOutcome {
        chosen_position: best_pos.unwrap_or(0),
        comparisons: Vec::new(),
        usage: t.usage,
        stage_maxes: t.stage_maxes(),
        verifier_calls: t.calls,
    }
}

fn verify_pairwise<B: LlmBackend>(
    backend: &B,
    ctx: &StepContext,
    retained: &[Candidate],
    cfg: &MidHarnessConfig,
    decision_seed: u64,
    decision_only: bool,
) -> VerifierOutcome {
    let tracker = RefCell::new(Tracker::default());
    let commands: Vec<String> = retained.iter().map(|c| c.action.command.clone()).collect();
    let m = commands.len();
    let mut judge = |first: usize, second: usize, stage: Stage| -> Option<RawJudgement> {
        let (a_cmd, b_cmd) = (&commands[first], &commands[second]);
        if decision_only {
            let prompt = prompts::decision_only_prompt(ctx, a_cmd, b_cmd);
            call_and_parse(
                backend,
                &prompt,
                cfg,
                true,
                1,
                stage.as_str(),
                &tracker,
                |c| {
                    if let Some((la, lb)) = c.ab_logprobs {
                        let pa = decision_prob(la, lb);
                        return Some(RawJudgement {
                            weight: 1.0,
                            p_first: pa,
                        });
                    }
                    // Fallback: parse the emitted letter as a hard decision.
                    let text = c.choices.first()?.trim().to_uppercase();
                    if let Some(ch) = text.chars().next() {
                        if ch == 'A' {
                            return Some(RawJudgement {
                                weight: 1.0,
                                p_first: 1.0,
                            });
                        }
                        if ch == 'B' {
                            return Some(RawJudgement {
                                weight: 1.0,
                                p_first: 0.0,
                            });
                        }
                    }
                    None
                },
            )
        } else {
            let prompt = prompts::pairwise_prompt(ctx, a_cmd, b_cmd);
            call_and_parse(
                backend,
                &prompt,
                cfg,
                false,
                cfg.verifier_max_tokens,
                stage.as_str(),
                &tracker,
                |c| {
                    let text = c.choices.first()?;
                    let v = parse_json(text)?;
                    let j = validate_pairwise(&v)?;
                    let w = margin_weight(j.score_a, j.score_b);
                    let p_first = match j.winner {
                        Winner::A => 1.0,
                        Winner::B => 0.0,
                        Winner::Tie => 0.5,
                    };
                    Some(RawJudgement { weight: w, p_first })
                },
            )
        }
    };
    let result = run_tournament(m, cfg.pivots, decision_seed, &mut judge);
    let chosen = if result.no_valid_ring && !result.full {
        // Appendix B.2: any candidate with no valid incident ring
        // comparison -> return the first retained candidate.
        0
    } else {
        let ranking = rank_positions(m, &result.records, &result.ring_scores, &result.priorities);
        ranking.first().copied().unwrap_or(0)
    };
    let t = tracker.borrow();
    VerifierOutcome {
        chosen_position: chosen,
        comparisons: result.records,
        usage: t.usage,
        stage_maxes: t.stage_maxes(),
        verifier_calls: result.invoked,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_backend::{MockBackend, MockMode};
    use crate::types::StepContext;

    fn ctx() -> StepContext {
        StepContext {
            goal: "Fix TS6137 in the Jest app".into(),
            history_section: "Action 1: cat jest.config.js\nObservation: Tests failing: TS6137"
                .into(),
            state: "task=fix-jest-ts6137 fix_applied=false tests_passing=false".into(),
            step_index: 1,
        }
    }

    fn cand(i: usize, command: &str) -> Candidate {
        Candidate {
            index: i,
            action: crate::types::Action {
                tool: "bash".into(),
                command: command.into(),
                raw: command.into(),
            },
            valid: true,
            parse_error: None,
        }
    }

    #[test]
    fn pairwise_validation_rules() {
        let ok = serde_json::json!({"reasoning":"x","scores":{"A":6,"B":6},"winner":"B"});
        assert!(validate_pairwise(&ok).is_some()); // equal scores: B allowed, weight floor applies later
        let bad = serde_json::json!({"reasoning":"x","scores":{"A":8,"B":3},"winner":"B"});
        assert!(validate_pairwise(&bad).is_none()); // contradicts unequal scores
        let bad2 = serde_json::json!({"scores":{"A":0,"B":3},"winner":"B"});
        assert!(validate_pairwise(&bad2).is_none()); // out of range
    }

    #[test]
    fn pairwise_oracle_picks_correct_fix_among_eight() {
        let retained = vec![
            cand(0, "cat nestconfig.json"),
            cand(
                1,
                "printf '%s\\n' \"diagnostics: { exclude: ['TS6137'] }\" >> jest.config.js",
            ),
            cand(
                2,
                "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
            ),
            cand(3, "npm test"),
            cand(4, "npm install @types/user"),
            cand(5, "ls -la"),
            cand(6, "<task_complete>"),
            cand(7, "cat > tsconfig.test.json <<'EOF'\n{}\nEOF"),
        ];
        let backend = MockBackend::verifier(MockMode::Oracle, 0);
        let cfg = MidHarnessConfig::default();
        let out = verify(&backend, Mechanism::Pairwise, &ctx(), &retained, &cfg, 42);
        assert_eq!(
            out.chosen_position, 2,
            "chosen command: {}",
            retained[out.chosen_position].action.command
        );
        assert!(
            (22..=25).contains(&out.verifier_calls),
            "calls={}",
            out.verifier_calls
        );
    }

    #[test]
    fn listwise_oracle_first_letter_bias_not_present() {
        let retained = vec![
            cand(0, "cat jest.config.js"),
            cand(
                1,
                "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
            ),
        ];
        let backend = MockBackend::verifier(MockMode::Oracle, 0);
        let cfg = MidHarnessConfig::default();
        let out = verify(&backend, Mechanism::Listwise, &ctx(), &retained, &cfg, 7);
        assert_eq!(out.chosen_position, 1);
        assert_eq!(out.verifier_calls, 1);
    }

    #[test]
    fn pointwise_picks_highest_score() {
        let retained = vec![
            cand(0, "npm install @types/user"),
            cand(
                1,
                "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
            ),
            cand(2, "cat jest.config.js"),
        ];
        let backend = MockBackend::verifier(MockMode::Oracle, 0);
        let cfg = MidHarnessConfig::default();
        let out = verify(&backend, Mechanism::Pointwise, &ctx(), &retained, &cfg, 0);
        assert_eq!(out.chosen_position, 1);
        assert_eq!(out.verifier_calls, 3);
    }

    #[test]
    fn decision_only_picks_preferred() {
        let retained = vec![
            cand(0, "cat jest.config.js"),
            cand(
                1,
                "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
            ),
            cand(2, "npm test"),
            cand(3, "ls -la"),
        ];
        let backend = MockBackend::verifier(MockMode::Oracle, 0);
        let cfg = MidHarnessConfig::default();
        let out = verify(
            &backend,
            Mechanism::DecisionOnlyPairwise,
            &ctx(),
            &retained,
            &cfg,
            3,
        );
        assert_eq!(out.chosen_position, 1);
        assert_eq!(out.verifier_calls, 6); // full tournament at M=4
    }
}
