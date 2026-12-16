//! The Mid-Harness model-call wrapper (paper Section 2):
//!
//! ```text
//! async def generate(messages):
//! -   return await llm.generate(messages)
//! +   candidates = await llm.generate(messages, n=N)
//! +   return await verify(llm, messages, candidates)
//! ```
//!
//! The generator and harness are unchanged; exactly one sampled candidate
//! is returned for execution and the rest are discarded.

use crate::actions::{parse_candidates, retained_candidates};
use crate::backend::LlmBackend;
use crate::rng::derive_seed;
use crate::types::{
    Action, Candidate, ComparisonRecord, CompletionRequest, Mechanism, Message, MidHarnessConfig,
    StepContext, Usage,
};
use anyhow::Result;

/// Result of one wrapped model call.
#[derive(Clone, Debug)]
pub struct GenerationOutcome {
    /// The action forwarded to the harness.
    pub action: Action,
    /// Sampling index of the chosen candidate.
    pub chosen_index: usize,
    /// All sampled candidates in sampling order.
    pub candidates: Vec<Candidate>,
    /// Retained (valid, deduplicated) candidates in sampling order.
    pub retained: Vec<Candidate>,
    pub comparisons: Vec<ComparisonRecord>,
    pub generator_usage: Usage,
    pub verifier_usage: Usage,
    /// Output tokens per sampled candidate (generator stage of POT).
    pub candidate_output_tokens: Vec<u64>,
    /// Max verifier output tokens per sequential stage.
    pub verifier_stage_maxes: Vec<u64>,
    pub verifier_calls: usize,
}

pub struct MidHarness<G: LlmBackend, V: LlmBackend> {
    pub generator: G,
    pub verifier: V,
    pub config: MidHarnessConfig,
}

impl<G: LlmBackend, V: LlmBackend> MidHarness<G, V> {
    pub fn new(generator: G, verifier: V, config: MidHarnessConfig) -> Self {
        Self {
            generator,
            verifier,
            config,
        }
    }

    fn sample_n(&self) -> usize {
        match self.config.mechanism {
            Mechanism::Base => 1,
            _ => self.config.n.max(1),
        }
    }

    /// Samples `N` candidates from the same history and returns exactly one
    /// verified action.
    pub fn generate(&self, messages: &[Message], ctx: &StepContext) -> Result<GenerationOutcome> {
        let req = CompletionRequest {
            messages: messages.to_vec(),
            n: self.sample_n(),
            temperature: self.config.generator_temperature,
            max_tokens: self.config.generator_max_tokens,
            logprob_ab: false,
            disable_thinking: false,
        };
        let completion = self.generator.complete(&req)?;
        let generator_usage = completion.usage;
        let candidate_output_tokens = completion.choice_output_tokens.clone();
        let candidates = parse_candidates(&completion.choices);
        let retained = retained_candidates(&candidates);

        let base_outcome = |chosen: &Candidate,
                            comparisons: Vec<ComparisonRecord>,
                            verifier_usage: Usage,
                            stage_maxes: Vec<u64>,
                            calls: usize| GenerationOutcome {
            action: chosen.action.clone(),
            chosen_index: chosen.index,
            candidates: candidates.clone(),
            retained: retained.clone(),
            comparisons,
            generator_usage,
            verifier_usage,
            candidate_output_tokens: candidate_output_tokens.clone(),
            verifier_stage_maxes: stage_maxes,
            verifier_calls: calls,
        };

        // Fallback (Appendix B.2): no valid candidate -> first sampled.
        if retained.is_empty() {
            let first = candidates.first().cloned().unwrap_or(Candidate {
                index: 0,
                action: Action {
                    tool: "bash".into(),
                    command: String::new(),
                    raw: String::new(),
                },
                valid: false,
                parse_error: Some("no candidates returned".into()),
            });
            return Ok(base_outcome(
                &first,
                Vec::new(),
                Usage::default(),
                Vec::new(),
                0,
            ));
        }
        // Single distinct valid candidate -> no verification calls.
        if retained.len() == 1 || matches!(self.config.mechanism, Mechanism::Base) {
            let chosen = &retained[0];
            // For the base agent (N=1) the chosen candidate is the single
            // sampled one; retained[0] coincides when it parses. When the
            // single sample does not parse, fall back to it directly.
            let chosen = if matches!(self.config.mechanism, Mechanism::Base) {
                candidates.first().unwrap_or(chosen)
            } else {
                chosen
            };
            return Ok(base_outcome(
                chosen,
                Vec::new(),
                Usage::default(),
                Vec::new(),
                0,
            ));
        }
        // First-runnable proxy: first parsable candidate, no verifier.
        if matches!(self.config.mechanism, Mechanism::FirstRunnable) {
            return Ok(base_outcome(
                &retained[0].clone(),
                Vec::new(),
                Usage::default(),
                Vec::new(),
                0,
            ));
        }

        // Per-step decision seed: master seed + step + history fingerprint.
        let fingerprint = ctx.goal.len() as u64
            ^ (ctx.history_section.len() as u64).wrapping_mul(0x100000001b3)
            ^ (ctx.step_index as u64).wrapping_mul(0x9E3779B97F4A7C15);
        let decision_seed = derive_seed(self.config.seed ^ fingerprint, ctx.step_index as u64);

        let outcome = crate::verifiers::verify(
            &self.verifier,
            self.config.mechanism,
            ctx,
            &retained,
            &self.config,
            decision_seed,
        );
        let chosen = &retained[outcome.chosen_position];
        Ok(base_outcome(
            chosen,
            outcome.comparisons,
            outcome.usage,
            outcome.stage_maxes,
            outcome.verifier_calls,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock_backend::{MockBackend, MockMode};
    use crate::types::Message;

    #[allow(clippy::field_reassign_with_default)]
    fn harness(
        mechanism: Mechanism,
        n: usize,
        verifier_mode: MockMode,
    ) -> MidHarness<MockBackend, MockBackend> {
        let mut cfg = MidHarnessConfig::default();
        cfg.mechanism = mechanism;
        cfg.n = n;
        cfg.seed = 11;
        MidHarness::new(
            MockBackend::generator(5),
            MockBackend::verifier(verifier_mode, 0),
            cfg,
        )
    }

    fn messages() -> Vec<Message> {
        vec![
            Message::system("You are a terminal agent.\nTask-ID: fix-jest-ts6137"),
            Message::user("Repair so Jest tests pass (error TS6137)."),
            Message::user("Observation: Tests failing: TS6137"),
        ]
    }

    fn ctx() -> StepContext {
        StepContext {
            goal: "Repair so Jest tests pass (error TS6137)".into(),
            history_section: "Action 1: cat jest.config.js\nObservation: Tests failing: TS6137"
                .into(),
            state: "task=fix-jest-ts6137 fix_applied=false tests_passing=false".into(),
            step_index: 1,
        }
    }

    #[test]
    fn base_mechanism_samples_once() {
        let h = harness(Mechanism::Base, 8, MockMode::Weak);
        let out = h.generate(&messages(), &ctx()).unwrap();
        assert_eq!(out.candidates.len(), 1);
        assert_eq!(out.verifier_calls, 0);
    }

    #[test]
    fn pairwise_returns_one_candidate_with_tournament_calls() {
        let h = harness(Mechanism::Pairwise, 8, MockMode::Oracle);
        let out = h.generate(&messages(), &ctx()).unwrap();
        assert!(out.verifier_calls >= 22, "calls={}", out.verifier_calls);
        assert_eq!(
            out.chosen_index,
            out.retained
                .iter()
                .find(|c| c.action.command == out.action.command)
                .map(|c| c.index)
                .unwrap_or(usize::MAX)
        );
    }

    #[test]
    fn first_runnable_skips_verifier() {
        let h = harness(Mechanism::FirstRunnable, 8, MockMode::Weak);
        let out = h.generate(&messages(), &ctx()).unwrap();
        assert_eq!(out.verifier_calls, 0);
        assert_eq!(out.chosen_index, out.retained[0].index);
    }
}
