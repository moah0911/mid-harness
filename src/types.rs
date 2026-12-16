//! Core data types shared across the crate.

use serde::{Deserialize, Serialize};

/// A chat message exchanged with a backend.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: content.into(),
        }
    }
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: content.into(),
        }
    }
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: content.into(),
        }
    }
}

/// Input/output token usage for one or more model calls.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn add(&mut self, other: Usage) {
        self.input_tokens += other.input_tokens;
        self.output_tokens += other.output_tokens;
    }
    pub fn total(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// One completion request to a backend.
#[derive(Clone, Debug)]
pub struct CompletionRequest {
    pub messages: Vec<Message>,
    /// Number of sampled completions (generator `n=N`; verifiers use 1).
    pub n: usize,
    pub temperature: f64,
    pub max_tokens: u64,
    /// Ask the backend for first-position A/B log-probabilities
    /// (decision-only pairwise verification, Eq. 4).
    pub logprob_ab: bool,
    /// Ask the backend to disable model thinking for this call
    /// (paper Table 4: verifier thinking Off). OpenAI-compatible
    /// backends forward this as `chat_template_kwargs.enable_thinking=false`
    /// (vLLM/NIM style); mock backends ignore it.
    pub disable_thinking: bool,
}

/// One completion response.
#[derive(Clone, Debug)]
pub struct Completion {
    /// One text per choice (`n` choices for generator calls, 1 otherwise).
    pub choices: Vec<String>,
    /// Output-token count per choice (for parallelized-output-token accounting).
    pub choice_output_tokens: Vec<u64>,
    pub usage: Usage,
    /// `(logprob A, logprob B)` at the first output position, if requested
    /// and available.
    pub ab_logprobs: Option<(f64, f64)>,
}

impl Completion {
    pub fn single(text: String, usage: Usage) -> Self {
        let out = usage.output_tokens;
        Self {
            choices: vec![text],
            choice_output_tokens: vec![out],
            usage,
            ab_logprobs: None,
        }
    }
}

/// A parsed action proposed by the generator.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Action {
    /// Tool name, e.g. "bash".
    pub tool: String,
    /// The executable command string.
    pub command: String,
    /// The raw model output this action was parsed from.
    pub raw: String,
}

/// One sampled candidate action at a step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidate {
    /// Index in the generator's sampled list (0-based, sampling order).
    pub index: usize,
    pub action: Action,
    /// True when tool parsing succeeded.
    pub valid: bool,
    pub parse_error: Option<String>,
}

/// Verification mechanism (paper Section 2.2 + Appendix B.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mechanism {
    /// N=1 base agent behaviour: execute the single sampled action.
    Base,
    /// Execute the first parsable candidate; no model-based verification.
    FirstRunnable,
    /// One verifier call over the whole set; returns a letter.
    Listwise,
    /// One scalar score per candidate; argmax wins.
    Pointwise,
    /// Pairwise A/B preference + scores (1-10), margin-weighted win rates.
    Pairwise,
    /// Pairwise single-token A/B decision, normalized log-probs (Eq. 4).
    DecisionOnlyPairwise,
}

/// Configuration for the Mid-Harness wrapper. Defaults mirror Table 4 of the
/// paper (TMAX-9B settings: temperature 0.8 generator, verifier temperature
/// 0, 64 steps, K=4 pivots).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MidHarnessConfig {
    /// Candidate width N.
    pub n: usize,
    pub mechanism: Mechanism,
    pub generator_temperature: f64,
    pub verifier_temperature: f64,
    pub generator_max_tokens: u64,
    pub verifier_max_tokens: u64,
    pub max_steps: usize,
    /// Master seed; per-step decision seeds are derived from it.
    pub seed: u64,
    /// Number of pivots K in the ring+pivot tournament.
    pub pivots: usize,
    /// History truncation applied to verifier prompts, in characters.
    pub history_char_limit: usize,
    /// Extra attempts to obtain valid verifier JSON before treating a
    /// response as invalid. Invalid responses are excluded, never ties.
    pub repair_attempts: usize,
    /// Command substrings that mark task completion.
    pub completion_markers: Vec<String>,
}

impl Default for MidHarnessConfig {
    fn default() -> Self {
        Self {
            n: 8,
            mechanism: Mechanism::Pairwise,
            generator_temperature: 0.8,
            verifier_temperature: 0.0,
            generator_max_tokens: 16_384,
            verifier_max_tokens: 2_048,
            max_steps: 64,
            seed: 0,
            pivots: 4,
            history_char_limit: 8_000,
            repair_attempts: 1,
            completion_markers: vec!["<task_complete>".into()],
        }
    }
}

/// The verifier-visible context at one step: the original task, executed
/// history, and current terminal state. Generator reasoning is excluded.
#[derive(Clone, Debug)]
pub struct StepContext {
    pub goal: String,
    pub history_section: String,
    pub state: String,
    pub step_index: usize,
}

/// One executed action + observation pair (an element of the history h_t).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExecutedStep {
    pub command: String,
    pub observation: String,
}

/// A single valid pairwise comparison outcome used by aggregation.
/// `i`/`j` are positions in the retained (valid, deduplicated) candidate
/// list; `p_i + p_j == 1`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComparisonRecord {
    /// Sequential stage identifier: "full", "ring", or "pivot".
    pub stage: String,
    pub i: usize,
    pub j: usize,
    pub weight: f64,
    pub p_i: f64,
    pub p_j: f64,
}

/// Telemetry for one agent step.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StepRecord {
    pub step: usize,
    pub goal: String,
    pub history_section: String,
    pub state: String,
    /// Raw sampled texts in sampling order.
    pub candidate_texts: Vec<String>,
    /// Parsed commands in sampling order.
    pub candidate_commands: Vec<String>,
    /// Sampling index of the executed candidate.
    pub chosen_index: usize,
    pub chosen_command: String,
    pub observation: String,
    pub done: bool,
    pub comparisons: Vec<ComparisonRecord>,
    pub generator_usage: Usage,
    pub verifier_usage: Usage,
    pub candidate_output_tokens: Vec<u64>,
    /// Max output tokens per sequential verifier stage in this step
    /// (for parallelized output tokens, Eq. 5).
    pub verifier_stage_maxes: Vec<u64>,
}

/// Telemetry for one complete run (one task attempt).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunResult {
    pub task_id: String,
    pub config_label: String,
    pub mechanism: Mechanism,
    pub n: usize,
    pub run_index: usize,
    pub seed: u64,
    /// Effective success: the checker verdict when a checker is configured,
    /// otherwise the agent's claimed completion.
    pub success: bool,
    /// The agent claimed completion (emitted the completion marker and the
    /// environment accepted it), before any external checker ran.
    #[serde(default)]
    pub claimed_success: bool,
    /// External checker verdict when configured (`Some(true/false)`),
    /// `None` for environments without a checker.
    #[serde(default)]
    pub verified_success: Option<bool>,
    pub steps_used: usize,
    /// Parallelized output tokens (Eq. 5).
    pub pot_tokens: u64,
    /// Sum of verifier output tokens across all verifier calls.
    pub verifier_output_tokens: u64,
    pub total_usage: Usage,
    pub records: Vec<StepRecord>,
}

/// Model scale used for reference-priced token costs (Appendix B.4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelScale {
    FourB,
    NineB,
    TwentySevenB,
}

impl ModelScale {
    /// (USD per million input tokens, USD per million output tokens).
    pub fn rates(&self) -> (f64, f64) {
        match self {
            // 9B rates scaled by 4/9 (paper Appendix B.4).
            ModelScale::FourB => (0.08 * 4.0 / 9.0, 0.13 * 4.0 / 9.0),
            ModelScale::NineB => (0.08, 0.13),
            ModelScale::TwentySevenB => (0.30, 2.00),
        }
    }
}
