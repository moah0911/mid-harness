//! Trajectory-level scaling composed with action-level scaling
//! (paper Section 6.1):
//! - **Best-of-T**: run `T` independent trajectories (each optionally with
//!   Mid-Harness inside), then a pivot tournament over the completed
//!   trajectories picks one output.
//! - **Sequential Refine (SR)**: summarize a run in the five fields
//!   (Goal / Completed / Failed attempts / Current state / Next steps),
//!   then start a fresh run in a fresh environment guided by the summary.

use crate::agent::{run_episode, AgentOptions};
use crate::aggregation::margin_weight;
use crate::backend::LlmBackend;
use crate::environment::Environment;
use crate::mid_harness::MidHarness;
use crate::prompts;
use crate::tournament::{run_tournament, RawJudgement, Stage};
use crate::types::{Message, MidHarnessConfig, RunResult, Usage};
use anyhow::Result;

fn render_trajectory(run: &RunResult) -> String {
    let mut out = String::new();
    for r in &run.records {
        out.push_str(&format!("$ {}\n{}\n", r.chosen_command, r.observation));
    }
    if out.is_empty() {
        "(empty trajectory)".into()
    } else {
        out
    }
}

/// Summarizes a run with the five Sequential Refine fields.
pub fn summarize_run<B: LlmBackend>(backend: &B, run: &RunResult, goal: &str) -> Result<String> {
    let prompt = prompts::summary_prompt(goal, &render_trajectory(run));
    let req = crate::types::CompletionRequest {
        messages: vec![Message::user(prompt)],
        n: 1,
        temperature: 0.0,
        max_tokens: 1024,
        logprob_ab: false,
        disable_thinking: true,
    };
    let completion = backend.complete(&req)?;
    Ok(completion.choices.first().cloned().unwrap_or_default())
}

/// Outcome of a Best-of-T selection: the winning run plus its index.
#[derive(Clone, Debug)]
pub struct BestOfOutcome {
    pub winner_index: usize,
    pub runs: Vec<RunResult>,
    pub verifier_usage: Usage,
}

/// Runs `t` trajectories from `env_factory` (each through `harness`) and
/// selects one with a pivot tournament judged by `trajectory_verifier`.
/// With `repeats > 1` each comparison is judged repeatedly and averaged,
/// mirroring the paper's trajectory verifier (one pivot, two repeats).
pub fn best_of_t<G, V, TV, E, F>(
    harness: &MidHarness<G, V>,
    trajectory_verifier: &TV,
    t: usize,
    repeats: usize,
    env_factory: &mut F,
    options: &AgentOptions,
) -> Result<BestOfOutcome>
where
    G: LlmBackend,
    V: LlmBackend,
    TV: LlmBackend,
    E: Environment,
    F: FnMut() -> Result<E>,
{
    let mut runs = Vec::new();
    for i in 0..t {
        let mut opts = options.clone();
        opts.run_index = i;
        let mut env = env_factory()?;
        runs.push(run_episode(&mut env, harness, &opts)?);
    }
    if runs.is_empty() {
        return Ok(BestOfOutcome {
            winner_index: 0,
            runs,
            verifier_usage: Usage::default(),
        });
    }
    if runs.len() == 1 {
        return Ok(BestOfOutcome {
            winner_index: 0,
            runs,
            verifier_usage: Usage::default(),
        });
    }
    let goal = runs[0]
        .records
        .first()
        .map(|r| r.goal.clone())
        .unwrap_or_default();
    let summaries: Vec<String> = runs.iter().map(render_trajectory).collect();
    let cfg = MidHarnessConfig::default();
    let mut usage = Usage::default();
    let mut judge = |first: usize, second: usize, _stage: Stage| -> Option<RawJudgement> {
        let prompt =
            prompts::trajectory_pairwise_prompt(&goal, &summaries[first], &summaries[second]);
        let mut p_sum = 0.0;
        let mut w_sum = 0.0;
        let mut ok = 0usize;
        for _ in 0..repeats.max(1) {
            let (j, u) = crate::verifiers::judge_pair(trajectory_verifier, &prompt, &cfg)?;
            usage.add(u);
            let w = margin_weight(j.score_a, j.score_b);
            let p = match j.winner {
                crate::verifiers::Winner::A => 1.0,
                crate::verifiers::Winner::B => 0.0,
                crate::verifiers::Winner::Tie => 0.5,
            };
            p_sum += w * p;
            w_sum += w;
            ok += 1;
        }
        if ok == 0 || w_sum == 0.0 {
            None
        } else {
            Some(RawJudgement {
                weight: w_sum / ok as f64,
                p_first: p_sum / w_sum,
            })
        }
    };
    // One pivot for trajectory verification (paper B.1), K=1; the
    // tournament falls back to full round-robin for small T.
    let result = run_tournament(runs.len(), 1, harness.config.seed ^ 0xB357, &mut judge);
    let ranking = crate::aggregation::rank_positions(
        runs.len(),
        &result.records,
        &result.ring_scores,
        &result.priorities,
    );
    let winner_index = if result.no_valid_ring && !result.full {
        0
    } else {
        ranking.first().copied().unwrap_or(0)
    };
    Ok(BestOfOutcome {
        winner_index,
        runs,
        verifier_usage: usage,
    })
}

/// Sequential Refine: `rounds` fresh runs, each guided by a summary of the
/// previous run. Returns all runs plus the final (returned) run index.
pub fn sequential_refine<G, V, S, E, F>(
    harness: &MidHarness<G, V>,
    summarizer: &S,
    rounds: usize,
    env_factory: &mut F,
    options: &AgentOptions,
) -> Result<(Vec<RunResult>, usize)>
where
    G: LlmBackend,
    V: LlmBackend,
    S: LlmBackend,
    E: Environment,
    F: FnMut() -> Result<E>,
{
    let mut runs = Vec::new();
    let mut extra_context: Option<String> = None;
    for r in 0..=rounds {
        let mut opts = options.clone();
        opts.run_index = r;
        opts.extra_context = extra_context.clone();
        let mut env = env_factory()?;
        let goal = env.instruction().to_string();
        let run = run_episode(&mut env, harness, &opts)?;
        runs.push(run);
        if r < rounds {
            let summary = summarize_run(summarizer, runs.last().unwrap(), &goal)?;
            extra_context = Some(summary);
        }
    }
    let last = runs.len() - 1;
    Ok((runs, last))
}
