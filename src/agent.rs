//! Agent loops: the unchanged harness loop, with the Mid-Harness wrapper
//! plugged into the model call (Section 2 pseudocode).
//!
//! ```text
//! while not done:
//!     response = await model.generate(messages)   // wrapped when enabled
//!     actions, done = parse(response)
//!     obs = await env.execute(actions)
//!     messages = update(messages, response, obs)
//! ```

use crate::environment::{Environment, StepOutcome};
use crate::mid_harness::MidHarness;
use crate::prompts::{render_history, truncate_middle};
use crate::types::{ExecutedStep, Message, RunResult, StepContext, StepRecord, Usage};
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct AgentOptions {
    pub config_label: String,
    pub run_index: usize,
    pub seed: u64,
    pub extra_context: Option<String>,
}

/// Runs one episode on `env` through the (possibly wrapped) model.
/// Returns full telemetry including POT accounting (Eq. 5).
pub fn run_episode<G, V, E>(
    env: &mut E,
    harness: &MidHarness<G, V>,
    options: &AgentOptions,
) -> Result<RunResult>
where
    G: crate::backend::LlmBackend,
    V: crate::backend::LlmBackend,
    E: Environment,
{
    let cfg = &harness.config;
    let mut user_intro = format!(
        "{}\n\nInitial observation:\n{}",
        env.instruction(),
        env.initial_observation()
    );
    if let Some(extra) = &options.extra_context {
        user_intro.push_str(&format!("\n\nContext from a previous attempt:\n{extra}"));
    }
    let mut messages: Vec<Message> = vec![
        Message::system(format!(
            "You are an autonomous terminal agent.\nTask-ID: {}\nSolve the task with bash commands. Reason briefly (in <think> tags) then emit one command per step. When the task is fully verified complete, emit <task_complete>.",
            env.task_id()
        )),
        Message::user(user_intro),
    ];

    let mut executed: Vec<ExecutedStep> = Vec::new();
    let mut records: Vec<StepRecord> = Vec::new();
    let mut total_usage = Usage::default();
    let mut pot_tokens: u64 = 0;
    let mut verifier_output_tokens: u64 = 0;
    let mut finished = false;

    for step in 0..cfg.max_steps {
        let history_section = truncate_middle(&render_history(&executed), cfg.history_char_limit);
        let ctx = StepContext {
            goal: env.instruction().to_string(),
            history_section: history_section.clone(),
            state: env.state_summary(),
            step_index: step,
        };
        let generation = harness.generate(&messages, &ctx)?;
        total_usage.add(generation.generator_usage);
        total_usage.add(generation.verifier_usage);
        verifier_output_tokens += generation.verifier_usage.output_tokens;

        // POT (Eq. 5): longest sampled candidate + per-stage verifier maxima.
        let gen_pot = generation
            .candidate_output_tokens
            .iter()
            .max()
            .copied()
            .unwrap_or(0);
        let ver_pot: u64 = generation.verifier_stage_maxes.iter().sum();
        pot_tokens += gen_pot + ver_pot;

        let raw_chosen = generation
            .candidates
            .iter()
            .find(|c| c.index == generation.chosen_index)
            .map(|c| c.action.raw.clone())
            .unwrap_or_else(|| generation.action.command.clone());

        let outcome: StepOutcome = env.step(&generation.action);
        let done = outcome.done
            || crate::actions::is_completion(&generation.action.command, &cfg.completion_markers);
        executed.push(ExecutedStep {
            command: generation.action.command.clone(),
            observation: outcome.observation.clone(),
        });

        records.push(StepRecord {
            step,
            goal: ctx.goal.clone(),
            history_section,
            state: ctx.state.clone(),
            candidate_texts: generation
                .candidates
                .iter()
                .map(|c| c.action.raw.clone())
                .collect(),
            candidate_commands: generation
                .candidates
                .iter()
                .map(|c| c.action.command.clone())
                .collect(),
            chosen_index: generation.chosen_index,
            chosen_command: generation.action.command.clone(),
            observation: outcome.observation.clone(),
            done,
            comparisons: generation.comparisons.clone(),
            generator_usage: generation.generator_usage,
            verifier_usage: generation.verifier_usage,
            candidate_output_tokens: generation.candidate_output_tokens.clone(),
            verifier_stage_maxes: generation.verifier_stage_maxes.clone(),
        });

        messages.push(Message::assistant(raw_chosen));
        messages.push(Message::user(format!(
            "Observation:\n{}",
            outcome.observation
        )));

        if done {
            finished = true;
            break;
        }
    }
    let _ = finished;

    // Ground truth when a checker is configured; otherwise claimed completion.
    let claimed_success = env.is_success();
    let verified_success = env.check();
    Ok(RunResult {
        task_id: env.task_id().to_string(),
        config_label: options.config_label.clone(),
        mechanism: cfg.mechanism,
        n: harness.config.n,
        run_index: options.run_index,
        seed: options.seed,
        success: verified_success.unwrap_or(claimed_success),
        claimed_success,
        verified_success,
        steps_used: records.len(),
        pot_tokens,
        verifier_output_tokens,
        total_usage,
        records,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo_tasks::{demo_tasks, ScriptedEnv};
    use crate::mock_backend::{MockBackend, MockMode};
    use crate::types::{Mechanism, MidHarnessConfig};

    #[allow(clippy::field_reassign_with_default)]
    fn run(mech: Mechanism, n: usize, verifier: MockMode, seed: u64) -> RunResult {
        let task = demo_tasks().into_iter().next().unwrap();
        let mut env = ScriptedEnv::new(task);
        let mut cfg = MidHarnessConfig::default();
        cfg.mechanism = mech;
        cfg.n = n;
        cfg.seed = seed;
        cfg.max_steps = 12;
        let harness = MidHarness::new(
            MockBackend::generator(seed),
            MockBackend::verifier(verifier, 0),
            cfg,
        );
        let opts = AgentOptions {
            config_label: "test".into(),
            run_index: 0,
            seed,
            extra_context: None,
        };
        run_episode(&mut env, &harness, &opts).unwrap()
    }

    #[test]
    fn oracle_pairwise_completes_demo_task() {
        let r = run(Mechanism::Pairwise, 8, MockMode::Oracle, 5);
        assert!(
            r.success,
            "records: {:?}",
            r.records
                .iter()
                .map(|s| s.chosen_command.clone())
                .collect::<Vec<_>>()
        );
        assert!(r.pot_tokens > 0);
    }

    #[test]
    fn base_agent_runs_and_respects_step_cap() {
        let r = run(Mechanism::Base, 1, MockMode::Weak, 5);
        assert!(r.steps_used <= 12);
    }
}
