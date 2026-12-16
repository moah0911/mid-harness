//! Experiment runner for the deterministic demo matrix.
//!
//! Each configuration fixes a mechanism, candidate width, and verifier
//! kind. With the mock backend the matrix is fully reproducible; with a
//! real backend the same runner drives scripted demo tasks through an
//! OpenAI-compatible endpoint.

use crate::agent::{run_episode, AgentOptions};
use crate::backend::LlmBackend;
use crate::demo_tasks::{demo_tasks, DemoTask, ScriptedEnv};
use crate::environment::Environment;
use crate::mid_harness::MidHarness;
use crate::mock_backend::{MockBackend, MockMode};
use crate::types::{Mechanism, MidHarnessConfig, RunResult};
use anyhow::{bail, Result};

/// One experiment configuration.
#[derive(Clone, Debug)]
pub struct ExperimentSpec {
    pub label: String,
    pub mechanism: Mechanism,
    pub n: usize,
    pub verifier_mode: MockMode,
}

impl ExperimentSpec {
    pub fn base_agent() -> Self {
        Self {
            label: "base (N=1)".into(),
            mechanism: Mechanism::Base,
            n: 1,
            verifier_mode: MockMode::Weak,
        }
    }
    pub fn spec(label: &str, mechanism: Mechanism, n: usize, verifier_mode: MockMode) -> Self {
        Self {
            label: label.into(),
            mechanism,
            n,
            verifier_mode,
        }
    }
}

/// The default comparison matrix mirroring the paper's Figure 2 axes:
/// base agent, weak/heuristic self-verification mechanisms, and the
/// oracle (frontier-proxy) listwise verifier.
pub fn default_demo_specs() -> Vec<ExperimentSpec> {
    vec![
        ExperimentSpec::base_agent(),
        ExperimentSpec::spec(
            "listwise N=8 heuristic",
            Mechanism::Listwise,
            8,
            MockMode::Heuristic,
        ),
        ExperimentSpec::spec(
            "pointwise N=8 heuristic",
            Mechanism::Pointwise,
            8,
            MockMode::Heuristic,
        ),
        ExperimentSpec::spec(
            "pairwise N=8 heuristic",
            Mechanism::Pairwise,
            8,
            MockMode::Heuristic,
        ),
        ExperimentSpec::spec(
            "pairwise N=4 heuristic",
            Mechanism::Pairwise,
            4,
            MockMode::Heuristic,
        ),
        ExperimentSpec::spec(
            "decision-only N=8 heuristic",
            Mechanism::DecisionOnlyPairwise,
            8,
            MockMode::Heuristic,
        ),
        ExperimentSpec::spec("pairwise N=8 weak", Mechanism::Pairwise, 8, MockMode::Weak),
        ExperimentSpec::spec(
            "listwise N=8 oracle",
            Mechanism::Listwise,
            8,
            MockMode::Oracle,
        ),
        ExperimentSpec::spec(
            "pairwise N=8 oracle",
            Mechanism::Pairwise,
            8,
            MockMode::Oracle,
        ),
    ]
}

#[allow(clippy::field_reassign_with_default)]
fn run_one_mock(
    task: &DemoTask,
    spec: &ExperimentSpec,
    run_index: usize,
    seed: u64,
    max_steps: usize,
) -> Result<RunResult> {
    let mut env = ScriptedEnv::new(task.clone());
    let mut cfg = MidHarnessConfig::default();
    cfg.mechanism = spec.mechanism;
    cfg.n = spec.n;
    cfg.seed = seed;
    cfg.max_steps = max_steps;
    let harness = MidHarness::new(
        MockBackend::generator(seed.wrapping_add(run_index as u64)),
        MockBackend::verifier(spec.verifier_mode, seed),
        cfg,
    );
    let opts = AgentOptions {
        config_label: spec.label.clone(),
        run_index,
        seed,
        extra_context: None,
    };
    run_episode(&mut env, &harness, &opts)
}

/// Runs the mock demo matrix over the scripted tasks. Deterministic given
/// `seed`.
pub fn run_demo_matrix(
    specs: &[ExperimentSpec],
    task_ids: &[String],
    runs_per_task: usize,
    seed: u64,
    max_steps: usize,
) -> Result<Vec<RunResult>> {
    let tasks = demo_tasks();
    let selected: Vec<&DemoTask> = if task_ids.is_empty() {
        tasks.iter().collect()
    } else {
        let mut out = Vec::new();
        for id in task_ids {
            match tasks.iter().find(|t| t.id == id) {
                Some(t) => out.push(t),
                None => bail!(
                    "unknown demo task '{id}' (known: {})",
                    tasks.iter().map(|t| t.id).collect::<Vec<_>>().join(", ")
                ),
            }
        }
        out
    };
    let mut results = Vec::new();
    for spec in specs {
        for task in &selected {
            for r in 0..runs_per_task {
                let run_seed = seed ^ (r as u64).wrapping_mul(0x2545F4914F6CDD1D);
                results.push(run_one_mock(task, spec, r, run_seed, max_steps)?);
            }
        }
    }
    Ok(results)
}

/// Runs one generic matrix with caller-supplied backend factories. Used by
/// the CLI `run` command with a real OpenAI-compatible backend over the
/// scripted demo environment.
#[allow(clippy::field_reassign_with_default)]
pub fn run_matrix_with_backends<G, V, GF, VF>(
    specs: &[ExperimentSpec],
    task_ids: &[String],
    runs_per_task: usize,
    seed: u64,
    max_steps: usize,
    make_generator: GF,
    make_verifier: VF,
) -> Result<Vec<RunResult>>
where
    G: LlmBackend,
    V: LlmBackend,
    GF: Fn(u64) -> G,
    VF: Fn(MockMode, u64) -> V,
{
    let tasks = demo_tasks();
    let selected: Vec<&DemoTask> = if task_ids.is_empty() {
        tasks.iter().collect()
    } else {
        let mut out = Vec::new();
        for id in task_ids {
            match tasks.iter().find(|t| t.id == id) {
                Some(t) => out.push(t),
                None => bail!("unknown demo task '{id}'"),
            }
        }
        out
    };
    let mut results = Vec::new();
    for spec in specs {
        for task in &selected {
            for r in 0..runs_per_task {
                let run_seed = seed ^ (r as u64).wrapping_mul(0x2545F4914F6CDD1D);
                let mut cfg = MidHarnessConfig::default();
                cfg.mechanism = spec.mechanism;
                cfg.n = spec.n;
                cfg.seed = run_seed;
                cfg.max_steps = max_steps;
                let harness = MidHarness::new(
                    make_generator(run_seed),
                    make_verifier(spec.verifier_mode, run_seed),
                    cfg,
                );
                let mut env = ScriptedEnv::new((*task).clone());
                let opts = AgentOptions {
                    config_label: spec.label.clone(),
                    run_index: r,
                    seed: run_seed,
                    extra_context: None,
                };
                results.push(run_episode(&mut env, &harness, &opts)?);
            }
        }
    }
    Ok(results)
}

/// Runs a single episode in an arbitrary environment (Docker/local) with
/// caller-supplied backends. Used by `mid-harness run --env docker`.
#[allow(clippy::field_reassign_with_default, clippy::too_many_arguments)]
pub fn run_single<G: LlmBackend, V: LlmBackend, E: Environment>(
    env: &mut E,
    generator: G,
    verifier: V,
    mechanism: Mechanism,
    n: usize,
    seed: u64,
    max_steps: usize,
    label: &str,
) -> Result<RunResult> {
    let mut cfg = MidHarnessConfig::default();
    cfg.mechanism = mechanism;
    cfg.n = n;
    cfg.seed = seed;
    cfg.max_steps = max_steps;
    let harness = MidHarness::new(generator, verifier, cfg);
    let opts = AgentOptions {
        config_label: label.into(),
        run_index: 0,
        seed,
        extra_context: None,
    };
    run_episode(env, &harness, &opts)
}
