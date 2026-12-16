//! End-to-end integration tests crossing the public seams:
//! backend → wrapper → verifier/tournament → agent → environment → metrics,
//! plus the distillation dataset pipeline.

use mid_harness::agent::{run_episode, AgentOptions};
use mid_harness::demo_tasks::{demo_tasks, ScriptedEnv};
use mid_harness::distillation::{analyze_agreement, balance_examples, TeacherExample};
use mid_harness::metrics::{pass_at_1, pass_at_3};
use mid_harness::mid_harness::MidHarness;
use mid_harness::mock_backend::{MockBackend, MockMode};
use mid_harness::runner::{default_demo_specs, run_demo_matrix};
use mid_harness::types::{Mechanism, MidHarnessConfig};

#[allow(clippy::field_reassign_with_default)]
fn run_task(
    task_idx: usize,
    mechanism: Mechanism,
    n: usize,
    verifier: MockMode,
    seed: u64,
) -> mid_harness::types::RunResult {
    let task = demo_tasks().into_iter().nth(task_idx).unwrap();
    let mut env = ScriptedEnv::new(task);
    let mut cfg = MidHarnessConfig::default();
    cfg.mechanism = mechanism;
    cfg.n = n;
    cfg.seed = seed;
    cfg.max_steps = 12;
    let harness = MidHarness::new(
        MockBackend::generator(seed),
        MockBackend::verifier(verifier, 0),
        cfg,
    );
    let opts = AgentOptions {
        config_label: "integration".into(),
        run_index: 0,
        seed,
        extra_context: None,
    };
    run_episode(&mut env, &harness, &opts).unwrap()
}

#[test]
fn oracle_pairwise_succeeds_on_all_demo_tasks() {
    for idx in 0..3 {
        let r = run_task(
            idx,
            Mechanism::Pairwise,
            8,
            MockMode::Oracle,
            5 + idx as u64,
        );
        assert!(
            r.success,
            "task {idx} failed; chosen: {:?}",
            r.records
                .iter()
                .map(|s| s.chosen_command.as_str())
                .collect::<Vec<_>>()
        );
        assert!(
            r.records.last().map(|s| s.done).unwrap_or(false),
            "task {idx} did not finish with a done step"
        );
    }
}

#[test]
fn demo_matrix_produces_all_configs_and_oracle_beats_base() {
    let results = run_demo_matrix(&default_demo_specs(), &[], 3, 1, 12).unwrap();
    assert_eq!(results.len(), 9 * 3 * 3);
    let base: Vec<_> = results
        .iter()
        .filter(|r| r.config_label.starts_with("base"))
        .cloned()
        .collect();
    let oracle: Vec<_> = results
        .iter()
        .filter(|r| r.config_label.contains("oracle"))
        .cloned()
        .collect();
    assert!(
        pass_at_1(&oracle) > pass_at_1(&base),
        "oracle={} base={}",
        pass_at_1(&oracle),
        pass_at_1(&base)
    );
    // Structured telemetry sanity: every N=8 pairwise run used a tournament.
    for r in results
        .iter()
        .filter(|r| r.config_label.contains("pairwise") && r.config_label.contains("N=8"))
    {
        assert!(r.records.iter().all(|s| s.comparisons.is_empty()
            || s.comparisons.len() >= 8
            || s.candidate_commands.len() <= 4));
    }
    let _ = pass_at_3(&results.clone());
}

#[test]
fn decision_only_end_to_end() {
    let r = run_task(0, Mechanism::DecisionOnlyPairwise, 8, MockMode::Oracle, 9);
    assert!(
        r.success,
        "chosen: {:?}",
        r.records
            .iter()
            .map(|s| s.chosen_command.clone())
            .collect::<Vec<_>>()
    );
}

#[test]
fn listwise_and_pointwise_end_to_end_runs_complete() {
    for mech in [Mechanism::Listwise, Mechanism::Pointwise] {
        let r = run_task(1, mech, 8, MockMode::Heuristic, 3);
        assert!(r.steps_used >= 1 && r.steps_used <= 12);
    }
}

#[test]
fn distill_pipeline_round_trip() {
    let mk = |pair: &str, winner: &str, sa: i64, sb: i64| TeacherExample {
        pair_id: pair.into(),
        state_id: "s1".into(),
        goal: "g".into(),
        history_section: "h".into(),
        state: "st".into(),
        candidate_a_id: 0,
        candidate_b_id: 1,
        candidate_a: "cmd a".into(),
        candidate_b: "cmd b".into(),
        reasoning: "because".into(),
        score_a: sa,
        score_b: sb,
        winner: winner.into(),
    };
    let teacher = vec![
        mk("p1", "A", 9, 2),
        mk("p2", "B", 3, 8),
        mk("p3", "A", 7, 4),
    ];
    let student = teacher.clone();
    let report = analyze_agreement(&teacher, &student).unwrap();
    assert_eq!(report.pairwise_agreement, 1.0);
    assert_eq!(report.score_mae, 0.0);
    let balanced = balance_examples(teacher);
    // A=2, B=1 -> downsample A to 1.
    assert_eq!(balanced.len(), 2);
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn best_of_t_composition_runs_and_selects() {
    use mid_harness::scaling::best_of_t;
    let task = demo_tasks().into_iter().next().unwrap();
    let mut cfg = MidHarnessConfig::default();
    cfg.mechanism = Mechanism::Pairwise;
    cfg.n = 8;
    cfg.seed = 5;
    cfg.max_steps = 12;
    let harness = MidHarness::new(
        MockBackend::generator(5),
        MockBackend::verifier(MockMode::Oracle, 0),
        cfg,
    );
    let trajectory_verifier = MockBackend::verifier(MockMode::Heuristic, 0);
    let mut factory = || Ok(ScriptedEnv::new(task.clone()));
    let opts = AgentOptions {
        config_label: "best-of-t".into(),
        run_index: 0,
        seed: 5,
        extra_context: None,
    };
    let outcome = best_of_t(&harness, &trajectory_verifier, 3, 1, &mut factory, &opts).unwrap();
    assert_eq!(outcome.runs.len(), 3);
    assert!(outcome.winner_index < 3);
    // With oracle action verification every source run succeeds, so the
    // selected run must be a successful one.
    assert!(outcome.runs[outcome.winner_index].success);
    assert!(outcome.runs.iter().all(|r| r.success));
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn sequential_refine_composition_runs() {
    use mid_harness::scaling::sequential_refine;
    let task = demo_tasks().into_iter().next().unwrap();
    let mut cfg = MidHarnessConfig::default();
    cfg.mechanism = Mechanism::Pairwise;
    cfg.n = 8;
    cfg.seed = 5;
    cfg.max_steps = 12;
    let harness = MidHarness::new(
        MockBackend::generator(5),
        MockBackend::verifier(MockMode::Oracle, 0),
        cfg,
    );
    let summarizer = MockBackend::generator(0);
    let mut factory = || Ok(ScriptedEnv::new(task.clone()));
    let opts = AgentOptions {
        config_label: "sr".into(),
        run_index: 0,
        seed: 5,
        extra_context: None,
    };
    let (runs, last) = sequential_refine(&harness, &summarizer, 1, &mut factory, &opts).unwrap();
    assert_eq!(runs.len(), 2);
    assert_eq!(last, 1);
    assert!(runs[last].success);
}
