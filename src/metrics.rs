//! Evaluation metrics (Appendix B.1) and cost accounting (Appendix B.4).
//!
//! For `M` tasks and three runs per task, with `z_ij` the exact-success
//! indicator of run `j` on task `i`:
//! - Pass@1 = mean of `z_ij` over all runs
//! - Pass@3 = fraction of tasks solved by at least one run
//!
//! Uncertainty uses a paired task-level bootstrap (100,000 resamples in the
//! paper; configurable here) preserving pairing by task.

use crate::rng::Rng;
use crate::types::{ModelScale, RunResult, Usage};
use std::collections::BTreeMap;

pub fn pass_at_1(runs: &[RunResult]) -> f64 {
    if runs.is_empty() {
        return 0.0;
    }
    runs.iter().filter(|r| r.success).count() as f64 / runs.len() as f64
}

pub fn pass_at_3(runs: &[RunResult]) -> f64 {
    let mut by_task: BTreeMap<&str, bool> = BTreeMap::new();
    for r in runs {
        let e = by_task.entry(r.task_id.as_str()).or_insert(false);
        *e = *e || r.success;
    }
    if by_task.is_empty() {
        return 0.0;
    }
    by_task.values().filter(|s| **s).count() as f64 / by_task.len() as f64
}

/// Mean per-task success rate keyed by task id.
fn per_task_mean(runs: &[RunResult]) -> BTreeMap<String, f64> {
    let mut sums: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for r in runs {
        let e = sums.entry(r.task_id.clone()).or_default();
        e.0 += r.success as u64;
        e.1 += 1;
    }
    sums.into_iter()
        .map(|(k, (s, n))| (k, if n == 0 { 0.0 } else { s as f64 / n as f64 }))
        .collect()
}

/// Paired bootstrap CI for the Pass@1 difference (a - b) in percentage
/// points. Resamples whole tasks (their runs stay together), matching
/// Appendix C.4. Returns (point estimate, 2.5% percentile, 97.5%).
pub fn bootstrap_diff_ci(
    a: &[RunResult],
    b: &[RunResult],
    seed: u64,
    iterations: usize,
) -> (f64, f64, f64) {
    let ma = per_task_mean(a);
    let mb = per_task_mean(b);
    let tasks: Vec<&String> = ma.keys().filter(|k| mb.contains_key(*k)).collect();
    if tasks.is_empty() || iterations == 0 {
        return (0.0, 0.0, 0.0);
    }
    let diffs: Vec<f64> = tasks.iter().map(|t| (ma[*t] - mb[*t]) * 100.0).collect();
    let point = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut rng = Rng::new(seed ^ 0xB00757);
    let mut boots = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut sum = 0.0;
        for _ in 0..diffs.len() {
            sum += diffs[rng.below(diffs.len())];
        }
        boots.push(sum / diffs.len() as f64);
    }
    boots.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let lo = boots[(0.025 * (boots.len() - 1) as f64) as usize];
    let hi = boots[(0.975 * (boots.len() - 1) as f64) as usize];
    (point, lo, hi)
}

/// Reference-priced token cost in USD: (in_rate*I + out_rate*O) / 1e6,
/// with the paper's per-scale rates (Appendix B.4).
pub fn reference_cost(usage: Usage, scale: ModelScale) -> f64 {
    let (in_rate, out_rate) = scale.rates();
    (in_rate * usage.input_tokens as f64 + out_rate * usage.output_tokens as f64) / 1_000_000.0
}

pub fn mean_pot(runs: &[RunResult]) -> f64 {
    if runs.is_empty() {
        return 0.0;
    }
    runs.iter().map(|r| r.pot_tokens as f64).sum::<f64>() / runs.len() as f64
}

pub fn mean_verifier_output(runs: &[RunResult]) -> f64 {
    if runs.is_empty() {
        return 0.0;
    }
    runs.iter()
        .map(|r| r.verifier_output_tokens as f64)
        .sum::<f64>()
        / runs.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{Mechanism, Usage};

    fn run(task: &str, ok: bool) -> RunResult {
        RunResult {
            task_id: task.into(),
            config_label: "x".into(),
            mechanism: Mechanism::Base,
            n: 1,
            run_index: 0,
            seed: 0,
            success: ok,
            claimed_success: ok,
            verified_success: None,
            steps_used: 1,
            pot_tokens: 0,
            verifier_output_tokens: 0,
            total_usage: Usage::default(),
            records: Vec::new(),
        }
    }

    #[test]
    fn pass_at_1_and_3_definitions() {
        let runs = vec![
            run("a", true),
            run("a", false),
            run("a", false),
            run("b", false),
            run("b", true),
            run("b", false),
            run("c", false),
            run("c", false),
            run("c", false),
        ];
        assert!((pass_at_1(&runs) - 2.0 / 9.0).abs() < 1e-12);
        assert!((pass_at_3(&runs) - 2.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn bootstrap_ci_deterministic_and_ordered() {
        let a: Vec<_> = (0..20).map(|i| run(&format!("t{i}"), i % 2 == 0)).collect();
        let b: Vec<_> = (0..20).map(|i| run(&format!("t{i}"), false)).collect();
        let (d1, lo1, hi1) = bootstrap_diff_ci(&a, &b, 42, 2_000);
        let (d2, lo2, hi2) = bootstrap_diff_ci(&a, &b, 42, 2_000);
        assert_eq!((d1, lo1, hi1), (d2, lo2, hi2));
        assert!(lo1 <= d1 && d1 <= hi1);
        assert!(d1 > 0.0);
    }

    #[test]
    fn reference_cost_9b_rates() {
        let u = Usage {
            input_tokens: 1_000_000,
            output_tokens: 1_000_000,
        };
        let c = reference_cost(u, ModelScale::NineB);
        assert!((c - (0.08 + 0.13)).abs() < 1e-12);
        let c4 = reference_cost(u, ModelScale::FourB);
        assert!((c4 - (0.08 + 0.13) * 4.0 / 9.0).abs() < 1e-12);
        let c27 = reference_cost(u, ModelScale::TwentySevenB);
        assert!((c27 - (0.30 + 2.00)).abs() < 1e-12);
    }
}
