//! Markdown reporting grouped by experiment configuration.

use crate::metrics::{mean_pot, mean_verifier_output, pass_at_1, pass_at_3, reference_cost};
use crate::types::{ModelScale, RunResult};
use std::collections::BTreeMap;

/// Groups runs by config label preserving first-seen order via a stable
/// insertion log kept alongside the values.
pub fn group_by_config(runs: &[RunResult]) -> Vec<(String, Vec<RunResult>)> {
    let mut order: Vec<String> = Vec::new();
    let mut map: BTreeMap<String, Vec<RunResult>> = BTreeMap::new();
    for r in runs {
        if !map.contains_key(&r.config_label) {
            order.push(r.config_label.clone());
        }
        map.entry(r.config_label.clone())
            .or_default()
            .push(r.clone());
    }
    order
        .into_iter()
        .map(|k| {
            let v = map.remove(&k).unwrap_or_default();
            (k, v)
        })
        .collect()
}

/// Builds the summary report (Pass@1/Pass@3, claimed completion, POT,
/// verifier output, cost). `Pass@1` uses the effective success field
/// (checker verdict when configured, else claimed completion).
pub fn markdown_report(runs: &[RunResult], scale: ModelScale) -> String {
    let mut out = String::from("# Mid-Harness experiment report\n\n");
    out.push_str("| Configuration | Runs | Pass@1 (%) | Pass@3 (%) | Claimed (%) | POT/run (k) | Verifier out/run (k) | Ref. cost/run ($) |\n");
    out.push_str("|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for (label, group) in group_by_config(runs) {
        // Claimed rate: explicit field when checkers were used; for legacy
        // records without checker information it falls back to `success`.
        let claimed = if group.iter().any(|r| r.verified_success.is_some()) {
            group.iter().filter(|r| r.claimed_success).count() as f64 / group.len().max(1) as f64
        } else {
            pass_at_1(&group)
        };
        let total_usage = group
            .iter()
            .fold(crate::types::Usage::default(), |mut acc, r| {
                acc.add(r.total_usage);
                acc
            });
        let mean_usage = crate::types::Usage {
            input_tokens: total_usage.input_tokens / group.len().max(1) as u64,
            output_tokens: total_usage.output_tokens / group.len().max(1) as u64,
        };
        out.push_str(&format!(
            "| {} | {} | {:.2} | {:.2} | {:.2} | {:.1} | {:.1} | {:.4} |\n",
            label.replace('|', "\\|"),
            group.len(),
            pass_at_1(&group) * 100.0,
            pass_at_3(&group) * 100.0,
            claimed * 100.0,
            mean_pot(&group) / 1000.0,
            mean_verifier_output(&group) / 1000.0,
            reference_cost(mean_usage, scale),
        ));
    }
    out
}
