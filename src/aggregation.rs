//! Score aggregation for pairwise verification.
//!
//! Reasoning pairwise (Eq. 3): each valid comparison `e` gets weight
//! `w_e = max(|s_A - s_B| / 9, 0.1)` and candidate scores are the
//! margin-weighted win rate `q_i = sum(w_e p_{i,e}) / sum(w_e)`, where
//! `p` is 1 for a win, 0 for a loss, 1/2 for a tie.
//!
//! Decision-only (Eq. 4): candidate scores are the mean normalized A/B
//! preference probability over incident comparisons. That is Eq. 3 with
//! unit weights, so one aggregation routine serves both.
//!
//! Invalid comparisons are excluded from numerator *and* denominator.

use crate::types::ComparisonRecord;

/// Margin weight for a reasoning pairwise comparison (Eq. 3).
pub fn margin_weight(score_a: i64, score_b: i64) -> f64 {
    ((score_a - score_b).abs() as f64 / 9.0).max(0.1)
}

/// Normalized preference probability for the A side (Eq. 4).
pub fn decision_prob(logprob_a: f64, logprob_b: f64) -> f64 {
    let (ea, eb) = (logprob_a.exp(), logprob_b.exp());
    let denom = ea + eb;
    if denom <= 0.0 || !denom.is_finite() {
        0.5
    } else {
        ea / denom
    }
}

/// Normalized weighted score per candidate; `None` when a candidate has
/// no valid incident comparison in `records`.
pub fn candidate_scores(m: usize, records: &[ComparisonRecord]) -> Vec<Option<f64>> {
    let mut num = vec![0.0f64; m];
    let mut den = vec![0.0f64; m];
    for r in records {
        if r.i >= m || r.j >= m {
            continue;
        }
        num[r.i] += r.weight * r.p_i;
        den[r.i] += r.weight;
        num[r.j] += r.weight * r.p_j;
        den[r.j] += r.weight;
    }
    (0..m)
        .map(|i| {
            if den[i] > 0.0 {
                Some(num[i] / den[i])
            } else {
                None
            }
        })
        .collect()
}

/// Ranks candidate positions: aggregated score descending, then ring score
/// descending, then seeded priority ascending (smaller priority value wins
/// the tie), then position ascending. Candidates with no score sort last.
pub fn rank_positions(
    m: usize,
    records: &[ComparisonRecord],
    ring_scores: &[Option<f64>],
    priorities: &[u64],
) -> Vec<usize> {
    let scores = candidate_scores(m, records);
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        cmp_score_desc(scores[a], scores[b])
            .then_with(|| {
                cmp_score_desc(
                    ring_scores.get(a).copied().flatten(),
                    ring_scores.get(b).copied().flatten(),
                )
            })
            .then_with(|| {
                priorities
                    .get(a)
                    .copied()
                    .unwrap_or(u64::MAX)
                    .cmp(&priorities.get(b).copied().unwrap_or(u64::MAX))
            })
            .then_with(|| a.cmp(&b))
    });
    order
}

fn cmp_score_desc(a: Option<f64>, b: Option<f64>) -> std::cmp::Ordering {
    match (a, b) {
        (Some(x), Some(y)) => y.partial_cmp(&x).unwrap_or(std::cmp::Ordering::Equal),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(i: usize, j: usize, w: f64, p_i: f64) -> ComparisonRecord {
        ComparisonRecord {
            stage: "full".into(),
            i,
            j,
            weight: w,
            p_i,
            p_j: 1.0 - p_i,
        }
    }

    #[test]
    fn margin_weight_floor_and_scale() {
        assert_eq!(margin_weight(6, 6), 0.1);
        assert_eq!(margin_weight(10, 1), 1.0);
        assert!((margin_weight(8, 4) - 4.0 / 9.0).abs() < 1e-12);
    }

    #[test]
    fn equal_scores_with_winner_gets_floor_weight_win() {
        // Paper example: scores 6 and 6, winner B -> B gets a win of
        // weight 0.1 rather than the comparison being discarded.
        let w = margin_weight(6, 6);
        let records = vec![rec(0, 1, w, 0.0)]; // A loses to B
        let scores = candidate_scores(2, &records);
        assert_eq!(scores[1], Some(1.0));
        assert_eq!(scores[0], Some(0.0));
    }

    #[test]
    fn weighted_win_rate_matches_eq3() {
        // Candidate 0: weight-1.0 win vs 1, weight-0.1 tie vs 2.
        // q0 = (1.0*1 + 0.1*0.5) / 1.1 = 1.05/1.1
        let records = vec![rec(0, 1, 1.0, 1.0), rec(0, 2, 0.1, 0.5)];
        let scores = candidate_scores(3, &records);
        let expected = 1.05 / 1.1;
        assert!((scores[0].unwrap() - expected).abs() < 1e-12);
        assert_eq!(scores[1], Some(0.0));
        assert_eq!(scores[2], Some(0.5));
    }

    #[test]
    fn missing_comparisons_are_none_and_rank_last() {
        let records = vec![rec(0, 1, 1.0, 1.0)];
        let scores = candidate_scores(3, &records);
        assert_eq!(scores[2], None);
        let ring = vec![None, None, None];
        let prio = vec![3u64, 2, 1];
        let order = rank_positions(3, &records, &ring, &prio);
        assert_eq!(order[0], 0);
        assert_eq!(order[2], 2); // no evidence ranks below evidenced losers
    }

    #[test]
    fn decision_prob_normalizes_logprobs() {
        let p = decision_prob((0.25f64).ln(), (0.75f64).ln());
        assert!((p - 0.25).abs() < 1e-12);
        let p2 = decision_prob(0.0, 0.0);
        assert!((p2 - 0.5).abs() < 1e-12);
    }

    #[test]
    fn tie_breaks_by_ring_then_priority() {
        // Both candidates score 0.5 overall; ring prefers 1; priority
        // alone would prefer 0 (smaller). Ring must win.
        let records = vec![rec(0, 1, 1.0, 0.5)];
        let ring = vec![Some(0.2), Some(0.8)];
        let prio = vec![0u64, 99];
        let order = rank_positions(2, &records, &ring, &prio);
        assert_eq!(order, vec![1, 0]);
    }
}
