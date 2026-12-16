//! Pairwise tournament scheduling (Appendix B.2, following the pivot
//! tournament of Kwok et al.).
//!
//! - `M <= 4`: full round-robin over every unordered pair in one parallel
//!   stage (6 comparisons for M=4).
//! - `M > 4`: a ring stage (seeded shuffle; adjacent candidates in the
//!   cycle, including last-to-first, compared in parallel), then a pivot
//!   stage with the top-K candidates by normalized ring score. The pivot
//!   stage compares each non-pivot with every pivot and each unordered
//!   pair of pivots, with seeded random A/B orientation. Pairs already
//!   scheduled in the ring are not repeated. For M=8, K=4 this yields
//!   22-25 comparisons.
//!
//! Ring shuffling and pivot orientation share one seeded stream; tie-break
//! priorities come from a separate stream derived from the same seed.

use crate::aggregation::candidate_scores;
use crate::rng::Rng;
use crate::types::ComparisonRecord;
use std::collections::HashSet;

/// One judged comparison, oriented as presented to the judge:
/// `p_first` is the preference probability for the first-presented
/// candidate, `p_second = 1 - p_first`, `weight` follows Eq. 3 (or 1.0 for
/// decision-only).
#[derive(Clone, Copy, Debug)]
pub struct RawJudgement {
    pub weight: f64,
    pub p_first: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Full,
    Ring,
    Pivot,
}

impl Stage {
    pub fn as_str(&self) -> &'static str {
        match self {
            Stage::Full => "full",
            Stage::Ring => "ring",
            Stage::Pivot => "pivot",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TournamentResult {
    /// Valid comparisons only (invalid judgments are excluded entirely).
    pub records: Vec<ComparisonRecord>,
    /// Normalized ring-stage scores per candidate (None when a candidate
    /// has no valid ring comparison). For full tournaments this is empty.
    pub ring_scores: Vec<Option<f64>>,
    /// Seeded tie-break priorities per candidate position.
    pub priorities: Vec<u64>,
    /// Total judge calls invoked (valid + invalid).
    pub invoked: usize,
    /// True when at least one candidate lacks a valid ring comparison;
    /// the controller then returns the first retained candidate
    /// (Appendix B.2 fallback rule).
    pub no_valid_ring: bool,
    pub full: bool,
}

fn unordered(a: usize, b: usize) -> (usize, usize) {
    if a < b {
        (a, b)
    } else {
        (b, a)
    }
}

/// Runs the tournament over `m` retained candidates. `judge(first, second,
/// stage)` presents candidate `first` as A and `second` as B and returns
/// `None` for an invalid/unavailable judgment.
pub fn run_tournament<F>(m: usize, k: usize, seed: u64, mut judge: F) -> TournamentResult
where
    F: FnMut(usize, usize, Stage) -> Option<RawJudgement>,
{
    // Separate tie-priority stream derived from the same decision seed.
    let mut prio_rng = Rng::new(seed ^ 0xD1B5_4A32_D192_ED03);
    let priorities: Vec<u64> = (0..m).map(|_| prio_rng.next_u64()).collect();

    let mut records: Vec<ComparisonRecord> = Vec::new();
    let mut invoked = 0usize;

    let mut run_pair = |first: usize,
                        second: usize,
                        stage: Stage,
                        invoked: &mut usize,
                        records: &mut Vec<ComparisonRecord>| {
        *invoked += 1;
        if let Some(j) = judge(first, second, stage) {
            records.push(ComparisonRecord {
                stage: stage.as_str().to_string(),
                i: first,
                j: second,
                weight: j.weight,
                p_i: j.p_first,
                p_j: 1.0 - j.p_first,
            });
        }
    };

    if m <= 1 {
        return TournamentResult {
            records,
            ring_scores: vec![None; m],
            priorities,
            invoked,
            no_valid_ring: false,
            full: true,
        };
    }

    if m <= 4 {
        // Full round-robin. Orientation shares the seeded stream.
        let mut rng = Rng::new(seed);
        for a in 0..m {
            for b in (a + 1)..m {
                let (first, second) = if rng.coin_flip() { (b, a) } else { (a, b) };
                run_pair(first, second, Stage::Full, &mut invoked, &mut records);
            }
        }
        return TournamentResult {
            records,
            ring_scores: Vec::new(),
            priorities,
            invoked,
            no_valid_ring: false,
            full: true,
        };
    }

    // Ring + pivot. One seeded stream covers shuffle and orientation.
    let mut rng = Rng::new(seed);
    let mut order: Vec<usize> = (0..m).collect();
    rng.shuffle(&mut order);

    let mut scheduled: HashSet<(usize, usize)> = HashSet::new();
    let mut ring_records: Vec<ComparisonRecord> = Vec::new();
    for pos in 0..m {
        let a = order[pos];
        let b = order[(pos + 1) % m];
        scheduled.insert(unordered(a, b));
        let before = records.len();
        run_pair(a, b, Stage::Ring, &mut invoked, &mut records);
        if records.len() > before {
            ring_records.push(records[before].clone());
        }
    }
    let ring_scores = candidate_scores(m, &ring_records);
    let no_valid_ring = ring_scores.iter().any(|s| s.is_none());

    // Pivot selection: top-K by ring score, ties by seeded priority.
    let k_eff = k.min(m);
    let mut ranked: Vec<usize> = (0..m).collect();
    ranked.sort_by(|&x, &y| {
        let sx = ring_scores[x].unwrap_or(-1.0);
        let sy = ring_scores[y].unwrap_or(-1.0);
        sy.partial_cmp(&sx)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| priorities[x].cmp(&priorities[y]))
            .then_with(|| x.cmp(&y))
    });
    let pivots: Vec<usize> = ranked[..k_eff].to_vec();
    let is_pivot: HashSet<usize> = pivots.iter().copied().collect();
    let non_pivots: Vec<usize> = (0..m).filter(|i| !is_pivot.contains(i)).collect();

    let mut pivot_pairs: Vec<(usize, usize)> = Vec::new();
    for &np in &non_pivots {
        for &p in &pivots {
            pivot_pairs.push((np, p));
        }
    }
    for x in 0..pivots.len() {
        for y in (x + 1)..pivots.len() {
            pivot_pairs.push((pivots[x], pivots[y]));
        }
    }
    for (a, b) in pivot_pairs {
        if scheduled.contains(&unordered(a, b)) {
            continue; // already compared in the ring; contributes once
        }
        let (first, second) = if rng.coin_flip() { (b, a) } else { (a, b) };
        run_pair(first, second, Stage::Pivot, &mut invoked, &mut records);
    }

    TournamentResult {
        records,
        ring_scores,
        priorities,
        invoked,
        no_valid_ring,
        full: false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::rc::Rc;

    fn always_a() -> impl FnMut(usize, usize, Stage) -> Option<RawJudgement> {
        |_, _, _| {
            Some(RawJudgement {
                weight: 1.0,
                p_first: 1.0,
            })
        }
    }

    #[test]
    fn full_tournament_n4_has_six_comparisons() {
        let calls = Rc::new(Cell::new(0usize));
        let c = calls.clone();
        let r = run_tournament(4, 4, 42, move |a, b, _| {
            c.set(c.get() + 1);
            let _ = (a, b);
            Some(RawJudgement {
                weight: 1.0,
                p_first: 1.0,
            })
        });
        assert_eq!(calls.get(), 6);
        assert_eq!(r.records.len(), 6);
        assert!(r.full);
    }

    #[test]
    fn ring_pivot_n8_between_22_and_25_no_duplicates() {
        for seed in [1u64, 2, 3, 42, 777, 12345] {
            let seen = Rc::new(std::cell::RefCell::new(Vec::new()));
            let s = seen.clone();
            let r = run_tournament(8, 4, seed, move |a: usize, b: usize, stage: Stage| {
                s.borrow_mut()
                    .push((std::cmp::min(a, b), std::cmp::max(a, b), stage));
                Some(RawJudgement {
                    weight: 1.0,
                    p_first: 1.0,
                })
            });
            assert!(
                (22..=25).contains(&r.invoked),
                "seed {seed}: invoked={}",
                r.invoked
            );
            let mut pairs: Vec<(usize, usize)> =
                seen.borrow().iter().map(|(a, b, _)| (*a, *b)).collect();
            pairs.sort();
            pairs.dedup();
            assert_eq!(
                pairs.len(),
                seen.borrow().len(),
                "duplicate pair for seed {seed}"
            );
            assert_eq!(r.records.len(), r.invoked);
        }
    }

    #[test]
    fn invalid_judgments_are_excluded_not_ties() {
        let r = run_tournament(4, 4, 7, |_, _, _| None);
        assert_eq!(r.records.len(), 0);
        assert_eq!(r.invoked, 6);
    }

    #[test]
    fn missing_ring_evidence_flags_fallback() {
        // Judge fails every ring comparison for candidate pairs touching 3
        // only in the ring stage; pivot evidence cannot rescue it.
        let r = run_tournament(8, 4, 5, |a, b, stage| {
            if stage == Stage::Ring && (a == 3 || b == 3) {
                None
            } else {
                Some(RawJudgement {
                    weight: 1.0,
                    p_first: 1.0,
                })
            }
        });
        assert!(r.no_valid_ring);
    }

    #[test]
    fn deterministic_for_same_seed() {
        let run = || {
            let mut pairs = Vec::new();
            run_tournament(8, 4, 99, |a, b, stage| {
                pairs.push((a, b, stage.as_str().to_string()));
                Some(RawJudgement {
                    weight: 0.5,
                    p_first: 0.75,
                })
            });
            pairs
        };
        assert_eq!(run(), run());
        let _ = always_a();
    }
}
