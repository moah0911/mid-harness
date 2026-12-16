# Design decisions and deviations

The paper leaves a few behaviors unspecified. Each choice below is explicit,
consistent, and covered by tests. Where this implementation intentionally
simplifies, it says so.

## Verification

1. **Pointwise tie-break** — unspecified in the paper. Chosen: earliest
   retained candidate (sampling order) among maximal scores.
2. **Pairwise final aggregation** — margin-weighted win rates over *all*
   valid ring+pivot comparisons (Eq. 3). Ring scores are used for pivot
   selection and as the first tie-break; seeded priorities break remaining
   ties; full tournaments use seeded priorities directly (B.2).
3. **Decision-only final ranking** — mean preference probability over all
   valid comparisons (Eq. 4), ring-mean pivot selection, ring score then
   seeded priority tie-break (B.2).
4. **Listwise shuffling** — candidates are shuffled with the per-step
   decision seed and letters map back through an explicit index map
   (B.6.1: "anonymized and shuffled").
5. **History truncation** — head+tail truncation to the configured char
   limit (default 8,000 where the paper specifies it, B.2), preserving both
   the original task context prefix and the most recent observations.
6. **Invalid verifier output** — one structured repair re-prompt
   (`repair_attempts`, default 1), then the response is excluded. Never
   counted as a tie (B.2). If *all* pointwise scores are invalid, the first
   retained candidate is returned (documented fallback).
7. **Decision-only without log-probs** — if a backend cannot supply A/B
   log-probabilities, the emitted letter is parsed as a hard 0/1 decision;
   if neither is available the comparison is invalid. (The paper’s
   decision-only path assumes log-prob access.)
8. **Pairwise reasoning length** (45–160 tokens, B.6.3) is requested in the
   prompt but not enforced as a validity condition — B.2 defines invalidity
   only via score/preference consistency.

## Tournament

9. **Full vs ring+pivot threshold** — M≤4 uses the full tournament (paper
   specifies N=4 → 6 pairs); M>4 uses ring + K pivots. Tournament judging is
   sequential locally; stages are conceptually parallel (B.2), and POT
   accounting reflects the stage structure.
10. **Best-of-T repeats** — the paper’s trajectory verifier uses one pivot
    and two repeats (B.1). `scaling::best_of_t` implements repeats by
    averaging repeated judgements per comparison (default parameter
    available); the CLI demo matrix does not exercise Best-of-T.

## Data and training

11. **Candidate dedup key** — tool name + trimmed command string (B.2:
    "identical tool names and arguments").
12. **Balancing** — deterministic majority downsampling with seed 42 on a
    dedicated RNG stream, retaining all TIE rows, then a seeded shuffle
    (B.3). Decision-only conversion drops TIE rows and reasoning (B.3).
13. **LoRA targets** — the paper targets attention/MLP/state-space
    projections of the TMAX backbone. `scripts/train_lora.py` uses
    `target_modules="all-linear"` for portability across backbones; set
    explicit targets in the script for a specific model.
14. **Sequence length** — the trainer truncates to 2,048 tokens locally;
    raise it (with the associated memory cost) for long-history corpora.

## Environments and backends

15. **Action formats** — fenced bash, `<bash>` tags, JSON tool calls,
    Hermes-style `<function><parameter name="command">…`, `$ `-prefixed
    lines, then raw text. `<think>` blocks are stripped before parsing.
    Completion is detected by configurable markers (default
    `<task_complete>`), and environments **execute the command first**,
    then honor the marker (compound commands may do work before finishing).
16. **Docker adapter** — one container per run (`sleep infinity`),
    `docker exec` per action, memory/CPU caps, `--network none` optional
    (default on in the CLI). It is an execution adapter, not a full
    Terminal-Bench harness reimplementation (no asciinema/test copying);
    task instructions load from `instruction.md` (TBLite/Harbor layout) or
    `task.yaml` (classic Terminal-Bench). Its `is_success` is
    completion-signal based (the agent *claims* completion after executing
    its final command) — ground-truth checking requires running the task's
    tests externally, exactly as Terminal-Bench does. `--check-command`
    closes that gap: a post-episode shell command whose exit code sets
    `verified_success` (and the effective `success`/Pass@1), while
    `claimed_success` preserves the agent's self-report for comparison.
17. **Kaggle trainer** — Kaggle GPU kernels are used for a smoke-scale
    LoRA run (small public model + demo-sized data). This validates the
    trainer end-to-end; it is not a paper-scale reproduction (which used
    4×H200 and 117k teacher examples).

## Metrics

18. **Bootstrap** — paired task-level resampling (whole tasks, runs kept
    together), percentile 95% CI, per Appendix C.4; iteration count is
    configurable (paper: 100,000).
19. **Pass@1 for Best-of-T** evaluates the returned trajectory per task
    (B.1); the demo report only covers per-run configurations.
