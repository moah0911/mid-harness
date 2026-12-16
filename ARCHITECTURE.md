# Architecture

Mid-Harness is a deep-module design: small interfaces at explicit seams,
with the tournament, aggregation, parsing, and accounting complexity kept
behind them. Tests cross the same seams callers use.

## Seams

| Seam | Interface | Adapters |
|---|---|---|
| Model | `backend::LlmBackend::complete(&CompletionRequest) -> Completion` | `OpenAiCompatBackend`, `mock_backend::MockBackend` |
| Wrapper | `MidHarness::generate(messages, ctx) -> GenerationOutcome` | — (the method itself) |
| Verifier | `verifiers::verify(backend, mechanism, ctx, retained, cfg, seed)` | listwise / pointwise / pairwise / decision-only |
| Tournament | `tournament::run_tournament(m, k, seed, judge)` | judge closures per mechanism |
| Environment | `environment::Environment::{step, state_summary, is_success}` | `ScriptedEnv`, `LocalEnv`, `DockerEnv` |
| Action parsing | `actions::{parse_candidates, retained_candidates}` | fenced/JSON/tag/`$` formats |

## Data flow (one step)

```text
messages ──► generator.complete(n=N) ──► parse ──► valid?
                                                    │no ──► fallback: first sampled
                                                    │yes, dedup
                                                    ▼
                              retained M candidates ──► 1 distinct ──► return it
                                                    │
                                                    ▼ M≥2
                              verify(mechanism) ──► chosen retained position
                                                    │
                                                    ▼
                              env.step(chosen) ──► observation ──► history h_{t+1}
```

## Invariants

1. **Exactly one candidate is executed.** Verification always returns an
   element of the retained set (or the documented fallbacks).
2. **The verifier never sees generator reasoning.** `<think>` blocks are
   stripped at parse time; verifier context is goal + executed history +
   terminal state + candidate commands only.
3. **Invalid judgments are excluded**, from numerator and denominator —
   never counted as ties. A pairwise preference contradicting unequal
   scores is invalid; equal scores permit A/B/TIE at floor weight 0.1
   (Eq. 3).
4. **Tournament shape:** M≤4 → full round-robin (6 pairs at M=4); M>4 →
   ring, then pivot stage with top-K pivots, no pair repeated (22–25
   comparisons at M=8, K=4). Ring shuffle + pivot orientation share one
   seeded stream; tie priorities use a separate derived stream.
5. **Fallbacks (B.2):** no valid candidate → first sampled; one distinct
   valid → returned without verifier calls; any candidate without a valid
   ring comparison → first retained candidate.
6. **Cost accounting (B.4):** POT sums, per step, the longest sampled
   candidate plus the per-stage maxima of verifier output lengths (Eq. 5);
   verifier total output sums all calls. Reference prices: 9B
   $0.08/$0.13, 4B scaled by 4/9, 27B $0.30/$2.00 per 1M tokens.
7. **Determinism:** all randomness derives from config seed + step index +
   history fingerprint via SplitMix64 (`rng.rs`). The mock backend is
   fully deterministic given a seed.

## Modules

| File | Responsibility |
|---|---|
| `types.rs` | `MidHarnessConfig` (Table 4 defaults), messages, usage, telemetry records |
| `rng.rs` | SplitMix64, seeded shuffles/streams |
| `actions.rs` | parsing, validity, dedup, completion markers |
| `prompts.rs` | Appendix B.6 templates, history rendering/truncation, display markers |
| `aggregation.rs` | Eq. 3 margin weights, Eq. 4 decision probabilities, ranking |
| `tournament.rs` | full + ring/pivot scheduling, seeded orientation |
| `verifiers.rs` | the four mechanisms, JSON validation/repair, usage tracking |
| `mid_harness.rs` | the wrapper: sample → retained → verify → one action |
| `agent.rs` | harness loop + POT accounting + step records |
| `environment.rs` | `LocalEnv` sandbox, `DockerEnv`, TBLite instruction loader |
| `demo_tasks.rs` | scripted tasks/phases/pools + oracle scoring for the demo |
| `mock_backend.rs` | scripted generator/checker backends (heuristic/oracle/weak) |
| `backend.rs` | OpenAI-compatible HTTP backend + response parsing |
| `metrics.rs` | Pass@1/Pass@3, paired bootstrap CI, reference costs |
| `telemetry.rs` | JSONL append/load for runs and datasets |
| `report.rs` | Markdown summary tables |
| `scaling.rs` | Best-of-T pivot tournament + Sequential Refine |
| `distillation.rs` | teacher collection, seed-42 balancing, Table 5 config, agreement |
| `runner.rs` | experiment matrices (mock or real backends) |
| `main.rs` | CLI: `demo`, `run`, `collect-teacher`, `train-verifier`, `analyze`, `report` |

## Testing strategy

- **Unit tests** at each seam: aggregation worked examples (Eq. 3/4),
  tournament call counts (6; 22–25, no duplicate pairs), pairwise
  validation rules, prompt goldens, parser formats, metrics definitions,
  balancing/agreement fixtures, OpenAI response parsing.
- **Integration tests** (`tests/integration.rs`): full episodes through
  wrapper+agent+scripted env for every mechanism; demo matrix oracle >
  base; distillation round-trip.
- No test executes host shell commands with real side effects: scripted
  envs are simulated, `LocalEnv` is confined to a temp dir, and real
  execution defaults to Docker.
