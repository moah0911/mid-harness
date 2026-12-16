# Mid-Harness (Rust implementation)

A Rust implementation of **Mid-Harness: Scaling Actions Between Model and
Harness for Terminal Agents** (arXiv:2609.39982).

Mid-Harness allocates test-time compute at the model–harness boundary: at
each step the generator proposes `N` candidate actions from the same
history, a verifier selects exactly one, and the unchanged harness executes
only that action. The generator and harness are never modified.

```text
candidates = await llm.generate(messages, n=N)
return await verify(llm, messages, candidates)   # exactly one candidate
```

## What is implemented

| Paper component | Code |
|---|---|
| Model-call wrapper (Sec. 2) | `src/mid_harness.rs` |
| Listwise verification (B.6.1) | `src/verifiers.rs`, `src/prompts.rs` |
| Pointwise verification (B.6.2) | `src/verifiers.rs` |
| Pairwise verification + margin-weighted win rates (Eq. 3) | `src/verifiers.rs`, `src/aggregation.rs` |
| Decision-only pairwise via log-probs (Eq. 4) | `src/verifiers.rs`, `src/aggregation.rs` |
| Full tournament (N≤4) and ring + 4-pivot tournament (B.2) | `src/tournament.rs` |
| Fallbacks (no valid / single valid / no ring evidence) | `src/mid_harness.rs`, `src/verifiers.rs` |
| Best-of-T trajectory scaling | `src/scaling.rs` |
| Sequential Refine (SR) | `src/scaling.rs` |
| Pass@1 / Pass@3, paired bootstrap CI (B.1, C.4) | `src/metrics.rs` |
| POT + reference-priced costs (B.4, Eq. 5) | `src/agent.rs`, `src/metrics.rs` |
| Verifier distillation pipeline (B.3, Table 5) | `src/distillation.rs`, `scripts/train_lora.py` |
| Offline agreement analysis (Sec. 5, D.1) | `src/distillation.rs` (`analyze` command) |
| OpenAI-compatible backend | `src/backend.rs` |
| Deterministic mock backend (tests/demo) | `src/mock_backend.rs` |
| Scripted / local / Docker environments | `src/environment.rs`, `src/demo_tasks.rs` |

Resolved ambiguities and deliberate simplifications are documented in
[docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

## Quickstart

Requires Rust (≥1.74). Python is only needed for the Kaggle CLI venv and
the optional LoRA trainer.

```bash
cargo build --release
cargo test                      # 55 unit + 7 integration tests

# Deterministic demo (no API keys, no GPU): base agent vs mechanisms
./target/release/mid-harness demo --seed 1 --runs 3 --out demo-out

# Copy the report anywhere:
cat demo-out/report.md
```

Demo output (scripted tasks; illustrative of the mechanism, **not** the
paper’s TerminalBench numbers):

```text
| base (N=1)                    | 77.78 |
| pairwise N=8 weak verifier    | 44.44 |   <- width without verification hurts
| pairwise N=8 heuristic        |100.00 |
| pairwise N=8 oracle           |100.00 |   <- verification unlocks the candidates
```

This mirrors the paper’s central finding: more candidates do not compensate
for weak verification, while a capable verifier can exploit useful
alternatives from the same generator.

## Real-model runs

Any OpenAI-compatible endpoint works (OpenAI, vLLM, Ollama OpenAI mode,
OpenRouter):

```bash
export OPENAI_API_KEY=...

# Scripted demo tasks with a real model as generator + verifier
./target/release/mid-harness run --backend openai --model <model-id> \
  --mechanism pairwise --n 8 --runs 3 --out runs.jsonl

# A real task in an isolated Docker container (network off, 2 CPU / 2 GiB)
./target/release/mid-harness run --backend openai --model <model-id> \
  --env docker --image <task-image> --task-dir <task-dir> \
  --mechanism pairwise --n 8 --out runs.jsonl
```

Verified against NVIDIA’s OpenAI-compatible endpoint
(`https://integrate.api.nvidia.com/v1`) with
`nvidia/nemotron-3.5-lightning-30b-a3b` (the paper’s Table 3 transfer
model family), loading the key from an env var named by `--api-key-env` —
the key itself is never stored in this repo. Reasoning-model specifics
handled by the backend: generator calls use the full 16,384-token budget;
verifier calls send `chat_template_kwargs={"enable_thinking": false}`
(paper Table 4: verifier thinking Off), and reported completion tokens
(including reasoning tokens) are distributed across choices for POT
accounting. The action parser also accepts Hermes-style
`<function><parameter name="command">…` tool calls emitted by some models.
Smoke results: pairwise N=4 completed a real Docker terminal task
(create + run a unittest, container output `OK`) in 2 steps; the base
agent also finished in 2 steps but its unittest output showed an error
before it claimed completion (single-run anecdote, not a benchmark).

Checker-verified runs are committed under `runs/`:

| Artifact | Content |
|---|---|
| `runs/tierc-matrix.jsonl` | 96 checker-verified Docker runs (4 configurations x 24 runs) |
| `runs/tierb-reruns.jsonl` | 3 follow-up reruns |
| `runs/tierc.sh` | Driver script: 10 tasks (t1-t10) with instructions and check commands |

All 96 matrix runs use `nvidia/nemotron-3.5-lightning-30b-a3b` via the
NVIDIA endpoint, fresh `python:3.12-slim` containers, `--max-steps 12`,
and a post-episode `--check-command` whose exit code is ground truth.
Results (verified Pass@1 / agent-claimed completion rate):

| Configuration | Runs | Verified Pass@1 | Claimed |
|---|---:|---:|---:|
| base (N=1) | 24 | 54.17% | 87.50% |
| pointwise N=8 | 24 | 41.67% | 95.83% |
| pairwise N=8 | 24 | 50.00% | 95.83% |
| decision-only N=8 | 24 | 54.17% | 87.50% |

At this scale Mid-Harness shows no measurable gain over the base agent.
These are plumbing checks on toy tasks, not a benchmark: the paper's gains
come from a frontier verifier teacher, a 117k-example distillation corpus,
and 98 real TerminalBench-Lite tasks, none of which are available here.
They are kept as honest null results. (The JSONL `task_id` is uniformly
`docker-task` because runs used `--instruction`; the per-task mapping lives
in `runs/tierc.sh`.)

Verifier prompts, history truncation (8,000 chars), temperature settings,
tournament shapes, and fallbacks follow Appendix B.2/B.6; see
[REPRODUCTION.md](REPRODUCTION.md) for per-figure commands and settings.

## Verifier distillation

```bash
# 1. Label states harvested from traces with a teacher verifier
./target/release/mid-harness collect-teacher \
  --traces runs.jsonl --out teacher.jsonl \
  --backend openai --model <teacher-model> --balance

# 2. Validate + emit Table-5 LoRA config (no GPU needed)
./target/release/mid-harness train-verifier \
  --dataset teacher.jsonl --base-model <generator-model> --dry-run

# 3a. Train locally (needs torch/transformers/peft, GPU recommended)
./target/release/mid-harness train-verifier \
  --dataset teacher.jsonl --base-model <generator-model> --out-dir adapter

# 3b. …or train on a Kaggle GPU kernel (see KAGGLE.md)
# 4. Offline agreement vs the teacher (Section 5 metrics)
./target/release/mid-harness analyze --teacher teacher.jsonl --student student.jsonl
```

## Python environment (Kaggle CLI + trainer)

The Kaggle CLI in this environment is installed via `uv` into the project
venv (the system-wide install had a Python-version mismatch):

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python kaggle six   # six: undeclared dep
.venv/bin/kaggle datasets list --page-size 2          # auth via ~/.kaggle/access_token
source .venv/bin/activate                             # optional
```

## Project layout

```text
src/            Rust library + CLI (mid-harness binary)
scripts/        train_lora.py (PyTorch/PEFT trainer invoked by the CLI)
kaggle/         Kaggle GPU smoke-training kernel + dataset metadata
tests/          integration tests across the public seams
configs/        reference settings (paper Tables 4-5)
docs/           design decisions
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for module seams and invariants,
[REPRODUCTION.md](REPRODUCTION.md) for paper-figure commands, and
[KAGGLE.md](KAGGLE.md) for the GPU training path.

## Honest scope note

The paper’s TMAX-9B/4B/27B generators, GPT-5.6 Sol teacher, Vanillux2
harness, and paper-scale compute are not available in this environment, so
the bundled demo validates the *method and plumbing* deterministically; it
does not reproduce the paper’s empirical Pass@1 numbers. Real-model and
Docker paths are implemented and exercised as far as keys/hardware allow.
