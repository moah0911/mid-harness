//! `mid-harness` CLI.
//!
//! Commands:
//! - `demo` — deterministic mock matrix over scripted tasks
//! - `run` — one mechanism/width against demo tasks (mock or a real
//!   OpenAI-compatible endpoint) or a Docker/Local environment
//! - `collect-teacher` — harvest states from traces and label pairs with a
//!   teacher verifier; optional seed-42 A/B balancing
//! - `train-verifier` — emit Table 5 LoRA config and (unless `--dry-run`)
//!   invoke `scripts/train_lora.py`
//! - `analyze` — offline teacher/student agreement (Section 5 metrics)
//! - `report` — Markdown summary from runs JSONL

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use mid_harness::backend::{LlmBackend, OpenAiCompatBackend};
use mid_harness::distillation::{
    analyze_agreement, balance_examples, collect_teacher, prepare_training, to_decision_examples,
    DecisionExample, StateExample, TeacherExample,
};
use mid_harness::environment::{load_task_instruction, DockerEnv, Environment, LocalEnv};
use mid_harness::metrics::bootstrap_diff_ci;
use mid_harness::mock_backend::{MockBackend, MockMode};
use mid_harness::report::markdown_report;
use mid_harness::runner::{
    default_demo_specs, run_demo_matrix, run_matrix_with_backends, ExperimentSpec,
};
use mid_harness::telemetry::{append_run, load_runs, read_jsonl, write_jsonl};
use mid_harness::types::{Mechanism, ModelScale};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(
    name = "mid-harness",
    version,
    about = "Mid-Harness: scaling actions between model and harness for terminal agents"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Deterministic demo: base agent vs verification mechanisms on
    /// scripted terminal tasks with mock model backends.
    Demo {
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 3)]
        runs: usize,
        /// Comma-separated demo task ids (default: all).
        #[arg(long)]
        tasks: Option<String>,
        #[arg(long, default_value_t = 12)]
        max_steps: usize,
        /// Output directory for runs.jsonl + report.md.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run one mechanism at one width.
    Run {
        /// mock | openai
        #[arg(long, default_value = "mock")]
        backend: String,
        #[arg(long, default_value = "gpt-4o")]
        model: String,
        #[arg(long, default_value = "https://api.openai.com/v1")]
        base_url: String,
        #[arg(long, default_value = "OPENAI_API_KEY")]
        api_key_env: String,
        /// demo | docker | local
        #[arg(long, default_value = "demo")]
        env: String,
        /// Docker image (required for --env docker).
        #[arg(long)]
        image: Option<String>,
        /// Task directory with instruction.md/task.yaml (docker/local env).
        #[arg(long)]
        task_dir: Option<PathBuf>,
        #[arg(long)]
        instruction: Option<String>,
        /// Post-episode checker shell command (docker/local envs); success =
        /// checker exit code 0. Overrides claimed completion as Pass@1.
        #[arg(long)]
        check_command: Option<String>,
        /// base|first-runnable|listwise|pointwise|pairwise|decision-only
        #[arg(long, default_value = "pairwise")]
        mechanism: String,
        #[arg(long, default_value_t = 8)]
        n: usize,
        #[arg(long, default_value_t = 1)]
        runs: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long, default_value_t = 64)]
        max_steps: usize,
        /// Demo task ids for --env demo (comma-separated).
        #[arg(long)]
        tasks: Option<String>,
        /// Output runs JSONL path (appended; resumable).
        #[arg(long, default_value = "runs.jsonl")]
        out: PathBuf,
    },
    /// Collect teacher pairwise labels from run traces.
    CollectTeacher {
        #[arg(long)]
        traces: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value = "mock")]
        backend: String,
        #[arg(long, default_value = "gpt-4o")]
        model: String,
        #[arg(long, default_value = "https://api.openai.com/v1")]
        base_url: String,
        #[arg(long, default_value = "OPENAI_API_KEY")]
        api_key_env: String,
        /// heuristic | oracle | weak (mock teacher scoring)
        #[arg(long, default_value = "oracle")]
        verifier_mode: String,
        /// Apply seed-42 A/B majority downsampling.
        #[arg(long)]
        balance: bool,
        /// Emit the decision-only corpus (winner only, TIEs dropped).
        #[arg(long)]
        decision_only: bool,
    },
    /// Prepare LoRA verifier training (optionally launch the trainer).
    TrainVerifier {
        #[arg(long)]
        dataset: PathBuf,
        #[arg(long, default_value = "adapter")]
        out_dir: PathBuf,
        #[arg(long, default_value = "")]
        base_model: String,
        #[arg(long)]
        decision_only: bool,
        #[arg(long)]
        dry_run: bool,
        #[arg(long, default_value = "scripts/train_lora.py")]
        script: PathBuf,
    },
    /// Offline teacher/student verifier agreement.
    Analyze {
        #[arg(long)]
        teacher: PathBuf,
        #[arg(long)]
        student: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Markdown report from runs JSONL.
    Report {
        #[arg(long)]
        runs: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
        /// 4b | 9b | 27b (reference-price scale)
        #[arg(long, default_value = "9b")]
        scale: String,
    },
}

fn parse_mechanism(s: &str) -> Result<Mechanism> {
    match s {
        "base" => Ok(Mechanism::Base),
        "first-runnable" | "first_runnable" => Ok(Mechanism::FirstRunnable),
        "listwise" => Ok(Mechanism::Listwise),
        "pointwise" => Ok(Mechanism::Pointwise),
        "pairwise" => Ok(Mechanism::Pairwise),
        "decision-only" | "decision_only" => Ok(Mechanism::DecisionOnlyPairwise),
        other => bail!("unknown mechanism '{other}' (base|first-runnable|listwise|pointwise|pairwise|decision-only)"),
    }
}

fn parse_mock_mode(s: &str) -> Result<MockMode> {
    match s {
        "heuristic" => Ok(MockMode::Heuristic),
        "oracle" => Ok(MockMode::Oracle),
        "weak" => Ok(MockMode::Weak),
        other => bail!("unknown verifier mode '{other}' (heuristic|oracle|weak)"),
    }
}

fn parse_scale(s: &str) -> Result<ModelScale> {
    match s {
        "4b" => Ok(ModelScale::FourB),
        "9b" => Ok(ModelScale::NineB),
        "27b" => Ok(ModelScale::TwentySevenB),
        other => bail!("unknown scale '{other}' (4b|9b|27b)"),
    }
}

fn split_csv(s: &Option<String>) -> Vec<String> {
    match s {
        None => Vec::new(),
        Some(v) => v
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
    }
}

fn openai_backend(base_url: &str, model: &str, api_key_env: &str) -> OpenAiCompatBackend {
    let key = std::env::var(api_key_env).ok().filter(|k| !k.is_empty());
    OpenAiCompatBackend::new(base_url.to_string(), model.to_string(), key)
}

fn write_runs_fresh(path: &Path, runs: &[mid_harness::types::RunResult]) -> Result<()> {
    if path.exists() {
        std::fs::remove_file(path).with_context(|| format!("removing old {}", path.display()))?;
    }
    for r in runs {
        append_run(path, r)?;
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Demo {
            seed,
            runs,
            tasks,
            max_steps,
            out,
        } => {
            let specs = default_demo_specs();
            let results = run_demo_matrix(&specs, &split_csv(&tasks), runs, seed, max_steps)?;
            let report = markdown_report(&results, ModelScale::NineB);
            print!("{report}");
            // Headline comparison with paired bootstrap CI vs base.
            let base: Vec<_> = results
                .iter()
                .filter(|r| r.config_label == "base (N=1)")
                .cloned()
                .collect();
            for label in ["pairwise N=8 heuristic", "pairwise N=8 oracle"] {
                let other: Vec<_> = results
                    .iter()
                    .filter(|r| r.config_label == label)
                    .cloned()
                    .collect();
                if !base.is_empty() && !other.is_empty() {
                    let (d, lo, hi) = bootstrap_diff_ci(&other, &base, seed, 10_000);
                    println!("Δ Pass@1 ({label} − base) = {d:+.2} pp, 95% CI [{lo:+.2}, {hi:+.2}]");
                }
            }
            if let Some(dir) = out {
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("creating {}", dir.display()))?;
                write_runs_fresh(&dir.join("runs.jsonl"), &results)?;
                std::fs::write(dir.join("report.md"), &report).context("writing report.md")?;
                println!(
                    "wrote {}/runs.jsonl and {}/report.md",
                    dir.display(),
                    dir.display()
                );
            }
            Ok(())
        }
        Commands::Run {
            backend,
            model,
            base_url,
            api_key_env,
            env,
            image,
            task_dir,
            instruction,
            check_command,
            mechanism,
            n,
            runs,
            seed,
            max_steps,
            tasks,
            out,
        } => run_command(
            backend,
            model,
            base_url,
            api_key_env,
            env,
            image,
            task_dir,
            instruction,
            check_command,
            mechanism,
            n,
            runs,
            seed,
            max_steps,
            tasks,
            out,
        ),
        Commands::CollectTeacher {
            traces,
            out,
            backend,
            model,
            base_url,
            api_key_env,
            verifier_mode,
            balance,
            decision_only,
        } => {
            let run_records = load_runs(&traces)?;
            let mut states: Vec<StateExample> = Vec::new();
            for r in &run_records {
                for rec in &r.records {
                    let mut seen = HashSet::new();
                    let candidates: Vec<String> = rec
                        .candidate_commands
                        .iter()
                        .filter(|c| !c.trim().is_empty() && seen.insert((*c).clone()))
                        .cloned()
                        .collect();
                    if candidates.len() >= 2 {
                        // Include the config label so states from different
                        // configurations in the same traces file never
                        // collide on (task, run, step).
                        let cfg_slug: String = r
                            .config_label
                            .chars()
                            .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
                            .collect();
                        states.push(StateExample {
                            state_id: format!(
                                "{}-{}-r{}-s{}",
                                r.task_id, cfg_slug, r.run_index, rec.step
                            ),
                            goal: rec.goal.clone(),
                            history_section: rec.history_section.clone(),
                            state: rec.state.clone(),
                            candidates,
                        });
                    }
                }
            }
            let cfg = mid_harness::types::MidHarnessConfig::default();
            let (examples, usage) = if backend == "openai" {
                let b = openai_backend(&base_url, &model, &api_key_env);
                collect_teacher(&b, &states, &cfg)?
            } else if backend == "mock" {
                let b = MockBackend::verifier(parse_mock_mode(&verifier_mode)?, 0);
                collect_teacher(&b, &states, &cfg)?
            } else {
                bail!("unknown backend '{backend}' (mock|openai)");
            };
            let examples = if balance {
                balance_examples(examples)
            } else {
                examples
            };
            let (mut na, mut nb, mut nt) = (0usize, 0usize, 0usize);
            for e in &examples {
                match e.winner.as_str() {
                    "A" => na += 1,
                    "B" => nb += 1,
                    _ => nt += 1,
                }
            }
            if decision_only {
                let rows = to_decision_examples(&examples);
                write_jsonl(&out, &rows)?;
                println!(
                    "wrote {} decision-only examples to {} (from {} states; usage in={} out={})",
                    rows.len(),
                    out.display(),
                    states.len(),
                    usage.input_tokens,
                    usage.output_tokens
                );
            } else {
                write_jsonl(&out, &examples)?;
                println!("wrote {} teacher examples to {} (states={} A={} B={} TIE={}; usage in={} out={})", examples.len(), out.display(), states.len(), na, nb, nt, usage.input_tokens, usage.output_tokens);
            }
            Ok(())
        }
        Commands::TrainVerifier {
            dataset,
            out_dir,
            base_model,
            decision_only,
            dry_run,
            script,
        } => {
            std::fs::create_dir_all(&out_dir)
                .with_context(|| format!("creating {}", out_dir.display()))?;
            let (count, cfg) = if decision_only {
                let rows: Vec<DecisionExample> = read_jsonl(&dataset)?;
                if rows.is_empty() {
                    bail!("empty decision-only dataset");
                }
                let c = mid_harness::distillation::LoraTrainConfig {
                    base_model: base_model.clone(),
                    ..Default::default()
                };
                (rows.len(), c)
            } else {
                let rows: Vec<TeacherExample> = read_jsonl(&dataset)?;
                let c = prepare_training(&rows, &base_model)?;
                (rows.len(), c)
            };
            let cfg_path = out_dir.join("train_config.json");
            std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg)?)
                .context("writing train_config.json")?;
            println!("dataset: {} examples; wrote {}", count, cfg_path.display());
            println!("LoRA config: rank={} alpha={} dropout={} lr={} epochs={} batch={} accum={} devices={} base={}",
                cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout, cfg.learning_rate, cfg.epochs,
                cfg.per_device_batch_size, cfg.gradient_accumulation_steps, cfg.training_devices,
                if cfg.base_model.is_empty() { "<unset>" } else { &cfg.base_model });
            if dry_run {
                println!("dry-run: not launching trainer. Command would be:\n  python3 {} --dataset {} --out-dir {} --base-model {}",
                    script.display(), dataset.display(), out_dir.display(), cfg.base_model);
                return Ok(());
            }
            if !script.exists() {
                bail!(
                    "trainer script {} not found (pass --script or run from the repo root)",
                    script.display()
                );
            }
            let python = if Path::new(".venv/bin/python").exists() {
                ".venv/bin/python"
            } else {
                "python3"
            };
            let status = std::process::Command::new(python)
                .arg(&script)
                .args(["--dataset"])
                .arg(&dataset)
                .args(["--out-dir"])
                .arg(&out_dir)
                .args(["--base-model"])
                .arg(&cfg.base_model)
                .status()
                .context("launching trainer (requires python3 + torch/transformers/peft)")?;
            if !status.success() {
                bail!("trainer exited with status {status}");
            }
            Ok(())
        }
        Commands::Analyze {
            teacher,
            student,
            out,
        } => {
            let t: Vec<TeacherExample> = read_jsonl(&teacher)?;
            let s: Vec<TeacherExample> = read_jsonl(&student)?;
            let report = analyze_agreement(&t, &s)?;
            let text = serde_json::to_string_pretty(&report)?;
            println!("{text}");
            println!(
                "score MAE={:.3} pairwise={:.2}% verification={:.2}% ({} pairs, {} states)",
                report.score_mae,
                report.pairwise_agreement * 100.0,
                report.verification_agreement * 100.0,
                report.common_pairs,
                report.states_compared
            );
            if let Some(p) = out {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&p, format!("{text}\n"))
                    .with_context(|| format!("writing {}", p.display()))?;
            }
            Ok(())
        }
        Commands::Report { runs, out, scale } => {
            let records = load_runs(&runs)?;
            let report = markdown_report(&records, parse_scale(&scale)?);
            print!("{report}");
            if let Some(p) = out {
                if let Some(parent) = p.parent() {
                    if !parent.as_os_str().is_empty() {
                        std::fs::create_dir_all(parent)?;
                    }
                }
                std::fs::write(&p, &report).with_context(|| format!("writing {}", p.display()))?;
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_command(
    backend: String,
    model: String,
    base_url: String,
    api_key_env: String,
    env_kind: String,
    image: Option<String>,
    task_dir: Option<PathBuf>,
    instruction: Option<String>,
    check_command: Option<String>,
    mechanism: String,
    n: usize,
    runs: usize,
    seed: u64,
    max_steps: usize,
    tasks: Option<String>,
    out: PathBuf,
) -> Result<()> {
    let mech = parse_mechanism(&mechanism)?;
    let label = format!("{mechanism} N={n}");
    let spec = ExperimentSpec::spec(&label, mech, n, MockMode::Heuristic);
    let mut results: Vec<mid_harness::types::RunResult> = Vec::new();

    match env_kind.as_str() {
        "demo" => {
            let task_ids = split_csv(&tasks);
            if backend == "mock" {
                results = run_demo_matrix(&[spec], &task_ids, runs, seed, max_steps)?;
            } else if backend == "openai" {
                results = run_matrix_with_backends(
                    std::slice::from_ref(&spec),
                    &task_ids,
                    runs,
                    seed,
                    max_steps,
                    |_| openai_backend(&base_url, &model, &api_key_env),
                    |_, _| openai_backend(&base_url, &model, &api_key_env),
                )?;
            } else {
                bail!("unknown backend '{backend}' (mock|openai)");
            }
        }
        "docker" => {
            let image =
                image.ok_or_else(|| anyhow::anyhow!("--image is required for --env docker"))?;
            let instr = match (&task_dir, &instruction) {
                (Some(d), _) => load_task_instruction(d)?,
                (None, Some(i)) => i.clone(),
                (None, None) => bail!("--env docker needs --task-dir or --instruction"),
            };
            let task_id = task_dir
                .as_ref()
                .and_then(|d| d.file_name().map(|s| s.to_string_lossy().to_string()))
                .unwrap_or_else(|| "docker-task".into());
            for r in 0..runs {
                let run_seed = seed ^ (r as u64).wrapping_mul(0x2545F4914F6CDD1D);
                let mut env = DockerEnv::start(task_id.clone(), instr.clone(), &image, true)?;
                env.set_check_command(check_command.clone());
                if backend == "openai" {
                    results.push(run_with_env(
                        &mut env,
                        openai_backend(&base_url, &model, &api_key_env),
                        openai_backend(&base_url, &model, &api_key_env),
                        mech,
                        n,
                        run_seed,
                        max_steps,
                        &label,
                        r,
                    )?);
                } else if backend == "mock" {
                    results.push(run_with_env(
                        &mut env,
                        MockBackend::generator(run_seed),
                        MockBackend::verifier(MockMode::Heuristic, run_seed),
                        mech,
                        n,
                        run_seed,
                        max_steps,
                        &label,
                        r,
                    )?);
                } else {
                    bail!("unknown backend '{backend}' (mock|openai)");
                }
            }
        }
        "local" => {
            let instr = match (&task_dir, &instruction) {
                (Some(d), _) => load_task_instruction(d)?,
                (None, Some(i)) => i.clone(),
                (None, None) => bail!("--env local needs --task-dir or --instruction"),
            };
            for r in 0..runs {
                let run_seed = seed ^ (r as u64).wrapping_mul(0x2545F4914F6CDD1D);
                let mut env = LocalEnv::new("local-task", instr.clone())?;
                env.set_check_command(check_command.clone());
                if backend == "openai" {
                    results.push(run_with_env(
                        &mut env,
                        openai_backend(&base_url, &model, &api_key_env),
                        openai_backend(&base_url, &model, &api_key_env),
                        mech,
                        n,
                        run_seed,
                        max_steps,
                        &label,
                        r,
                    )?);
                } else if backend == "mock" {
                    results.push(run_with_env(
                        &mut env,
                        MockBackend::generator(run_seed),
                        MockBackend::verifier(MockMode::Heuristic, run_seed),
                        mech,
                        n,
                        run_seed,
                        max_steps,
                        &label,
                        r,
                    )?);
                } else {
                    bail!("unknown backend '{backend}' (mock|openai)");
                }
            }
        }
        other => bail!("unknown env '{other}' (demo|docker|local)"),
    }

    for r in &results {
        append_run(&out, r)?;
    }
    print!("{}", markdown_report(&results, ModelScale::NineB));
    println!("appended {} run(s) to {}", results.len(), out.display());
    Ok(())
}

#[allow(clippy::too_many_arguments, clippy::field_reassign_with_default)]
fn run_with_env<G: LlmBackend, V: LlmBackend, E: Environment>(
    env: &mut E,
    generator: G,
    verifier: V,
    mechanism: Mechanism,
    n: usize,
    seed: u64,
    max_steps: usize,
    label: &str,
    run_index: usize,
) -> Result<mid_harness::types::RunResult> {
    let mut cfg = mid_harness::types::MidHarnessConfig::default();
    cfg.mechanism = mechanism;
    cfg.n = n;
    cfg.seed = seed;
    cfg.max_steps = max_steps;
    let harness = mid_harness::mid_harness::MidHarness::new(generator, verifier, cfg);
    let opts = mid_harness::agent::AgentOptions {
        config_label: label.into(),
        run_index,
        seed,
        extra_context: None,
    };
    mid_harness::agent::run_episode(env, &harness, &opts)
}
