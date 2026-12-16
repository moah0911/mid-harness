//! Terminal environments the harness executes actions in.

use crate::types::Action;
use anyhow::{bail, Context, Result};
use std::process::Command;

/// Result of executing one action.
#[derive(Clone, Debug)]
pub struct StepOutcome {
    pub observation: String,
    pub done: bool,
    pub reward: Option<f64>,
}

/// The environment seam. The harness loop is unchanged across environments;
/// only the execution adapter varies.
pub trait Environment {
    fn task_id(&self) -> &str;
    fn instruction(&self) -> &str;
    fn initial_observation(&self) -> String;
    fn step(&mut self, action: &Action) -> StepOutcome;
    /// Short current-state summary shown to the verifier.
    fn state_summary(&self) -> String {
        String::new()
    }
    fn is_success(&self) -> bool {
        false
    }
    /// Configures an external checker command run after the episode.
    /// Default: no checker (success = claimed completion).
    fn set_check_command(&mut self, _cmd: Option<String>) {}
    /// Runs the configured checker, if any: `Some(true)` iff it exits 0.
    fn check(&mut self) -> Option<bool> {
        None
    }
}

/// Local sandbox: runs shell commands in a fresh temporary directory.
/// **`timeout`d via the coreutils `timeout` command; for tests/demo only.**
/// Real evaluation should use [`DockerEnv`].
pub struct LocalEnv {
    pub task_id: String,
    pub instruction: String,
    dir: std::path::PathBuf,
    completed: bool,
    check_command: Option<String>,
}

impl LocalEnv {
    pub fn new(task_id: impl Into<String>, instruction: impl Into<String>) -> Result<Self> {
        let task_id: String = task_id.into();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "midharness-{}-{}-{}",
            std::process::id(),
            nanos,
            task_id.replace('/', "_")
        ));
        std::fs::create_dir_all(&dir).context("creating local sandbox directory")?;
        Ok(Self {
            task_id,
            instruction: instruction.into(),
            dir,
            completed: false,
            check_command: None,
        })
    }

    pub fn dir(&self) -> &std::path::Path {
        &self.dir
    }
}

impl Drop for LocalEnv {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

impl Environment for LocalEnv {
    fn task_id(&self) -> &str {
        &self.task_id
    }
    fn instruction(&self) -> &str {
        &self.instruction
    }
    fn initial_observation(&self) -> String {
        format!("Sandbox ready at {}", self.dir.display())
    }
    fn step(&mut self, action: &Action) -> StepOutcome {
        // Execute first, then honor the completion marker: a compound
        // command may legitimately do work and finish with the marker.
        let output = Command::new("timeout")
            .args(["15s", "sh", "-lc", &action.command])
            .current_dir(&self.dir)
            .output();
        let mut outcome = match output {
            Ok(o) => {
                let mut text = String::from_utf8_lossy(&o.stdout).to_string();
                text.push_str(&String::from_utf8_lossy(&o.stderr));
                let text = truncate(text.trim(), 4_000);
                StepOutcome {
                    observation: if text.is_empty() {
                        "(no output)".into()
                    } else {
                        text
                    },
                    done: false,
                    reward: None,
                }
            }
            Err(e) => StepOutcome {
                observation: format!("failed to execute command: {e}"),
                done: false,
                reward: None,
            },
        };
        if crate::actions::is_completion(&action.command, &["<task_complete>".into()]) {
            self.completed = true;
            outcome.done = true;
            outcome
                .observation
                .push_str("\n[completion signal received]");
        }
        outcome
    }
    fn state_summary(&self) -> String {
        format!("cwd={}", self.dir.display())
    }
    fn is_success(&self) -> bool {
        self.completed
    }
    fn set_check_command(&mut self, cmd: Option<String>) {
        self.check_command = cmd;
    }
    fn check(&mut self) -> Option<bool> {
        let cmd = self.check_command.as_ref()?;
        let out = Command::new("timeout")
            .args(["15s", "sh", "-lc", cmd])
            .current_dir(&self.dir)
            .output()
            .ok()?;
        Some(out.status.success())
    }
}

/// Docker execution adapter: runs one long-lived container per run and
/// executes actions with `docker exec`. Network is disabled by default.
pub struct DockerEnv {
    pub task_id: String,
    pub instruction: String,
    container: String,
    completed: bool,
    check_command: Option<String>,
}

static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl DockerEnv {
    pub fn start(
        task_id: impl Into<String>,
        instruction: impl Into<String>,
        image: &str,
        network_none: bool,
    ) -> Result<Self> {
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let container = format!("midharness-{}-{}", std::process::id(), n);
        let mut args: Vec<String> = vec![
            "run".into(),
            "-d".into(),
            "--name".into(),
            container.clone(),
            "--memory".into(),
            "2g".into(),
            "--cpus".into(),
            "2".into(),
        ];
        if network_none {
            args.push("--network".into());
            args.push("none".into());
        }
        args.push(image.to_string());
        args.push("sleep".into());
        args.push("infinity".into());
        let out = Command::new("docker")
            .args(&args)
            .output()
            .context("spawning docker")?;
        if !out.status.success() {
            bail!(
                "docker run failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(Self {
            task_id: task_id.into(),
            instruction: instruction.into(),
            container,
            completed: false,
            check_command: None,
        })
    }

    pub fn container(&self) -> &str {
        &self.container
    }

    fn exec(&self, command: &str) -> String {
        self.exec_status(command).0
    }

    fn exec_status(&self, command: &str) -> (String, i32) {
        let out = Command::new("docker")
            .args([
                "exec",
                &self.container,
                "timeout",
                "60s",
                "sh",
                "-lc",
                command,
            ])
            .output();
        match out {
            Ok(o) => {
                let mut text = String::from_utf8_lossy(&o.stdout).to_string();
                text.push_str(&String::from_utf8_lossy(&o.stderr));
                let text = truncate(text.trim(), 6_000);
                let text = if text.is_empty() {
                    "(no output)".into()
                } else {
                    text
                };
                (text, o.status.code().unwrap_or(-1))
            }
            Err(e) => (format!("docker exec failed: {e}"), -1),
        }
    }
}

impl Drop for DockerEnv {
    fn drop(&mut self) {
        let _ = Command::new("docker")
            .args(["rm", "-f", &self.container])
            .output();
    }
}

impl Environment for DockerEnv {
    fn task_id(&self) -> &str {
        &self.task_id
    }
    fn instruction(&self) -> &str {
        &self.instruction
    }
    fn initial_observation(&self) -> String {
        self.exec("pwd; ls -la | head -50")
    }
    fn step(&mut self, action: &Action) -> StepOutcome {
        // Execute first, then honor the completion marker (see LocalEnv).
        let mut observation = self.exec(&action.command);
        let done = crate::actions::is_completion(&action.command, &["<task_complete>".into()]);
        if done {
            self.completed = true;
            observation.push_str("\n[completion signal received]");
        }
        StepOutcome {
            observation,
            done,
            reward: None,
        }
    }
    fn state_summary(&self) -> String {
        self.exec("pwd")
    }
    fn is_success(&self) -> bool {
        self.completed
    }
    fn set_check_command(&mut self, cmd: Option<String>) {
        self.check_command = cmd;
    }
    fn check(&mut self) -> Option<bool> {
        let cmd = self.check_command.clone()?;
        let (_, code) = self.exec_status(&cmd);
        Some(code == 0)
    }
}

/// Loads a TerminalBench-Lite-style task instruction from a task directory:
/// `instruction.md` (Harbor/TBLite layout) or the `instruction:` field of
/// `task.yaml` (classic Terminal-Bench layout).
pub fn load_task_instruction(task_dir: &std::path::Path) -> Result<String> {
    let md = task_dir.join("instruction.md");
    if md.exists() {
        return std::fs::read_to_string(&md).context("reading instruction.md");
    }
    let yaml = task_dir.join("task.yaml");
    if yaml.exists() {
        let text = std::fs::read_to_string(&yaml).context("reading task.yaml")?;
        for line in text.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("instruction:") {
                let v = rest.trim().trim_matches('"').trim_matches('\'');
                if !v.is_empty() && v != "|" && v != ">" {
                    return Ok(v.to_string());
                }
            }
        }
        bail!("task.yaml has a block-scalar instruction; provide instruction.md instead");
    }
    bail!("no instruction.md or task.yaml in {}", task_dir.display())
}

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        text.to_string()
    } else {
        let head: String = text.chars().take(limit).collect();
        format!("{head}\n[... observation truncated ...]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_env_checker_verdict() {
        let mut env = LocalEnv::new("t", "do a thing").unwrap();
        env.step(&Action {
            tool: "bash".into(),
            command: "printf hello > out.txt".into(),
            raw: String::new(),
        });
        env.set_check_command(Some("test -f out.txt".into()));
        assert_eq!(env.check(), Some(true));
        env.set_check_command(Some("test -f missing.txt".into()));
        assert_eq!(env.check(), Some(false));
        env.set_check_command(None);
        assert_eq!(env.check(), None);
    }

    #[test]
    fn local_env_executes_before_completion_marker() {
        let mut env = LocalEnv::new("t", "do a thing").unwrap();
        let out = env.step(&Action {
            tool: "bash".into(),
            command: "printf hello > out.txt; echo '<task_complete>'".into(),
            raw: String::new(),
        });
        assert!(out.done);
        assert!(
            env.dir().join("out.txt").exists(),
            "command must execute before completion is honored"
        );
        assert_eq!(
            std::fs::read_to_string(env.dir().join("out.txt")).unwrap(),
            "hello"
        );
    }
}
