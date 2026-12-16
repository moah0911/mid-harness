//! JSONL telemetry: run results are appended line-by-line so interrupted
//! benchmark runs can resume and traces can be replayed.

use crate::types::RunResult;
use anyhow::{bail, Context, Result};
use serde::{de::DeserializeOwned, Serialize};
use std::io::Write;
use std::path::Path;

/// Loads all runs from a JSONL file written by [`append_run`].
pub fn load_runs(path: &Path) -> Result<Vec<RunResult>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let r: RunResult = serde_json::from_str(line)
            .with_context(|| format!("{}:{} invalid run record", path.display(), i + 1))?;
        out.push(r);
    }
    Ok(out)
}

/// Appends one run as a JSON line (creating parent directories).
pub fn append_run(path: &Path, run: &RunResult) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).context("creating output directory")?;
    }
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(|| format!("opening {}", path.display()))?;
    let line = serde_json::to_string(run).context("serializing run record")?;
    writeln!(f, "{line}").context("writing run record")?;
    Ok(())
}

/// Generic JSONL writers/readers for distillation datasets.
pub fn write_jsonl<T: Serialize>(path: &Path, items: &[T]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).context("creating output directory")?;
        }
    }
    let mut f =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    for item in items {
        writeln!(
            f,
            "{}",
            serde_json::to_string(item).context("serializing record")?
        )
        .context("writing record")?;
    }
    Ok(())
}

pub fn read_jsonl<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str::<T>(line) {
            Ok(v) => out.push(v),
            Err(e) => bail!("{}:{}: {e}", path.display(), i + 1),
        }
    }
    Ok(out)
}
