//! Candidate action parsing, validity, deduplication, and completion
//! detection (Appendix B.2: "Candidates are valid if their tool calls parse
//! successfully. Candidates with identical tool names and arguments are
//! deduplicated, retaining the first occurrence.").

use crate::types::{Action, Candidate};

/// Strips `<think>...</think>` reasoning blocks. The generator reasons
/// before each action with `<think>` tags (paper footnote 1); parsing only
/// needs the emitted action.
pub fn strip_think(text: &str) -> String {
    let mut out = text.to_string();
    while let Some(start) = out.find("<think>") {
        let Some(end_rel) = out[start..].find("</think>") else {
            break;
        };
        let end = start + end_rel + "</think>".len();
        out.replace_range(start..end, "");
    }
    out
}

/// Parses one sampled completion into an [`Action`].
///
/// Supported forms (checked in order):
/// 1. Fenced code block (```bash ... ``` or ``` ... ```)
/// 2. `<bash>...</bash>` tags
/// 3. JSON object with a `command` (or nested `arguments.command`) field
/// 4. Lines prefixed with `$ `
/// 5. The raw text itself as a shell command
pub fn parse_action(raw: &str) -> Result<Action, String> {
    let text = strip_think(raw);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("empty completion".into());
    }
    if let Some(cmd) = extract_fenced(&text) {
        return finish("bash", cmd, raw);
    }
    if let Some(cmd) = extract_bash_tag(&text) {
        return finish("bash", cmd, raw);
    }
    if let Some(cmd) = extract_function_parameter(&text) {
        return finish("bash", cmd, raw);
    }
    if trimmed.starts_with('{') {
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) {
            let tool = value
                .get("tool")
                .or_else(|| value.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("bash")
                .to_string();
            let cmd = value
                .get("command")
                .or_else(|| value.get("cmd"))
                .or_else(|| value.get("script"))
                .or_else(|| value.get("arguments").and_then(|a| a.get("command")))
                .and_then(|v| v.as_str());
            return match cmd {
                Some(c) => finish(&tool, c.to_string(), raw),
                None => Err("JSON action without a command field".into()),
            };
        }
        // Not valid JSON: fall through to raw shell text.
    }
    if let Some(cmd) = extract_dollar_lines(&text) {
        return finish("bash", cmd, raw);
    }
    finish("bash", trimmed.to_string(), raw)
}

fn finish(tool: &str, command: String, raw: &str) -> Result<Action, String> {
    let command = command.trim().to_string();
    if command.is_empty() {
        return Err("empty command".into());
    }
    Ok(Action {
        tool: tool.to_string(),
        command,
        raw: raw.to_string(),
    })
}

fn extract_fenced(text: &str) -> Option<String> {
    let fence = text.find("```")?;
    let after = &text[fence + 3..];
    let body_start = after.find('\n').map(|i| i + 1).unwrap_or(0);
    let body = &after[body_start..];
    let end = body.find("```")?;
    Some(body[..end].to_string())
}

fn extract_bash_tag(text: &str) -> Option<String> {
    let start = text.find("<bash>")? + "<bash>".len();
    let end = text[start..].find("</bash>")? + start;
    Some(text[start..end].to_string())
}

/// Hermes/Qwen-style tool call:
/// `<function><parameter name="command">ls -la</parameter></function>`
/// (also Anthropic-style `<invoke ...><parameter name="command">...`).
fn extract_function_parameter(text: &str) -> Option<String> {
    let marker = "<parameter name=\"command\">";
    let start = text.find(marker)? + marker.len();
    let end = text[start..].find("</parameter>")? + start;
    Some(text[start..end].to_string())
}

fn extract_dollar_lines(text: &str) -> Option<String> {
    let mut cmds = Vec::new();
    for line in text.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("$ ") {
            cmds.push(rest.to_string());
        }
    }
    if cmds.is_empty() {
        None
    } else {
        Some(cmds.join("\n"))
    }
}

/// Parses every sampled choice into a [`Candidate`], preserving order.
/// Unparsable choices are kept with `valid = false` so the wrapper can
/// fall back to the first sampled candidate (Appendix B.2).
pub fn parse_candidates(choices: &[String]) -> Vec<Candidate> {
    choices
        .iter()
        .enumerate()
        .map(|(index, raw)| match parse_action(raw) {
            Ok(action) => Candidate {
                index,
                action,
                valid: true,
                parse_error: None,
            },
            Err(e) => Candidate {
                index,
                action: Action {
                    tool: "bash".into(),
                    command: raw.trim().to_string(),
                    raw: raw.clone(),
                },
                valid: false,
                parse_error: Some(e),
            },
        })
        .collect()
}

/// Deduplication key: tool name + exact (trimmed) command.
pub fn dedup_key(c: &Candidate) -> String {
    format!("{}\u{0}{}", c.action.tool, c.action.command.trim())
}

/// Returns the retained candidates: valid ones only, deduplicated by
/// [`dedup_key`] keeping the first occurrence, in sampling order.
pub fn retained_candidates(candidates: &[Candidate]) -> Vec<Candidate> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for c in candidates {
        if !c.valid {
            continue;
        }
        if seen.insert(dedup_key(c)) {
            out.push(c.clone());
        }
    }
    out
}

/// True when the command contains any completion marker.
pub fn is_completion(command: &str, markers: &[String]) -> bool {
    markers
        .iter()
        .any(|m| !m.is_empty() && command.contains(m.as_str()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fenced_bash() {
        let raw = "Let me check.\n```bash\nls -la\n```";
        let a = parse_action(raw).unwrap();
        assert_eq!(a.command, "ls -la");
    }

    #[test]
    fn parses_json_tool_call() {
        let raw = r#"{"tool":"bash","arguments":{"command":"pytest -q"}}"#;
        let a = parse_action(raw).unwrap();
        assert_eq!(a.tool, "bash");
        assert_eq!(a.command, "pytest -q");
    }

    #[test]
    fn parses_dollar_lines() {
        let a = parse_action("$ npm test\n$ echo done").unwrap();
        assert_eq!(a.command, "npm test\necho done");
    }

    #[test]
    fn parses_hermes_function_parameter() {
        let raw = "<function>\n<parameter name=\"command\">ls -la\n</parameter>\n</function>";
        let a = parse_action(raw).unwrap();
        assert_eq!(a.command, "ls -la");
        let raw2 = "Let me look.\n<invoke name=\"bash\"><parameter name=\"command\">pwd && ls</parameter></invoke>";
        assert_eq!(parse_action(raw2).unwrap().command, "pwd && ls");
    }

    #[test]
    fn strips_think() {
        let raw = "<think>reasoning here</think>\n```bash\nmake test\n```";
        let a = parse_action(raw).unwrap();
        assert_eq!(a.command, "make test");
    }

    #[test]
    fn empty_is_invalid() {
        let cands = parse_candidates(&["  ".into(), "ls".into()]);
        assert!(!cands[0].valid);
        assert!(cands[1].valid);
    }

    #[test]
    fn dedup_keeps_first_valid_only() {
        let cands =
            parse_candidates(&["ls".into(), "ls".into(), " {bad json".into(), "pwd".into()]);
        let kept = retained_candidates(&cands);
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0].index, 0);
        assert_eq!(kept[1].index, 2);
        assert_eq!(kept[2].index, 3);
    }

    #[test]
    fn completion_marker_detected() {
        assert!(is_completion(
            "echo done <task_complete>",
            &["<task_complete>".into()]
        ));
        assert!(!is_completion("ls", &["<task_complete>".into()]));
    }
}
