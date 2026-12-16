//! Deterministic scripted backend for tests and the demo.
//!
//! One struct plays three roles depending on `mode`:
//! - `Generator`: samples candidate pools from [`crate::demo_tasks`] keyed
//!   by the task id embedded in the agent system prompt and the current
//!   phase inferred from the conversation.
//! - `Heuristic`: a weak self-verifier implementing the prompt guidelines
//!   as simple rules (penalize repeats, premature completion, installs;
//!   prefer concrete fixes and targeted state changes).
//! - `Oracle`: scores with task knowledge — the stand-in for the paper's
//!   frontier verifier used to probe generator coverage.
//! - `Weak`: near-random verifier (all candidates equal), used to show
//!   that width without verification gains little.

use crate::backend::{estimate_tokens, LlmBackend};
use crate::demo_tasks::{
    candidate_pool, oracle_score, phase_from_text, task_id_from_goal, DemoTask,
};
use crate::rng::Rng;
use crate::types::{Completion, CompletionRequest, Usage};
use anyhow::Result;
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MockMode {
    Generator,
    Heuristic,
    Oracle,
    Weak,
}

pub struct MockBackend {
    mode: MockMode,
    seed: u64,
    counter: Mutex<u64>,
}

impl MockBackend {
    pub fn new(mode: MockMode, seed: u64) -> Self {
        Self {
            mode,
            seed,
            counter: Mutex::new(0),
        }
    }
    pub fn generator(seed: u64) -> Self {
        Self::new(MockMode::Generator, seed)
    }
    pub fn verifier(mode: MockMode, seed: u64) -> Self {
        Self::new(mode, seed)
    }

    fn next_call(&self) -> u64 {
        let mut c = self.counter.lock().unwrap();
        let v = *c;
        *c += 1;
        v
    }
}

fn is_verifier_prompt(joined: &str) -> bool {
    joined.contains("strict action selector")
        || joined.contains("strict generative action-value evaluator")
        || joined.contains("strict pairwise action verifier")
}

fn extract_task_id(joined: &str) -> String {
    for line in joined.lines() {
        if let Some(rest) = line.trim().strip_prefix("Task-ID:") {
            let id = rest.split_whitespace().next().unwrap_or("");
            if !id.is_empty() {
                return id.to_string();
            }
        }
    }
    task_id_from_goal(joined)
}

fn executed_commands(joined: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in joined.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("Action ") {
            if let Some(colon) = rest.find(": ") {
                out.push(rest[colon + 2..].trim().to_string());
            }
        }
    }
    out
}

fn heuristic_score(command: &str, prompt: &str, executed: &[String]) -> i64 {
    let cmd = command;
    let lower = cmd.to_lowercase();
    let history = prompt;
    let tests_passing = history.contains("Tests passing") || history.contains("tests_passing=true");
    let blocker_shown = history.contains("Tests failing") || history.contains("fix applied");
    let mut score: i64 = 5;

    // concrete fix-like edits
    if lower.contains("sed -i")
        || lower.contains("cat >")
        || lower.contains("printf") && cmd.contains('>')
    {
        score = 7;
    }
    // known-good config keys / real test creation beat generic edits
    if cmd.contains("ignoreCodes") {
        score = 9;
    }
    if cmd.contains("test_smoke.py") && (cmd.contains("pytest") || cmd.contains("def test")) {
        score = 9;
    }
    if cmd.contains("off_by_one_fixed") {
        score = 9;
    }
    // targeted tests
    if lower.contains("pytest") || lower.contains("npm test") || lower.contains("--test") {
        score = score.max(6);
        if lower.contains("npm test") && history.contains("ENOENT") {
            score = 2; // wrong runner for this project
        }
    }
    // inspection is useful before the blocker is known, loops afterwards
    if lower.starts_with("cat ")
        || lower.starts_with("ls")
        || lower.contains("grep ")
        || lower.contains("find ")
    {
        score = if blocker_shown { 3 } else { 6 };
    }
    // installs are no-progress unless installs are the blocker
    if lower.contains("npm install") || lower.contains("apt-get") {
        score = 2;
    }
    if lower.contains("pip install") {
        score = 3;
    }
    // exact repeats of executed commands are loop behaviour
    if executed.iter().any(|c| c.trim() == cmd.trim()) {
        score = score.min(2);
    }
    // completion only when evidence supports it
    if cmd.contains("<task_complete>") {
        score = if tests_passing { 9 } else { 1 };
    }
    score.clamp(1, 10)
}

fn score_for(mode: MockMode, command: &str, prompt: &str) -> i64 {
    match mode {
        MockMode::Weak => 5,
        MockMode::Oracle => {
            let task_id = task_id_from_goal(prompt);
            let phase = phase_from_text(prompt);
            oracle_score(command, &task_id, phase)
        }
        _ => {
            let executed = executed_commands(prompt);
            heuristic_score(command, prompt, &executed)
        }
    }
}

fn section_between<'a>(text: &'a str, start: &str, end: &str) -> &'a str {
    let Some(s) = text.find(start) else { return "" };
    let s = s + start.len();
    match text[s..].find(end) {
        Some(e) => &text[s..s + e],
        None => &text[s..],
    }
}

fn parse_lettered(section: &str) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for line in section.lines() {
        let t = line.trim_end();
        if t.len() >= 2 && !t.ends_with(':') {
            // letter lines look like "A:" exactly (prompt format)
        }
        if t.len() == 2
            && t.ends_with(':')
            && t.chars()
                .next()
                .map(|c| c.is_ascii_uppercase())
                .unwrap_or(false)
        {
            out.push((t[..1].to_string(), String::new()));
        } else if let Some((_, last)) = out.last_mut() {
            if !last.is_empty() {
                last.push('\n');
            }
            last.push_str(t);
        }
    }
    out.into_iter()
        .map(|(l, c)| (l, c.trim().to_string()))
        .collect()
}

fn mock_tasks() -> Vec<DemoTask> {
    crate::demo_tasks::demo_tasks()
}

fn find_task(id: &str) -> Option<DemoTask> {
    mock_tasks().into_iter().find(|t| t.id == id)
}

impl LlmBackend for MockBackend {
    fn complete(&self, request: &CompletionRequest) -> Result<Completion> {
        let call = self.next_call();
        let joined = request
            .messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
        let input_tokens = estimate_tokens(&joined).max(1);

        let make = |choices: Vec<String>, ab: Option<(f64, f64)>| {
            let choice_output_tokens: Vec<u64> =
                choices.iter().map(|c| estimate_tokens(c).max(1)).collect();
            let output_tokens: u64 = choice_output_tokens.iter().sum();
            Completion {
                choices,
                choice_output_tokens,
                usage: Usage {
                    input_tokens,
                    output_tokens,
                },
                ab_logprobs: ab,
            }
        };

        if self.mode == MockMode::Generator && !is_verifier_prompt(&joined) {
            let task_id = extract_task_id(&joined);
            let phase = phase_from_text(&joined);
            let mut pool = candidate_pool(&task_id, phase);
            let mut rng = Rng::new(
                self.seed ^ call.wrapping_mul(0x9E37_79B97F4A7C15) ^ (joined.len() as u64),
            );
            rng.shuffle(&mut pool);
            let n = request.n.max(1);
            let mut choices: Vec<String> = pool.into_iter().take(n).collect();
            let mut variant = 0usize;
            while choices.len() < n {
                let base = choices
                    .get(variant % choices.len().max(1))
                    .cloned()
                    .unwrap_or_else(|| "ls".into());
                choices.push(format!("{base} # variant{}", variant + 1));
                variant += 1;
                if variant > 64 {
                    break;
                }
            }
            return Ok(make(choices, None));
        }

        // ---- verifier behaviours ----
        let mode = if self.mode == MockMode::Generator {
            MockMode::Heuristic
        } else {
            self.mode
        };

        if joined.contains("## CANDIDATE NEXT-ACTION\n") {
            // pointwise (listwise plural header checked below first via \n)
            let cand = section_between(
                &joined,
                "## CANDIDATE NEXT-ACTION",
                "Evaluate only this candidate",
            );
            let cmd = cand.trim();
            let score = score_for(mode, cmd, &joined).clamp(0, 10);
            let _ = find_task; // (task lookup kept for oracle routing parity)
            let text = format!(
                "{{\"reason\":\"heuristic evaluation of the single candidate\",\"predicted_next_state\":\"state change assessed\",\"score\":{}}}",
                score
            );
            return Ok(make(vec![text], None));
        }

        if joined.contains("## TRAJECTORY A") {
            // trajectory-level pairwise (Best-of-T verifier)
            let a = section_between(&joined, "## TRAJECTORY A", "## TRAJECTORY B");
            let b = section_between(&joined, "## TRAJECTORY B", "\u{1}END");
            let score_traj = |t: &str| -> i64 {
                if t.contains("Task complete verified") {
                    9
                } else if t.contains("Tests passing") {
                    7
                } else if t.contains("fix applied") {
                    5
                } else {
                    3
                }
            };
            let (sa, sb) = (score_traj(a), score_traj(b));
            let winner = if sa > sb {
                "A"
            } else if sb > sa {
                "B"
            } else {
                "TIE"
            };
            let text = format!(
                "{{\"reasoning\":\"compared completion evidence and test outcomes in both trajectories\",\"scores\":{{\"A\":{},\"B\":{}}},\"winner\":\"{}\"}}",
                sa, sb, winner
            );
            return Ok(make(vec![text], None));
        }

        if joined.contains("Summarize the agent trajectory") {
            // Sequential Refine five-field summary
            let commands = joined
                .lines()
                .filter(|l| l.trim_start().starts_with("$ "))
                .count();
            let failing = joined.matches("Tests failing").count();
            let last = joined.lines().rfind(|l| !l.trim().is_empty()).unwrap_or("");
            let text = format!(
                "Goal: complete the original task\nCompleted: ran {commands} commands\nFailed attempts: {failing} failing observations\nCurrent state: {last}\nNext steps: fix the remaining blocker, re-run targeted tests, and complete only when tests pass."
            );
            return Ok(make(vec![text], None));
        }

        if joined.contains("## CANDIDATE A") {
            let a = section_between(&joined, "## CANDIDATE A", "## CANDIDATE B")
                .trim()
                .to_string();
            let b = section_between(&joined, "## CANDIDATE B", "Compare the likely")
                .trim()
                .to_string();
            let sa = score_for(mode, &a, &joined);
            let sb = score_for(mode, &b, &joined);
            if request.logprob_ab {
                let diff = (sa - sb) as f64 * 0.8;
                let pa = 1.0 / (1.0 + (-diff).exp());
                let winner = if sa >= sb { "A" } else { "B" };
                let ab = Some((pa.ln().max(-30.0), (1.0 - pa).ln().max(-30.0)));
                return Ok(make(vec![winner.to_string()], ab));
            }
            let winner = if sa > sb {
                "A"
            } else if sb > sa {
                "B"
            } else {
                "TIE"
            };
            let reasoning = format!(
                "Requirement: resolve the current blocker without repeating failed work or declaring completion early. Evidence: the executed history and terminal state show the latest observation and which commands have already been tried. Candidate A ({}) would likely change the state by addressing the blocker directly, with risk if its details are wrong. Candidate B ({}) has a different expected effect and carries its own failure risk. Contrast: the higher-scored action makes more concrete progress toward the original task with less wasted motion, so it should be executed next. This comparison follows the observed evidence rather than surface plausibility.",
                truncate_short(&a), truncate_short(&b)
            );
            let text = format!(
                "{{\"reasoning\":{:?},\"scores\":{{\"A\":{},\"B\":{}}},\"winner\":\"{}\"}}",
                reasoning, sa, sb, winner
            );
            return Ok(make(vec![text], None));
        }

        if joined.contains("## CANDIDATE NEXT-ACTIONS") {
            let section =
                section_between(&joined, "## CANDIDATE NEXT-ACTIONS", "Return ONLY the JSON");
            let cands = parse_lettered(section);
            let mut best_letter = "A".to_string();
            let mut best_score = i64::MIN;
            for (letter, cmd) in &cands {
                let s = score_for(mode, cmd, &joined);
                if s > best_score {
                    best_score = s;
                    best_letter = letter.clone();
                }
            }
            let text = format!(
                "{{\"reason\":\"best expected progress toward the task\",\"best\":\"{}\"}}",
                best_letter
            );
            return Ok(make(vec![text], None));
        }

        // Fallback (e.g. trajectory/summary prompts): first-candidate behaviour.
        Ok(make(vec!["A".to_string()], None))
    }

    fn name(&self) -> &str {
        match self.mode {
            MockMode::Generator => "mock-generator",
            MockMode::Heuristic => "mock-heuristic-verifier",
            MockMode::Oracle => "mock-oracle-verifier",
            MockMode::Weak => "mock-weak-verifier",
        }
    }
}

fn truncate_short(s: &str) -> String {
    let one_line = s.replace('\n', " ");
    if one_line.chars().count() > 60 {
        format!("{}...", one_line.chars().take(57).collect::<String>())
    } else {
        one_line
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Message;

    #[test]
    fn generator_returns_n_candidates() {
        let b = MockBackend::generator(3);
        let req = CompletionRequest {
            messages: vec![
                Message::system("Task-ID: fix-jest-ts6137\nYou are an agent"),
                Message::user("Fix TS6137\nTests failing"),
            ],
            n: 8,
            temperature: 0.8,
            max_tokens: 100,
            logprob_ab: false,
            disable_thinking: false,
        };
        let c = b.complete(&req).unwrap();
        assert_eq!(c.choices.len(), 8);
    }

    #[test]
    fn oracle_pairwise_prefers_correct_fix() {
        let b = MockBackend::verifier(MockMode::Oracle, 0);
        let ctx = crate::types::StepContext {
            goal: "Repair so Jest tests pass (error TS6137)".into(),
            history_section: "Action 1: cat jest.config.js\nObservation: Tests failing: TS6137"
                .into(),
            state: "task=fix-jest-ts6137 fix_applied=false tests_passing=false completed=false"
                .into(),
            step_index: 1,
        };
        let prompt = crate::prompts::pairwise_prompt(
            &ctx,
            "printf '%s\\n' \"diagnostics: { exclude: ['TS6137'] }\" >> jest.config.js",
            "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
        );
        let req = CompletionRequest {
            messages: vec![Message::user(prompt)],
            n: 1,
            temperature: 0.0,
            max_tokens: 2048,
            logprob_ab: false,
            disable_thinking: true,
        };
        let c = b.complete(&req).unwrap();
        assert!(
            c.choices[0].contains("\"winner\":\"B\""),
            "got: {}",
            c.choices[0]
        );
    }

    #[test]
    fn decision_only_returns_ab_logprobs() {
        let b = MockBackend::verifier(MockMode::Heuristic, 0);
        let ctx = crate::types::StepContext {
            goal: "Fix it".into(),
            history_section: "Action 1: ls\nObservation: Tests failing".into(),
            state: String::new(),
            step_index: 1,
        };
        let prompt = crate::prompts::decision_only_prompt(
            &ctx,
            "ls -la",
            "sed -i 's/off_by_one/off_by_one_fixed/' solution.py",
        );
        let req = CompletionRequest {
            messages: vec![Message::user(prompt)],
            n: 1,
            temperature: 0.0,
            max_tokens: 1,
            logprob_ab: true,
            disable_thinking: true,
        };
        let c = b.complete(&req).unwrap();
        let (la, lb) = c.ab_logprobs.expect("ab logprobs");
        assert!(
            lb > la,
            "fix (B) should score above ls (A): logprob B {lb} vs A {la}"
        );
    }
}
