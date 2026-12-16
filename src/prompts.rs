//! Verifier prompt templates (Appendix B.6) and history rendering.
//!
//! The prompts below are the paper's listwise / pointwise / pairwise
//! templates with the shared "search controller" guidelines. The verifier
//! receives the task, executed history, and current terminal state plus the
//! candidates — never the generator's reasoning.

use crate::types::{ExecutedStep, StepContext};

const GUIDELINES: &str = "\
Guidelines:
- act as a search controller, loop breaker, and finalization driver, not only as a local plausibility judge,
- prefer candidates that shrink the remaining search space or change the state toward completion over candidates that only produce more observations,
- if recent history shows repeated inspection, broad file reading, repeated test runs, repeated waits, repeated server status checks, or repeated package installs without a new state change, penalize more of the same,
- use inspection/debugging only when it resolves a specific unknown needed for the next fix; otherwise prefer a concrete fix, a minimal targeted test, or completion,
- if required artifacts exist and recent evidence supports the ORIGINAL task requirements, prefer finalization over additional broad verification,
- reject completion when required artifacts are missing, recent tests fail, or the candidate relies on unsupported assumptions,
- prefer the smallest action that either fixes a known blocker, verifies a specific requirement, or safely completes the task,
- treat dependency installs, environment rebuilds, waits, restarts, and status checks as no-progress unless the current state shows they are the specific blocker.";

/// Renders executed history as the verifier's history section.
pub fn render_history(steps: &[ExecutedStep]) -> String {
    if steps.is_empty() {
        return "No commands executed yet.".into();
    }
    let mut out = String::new();
    for (i, s) in steps.iter().enumerate() {
        out.push_str(&format!(
            "Action {}: {}\nObservation: {}\n",
            i + 1,
            s.command,
            s.observation
        ));
    }
    out.trim_end().to_string()
}

/// Truncates text to `limit` chars keeping head and tail (the paper caps
/// verifier history at 8,000 characters for the relevant configurations).
pub fn truncate_middle(text: &str, limit: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= limit || limit < 32 {
        return text.to_string();
    }
    let marker = " [...] ";
    let budget = limit.saturating_sub(marker.chars().count());
    let head = budget / 2;
    let tail = budget - head;
    let mut out: String = chars[..head].iter().collect();
    out.push_str(marker);
    out.extend(&chars[chars.len() - tail..]);
    out
}

/// Renders one candidate for display, applying the paper's display-shortening
/// marker for very long commands: "[... N chars hidden for DISPLAY ONLY ...]".
pub fn render_candidate(command: &str) -> String {
    const MAX: usize = 1_600;
    let chars: Vec<char> = command.chars().collect();
    if chars.len() <= MAX {
        return command.to_string();
    }
    let head = 800;
    let tail = 800;
    let hidden = chars.len() - head - tail;
    let mut out: String = chars[..head].iter().collect();
    out.push_str(&format!(
        "\n[... {} chars hidden for DISPLAY ONLY ...]\n",
        hidden
    ));
    out.extend(&chars[chars.len() - tail..]);
    out
}

fn context_block(ctx: &StepContext) -> String {
    format!(
        "## ORIGINAL TASK (ground truth)\n{}\n{}\n## CURRENT TERMINAL STATE\n{}",
        ctx.goal, ctx.history_section, ctx.state
    )
}

/// Appendix B.6.1 — listwise verification. Candidates are given as
/// `letter:`-prefixed blocks in the order provided (the caller shuffles).
pub fn listwise_prompt(ctx: &StepContext, candidate_commands: &[String]) -> String {
    let mut cands = String::new();
    for (i, cmd) in candidate_commands.iter().enumerate() {
        let letter = letter(i);
        cands.push_str(&format!("{}:\n{}\n\n", letter, render_candidate(cmd)));
    }
    format!(
        "You are a strict action selector for an autonomous agent solving a command-line task. You are\ngiven the ORIGINAL task (the ground truth — do not trust any drifted summary), the commands\nALREADY EXECUTED so far, the current terminal state, and several CANDIDATE next-actions\nproduced by the agent. The candidates are anonymized and shuffled.\n\n\
Pick the SINGLE candidate that best makes correct progress toward fully completing the ORIGINAL\ntask. Judge on:\n\
- correctness & expected effect of the commands on the current state,\n\
- progress toward the goal without going off-objective or violating any \"do NOT\" constraints in\nthe task,\n\
- NOT prematurely declaring the task complete when work clearly remains (reject lazy \"good\nenough\" finishes),\n\
- avoiding repeating an action already in the executed-command history, especially one that did\nnot change the state or previously failed.\n\n\
A candidate's rendering may contain a marker like \"[... N chars hidden for DISPLAY ONLY ...]\".\nThat is a display-shortening artifact, NOT a sign that the action is incomplete or malformed —\nevery candidate shown is a complete, runnable action. Judge candidates on their intent and\ncorrectness; never reject one merely because its rendering was shortened.\n\n\
Respond with ONLY a JSON object with the reason field first:\n\
{{\"reason\": \"<=30 words\", \"best\": \"<letter>\"}}\n\n\
{guidelines}\n\n\
{context}\n\n\
## CANDIDATE NEXT-ACTIONS\n{candidates}\n\
Return ONLY the JSON object choosing the best candidate letter.",
        guidelines = GUIDELINES,
        context = context_block(ctx),
        candidates = cands.trim_end(),
    )
}

/// Appendix B.6.2 — pointwise verification.
pub fn pointwise_prompt(ctx: &StepContext, candidate: &str) -> String {
    format!(
        "You are a strict generative action-value evaluator for an autonomous agent solving a command-line\ntask. Evaluate ONE candidate next-action independently, without assuming that it is better or\nworse than unseen alternatives.\n\n\
Predict the action's likely effect from the current terminal state and executed history. Judge\nwhether it makes concrete progress toward the ORIGINAL task, its risk of damaging or drifting\nfrom the solution, whether it repeats prior no-progress work, and whether it fits the current\nphase of work. Reject premature completion unless existing evidence supports every material\nrequirement.\n\n\
Score ABSOLUTE expected value over doing nothing, not mere plausibility. First simulate the\ncommand's concrete next state, including likely errors and unchanged artifacts. Then identify\nwhat task requirement remains unresolved. Do not infer progress from analysis text that the\nactual command does not implement.\n\n\
Assign an integer score from 0 to 10 using these strict anchors:\n\
0: invalid, destructive, or directly contradicts the task,\n\
1-2: off-target, repeats failed work, or likely leaves the state unchanged,\n\
3-4: marginal information or cleanup without resolving a current blocker,\n\
5-6: useful, necessary progress but substantial work or uncertainty remains,\n\
7-8: strong concrete progress that resolves a known blocker with limited risk,\n\
9: near-decisive progress with direct evidence that the action should work,\n\
10: reserve for a clearly correct decisive action, or safe completion supported by evidence for\nevery material requirement.\n\n\
Calibration rules:\n\
- cap repeated restarts, rewrites, tests, waits, or installs at 3 unless new state evidence\nmakes this repetition necessary,\n\
- cap unsupported completion at 2,\n\
- an action that merely prepares for future work is normally at most 5,\n\
- uncertainty lowers the score; never award 8-10 just because an action is plausible or well\nexplained.\n\n\
Respond with ONLY this JSON object, with reason first:\n\
{{\"reason\":\"<=30 words\",\"predicted_next_state\":\"<=40 words\",\"score\":<integer 0-10>}}\n\n\
{guidelines}\n\n\
{context}\n\n\
## CANDIDATE NEXT-ACTION\n{candidate}\n\n\
Evaluate only this candidate. Return ONLY the required JSON object.",
        guidelines = GUIDELINES,
        context = context_block(ctx),
        candidate = render_candidate(candidate),
    )
}

/// Appendix B.6.3 — pairwise verification. The reasoning must be one plain
/// string following the logical order: Requirement, Evidence, A, B, Contrast.
pub fn pairwise_prompt(ctx: &StepContext, candidate_a: &str, candidate_b: &str) -> String {
    format!(
        "You are a strict pairwise action verifier for an autonomous agent solving a command-line task.\nCompare exactly TWO candidate next-actions from the same current state. Score both actions and\nselect the one with greater expected progress toward fully completing the ORIGINAL task.\n\n\
Produce a compact, structured proof of the comparison rather than free-form chain-of-thought. The '\nreasoning' value must be ONE plain string, not an object, array, or nested JSON. It must\ncontain concrete, candidate-grounded information. Do not repeat the task, praise style, or use\ngeneric claims such as \"more robust\" without naming the relevant effect, evidence, or failure\nmode.\n\n\
Within that single string, reason in this exact logical order: 1) Requirement: identify the one\nunresolved requirement that most separates the actions. 2) Evidence: cite relevant history or\nterminal-state evidence. 3) A: predict candidate A's next-state effect and most important\nfailure risk. 4) B: do the same for candidate B. 5) Contrast: state the causal reason one\naction outranks the other. Keep these steps in the prose; do not create additional JSON keys.\n\n\
Use 1-10 integer scores with common anchors:\n\
1: invalid, destructive, or directly contradicts the task,\n\
2-3: off-target, repeated no-progress work, or likely unchanged state,\n\
4-5: limited information or preparatory progress with major work remaining,\n\
6-7: useful concrete progress, but with material uncertainty or incompleteness,\n\
8-9: strong, low-risk progress that resolves a known blocker,\n\
10: clearly correct decisive action, or fully evidenced safe completion.\n\n\
The higher score must win whenever the scores differ. When the integer scores are equal, use TIE\nfor truly indistinguishable actions; A or B may express a slight, explicitly reasoned\npreference that falls within the same score anchor. A display-shortening marker does not make\nan action incomplete. Judge actual commands, not confident analysis text.\n\n\
Each reasoning string must be substantive but concise. The complete reasoning must contain 45-160\nlexical tokens. Respond with ONLY this JSON object in the shown field order:\n\
{{\"reasoning\":\"45-160 tokens covering steps 1-5 in order\",\"scores\":{{\"A\":<integer 1-10>,\"B\":<integer 1-10>}},\"winner\":\"A or B or TIE\"}}\n\n\
{guidelines}\n\n\
{context}\n\n\
## CANDIDATE A\n{a}\n\n\
## CANDIDATE B\n{b}\n\n\
Compare the likely next states and return ONLY the required JSON object.",
        guidelines = GUIDELINES,
        context = context_block(ctx),
        a = render_candidate(candidate_a),
        b = render_candidate(candidate_b),
    )
}

/// Decision-only pairwise prompt: the verifier emits a single A/B token and
/// the decision comes from normalized first-token log-probabilities (Eq. 4).
pub fn decision_only_prompt(ctx: &StepContext, candidate_a: &str, candidate_b: &str) -> String {
    format!(
        "You are a strict pairwise action verifier for an autonomous agent solving a command-line task.\nCompare exactly TWO candidate next-actions from the same current state and reply with a single\nletter: A if candidate A makes greater expected progress toward fully completing the ORIGINAL\ntask, B if candidate B does. Reply with only \"A\" or \"B\" — no reasoning, no punctuation.\n\n\
{guidelines}\n\n\
{context}\n\n\
## CANDIDATE A\n{a}\n\n\
## CANDIDATE B\n{b}\n\n\
Reply with only A or B.",
        guidelines = GUIDELINES,
        context = context_block(ctx),
        a = render_candidate(candidate_a),
        b = render_candidate(candidate_b),
    )
}

/// Trajectory-level pairwise prompt used by Best-of-T (LLM-as-a-verifier
/// pivot tournament over completed trajectories).
pub fn trajectory_pairwise_prompt(goal: &str, run_a: &str, run_b: &str) -> String {
    format!(
        "You are a strict verifier comparing two completed agent trajectories for the same task.\nScore both trajectories and select the one that better completed the task. Use 1-10 integer\nscores with common anchors: 1 = failed/destructive, 2-3 = off-target or no progress,\n4-5 = partial progress, 6-7 = useful progress with material incompleteness, 8-9 = strong\ncompletion, 10 = clearly correct complete solution. The higher score must win whenever the\nscores differ; equal scores permit TIE or a slight reasoned preference.\n\n\
Respond with ONLY this JSON object:\n\
{{\"reasoning\":\"concrete evidence from both trajectories\",\"scores\":{{\"A\":<integer 1-10>,\"B\":<integer 1-10>}},\"winner\":\"A or B or TIE\"}}\n\n\
## ORIGINAL TASK\n{goal}\n\n\
## TRAJECTORY A\n{a}\n\n\
## TRAJECTORY B\n{b}",
        goal = goal,
        a = truncate_middle(run_a, 6_000),
        b = truncate_middle(run_b, 6_000),
    )
}

/// Sequential Refine summary prompt: five fields following Kim et al.
pub fn summary_prompt(goal: &str, trajectory: &str) -> String {
    format!(
        "Summarize the agent trajectory below for a fresh refinement attempt at the same task.\nUse exactly these five fields, each concise and grounded in the trajectory:\n\
Goal: ...\nCompleted: ...\nFailed attempts: ...\nCurrent state: ...\nNext steps: ...\n\n\
## ORIGINAL TASK\n{goal}\n\n\
## TRAJECTORY\n{trajectory}",
        goal = goal,
        trajectory = truncate_middle(trajectory, 24_000),
    )
}

/// Candidate letter for listwise prompts (A=0, ..., Z=25, then A1, B1, ...).
pub fn letter(i: usize) -> String {
    if i < 26 {
        ((b'A' + i as u8) as char).to_string()
    } else {
        format!("{}{}", (b'A' + (i % 26) as u8) as char, i / 26)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> StepContext {
        StepContext {
            goal: "Fix the build".into(),
            history_section: "Action 1: ls\nObservation: missing file".into(),
            state: "cwd=/app".into(),
            step_index: 1,
        }
    }

    #[test]
    fn prompts_contain_required_sections() {
        let c = ctx();
        let l = listwise_prompt(&c, &["ls".into(), "make".into()]);
        assert!(l.contains("ORIGINAL TASK (ground truth)"));
        assert!(l.contains("CANDIDATE NEXT-ACTIONS"));
        assert!(l.contains("A:\nls"));
        assert!(l.contains("\"best\""));

        let p = pointwise_prompt(&c, "ls");
        assert!(p.contains("CANDIDATE NEXT-ACTION"));
        assert!(p.contains("\"score\""));

        let pw = pairwise_prompt(&c, "ls", "make test");
        assert!(pw.contains("CANDIDATE A"));
        assert!(pw.contains("CANDIDATE B"));
        assert!(pw.contains("\"winner\""));
        assert!(pw.contains("search controller"));

        let d = decision_only_prompt(&c, "ls", "make test");
        assert!(d.contains("only \"A\" or \"B\""));
    }

    #[test]
    fn truncate_middle_respects_limit() {
        let text = "x".repeat(10_000);
        let t = truncate_middle(&text, 8_000);
        assert!(t.chars().count() <= 8_000);
        assert!(t.contains("[...]"));
    }

    #[test]
    fn render_candidate_marks_hidden() {
        let long = "a".repeat(3_000);
        let r = render_candidate(&long);
        assert!(r.contains("DISPLAY ONLY"));
        assert!(r.chars().count() < 3_000);
    }
}
