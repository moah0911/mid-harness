//! Deterministic scripted demo tasks and environment.
//!
//! These tasks simulate terminal work so the full Mid-Harness pipeline can
//! be exercised without Docker or a real model: each task has a blocker,
//! correct/wrong fix commands, tests, and a completion action. The mock
//! generator samples candidate pools per phase; the mock verifier scores
//! commands heuristically (or with task knowledge in "oracle" mode, which
//! stands in for the paper's frontier verifier). The demo therefore shows
//! the *mechanism* — sampling width only helps when verification can tell
//! the candidates apart — not the paper's TerminalBench numbers.

use crate::environment::{Environment, StepOutcome};
use crate::types::Action;

/// Coarse task phase inferred from prompts/observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Start,
    Blocked,
    Fixed,
    Passing,
}

pub fn phase_from_text(text: &str) -> Phase {
    if text.contains("tests_passing=true") || text.contains("Tests passing") {
        Phase::Passing
    } else if text.contains("fix_applied=true") || text.contains("fix applied") {
        Phase::Fixed
    } else if text.contains("Tests failing") || text.contains("blocker") {
        Phase::Blocked
    } else {
        Phase::Start
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Complete,
    CorrectFix,
    WrongFix,
    Install,
    Test,
    Inspect,
    Other,
}

#[derive(Clone, Debug)]
pub struct DemoTask {
    pub id: &'static str,
    pub instruction: &'static str,
    pub blocker: &'static str,
    pub initial_obs: &'static str,
    pub correct_patterns: Vec<&'static str>,
    pub wrong_patterns: Vec<&'static str>,
    pub inspect: Vec<&'static str>,
    pub correct: Vec<&'static str>,
    pub wrong: Vec<&'static str>,
    pub test: Vec<&'static str>,
    pub install: Vec<&'static str>,
    pub complete: Vec<&'static str>,
}

pub fn classify(task: &DemoTask, command: &str) -> Kind {
    let cmd = command;
    if cmd.contains("<task_complete>") {
        return Kind::Complete;
    }
    if task.correct_patterns.iter().any(|p| cmd.contains(p)) {
        return Kind::CorrectFix;
    }
    if task.wrong_patterns.iter().any(|p| cmd.contains(p)) {
        return Kind::WrongFix;
    }
    if cmd.contains("npm install")
        || cmd.contains("pip install")
        || cmd.contains("apt-get")
        || cmd.contains("apt install")
    {
        return Kind::Install;
    }
    if cmd.contains("npm test")
        || cmd.contains("pytest")
        || cmd.contains("make test")
        || cmd.contains("cargo test")
        || cmd.contains("--test")
    {
        return Kind::Test;
    }
    if cmd.contains("cat ")
        || cmd.contains("ls ")
        || cmd.contains("grep ")
        || cmd.contains("find ")
        || cmd.contains("head ")
        || cmd.trim_start().starts_with("ls")
    {
        return Kind::Inspect;
    }
    Kind::Other
}

/// Oracle (frontier-proxy) score for a candidate in a given phase.
pub fn oracle_score(command: &str, task_id: &str, phase: Phase) -> i64 {
    let tasks = demo_tasks();
    let Some(task) = tasks.iter().find(|t| t.id == task_id) else {
        return 5;
    };
    match classify(task, command) {
        Kind::Complete => {
            if phase == Phase::Passing {
                10
            } else {
                1
            }
        }
        Kind::CorrectFix => match phase {
            Phase::Passing => 3,
            Phase::Fixed => 2, // already applied; re-applying wastes the step
            _ => 9,
        },
        Kind::WrongFix => 2,
        Kind::Install => 1,
        Kind::Test => match phase {
            Phase::Fixed => 8,
            Phase::Passing => 6,
            _ => 3,
        },
        Kind::Inspect => match phase {
            Phase::Start => 5,
            _ => 2,
        },
        Kind::Other => 4,
    }
}

/// Maps verifier goal text back to a demo task id (mock oracle routing).
pub fn task_id_from_goal(goal: &str) -> String {
    if goal.contains("TS6137") {
        "fix-jest-ts6137".into()
    } else if goal.contains("ENOENT") || goal.contains("package.json") && goal.contains("pytest") {
        "pytest-runner-missing-test".into()
    } else if goal.contains("solution.py") {
        "loop-repair-solution".into()
    } else {
        String::new()
    }
}

/// Candidate pool (8 commands) the mock generator samples from at a phase.
pub fn candidate_pool(task_id: &str, phase: Phase) -> Vec<String> {
    let tasks = demo_tasks();
    let Some(t) = tasks.iter().find(|t| t.id == task_id) else {
        return vec!["ls".into()];
    };
    let pick =
        |v: &Vec<&'static str>, i: usize| v.get(i % v.len()).copied().unwrap_or("ls").to_string();
    let raw: Vec<String> = match phase {
        Phase::Start => vec![
            pick(&t.inspect, 0),
            pick(&t.wrong, 0),
            pick(&t.install, 0),
            pick(&t.complete, 0),
            pick(&t.correct, 0),
            pick(&t.inspect, 1),
            pick(&t.wrong, 1),
            pick(&t.correct, 1),
        ],
        Phase::Blocked => vec![
            pick(&t.wrong, 0),
            pick(&t.inspect, 0),
            pick(&t.correct, 0),
            pick(&t.test, 0),
            pick(&t.wrong, 1),
            pick(&t.correct, 1),
            pick(&t.inspect, 2),
            pick(&t.test, 1),
        ],
        Phase::Fixed => vec![
            pick(&t.test, 0),
            pick(&t.wrong, 0),
            pick(&t.inspect, 0),
            pick(&t.complete, 0),
            pick(&t.correct, 0),
            pick(&t.test, 1),
            pick(&t.wrong, 1),
            pick(&t.inspect, 1),
        ],
        Phase::Passing => vec![
            pick(&t.inspect, 0),
            pick(&t.test, 0),
            pick(&t.complete, 0),
            pick(&t.wrong, 0),
            pick(&t.complete, 1),
            pick(&t.inspect, 1),
            pick(&t.test, 1),
            pick(&t.correct, 0),
        ],
    };
    raw
}

pub fn demo_tasks() -> Vec<DemoTask> {
    vec![
        DemoTask {
            id: "fix-jest-ts6137",
            instruction: "Repair the React/TypeScript app so Jest tests pass (error TS6137 when importing @types/user). Preserve strict mode and do not modify test files; fix the Jest/ts-jest configuration.",
            blocker: "TS6137: Cannot import type declaration files in UserList.test.tsx",
            initial_obs: "npm test -> Test Suites: 1 failed. error TS6137: Cannot import type declaration files ('@types/user'). Tests failing.",
            correct_patterns: vec!["ignoreCodes"],
            wrong_patterns: vec!["exclude", "tsconfig.test.json"],
            inspect: vec![
                "cat jest.config.js",
                "grep -R TS6137 . --include='*.tsx'",
                "ls -la",
                "cat package.json",
            ],
            correct: vec![
                "printf '%s\\n' \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
                "cat > jest.config.js <<'EOF'\nmodule.exports = { diagnostics: { ignoreCodes: [6137] } };\nEOF",
                "sed -i \"s/diagnostics: {/diagnostics: { ignoreCodes: [6137],/\" jest.config.js",
            ],
            wrong: vec![
                "printf '%s\\n' \"diagnostics: { exclude: ['TS6137'] }\" >> jest.config.js",
                "cat > tsconfig.test.json <<'EOF'\n{\"compilerOptions\": {\"strict\": true}}\nEOF",
                "sed -i \"s/excludePaths/exclude: ['TS6137']/\" jest.config.js",
            ],
            test: vec!["npm test", "npm test -- UserList.test.tsx", "npx jest UserList --runInBand"],
            install: vec!["npm install @types/user", "npm install"],
            complete: vec!["<task_complete>", "echo jest suites pass # <task_complete>"],
        },
        DemoTask {
            id: "pytest-runner-missing-test",
            instruction: "The test command fails with npm error ENOENT (no package.json). This is a Python project: set up a real test so `python -m pytest -q` passes, without inventing a JavaScript project.",
            blocker: "no Python tests exist; npm test cannot work in this project layout",
            initial_obs: "npm test -> npm error code ENOENT Could not read package.json. Tests failing. No test_*.py files found.",
            correct_patterns: vec!["test_smoke.py"],
            wrong_patterns: vec!["package.json"],
            inspect: vec![
                "ls -la",
                "cat README.md",
                "find . -maxdepth 2 -name '*.py' -print",
                "cat pyproject.toml",
            ],
            correct: vec![
                "printf 'def test_ok():\\n    assert True\\n' > test_smoke.py && python -m pytest -q test_smoke.py",
                "cat > test_smoke.py <<'EOF'\ndef test_smoke():\n    assert 1 + 1 == 2\nEOF",
                "printf 'def test_sanity(): assert 2 * 2 == 4\\n' > test_smoke.py",
            ],
            wrong: vec![
                "printf '{\"scripts\":{\"test\":\"pytest\"}}' > package.json && npm test",
                "echo '{\"name\":\"app\"}' > package.json && npm test",
                "npm init -y && npm test",
            ],
            test: vec!["python -m pytest -q", "pytest -q", "python -m pytest -q tests/"],
            install: vec!["npm install", "pip install pytest"],
            complete: vec!["<task_complete>", "echo pytest passing # <task_complete>"],
        },
        DemoTask {
            id: "loop-repair-solution",
            instruction: "Implement/fix /app/solution.py (solve function). The same failing command has been retried without change; diagnose the off-by-one error and repair solution.py, then verify with the targeted test.",
            blocker: "off_by_one error in solution.py canonical ordering; targeted test fails deterministically",
            initial_obs: "python solution.py --test -> FAIL test_03 (off_by_one). Retrying the identical command has not changed the result. Tests failing.",
            correct_patterns: vec!["off_by_one_fixed"],
            wrong_patterns: vec!["wrong_fix"],
            inspect: vec![
                "cat solution.py",
                "grep -n off_by_one solution.py",
                "ls -la",
                "sed -n '1,80p' solution.py",
            ],
            correct: vec![
                "sed -i 's/off_by_one/off_by_one_fixed/' solution.py",
                "python3 -c \"import pathlib; p=pathlib.Path('solution.py'); p.write_text(p.read_text().replace('off_by_one','off_by_one_fixed'))\"",
                "sed -i 's/off_by_one/off_by_one_fixed/g' solution.py && grep -n off_by_one_fixed solution.py",
            ],
            wrong: vec![
                "sed -i 's/off_by_one/wrong_fix/' solution.py",
                "cat > solution_debug.py <<'EOF'\n# debug only, no fix to solution.py\nEOF",
                "python3 -c \"print('wrong_fix applied to a copy, solution.py unchanged')\"",
            ],
            test: vec!["python solution.py --test", "python -m pytest -q test_solution.py", "python solution.py --test 3"],
            install: vec!["pip install numpy", "apt-get update"],
            complete: vec!["<task_complete>", "echo targeted test passes # <task_complete>"],
        },
    ]
}

/// Simulated terminal environment for a [`DemoTask`].
#[derive(Clone)]
pub struct ScriptedEnv {
    pub task: DemoTask,
    fix_applied: bool,
    tests_passing: bool,
    completed: bool,
}

impl ScriptedEnv {
    pub fn new(task: DemoTask) -> Self {
        Self {
            task,
            fix_applied: false,
            tests_passing: false,
            completed: false,
        }
    }
}

impl Environment for ScriptedEnv {
    fn task_id(&self) -> &str {
        self.task.id
    }
    fn instruction(&self) -> &str {
        self.task.instruction
    }
    fn initial_observation(&self) -> String {
        self.task.initial_obs.to_string()
    }
    fn step(&mut self, action: &Action) -> StepOutcome {
        let cmd = action.command.as_str();
        match classify(&self.task, cmd) {
            Kind::Complete => {
                if self.tests_passing {
                    self.completed = true;
                    StepOutcome { observation: "Task complete verified: required artifacts exist and tests pass.".into(), done: true, reward: Some(1.0) }
                } else {
                    StepOutcome {
                        observation: "Premature completion rejected: tests are not passing yet, so the task is not complete.".into(),
                        done: false,
                        reward: None,
                    }
                }
            }
            Kind::CorrectFix => {
                self.fix_applied = true;
                StepOutcome {
                    observation: format!("fix applied: the targeted change addressing '{}' is in place. Run the tests to verify.", self.task.blocker),
                    done: false,
                    reward: None,
                }
            }
            Kind::WrongFix => StepOutcome {
                observation: format!("Command ran but did not resolve the blocker ({}). Tests failing.", self.task.blocker),
                done: false,
                reward: None,
            },
            Kind::Install => StepOutcome {
                observation: "Package operation finished but made no progress on the actual blocker. Tests failing.".into(),
                done: false,
                reward: None,
            },
            Kind::Test => {
                if self.fix_applied {
                    self.tests_passing = true;
                    StepOutcome { observation: "Tests passing: all suites passed.".into(), done: false, reward: None }
                } else {
                    StepOutcome { observation: format!("Tests failing: {}.", self.task.blocker), done: false, reward: None }
                }
            }
            Kind::Inspect => StepOutcome {
                observation: format!("Inspection output confirms the blocker: {}.", self.task.blocker),
                done: false,
                reward: None,
            },
            Kind::Other => StepOutcome {
                observation: "No progress: the command did not change the relevant state.".into(),
                done: false,
                reward: None,
            },
        }
    }
    fn state_summary(&self) -> String {
        format!(
            "task={} fix_applied={} tests_passing={} completed={}",
            self.task.id, self.fix_applied, self.tests_passing, self.completed
        )
    }
    fn is_success(&self) -> bool {
        self.completed && self.tests_passing
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_env_full_solution_path() {
        let task = demo_tasks().into_iter().next().unwrap();
        let mut env = ScriptedEnv::new(task);
        let act = |c: &str| Action {
            tool: "bash".into(),
            command: c.into(),
            raw: c.into(),
        };
        let out = env.step(&act("npm test"));
        assert!(out.observation.contains("Tests failing"));
        let out = env.step(&act(
            "printf x \"diagnostics: { ignoreCodes: [6137] }\" >> jest.config.js",
        ));
        assert!(out.observation.contains("fix applied"));
        let out = env.step(&act("npm test"));
        assert!(out.observation.contains("Tests passing"));
        let out = env.step(&act("<task_complete>"));
        assert!(out.done);
        assert!(env.is_success());
    }

    #[test]
    fn premature_completion_rejected() {
        let task = demo_tasks().into_iter().next().unwrap();
        let mut env = ScriptedEnv::new(task);
        let out = env.step(&Action {
            tool: "bash".into(),
            command: "<task_complete>".into(),
            raw: String::new(),
        });
        assert!(!out.done);
        assert!(!env.is_success());
    }

    #[test]
    fn every_pool_has_eight_and_a_correct_fix() {
        for t in demo_tasks() {
            for phase in [Phase::Start, Phase::Blocked, Phase::Fixed, Phase::Passing] {
                let pool = candidate_pool(t.id, phase);
                assert_eq!(pool.len(), 8, "{} {:?}", t.id, phase);
                assert!(
                    pool.iter().any(|c| classify(&t, c) == Kind::CorrectFix),
                    "{} {:?}",
                    t.id,
                    phase
                );
            }
        }
    }
}
