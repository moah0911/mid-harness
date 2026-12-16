//! Mid-Harness: scaling actions between model and harness for terminal agents.
//!
//! This crate implements the method described in
//! "Mid-Harness: Scaling Actions Between Model and Harness for Terminal
//! Agents" (arXiv:2609.39982). At each step the generator proposes `N`
//! candidate actions from the same history; a verifier selects exactly one
//! before execution, while the generator and the harness stay unchanged.
//!
//! Main seams (see ARCHITECTURE.md):
//! - [`backend::LlmBackend`] — model calls (OpenAI-compatible or mock)
//! - [`mid_harness::MidHarness`] — the model-call wrapper
//! - [`environment::Environment`] — terminal execution
//! - [`verifiers`] — listwise / pointwise / pairwise / decision-only mechanisms

pub mod actions;
pub mod agent;
pub mod aggregation;
pub mod backend;
pub mod demo_tasks;
pub mod distillation;
pub mod environment;
pub mod metrics;
pub mod mid_harness;
pub mod mock_backend;
pub mod prompts;
pub mod report;
pub mod rng;
pub mod runner;
pub mod scaling;
pub mod telemetry;
pub mod tournament;
pub mod types;
pub mod verifiers;

pub use types::{
    Action, Candidate, ComparisonRecord, Completion, CompletionRequest, ExecutedStep, Mechanism,
    Message, MidHarnessConfig, ModelScale, RunResult, StepContext, StepRecord, Usage,
};
