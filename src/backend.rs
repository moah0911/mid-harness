//! Model backends.
//!
//! [`LlmBackend`] is the seam every model call crosses. Two adapters ship:
//! [`OpenAiCompatBackend`] (any OpenAI-compatible chat-completions endpoint:
//! OpenAI, vLLM, Ollama's OpenAI mode, OpenRouter, ...) and the deterministic
//! scripted [`crate::mock_backend::MockBackend`] used by tests and the demo.

use crate::types::{Completion, CompletionRequest, Usage};
use anyhow::{bail, Context, Result};

pub trait LlmBackend: Send + Sync {
    fn complete(&self, request: &CompletionRequest) -> Result<Completion>;
    fn name(&self) -> &str;
}

/// OpenAI-compatible chat completions backend over HTTPS (or HTTP for local
/// servers such as vLLM/Ollama).
#[derive(Clone)]
pub struct OpenAiCompatBackend {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub max_retries: usize,
    agent: ureq::Agent,
}

impl OpenAiCompatBackend {
    pub fn new(
        base_url: impl Into<String>,
        model: impl Into<String>,
        api_key: Option<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key,
            model: model.into(),
            max_retries: 5,
            agent: ureq::Agent::new(),
        }
    }

    fn endpoint(&self) -> String {
        let base = self.base_url.trim_end_matches('/');
        if base.ends_with("/chat/completions") {
            base.to_string()
        } else {
            format!("{base}/chat/completions")
        }
    }

    fn build_body(&self, request: &CompletionRequest) -> serde_json::Value {
        let messages: Vec<serde_json::Value> = request
            .messages
            .iter()
            .map(|m| serde_json::json!({"role": m.role, "content": m.content}))
            .collect();
        let mut body = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "n": request.n.max(1),
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
        });
        if request.logprob_ab {
            body["logprobs"] = serde_json::json!(true);
            // Need both A and B candidates at the first position (Eq. 4);
            // top-1 would only ever return the winner's log-prob.
            body["top_logprobs"] = serde_json::json!(20);
        }
        if request.disable_thinking {
            // vLLM/NIM convention (paper Table 4: verifier thinking Off).
            body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": false});
        }
        body
    }
}

impl LlmBackend for OpenAiCompatBackend {
    fn complete(&self, request: &CompletionRequest) -> Result<Completion> {
        let body = self.build_body(request);
        let mut last_err: Option<anyhow::Error> = None;
        for attempt in 0..=self.max_retries {
            let mut req = self.agent.post(&self.endpoint());
            if let Some(key) = &self.api_key {
                req = req.set("Authorization", &format!("Bearer {key}"));
            }
            match req.send_json(&body) {
                Ok(resp) => {
                    let value: serde_json::Value = resp
                        .into_json()
                        .context("parsing chat-completions response as JSON")?;
                    return parse_openai_response(&value);
                }
                Err(e) => {
                    // HTTP 429 (rate limit) and 5xx get exponential backoff;
                    // Retry-After, when present, takes precedence.
                    let retry_after = match &e {
                        ureq::Error::Status(_, resp) => resp
                            .header("Retry-After")
                            .and_then(|v| v.trim().parse::<u64>().ok()),
                        _ => None,
                    };
                    last_err = Some(e.into());
                    if attempt < self.max_retries {
                        std::thread::sleep(std::time::Duration::from_millis(backoff_ms(
                            attempt,
                            retry_after,
                        )));
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("request failed"))).context(format!(
            "chat completion request to {} (model {}) failed after retries",
            self.endpoint(),
            self.model
        ))
    }

    fn name(&self) -> &str {
        &self.model
    }
}

/// Retry delay in milliseconds: `Retry-After` seconds when given
/// (clamped to [200ms, 60s]), else exponential 1s·2^attempt capped at 30s.
fn backoff_ms(attempt: usize, retry_after_secs: Option<u64>) -> u64 {
    if let Some(s) = retry_after_secs {
        return (s * 1000).clamp(200, 60_000);
    }
    (1000u64 << attempt.min(5)).min(30_000)
}

/// Parses an OpenAI-compatible chat-completions response body.
pub fn parse_openai_response(value: &serde_json::Value) -> Result<Completion> {
    let choices = value
        .get("choices")
        .and_then(|c| c.as_array())
        .ok_or_else(|| anyhow::anyhow!("response missing choices array"))?;
    if choices.is_empty() {
        bail!("response contains no choices");
    }
    let mut texts = Vec::new();
    let mut choice_output_tokens = Vec::new();
    let mut ab_logprobs = None;
    for (idx, choice) in choices.iter().enumerate() {
        let text = choice
            .pointer("/message/content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        choice_output_tokens.push(estimate_tokens(&text).max(1));
        texts.push(text);
        if idx == 0 {
            ab_logprobs = extract_ab_logprobs(choice);
        }
    }
    let usage = value
        .get("usage")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    let usage = Usage {
        input_tokens: usage
            .get("prompt_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        output_tokens: usage
            .get("completion_tokens")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
    };
    if usage.output_tokens == 0 {
        let est: u64 = choice_output_tokens.iter().sum();
        return Ok(Completion {
            choices: texts,
            choice_output_tokens,
            usage: Usage {
                output_tokens: est,
                ..usage
            },
            ab_logprobs,
        });
    }
    if texts.len() > 1 && usage.output_tokens > 0 {
        // Distribute reported completion tokens (incl. reasoning tokens,
        // which content-length estimates miss) proportionally to content
        // length so per-choice/POT accounting stays sane for reasoning models.
        let total_chars: u64 = texts.iter().map(|t| t.chars().count() as u64).sum();
        if total_chars > 0 {
            choice_output_tokens = texts
                .iter()
                .map(|t| {
                    ((usage.output_tokens as f64) * (t.chars().count() as f64)
                        / (total_chars as f64))
                        .round()
                        .max(1.0) as u64
                })
                .collect();
        }
    }
    Ok(Completion {
        choices: texts,
        choice_output_tokens,
        usage,
        ab_logprobs,
    })
}

fn extract_ab_logprobs(choice: &serde_json::Value) -> Option<(f64, f64)> {
    // choices[0].logprobs.content[0].top_logprobs = [{"token":"A","logprob":..}, ...]
    let content = choice.pointer("/logprobs/content")?.as_array()?;
    let first = content.first()?;
    let top = first.get("top_logprobs")?.as_array()?;
    let (mut la, mut lb) = (None, None);
    for entry in top {
        let tok = entry.get("token").and_then(|t| t.as_str()).unwrap_or("");
        let lp = entry.get("logprob").and_then(|v| v.as_f64())?;
        match tok.trim() {
            "A" => la = Some(lp),
            "B" => lb = Some(lp),
            _ => {}
        }
    }
    match (la, lb) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    }
}

/// Rough token estimate used only when a backend reports no usage.
pub fn estimate_tokens(text: &str) -> u64 {
    text.chars().count().div_ceil(4) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_choices_usage_and_ab_logprobs() {
        let v = serde_json::json!({
            "choices": [
                {"message": {"content": "A"}, "logprobs": {"content": [
                    {"token": "A", "top_logprobs": [{"token": "A", "logprob": -0.286}, {"token": "B", "logprob": -1.2}]}
                ]}},
                {"message": {"content": "B"}}
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 2}
        });
        let c = parse_openai_response(&v).unwrap();
        assert_eq!(c.choices, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(c.usage.input_tokens, 120);
        assert_eq!(c.usage.output_tokens, 2);
        let (la, lb) = c.ab_logprobs.unwrap();
        assert!((la - -0.286).abs() < 1e-9);
        assert!((lb - -1.2).abs() < 1e-9);
    }

    #[test]
    fn missing_usage_falls_back_to_estimate() {
        let v =
            serde_json::json!({"choices": [{"message": {"content": "hello world this is text"}}]});
        let c = parse_openai_response(&v).unwrap();
        assert!(c.usage.output_tokens > 0);
    }

    #[test]
    fn backoff_schedule() {
        assert_eq!(backoff_ms(0, None), 1000);
        assert_eq!(backoff_ms(1, None), 2000);
        assert_eq!(backoff_ms(2, None), 4000);
        assert_eq!(backoff_ms(10, None), 30_000);
        assert_eq!(backoff_ms(0, Some(7)), 7000);
        assert_eq!(backoff_ms(3, Some(0)), 200);
        assert_eq!(backoff_ms(0, Some(3600)), 60_000);
    }

    #[test]
    fn endpoint_normalization() {
        let b = OpenAiCompatBackend::new("https://api.example.com/v1/", "m", None);
        assert_eq!(b.endpoint(), "https://api.example.com/v1/chat/completions");
        let b2 = OpenAiCompatBackend::new("http://localhost:8000/v1/chat/completions", "m", None);
        assert_eq!(b2.endpoint(), "http://localhost:8000/v1/chat/completions");
    }
}
