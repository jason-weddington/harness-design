//! Buffered and SSE streaming `OpenRouter` chat-completions backend, configured entirely by callers.
use std::{collections::BTreeMap, time::Duration};

use async_trait::async_trait;
use reqwest::{Client, Response};
use serde::Serialize;
use serde_json::{Value, json};

use crate::model::{
    self, AssistantTurn, BackendError, CancelSignal, ContentBlock, Effort, Message, ModelBackend,
    StopReason, StreamDelta, TerminalKind, ToolCallRequest, TransientKind, TurnRequest, Usage,
    UserBlock,
};
use crate::ollama::ThinkLevel;

/// Default API origin, including its version prefix.
pub const OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
/// Default application attribution URL.
pub const OPENROUTER_REFERER: &str = "https://vortac.app";
/// Default application attribution title.
pub const OPENROUTER_TITLE: &str = "Vortac";

/// `OpenRouter`-backed model I/O. Credentials are supplied explicitly and redacted.
pub struct OpenRouterBackend {
    client: Client,
    model: String,
    base_url: String,
    api_key: Option<String>,
    vision: bool,
    think: Option<ThinkLevel>,
    effort: Option<Effort>,
    context_window: Option<u32>,
    referer: String,
    title: String,
}

impl std::fmt::Debug for OpenRouterBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenRouterBackend")
            .field("model", &redact(&self.model, self.api_key.as_deref()))
            .field("base_url", &redact(&self.base_url, self.api_key.as_deref()))
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .finish_non_exhaustive()
    }
}

impl OpenRouterBackend {
    /// Pin model and API origin. A trailing slash is tolerated.
    ///
    /// # Panics
    /// Only if the fixed HTTP client configuration cannot be built.
    pub fn new(model: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            client: Client::builder()
                .read_timeout(model::CHAT_READ_TIMEOUT)
                .build()
                .expect("fixed client configuration"),
            model: model.into(),
            base_url: base_url.into(),
            api_key: None,
            vision: false,
            think: None,
            effort: None,
            context_window: None,
            referer: OPENROUTER_REFERER.into(),
            title: OPENROUTER_TITLE.into(),
        }
    }
    /// Declare that the configured model supports image input.
    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }

    /// Attach the caller's bearer token.
    #[must_use]
    pub fn with_api_key(mut self, key: String) -> Self {
        self.api_key = Some(key);
        self
    }
    /// Set reasoning depth.
    #[must_use]
    pub fn with_think(mut self, think: ThinkLevel) -> Self {
        self.think = Some(think);
        self
    }
    /// Set default reasoning effort. A request's effort takes precedence.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Declare the model's context window without probing the provider.
    #[must_use]
    pub fn with_context_window(mut self, window: u32) -> Self {
        self.context_window = Some(window);
        self
    }
    /// Override both attribution headers.
    #[must_use]
    pub fn with_app_attribution(
        mut self,
        referer: impl Into<String>,
        title: impl Into<String>,
    ) -> Self {
        self.referer = referer.into();
        self.title = title.into();
        self
    }
    #[cfg(test)]
    fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.client = Client::builder()
            .read_timeout(timeout)
            .build()
            .expect("fixed client configuration");
        self
    }
    async fn request(&self, req: &TurnRequest<'_>, stream: bool) -> Result<Response, BackendError> {
        let mut body = build_request_body(&self.model, self.think, self.vision, req);
        body.stream = stream;
        if let Some(effort) = req.params.effort.or(self.effort) {
            body.reasoning = Some(json!({"effort":effort.as_str()}));
        }
        let mut request = self
            .client
            .post(format!(
                "{}/chat/completions",
                self.base_url.trim_end_matches('/')
            ))
            .header("HTTP-Referer", &self.referer)
            .header("X-Title", &self.title)
            .json(&body);
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let response = request
            .send()
            .await
            .map_err(|e| classify_transport_error(&e))?;
        if response.status().as_u16() != 200 {
            let status = response.status().as_u16();
            let retry = retry_after(&response).map(str::to_owned);
            let text = response
                .text()
                .await
                .map_err(|e| classify_transport_error(&e))?;
            return Err(classify_error(status, &text, retry.as_deref()));
        }
        Ok(response)
    }

    async fn send(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
        let response = self.request(req, false).await?;
        let retry = retry_after(&response).map(str::to_owned);
        let text = response
            .text()
            .await
            .map_err(|e| classify_transport_error(&e))?;
        let value = parse_response(&text, retry.as_deref())?;
        parse_turn(&value, &text)
    }

    async fn stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
        turn: &mut StreamTurn,
    ) -> Result<AssistantTurn, BackendError> {
        let mut response = self.request(req, true).await?;
        let retry = retry_after(&response).map(str::to_owned);
        let mut sse = SseFrame::default();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|e| classify_transport_error(&e))?
        {
            for line in chunk.split_inclusive(|byte| *byte == b'\n') {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    return Err(turn.cancelled());
                }
                if let Some(data) = sse.push(line)? {
                    if data == "[DONE]" {
                        return std::mem::take(turn).finish();
                    }
                    let event = parse_response(&data, retry.as_deref())?;
                    turn.push(&event, &data, on_delta, cancel)?;
                }
            }
        }
        Err(protocol("stream ended before [DONE]", ""))
    }
}

#[async_trait]
impl ModelBackend for OpenRouterBackend {
    fn accepts_images(&self) -> bool {
        self.vision
    }
    async fn turn(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
        self.send(req)
            .await
            .map_err(|error| redact_error(error, self.api_key.as_deref()))
    }
    async fn turn_stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<AssistantTurn, BackendError> {
        let mut turn = StreamTurn::default();
        let result = if let Some(cancel) = cancel {
            tokio::select! {
                biased;
                () = cancel.cancelled() => Err(turn.cancelled()),
                result = self.stream(req, on_delta, Some(cancel), &mut turn) => result,
            }
        } else {
            self.stream(req, on_delta, None, &mut turn).await
        };
        result.map_err(|error| redact_error(error, self.api_key.as_deref()))
    }

    fn context_limit(&self) -> Option<u32> {
        self.context_window
    }
}

#[derive(Serialize)]
struct RequestBody<'a> {
    model: &'a str,
    messages: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<Value>>,
    stream: bool,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<Value>,
    usage: Value,
}

/// Max -> xhigh is a judgement call: `OpenRouter` documents max, xhigh, high,
/// medium, low, minimal, and none; our shared `ThinkLevel` has six levels.
fn reasoning(think: ThinkLevel) -> Value {
    match think {
        ThinkLevel::Off => json!({"effort":"none"}),
        ThinkLevel::On => json!({"enabled":true}),
        ThinkLevel::Low => json!({"effort":"low"}),
        ThinkLevel::Medium => json!({"effort":"medium"}),
        ThinkLevel::High => json!({"effort":"high"}),
        ThinkLevel::Max => json!({"effort":"xhigh"}),
    }
}

fn build_request_body<'a>(
    model: &'a str,
    think: Option<ThinkLevel>,
    vision: bool,
    req: &TurnRequest<'_>,
) -> RequestBody<'a> {
    let mut messages = Vec::new();
    if let Some(system) = req.system.filter(|s| !s.is_empty()) {
        messages.push(json!({"role":"system","content":system}));
    }
    for message in req.messages {
        match message {
            Message::User { content } => {
                let mut texts = Vec::new();
                let mut attachments = Vec::new();
                for block in content {
                    match block {
                        UserBlock::Text(text) => texts.push(text.as_str()),
                        UserBlock::ToolResult {
                            call_id,
                            content,
                            is_error,
                            images,
                            documents,
                        } => {
                            let mut text = if *is_error {
                                format!("ERROR: {content}")
                            } else {
                                content.clone()
                            };
                            text.push_str(&crate::model::image_delivery_note(images, vision));
                            text.push_str(&crate::model::document_delivery_note(documents));
                            messages
                                .push(json!({"role":"tool","tool_call_id":call_id,"content":text}));
                            if vision && !images.is_empty() {
                                attachments.push(json!({"type":"text","text":format!("Image(s) returned by tool call {call_id}:")}));
                                attachments.extend(images.iter().map(|image| json!({"type":"image_url","image_url":{"url":format!("data:{};base64,{}",image.media_type,image.data)}})));
                            }
                        }
                    }
                }
                if !attachments.is_empty() {
                    messages.push(json!({"role":"user","content":attachments}));
                }
                let text = texts.join("\n\n");
                if !text.is_empty() {
                    messages.push(json!({"role":"user","content":text}));
                }
            }
            Message::Assistant { content } => {
                let mut texts = Vec::new();
                let mut calls = Vec::new();
                let mut details = Vec::new();
                for block in content {
                    match block {
                        ContentBlock::Text(text) => texts.push(text.as_str()),
                        ContentBlock::ToolCall(call) => calls.push(json!({"id":call.id,"type":"function","function":{"name":call.name,"arguments":call.input.to_string()}})),
                        ContentBlock::Reasoning { opaque, .. } => {
                            if let Some(items) = opaque.as_deref().and_then(|s| serde_json::from_str::<Vec<Value>>(s).ok()) { details.extend(items); }
                        }
                    }
                }
                let mut message = json!({"role":"assistant","content":texts.join("\n\n")});
                if !calls.is_empty() {
                    message["tool_calls"] = calls.into();
                }
                if !details.is_empty() {
                    message["reasoning_details"] = details.into();
                }
                messages.push(message);
            }
        }
    }
    let tools = (!req.tools.is_empty()).then(|| {
        req.tools
            .iter()
            .map(|tool| {
                let mut function = serde_json::Map::new();
                for (from, to) in [
                    ("name", "name"),
                    ("description", "description"),
                    ("input_schema", "parameters"),
                ] {
                    if let Some(value) = tool.get(from) {
                        function.insert(to.into(), value.clone());
                    }
                }
                json!({"type":"function","function":function})
            })
            .collect()
    });
    RequestBody {
        model,
        messages,
        tools,
        stream: false,
        max_tokens: req.params.max_tokens,
        temperature: req
            .params
            .temperature
            .and_then(|t| t.to_string().parse().ok()),
        reasoning: think.map(reasoning),
        usage: json!({"include":true}),
    }
}

fn retry_after(response: &Response) -> Option<&str> {
    response
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
}

fn parse_response(raw: &str, retry: Option<&str>) -> Result<Value, BackendError> {
    let value: Value = serde_json::from_str(raw).map_err(|_| protocol("invalid JSON", raw))?;
    if let Some(error) = value.get("error") {
        if !error.is_object() {
            return Err(BackendError::Terminal {
                kind: TerminalKind::Other,
                message: error.to_string(),
            });
        }
        let code = &error["code"];
        let status = code
            .as_u64()
            .and_then(|n| u16::try_from(n).ok())
            .or_else(|| match code.as_str() {
                Some("context_length_exceeded") => Some(400),
                other => other.and_then(|s| s.parse().ok()),
            })
            .unwrap_or(0);
        return Err(classify_error(status, raw, retry));
    }
    Ok(value)
}

/// HTTP chunks may split anywhere, including inside CRLF or a UTF-8 codepoint.
#[derive(Default)]
struct SseFrame {
    line: Vec<u8>,
    data: Vec<u8>,
}

impl SseFrame {
    fn push(&mut self, part: &[u8]) -> Result<Option<String>, BackendError> {
        self.line.extend_from_slice(part);
        if let Some(line) = self.line.strip_suffix(b"\n") {
            let line = line.strip_suffix(b"\r").unwrap_or(line);
            if line.is_empty() && !self.data.is_empty() {
                self.line.clear();
                self.data.pop(); // SSE joins data lines with LF and removes the last LF.
                let data = String::from_utf8(std::mem::take(&mut self.data)).map_err(|e| {
                    protocol(
                        "invalid SSE encoding",
                        &String::from_utf8_lossy(e.as_bytes()),
                    )
                })?;
                return Ok(Some(data));
            }
            if let Some(data) = line
                .strip_prefix(b"data:")
                .or_else(|| (line == b"data").then_some(&[][..]))
            {
                self.data
                    .extend_from_slice(data.strip_prefix(b" ").unwrap_or(data));
                self.data.push(b'\n');
            }
            self.line.clear();
        }
        Ok(None)
    }
}

#[derive(Default)]
struct StreamTurn {
    text: String,
    reasoning: String,
    emitted_reasoning: String,
    details: Vec<Value>,
    calls: BTreeMap<u64, StreamCall>,
    finish_reason: Value,
    usage: Value,
}

#[derive(Default)]
struct StreamCall {
    id: String,
    name: String,
    arguments: String,
}

impl StreamTurn {
    fn push(
        &mut self,
        event: &Value,
        raw: &str,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<(), BackendError> {
        let choice = &event["choices"][0];
        let delta = &choice["delta"];
        let mut detail_text = String::new();
        if let Some(details) = delta["reasoning_details"].as_array() {
            detail_text = reasoning_text(details);
            self.details.extend(details.iter().cloned());
        }
        let reasoning = delta["reasoning"].as_str().unwrap_or_default();
        self.reasoning.push_str(reasoning);
        let fragment = if detail_text.is_empty() {
            reasoning
        } else {
            &detail_text
        };
        if !fragment.is_empty() {
            self.emitted_reasoning.push_str(fragment);
            on_delta(StreamDelta::Reasoning(fragment.into()));
        }
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(self.cancelled());
        }
        match &delta["content"] {
            Value::Null => {}
            Value::String(text) => {
                if !text.is_empty() {
                    self.text.push_str(text);
                    on_delta(StreamDelta::Text(text.clone()));
                }
            }
            _ => return Err(protocol("invalid response content", raw)),
        }
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(self.cancelled());
        }
        match &delta["tool_calls"] {
            Value::Array(calls) => {
                for call in calls {
                    let index = call["index"]
                        .as_u64()
                        .ok_or_else(|| protocol("missing tool call index", raw))?;
                    let entry = self.calls.entry(index).or_default();
                    entry.id.push_str(call["id"].as_str().unwrap_or_default());
                    entry
                        .name
                        .push_str(call["function"]["name"].as_str().unwrap_or_default());
                    entry
                        .arguments
                        .push_str(call["function"]["arguments"].as_str().unwrap_or_default());
                }
            }
            Value::Null => {}
            _ => return Err(protocol("invalid tool calls", raw)),
        }
        if !choice["finish_reason"].is_null() {
            self.finish_reason = choice["finish_reason"].clone();
        }
        if !event["usage"].is_null() {
            self.usage = event["usage"].clone();
        }
        Ok(())
    }

    fn finish(self) -> Result<AssistantTurn, BackendError> {
        let calls = self
            .calls
            .into_values()
            .map(|call| {
                let mut value = json!({"function":{"arguments":call.arguments}});
                if !call.id.is_empty() {
                    value["id"] = call.id.into();
                }
                if !call.name.is_empty() {
                    value["function"]["name"] = call.name.into();
                }
                value
            })
            .collect::<Vec<_>>();
        let value = json!({
            "choices": [{
                "finish_reason": self.finish_reason,
                "message": {
                    "content": self.text,
                    "reasoning": self.reasoning,
                    "reasoning_details": self.details,
                    "tool_calls": calls,
                }
            }],
            "usage": self.usage,
        });
        parse_turn(&value, &value.to_string())
    }

    fn cancelled(&self) -> BackendError {
        let mut content = Vec::new();
        if !self.emitted_reasoning.is_empty() {
            content.push(ContentBlock::Reasoning {
                text: self.emitted_reasoning.clone(),
                opaque: None,
            });
        }
        if !self.text.is_empty() {
            content.push(ContentBlock::Text(self.text.clone()));
        }
        BackendError::Cancelled {
            partial: (!content.is_empty()).then(|| {
                Box::new(AssistantTurn {
                    content,
                    stop_reason: StopReason::Other(String::new()),
                    usage: map_usage(&Value::Null),
                    cache_miss_reason: None,
                    cache_diagnostics: None,
                    cost_usd: None,
                })
            }),
        }
    }
}

fn reasoning_text(details: &[Value]) -> String {
    details
        .iter()
        .filter_map(|item| match item["type"].as_str() {
            Some("reasoning.text") => item["text"].as_str(),
            Some("reasoning.summary") => item["summary"].as_str(),
            _ => None,
        })
        .collect()
}

fn protocol(message: &str, raw: &str) -> BackendError {
    BackendError::Protocol {
        message: message.into(),
        raw: Some(raw.into()),
    }
}
fn parse_turn(value: &Value, raw: &str) -> Result<AssistantTurn, BackendError> {
    let choice = &value["choices"][0];
    let message = choice
        .get("message")
        .filter(|m| m.is_object())
        .ok_or_else(|| protocol("missing response message", raw))?;
    let mut content = Vec::new();
    if let Some(details) = message["reasoning_details"]
        .as_array()
        .filter(|a| !a.is_empty())
    {
        let text = reasoning_text(details);
        content.push(ContentBlock::Reasoning {
            text,
            opaque: Some(Value::Array(details.clone()).to_string()),
        });
    } else if let Some(text) = message["reasoning"].as_str().filter(|s| !s.is_empty()) {
        content.push(ContentBlock::Reasoning {
            text: text.into(),
            opaque: None,
        });
    }
    match &message["content"] {
        Value::Null => {}
        Value::String(text) => {
            if !text.is_empty() {
                content.push(ContentBlock::Text(text.clone()));
            }
        }
        _ => return Err(protocol("invalid response content", raw)),
    }
    let calls = match &message["tool_calls"] {
        Value::Null => &[][..],
        Value::Array(a) => a.as_slice(),
        _ => return Err(protocol("invalid tool calls", raw)),
    };
    for call in calls {
        let id = call["id"].as_str();
        let name = call["function"]["name"].as_str();
        let args = call["function"]["arguments"].as_str();
        let (Some(id), Some(name), Some(args)) = (id, name, args) else {
            return Err(protocol("invalid tool call", raw));
        };
        let input =
            serde_json::from_str(args).map_err(|_| protocol("invalid tool arguments", args))?;
        content.push(ContentBlock::ToolCall(ToolCallRequest {
            id: id.into(),
            name: name.into(),
            input,
        }));
    }
    let stop_reason = if calls.is_empty() {
        match choice["finish_reason"].as_str().unwrap_or("") {
            "stop" => StopReason::EndTurn,
            "tool_calls" => StopReason::ToolUse,
            "length" => StopReason::MaxTokens,
            other => StopReason::Other(other.into()),
        }
    } else {
        StopReason::ToolUse
    };
    Ok(AssistantTurn {
        content,
        stop_reason,
        usage: map_usage(&value["usage"]),
        cache_miss_reason: None,
        cache_diagnostics: None,
        cost_usd: value["usage"]["cost"].as_f64(),
    })
}
fn tokens(v: &Value) -> Option<u32> {
    v.as_u64().map(|n| u32::try_from(n).unwrap_or(u32::MAX))
}
/// Prompt tokens include cache reads AND writes: `OpenRouter`'s example reports
/// `prompt_tokens=194`, `cache_write_tokens=100`, `total_tokens=196`. Subtract both.
fn map_usage(v: &Value) -> Usage {
    let read = tokens(&v["prompt_tokens_details"]["cached_tokens"]);
    let write = tokens(&v["prompt_tokens_details"]["cache_write_tokens"]);
    Usage {
        input_tokens: tokens(&v["prompt_tokens"])
            .unwrap_or(0)
            .saturating_sub(read.unwrap_or(0))
            .saturating_sub(write.unwrap_or(0)),
        output_tokens: tokens(&v["completion_tokens"]).unwrap_or(0),
        cache_read_tokens: read,
        cache_write_tokens: write,
        reasoning_tokens: tokens(&v["completion_tokens_details"]["reasoning_tokens"]),
    }
}
fn classify_error(status: u16, body: &str, retry_after: Option<&str>) -> BackendError {
    let parsed = serde_json::from_str::<Value>(body).unwrap_or(Value::Null);
    let message = parsed["error"]["message"].as_str().unwrap_or(body);
    let lower = message.to_lowercase();
    let terminal = |kind, message: String| BackendError::Terminal { kind, message };
    let transient = |kind, retry_after| BackendError::Transient { kind, retry_after };
    match status {
        401 | 403 => terminal(TerminalKind::Auth, message.into()),
        402 => terminal(
            TerminalKind::UsageLimit,
            format!("OpenRouter credits exhausted: {message}"),
        ),
        429 => transient(
            TransientKind::RateLimit,
            retry_after
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(Duration::from_secs),
        ),
        408 | 500..=599 => transient(TransientKind::ServerError, None),
        404 => terminal(TerminalKind::UnknownModel, message.into()),
        400 => {
            if [
                "context length",
                "context_length",
                "maximum context",
                "too many tokens",
                "prompt is too long",
            ]
            .iter()
            .any(|s| lower.contains(s))
                || parsed["error"]["code"] == "context_length_exceeded"
            {
                BackendError::ContextLengthExceeded
            } else if lower.contains("tool") && lower.contains("support") {
                terminal(TerminalKind::SchemaRejected, message.into())
            } else {
                terminal(TerminalKind::BadRequest, message.into())
            }
        }
        _ => terminal(TerminalKind::Other, message.into()),
    }
}
fn classify_transport_error(error: &reqwest::Error) -> BackendError {
    BackendError::Transient {
        kind: if error.is_timeout() {
            TransientKind::Timeout
        } else {
            TransientKind::Network
        },
        retry_after: None,
    }
}
fn redact(text: &str, key: Option<&str>) -> String {
    match key.filter(|k| !k.is_empty()) {
        Some(key) => text.replace(key, "<redacted>"),
        None => text.into(),
    }
}
fn redact_error(error: BackendError, key: Option<&str>) -> BackendError {
    match error {
        BackendError::Terminal { kind, message } => BackendError::Terminal {
            kind,
            message: redact(&message, key),
        },
        BackendError::Protocol { message, raw } => BackendError::Protocol {
            message: redact(&message, key),
            raw: raw.map(|s| redact(&s, key)),
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SamplingParams;
    use std::sync::Arc;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{header, method, path},
    };

    fn params() -> SamplingParams {
        SamplingParams {
            max_tokens: 123,
            temperature: Some(0.7),
            stop_sequences: vec!["ignored".into()],
            effort: None,
        }
    }
    fn response() -> Value {
        json!({"choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]})
    }
    async fn call(
        backend: &OpenRouterBackend,
        messages: &[Message],
        tools: &[Value],
    ) -> Result<AssistantTurn, BackendError> {
        backend
            .turn(&TurnRequest {
                system: Some("system"),
                messages,
                tools,
                params: &params(),
            })
            .await
    }
    async fn mock(server: &MockServer, body: Value) {
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn plain_golden_headers_and_defaults() {
        let server = MockServer::start().await;
        Mock::given(path("/api/v1/chat/completions"))
            .and(header("Authorization", "Bearer secret"))
            .and(header("Content-Type", "application/json"))
            .and(header("HTTP-Referer", OPENROUTER_REFERER))
            .and(header("X-Title", OPENROUTER_TITLE))
            .respond_with(ResponseTemplate::new(200).set_body_json(response()))
            .expect(1)
            .mount(&server)
            .await;
        let backend = OpenRouterBackend::new(
            "anthropic/claude-sonnet-4.5",
            format!("{}/api/v1/", server.uri()),
        )
        .with_api_key("secret".into());
        assert_eq!(
            call(
                &backend,
                &[Message::User {
                    content: vec![UserBlock::Text("hi".into())]
                }],
                &[]
            )
            .await
            .unwrap()
            .text(),
            "hello"
        );
        let requests = server.received_requests().await.unwrap();
        let value: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(
            value,
            json!({"model":"anthropic/claude-sonnet-4.5","messages":[{"role":"system","content":"system"},{"role":"user","content":"hi"}],"stream":false,"max_tokens":123,"temperature":0.7,"usage":{"include":true}})
        );
        let raw = String::from_utf8(requests[0].body.clone()).unwrap();
        let offsets: Vec<_> = [
            "model",
            "messages",
            "stream",
            "max_tokens",
            "temperature",
            "usage",
        ]
        .map(|k| raw.find(&format!("\"{k}\"")).unwrap())
        .into();
        assert!(offsets.windows(2).all(|w| w[0] < w[1]));
        let backend: Arc<dyn ModelBackend> = Arc::new(backend);
        assert_eq!(backend.context_limit(), None);
        assert_eq!(
            backend.output_cap(None).max_tokens,
            model::DEFAULT_MAX_TOKENS
        );
        let backend: Arc<dyn ModelBackend> =
            Arc::new(OpenRouterBackend::new("m", "url").with_context_window(8192));
        assert_eq!(backend.context_limit(), Some(8192));
    }

    #[tokio::test]
    async fn tool_golden_reasoning_round_trip_and_order() {
        let server = MockServer::start().await;
        let details = json!([{"type":"reasoning.text","text":"a","index":0},{"type":"reasoning.summary","summary":"b","id":"s"},{"type":"reasoning.encrypted","data":"cipher","format":"f","signature":"sig","index":2}]);
        let mut body = response();
        body["choices"][0]["message"] = json!({"content":null,"reasoning_details":details,"tool_calls":[{"id":"id:1","function":{"name":"f","arguments":"{\"x\":1}"}}]});
        mock(&server, body).await;
        let backend = OpenRouterBackend::new("qwen/qwen3-coder:exacto", server.uri())
            .with_think(ThinkLevel::High)
            .with_app_attribution("https://example.com", "test");
        let first = call(&backend, &[], &[]).await.unwrap();
        assert_eq!(first.stop_reason, StopReason::ToolUse);
        assert!(matches!(&first.content[0],ContentBlock::Reasoning{text,..} if text=="ab"));
        let tools = [json!({"name":"f","description":"desc","input_schema":{"type":"object"}})];
        let messages = [
            Message::from(first),
            Message::User {
                content: vec![
                    UserBlock::Text("one".into()),
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "id:1".into(),
                        content: "ok".into(),
                        is_error: false,
                        images: Vec::new(),
                    },
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "id:2".into(),
                        content: "bad".into(),
                        is_error: true,
                        images: Vec::new(),
                    },
                    UserBlock::Text("two".into()),
                ],
            },
        ];
        call(&backend, &messages, &tools).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        assert!(!requests[1].headers.contains_key("authorization"));
        assert_eq!(requests[1].headers["http-referer"], "https://example.com");
        assert_eq!(requests[1].headers["x-title"], "test");
        let value: Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert_eq!(
            value,
            json!({"model":"qwen/qwen3-coder:exacto","messages":[{"role":"system","content":"system"},{"role":"assistant","content":"","reasoning_details":details,"tool_calls":[{"id":"id:1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]},{"role":"tool","tool_call_id":"id:1","content":"ok"},{"role":"tool","tool_call_id":"id:2","content":"ERROR: bad"},{"role":"user","content":"one\n\ntwo"}],"tools":[{"type":"function","function":{"name":"f","description":"desc","parameters":{"type":"object"}}}],"stream":false,"max_tokens":123,"temperature":0.7,"reasoning":{"effort":"high"},"usage":{"include":true}})
        );
        let raw = String::from_utf8(requests[1].body.clone()).unwrap();
        let offsets = [
            "model",
            "messages",
            "tools",
            "stream",
            "max_tokens",
            "temperature",
            "reasoning",
            "usage",
        ]
        .map(|k| raw.find(&format!("\"{k}\"")).unwrap());
        assert!(offsets.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn reasoning_levels_and_request_edges() {
        for (level, want) in [
            (None, Value::Null),
            (Some(ThinkLevel::Off), json!({"effort":"none"})),
            (Some(ThinkLevel::On), json!({"enabled":true})),
            (Some(ThinkLevel::Low), json!({"effort":"low"})),
            (Some(ThinkLevel::Medium), json!({"effort":"medium"})),
            (Some(ThinkLevel::High), json!({"effort":"high"})),
            (Some(ThinkLevel::Max), json!({"effort":"xhigh"})),
        ] {
            let messages = [
                Message::Assistant {
                    content: vec![
                        ContentBlock::Text("a".into()),
                        ContentBlock::Text("b".into()),
                        ContentBlock::Reasoning {
                            text: "hidden".into(),
                            opaque: None,
                        },
                        ContentBlock::Reasoning {
                            text: String::new(),
                            opaque: Some("bad".into()),
                        },
                        ContentBlock::Reasoning {
                            text: String::new(),
                            opaque: Some("{}".into()),
                        },
                        ContentBlock::Reasoning {
                            text: String::new(),
                            opaque: Some("[1]".into()),
                        },
                        ContentBlock::Reasoning {
                            text: String::new(),
                            opaque: Some("[2,3]".into()),
                        },
                    ],
                },
                Message::User {
                    content: vec![UserBlock::Text(String::new())],
                },
            ];
            let p = SamplingParams {
                temperature: None,
                ..params()
            };
            let req = TurnRequest {
                system: Some(""),
                messages: &messages,
                tools: &[json!({})],
                params: &p,
            };
            let value = serde_json::to_value(build_request_body("m", level, false, &req)).unwrap();
            assert_eq!(value["reasoning"], want);
            if level.is_none() {
                assert!(value.get("reasoning").is_none());
            }
            assert!(value.get("temperature").is_none());
            assert_eq!(
                value["messages"],
                json!([{"role":"assistant","content":"a\n\nb","reasoning_details":[1,2,3]}])
            );
            assert_eq!(value["tools"], json!([{"type":"function","function":{}}]));
        }
        let messages = [Message::Assistant {
            content: vec![ContentBlock::Reasoning {
                text: "ignored".into(),
                opaque: None,
            }],
        }];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &[],
            params: &p,
        };
        assert_eq!(
            serde_json::to_value(build_request_body("m", None, false, &req)).unwrap()["messages"],
            json!([{"role":"assistant","content":""}])
        );
    }

    #[test]
    fn usage_and_cost() {
        let usage = map_usage(
            &json!({"prompt_tokens":194,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":20,"cache_write_tokens":100},"completion_tokens_details":{"reasoning_tokens":1}}),
        );
        assert_eq!(
            usage,
            Usage {
                input_tokens: 74,
                output_tokens: 2,
                cache_read_tokens: Some(20),
                cache_write_tokens: Some(100),
                reasoning_tokens: Some(1)
            }
        );
        assert_eq!(usage.billed_tokens(), 196);
        assert_eq!(map_usage(&json!({"prompt_tokens":1,"prompt_tokens_details":{"cached_tokens":2,"cache_write_tokens":3}})).input_tokens,0);
        assert_eq!(
            map_usage(&json!({"prompt_tokens_details":{"cached_tokens":0}})).cache_read_tokens,
            Some(0)
        );
        assert_eq!(
            map_usage(&Value::Null),
            Usage {
                input_tokens: 0,
                output_tokens: 0,
                cache_read_tokens: None,
                cache_write_tokens: None,
                reasoning_tokens: None
            }
        );
        assert_eq!(
            map_usage(
                &json!({"prompt_tokens":4_294_967_296_u64,"completion_tokens":4_294_967_296_u64})
            )
            .input_tokens,
            u32::MAX
        );
        for (cost, want) in [
            (json!(0.00042), Some(0.00042)),
            (Value::Null, None),
            (json!("0.5"), None),
        ] {
            let mut body = response();
            body["usage"] = json!({"cost":cost});
            assert_eq!(parse_turn(&body, "raw").unwrap().cost_usd, want);
        }
        assert_eq!(parse_turn(&response(), "raw").unwrap().cost_usd, None);
    }

    #[test]
    fn response_shapes_and_protocol_errors() {
        for (finish, want) in [
            (json!("stop"), StopReason::EndTurn),
            (json!("tool_calls"), StopReason::ToolUse),
            (json!("length"), StopReason::MaxTokens),
            (json!("filter"), StopReason::Other("filter".into())),
            (Value::Null, StopReason::Other(String::new())),
        ] {
            let body = json!({"choices":[{"message":{"content":"","reasoning_details":[],"reasoning":"plain","tool_calls":null},"finish_reason":finish}]});
            let turn = parse_turn(&body, "raw").unwrap();
            assert_eq!(turn.stop_reason, want);
            assert_eq!(
                turn.content,
                vec![ContentBlock::Reasoning {
                    text: "plain".into(),
                    opaque: None
                }]
            );
        }
        for message in [
            json!({"content":null}),
            json!({"content":"","reasoning_details":{},"reasoning":""}),
        ] {
            assert!(
                parse_turn(&json!({"choices":[{"message":message}]}), "raw")
                    .unwrap()
                    .content
                    .is_empty()
            );
        }
        for body in [
            json!({"choices":[]}),
            json!({"choices":[{}]}),
            json!({"choices":[{"message":false}]}),
            json!({"choices":[{"message":{"content":42}}]}),
            json!({"choices":[{"message":{"tool_calls":false}}]}),
        ] {
            assert!(
                matches!(parse_turn(&body,"FULL"),Err(BackendError::Protocol{raw:Some(s),..}) if s=="FULL")
            );
        }
        for call in [
            json!({"function":{"name":"f","arguments":"{}"}}),
            json!({"id":"i","function":{"arguments":"{}"}}),
            json!({"id":"i","function":{"name":"f"}}),
        ] {
            assert!(
                matches!(parse_turn(&json!({"choices":[{"message":{"tool_calls":[call]}}]}),"FULL"),Err(BackendError::Protocol{raw:Some(s),..}) if s=="FULL")
            );
        }
        for args in ["", "bad"] {
            assert!(
                matches!(parse_turn(&json!({"choices":[{"message":{"tool_calls":[{"id":"i","function":{"name":"f","arguments":args}}]},"finish_reason":"length"}]}),"FULL"),Err(BackendError::Protocol{raw:Some(s),..}) if s==args)
            );
        }
    }

    #[test]
    fn error_classification() {
        for (status, kind) in [
            (401, TerminalKind::Auth),
            (403, TerminalKind::Auth),
            (402, TerminalKind::UsageLimit),
            (404, TerminalKind::UnknownModel),
            (400, TerminalKind::BadRequest),
            (413, TerminalKind::Other),
            (418, TerminalKind::Other),
        ] {
            assert!(
                matches!(classify_error(status,"provider",None),BackendError::Terminal{kind:k,message} if k==kind && message.contains("provider"))
            );
        }
        for status in [408, 500, 502, 503, 529, 599] {
            assert!(matches!(
                classify_error(status, "", Some("3")),
                BackendError::Transient {
                    kind: TransientKind::ServerError,
                    retry_after: None
                }
            ));
        }
        for (header, want) in [
            (Some(" 12 "), Some(Duration::from_secs(12))),
            (Some("0"), Some(Duration::ZERO)),
            (Some("-1"), None),
            (Some("1.5"), None),
            (Some(""), None),
            (Some("Wed, 21 Oct 2015 07:28:00 GMT"), None),
            (None, None),
        ] {
            assert!(
                matches!(classify_error(429,"",header),BackendError::Transient{kind:TransientKind::RateLimit,retry_after} if retry_after==want)
            );
        }
        for phrase in [
            "CONTEXT LENGTH",
            "context_length",
            "maximum context",
            "too many tokens",
            "prompt is too long",
            "context length exceeded: tools not supported",
        ] {
            assert!(matches!(
                classify_error(400, &json!({"error":{"message":phrase}}).to_string(), None),
                BackendError::ContextLengthExceeded
            ));
        }
        assert!(matches!(
            classify_error(400, r#"{"error":{"code":"context_length_exceeded"}}"#, None),
            BackendError::ContextLengthExceeded
        ));
        assert!(matches!(
            classify_error(400, "invalid tool definition", None),
            BackendError::Terminal {
                kind: TerminalKind::BadRequest,
                ..
            }
        ));
        assert!(matches!(
            classify_error(400, "Tools not SUPPORTED", None),
            BackendError::Terminal {
                kind: TerminalKind::SchemaRejected,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn embedded_errors_and_redaction() {
        let key = "sk-or-SECRET123";
        for (status, body) in [
            (
                401,
                json!({"error":{"message":format!("Bearer {key}")}}).to_string(),
            ),
            (402, key.into()),
            (400, key.into()),
            (500, key.into()),
            (200, json!({"error":{"code":402,"message":key}}).to_string()),
            (200, format!("invalid {key}")),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(ResponseTemplate::new(status).set_body_string(body))
                .mount(&server)
                .await;
            let backend = OpenRouterBackend::new("m", server.uri()).with_api_key(key.into());
            for debug in [format!("{backend:?}"), format!("{backend:#?}")] {
                assert!(!debug.contains("SECRET123"));
                assert!(debug.contains("<redacted>"));
            }
            let err = call(&backend, &[], &[]).await.unwrap_err();
            assert!(!format!("{err}{err:?}").contains("SECRET123"));
            // Transient errors intentionally carry no provider text in the shared model.
            if status != 500 {
                assert!(format!("{err:?}").contains("<redacted>"));
            }
        }
        for (code, kind) in [
            (json!(429), "rate"),
            (json!(402), "credits"),
            (json!("403"), "auth"),
            (Value::Null, "other"),
            (json!(1.5), "other"),
            (json!(65536), "other"),
            (json!("bad"), "other"),
            (json!("context_length_exceeded"), "context"),
        ] {
            let server = MockServer::start().await;
            mock(&server, json!({"error":{"code":code,"message":"provider"}})).await;
            let err = call(&OpenRouterBackend::new("m", server.uri()), &[], &[])
                .await
                .unwrap_err();
            match kind {
                "rate" => assert!(matches!(
                    err,
                    BackendError::Transient {
                        kind: TransientKind::RateLimit,
                        ..
                    }
                )),
                "credits" => assert!(matches!(
                    err,
                    BackendError::Terminal {
                        kind: TerminalKind::UsageLimit,
                        ..
                    }
                )),
                "auth" => assert!(matches!(
                    err,
                    BackendError::Terminal {
                        kind: TerminalKind::Auth,
                        ..
                    }
                )),
                "context" => assert!(matches!(err, BackendError::ContextLengthExceeded)),
                _ => assert!(matches!(
                    err,
                    BackendError::Terminal {
                        kind: TerminalKind::Other,
                        ..
                    }
                )),
            }
        }
        let server = MockServer::start().await;
        mock(&server, json!({"error":[1]})).await;
        assert!(
            matches!(call(&OpenRouterBackend::new("m",server.uri()),&[],&[]).await,Err(BackendError::Terminal{message,..}) if message=="[1]")
        );
        assert_eq!(redact("text", None), "text");
        assert_eq!(redact("text", Some("")), "text");
        assert!(format!("{:?}", OpenRouterBackend::new("m", "url")).contains("None"));
    }

    #[tokio::test]
    async fn transport_failures() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_millis(100)))
            .mount(&server)
            .await;
        assert!(matches!(
            call(
                &OpenRouterBackend::new("m", server.uri())
                    .with_read_timeout(Duration::from_millis(5)),
                &[],
                &[]
            )
            .await,
            Err(BackendError::Transient {
                kind: TransientKind::Timeout,
                ..
            })
        ));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        assert!(matches!(
            call(
                &OpenRouterBackend::new("m", format!("http://{addr}")),
                &[],
                &[]
            )
            .await,
            Err(BackendError::Transient {
                kind: TransientKind::Network,
                ..
            })
        ));
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    #[test]
    fn image_less_full_request_keeps_legacy_bytes() {
        let messages = vec![Message::User {
            content: vec![UserBlock::ToolResult {
                documents: Vec::new(),
                call_id: "c".into(),
                content: "text".into(),
                is_error: false,
                images: vec![],
            }],
        }];
        let params = crate::model::SamplingParams {
            max_tokens: 123,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = crate::model::TurnRequest {
            system: None,
            messages: &messages,
            tools: &[],
            params: &params,
        };
        assert_eq!(
            serde_json::to_string(&build_request_body("m", None, false, &req)).unwrap(),
            r#"{"model":"m","messages":[{"content":"text","role":"tool","tool_call_id":"c"}],"stream":false,"max_tokens":123,"usage":{"include":true}}"#
        );
    }

    fn history() -> Vec<Message> {
        vec![
            Message::Assistant {
                content: vec![
                    ContentBlock::ToolCall(crate::model::ToolCallRequest {
                        id: "a".into(),
                        name: "first".into(),
                        input: serde_json::json!({}),
                    }),
                    ContentBlock::ToolCall(crate::model::ToolCallRequest {
                        id: "b".into(),
                        name: "second".into(),
                        input: serde_json::json!({}),
                    }),
                    ContentBlock::ToolCall(crate::model::ToolCallRequest {
                        id: "c".into(),
                        name: "third".into(),
                        input: serde_json::json!({}),
                    }),
                ],
            },
            Message::User {
                content: vec![
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "a".into(),
                        content: "a text".into(),
                        is_error: false,
                        images: vec![
                            crate::model::ToolImage {
                                media_type: "image/png".into(),
                                data: "cGF5bG9hZA==".into(),
                            },
                            crate::model::ToolImage {
                                media_type: "image/jpeg".into(),
                                data: "eA==".into(),
                            },
                        ],
                    },
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "b".into(),
                        content: "b text".into(),
                        is_error: false,
                        images: vec![],
                    },
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "c".into(),
                        content: "c text".into(),
                        is_error: false,
                        images: vec![crate::model::ToolImage {
                            media_type: "image/gif".into(),
                            data: "eQ==".into(),
                        }],
                    },
                    UserBlock::Text("question".into()),
                ],
            },
        ]
    }
    #[test]
    fn image_delivery_and_degradation_preserve_tool_message_order() {
        let messages = history();
        let params = crate::model::SamplingParams {
            max_tokens: 123,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = crate::model::TurnRequest {
            system: None,
            messages: &messages,
            tools: &[],
            params: &params,
        };
        for vision in [false, true] {
            let body = build_request_body("m", None, vision, &req);
            let raw = serde_json::to_string(&body).unwrap();
            let value = serde_json::to_value(&body).unwrap();
            let wire = value["messages"].as_array().unwrap();
            assert_eq!(wire[1]["role"], "tool");
            assert_eq!(wire[2]["role"], "tool");
            assert_eq!(wire[3]["role"], "tool");
            assert_eq!(wire.last().unwrap()["content"], "question");
            if vision {
                assert!(
                    wire[1]["content"]
                        .as_str()
                        .unwrap()
                        .ends_with("\n[2 image(s) returned; attached in the next user message]")
                );

                assert_eq!(wire.len(), 6);
                assert_eq!(
                    wire[4],
                    serde_json::json!({"role":"user","content":[
                        {"type":"text","text":"Image(s) returned by tool call a:"},
                        {"type":"image_url","image_url":{"url":"data:image/png;base64,cGF5bG9hZA=="}},
                        {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,eA=="}},
                        {"type":"text","text":"Image(s) returned by tool call c:"},
                        {"type":"image_url","image_url":{"url":"data:image/gif;base64,eQ=="}}
                    ]})
                );
            } else {
                assert_eq!(wire.len(), 5);
                assert!(wire[1]["content"].as_str().unwrap().ends_with("\n[2 image(s) omitted: the configured model is not marked vision-capable; media_type(s): image/png,image/jpeg]"));
                assert!(!raw.contains("cGF5bG9hZA=="));
                assert!(!raw.contains("data:"));
                assert!(!raw.contains("image_url"));
                assert!(!raw.contains("\"images\""));
            }
        }
        let backend = OpenRouterBackend::new("m", "http://localhost");
        assert!(!backend.accepts_images());
        assert!(backend.with_vision(true).accepts_images());
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;
    #[test]
    fn documents_never_transmit_bytes() {
        let messages = vec![Message::User {
            content: vec![UserBlock::ToolResult {
                call_id: "c".into(),
                content: "extracted text".into(),
                is_error: false,
                images: vec![],
                documents: vec![crate::model::ToolDocument {
                    media_type: "application/pdf".into(),
                    data: "cGRmLXNlbnRpbmVs".into(),
                }],
            }],
        }];
        let params = crate::model::SamplingParams {
            max_tokens: 123,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &[],
            params: &params,
        };
        for vision in [false, true] {
            let body = build_request_body("m", None, vision, &req);
            let raw = serde_json::to_string(&body).unwrap();
            assert!(raw.contains("cannot accept document blocks"));
            assert!(!raw.contains("cGRmLXNlbnRpbmVs"));
            assert!(!raw.contains("image_url"));
        }
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use crate::model::SamplingParams;
    use std::{fmt::Write as _, sync::Mutex};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::{TcpListener, TcpStream},
        sync::mpsc,
        time::timeout,
    };
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{body_json, method, path},
    };

    const DONE: &str = "data: [DONE]\n\n";
    const HEADERS: &[u8] =
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n";
    const DEADLINE: Duration = Duration::from_secs(5);

    fn params() -> SamplingParams {
        SamplingParams {
            max_tokens: 123,
            temperature: None,
            stop_sequences: Vec::new(),
            effort: None,
        }
    }

    fn request(params: &SamplingParams) -> TurnRequest<'_> {
        TurnRequest {
            system: Some("system"),
            messages: &[],
            tools: &[],
            params,
        }
    }

    fn event(delta: &Value, finish: &Value) -> String {
        format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":delta,"finish_reason":finish}]})
        )
    }

    async fn stream(
        backend: &OpenRouterBackend,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<AssistantTurn, BackendError> {
        timeout(
            DEADLINE,
            backend.turn_stream(&request(&params()), on_delta, cancel),
        )
        .await
        .expect("stream must resolve within the test deadline")
    }

    async fn mock_stream(body: String) -> (MockServer, OpenRouterBackend) {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;
        let backend = OpenRouterBackend::new("m", server.uri());
        (server, backend)
    }

    async fn listener() -> (TcpListener, OpenRouterBackend) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend =
            OpenRouterBackend::new("m", format!("http://{}", listener.local_addr().unwrap()));
        (listener, backend)
    }

    async fn accept(listener: &TcpListener) -> TcpStream {
        let (mut socket, _) = timeout(DEADLINE, listener.accept()).await.unwrap().unwrap();
        let mut request = Vec::new();
        timeout(DEADLINE, async {
            loop {
                assert_ne!(socket.read_buf(&mut request).await.unwrap(), 0);
                if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                    assert!(request.starts_with(b"POST /chat/completions HTTP/1.1\r\n"));
                    break;
                }
            }
        })
        .await
        .unwrap();
        socket
    }

    async fn chunk(socket: &mut TcpStream, bytes: &[u8]) {
        socket
            .write_all(format!("{:x}\r\n", bytes.len()).as_bytes())
            .await
            .unwrap();
        socket.write_all(bytes).await.unwrap();
        socket.write_all(b"\r\n").await.unwrap();
    }

    #[tokio::test]
    async fn request_parity_and_reasoning_precedence() {
        let server = MockServer::start().await;
        let messages = [Message::User {
            content: vec![UserBlock::Text("hello".into())],
        }];
        let tools =
            [json!({"name":"echo", "description":"Repeat", "input_schema":{"type":"object"}})];
        for (effort, default, think, reasoning) in [
            (
                Some(Effort::Low),
                Some(Effort::High),
                Some(ThinkLevel::Max),
                json!({"effort":"low"}),
            ),
            (Some(Effort::Medium), None, None, json!({"effort":"medium"})),
            (Some(Effort::High), None, None, json!({"effort":"high"})),
            (Some(Effort::Max), None, None, json!({"effort":"max"})),
            (
                None,
                Some(Effort::Max),
                Some(ThinkLevel::Max),
                json!({"effort":"max"}),
            ),
            (None, None, Some(ThinkLevel::Max), json!({"effort":"xhigh"})),
            (None, None, Some(ThinkLevel::On), json!({"enabled":true})),
            (None, None, None, Value::Null),
        ] {
            let params = SamplingParams {
                effort,
                max_tokens: 123,
                temperature: Some(0.7),
                stop_sequences: vec!["ignored".into()],
            };
            let req = TurnRequest {
                messages: &messages,
                tools: &tools,
                ..request(&params)
            };
            let mut backend = OpenRouterBackend::new("m", server.uri());
            if let Some(default) = default {
                backend = backend.with_effort(default);
            }
            if let Some(think) = think {
                backend = backend.with_think(think);
            }
            let mut expected = json!({
                "model":"m",
                "messages":[{"role":"system","content":"system"}, {"role":"user","content":"hello"}],
                "tools":[{"type":"function","function":{
                    "name":"echo","description":"Repeat","parameters":{"type":"object"}
                }}],
                "stream":false, "max_tokens":123, "temperature":0.7, "usage":{"include":true},
            });
            if !reasoning.is_null() {
                expected["reasoning"] = reasoning;
            }
            for streaming in [false, true] {
                expected["stream"] = json!(streaming);
                let response = if streaming {
                    ResponseTemplate::new(200).set_body_raw(
                        event(&json!({"content":"hello"}), &json!("stop")) + DONE,
                        "text/event-stream",
                    )
                } else {
                    ResponseTemplate::new(200).set_body_json(json!({
                        "choices":[{"message":{"content":"hello"},"finish_reason":"stop"}]
                    }))
                };
                let _guard = Mock::given(method("POST"))
                    .and(path("/chat/completions"))
                    .and(body_json(&expected))
                    .respond_with(response)
                    .expect(1)
                    .mount_as_scoped(&server)
                    .await;
                let turn = if streaming {
                    backend.turn_stream(&req, &|_| {}, None).await.unwrap()
                } else {
                    backend.turn(&req).await.unwrap()
                };
                assert_eq!(turn.text(), "hello");
            }
        }
    }

    #[tokio::test]
    async fn frames_decode_across_http_chunks_and_done_ignores_buffered_events() {
        let body = concat!(
            ": OPENROUTER PROCESSING\r\n\r\n",
            "event: message\n",
            "data: {\"choices\":[{\"delta\":\r\n",
            "data: {\"reasoning\":\"think\",\"content\":\"café\"}}]}\n\n",
            "data: [DONE]\r\n\r\n",
            "data: ignored invalid JSON\n\n",
        );
        let accent = body.find('é').unwrap();
        for split in [false, true] {
            let (listener, backend) = listener().await;
            let seen = Mutex::new(Vec::new());
            let record = |delta| seen.lock().unwrap().push(delta);
            let draw = stream(&backend, &record, None);
            let serve = async {
                let mut socket = accept(&listener).await;
                socket.write_all(HEADERS).await.unwrap();
                if split {
                    let first_cr = body.find('\r').unwrap();
                    chunk(&mut socket, &body.as_bytes()[..=first_cr]).await;
                    chunk(&mut socket, &body.as_bytes()[first_cr + 1..=accent]).await;
                    chunk(&mut socket, &body.as_bytes()[accent + 1..]).await;
                } else {
                    chunk(&mut socket, body.as_bytes()).await;
                }
                socket // Keep the connection open across the join.
            };
            let (result, _open_socket) = tokio::join!(draw, serve);
            assert_eq!(result.unwrap().text(), "café");
            assert_eq!(
                *seen.lock().unwrap(),
                [
                    StreamDelta::Reasoning("think".into()),
                    StreamDelta::Text("café".into())
                ]
            );
        }
    }

    #[tokio::test]
    async fn emits_live_deltas_and_cancel_drops_stalled_body() {
        for cancel_draw in [false, true] {
            let (listener, backend) = listener().await;
            let cancel = CancelSignal::new();
            let (tx, mut rx) = mpsc::unbounded_channel();
            let callback = |delta| tx.send(delta).unwrap();
            let draw = stream(&backend, &callback, Some(&cancel));
            let serve = async {
                let mut socket = accept(&listener).await;
                socket.write_all(HEADERS).await.unwrap();
                for (delta, expected) in [
                    (
                        json!({"reasoning":"first","content":""}),
                        StreamDelta::Reasoning("first".into()),
                    ),
                    (
                        json!({"reasoning":"","content":"second"}),
                        StreamDelta::Text("second".into()),
                    ),
                    (
                        json!({"reasoning_details":[{"type":"reasoning.summary","summary":"third"}]}),
                        StreamDelta::Reasoning("third".into()),
                    ),
                ] {
                    chunk(&mut socket, event(&delta, &Value::Null).as_bytes()).await;
                    assert_eq!(timeout(DEADLINE, rx.recv()).await.unwrap(), Some(expected));
                }
                if cancel_draw {
                    // Yield until the client has reached its next chunk read.
                    tokio::task::yield_now().await;
                    cancel.cancel();
                } else {
                    chunk(&mut socket, DONE.as_bytes()).await;
                }
                socket
            };
            let (result, _open_socket) = tokio::join!(draw, serve);
            assert!(rx.try_recv().is_err());
            if cancel_draw {
                let err = result.unwrap_err();
                assert!(!err.is_retryable());
                let BackendError::Cancelled {
                    partial: Some(partial),
                } = err
                else {
                    panic!("{err:?}")
                };
                assert_eq!(
                    partial.content,
                    [
                        ContentBlock::Reasoning {
                            text: "firstthird".into(),
                            opaque: None
                        },
                        ContentBlock::Text("second".into()),
                    ]
                );
                assert_eq!(partial.usage, map_usage(&Value::Null));
                assert_eq!(partial.cost_usd, None);
            } else {
                assert_eq!(result.unwrap().text(), "second");
            }
            assert!(
                timeout(Duration::from_millis(20), listener.accept())
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn cancels_before_post_and_during_headers() {
        let server = MockServer::start().await;
        let cancel = CancelSignal::new();
        cancel.cancel();
        let backend = OpenRouterBackend::new("m", server.uri());
        assert!(matches!(
            stream(&backend, &|_| panic!(), Some(&cancel)).await,
            Err(BackendError::Cancelled { partial: None })
        ));
        assert!(server.received_requests().await.unwrap().is_empty());

        let (listener, backend) = listener().await;
        let cancel = CancelSignal::new();
        let serve = async {
            let socket = accept(&listener).await;
            cancel.cancel();
            socket
        };
        let (result, _open_socket) =
            tokio::join!(stream(&backend, &|_| panic!(), Some(&cancel)), serve);
        assert!(matches!(
            result,
            Err(BackendError::Cancelled { partial: None })
        ));
    }

    #[tokio::test]
    async fn callback_cancellation_suppresses_remaining_buffered_deltas() {
        for cancel_on_reasoning in [false, true] {
            let body = event(
                &json!({"reasoning":"first","content":"second"}),
                &Value::Null,
            ) + &event(&json!({"content":"third"}), &Value::Null)
                + DONE;
            let (_server, backend) = mock_stream(body).await;
            let cancel = CancelSignal::new();
            let seen = Mutex::new(Vec::new());
            let callback = |delta| {
                if cancel_on_reasoning || matches!(delta, StreamDelta::Text(_)) {
                    cancel.cancel();
                }
                seen.lock().unwrap().push(delta);
            };
            let result = stream(&backend, &callback, Some(&cancel)).await;
            let Err(BackendError::Cancelled {
                partial: Some(turn),
            }) = result
            else {
                panic!("{result:?}")
            };
            let mut expected = vec![StreamDelta::Reasoning("first".into())];
            if !cancel_on_reasoning {
                expected.push(StreamDelta::Text("second".into()));
            }
            assert_eq!(*seen.lock().unwrap(), expected);
            assert_eq!(turn.text(), if cancel_on_reasoning { "" } else { "second" });
        }
    }

    #[tokio::test]
    async fn assembled_turn_matches_buffered_turn() {
        let encrypted = json!({"type":"reasoning.encrypted","data":"opaque","index":0});
        let text_detail = json!({"type":"reasoning.text","text":"thinking","index":1});
        let usage = json!({
            "prompt_tokens":24,"completion_tokens":7,
            "prompt_tokens_details":{"cached_tokens":10,"cache_write_tokens":6},
            "completion_tokens_details":{"reasoning_tokens":3},"cost":0.004,
        });
        for (finish, with_tools, accounting) in [
            ("stop", false, Value::Null),
            ("length", false, Value::Null),
            ("tool_calls", false, Value::Null),
            ("unrecognized", false, Value::Null),
            ("stop", true, usage),
        ] {
            let mut body = event(
                &json!({"reasoning_details":[encrypted],"content":"one"}),
                &Value::Null,
            );
            let mut message =
                json!({"content":"one two","reasoning_details":[encrypted,text_detail]});
            if with_tools {
                body += &event(
                    &json!({"tool_calls":[
                        {"index":1,"id":"b","function":{"name":"beta","arguments":"["}},
                        {"index":0,"id":"a","function":{"name":"al","arguments":"{\"x\":"}},
                    ]}),
                    &Value::Null,
                );
                body += &event(
                    &json!({"tool_calls":[
                        {"index":1,"function":{"arguments":"1]"}},
                        {"index":0,"function":{"name":"pha","arguments":"true}"}},
                    ]}),
                    &Value::Null,
                );
                message["tool_calls"] = json!([
                    {"id":"a","function":{"name":"alpha","arguments":"{\"x\":true}"}},
                    {"id":"b","function":{"name":"beta","arguments":"[1]"}},
                ]);
            }
            body += &event(
                &json!({"reasoning_details":[text_detail],"content":" two"}),
                &json!(finish),
            );
            if !accounting.is_null() {
                write!(
                    body,
                    "data: {}\n\n",
                    json!({"choices":[],"usage":accounting})
                )
                .unwrap();
            }
            body += DONE;
            let buffered =
                json!({"choices":[{"message":message,"finish_reason":finish}],"usage":accounting});
            let expected = parse_turn(&buffered, "").unwrap();
            let (_server, backend) = mock_stream(body).await;
            let result = stream(&backend, &|_| {}, None).await.unwrap();
            assert_eq!(
                serde_json::to_value(result).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn protocol_failures_and_redacted_raw_payloads() {
        let incomplete = |call| event(&json!({"tool_calls":[call]}), &Value::Null) + DONE;
        for (body, expected, redacted) in [
            (
                "data: malformed dummy-token\n\n".into(),
                "invalid JSON",
                true,
            ),
            (
                incomplete(
                    json!({"index":0,"id":"id","function":{"name":"tool","arguments":"dummy-token"}}),
                ),
                "invalid tool arguments",
                true,
            ),
            (
                incomplete(json!({"index":0,"id":"dummy-token","function":{"arguments":"{}"}})),
                "invalid tool call",
                true,
            ),
            (
                incomplete(json!({"index":0,"function":{"name":"tool","arguments":"{}"}})),
                "invalid tool call",
                false,
            ),
            (
                incomplete(json!({"id":"id"})),
                "missing tool call index",
                false,
            ),
            (
                event(&json!({"content":42}), &Value::Null),
                "invalid response content",
                false,
            ),
            (
                event(&json!({"tool_calls":false}), &Value::Null),
                "invalid tool calls",
                false,
            ),
            (
                event(&json!({"content":"hello"}), &json!("stop")),
                "stream ended before [DONE]",
                false,
            ),
        ] {
            let (_server, backend) = mock_stream(body).await;
            let backend = backend.with_api_key("dummy-token".into());
            let result = stream(&backend, &|_| {}, None).await;
            let Err(BackendError::Protocol {
                message,
                raw: Some(raw),
            }) = result
            else {
                panic!("{result:?}")
            };
            assert_eq!(message, expected);
            assert!(!raw.contains("dummy-token"));
            assert_eq!(raw.contains("<redacted>"), redacted);
        }

        let mut frame = SseFrame::default();
        frame.push(b"data: \xff\n").unwrap();
        assert!(matches!(
            frame.push(b"\n"),
            Err(BackendError::Protocol { .. })
        ));
    }

    #[tokio::test]
    async fn stream_error_classification_matches_buffered_path() {
        for (http_status, code, retry) in [
            (429, json!(429), "12"),
            (401, json!(401), "0"),
            (200, json!("401"), "0"),
            (200, json!(503), "0"),
        ] {
            let server = MockServer::start().await;
            let error = json!({"error":{"code":code,"message":"rejected dummy-token"}});
            let buffered = ResponseTemplate::new(http_status)
                .insert_header("retry-after", retry)
                .set_body_json(&error);
            let streamed = if http_status == 200 {
                ResponseTemplate::new(200)
                    .set_body_raw(format!("data: {error}\n\n{DONE}"), "text/event-stream")
            } else {
                buffered.clone()
            };
            Mock::given(body_json(
                serde_json::to_value(build_request_body("m", None, false, &request(&params())))
                    .unwrap(),
            ))
            .respond_with(buffered)
            .expect(1)
            .mount(&server)
            .await;
            Mock::given(method("POST"))
                .respond_with(streamed)
                .expect(1)
                .mount(&server)
                .await;
            let backend =
                OpenRouterBackend::new("m", server.uri()).with_api_key("dummy-token".into());
            let buffered = backend.turn(&request(&params())).await.unwrap_err();
            let streamed = stream(&backend, &|_| {}, None).await.unwrap_err();
            assert_eq!(format!("{streamed:?}"), format!("{buffered:?}"));
            match code.as_i64().unwrap_or(401) {
                429 => assert!(matches!(streamed, BackendError::Transient {
                    kind: TransientKind::RateLimit, retry_after: Some(delay)
                } if delay == Duration::from_secs(12))),
                401 => assert!(matches!(streamed, BackendError::Terminal {
                    kind: TerminalKind::Auth, message
                } if message == "rejected <redacted>")),
                _ => assert!(matches!(
                    streamed,
                    BackendError::Transient {
                        kind: TransientKind::ServerError,
                        ..
                    }
                )),
            }
        }

        let (listener, backend) = listener().await;
        let backend = backend.with_read_timeout(Duration::from_millis(100));
        let serve = async {
            let mut socket = accept(&listener).await;
            socket.write_all(HEADERS).await.unwrap();
            socket
        };
        let (result, _open_socket) = tokio::join!(stream(&backend, &|_| {}, None), serve);
        assert!(matches!(
            result,
            Err(BackendError::Transient {
                kind: TransientKind::Timeout,
                retry_after: None
            })
        ));
    }
}
