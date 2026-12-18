//! Non-streaming `OpenRouter` chat-completions backend, configured entirely by callers.
use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use serde::Serialize;
use serde_json::{Value, json};

use crate::model::{
    self, AssistantTurn, BackendError, ContentBlock, Message, ModelBackend, StopReason,
    TerminalKind, ToolCallRequest, TransientKind, TurnRequest, Usage, UserBlock,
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
    async fn send(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
        let body = build_request_body(&self.model, self.think, self.vision, req);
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
        let status = response.status().as_u16();
        let retry = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let text = response
            .text()
            .await
            .map_err(|e| classify_transport_error(&e))?;
        if status != 200 {
            return Err(classify_error(status, &text, retry.as_deref()));
        }
        let value: Value =
            serde_json::from_str(&text).map_err(|_| protocol("invalid JSON", &text))?;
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
                .or_else(|| {
                    code.as_str().and_then(|s| {
                        if s == "context_length_exceeded" {
                            Some(400)
                        } else {
                            s.parse().ok()
                        }
                    })
                })
                .unwrap_or(0);
            return Err(classify_error(status, &text, retry.as_deref()));
        }
        parse_turn(&value, &text)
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
        let text = details
            .iter()
            .filter_map(|item| match item["type"].as_str() {
                Some("reasoning.text") => item["text"].as_str(),
                Some("reasoning.summary") => item["summary"].as_str(),
                _ => None,
            })
            .collect::<String>();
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
