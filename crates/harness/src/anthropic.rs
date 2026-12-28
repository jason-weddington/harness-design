//! Anthropic implementation of [`crate::model::ModelBackend`] — the first
//! backend behind the anti-corruption boundary.
//!
//! ## Scope
//!
//! Both turn modes POST to `/v1/messages`. [`ModelBackend::turn`] reads a
//! complete JSON response, while [`ModelBackend::turn_stream`] reads SSE and
//! delivers text and reasoning as they arrive. Both normalize the result
//! into the types in [`crate::model`].
//! Redacted thinking is stored as empty reasoning with an `anthropic-redacted:`
//! prefix on its opaque data, which is stripped when replaying the block.
//!
//! ## Design pins (don't re-derive — implement as written)
//!
//! - **No community Anthropic SDK.** `reqwest` + `serde` only. The whole
//!   point of [`crate::model::ModelBackend`] is the anti-corruption boundary;
//!   layering a third-party SDK between the wire and the boundary just adds
//!   another shape to translate (and a transitive supply-chain surface to
//!   audit) for no semantic gain.
//! - **rustls (ring), not OpenSSL.** `reqwest` is pulled with
//!   `default-features = false` and `features = ["json", "rustls-tls"]` so
//!   the build never depends on a system OpenSSL. See `deny.toml` for the
//!   matching license-allow comment.
//! - **Deterministic field order.** [`RequestBody`] declares its fields in a
//!   fixed order (`model`, `max_tokens`, `temperature`, `stop_sequences`,
//!   `system`, `tools`, `messages`) and serde emits them in that order — the
//!   discipline that keeps the prompt cache byte-stable across turns.
//! - **No api-key leakage in `Debug`.** [`AnthropicBackend`] deliberately
//!   does **not** derive `Debug`; the api key only travels into the
//!   `x-api-key` header.
//! - **The backend only classifies; the loop reacts.** Errors map to
//!   [`BackendError`] variants per the trait's contract; nothing here retries
//!   or backs off.
//!
//! ## Testing
//!
//! Tests use `wiremock` — a local HTTP mock server — so the suite never
//! touches a live key or external network. The mock server is bound to
//! [`AnthropicBackend`] via [`AnthropicBackend::with_base_url`], the same
//! override real production code could use to point at a corporate proxy.

use std::time::Duration;

use async_trait::async_trait;
use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::model::{
    self, AssistantTurn, BackendError, CacheMissReason, CancelSignal, ContentBlock, Effort,
    Message, ModelBackend, StopReason, StreamDelta, TerminalKind, ToolCallRequest, TransientKind,
    TurnRequest, Usage, UserBlock,
};

/// Anthropic's public API origin — the default backend target.
const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";

/// Anthropic's `anthropic-version` header value. Pinned: the messages API is
/// a versioned surface, and silent upgrades break wire-shape assumptions.
const ANTHROPIC_VERSION: &str = "2023-06-01";

// ============================================================================
// Public adapter
// ============================================================================

/// Anthropic-backed [`ModelBackend`].
///
/// Construct with [`Self::new`] and (optionally) [`Self::with_base_url`] —
/// the base-URL override is what tests use to point at a `wiremock` server
/// instead of `api.anthropic.com`.
///
/// Does not derive [`Debug`] on purpose: the api key must not show up in a
/// formatter chain (panic messages, `dbg!`, structured logs).
pub struct AnthropicBackend {
    client: Client,
    model: String,
    api_key: String,
    base_url: String,
    effort: Option<Effort>,
    /// The last successful response's `id`, sent as `previous_message_id`
    /// on the next call (the cache-diagnostics opt-in). `None` before the
    /// first success; overwritten ONLY by a 2xx body that carried a non-null
    /// `id` — every error path and an id-less 200 leave it untouched.
    /// A `Mutex` (not an `Arc<Atomic…>`): the stored value is a `String`,
    /// and the trait's `Send + Sync` only needs the guard's clone-then-drop
    /// discipline, never a lock held across an await.
    previous_message_id: std::sync::Mutex<Option<String>>,
}

impl AnthropicBackend {
    /// Build a backend pinned to `model`, authenticated with `api_key`, and
    /// pointed at the default Anthropic origin.
    ///
    /// # Panics
    ///
    /// Only on an impossible client-builder failure: the builder is fully
    /// configured with fixed settings (`read_timeout`), so it cannot fail.
    pub fn new(model: impl Into<String>, api_key: impl Into<String>) -> Self {
        Self {
            client: Client::builder()
                .read_timeout(model::CHAT_READ_TIMEOUT)
                .build()
                .expect("client builder with fixed settings cannot fail"),
            model: model.into(),
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            effort: None,
            previous_message_id: std::sync::Mutex::new(None),
        }
    }

    /// Override the base URL — points the backend at a different origin
    /// (a `wiremock` server in tests, or a corporate proxy in production).
    /// A trailing slash on `url` is tolerated; it is stripped at request
    /// time so `{base}/v1/messages` is always a single-slash URL.
    #[must_use]
    pub fn with_base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Set the default effort when the request supplies no override.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    fn request(&self, req: &TurnRequest<'_>, stream: bool) -> reqwest::RequestBuilder {
        let previous_message_id = self
            .previous_message_id
            .lock()
            .expect("previous-message-id lock poisoned")
            .clone();
        let mut body = build_request_body(&self.model, req, previous_message_id.as_deref());
        body.stream = stream.then_some(true);
        body.output_config = req
            .params
            .effort
            .or(self.effort)
            .map(|effort| OutputConfig { effort });

        self.client
            .post(format!(
                "{}/v1/messages",
                self.base_url.trim_end_matches('/')
            ))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", ANTHROPIC_VERSION)
            .header("content-type", "application/json")
            .json(&body)
    }

    fn complete(&self, body: ResponseBody) -> AssistantTurn {
        let (turn, response_id) = map_response(body);
        if let Some(id) = response_id {
            *self
                .previous_message_id
                .lock()
                .expect("previous-message-id lock poisoned") = Some(id);
        }
        turn
    }

    /// Test-only seam: rebuild the HTTP client with a short inactivity
    /// timeout so in-file tests can force the hung-connection guard without
    /// waiting for `model::CHAT_READ_TIMEOUT`. Not part of the public API;
    /// no production call site uses it.
    #[cfg(test)]
    fn with_read_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.client = Client::builder()
            .read_timeout(timeout)
            .build()
            .expect("client builder with fixed settings cannot fail");
        self
    }
}

/// Anthropic's published per-model output cap — the static table, keyed
/// EXACTLY on the model id [`AnthropicBackend`] was constructed with.
/// Anthropic is the strict case design 08 calls out: exceeding the published
/// `max_tokens` is a 400, and one raised constant shared across backends
/// breaks the Haiku lane specifically (64,000 vs 128,000 for the rest).
///
/// The static table is the WHOLE mechanism — no `GET /v1/models` probe is
/// made (design 08: the values are published, versioned per model id, and
/// an HTTP probe would add a new mid-run failure mode for zero
/// information).
///
/// **Tripwire for a stale/wrong entry:** a table value above the provider's
/// real limit surfaces as a first-turn 400 that [`classify_bad_request`]
/// labels `Terminal(BadRequest)` — NOT `ContextLengthExceeded` (an
/// over-cap `max_tokens` is a request-shape error, not a prompt-window
/// phrasing). An auditor must grep the `backend_error` event's `error` /
/// `error_debug` for the provider's `max_tokens`/validation wording, not
/// for the context-overflow phrase set.
#[must_use]
pub fn output_cap_for_model(model: &str) -> Option<u32> {
    match model {
        "claude-haiku-4-5" => Some(64_000),
        s if s.starts_with("claude-haiku-4-5-") => Some(64_000),
        "claude-haiku-5-5" | "claude-sonnet-5" | "claude-sonnet-5-5" | "claude-opus-4-8"
        | "claude-opus-5" | "claude-opus-5-5" => Some(128_000),
        s if s.starts_with("claude-haiku-5-")
            || s.starts_with("claude-sonnet-5-")
            || s.starts_with("claude-opus-4-8-")
            || s.starts_with("claude-opus-5-") =>
        {
            Some(128_000)
        }
        _ => None,
    }
}

#[async_trait]
impl ModelBackend for AnthropicBackend {
    fn accepts_documents(&self) -> bool {
        true
    }

    /// The published per-model table (see [`output_cap_for_model`]) — the
    /// prompt size plays no part in a provider-published limit.
    fn output_cap(&self, _prompt_tokens: Option<u32>) -> crate::model::OutputCapResolution {
        match output_cap_for_model(&self.model) {
            Some(max_tokens) => crate::model::OutputCapResolution {
                max_tokens,
                source: crate::model::MaxTokensSource::Table,
            },
            None => crate::model::OutputCapResolution {
                max_tokens: crate::model::DEFAULT_MAX_TOKENS,
                source: crate::model::MaxTokensSource::Fallback,
            },
        }
    }

    async fn turn(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
        let response = self
            .request(req, false)
            .send()
            .await
            .map_err(|e| map_reqwest_error(&e))?;

        let status = response.status();
        let retry_after = parse_retry_after(response.headers().get("retry-after"));
        let body_text = response.text().await.map_err(|e| map_reqwest_error(&e))?;

        if !status.is_success() {
            return Err(map_error_status(status, &body_text, retry_after));
        }

        let parsed: ResponseBody =
            serde_json::from_str(&body_text).map_err(|e| BackendError::Protocol {
                message: format!("response body not parseable: {e}"),
                raw: Some(body_text.clone()),
            })?;

        Ok(self.complete(parsed))
    }

    async fn turn_stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<AssistantTurn, BackendError> {
        let mut assembly = StreamAssembly::default();
        let draw = self.read_stream(req, on_delta, cancel, &mut assembly);
        let result = if let Some(signal) = cancel {
            tokio::select! {
                biased;
                () = signal.cancelled() => Err(BackendError::Cancelled { partial: None }),
                result = draw => result,
            }
        } else {
            draw.await
        };
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            if let Ok(body) = result {
                assembly.message = Some(body);
            }
            return Err(BackendError::Cancelled {
                partial: assembly.partial(),
            });
        }
        result.map(|body| self.complete(body))
    }
}

// ============================================================================
// Request side — wire shapes that mirror Anthropic's `/v1/messages` body
// ============================================================================

/// Outgoing request body for `POST /v1/messages`.
///
/// **Field order is load-bearing.** serde emits struct fields in declaration
/// order, and the prompt cache hashes the serialized bytes — reordering any
/// of these is a silent cache miss. The order encoded here matches the order
/// in the spec.
///
/// `diagnostics` (the cache-diagnostics opt-in, GA, Anthropic-API-only
/// contract) is documented to be EXCLUDED from the prompt-cache fingerprint,
/// and it sits after all breakpoint-carrying content — after `messages` —
/// so it precedes no hashed prefix.
#[derive(Serialize)]
struct RequestBody<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<&'a [String]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<Vec<SystemBlock<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [Value]>,
    messages: Vec<WireMessage<'a>>,
    diagnostics: RequestDiagnostics<'a>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<OutputConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
}

#[derive(Serialize)]
struct OutputConfig {
    effort: Effort,
}

/// The outgoing `diagnostics` object — the cache-diagnostics opt-in.
/// `None` serializes as `null` (the first call, before any response id is
/// known); thereafter it carries the previous response's `id`.
#[derive(Serialize)]
struct RequestDiagnostics<'a> {
    previous_message_id: Option<&'a str>,
}

/// Anthropic prompt-cache breakpoint marker. Serializes to exactly
/// `{"type":"ephemeral"}` — the only cache ttl Anthropic exposes today. Two
/// `Some(ephemeral)` instances are constructed per request (one static on the
/// system block, one rolling on the last content block of the last message),
/// which is why this derives `Copy`.
#[derive(Clone, Copy, Serialize)]
struct CacheControl {
    #[serde(rename = "type")]
    kind: &'static str,
}

impl CacheControl {
    /// The single cache breakpoint marker we send — a 5-minute ephemeral
    /// cache. Constructed once per breakpoint site, not cached globally,
    /// because it is cheap and the call sites are few.
    const fn ephemeral() -> Self {
        Self { kind: "ephemeral" }
    }
}

/// One block of the `system` content-block array. Anthropic accepts `system`
/// either as a bare string or as an array of typed content blocks; we use the
/// array form so the single text block can carry a `cache_control` breakpoint.
///
/// **Field order is load-bearing within the block.** `cache_control` is
/// declared LAST (after `text`) so a breakpoint-carrying block has a fixed
/// byte layout regardless of the skip-serializing-if-none discipline.
#[derive(Serialize)]
struct SystemBlock<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_control: Option<CacheControl>,
}

#[derive(Serialize)]
struct WireMessage<'a> {
    role: &'static str,
    content: Vec<WireContentBlock<'a>>,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WireContentBlock<'a> {
    Text {
        text: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolUse {
        id: &'a str,
        name: &'a str,
        input: &'a Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    ToolResult {
        tool_use_id: &'a str,
        content: ToolResultContent<'a>,
        is_error: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    Thinking {
        thinking: &'a str,
        signature: &'a str,
    },
    RedactedThinking {
        data: &'a str,
    },
}

const REDACTED_OPAQUE_PREFIX: &str = "anthropic-redacted:";

#[derive(Serialize)]
#[serde(untagged)]
enum ToolResultContent<'a> {
    Text(&'a str),
    Blocks(Vec<ToolResultPart<'a>>),
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ToolResultPart<'a> {
    Text { text: &'a str },
    Image { source: ImageSourceWire<'a> },
    Document { source: ImageSourceWire<'a> },
}

#[derive(Serialize)]
struct ImageSourceWire<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    media_type: &'a str,
    data: &'a str,
}

fn tool_result_content<'a>(
    content: &'a str,
    images: &'a [crate::model::ToolImage],
    documents: &'a [crate::model::ToolDocument],
) -> ToolResultContent<'a> {
    if images.is_empty() && documents.is_empty() {
        return ToolResultContent::Text(content);
    }
    let mut blocks = Vec::new();
    if !content.is_empty() {
        blocks.push(ToolResultPart::Text { text: content });
    }
    blocks.extend(images.iter().map(|image| ToolResultPart::Image {
        source: ImageSourceWire {
            kind: "base64",
            media_type: &image.media_type,
            data: &image.data,
        },
    }));
    blocks.extend(documents.iter().map(|doc| ToolResultPart::Document {
        source: ImageSourceWire {
            kind: "base64",
            media_type: &doc.media_type,
            data: &doc.data,
        },
    }));
    ToolResultContent::Blocks(blocks)
}

impl WireContentBlock<'_> {
    /// Attach a breakpoint if this block supports one.
    fn set_cache_breakpoint(&mut self) -> bool {
        let cache_control = match self {
            Self::Text { cache_control, .. }
            | Self::ToolUse { cache_control, .. }
            | Self::ToolResult { cache_control, .. } => cache_control,
            Self::Thinking { .. } | Self::RedactedThinking { .. } => return false,
        };
        *cache_control = Some(CacheControl::ephemeral());
        true
    }
}

fn build_request_body<'a>(
    model: &'a str,
    req: &'a TurnRequest<'a>,
    previous_message_id: Option<&'a str>,
) -> RequestBody<'a> {
    // STATIC breakpoint: a single system text block carrying cache_control.
    // Anthropic's canonical cache order is tools -> system -> messages, so a
    // breakpoint on the system block also covers the tools that precede it —
    // no separate tool-level breakpoint is added.
    let system = req.system.map(|s| {
        vec![SystemBlock {
            kind: "text",
            text: s,
            cache_control: Some(CacheControl::ephemeral()),
        }]
    });

    let mut messages: Vec<WireMessage<'a>> = req.messages.iter().map(map_message).collect();

    // STABLE breakpoint: mark the last cacheable block of the PENULTIMATE
    // message, so the cached prefix ENDS BEFORE the part of the request that
    // varies between sibling calls.
    //
    // The rolling breakpoint below is right for an append-only agentic loop,
    // where each turn's messages are a prefix of the next turn's. It is
    // exactly wrong for a consumer that makes N sibling calls sharing a
    // prefix and differing in the tail — somnus's rung 2, one call per
    // cluster over the same injected loop-input. With only the rolling
    // breakpoint, every cached prefix includes that call's own instruction,
    // so no later call can ever match it: the cache is written on every call
    // and read on none, at the 1.25x write premium, forever.
    //
    // That is not a hypothesis. somnus's first real run billed 577,293
    // tokens across 12 calls with cache_read EXACTLY 0 and cache_write
    // 549,085, and a live two-arm probe against the API on 2026-09-21
    // reproduced it: with the breakpoint only on the varying last message,
    // call 2 read 0 and wrote 14,514 again; with this breakpoint added, call
    // 2 read 14,489 and wrote 25. Adding it did not increase the first
    // call's write — nested prefixes share, so the marginal cost is nil.
    // ROLLING breakpoint: mark the last cacheable block of the last message.
    // Each message is searched independently, and thinking-only messages
    // carry no breakpoint.
    for message in messages.iter_mut().rev().take(2) {
        message
            .content
            .iter_mut()
            .rev()
            .any(WireContentBlock::set_cache_breakpoint);
    }

    RequestBody {
        model,
        max_tokens: req.params.max_tokens,
        temperature: req.params.temperature,
        stop_sequences: if req.params.stop_sequences.is_empty() {
            None
        } else {
            Some(req.params.stop_sequences.as_slice())
        },
        system,
        tools: if req.tools.is_empty() {
            None
        } else {
            Some(req.tools)
        },
        messages,
        diagnostics: RequestDiagnostics {
            previous_message_id,
        },
        output_config: None,
        stream: None,
    }
}

fn map_message(m: &Message) -> WireMessage<'_> {
    match m {
        Message::User { content } => WireMessage {
            role: "user",
            content: content
                .iter()
                .map(|b| match b {
                    UserBlock::Text(t) => WireContentBlock::Text {
                        text: t,
                        cache_control: None,
                    },
                    UserBlock::ToolResult {
                        call_id,
                        content,
                        is_error,
                        images,
                        documents,
                    } => WireContentBlock::ToolResult {
                        tool_use_id: call_id,
                        content: tool_result_content(content, images, documents),
                        is_error: *is_error,
                        cache_control: None,
                    },
                })
                .collect(),
        },
        Message::Assistant { content } => WireMessage {
            role: "assistant",
            content: content
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text(t) => Some(WireContentBlock::Text {
                        text: t,
                        cache_control: None,
                    }),
                    ContentBlock::ToolCall(c) => Some(WireContentBlock::ToolUse {
                        id: &c.id,
                        name: &c.name,
                        input: &c.input,
                        cache_control: None,
                    }),
                    // Replay only reasoning carrying provider-supplied opaque data.
                    ContentBlock::Reasoning {
                        text,
                        opaque: Some(opaque),
                    } => Some(match opaque.strip_prefix(REDACTED_OPAQUE_PREFIX) {
                        Some(data) => WireContentBlock::RedactedThinking { data },
                        None => WireContentBlock::Thinking {
                            thinking: text,
                            signature: opaque,
                        },
                    }),
                    ContentBlock::Reasoning { opaque: None, .. } => None,
                })
                .collect(),
        },
    }
}

// ============================================================================
// Response side — wire shapes that Anthropic's `/v1/messages` returns
// ============================================================================

#[derive(Deserialize)]
struct ResponseBody {
    /// The response's own id. Deserialized (a missing key → `None`) so the
    /// backend can chain it as `previous_message_id` on the next call.
    id: Option<String>,
    content: Vec<ResponseBlock>,
    stop_reason: Option<String>,
    usage: ResponseUsage,
    /// The raw `diagnostics` value, kept verbatim for the transcript.
    /// `#[serde(default)]` so a body without the key deserializes to `None`.
    #[serde(default)]
    diagnostics: Option<Value>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    Thinking {
        thinking: String,
        #[serde(default)]
        signature: Option<String>,
    },
    RedactedThinking {
        data: String,
    },
}

// Field names mirror Anthropic's wire shape verbatim — we don't get to
// rename them away from the shared `_tokens` suffix.
#[allow(clippy::struct_field_names)]
#[derive(Deserialize)]
struct ResponseUsage {
    input_tokens: u32,
    output_tokens: u32,
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
}

/// Parse the raw `diagnostics` value into a [`CacheMissReason`], fail-open.
///
/// A malformed or absent value NEVER turns a good response into an error —
/// every unrecognized shape maps to `None`, and every arm that returns `Some`
/// carries either a documented `type` or the fail-open [`CacheMissReason::Other`].
/// This borrows its input (no clone of the raw value).
fn parse_diagnostics(value: Option<&Value>) -> Option<CacheMissReason> {
    let Value::Object(diagnostics) = value? else {
        // `None`, `null`, or a non-object (e.g. a JSON string) → nothing to
        // map. The good response is returned untouched.
        return None;
    };

    // `cache_miss_reason` absent OR null is the documented "comparison still
    // pending" shape → inconclusive → `None`.
    let Value::Object(cache_miss_reason) = diagnostics.get("cache_miss_reason")? else {
        // Present but neither null (handled above) nor an object →
        // unrecognized → `None`.
        return None;
    };

    // `type` missing or not a string → `None`.
    let type_str = cache_miss_reason.get("type")?.as_str()?;

    // Read `cache_missed_input_tokens` as u64 and clamp to u32::MAX. The
    // field absent OR not a JSON number → treated as absent → 0.
    let tokens = cache_miss_reason
        .get("cache_missed_input_tokens")
        .and_then(Value::as_u64)
        .map_or(0, |t| u32::try_from(t).unwrap_or(u32::MAX));

    Some(match type_str {
        "model_changed" => CacheMissReason::ModelChanged {
            cache_missed_input_tokens: tokens,
        },
        "system_changed" => CacheMissReason::SystemChanged {
            cache_missed_input_tokens: tokens,
        },
        "tools_changed" => CacheMissReason::ToolsChanged {
            cache_missed_input_tokens: tokens,
        },
        "messages_changed" => CacheMissReason::MessagesChanged {
            cache_missed_input_tokens: tokens,
        },
        "previous_message_not_found" => CacheMissReason::PreviousMessageNotFound,
        "unavailable" => CacheMissReason::Unavailable,
        // ANY other type string (e.g. "invented_kind") → fail-open, carried
        // verbatim as `Other`.
        other => CacheMissReason::Other(other.to_string()),
    })
}

/// Map a parsed [`ResponseBody`] into an [`AssistantTurn`], and return the
/// response's own `id` so the caller can chain it as `previous_message_id`.
///
/// The two new turn fields are populated from the raw `diagnostics` value:
/// `cache_miss_reason` is the fail-open parse (see [`parse_diagnostics`])
/// and `cache_diagnostics` is the raw value verbatim (the only site permitted
/// to set `Some`).
fn map_response(body: ResponseBody) -> (AssistantTurn, Option<String>) {
    let cache_miss_reason = parse_diagnostics(body.diagnostics.as_ref());
    let turn = AssistantTurn {
        content: body
            .content
            .into_iter()
            .map(|b| match b {
                ResponseBlock::Text { text } => ContentBlock::Text(text),
                ResponseBlock::ToolUse { id, name, input } => {
                    ContentBlock::ToolCall(ToolCallRequest { id, name, input })
                }
                ResponseBlock::Thinking {
                    thinking,
                    signature,
                } => ContentBlock::Reasoning {
                    text: thinking,
                    opaque: signature,
                },
                ResponseBlock::RedactedThinking { data } => ContentBlock::Reasoning {
                    text: String::new(),
                    opaque: Some(format!("{REDACTED_OPAQUE_PREFIX}{data}")),
                },
            })
            .collect(),
        stop_reason: map_stop_reason(body.stop_reason.as_deref()),
        usage: Usage {
            input_tokens: body.usage.input_tokens,
            output_tokens: body.usage.output_tokens,
            cache_read_tokens: body.usage.cache_read_input_tokens,
            cache_write_tokens: body.usage.cache_creation_input_tokens,
            // Anthropic does not currently break out reasoning tokens
            // separately in `usage` — leave it `None` (absent ≠ zero).
            reasoning_tokens: None,
        },
        cache_miss_reason,
        cache_diagnostics: body.diagnostics,
        cost_usd: None,
    };
    (turn, body.id)
}

fn map_stop_reason(s: Option<&str>) -> StopReason {
    match s {
        Some("end_turn") => StopReason::EndTurn,
        Some("tool_use") => StopReason::ToolUse,
        Some("max_tokens") => StopReason::MaxTokens,
        Some("stop_sequence") => StopReason::StopSequence,
        Some(other) => StopReason::Other(other.to_string()),
        // Absent stop_reason is undocumented but conceivable in error/edge
        // cases; classify rather than panic.
        None => StopReason::Other(String::new()),
    }
}

impl AnthropicBackend {
    async fn read_stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
        assembly: &mut StreamAssembly,
    ) -> Result<ResponseBody, BackendError> {
        let mut response = self
            .request(req, true)
            .send()
            .await
            .map_err(|e| map_reqwest_error(&e))?;
        let status = response.status();
        if !status.is_success() {
            let retry_after = parse_retry_after(response.headers().get("retry-after"));
            let body = response.text().await.map_err(|e| map_reqwest_error(&e))?;
            return Err(map_error_status(status, &body, retry_after));
        }

        let mut framing = SseFraming::default();
        while let Some(chunk) = response.chunk().await.map_err(|e| map_reqwest_error(&e))? {
            for part in chunk.split_inclusive(|byte| *byte == b'\n') {
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    return Err(BackendError::Cancelled { partial: None });
                }
                if let Some(event) = framing.push(part)?
                    && let Some(body) = assembly.apply(event, on_delta)?
                {
                    return Ok(body);
                }
            }
            // A callback can cancel on the last event in this chunk, and
            // the server may leave the next read pending indefinitely.
            if cancel.is_some_and(CancelSignal::is_cancelled) {
                return Err(BackendError::Cancelled { partial: None });
            }
        }
        Err(stream_protocol("EOF before message_stop"))
    }
}

/// Frame bytes before decoding JSON so TCP splits inside UTF-8 are harmless.
/// Each part ends at the next LF or the end of the current transport chunk.
#[derive(Default)]
struct SseFraming {
    line: Vec<u8>,
    data: Vec<u8>,
    is_error: bool,
}

impl SseFraming {
    fn push(&mut self, part: &[u8]) -> Result<Option<SseEvent>, BackendError> {
        self.line.extend_from_slice(part);
        if !part.ends_with(b"\n") {
            return Ok(None);
        }

        let line = &self.line[..self.line.len() - 1];
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let event = if line.is_empty() {
            if std::mem::take(&mut self.is_error) {
                return Err(stream_protocol("provider sent an SSE error event"));
            }
            if self.data.is_empty() {
                None
            } else {
                // SSE joins successive data fields with LF and strips the last LF.
                self.data.pop();
                let decoded = serde_json::from_slice(&self.data)
                    .map_err(|e| stream_protocol(format!("invalid event JSON: {e}")))?;
                self.data.clear();
                Some(decoded)
            }
        } else {
            if let Some(field) = line.strip_prefix(b"data:") {
                self.data
                    .extend_from_slice(field.strip_prefix(b" ").unwrap_or(field));
                self.data.push(b'\n');
            } else if let Some(field) = line.strip_prefix(b"event:") {
                self.is_error = field.strip_prefix(b" ").unwrap_or(field) == b"error";
            }
            None
        };
        self.line.clear();
        Ok(event)
    }
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseEvent {
    MessageStart {
        message: ResponseBody,
    },
    ContentBlockStart {
        index: usize,
        content_block: ResponseBlock,
    },
    ContentBlockDelta {
        index: usize,
        delta: SseDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageUpdate,
        #[serde(default)]
        usage: UsageUpdate,
        diagnostics: Option<Value>,
    },
    MessageStop,
    Error,
    #[serde(other)]
    Ignored,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseDelta {
    TextDelta {
        text: String,
    },
    ThinkingDelta {
        thinking: String,
    },
    SignatureDelta {
        signature: String,
    },
    InputJsonDelta {
        partial_json: String,
    },
    #[serde(other)]
    Ignored,
}

#[derive(Deserialize)]
struct MessageUpdate {
    stop_reason: Option<String>,
    diagnostics: Option<Value>,
}

// Match the wire keys directly, as in ResponseUsage.
#[allow(clippy::struct_field_names)]
#[derive(Default, Deserialize)]
struct UsageUpdate {
    input_tokens: Option<u32>,
    output_tokens: Option<u32>,
    cache_read_input_tokens: Option<u32>,
    cache_creation_input_tokens: Option<u32>,
}

#[derive(Default)]
struct StreamAssembly {
    message: Option<ResponseBody>,
    active: Option<ResponseBlock>,
    tool_json: String,
}

impl StreamAssembly {
    fn apply(
        &mut self,
        event: SseEvent,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<Option<ResponseBody>, BackendError> {
        let event = match event {
            SseEvent::Ignored => return Ok(None),
            SseEvent::Error => return Err(stream_protocol("provider sent an SSE error event")),
            SseEvent::MessageStart { message } => {
                if self.message.is_some() || !message.content.is_empty() {
                    return Err(stream_protocol("unexpected message_start"));
                }
                self.message = Some(message);
                return Ok(None);
            }
            event => event,
        };
        let message = self
            .message
            .as_mut()
            .ok_or_else(|| stream_protocol("missing message_start"))?;
        match event {
            SseEvent::ContentBlockStart {
                index,
                content_block,
            } if index == message.content.len() && self.active.is_none() => {
                emit_block_start(&content_block, on_delta);
                self.active = Some(content_block);
            }
            SseEvent::ContentBlockDelta { index, delta } if index == message.content.len() => {
                self.apply_delta(delta, on_delta)?;
            }
            SseEvent::ContentBlockStop { index } if index == message.content.len() => {
                let mut block = self
                    .active
                    .take()
                    .ok_or_else(|| stream_protocol("block stop without start"))?;
                if let ResponseBlock::ToolUse { input, .. } = &mut block
                    && !self.tool_json.is_empty()
                {
                    *input = serde_json::from_str(&std::mem::take(&mut self.tool_json))
                        .map_err(|e| stream_protocol(format!("invalid tool input JSON: {e}")))?;
                }
                message.content.push(block);
            }
            SseEvent::MessageDelta {
                delta,
                usage,
                diagnostics,
            } if self.active.is_none() => {
                if let Some(reason) = delta.stop_reason {
                    message.stop_reason = Some(reason);
                }
                if let Some(diagnostics) = diagnostics.or(delta.diagnostics) {
                    message.diagnostics = Some(diagnostics);
                }
                // Each supplied count replaces the previous cumulative total.
                let current = &mut message.usage;
                current.input_tokens = usage.input_tokens.unwrap_or(current.input_tokens);
                current.output_tokens = usage.output_tokens.unwrap_or(current.output_tokens);
                current.cache_read_input_tokens = usage
                    .cache_read_input_tokens
                    .or(current.cache_read_input_tokens);
                current.cache_creation_input_tokens = usage
                    .cache_creation_input_tokens
                    .or(current.cache_creation_input_tokens);
            }
            SseEvent::MessageStop if self.active.is_none() => return Ok(self.message.take()),
            _ => return Err(stream_protocol("inconsistent block index or event order")),
        }
        Ok(None)
    }

    fn apply_delta(
        &mut self,
        delta: SseDelta,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
    ) -> Result<(), BackendError> {
        match (self.active.as_mut(), delta) {
            (Some(ResponseBlock::Text { text }), SseDelta::TextDelta { text: fragment }) => {
                text.push_str(&fragment);
                on_delta(StreamDelta::Text(fragment));
            }
            (
                Some(ResponseBlock::Thinking { thinking, .. }),
                SseDelta::ThinkingDelta { thinking: fragment },
            ) => {
                thinking.push_str(&fragment);
                on_delta(StreamDelta::Reasoning(fragment));
            }
            (
                Some(ResponseBlock::Thinking { signature, .. }),
                SseDelta::SignatureDelta {
                    signature: fragment,
                },
            ) => {
                signature
                    .get_or_insert_with(String::new)
                    .push_str(&fragment);
            }
            (Some(ResponseBlock::ToolUse { .. }), SseDelta::InputJsonDelta { partial_json }) => {
                self.tool_json.push_str(&partial_json);
            }
            (Some(_), SseDelta::Ignored) => {}
            _ => return Err(stream_protocol("delta does not match an open block")),
        }
        Ok(())
    }

    fn partial(self) -> Option<Box<AssistantTurn>> {
        let mut message = self.message?;
        message.content.extend(self.active);
        message.content.retain(|block| match block {
            ResponseBlock::Text { text } => !text.is_empty(),
            ResponseBlock::Thinking { thinking, .. } => !thinking.is_empty(),
            ResponseBlock::RedactedThinking { .. } => true,
            ResponseBlock::ToolUse { .. } => false,
        });
        (!message.content.is_empty()).then(|| Box::new(map_response(message).0))
    }
}

fn emit_block_start(block: &ResponseBlock, on_delta: &(dyn Fn(StreamDelta) + Send + Sync)) {
    match block {
        ResponseBlock::Text { text } if !text.is_empty() => {
            on_delta(StreamDelta::Text(text.clone()));
        }
        ResponseBlock::Thinking { thinking, .. } if !thinking.is_empty() => {
            on_delta(StreamDelta::Reasoning(thinking.clone()));
        }
        _ => {}
    }
}

fn stream_protocol(message: impl std::fmt::Display) -> BackendError {
    BackendError::Protocol {
        message: format!("Anthropic stream: {message}"),
        raw: None,
    }
}

// ============================================================================
// Error mapping
// ============================================================================

#[derive(Deserialize)]
struct ErrorBody {
    error: ErrorInner,
}

#[derive(Deserialize)]
struct ErrorInner {
    #[serde(rename = "type", default)]
    error_type: String,
    #[serde(default)]
    message: String,
}

/// Reqwest's pre-response errors (connect refused, DNS, timeout, …) → the
/// transient bucket the loop knows how to retry.
fn map_reqwest_error(e: &reqwest::Error) -> BackendError {
    classify_transport_error(e.is_timeout())
}

fn classify_transport_error(is_timeout: bool) -> BackendError {
    let kind = if is_timeout {
        TransientKind::Timeout
    } else {
        // is_connect / is_request / is_body / is_decode all collapse to a
        // network-class transient: from the loop's perspective the request
        // never produced a usable response, and retrying is the right shape.
        TransientKind::Network
    };
    BackendError::Transient {
        kind,
        retry_after: None,
    }
}

/// Translate a non-2xx response into the appropriate [`BackendError`].
fn map_error_status(
    status: StatusCode,
    body_text: &str,
    retry_after: Option<Duration>,
) -> BackendError {
    let parsed: Option<ErrorBody> = serde_json::from_str(body_text).ok();
    let message = parsed
        .as_ref()
        .map(|e| e.error.message.clone())
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| body_text.to_string());
    let error_type = parsed
        .as_ref()
        .map(|e| e.error.error_type.as_str())
        .unwrap_or_default();

    // Model-not-found is type-tagged regardless of whether the provider
    // returned 400 or 404 in a given moment, so check the tag first.
    if error_type == "not_found_error" {
        return BackendError::Terminal {
            kind: TerminalKind::UnknownModel,
            message,
        };
    }

    match status.as_u16() {
        429 => BackendError::Transient {
            kind: TransientKind::RateLimit,
            retry_after,
        },
        529 => BackendError::Transient {
            kind: TransientKind::Overloaded,
            retry_after,
        },
        401 | 403 => BackendError::Terminal {
            kind: TerminalKind::Auth,
            message,
        },
        400 => classify_bad_request(&message),
        404 => BackendError::Terminal {
            kind: TerminalKind::UnknownModel,
            message,
        },
        s if (500..600).contains(&s) => BackendError::Transient {
            kind: TransientKind::ServerError,
            retry_after,
        },
        _ => BackendError::Terminal {
            kind: TerminalKind::Other,
            message,
        },
    }
}

/// 400-class disambiguation: context-length overflow vs. a generic bad
/// request. Anthropic's "prompt is too long" / "exceeds the context window"
/// signals come through as 400s with a textual message; the loop needs the
/// distinct [`BackendError::ContextLengthExceeded`] variant so it knows to
/// prune/compact before retrying (the backend never decides that itself).
fn classify_bad_request(message: &str) -> BackendError {
    let lower = message.to_lowercase();
    let is_context_overflow = lower.contains("prompt is too long")
        || lower.contains("context length")
        || lower.contains("context window")
        || lower.contains("exceeds the context")
        || lower.contains("maximum context")
        || (lower.contains("token") && (lower.contains("exceed") || lower.contains("too many")));

    if is_context_overflow {
        BackendError::ContextLengthExceeded
    } else {
        BackendError::Terminal {
            kind: TerminalKind::BadRequest,
            message: message.to_string(),
        }
    }
}

/// Parse a `Retry-After` header value as an integer-seconds duration.
/// HTTP-date forms are not supported — Anthropic emits seconds in practice;
/// anything else maps to `None` and the loop falls back to its own backoff.
fn parse_retry_after(header: Option<&reqwest::header::HeaderValue>) -> Option<Duration> {
    header
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(Duration::from_secs)
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::{
        AnthropicBackend, SseFraming, StreamAssembly, build_request_body, classify_bad_request,
        classify_transport_error, map_response, map_stop_reason, output_cap_for_model,
        parse_retry_after,
    };
    use crate::model::{
        BackendError, CancelSignal, ContentBlock, DEFAULT_MAX_TOKENS, Effort, MaxTokensSource,
        Message, ModelBackend, OutputCapResolution, SamplingParams, StopReason, StreamDelta,
        TerminalKind, ToolCallRequest, TransientKind, TurnRequest, UserBlock,
    };
    use reqwest::header::HeaderValue;
    use serde_json::{Value, json};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    const STREAM_START: &str = r#"{"type":"message_start","message":{"id":"stream-id","content":[],"usage":{"input_tokens":7,"output_tokens":1,"cache_read_input_tokens":3,"cache_creation_input_tokens":4}}}"#;
    const STREAM_STOP: &str = r#"{"type":"message_stop"}"#;
    const BUFFERED: &str = r#"{"content":[],"usage":{"input_tokens":7,"output_tokens":1}}"#;
    const THINK_START: &str = r#"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}"#;
    const THINK_DELTA: &str = r#"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}"#;
    const SIGNATURE: &str = r#"{"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"signed"}}"#;
    const THINK_STOP: &str = r#"{"type":"content_block_stop","index":0}"#;
    const REDACTED_DATA: &str = "opaque+/=\\sample";
    const REDACTED_START: &str = r#"{"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque+/=\\sample"}}"#;
    const REDACTED_STOP: &str = r#"{"type":"content_block_stop","index":1}"#;
    const TEXT_START: &str =
        r#"{"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}"#;
    const TEXT_DELTA: &str =
        r#"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"🍵"}}"#;
    const TEXT_STOP: &str = r#"{"type":"content_block_stop","index":1}"#;
    const TOOL_START: &str = r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"call-a","name":"search","input":{}}}"#;
    const STREAM_PREFIX: &[&str] = &[
        STREAM_START,
        THINK_START,
        THINK_DELTA,
        SIGNATURE,
        THINK_STOP,
        TEXT_START,
        TEXT_DELTA,
    ];

    fn sse(events: &[&str]) -> String {
        let mut wire = String::new();
        for event in events {
            wire.push_str("data: ");
            wire.push_str(event);
            wire.push_str("\n\n");
        }
        wire
    }

    fn stream_request(params: &SamplingParams) -> TurnRequest<'_> {
        TurnRequest {
            system: None,
            messages: &[],
            tools: &[],
            params,
        }
    }

    fn mock_backend(server: &MockServer) -> AnthropicBackend {
        AnthropicBackend::new("claude-sonnet-5", "test-key").with_base_url(server.uri())
    }

    fn stream_reply(body: String) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
    }

    fn redacted_reasoning() -> ContentBlock {
        ContentBlock::Reasoning {
            text: String::new(),
            opaque: Some(format!("anthropic-redacted:{REDACTED_DATA}")),
        }
    }

    #[tokio::test]
    async fn redacted_thinking_round_trips_in_order() {
        let server = MockServer::start().await;
        let thinking = json!({"type":"thinking","thinking":"plan","signature":"signed"});
        let redacted = json!({"type":"redacted_thinking","data":REDACTED_DATA});
        let tool = json!({"type":"tool_use","id":"call-a","name":"search","input":{}});
        let body = json!({
            "content":[thinking, redacted, tool],
            "stop_reason":"tool_use",
            "usage":{"input_tokens":7,"output_tokens":1}
        });
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(move |req: &Request| {
                if req.body_json::<Value>().unwrap()["stream"] == true {
                    stream_reply(sse(&[
                        STREAM_START,
                        THINK_START,
                        THINK_DELTA,
                        SIGNATURE,
                        THINK_STOP,
                        REDACTED_START,
                        REDACTED_STOP,
                        TOOL_START,
                        r#"{"type":"content_block_stop","index":2}"#,
                        r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":1}}"#,
                        STREAM_STOP,
                    ]))
                } else {
                    ResponseTemplate::new(200).set_body_json(&body)
                }
            })
            .expect(3)
            .mount(&server)
            .await;

        let backend = mock_backend(&server);
        let p = params();
        let initial = [Message::User {
            content: vec![UserBlock::Text("Search".into())],
        }];
        let mut req = TurnRequest {
            messages: &initial,
            ..stream_request(&p)
        };
        let buffered = backend.turn(&req).await.unwrap();
        assert_eq!(
            buffered.content,
            [
                ContentBlock::Reasoning {
                    text: "plan".into(),
                    opaque: Some("signed".into()),
                },
                redacted_reasoning(),
                ContentBlock::ToolCall(ToolCallRequest {
                    id: "call-a".into(),
                    name: "search".into(),
                    input: json!({}),
                }),
            ]
        );
        let deltas = std::sync::Mutex::new(Vec::new());
        let streamed = backend
            .turn_stream(&req, &|delta| deltas.lock().unwrap().push(delta), None)
            .await
            .unwrap();
        assert_eq!(streamed.content, buffered.content);
        assert_eq!(
            deltas.into_inner().unwrap(),
            [StreamDelta::Reasoning("plan".into())]
        );

        let history = [
            initial[0].clone(),
            streamed.into(),
            Message::User {
                content: vec![UserBlock::ToolResult {
                    call_id: "call-a".into(),
                    content: "result".into(),
                    is_error: false,
                    images: vec![],
                    documents: vec![],
                }],
            },
        ];
        req.messages = &history;
        backend.turn(&req).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let replay = requests[2].body_json::<Value>().unwrap();
        let mut cached_tool = tool;
        cached_tool["cache_control"] = json!({"type":"ephemeral"});
        assert_eq!(
            replay["messages"][1]["content"],
            json!([thinking, redacted, cached_tool])
        );
        assert_eq!(replay["messages"][2]["content"][0]["tool_use_id"], "call-a");
    }

    #[test]
    fn redacted_thinking_skips_cache_breakpoint() {
        let p = params();
        let messages = [Message::Assistant {
            content: vec![ContentBlock::Text("text".into()), redacted_reasoning()],
        }];
        let req = TurnRequest {
            messages: &messages,
            ..stream_request(&p)
        };
        let body = serde_json::to_value(build_request_body("m", &req, None)).unwrap();
        assert_eq!(
            body["messages"][0]["content"],
            json!([
                {"type":"text","text":"text","cache_control":{"type":"ephemeral"}},
                {"type":"redacted_thinking","data":REDACTED_DATA}
            ])
        );
    }

    #[test]
    fn stable_breakpoint_skips_trailing_thinking() {
        let p = params();
        let thinking = ContentBlock::Reasoning {
            text: "plan".into(),
            opaque: Some("signature".into()),
        };
        let wire_thinking = json!({"type":"thinking","thinking":"plan","signature":"signature"});
        for (assistant_content, expected_content) in [
            (vec![thinking.clone()], json!([wire_thinking])),
            (
                vec![redacted_reasoning()],
                json!([{"type":"redacted_thinking","data":REDACTED_DATA}]),
            ),
            (
                vec![ContentBlock::Text("answer".into()), thinking],
                json!([
                    {"type":"text","text":"answer","cache_control":{"type":"ephemeral"}},
                    wire_thinking
                ]),
            ),
        ] {
            let messages = [
                Message::User {
                    content: vec![UserBlock::Text("question".into())],
                },
                Message::Assistant {
                    content: assistant_content,
                },
                Message::User {
                    content: vec![UserBlock::Text("follow-up".into())],
                },
            ];
            let req = TurnRequest {
                messages: &messages,
                ..stream_request(&p)
            };
            let body = serde_json::to_value(build_request_body("m", &req, None)).unwrap();
            assert_eq!(
                body["messages"],
                json!([
                    {"role":"user","content":[{"type":"text","text":"question"}]},
                    {"role":"assistant","content":expected_content},
                    {"role":"user","content":[
                        {"type":"text","text":"follow-up","cache_control":{"type":"ephemeral"}}
                    ]}
                ])
            );
        }
    }

    #[test]
    fn cancelled_turn_keeps_open_and_completed_redacted_thinking() {
        let events = [
            STREAM_START,
            THINK_START,
            THINK_STOP,
            REDACTED_START,
            REDACTED_STOP,
        ];
        for event_count in [4, 5] {
            let mut assembly = StreamAssembly::default();
            for event in &events[..event_count] {
                assembly
                    .apply(serde_json::from_str(event).unwrap(), &|delta| {
                        panic!("unexpected delta: {delta:?}");
                    })
                    .unwrap();
            }
            assert_eq!(assembly.partial().unwrap().content, [redacted_reasoning()]);
        }
    }

    #[tokio::test]
    async fn stream_and_buffered_requests_share_order_headers_breakpoints_and_effort() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(|req: &Request| {
                if req.body_json::<Value>().unwrap()["stream"] == true {
                    stream_reply(sse(&[
                        &STREAM_START.replace(r#""id":"stream-id","#, ""),
                        STREAM_STOP,
                    ]))
                } else {
                    ResponseTemplate::new(200).set_body_raw(BUFFERED, "application/json")
                }
            })
            .expect(6)
            .mount(&server)
            .await;

        let unset = mock_backend(&server);
        let configured = mock_backend(&server).with_effort(Effort::Max);
        let messages = [
            Message::User {
                content: vec![UserBlock::Text("first".into())],
            },
            Message::Assistant {
                content: vec![ContentBlock::Text("reply".into())],
            },
            Message::User {
                content: vec![UserBlock::Text("last".into())],
            },
        ];
        for (backend, effort) in [
            (&unset, None),
            (&configured, None),
            (&configured, Some(Effort::Low)),
        ] {
            let params = SamplingParams { effort, ..params() };
            let req = TurnRequest {
                system: Some("system"),
                messages: &messages,
                tools: &[json!({"name":"tool"})],
                params: &params,
            };
            backend.turn(&req).await.unwrap();
            backend.turn_stream(&req, &|_| {}, None).await.unwrap();
        }

        let requests = server.received_requests().await.unwrap();
        for (pair, effort) in requests
            .chunks_exact(2)
            .zip([None, Some("max"), Some("low")])
        {
            let buffered = std::str::from_utf8(&pair[0].body).unwrap();
            let streamed = std::str::from_utf8(&pair[1].body).unwrap();
            assert_eq!(
                streamed,
                format!("{},\"stream\":true}}", buffered.strip_suffix('}').unwrap())
            );
            for name in ["content-type", "x-api-key", "anthropic-version"] {
                assert_eq!(pair[0].headers[name], pair[1].headers[name]);
            }
            let body = pair[1].body_json::<Value>().unwrap();
            let ephemeral = json!({"type":"ephemeral"});
            assert_eq!(body["system"][0]["cache_control"], ephemeral);
            for index in [1, 2] {
                assert_eq!(
                    body["messages"][index]["content"][0]["cache_control"],
                    ephemeral
                );
            }
            assert!(
                body["messages"][0]["content"][0]
                    .get("cache_control")
                    .is_none()
            );
            assert_eq!(
                body.get("output_config").cloned(),
                effort.map(|effort| json!({"effort": effort}))
            );
        }
    }

    #[test]
    fn sse_frames_coalesced_and_fragmented_lf_and_crlf_identically() {
        let fixture = format!(
            ": comment\n\n{}event: ping\ndata: {{\"type\":\"ping\"}}\n\n: comment\n\n{}",
            sse(STREAM_PREFIX),
            sse(&[TEXT_STOP, STREAM_STOP])
        );
        for line_ending in ["\n", "\r\n"] {
            let fixture = fixture.replace('\n', line_ending);
            for size in [1, 2, fixture.len()] {
                let mut framing = SseFraming::default();
                let mut assembly = StreamAssembly::default();
                let deltas = std::sync::Mutex::new(Vec::new());
                let mut response = None;
                for chunk in fixture.as_bytes().chunks(size) {
                    for part in chunk.split_inclusive(|b| *b == b'\n') {
                        if let Some(event) = framing.push(part).unwrap() {
                            response = assembly
                                .apply(event, &|delta| deltas.lock().unwrap().push(delta))
                                .unwrap();
                        }
                    }
                }
                assert!(response.is_some());
                assert_eq!(deltas.into_inner().unwrap(), expected_deltas());
            }
        }
    }

    fn expected_deltas() -> [StreamDelta; 2] {
        [
            StreamDelta::Reasoning("plan".into()),
            StreamDelta::Text("🍵".into()),
        ]
    }

    #[tokio::test]
    async fn streamed_content_and_metadata_match_buffered_mapping() {
        for diagnostics in [
            None,
            Some(
                json!({"cache_miss_reason":{"type":"model_changed","cache_missed_input_tokens":9}}),
            ),
            Some(json!("unexpected diagnostics")),
        ] {
            let server = MockServer::start().await;
            let mut update = json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":12}});
            if let Some(raw) = &diagnostics {
                update["diagnostics"] = raw.clone();
            }
            let body = sse(STREAM_PREFIX)
                + &sse(&[
                    TEXT_STOP,
                    TOOL_START,
                    r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"q\":"}}"#,
                    r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"1}"}}"#,
                    r#"{"type":"content_block_stop","index":2}"#,
                    r#"{"type":"content_block_start","index":3,"content_block":{"type":"tool_use","id":"call-b","name":"finish","input":{}}}"#,
                    r#"{"type":"content_block_stop","index":3}"#,
                    r#"{"type":"message_delta","delta":{"stop_reason":null},"usage":{"output_tokens":5}}"#,
                    &update.to_string(),
                    STREAM_STOP,
                ]);
            Mock::given(method("POST"))
                .and(path("/v1/messages"))
                .respond_with(stream_reply(body))
                .expect(1)
                .mount(&server)
                .await;

            let expected = map_response(serde_json::from_value(json!({
                "content":[
                    {"type":"thinking","thinking":"plan","signature":"signed"},
                    {"type":"text","text":"🍵"},
                    {"type":"tool_use","id":"call-a","name":"search","input":{"q":1}},
                    {"type":"tool_use","id":"call-b","name":"finish","input":{}}
                ],
                "stop_reason":"tool_use",
                "usage":{"input_tokens":7,"output_tokens":12,"cache_read_input_tokens":3,"cache_creation_input_tokens":4},
                "diagnostics":diagnostics
            })).unwrap()).0;
            let deltas = std::sync::Mutex::new(Vec::new());
            let actual = mock_backend(&server)
                .turn_stream(
                    &stream_request(&params()),
                    &|delta| deltas.lock().unwrap().push(delta),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(actual, expected);
            assert_eq!(deltas.into_inner().unwrap(), expected_deltas());
        }
    }

    #[tokio::test]
    async fn stream_rejects_malformed_events_and_truncation() {
        let bad_tool = sse(STREAM_PREFIX)
            + &sse(&[
                TEXT_STOP,
                TOOL_START,
                r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{"}}"#,
                r#"{"type":"content_block_stop","index":2}"#,
                STREAM_STOP,
            ]);
        for body in [
            sse(&[STREAM_START, "{", STREAM_STOP]),
            bad_tool,
            sse(&[STREAM_START, TEXT_START, STREAM_STOP]),
            sse(&[STREAM_START, THINK_START, STREAM_STOP]),
            sse(&[STREAM_START, THINK_STOP, STREAM_STOP]),
            sse(&[STREAM_START, THINK_START, TEXT_DELTA, STREAM_STOP]),
            sse(&[
                STREAM_START,
                THINK_START,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"bad"}}"#,
                STREAM_STOP,
            ]),
            sse(&[
                STREAM_START,
                THINK_START,
                r#"{"type":"content_block_delta","index":0,"delta":{"type":"future_delta"}}"#,
                THINK_STOP,
            ]),
            sse(&[STREAM_START, STREAM_START, STREAM_STOP]),
            sse(&[STREAM_STOP]),
            sse(&[STREAM_START]),
            sse(&[
                STREAM_START,
                r#"{"type":"error","error":{"type":"overloaded_error"}}"#,
                STREAM_STOP,
            ]),
            sse(&[STREAM_START]) + "event: error\ndata: {}\n\n",
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .respond_with(stream_reply(body))
                .mount(&server)
                .await;
            let err = mock_backend(&server)
                .turn_stream(&stream_request(&params()), &|_| {}, None)
                .await
                .unwrap_err();
            assert!(matches!(err, BackendError::Protocol { .. }), "{err:?}");
        }
    }

    #[tokio::test]
    async fn stream_classifies_http_errors_before_sse_parsing() {
        let server = MockServer::start().await;
        for status in [401, 429] {
            server.reset().await;
            Mock::given(method("POST"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .insert_header("retry-after", "7")
                        .set_body_string("not SSE"),
                )
                .expect(1)
                .mount(&server)
                .await;
            let err = mock_backend(&server)
                .turn_stream(
                    &stream_request(&params()),
                    &|_| panic!("unexpected delta"),
                    None,
                )
                .await
                .unwrap_err();
            if status == 401 {
                assert!(matches!(
                    err,
                    BackendError::Terminal {
                        kind: TerminalKind::Auth,
                        ..
                    }
                ));
            } else {
                assert!(
                    matches!(err, BackendError::Transient { kind: TransientKind::RateLimit, retry_after: Some(delay) } if delay == Duration::from_secs(7))
                );
            }
        }
    }

    #[tokio::test]
    async fn pre_cancelled_stream_sends_no_request() {
        let server = MockServer::start().await;
        let signal = CancelSignal::new();
        signal.cancel();
        let err = mock_backend(&server)
            .turn_stream(
                &stream_request(&params()),
                &|_| panic!("unexpected delta"),
                Some(&signal),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, BackendError::Cancelled { partial: None }));
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    // HTTP/1.1 chunked framing lets the test pause the response after an
    // exact prefix without closing the socket or faking an EOF.
    async fn send_sse_chunk(socket: &mut tokio::net::TcpStream, body: &str) {
        socket
            .write_all(format!("{:x}\r\n{body}\r\n", body.len()).as_bytes())
            .await
            .unwrap();
    }

    async fn accept_request(listener: &tokio::net::TcpListener) -> tokio::net::TcpStream {
        let (mut socket, _) = listener.accept().await.unwrap();
        // These fixtures send a small request. Drain its full Content-Length
        // before probing the socket for disconnect on cancellation.
        let mut request = Vec::new();
        loop {
            assert_ne!(socket.read_buf(&mut request).await.unwrap(), 0);
            if let Some(end) = request.windows(4).position(|bytes| bytes == b"\r\n\r\n") {
                let head = std::str::from_utf8(&request[..end])
                    .unwrap()
                    .to_ascii_lowercase();
                let len: usize = head
                    .lines()
                    .find_map(|line| line.strip_prefix("content-length: "))
                    .unwrap()
                    .parse()
                    .unwrap();
                if request.len() >= end + 4 + len {
                    return socket;
                }
            }
        }
    }

    const CHUNKED_HEADERS: &[u8] =
        b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n";

    #[tokio::test]
    async fn deltas_arrive_before_message_stop_with_no_replay() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let backend = AnthropicBackend::new("m", "key")
            .with_base_url(format!("http://{}", listener.local_addr().unwrap()));
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let server = async {
            let mut socket = accept_request(&listener).await;
            socket.write_all(CHUNKED_HEADERS).await.unwrap();
            send_sse_chunk(
                &mut socket,
                &(sse(STREAM_PREFIX)
                    + &sse(&[
                        TEXT_STOP,
                        TOOL_START,
                        r#"{"type":"content_block_stop","index":2}"#,
                    ])),
            )
            .await;
            for delta in expected_deltas() {
                assert_eq!(rx.recv().await, Some(delta));
            }
            send_sse_chunk(&mut socket, &sse(&[STREAM_STOP])).await;
            socket.write_all(b"0\r\n\r\n").await.unwrap();
        };
        let callback = |delta| tx.send(delta).unwrap();
        let p = params();
        let req = stream_request(&p);
        let draw = backend.turn_stream(&req, &callback, None);
        let (result, ()) =
            tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(draw, server) })
                .await
                .unwrap();
        assert_eq!(result.unwrap().content.len(), 3);
        assert!(
            rx.try_recv().is_err(),
            "the completed turn must not replay deltas"
        );
    }

    #[tokio::test]
    async fn cancellation_interrupts_withheld_headers_and_withheld_chunks() {
        for send_prefix in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let backend = AnthropicBackend::new("m", "key")
                .with_base_url(format!("http://{}", listener.local_addr().unwrap()));
            let signal = CancelSignal::new();
            let (seen, mut deltas) = tokio::sync::mpsc::unbounded_channel();
            let server = async {
                let mut socket = accept_request(&listener).await;
                if send_prefix {
                    socket.write_all(CHUNKED_HEADERS).await.unwrap();
                    send_sse_chunk(&mut socket, &sse(STREAM_PREFIX)).await;
                    for expected in expected_deltas() {
                        assert_eq!(deltas.recv().await, Some(expected));
                    }
                }
                signal.cancel();
                assert_eq!(
                    socket.read(&mut [0]).await.unwrap(),
                    0,
                    "cancel drops the in-flight request"
                );
                assert!(
                    tokio::time::timeout(Duration::from_millis(50), listener.accept())
                        .await
                        .is_err(),
                    "no retry"
                );
            };
            let callback = |delta| seen.send(delta).unwrap();
            let p = params();
            let req = stream_request(&p);
            let draw = backend.turn_stream(&req, &callback, Some(&signal));
            let (result, ()) =
                tokio::time::timeout(Duration::from_secs(5), async { tokio::join!(draw, server) })
                    .await
                    .unwrap();
            if send_prefix {
                assert_cancelled_prefix(result.unwrap_err());
            } else {
                assert!(matches!(
                    result,
                    Err(BackendError::Cancelled { partial: None })
                ));
            }
        }
    }

    fn assert_cancelled_prefix(error: BackendError) {
        let BackendError::Cancelled {
            partial: Some(partial),
        } = error
        else {
            panic!("expected partial cancellation, got {error:?}");
        };
        assert_eq!(
            partial.content,
            [
                ContentBlock::Reasoning {
                    text: "plan".into(),
                    opaque: Some("signed".into())
                },
                ContentBlock::Text("🍵".into()),
            ]
        );
    }

    #[tokio::test]
    async fn previous_id_survives_stream_errors_eof_and_callback_cancel_across_modes() {
        let server = MockServer::start().await;
        let backend = mock_backend(&server);
        let req_params = params();
        let req = stream_request(&req_params);
        let initial = BUFFERED.replacen('{', r#"{"id":"buffered-id","#, 1);
        let idless_start = STREAM_START.replace(r#""id":"stream-id","#, "");
        let cancelled = sse(STREAM_PREFIX) + &sse(&[TEXT_DELTA, TEXT_STOP, STREAM_STOP]);
        let cases = [
            (
                false,
                ResponseTemplate::new(200).set_body_string(initial),
                None,
            ),
            (
                true,
                stream_reply(sse(&[STREAM_START, STREAM_STOP])),
                Some("buffered-id"),
            ),
            (
                false,
                ResponseTemplate::new(200).set_body_string(BUFFERED),
                Some("stream-id"),
            ),
            (
                true,
                stream_reply(sse(&[&idless_start, STREAM_STOP])),
                Some("stream-id"),
            ),
            (
                true,
                stream_reply(sse(&[&STREAM_START.replace("stream-id", "truncated")])),
                Some("stream-id"),
            ),
            (
                true,
                stream_reply(sse(&[
                    &STREAM_START.replace("stream-id", "error"),
                    r#"{"type":"error"}"#,
                ])),
                Some("stream-id"),
            ),
            (
                true,
                stream_reply(cancelled.replace("stream-id", "cancelled")),
                Some("stream-id"),
            ),
            (
                false,
                ResponseTemplate::new(200).set_body_string(BUFFERED),
                Some("stream-id"),
            ),
        ];
        for (step, (stream, reply, expected_id)) in cases.into_iter().enumerate() {
            server.reset().await;
            Mock::given(method("POST"))
                .respond_with(reply)
                .expect(1)
                .mount(&server)
                .await;
            if stream {
                let signal = CancelSignal::new();
                let deltas = std::sync::Mutex::new(Vec::new());
                let result = backend
                    .turn_stream(
                        &req,
                        &|delta| {
                            if matches!(delta, StreamDelta::Text(_)) {
                                signal.cancel();
                            }
                            deltas.lock().unwrap().push(delta);
                        },
                        Some(&signal),
                    )
                    .await;
                match step {
                    4 | 5 => assert!(matches!(result, Err(BackendError::Protocol { .. }))),
                    6 => {
                        assert_cancelled_prefix(result.unwrap_err());
                        assert_eq!(deltas.into_inner().unwrap(), expected_deltas());
                    }
                    _ => {
                        result.unwrap();
                    }
                }
            } else {
                backend.turn(&req).await.unwrap();
            }
            let received = server.received_requests().await.unwrap();
            assert_eq!(received.len(), 1);
            assert_eq!(
                received[0].body_json::<Value>().unwrap()["diagnostics"]["previous_message_id"],
                json!(expected_id),
                "step {step}"
            );
        }
    }

    // ---- output cap: the published per-model table -------------------------

    /// All five arms of the table, pinned — including the `None` arm an
    /// unmapped model id falls into.
    #[test]
    fn output_cap_for_model_pins_every_arm() {
        assert_eq!(output_cap_for_model("claude-haiku-4-5"), Some(64_000));
        assert_eq!(
            output_cap_for_model("claude-haiku-4-5-20251001"),
            Some(64_000)
        );
        assert_eq!(output_cap_for_model("claude-haiku-5-5"), Some(128_000));
        assert_eq!(
            output_cap_for_model("claude-haiku-5-5-20261001"),
            Some(128_000)
        );
        assert_eq!(output_cap_for_model("claude-sonnet-5"), Some(128_000));
        assert_eq!(output_cap_for_model("claude-sonnet-5-5"), Some(128_000));
        assert_eq!(
            output_cap_for_model("claude-sonnet-5-5-20261001"),
            Some(128_000)
        );
        assert_eq!(output_cap_for_model("claude-opus-4-8"), Some(128_000));
        assert_eq!(
            output_cap_for_model("claude-opus-4-8-20260601"),
            Some(128_000)
        );
        assert_eq!(output_cap_for_model("claude-opus-5"), Some(128_000));
        assert_eq!(output_cap_for_model("claude-opus-5-5"), Some(128_000));
        assert_eq!(
            output_cap_for_model("claude-opus-5-5-20261001"),
            Some(128_000)
        );
        assert_eq!(output_cap_for_model("claude-3-opus"), None);
    }

    /// The backend resolves from the table with source `Table`; an unknown
    /// model id (constructible — Anthropic validates nothing at
    /// construction) takes the fallback. The prompt size is ignored: a
    /// published limit does not depend on it.
    #[test]
    fn anthropic_backend_output_cap_uses_the_table() {
        for (model, cap) in [
            ("claude-haiku-4-5", 64_000),
            ("claude-sonnet-5", 128_000),
            ("claude-opus-4-8", 128_000),
            ("claude-opus-5", 128_000),
        ] {
            assert_eq!(
                AnthropicBackend::new(model, "k").output_cap(Some(46_004)),
                OutputCapResolution {
                    max_tokens: cap,
                    source: MaxTokensSource::Table,
                },
                "{model} must resolve its published cap, prompt size ignored"
            );
        }
        assert_eq!(
            AnthropicBackend::new("claude-3-opus", "k").output_cap(None),
            OutputCapResolution {
                max_tokens: DEFAULT_MAX_TOKENS,
                source: MaxTokensSource::Fallback,
            },
            "an unmapped model id falls back, it does not guess"
        );
    }

    // ---- small helpers -----------------------------------------------------

    fn params() -> SamplingParams {
        SamplingParams {
            max_tokens: 1024,
            temperature: Some(0.0),
            stop_sequences: vec!["STOP".to_string()],
            effort: None,
        }
    }

    fn user_hi() -> Vec<Message> {
        vec![Message::User {
            content: vec![UserBlock::Text("hi".to_string())],
        }]
    }

    async fn mount_success(server: &MockServer, body: &str) {
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(server)
            .await;
    }

    #[test]
    fn transport_error_classification_covers_timeout_and_network() {
        assert!(matches!(
            classify_transport_error(true),
            BackendError::Transient {
                kind: TransientKind::Timeout,
                ..
            }
        ));
        assert!(matches!(
            classify_transport_error(false),
            BackendError::Transient {
                kind: TransientKind::Network,
                ..
            }
        ));
    }

    /// The hung-connection guard, forced explicitly: a loopback listener that
    /// accepts ONE connection and then holds it forever — no byte sent, no
    /// close. With a 1 s read timeout injected, the call must fail with a
    /// retryable `Transient { Timeout }` instead of hanging until an
    /// unattended loop is killed externally.
    #[tokio::test]
    async fn read_timeout_maps_to_transient_timeout() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let (stream, _addr) = listener.accept().await.expect("accept");
            // Park on a never-completing future: if this task's body ever
            // RETURNED, the local `stream` would drop and the connection
            // would close — holding it is the whole point.
            let _held_forever = stream; // never read, never written, never closed
            std::future::pending::<()>().await;
        });
        let backend = AnthropicBackend::new("claude-haiku-4-5", "test-key")
            .with_base_url(format!("http://{addr}"))
            .with_read_timeout(std::time::Duration::from_secs(1));
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(std::time::Duration::from_secs(5), backend.turn(&req))
            .await
            .expect("the read timeout must fire before the 5 s outer bound")
            .expect_err("a held-forever connection must not produce a turn");
        assert!(err.is_retryable());
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::Timeout,
                retry_after: None
            }
        ));
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "the guard must fail fast, not sit on the socket"
        );
    }

    // ---- (a) happy path: text + tool_use ----------------------------------

    #[tokio::test]
    async fn maps_text_and_tool_use_response_to_assistant_turn() {
        let server = MockServer::start().await;
        let body = json!({
            "content": [
                {"type": "text", "text": "thinking out loud"},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "read_file",
                    "input": {"path": "src/lib.rs"}
                }
            ],
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 42,
                "output_tokens": 7,
                "cache_read_input_tokens": 16,
                "cache_creation_input_tokens": 4
            }
        })
        .to_string();
        mount_success(&server, &body).await;

        let backend =
            AnthropicBackend::new("claude-sonnet-5", "sk-test").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: Some("be helpful"),
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "thinking out loud");
        assert!(matches!(turn.stop_reason, StopReason::ToolUse));
        let calls = turn.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "toolu_01");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].input, json!({"path": "src/lib.rs"}));
        assert_eq!(turn.usage.input_tokens, 42);
        assert_eq!(turn.usage.output_tokens, 7);
        assert_eq!(turn.usage.cache_read_tokens, Some(16));
        assert_eq!(turn.usage.cache_write_tokens, Some(4));
        assert_eq!(turn.usage.reasoning_tokens, None);
    }

    // ---- thinking block round-trip on the response side -------------------

    #[tokio::test]
    async fn maps_thinking_block_to_reasoning_with_signature() {
        let server = MockServer::start().await;
        let body = json!({
            "content": [
                {"type": "thinking", "thinking": "let me think", "signature": "sig-xyz"}
            ],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
        .to_string();
        mount_success(&server, &body).await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.content.len(), 1);
        match &turn.content[0] {
            ContentBlock::Reasoning { text, opaque } => {
                assert_eq!(text, "let me think");
                assert_eq!(opaque.as_deref(), Some("sig-xyz"));
            }
            _ => panic!("expected Reasoning block"),
        }
        assert!(matches!(turn.stop_reason, StopReason::EndTurn));
    }

    // ---- (b) 429 → Transient{RateLimit} with parsed retry-after -----------

    #[tokio::test]
    async fn maps_429_to_transient_rate_limit_with_retry_after() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(429)
                    .insert_header("retry-after", "5")
                    .set_body_string(
                        r#"{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}"#,
                    ),
            )
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(err.is_retryable(), "rate-limit must be retryable");
        match err {
            BackendError::Transient { kind, retry_after } => {
                assert_eq!(kind, TransientKind::RateLimit);
                assert_eq!(retry_after, Some(Duration::from_secs(5)));
            }
            other => panic!("expected Transient, got {other:?}"),
        }
    }

    // ---- (c) 401 → Terminal{Auth} -----------------------------------------

    #[tokio::test]
    async fn maps_401_to_terminal_auth() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(401).set_body_string(
                r#"{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(!err.is_retryable());
        match err {
            BackendError::Terminal { kind, message } => {
                assert_eq!(kind, TerminalKind::Auth);
                assert!(message.contains("invalid x-api-key"));
            }
            other => panic!("expected Terminal{{Auth}}, got {other:?}"),
        }
    }

    // ---- (d) malformed body → Protocol ------------------------------------

    #[tokio::test]
    async fn maps_malformed_success_body_to_protocol_error() {
        let server = MockServer::start().await;
        // 200 with a body that doesn't match ResponseBody.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not even json"))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let err = backend.turn(&req).await.expect_err("must fail");
        match err {
            BackendError::Protocol { message, raw } => {
                assert!(message.contains("not parseable"));
                assert_eq!(raw.as_deref(), Some("not even json"));
            }
            other => panic!("expected Protocol, got {other:?}"),
        }
    }

    // ---- (e) request-shape: capture outgoing body and assert fields -------

    // The request-shape test is intentionally exhaustive: it captures one
    // outgoing body and asserts headers + every top-level field's order +
    // every block-mapping rule in one place. Splitting it would dilute that
    // single source-of-truth, so accept the line count.
    #[allow(clippy::too_many_lines)]
    #[tokio::test]
    async fn outgoing_request_body_has_expected_shape_and_field_order() {
        let server = MockServer::start().await;
        // A minimal success body so we get past the response parse and can
        // inspect the captured request.
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages = vec![
            Message::User {
                content: vec![
                    UserBlock::Text("hello".to_string()),
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "toolu_prev".to_string(),
                        content: "ok".to_string(),
                        is_error: false,
                        images: Vec::new(),
                    },
                ],
            },
            Message::Assistant {
                content: vec![
                    ContentBlock::Text("ack".to_string()),
                    ContentBlock::ToolCall(ToolCallRequest {
                        id: "toolu_curr".to_string(),
                        name: "echo".to_string(),
                        input: json!({"x": 1}),
                    }),
                    // No opaque signature → must NOT appear on the wire.
                    ContentBlock::Reasoning {
                        text: "internal".to_string(),
                        opaque: None,
                    },
                    // With a signature → must appear as a thinking block.
                    ContentBlock::Reasoning {
                        text: "trace".to_string(),
                        opaque: Some("sig-1".to_string()),
                    },
                ],
            },
        ];
        let tools: Vec<Value> = vec![json!({
            "name": "echo",
            "description": "echoes input back",
            "input_schema": {"type": "object"}
        })];
        let p = SamplingParams {
            max_tokens: 512,
            temperature: Some(0.3),
            stop_sequences: vec!["END".to_string()],
            effort: None,
        };
        let req = TurnRequest {
            system: Some("you are a harness"),
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let backend =
            AnthropicBackend::new("claude-sonnet-5", "sk-test").with_base_url(server.uri());
        backend.turn(&req).await.expect("turn ok");

        let received = server.received_requests().await.expect("requests captured");
        assert_eq!(received.len(), 1);
        let r: &Request = &received[0];

        // Headers were set.
        assert_eq!(
            r.headers
                .get("x-api-key")
                .map(HeaderValue::to_str)
                .and_then(Result::ok),
            Some("sk-test")
        );
        assert_eq!(
            r.headers
                .get("anthropic-version")
                .map(HeaderValue::to_str)
                .and_then(Result::ok),
            Some("2023-06-01")
        );

        let body_text = std::str::from_utf8(&r.body).expect("utf-8 body");

        // Deterministic top-level field order — the prompt-cache pin.
        let model_idx = body_text.find("\"model\"").expect("model present");
        let max_tokens_idx = body_text
            .find("\"max_tokens\"")
            .expect("max_tokens present");
        let temperature_idx = body_text
            .find("\"temperature\"")
            .expect("temperature present");
        let stop_seqs_idx = body_text
            .find("\"stop_sequences\"")
            .expect("stop_sequences present");
        let system_idx = body_text.find("\"system\"").expect("system present");
        let tools_idx = body_text.find("\"tools\"").expect("tools present");
        let messages_idx = body_text.find("\"messages\"").expect("messages present");
        // diagnostics is declared LAST — after all breakpoint-carrying
        // content — so it precedes no hashed prefix.
        let diagnostics_idx = body_text
            .find("\"diagnostics\"")
            .expect("diagnostics present");
        assert!(model_idx < max_tokens_idx);
        assert!(max_tokens_idx < temperature_idx);
        assert!(temperature_idx < stop_seqs_idx);
        assert!(stop_seqs_idx < system_idx);
        assert!(system_idx < tools_idx);
        assert!(tools_idx < messages_idx);
        assert!(diagnostics_idx > messages_idx);

        // Parsed-value spot checks.
        let parsed: Value = serde_json::from_str(body_text).expect("json");
        assert_eq!(parsed["model"], "claude-sonnet-5");
        assert_eq!(parsed["max_tokens"], 512);
        assert_eq!(parsed["temperature"], 0.3);
        assert_eq!(parsed["stop_sequences"], json!(["END"]));
        // system is now a one-element content-block array carrying the STATIC
        // cache breakpoint.
        assert_eq!(parsed["system"][0]["type"], "text");
        assert_eq!(parsed["system"][0]["text"], "you are a harness");
        assert_eq!(parsed["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(parsed["tools"][0]["name"], "echo");

        // Messages mapping.
        let msgs = parsed["messages"].as_array().expect("messages array");
        assert_eq!(msgs.len(), 2);

        // User message: text + tool_result, no role drift.
        assert_eq!(msgs[0]["role"], "user");
        let u_content = msgs[0]["content"].as_array().expect("user content");
        assert_eq!(u_content.len(), 2);
        assert_eq!(u_content[0]["type"], "text");
        assert_eq!(u_content[0]["text"], "hello");
        assert_eq!(u_content[1]["type"], "tool_result");
        assert_eq!(u_content[1]["tool_use_id"], "toolu_prev");
        assert_eq!(u_content[1]["content"], "ok");
        assert_eq!(u_content[1]["is_error"], false);

        // Assistant message: text + tool_use + thinking; the unsigned
        // Reasoning block was dropped.
        assert_eq!(msgs[1]["role"], "assistant");
        let a_content = msgs[1]["content"].as_array().expect("assistant content");
        assert_eq!(a_content.len(), 3, "unsigned Reasoning must be dropped");
        assert_eq!(a_content[0]["type"], "text");
        assert_eq!(a_content[0]["text"], "ack");
        assert_eq!(a_content[1]["type"], "tool_use");
        assert_eq!(a_content[1]["id"], "toolu_curr");
        assert_eq!(a_content[1]["name"], "echo");
        assert_eq!(a_content[1]["input"], json!({"x": 1}));
        assert_eq!(a_content[2]["type"], "thinking");
        assert_eq!(a_content[2]["thinking"], "trace");
        assert_eq!(a_content[2]["signature"], "sig-1");

        // ROLLING breakpoint: the last cacheable block of the assistant
        // message is the tool use before the trailing thinking block.
        assert_eq!(a_content[1]["cache_control"]["type"], "ephemeral");
        // STABLE breakpoint: the last content block of the PENULTIMATE
        // message — here the user message's tool_result. This is the one that
        // survives when the final message varies between sibling calls.
        assert_eq!(u_content[1]["cache_control"]["type"], "ephemeral");
        // No other block carries a breakpoint.
        assert_eq!(u_content[0]["cache_control"], Value::Null);
        assert_eq!(a_content[0]["cache_control"], Value::Null);
        assert_eq!(a_content[2]["cache_control"], Value::Null);
        // Budget: static system + stable penultimate + rolling last-block =
        // exactly 3, one under Anthropic's limit of four.
        let cc_count = body_text.matches("\"cache_control\"").count();
        assert_eq!(cc_count, 3, "expected exactly 3 cache_control breakpoints");
    }

    /// The shape somnus's rung 2 sends: N sibling calls over one injected
    /// loop-input, differing only in the final instruction. The breakpoint
    /// that matters is the one on the `tool_result`, because it is the last
    /// block BEFORE the part that varies — without it every cached prefix
    /// contains that call's own instruction and no sibling can ever read it.
    #[tokio::test]
    async fn sibling_calls_cache_the_prefix_that_ends_before_the_varying_tail() {
        let messages = vec![
            Message::Assistant {
                content: vec![ContentBlock::ToolCall(ToolCallRequest {
                    id: "somnus-loop-input-1".to_string(),
                    name: "load_loop_input".to_string(),
                    input: json!({"project_ref": "photoqueue"}),
                })],
            },
            Message::User {
                content: vec![UserBlock::ToolResult {
                    documents: Vec::new(),
                    call_id: "somnus-loop-input-1".to_string(),
                    content: "THE-STABLE-PAYLOAD".to_string(),
                    is_error: false,
                    images: Vec::new(),
                }],
            },
            Message::User {
                content: vec![UserBlock::Text("cluster one".to_string())],
            },
        ];
        let params = SamplingParams {
            max_tokens: 16,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let tools: Vec<Value> = Vec::new();
        let request = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &params,
        };
        let body = serde_json::to_value(build_request_body("claude-sonnet-5", &request, None))
            .expect("the body serializes");
        let msgs = body["messages"].as_array().expect("messages");

        // The tool_result — the last block before the varying instruction.
        assert_eq!(
            msgs[1]["content"][0]["cache_control"]["type"], "ephemeral",
            "the stable prefix must end at the tool_result"
        );
        // And the rolling breakpoint still lands on the instruction itself.
        assert_eq!(msgs[2]["content"][0]["cache_control"]["type"], "ephemeral");
        // No system block here, so exactly two.
        assert!(body.get("system").is_none() || body["system"].is_null());
        assert_eq!(
            serde_json::to_string(&body)
                .expect("body stringifies")
                .matches("\"cache_control\"")
                .count(),
            2
        );
    }

    // ---- request-shape: optional fields are omitted when absent -----------

    #[tokio::test]
    async fn outgoing_request_omits_optional_fields_when_unset() {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = SamplingParams {
            max_tokens: 16,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        backend.turn(&req).await.expect("turn ok");

        let received = server.received_requests().await.unwrap();
        let body_text = std::str::from_utf8(&received[0].body).unwrap();
        assert!(!body_text.contains("\"temperature\""));
        assert!(!body_text.contains("\"stop_sequences\""));
        assert!(!body_text.contains("\"system\""));
        assert!(!body_text.contains("\"tools\""));
        // Required fields still present.
        assert!(body_text.contains("\"model\""));
        assert!(body_text.contains("\"max_tokens\""));
        assert!(body_text.contains("\"messages\""));
    }

    // ---- rolling-breakpoint guards: empty content and empty messages -------

    // A last message whose blocks all filter out (here: a single unsigned
    // Reasoning block) maps to an EMPTY content vec. The rolling-breakpoint
    // guard must skip attaching and not panic, and the body must contain ZERO
    // cache_control occurrences (no system, no rolling).
    #[tokio::test]
    async fn rolling_breakpoint_skipped_when_last_message_content_is_empty() {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages = vec![Message::Assistant {
            content: vec![ContentBlock::Reasoning {
                text: "x".to_string(),
                opaque: None,
            }],
        }];
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        backend.turn(&req).await.expect("turn ok");

        let received = server.received_requests().await.unwrap();
        let body_text = std::str::from_utf8(&received[0].body).unwrap();
        assert!(
            !body_text.contains("\"cache_control\""),
            "no breakpoint expected when last content is empty, got: {body_text}"
        );
    }

    // An empty messages slice must not panic and must not attach a rolling
    // breakpoint. (Anthropic rejects this request server-side; we only assert
    // our own serialization does not crash or invent a breakpoint.)
    #[tokio::test]
    async fn rolling_breakpoint_skipped_when_messages_slice_is_empty() {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages: Vec<Message> = vec![];
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        backend.turn(&req).await.expect("turn ok");

        let received = server.received_requests().await.unwrap();
        let body_text = std::str::from_utf8(&received[0].body).unwrap();
        assert!(
            !body_text.contains("\"cache_control\""),
            "no breakpoint expected with empty messages, got: {body_text}"
        );
    }

    // ---- two-breakpoint production-realistic last message ------------------

    // Production's last pre-model message is always a user text/tool_result
    // block (the loop alternates user -> assistant -> user). This test pins
    // the production shape: a last-message user text block carries the rolling
    // breakpoint, and the whole body contains EXACTLY two cache_control
    // occurrences (static system + rolling last-block).
    #[tokio::test]
    async fn three_breakpoints_attach_for_production_realistic_last_message() {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages = vec![
            Message::User {
                content: vec![UserBlock::Text("first turn".to_string())],
            },
            Message::Assistant {
                content: vec![ContentBlock::Text("reply".to_string())],
            },
            Message::User {
                content: vec![UserBlock::Text("second turn".to_string())],
            },
        ];
        let tools: Vec<Value> = vec![json!({
            "name": "echo",
            "description": "echoes input back",
            "input_schema": {"type": "object"}
        })];
        let p = params();
        let req = TurnRequest {
            system: Some("you are a harness"),
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        backend.turn(&req).await.expect("turn ok");

        let received = server.received_requests().await.unwrap();
        let body_text = std::str::from_utf8(&received[0].body).unwrap();
        let parsed: Value = serde_json::from_str(body_text).expect("json");

        // STATIC breakpoint on the system block.
        assert_eq!(parsed["system"][0]["cache_control"]["type"], "ephemeral");

        // ROLLING breakpoint on the last message's last (only) content block.
        let msgs = parsed["messages"].as_array().expect("messages array");
        let last = msgs.last().expect("last message present");
        let last_content = last["content"].as_array().expect("last content array");
        let last_block = last_content.last().expect("last block present");
        assert_eq!(last_block["cache_control"]["type"], "ephemeral");

        // STABLE breakpoint on the penultimate message's last block — the
        // prefix that survives when the final message varies.
        let penultimate = &msgs[msgs.len() - 2];
        let penultimate_block = penultimate["content"]
            .as_array()
            .expect("penultimate content array")
            .last()
            .expect("penultimate block present");
        assert_eq!(penultimate_block["cache_control"]["type"], "ephemeral");

        // Budget: exactly three breakpoints total, one under Anthropic's
        // limit of four.
        let cc_count = body_text.matches("\"cache_control\"").count();
        assert_eq!(cc_count, 3, "expected exactly 3 cache_control breakpoints");
    }

    // ---- status-code arm coverage ----------------------------------------

    #[tokio::test]
    async fn maps_529_to_transient_overloaded() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(529).set_body_string(
                r#"{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::Overloaded,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn maps_503_to_transient_server_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(503).set_body_string(
                r#"{"type":"error","error":{"type":"api_error","message":"upstream down"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::ServerError,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn maps_400_with_context_message_to_context_length_exceeded() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(400).set_body_string(
                    r#"{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 250000 tokens > 200000 maximum"}}"#,
                ),
            )
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(err, BackendError::ContextLengthExceeded));
        assert!(
            !err.is_retryable(),
            "context overflow is not retryable until pruned"
        );
    }

    #[tokio::test]
    async fn maps_400_generic_to_terminal_bad_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"messages: at least one message is required"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        match err {
            BackendError::Terminal { kind, message } => {
                assert_eq!(kind, TerminalKind::BadRequest);
                assert!(message.contains("at least one message"));
            }
            other => panic!("expected Terminal{{BadRequest}}, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn maps_404_to_terminal_unknown_model() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(404).set_body_string(
                r#"{"type":"error","error":{"type":"not_found_error","message":"model: claude-bogus"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("claude-bogus", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        match err {
            BackendError::Terminal { kind, message } => {
                assert_eq!(kind, TerminalKind::UnknownModel);
                assert!(message.contains("claude-bogus"));
            }
            other => panic!("expected Terminal{{UnknownModel}}, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn maps_404_without_type_tag_to_terminal_unknown_model() {
        // The `not_found_error` type tag short-circuits BEFORE the
        // status-code match (see maps_404_to_terminal_unknown_model). A 404
        // that does NOT carry that tag must still land on the `404 =>` arm of
        // `map_error_status` and classify as UnknownModel — a provider that
        // returns a bare 404 (or an unparsable body) must not fall through to
        // the catch-all Terminal{Other}.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(404).set_body_string("no such resource"))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("claude-bogus", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        match err {
            BackendError::Terminal { kind, message } => {
                assert_eq!(
                    kind,
                    TerminalKind::UnknownModel,
                    "a bare 404 must classify as UnknownModel, not Other",
                );
                // The unparsable body falls through as the message verbatim.
                assert_eq!(message, "no such resource");
            }
            other => panic!("expected Terminal{{UnknownModel}} from a bare 404, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn maps_400_with_not_found_type_to_unknown_model() {
        // Some Anthropic responses tag model-not-found as a 400 with
        // `not_found_error`; the type tag must win over the status code.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(400).set_body_string(
                r#"{"type":"error","error":{"type":"not_found_error","message":"unknown model id"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("x", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Terminal {
                kind: TerminalKind::UnknownModel,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn maps_418_to_terminal_other() {
        // Anything outside the labeled status arms maps to Terminal{Other}
        // — the catch-all keeps the loop from accidentally retrying a
        // strange terminal failure.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(418).set_body_string("i'm a teapot"))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        match err {
            BackendError::Terminal { kind, message } => {
                assert_eq!(kind, TerminalKind::Other);
                assert_eq!(message, "i'm a teapot");
            }
            other => panic!("expected Terminal{{Other}}, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn maps_403_to_terminal_auth() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(403).set_body_string(
                r#"{"type":"error","error":{"type":"permission_error","message":"forbidden"}}"#,
            ))
            .mount(&server)
            .await;

        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Terminal {
                kind: TerminalKind::Auth,
                ..
            }
        ));
    }

    // ---- network transport failure → Transient{Network} -------------------

    #[tokio::test]
    async fn unreachable_endpoint_maps_to_transient_network() {
        // Point at a port nothing is listening on (127.0.0.1:1 is the
        // canonical refused-port trick). Reqwest's connect-time failure
        // must translate to a Transient{Network} the loop can retry.
        let backend = AnthropicBackend::new("m", "k").with_base_url("http://127.0.0.1:1");
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let err = backend.turn(&req).await.expect_err("connect must fail");
        assert!(err.is_retryable());
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::Network,
                ..
            }
        ));
    }

    // ---- trailing-slash base URL is tolerated -----------------------------

    #[tokio::test]
    async fn base_url_with_trailing_slash_is_normalized() {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1}
            })
            .to_string(),
        )
        .await;

        // Deliberately add a trailing slash.
        let base = format!("{}/", server.uri());
        let backend = AnthropicBackend::new("m", "k").with_base_url(base);
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "ok");
    }

    // ---- pure-function coverage ------------------------------------------

    #[test]
    fn map_stop_reason_covers_every_variant() {
        assert!(matches!(
            map_stop_reason(Some("end_turn")),
            StopReason::EndTurn
        ));
        assert!(matches!(
            map_stop_reason(Some("tool_use")),
            StopReason::ToolUse
        ));
        assert!(matches!(
            map_stop_reason(Some("max_tokens")),
            StopReason::MaxTokens
        ));
        assert!(matches!(
            map_stop_reason(Some("stop_sequence")),
            StopReason::StopSequence
        ));
        match map_stop_reason(Some("filter_intervened")) {
            StopReason::Other(s) => assert_eq!(s, "filter_intervened"),
            other => panic!("expected Other, got {other:?}"),
        }
        match map_stop_reason(None) {
            StopReason::Other(s) => assert!(s.is_empty()),
            other => panic!("expected Other(\"\"), got {other:?}"),
        }
    }

    #[test]
    fn classify_bad_request_recognizes_context_overflow_variants() {
        // Each phrase here is one Anthropic has been observed to emit on
        // an over-limit prompt; the loop must see ContextLengthExceeded
        // for every one of them.
        for msg in [
            "prompt is too long: 250000 tokens",
            "request exceeds context length",
            "context window of 200000 tokens",
            "exceeds the context window",
            "input exceeds maximum context for this model",
            "too many tokens in the request",
        ] {
            assert!(
                matches!(
                    classify_bad_request(msg),
                    BackendError::ContextLengthExceeded
                ),
                "expected ContextLengthExceeded for {msg:?}"
            );
        }

        // A generic bad request must NOT be misclassified as context overflow.
        match classify_bad_request("messages: at least one message is required") {
            BackendError::Terminal { kind, .. } => assert_eq!(kind, TerminalKind::BadRequest),
            other => panic!("expected Terminal{{BadRequest}}, got {other:?}"),
        }
    }

    #[test]
    fn parse_retry_after_parses_int_seconds_and_rejects_garbage() {
        let h = HeaderValue::from_static("7");
        assert_eq!(parse_retry_after(Some(&h)), Some(Duration::from_secs(7)));

        let h_spaced = HeaderValue::from_static(" 12 ");
        assert_eq!(
            parse_retry_after(Some(&h_spaced)),
            Some(Duration::from_secs(12))
        );

        let h_bad = HeaderValue::from_static("Wed, 21 Oct 2015 07:28:00 GMT");
        assert_eq!(parse_retry_after(Some(&h_bad)), None);

        assert_eq!(parse_retry_after(None), None);
    }

    // ---- cache diagnostics: previous_message_id chaining -------------------

    async fn captured_body(server: &MockServer) -> Value {
        let received = server.received_requests().await.expect("requests captured");
        let body = &received[received.len() - 1].body;
        serde_json::from_slice(body).expect("request body is json")
    }

    #[tokio::test]
    async fn first_call_sends_null_previous_message_id_and_second_call_sends_previous_response_id()
    {
        let server = MockServer::start().await;
        mount_success(
            &server,
            &json!({
                "id": "msg_01ABC",
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;

        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };

        // TWO sequential calls on ONE instance: the second must chain the
        // first response's id.
        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        backend.turn(&req).await.expect("the first turn succeeds");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            Value::Null,
            "the first call has no previous response to chain"
        );
        backend.turn(&req).await.expect("the second turn succeeds");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            "msg_01ABC",
            "the second call chains the previous response id"
        );

        // INSTANCE SCOPING: a second backend instance starts its chain at
        // null — the id lives on the backend, not on the server.
        let other = AnthropicBackend::new("m", "k").with_base_url(server.uri());
        other
            .turn(&req)
            .await
            .expect("the instance's first call succeeds");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            Value::Null,
            "chaining is per-instance: a fresh instance sends null"
        );
    }

    #[tokio::test]
    async fn previous_message_id_survives_errors_and_idless_responses() {
        let server = MockServer::start().await;
        // Phase 1: a 500 — the error path must not store anything.
        Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(500).set_body_string(
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"boom"}}"#,
            ))
            .mount(&server)
            .await;

        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());

        // Turn 1: error propagation is unchanged (500 → Transient, retryable).
        let err = backend
            .turn(&req)
            .await
            .expect_err("the 500 must still surface");
        assert!(err.is_retryable(), "a 500 is retryable: {err:?}");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            Value::Null,
            "nothing has ever been stored before the first call"
        );

        // Phase 2: a 200 carrying an id — the id is stored for the NEXT call.
        server.reset().await;
        mount_success(
            &server,
            &json!({
                "id": "msg_01ABC",
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;
        backend
            .turn(&req)
            .await
            .expect("the id-carrying 200 succeeds");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            Value::Null,
            "the failed turn 1 stored nothing, so this call still sends null"
        );

        // Phase 3: a 200 WITHOUT an id — an id-less 200 must not clear it.
        server.reset().await;
        mount_success(
            &server,
            &json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0}
            })
            .to_string(),
        )
        .await;
        backend
            .turn(&req)
            .await
            .expect("the id-less 200 still succeeds");
        assert_eq!(
            captured_body(&server).await["diagnostics"]["previous_message_id"],
            "msg_01ABC",
            "an id-less 200 does not clear the stored id"
        );
    }

    #[tokio::test]
    async fn cache_miss_reason_maps_the_six_documented_types_and_the_clamp() {
        let server = MockServer::start().await;
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());

        let cases: &[(&str, crate::model::CacheMissReason)] = &[
            (
                r#"{"cache_miss_reason":{"type":"model_changed","cache_missed_input_tokens":1}}"#,
                crate::model::CacheMissReason::ModelChanged {
                    cache_missed_input_tokens: 1,
                },
            ),
            // Field ABSENT on the wire → parsed as 0 (the absent → 0 arm).
            (
                r#"{"cache_miss_reason":{"type":"system_changed"}}"#,
                crate::model::CacheMissReason::SystemChanged {
                    cache_missed_input_tokens: 0,
                },
            ),
            (
                r#"{"cache_miss_reason":{"type":"tools_changed","cache_missed_input_tokens":777}}"#,
                crate::model::CacheMissReason::ToolsChanged {
                    cache_missed_input_tokens: 777,
                },
            ),
            (
                r#"{"cache_miss_reason":{"type":"messages_changed","cache_missed_input_tokens":1234}}"#,
                crate::model::CacheMissReason::MessagesChanged {
                    cache_missed_input_tokens: 1234,
                },
            ),
            // CLAMP: 2^32 overflows u32 and clamps to u32::MAX.
            (
                r#"{"cache_miss_reason":{"type":"model_changed","cache_missed_input_tokens":4294967296}}"#,
                crate::model::CacheMissReason::ModelChanged {
                    cache_missed_input_tokens: 4_294_967_295,
                },
            ),
            (
                r#"{"cache_miss_reason":{"type":"previous_message_not_found"}}"#,
                crate::model::CacheMissReason::PreviousMessageNotFound,
            ),
            (
                r#"{"cache_miss_reason":{"type":"unavailable"}}"#,
                crate::model::CacheMissReason::Unavailable,
            ),
        ];

        for (diagnostics_fragment, expected) in cases {
            let body = serde_json::to_string(&json!({
                "id": "msg_01ABC",
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "diagnostics": serde_json::from_str::<serde_json::Value>(diagnostics_fragment).expect("case body")
            }))
            .expect("body serializes");
            server.reset().await;
            mount_success(&server, &body).await;
            let turn = backend.turn(&req).await.expect("the turn succeeds");
            assert_eq!(
                turn.cache_miss_reason,
                Some(expected.clone()),
                "case: {diagnostics_fragment}"
            );
        }
    }

    #[tokio::test]
    async fn diagnostics_fail_open() {
        async fn call(
            server: &MockServer,
            req: &TurnRequest<'_>,
            backend: &AnthropicBackend,
            body: serde_json::Value,
        ) -> crate::model::AssistantTurn {
            server.reset().await;
            mount_success(server, &body.to_string()).await;
            backend
                .turn(req)
                .await
                .expect("fail-open: never a BackendError")
        }

        fn base_body() -> Value {
            json!({
                "content": [],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 7, "output_tokens": 3}
            })
        }

        let server = MockServer::start().await;
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = params();
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &p,
        };
        let backend = AnthropicBackend::new("m", "k").with_base_url(server.uri());

        // (a) NO diagnostics key at all.
        let turn = call(&server, &req, &backend, base_body()).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(turn.cache_diagnostics, None);
        assert_eq!(turn.usage.output_tokens, 3, "usage untouched");

        // (b) diagnostics: null.
        let mut body = base_body();
        body["diagnostics"] = Value::Null;
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(turn.cache_diagnostics, None);

        // (c) comparison still pending — raw value passes through.
        let body = json!({"cache_miss_reason": null});
        let mut body2 = base_body();
        body2["diagnostics"] = body;
        let turn = call(&server, &req, &backend, body2).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(
            turn.cache_diagnostics,
            Some(json!({"cache_miss_reason": null}))
        );

        // (d) a non-object diagnostics value.
        let mut body = base_body();
        body["diagnostics"] = Value::String("junk".to_string());
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(
            turn.cache_diagnostics,
            Some(Value::String("junk".to_string()))
        );

        // (e) an empty object.
        let mut body = base_body();
        body["diagnostics"] = json!({});
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(turn.cache_diagnostics, Some(json!({})));

        // (f) cache_miss_reason present but not an object (not null, not an
        // object) — the pending check does not swallow it; still fail-open.
        let mut body = base_body();
        body["diagnostics"] = json!({"cache_miss_reason": 5});
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(turn.cache_miss_reason, None);
        assert_eq!(
            turn.cache_diagnostics,
            Some(json!({"cache_miss_reason": 5}))
        );

        // (g) tokens field present but a JSON STRING → treated as absent → 0.
        let mut body = base_body();
        body["diagnostics"] =
            json!({"cache_miss_reason":{"type":"tools_changed","cache_missed_input_tokens":"777"}});
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(
            turn.cache_miss_reason,
            Some(crate::model::CacheMissReason::ToolsChanged {
                cache_missed_input_tokens: 0
            })
        );

        // (h) an unknown type string → Other, raw value preserved verbatim.
        let mut body = base_body();
        body["diagnostics"] =
            json!({"cache_miss_reason":{"type":"invented_kind","cache_missed_input_tokens":5}});
        let turn = call(&server, &req, &backend, body).await;
        assert_eq!(
            turn.cache_miss_reason,
            Some(crate::model::CacheMissReason::Other(
                "invented_kind".to_string()
            ))
        );
        assert_eq!(
            turn.cache_diagnostics,
            Some(
                json!({"cache_miss_reason":{"type":"invented_kind","cache_missed_input_tokens":5}})
            )
        );
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;
    #[test]
    fn request_places_tool_result_before_user_text_in_the_same_message() {
        let messages = [
            Message::Assistant {
                content: vec![ContentBlock::ToolCall(crate::model::ToolCallRequest {
                    id: "drill".into(),
                    name: "listen".into(),
                    input: serde_json::json!({}),
                })],
            },
            Message::User {
                content: vec![
                    UserBlock::ToolResult {
                        call_id: "drill".into(),
                        content: "Ready".into(),
                        is_error: false,
                        images: vec![],
                        documents: vec![],
                    },
                    UserBlock::Text("My answer".into()),
                ],
            },
        ];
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
        let body = serde_json::to_value(build_request_body("m", &req, None)).unwrap();
        let wire = body["messages"].as_array().unwrap();
        assert_eq!(wire.len(), 2);
        assert_eq!(wire[0]["role"], "assistant");
        assert_eq!(wire[0]["content"][0]["id"], "drill");
        assert_eq!(wire[1]["role"], "user");
        let blocks = wire[1]["content"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["type"], "tool_result");
        assert_eq!(blocks[0]["tool_use_id"], "drill");
        assert_eq!(blocks[0]["content"], "Ready");
        assert_eq!(blocks[1]["type"], "text");
        assert_eq!(blocks[1]["text"], "My answer");
    }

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
            serde_json::to_string(&build_request_body("m", &req, None)).unwrap(),
            r#"{"model":"m","max_tokens":123,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"c","content":"text","is_error":false,"cache_control":{"type":"ephemeral"}}]}],"diagnostics":{"previous_message_id":null}}"#
        );
    }

    #[test]
    fn image_result_parts_and_cache_control_keep_order() {
        let images = vec![
            crate::model::ToolImage {
                media_type: "image/png".into(),
                data: "eA==".into(),
            },
            crate::model::ToolImage {
                media_type: "image/jpeg".into(),
                data: "eQ==".into(),
            },
        ];
        let mut a = WireContentBlock::ToolResult {
            tool_use_id: "a",
            content: tool_result_content("text", &images, &[]),
            is_error: false,
            cache_control: None,
        };
        let b = WireContentBlock::ToolResult {
            tool_use_id: "b",
            content: tool_result_content("plain", &[], &[]),
            is_error: false,
            cache_control: None,
        };
        assert_eq!(
            serde_json::to_string(&[&a, &b]).unwrap(),
            r#"[{"type":"tool_result","tool_use_id":"a","content":[{"type":"text","text":"text"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"eA=="}},{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"eQ=="}}],"is_error":false},{"type":"tool_result","tool_use_id":"b","content":"plain","is_error":false}]"#
        );
        a.set_cache_breakpoint();
        assert_eq!(
            serde_json::to_value(a).unwrap()["cache_control"],
            serde_json::json!({"type":"ephemeral"})
        );
        assert_eq!(
            serde_json::to_value(tool_result_content("", &images, &[]))
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;
    #[test]
    fn document_parts_preserve_order_and_omit_empty_text() {
        let images = vec![
            crate::model::ToolImage {
                media_type: "image/png".into(),
                data: "eA==".into(),
            },
            crate::model::ToolImage {
                media_type: "image/jpeg".into(),
                data: "eQ==".into(),
            },
        ];
        let documents = vec![crate::model::ToolDocument {
            media_type: "application/pdf".into(),
            data: "eg==".into(),
        }];
        assert_eq!(
            serde_json::to_string(&tool_result_content("text", &images, &documents)).unwrap(),
            r#"[{"type":"text","text":"text"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"eA=="}},{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"eQ=="}},{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"eg=="}}]"#
        );
        let value = serde_json::to_value(tool_result_content("", &[], &documents)).unwrap();
        assert_eq!(value.as_array().unwrap().len(), 1);
        assert_eq!(value[0]["type"], "document");
        assert_eq!(
            serde_json::to_string(&tool_result_content("plain", &[], &[])).unwrap(),
            "\"plain\""
        );
        assert!(AnthropicBackend::new("claude-haiku-4-5", "k").accepts_documents());
    }
}
