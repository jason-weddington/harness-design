//! The normalized model-IO contract — the **anti-corruption boundary** every
//! backend (Anthropic, Ollama, …) translates its wire format INTO so the loop
//! never sees provider-native shapes.
//!
//! This module is **types + the [`ModelBackend`] trait only**. No HTTP, no
//! provider impl, no loop engine. Each backend adapter (a later item) is
//! responsible for translating its wire format into the value types here; the
//! loop only ever reads these normalized shapes.
//!
//! ## Design pins (don't re-derive — implement as written)
//!
//! - **Illegal states unrepresentable, by role.** [`ContentBlock`] (what an
//!   assistant produces) and [`UserBlock`] (what the user/harness produces)
//!   are distinct enums. [`Message`] is `User { content: Vec<UserBlock> }`
//!   xor `Assistant { content: Vec<ContentBlock> }` — the type system makes it
//!   impossible for an assistant message to hold a tool result, or a user
//!   message to hold a tool call.
//! - **No `System` role.** The system prompt rides on [`TurnRequest`] instead
//!   of as a message. There is no `Message::System`.
//! - **Cheap append from turn to history.** [`From<AssistantTurn>`] for
//!   [`Message`] is the loop's hot path — it moves `content` into
//!   [`Message::Assistant`] rather than re-mapping per variant. The
//!   per-turn metadata ([`AssistantTurn::stop_reason`] / [`AssistantTurn::usage`])
//!   is intentionally dropped because the chat history doesn't need it.
//! - **Determinism.** Any map uses [`std::collections::BTreeMap`], never
//!   `HashMap`, so serialized JSON is byte-stable — the discipline that keeps
//!   the prompt cache hitting. (Today's value types don't need a map; the
//!   rule is a project-wide pin for when one is added.)
//! - **Errors classify, the loop reacts.** [`BackendError`] separates
//!   transient (retryable) from terminal (not) from context-length (only
//!   retryable after the request is mutated — prune/compact — which is the
//!   loop's job) from protocol (the provider returned a shape we can't parse).
//!   The backend never decides to retry; it just labels.
//! - **Model id fixed at construction.** [`ModelBackend`] takes no model
//!   parameter on [`ModelBackend::turn`]; pick the model when you build the
//!   backend. That keeps the per-call surface narrow and makes routing a
//!   construction-time decision the loop doesn't have to re-check every step.
//!
//! ## Scope
//!
//! Out of scope here (and tracked separately): the Anthropic HTTP adapter,
//! the loop engine + finish tool, streaming/SSE, prompt caching wiring,
//! retry/backoff policy, and persistence — [`BackendError`] only labels; the
//! loop will decide how to react.

use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

// ===== Tool-call request ==============================================

/// A request from the model to invoke a tool. The `id` is the
/// provider-assigned identifier that pairs the call with its later
/// [`UserBlock::ToolResult`]; `name` is the tool's registered name; `input` is
/// the raw JSON the model produced for that tool's schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    /// Provider-assigned id — what a later `ToolResult.call_id` must match.
    pub id: String,
    /// The tool's registered name (the registry key).
    pub name: String,
    /// The tool's arguments, as the model produced them.
    pub input: Value,
}

// ===== Content blocks =================================================

/// One unit of assistant-produced content.
///
/// This is the **assistant lane**: the model can emit prose
/// ([`Self::Text`]), an internal reasoning trace ([`Self::Reasoning`] — kept
/// because some providers require the opaque hash echoed back to preserve
/// caching), or a tool invocation ([`Self::ToolCall`]). It deliberately can
/// NOT carry a tool result — that lives on the user lane.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContentBlock {
    /// Visible assistant prose.
    Text(String),
    /// An internal-reasoning block. `opaque` is a provider-specific blob
    /// (e.g. a signature/hash) that some backends require echoed back on the
    /// next turn for cache continuity.
    Reasoning {
        text: String,
        opaque: Option<String>,
    },
    /// The model wants to call a tool.
    ToolCall(ToolCallRequest),
}

/// One unit of user/harness-produced content.
///
/// This is the **user lane**: free-form input ([`Self::Text`]) or the result
/// of a previous tool invocation ([`Self::ToolResult`]). It deliberately can
/// NOT carry a tool call — only the assistant emits those.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UserBlock {
    /// Plain user input.
    Text(String),
    /// The result of a tool call, identified by `call_id` (matching a prior
    /// [`ToolCallRequest::id`]). `is_error` is the steering signal — `true`
    /// means "the call surfaced a problem the model should react to", not
    /// "the harness crashed".
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        images: Vec<ToolImage>,
        /// Optional native document; extracted text also survives in result content.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        documents: Vec<ToolDocument>,
    },
}

/// A base64-encoded image attachment, without a data URL prefix.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolImage {
    /// Supported image MIME type.
    pub media_type: String,
    /// Standard padded base64 image bytes.
    pub data: String,
}

/// A base64 document a provider may deliver natively, alongside extracted text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDocument {
    /// Document MIME type.
    pub media_type: String,
    /// Standard padded base64 bytes.
    pub data: String,
}
/// Supported native document media types.
pub const DOCUMENT_MEDIA_TYPES: [&str; 1] = ["application/pdf"];

/// Image formats understood by the harness.
pub const IMAGE_MEDIA_TYPES: [&str; 4] = ["image/png", "image/jpeg", "image/gif", "image/webp"];

// ===== Message ========================================================

/// A single message in the conversation, role-precise so each role can only
/// carry its legal content. There is intentionally **no `System` variant** —
/// the system prompt rides on [`TurnRequest::system`] instead.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Message {
    /// User/harness input. Carries only [`UserBlock`]s.
    User { content: Vec<UserBlock> },
    /// Assistant output. Carries only [`ContentBlock`]s.
    Assistant { content: Vec<ContentBlock> },
}

// ===== Stop reason & usage ============================================

/// Why the model stopped producing this turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StopReason {
    /// Model decided it was finished.
    EndTurn,
    /// Model emitted at least one tool call and is waiting for results.
    ToolUse,
    /// Hit the per-turn `max_tokens` cap.
    MaxTokens,
    /// Hit one of the configured stop sequences.
    StopSequence,
    /// Anything else the backend wants to label (provider-specific).
    Other(String),
}

/// Why a prompt-cache read MISSED on this turn, per Anthropic's cache
/// diagnostics (GA, Anthropic-API-only, Claude API only — not Bedrock).
///
/// Carried as turn metadata by [`AssistantTurn::cache_miss_reason`].
/// The four token-carrying variants (`model_changed` … `messages_changed`)
/// carry `cache_missed_input_tokens`, a magnitude estimate — NOT a billing
/// number. `previous_message_not_found` and `unavailable` mean NO
/// comparison was produced and are therefore not evidence of anything.
/// Serde uses the default (externally tagged) representation, so this
/// serializes e.g. `{"SystemChanged":{"cache_missed_input_tokens":900}}` —
/// the same shape as [`StopReason`], which carries no serde attributes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CacheMissReason {
    /// The model id changed between the previous call and this one.
    ModelChanged { cache_missed_input_tokens: u32 },
    /// The system prompt changed between the previous call and this one.
    SystemChanged { cache_missed_input_tokens: u32 },
    /// The tool set changed between the previous call and this one.
    ToolsChanged { cache_missed_input_tokens: u32 },
    /// The message history changed between the previous call and this one.
    MessagesChanged { cache_missed_input_tokens: u32 },
    /// The previous response id was not found — no comparison was produced.
    PreviousMessageNotFound,
    /// Diagnostics are unavailable — no comparison was produced.
    Unavailable,
    /// A `type` the backend doesn't recognize yet — fail-open, carried
    /// verbatim as the raw string.
    Other(String),
}

/// Token accounting for a single turn.
///
/// `input_tokens` / `output_tokens` are required (every provider returns
/// them in some form). The cache and reasoning fields are `Option` because
/// they vary across providers — **absent is not the same as zero**. A `None`
/// here means "this provider didn't report it", not "it was zero".
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Tokens the provider counted as freshly (non-cache) evaluated input.
    /// For the Ollama backend this is the UNCACHED prompt tokens —
    /// `prompt_eval_count − prompt_eval_cached_count` (saturating) — matching
    /// the Anthropic/Bedrock convention (input excludes cached reads), so
    /// `input * rate_in + cache_read * rate_cached` pricing never
    /// double-counts.
    pub input_tokens: u32,
    pub output_tokens: u32,
    /// Prompt tokens served from the provider's cache. For the Ollama backend
    /// this is `Some(prompt_eval_cached_count)` when the daemon (≥ 0.33.3)
    /// reports the field — including `Some(0)` on a cold cache — and `None`
    /// when the daemon omits it (see below: not reported ≠ zero).
    pub cache_read_tokens: Option<u32>,
    pub cache_write_tokens: Option<u32>,
    pub reasoning_tokens: Option<u32>,
}

/// The workspace's ONE definition of a billed token, extracted as the shared
/// core of every budget consumption expression (this crate's
/// `engine::budget_consumed_now`, [`Usage::billed_tokens`], and somnus's
/// `UsageTotals::billed`): the saturating u64 sum
/// `input + output + cache_read + cache_write`, with every `Option` cache
/// field unwrapped to 0 by the CALLER at accumulation time (see
/// [`crate::run_record::BudgetLimits::tokens`]'s documented formula). It is
/// deliberately NOT `Usage::input_tokens` alone (the uncached remainder) and
/// NOT the Anthropic wire sum `input + cache_creation + cache_read` (which
/// omits completions entirely).
#[must_use]
pub fn billed_token_sum(
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
) -> u64 {
    input_tokens
        .saturating_add(output_tokens)
        .saturating_add(cache_read_tokens)
        .saturating_add(cache_write_tokens)
}

/// What one million tokens of each kind costs, in micro-dollars.
///
/// Lives here rather than in a consumer for the same reason
/// [`billed_token_sum`] does: a formula each caller re-derives is a formula
/// that drifts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelPrices {
    /// Uncached input tokens, per million.
    pub input_micros_per_mtok: u64,
    /// Completion tokens, per million.
    pub output_micros_per_mtok: u64,
    /// Cache reads, per million.
    pub cache_read_micros_per_mtok: u64,
    /// Cache writes, per million.
    pub cache_write_micros_per_mtok: u64,
}

impl ModelPrices {
    /// Anthropic's published shape: a cache write costs 1.25x an input token
    /// and a cache read 0.1x, so one input price fixes three of the four.
    const fn anthropic(input: u64, output: u64) -> Self {
        Self {
            input_micros_per_mtok: input,
            output_micros_per_mtok: output,
            cache_read_micros_per_mtok: input / 10,
            cache_write_micros_per_mtok: input + input / 4,
        }
    }

    /// What `usage` cost under these prices, in micro-dollars.
    ///
    /// The four products are summed BEFORE the single division, rather than
    /// each being rounded to micro-dollars first. Per-kind rounding loses a
    /// fraction on every kind of every turn, always downward, so a ceiling
    /// built on it drifts permissive as a run gets longer — the wrong
    /// direction for a spend guard.
    #[must_use]
    pub fn cost_micros(&self, usage: &Usage) -> u64 {
        self.cost_micros_for_counts(
            u64::from(usage.input_tokens),
            u64::from(usage.output_tokens),
            u64::from(usage.cache_read_tokens.unwrap_or(0)),
            u64::from(usage.cache_write_tokens.unwrap_or(0)),
        )
    }

    /// The same price, over counters a caller has already accumulated —
    /// the shape a consumer summing many turns needs, since per-turn `u32`
    /// counters overflow long before a run's totals do.
    #[must_use]
    pub fn cost_micros_for_counts(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
    ) -> u64 {
        input_tokens
            .saturating_mul(self.input_micros_per_mtok)
            .saturating_add(output_tokens.saturating_mul(self.output_micros_per_mtok))
            .saturating_add(cache_read_tokens.saturating_mul(self.cache_read_micros_per_mtok))
            .saturating_add(cache_write_tokens.saturating_mul(self.cache_write_micros_per_mtok))
            / 1_000_000
    }
}

/// Published prices for `model`, or `None` for a model with no entry.
///
/// **A token count is the wrong unit for a spend question, and this exists
/// because measuring in the wrong one punished a fix that saved money.** A
/// consumer capped at 550,000 billed tokens tripped on a run that cost $1.13,
/// because 434,196 of those tokens were CACHE READS — which bill at a
/// fiftieth of a completion token. Improving the cache hit rate moved the run
/// sharply *cheaper* and sharply *closer to the cap* at the same time. Token
/// budgets answer a context-window question; a ceiling meant to catch
/// overspend has to be denominated in money.
///
/// `None` rather than a fallback price, deliberately: a guessed price on an
/// unknown model produces a confident wrong number, and a caller that cannot
/// price its model should say so rather than bill it at somebody else's rate.
#[must_use]
pub fn prices_for_model(model: &str) -> Option<ModelPrices> {
    // Verified 2026-09-21 against a real somnus run: these rates reproduce
    // its reported $1.1307 from the per-rung token split exactly.
    match model {
        "amazon.ergo-1.0" | "global.amazon.ergo-1.0" => Some(ModelPrices {
            input_micros_per_mtok: 1_000_000,
            output_micros_per_mtok: 3_000_000,
            cache_read_micros_per_mtok: 30_000,
            cache_write_micros_per_mtok: 1_250_000,
        }),
        "claude-sonnet-5" => Some(ModelPrices::anthropic(3_000_000, 15_000_000)),
        "claude-opus-5" | "claude-opus-4-8" => Some(ModelPrices::anthropic(15_000_000, 75_000_000)),
        "claude-haiku-4-5" | "claude-haiku-4-5-20251001" => {
            Some(ModelPrices::anthropic(1_000_000, 5_000_000))
        }
        _ => None,
    }
}

impl Usage {
    /// This turn's billed-token sum: [`billed_token_sum`] over this
    /// usage's fields (each `Option` cache field unwrapped to 0).
    #[must_use]
    pub fn billed_tokens(&self) -> u64 {
        billed_token_sum(
            u64::from(self.input_tokens),
            u64::from(self.output_tokens),
            u64::from(self.cache_read_tokens.unwrap_or(0)),
            u64::from(self.cache_write_tokens.unwrap_or(0)),
        )
    }
}

// ===== Assistant turn =================================================

/// One full assistant response — `content` plus the per-turn metadata
/// ([`Self::stop_reason`], [`Self::usage`]) the loop uses for control flow
/// and accounting, including provider-reported `OpenRouter` USD cost.
///
/// Appending a turn to history is intentionally cheap: see
/// [`From<AssistantTurn>`] for [`Message`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssistantTurn {
    pub content: Vec<ContentBlock>,
    pub stop_reason: StopReason,
    pub usage: Usage,
    /// Why this call's prompt-cache read missed (Anthropic cache
    /// diagnostics, GA, Anthropic-API-only) — `None` when the provider sent
    /// no diagnostics or the comparison was still pending/inconclusive.
    /// Uses `#[serde(default)]` so transcripts/state JSON
    /// predating the field still deserialize.
    #[serde(default)]
    pub cache_miss_reason: Option<CacheMissReason>,
    /// The RAW `diagnostics` value the provider sent, verbatim (the raw
    /// evidence behind [`Self::cache_miss_reason`] — a schema drift is
    /// immediately visible in the transcript). `None` when the provider
    /// sent none.
    #[serde(default)]
    pub cache_diagnostics: Option<Value>,
    /// USD reported by `OpenRouter`, never recomputed; None for other backends.
    #[serde(default)]
    pub cost_usd: Option<f64>,
}

impl AssistantTurn {
    /// Concatenate every [`ContentBlock::Text`] block, in order. Reasoning
    /// and tool-call blocks are skipped — this is the "what did the model
    /// actually say to the user" view.
    pub fn text(&self) -> String {
        let mut out = String::new();
        for block in &self.content {
            if let ContentBlock::Text(t) = block {
                out.push_str(t);
            }
        }
        out
    }

    /// Every [`ContentBlock::ToolCall`] in the turn, in order. The loop
    /// iterates this to dispatch the requested calls.
    pub fn tool_calls(&self) -> Vec<&ToolCallRequest> {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolCall(call) => Some(call),
                ContentBlock::Text(_) | ContentBlock::Reasoning { .. } => None,
            })
            .collect()
    }
}

impl From<AssistantTurn> for Message {
    /// The loop's hot path: append a turn to history. We move `content`
    /// into [`Message::Assistant`] (no per-variant remap, no clone), and
    /// intentionally drop `stop_reason` / `usage` — those are *turn
    /// metadata*, not chat history.
    fn from(turn: AssistantTurn) -> Self {
        Self::Assistant {
            content: turn.content,
        }
    }
}

// ===== Request side ===================================================

/// Provider-independent reasoning effort requested for a model draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    Max,
}

impl Effort {
    /// The canonical lowercase spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

impl std::str::FromStr for Effort {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "low" => Ok(Self::Low),
            "medium" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "max" => Ok(Self::Max),
            _ => Err(format!("unknown effort: {value}")),
        }
    }
}

/// A provisional fragment of a single model draw, delivered in draw order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Text(String),
    Reasoning(String),
}

/// One-way cancellation shared by a caller and all clones and waiters.
#[derive(Debug, Clone, Default)]
pub struct CancelSignal {
    state: tokio::sync::watch::Sender<bool>,
}

impl CancelSignal {
    /// Create an uncancelled signal.
    pub fn new() -> Self {
        Self::default()
    }

    /// Cancel this signal and wake all current waiters.
    pub fn cancel(&self) {
        self.state.send_replace(true);
    }

    /// Whether cancellation has been requested.
    pub fn is_cancelled(&self) -> bool {
        *self.state.borrow()
    }

    /// Wait until cancelled, including when cancellation already happened.
    pub async fn cancelled(&self) {
        let mut state = self.state.subscribe();
        let _ = state.wait_for(|cancelled| *cancelled).await;
    }
}

/// Per-call sampling knobs. Provider-agnostic; each backend translates these
/// into its wire format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub stop_sequences: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<Effort>,
}

/// One full request to the backend — what [`ModelBackend::turn`] takes.
///
/// All fields are borrowed: the loop owns the conversation, system prompt,
/// tool list, and params, and lends them to the backend for the duration of
/// a single call. The model id is **not** here — it's fixed at backend
/// construction (see [`ModelBackend`]).
#[derive(Debug, Clone, Copy)]
pub struct TurnRequest<'a> {
    pub system: Option<&'a str>,
    pub messages: &'a [Message],
    pub tools: &'a [Value],
    pub params: &'a SamplingParams,
}

// ===== Errors =========================================================

/// Why a transient (retryable) backend failure happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransientKind {
    /// HTTP 429 / explicit rate-limit response.
    RateLimit,
    /// Provider reported the model as overloaded (HTTP 529 on Anthropic).
    Overloaded,
    /// HTTP 5xx that isn't an `Overloaded` variant.
    ServerError,
    /// TCP/connection-level failure (DNS, refused, reset).
    Network,
    /// Request-level timeout.
    Timeout,
}

/// Why a terminal (non-retryable) backend failure happened, including `OpenRouter` credits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalKind {
    /// Provider credits or quota exhausted (`OpenRouter` HTTP 402); not retryable.
    /// Hosts map this to a usage-limit state.
    UsageLimit,
    /// HTTP 401/403 — credentials are missing, invalid, or insufficient.
    Auth,
    /// HTTP 400 — request was malformed in a way the provider rejected.
    BadRequest,
    /// The configured model id is not a model the provider knows.
    UnknownModel,
    /// The tool schema we sent was rejected by the provider.
    SchemaRejected,
    /// Anything else the backend wants to label as terminal.
    Other,
}

/// The classified failure surface of a [`ModelBackend::turn`] call.
///
/// **The loop never sees provider-native errors** — each backend translates
/// its wire failures into one of these variants:
///
/// - [`Self::Transient`] — retrying the same request might work.
///   [`Self::is_retryable`] returns `true` for exactly this variant.
/// - [`Self::ContextLengthExceeded`] — the request itself is too big. This
///   is **only retryable after the request is mutated** (prune/compact),
///   which is the loop's job; the backend can't do it. Hence
///   [`Self::is_retryable`] is `false` for this variant.
/// - [`Self::Terminal`] — the request will never work as-is (auth, schema,
///   unknown model, exhausted `OpenRouter` credits, …). Surface up.
/// - [`Self::Protocol`] — the provider returned a shape we can't parse. The
///   raw payload (if we have it) is attached for triage; this is a bug in
///   the adapter, not a retryable failure.
/// - [`Self::Cancelled`] — the caller stopped the draw.
///
/// Not `Serialize`/`Deserialize` on purpose: this is a runtime error, not
/// something the run record persists.
#[derive(Debug, Error)]
pub enum BackendError {
    /// A retryable failure. `retry_after` is the provider's hint (e.g. the
    /// `Retry-After` header) when present.
    #[error("transient backend failure ({kind:?}; retry_after={retry_after:?})")]
    Transient {
        kind: TransientKind,
        retry_after: Option<Duration>,
    },
    /// The request exceeded the model's context window. Retryable **only
    /// after** the request is mutated (prune/compact); that's the loop's
    /// job, not the backend's.
    #[error("context length exceeded")]
    ContextLengthExceeded,
    /// A non-retryable failure: the request will never succeed as-is.
    #[error("terminal backend failure ({kind:?}): {message}")]
    Terminal { kind: TerminalKind, message: String },
    /// A stopped draw may carry the content assembled before cancellation.
    #[error("backend call cancelled")]
    Cancelled { partial: Option<Box<AssistantTurn>> },
    /// The provider returned a shape the adapter couldn't parse. This is an
    /// adapter bug; `raw` is the unparsed payload (when available) for
    /// triage.
    #[error("protocol error: {message}")]
    Protocol {
        message: String,
        raw: Option<String>,
    },
}

impl BackendError {
    /// `true` only for [`Self::Transient`].
    ///
    /// `ContextLengthExceeded` is deliberately **not** retryable here — see
    /// the variant doc. The loop will detect it, mutate the request
    /// (prune/compact), and try again; the backend itself can't.
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Transient { .. })
    }
}

/// Inactivity (per-read) timeout shared by every production chat backend —
/// the liveness guard for a model call that never returns.
///
/// **Why 900 s.** A legitimate single turn measured 409 s: glm-5.3-flash:cloud,
/// `num_predict: 60000`, 50,205 eval tokens at ~123 tok/s, measured 2026-09-19
/// and recorded verbatim in `docs/design/07-num-ctx.md`. (The 986,188 figure
/// elsewhere in this crate is NOT a turn measurement — it is the derived
/// `max_tokens` output-headroom constant; do not cite it in this role.) 900 s
/// is 2.2× that worst legitimate turn and 3.1× the 289 s fleet maximum across
/// 7,441 retained talos model turns. A guess erring LOW destroyed a dispatch
/// run on 2026-09-20; erring high only costs the detection time for a hang.
///
/// **Why an inactivity timeout, never a total-response ceiling.** The constant
/// is set on the per-read APIs — `Client::builder().read_timeout(...)` for
/// reqwest (fires when no bytes arrive, resetting after each successful read)
/// and `TimeoutConfig::builder().read_timeout(...)` for the AWS SDK (a
/// time-to-first-byte limit on the connector) — and NEVER on a
/// total-response API (`Client::timeout(...)` / `operation_timeout(...)`).
/// Any total-response ceiling generous enough not to kill a 409 s turn is too
/// generous to catch a hang in useful time; inactivity distinguishes
/// slow-from-dead, which is the actual distinction. The two APIs converge on
/// true slow-vs-dead inactivity semantics the moment a streaming chat
/// response path lands (reqwest resets per read across the stream; smithy's
/// first-byte limit is where the divergence lives today).
///
/// **Streaming status — load-bearing.** All three chat calls are
/// NON-streaming today: Ollama forces `"stream": false` on every
/// `/api/chat` request, Anthropic awaits the full body via
/// `response.text()`, and Bedrock uses non-streaming `converse()` (no
/// `converse_stream` anywhere). Consequence: on the current wire this
/// constant is numerically a time-to-first-response-byte ceiling, and it
/// MUST exceed the measured 409 s worst legitimate turn — the
/// `chat_read_timeout_is_pinned` test enforces exactly that.
///
/// **How a fired guard is observable post-hoc.** Each fired turn surfaces as
/// a `backend_error` transcript event whose `error` field contains
/// `"transient backend failure (Timeout;"` (the `BackendError` Display
/// rendering) and whose `latency_ms` is ≈ 900,000; it is retryable and
/// rides the engine's normal retry schedule. The armed value also rides on
/// `run_start.config.chat_read_timeout_secs`, distinguishing an
/// armed-and-untriggered binary from a pre-change one.
///
/// Pinned to `from_secs(900)` rather than `from_mins(15)` so the
/// measured-turn derivation — 900 s vs the 409 s worst legitimate turn —
/// stays visible in the source next to its doc comment.
#[allow(clippy::duration_suboptimal_units)]
pub const CHAT_READ_TIMEOUT: Duration = Duration::from_secs(900);

// ===== Output cap =====================================================

/// The per-turn output cap used when NOTHING better is known — the
/// documented **fallback**, not a default. Resolution lives in the engine
/// loop ([`ModelBackend::output_cap`]); this value is what a backend that
/// knows neither a published per-model limit nor a context budget returns
/// (see design 08, `docs/design/08-context-budget.md`). It stays at the
/// historical 32768 so a backend/model pair with no table entry and no
/// pinned window behaves exactly as it did before the cap became resolved.
pub const DEFAULT_MAX_TOKENS: u32 = 32768;

/// How a resolved per-turn output cap was produced — the provenance that
/// rides beside [`OutputCapResolution::max_tokens`] onto the transcript
/// wire and into run records (as `max_tokens_source`, via [`Self::as_str`]).
///
/// Not serde on purpose: the persisted form is `Option<u32>` +
/// `Option<String>` on [`crate::run_record::BackendSettings`], built from
/// `max_tokens` and `source.as_str()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaxTokensSource {
    /// An operator override (`--max-tokens` / `TALOS_MAX_TOKENS` / [`crate::engine::RunConfig::with_max_tokens`])
    /// — used verbatim; the backend accessor is never consulted.
    Explicit,
    /// A published per-model provider limit (the Anthropic/Bedrock tables).
    Table,
    /// Derived from the context budget (Ollama: `num_ctx` minus the
    /// previous turn's prompt minus the output margin), at or below
    /// `MAX_DERIVED_OUTPUT_CAP`.
    Derived,
    /// Derived from the context budget, then limited to `MAX_DERIVED_OUTPUT_CAP`.
    Clamped,
    /// Nothing backend-specific was known — [`DEFAULT_MAX_TOKENS`].
    Fallback,
}

impl MaxTokensSource {
    /// The stable string form used on the transcript wire and in run
    /// records: exactly `"explicit"` / `"table"` / `"derived"` /
    /// `"clamped"` / `"fallback"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::Table => "table",
            Self::Derived => "derived",
            Self::Clamped => "clamped",
            Self::Fallback => "fallback",
        }
    }
}

/// A resolved per-turn output cap plus its provenance — what
/// [`ModelBackend::output_cap`] returns.
///
/// Plain struct with public fields (deliberately not serde — see
/// [`MaxTokensSource`] for the persisted shape).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OutputCapResolution {
    /// The cap, in output tokens.
    pub max_tokens: u32,
    /// How the cap was produced.
    pub source: MaxTokensSource,
}

// ===== Trait ==========================================================

/// The anti-corruption boundary between the agent loop and any specific
/// model provider.
///
/// Every backend adapter (Anthropic, Ollama, …) implements this trait by
/// translating its wire format **into** the normalized value types in this
/// module. The loop never sees provider-native shapes — it consumes
/// [`AssistantTurn`] / produces [`TurnRequest`] / classifies failures via
/// [`BackendError`].
///
/// **The model id is fixed at backend construction**, not per call. Pick the
/// model when you build the backend; the loop decides *which* backend to
/// call, not *what model* a backend uses internally. That keeps the
/// per-call surface narrow.
///
/// **Dyn-compatibility:** the loop will eventually hold backends as
/// `Arc<dyn ModelBackend>` for routing, so the trait must be object-safe.
/// A bare `async fn` in a trait is not yet dyn-compatible on this
/// toolchain, so we use the [`mod@async_trait`] crate (same pattern as
/// [`crate::tool::Tool`]).
#[async_trait]
pub trait ModelBackend: Send + Sync {
    /// Fail closed: only backends sending native document blocks opt in.
    /// Telemetry only; this never gates attachment creation.
    fn accepts_documents(&self) -> bool {
        false
    }

    /// Whether this backend delivers image attachments to the model.
    fn accepts_images(&self) -> bool {
        true
    }

    /// Execute one model turn against `req`. The backend is responsible for
    /// every wire-format translation; the loop only sees the normalized
    /// types defined in this module.
    async fn turn(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError>;

    /// Execute one draw, delivering provisional text and reasoning in order.
    /// Native streaming backends should observe cancellation while gathering
    /// fragments. The default races cancellation against a single buffered
    /// draw and projects its blocks after the draw completes.
    async fn turn_stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<AssistantTurn, BackendError> {
        let turn = if let Some(cancel) = cancel {
            tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(BackendError::Cancelled { partial: None }),
                result = self.turn(req) => result?,
            }
        } else {
            self.turn(req).await?
        };
        for block in &turn.content {
            match block {
                ContentBlock::Text(text) => on_delta(StreamDelta::Text(text.clone())),
                ContentBlock::Reasoning { text, .. } => {
                    on_delta(StreamDelta::Reasoning(text.clone()));
                }
                ContentBlock::ToolCall(_) => {}
            }
        }
        Ok(turn)
    }

    /// Resolve this backend/model pair's per-turn output cap — the value the
    /// loop threads into [`SamplingParams::max_tokens`] each iteration
    /// unless the operator overrode it.
    ///
    /// `prompt_tokens` is the total prompt size of the **previous** turn —
    /// `usage.input_tokens + usage.cache_read_tokens.unwrap_or(0)` — or
    /// `None` when no turn has completed yet (turn 1). It is the input the
    /// deriving backends need: the only exact measurement of "how full the
    /// window already is". `usage.cache_write_tokens` is deliberately
    /// EXCLUDED from the formula — it is exact for Ollama (the only
    /// deriving backend, which never reports cache writes) and unused by
    /// the table backends.
    ///
    /// SYNC default method (no `async`), so the trait stays object-safe
    /// alongside the [`mod@async_trait`] `turn`. The default is the
    /// documented fallback: a backend that knows neither a published
    /// per-model limit (Anthropic/Bedrock tables) nor a context budget
    /// (Ollama `num_ctx`) resolves to
    /// `{ max_tokens: `[`DEFAULT_MAX_TOKENS`]`, source: `[`MaxTokensSource::Fallback`]` }`.
    fn output_cap(&self, _prompt_tokens: Option<u32>) -> OutputCapResolution {
        OutputCapResolution {
            max_tokens: DEFAULT_MAX_TOKENS,
            source: MaxTokensSource::Fallback,
        }
    }

    /// The model's advertised context-window budget, in tokens — the number
    /// in-run compaction compacts against ([`crate::engine`] gates on this;
    /// design 08, `docs/design/08-context-budget.md`).
    ///
    /// **`None` means "no advertised context budget"** — this backend/model
    /// pair publishes no limit as a number, so the compaction path is OFF by
    /// construction for that backend (design 08's "no advertised limit means
    /// no compaction" clause: Anthropic and Bedrock only discover the limit
    /// reactively by string-matching a 400, so a run on those backends behaves
    /// exactly as it does today — compaction is Ollama-only without any
    /// `if kind == ollama` special case).
    ///
    /// SYNC default method (no `async`) for the same dyn-safety reason as
    /// [`Self::output_cap`]: the loop holds backends as `Arc<dyn
    /// ModelBackend>` (see the trait docs), and a bare `async fn` in a trait
    /// is not object-safe on this toolchain. Reading a construction-time
    /// field needs no I/O, so there is nothing to await — making it `async`
    /// would force a boxed future per call for zero behaviour.
    fn context_limit(&self) -> Option<u32> {
        None
    }
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::{
        AssistantTurn, BackendError, CancelSignal, ContentBlock, DEFAULT_MAX_TOKENS, Effort,
        MaxTokensSource, Message, ModelBackend, OutputCapResolution, SamplingParams, StopReason,
        StreamDelta, TerminalKind, ToolCallRequest, TransientKind, TurnRequest, Usage, UserBlock,
    };
    use async_trait::async_trait;
    use serde::{Serialize, de::DeserializeOwned};
    use serde_json::{Value, json};
    use std::sync::Arc;
    use std::time::Duration;

    fn round_trip<T>(value: &T)
    where
        T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let json = serde_json::to_string(value).expect("serialize");
        let back: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(value, &back, "round-trip should be lossless");
    }

    // ---- chat read timeout: the shared hung-call guard ---------------------

    #[test]
    fn assistant_turn_cost_serde() {
        let old = serde_json::json!({"content":[],"stop_reason":"EndTurn","usage":{"input_tokens":0,"output_tokens":0,"cache_read_tokens":null,"cache_write_tokens":null,"reasoning_tokens":null}});
        let mut turn: AssistantTurn = serde_json::from_value(old).unwrap();
        assert_eq!(turn.cost_usd, None);
        turn.cost_usd = Some(0.0123);
        assert_eq!(
            serde_json::from_str::<AssistantTurn>(&serde_json::to_string(&turn).unwrap()).unwrap(),
            turn
        );
    }

    #[allow(clippy::duration_suboptimal_units)]
    #[test]
    fn chat_read_timeout_is_pinned() {
        assert_eq!(super::CHAT_READ_TIMEOUT, Duration::from_mins(15));
        assert!(
            super::CHAT_READ_TIMEOUT > Duration::from_secs(409),
            "chat read timeout must exceed the measured 409 s worst legitimate turn (docs/design/07-num-ctx.md)"
        );
    }

    // --- the billed-token core (one definition for the whole workspace) ---

    #[test]
    fn billed_token_sum_sums_the_four_buckets_saturating() {
        assert_eq!(super::billed_token_sum(10, 2, 30, 4), 46);
        assert_eq!(
            super::billed_token_sum(u64::MAX, 1, 0, 0),
            u64::MAX,
            "saturating, never wrapping"
        );
    }

    #[test]
    fn usage_billed_tokens_unwraps_absent_cache_fields_to_zero() {
        let usage = Usage {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: Some(200),
            cache_write_tokens: Some(10),
            reasoning_tokens: Some(7),
        };
        assert_eq!(usage.billed_tokens(), 360);
        let cold = Usage {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
        };
        assert_eq!(cold.billed_tokens(), 150, "absent is zero for the budget");
    }

    // ---- helpers ----

    fn sample_tool_call() -> ToolCallRequest {
        ToolCallRequest {
            id: "call-1".to_string(),
            name: "read_file".to_string(),
            input: json!({ "path": "src/lib.rs" }),
        }
    }

    fn sample_usage() -> Usage {
        Usage {
            input_tokens: 1024,
            output_tokens: 256,
            cache_read_tokens: Some(800),
            cache_write_tokens: Some(128),
            reasoning_tokens: Some(64),
        }
    }

    fn sample_assistant_turn() -> AssistantTurn {
        AssistantTurn {
            content: vec![
                ContentBlock::Text("starting up".to_string()),
                ContentBlock::Reasoning {
                    text: "let me look at the file".to_string(),
                    opaque: Some("sig-abc".to_string()),
                },
                ContentBlock::ToolCall(sample_tool_call()),
                ContentBlock::Text(" — and then continue".to_string()),
            ],
            stop_reason: StopReason::ToolUse,
            usage: sample_usage(),
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        }
    }

    // ---- serde round-trips for every value type ----

    #[test]
    fn round_trip_tool_call_request() {
        round_trip(&sample_tool_call());
    }

    #[test]
    fn round_trip_content_block_all_variants() {
        round_trip(&ContentBlock::Text("hello".to_string()));
        round_trip(&ContentBlock::Reasoning {
            text: "thinking".to_string(),
            opaque: Some("sig-xyz".to_string()),
        });
        round_trip(&ContentBlock::Reasoning {
            text: "thinking".to_string(),
            opaque: None,
        });
        round_trip(&ContentBlock::ToolCall(sample_tool_call()));
    }

    #[test]
    fn round_trip_user_block_all_variants() {
        round_trip(&UserBlock::Text("please do the thing".to_string()));
        round_trip(&UserBlock::ToolResult {
            documents: Vec::new(),
            call_id: "call-1".to_string(),
            content: "ok: 3 lines".to_string(),
            is_error: false,
            images: Vec::new(),
        });
        round_trip(&UserBlock::ToolResult {
            documents: Vec::new(),
            call_id: "call-1".to_string(),
            content: "file not found".to_string(),
            is_error: true,
            images: Vec::new(),
        });
    }

    #[test]
    fn round_trip_message_both_variants() {
        let user = Message::User {
            content: vec![
                UserBlock::Text("hi".to_string()),
                UserBlock::ToolResult {
                    documents: Vec::new(),
                    call_id: "c1".to_string(),
                    content: "ok".to_string(),
                    is_error: false,
                    images: Vec::new(),
                },
            ],
        };
        round_trip(&user);

        let assistant = Message::Assistant {
            content: vec![
                ContentBlock::Text("sure".to_string()),
                ContentBlock::ToolCall(sample_tool_call()),
            ],
        };
        round_trip(&assistant);
    }

    #[test]
    fn round_trip_stop_reason_all_variants() {
        round_trip(&StopReason::EndTurn);
        round_trip(&StopReason::ToolUse);
        round_trip(&StopReason::MaxTokens);
        round_trip(&StopReason::StopSequence);
        round_trip(&StopReason::Other("filter_intervened".to_string()));
    }

    #[test]
    fn round_trip_usage_with_and_without_optionals() {
        round_trip(&sample_usage());
        round_trip(&Usage {
            input_tokens: 10,
            output_tokens: 0,
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
        });
    }

    #[test]
    fn round_trip_assistant_turn() {
        round_trip(&sample_assistant_turn());
    }

    #[test]
    fn round_trip_sampling_params() {
        let legacy = json!({"max_tokens": 256, "temperature": null, "stop_sequences": []});
        let params: SamplingParams = serde_json::from_value(legacy.clone()).unwrap();
        assert_eq!(params.effort, None);
        assert_eq!(serde_json::to_value(&params).unwrap(), legacy);
        for effort in [Effort::Low, Effort::Medium, Effort::High, Effort::Max] {
            round_trip(&SamplingParams {
                effort: Some(effort),
                ..params.clone()
            });
        }
    }

    // ---- absent != zero for Option<u32> in Usage ----

    #[test]
    fn usage_absent_is_distinct_from_zero() {
        // None and Some(0) must round-trip distinctly — this is the
        // "absent != zero" contract for provider-varying fields.
        let absent = Usage {
            input_tokens: 1,
            output_tokens: 1,
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
        };
        let zero = Usage {
            input_tokens: 1,
            output_tokens: 1,
            cache_read_tokens: Some(0),
            cache_write_tokens: Some(0),
            reasoning_tokens: Some(0),
        };
        assert_ne!(absent, zero);

        let absent_s = serde_json::to_string(&absent).expect("ser");
        let zero_s = serde_json::to_string(&zero).expect("ser");
        assert_ne!(absent_s, zero_s);
    }

    // ---- AssistantTurn helpers ----

    #[test]
    fn text_concatenates_only_text_blocks_in_order() {
        let turn = sample_assistant_turn();
        // Reasoning + ToolCall blocks are skipped; the two Text blocks
        // concatenate in declaration order.
        assert_eq!(turn.text(), "starting up — and then continue");
    }

    #[test]
    fn text_empty_when_no_text_blocks() {
        let turn = AssistantTurn {
            content: vec![
                ContentBlock::Reasoning {
                    text: "x".to_string(),
                    opaque: None,
                },
                ContentBlock::ToolCall(sample_tool_call()),
            ],
            stop_reason: StopReason::ToolUse,
            usage: sample_usage(),
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        };
        assert_eq!(turn.text(), "");
    }

    #[test]
    fn tool_calls_returns_each_call_in_order() {
        let c1 = ToolCallRequest {
            id: "id-1".to_string(),
            name: "a".to_string(),
            input: json!({}),
        };
        let c2 = ToolCallRequest {
            id: "id-2".to_string(),
            name: "b".to_string(),
            input: json!({"x": 1}),
        };
        let turn = AssistantTurn {
            content: vec![
                ContentBlock::Text("intro".to_string()),
                ContentBlock::ToolCall(c1.clone()),
                ContentBlock::Reasoning {
                    text: "midway".to_string(),
                    opaque: None,
                },
                ContentBlock::ToolCall(c2.clone()),
            ],
            stop_reason: StopReason::ToolUse,
            usage: sample_usage(),
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        };
        let calls = turn.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], &c1);
        assert_eq!(calls[1], &c2);
    }

    #[test]
    fn tool_calls_empty_when_no_tool_use() {
        let turn = AssistantTurn {
            content: vec![ContentBlock::Text("just words".to_string())],
            stop_reason: StopReason::EndTurn,
            usage: sample_usage(),
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        };
        assert!(turn.tool_calls().is_empty());
    }

    // ---- From<AssistantTurn> for Message ----

    #[test]
    fn from_assistant_turn_yields_assistant_message_with_identical_content() {
        let turn = sample_assistant_turn();
        let content_clone = turn.content.clone();
        let msg: Message = turn.into();
        match msg {
            Message::Assistant { content } => {
                assert_eq!(
                    content, content_clone,
                    "Message::Assistant.content must equal the turn's content"
                );
            }
            Message::User { .. } => panic!("expected Assistant variant"),
        }
    }

    // ---- BackendError: is_retryable across every variant ----

    #[test]
    fn is_retryable_is_true_only_for_transient() {
        let transient_kinds = [
            TransientKind::RateLimit,
            TransientKind::Overloaded,
            TransientKind::ServerError,
            TransientKind::Network,
            TransientKind::Timeout,
        ];
        for kind in transient_kinds {
            let with_hint = BackendError::Transient {
                kind,
                retry_after: Some(Duration::from_secs(2)),
            };
            assert!(with_hint.is_retryable(), "Transient {kind:?} retryable");
            let without_hint = BackendError::Transient {
                kind,
                retry_after: None,
            };
            assert!(without_hint.is_retryable());
            // Touch Display so coverage sees it.
            let _ = format!("{with_hint}");
        }

        // ContextLengthExceeded is deliberately NOT retryable here — the
        // loop must mutate the request first.
        let ctx = BackendError::ContextLengthExceeded;
        assert!(!ctx.is_retryable());
        assert!(format!("{ctx}").contains("context length"));

        for kind in [
            TerminalKind::UsageLimit,
            TerminalKind::Auth,
            TerminalKind::BadRequest,
            TerminalKind::UnknownModel,
            TerminalKind::SchemaRejected,
            TerminalKind::Other,
        ] {
            let term = BackendError::Terminal {
                kind,
                message: format!("term: {kind:?}"),
            };
            assert!(!term.is_retryable(), "Terminal {kind:?} not retryable");
            assert!(format!("{term}").contains("terminal"));
        }

        let proto = BackendError::Protocol {
            message: "unparsable".to_string(),
            raw: Some("{not json".to_string()),
        };
        assert!(!proto.is_retryable());
        assert!(!BackendError::Cancelled { partial: None }.is_retryable());
        let proto_no_raw = BackendError::Protocol {
            message: "schema drift".to_string(),
            raw: None,
        };
        assert!(!proto_no_raw.is_retryable());
        assert!(format!("{proto}").contains("protocol"));
        assert!(format!("{proto_no_raw}").contains("protocol"));
    }

    #[test]
    fn backend_error_implements_std_error() {
        // The trait bound is what callers will actually rely on, so prove
        // the wiring through a generic function.
        fn assert_error<E: std::error::Error>(_e: &E) {}
        let e = BackendError::ContextLengthExceeded;
        assert_error(&e);
    }

    // ---- TurnRequest borrows wire cleanly ----

    #[test]
    fn turn_request_borrows_compose() {
        let messages = vec![
            Message::User {
                content: vec![UserBlock::Text("hi".to_string())],
            },
            Message::Assistant {
                content: vec![ContentBlock::Text("hello".to_string())],
            },
        ];
        let tools: Vec<Value> = vec![json!({"name": "echo"})];
        let params = SamplingParams {
            max_tokens: 256,
            temperature: Some(0.0),
            stop_sequences: vec![],
            effort: None,
        };
        let req = TurnRequest {
            system: Some("you are a harness"),
            messages: &messages,
            tools: &tools,
            params: &params,
        };
        assert_eq!(req.system, Some("you are a harness"));
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.tools.len(), 1);
        assert_eq!(req.params.max_tokens, 256);
    }

    // ---- ModelBackend is dyn-compatible ----

    /// A tiny in-memory backend used to prove the trait is object-safe and
    /// the async wiring compiles.
    struct EchoBackend;

    #[async_trait]
    impl ModelBackend for EchoBackend {
        async fn turn(&self, req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
            // Echo back the last user text block, if any — otherwise empty.
            let echoed = req
                .messages
                .iter()
                .rev()
                .find_map(|m| match m {
                    Message::User { content } => content.iter().find_map(|b| match b {
                        UserBlock::Text(t) => Some(t.clone()),
                        UserBlock::ToolResult { .. } => None,
                    }),
                    Message::Assistant { .. } => None,
                })
                .unwrap_or_default();
            Ok(AssistantTurn {
                content: vec![ContentBlock::Text(echoed)],
                stop_reason: StopReason::EndTurn,
                usage: Usage {
                    input_tokens: 0,
                    output_tokens: 0,
                    cache_read_tokens: None,
                    cache_write_tokens: None,
                    reasoning_tokens: None,
                },
                cache_miss_reason: None,
                cache_diagnostics: None,
                cost_usd: None,
            })
        }
    }

    #[tokio::test]
    async fn model_backend_is_object_safe_and_invocable() {
        // Build a `dyn ModelBackend` — this is the routing shape the loop
        // will use. If the trait weren't object-safe, this line wouldn't
        // compile, which is the real assertion.
        let backend: std::sync::Arc<dyn ModelBackend> = std::sync::Arc::new(EchoBackend);

        let messages = vec![Message::User {
            content: vec![UserBlock::Text("ping".to_string())],
        }];
        let tools: Vec<Value> = vec![];
        let params = SamplingParams {
            max_tokens: 16,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &params,
        };
        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "ping");
        assert!(matches!(turn.stop_reason, StopReason::EndTurn));
        assert!(turn.tool_calls().is_empty());

        // And the From impl appends to history without per-variant remap.
        let msg: Message = turn.into();
        assert!(matches!(msg, Message::Assistant { .. }));
    }
    // ---- output_cap: the documented fallback + dyn-safety ----

    /// A mock overriding ONLY `turn` — the whole surface a backend had
    /// before `output_cap` existed — so the default resolution is what it
    /// must inherit.
    #[test]
    fn document_capability_defaults_fail_closed() {
        let backend: Arc<dyn ModelBackend> = Arc::new(TurnOnlyBackend);
        assert!(!backend.accepts_documents());
        let mock = crate::test_support::MockBackend::new(vec![]);
        assert!(!mock.accepts_documents());
        assert!(mock.with_accepts_documents(true).accepts_documents());
    }

    #[test]
    fn effort_uses_canonical_lowercase_spellings() {
        for (effort, spelling) in [
            (Effort::Low, "low"),
            (Effort::Medium, "medium"),
            (Effort::High, "high"),
            (Effort::Max, "max"),
        ] {
            assert_eq!(effort.as_str(), spelling);
            assert_eq!(spelling.parse::<Effort>().unwrap(), effort);
            assert_eq!(serde_json::to_value(effort).unwrap(), spelling);
            round_trip(&effort);
        }
        for unknown in ["Low", "", "extra_high"] {
            assert!(unknown.parse::<Effort>().is_err());
            assert!(serde_json::from_value::<Effort>(json!(unknown)).is_err());
        }
    }

    #[tokio::test]
    async fn cancellation_is_sticky_for_pending_and_late_waiters() {
        let signal = CancelSignal::new();
        let clone = signal.clone();
        let mut first = std::pin::pin!(signal.cancelled());
        let mut second = std::pin::pin!(clone.cancelled());
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(second.as_mut().poll(&mut cx).is_pending());
        assert!(!signal.is_cancelled());
        clone.cancel();
        signal.cancel();
        assert!(first.as_mut().poll(&mut cx).is_ready());
        assert!(second.as_mut().poll(&mut cx).is_ready());
        assert!(clone.is_cancelled());

        let signal = CancelSignal::new();
        signal.clone().cancel();
        assert!(std::pin::pin!(signal.cancelled()).poll(&mut cx).is_ready());
    }

    struct StreamingFallbackBackend {
        draws: std::sync::atomic::AtomicUsize,
        pending: bool,
    }

    #[async_trait]
    impl ModelBackend for StreamingFallbackBackend {
        async fn turn(&self, _req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
            self.draws
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.pending {
                std::future::pending().await
            } else {
                Ok(sample_assistant_turn())
            }
        }
    }

    #[tokio::test]
    async fn dyn_default_stream_projects_ordered_text_and_reasoning() {
        let backend = StreamingFallbackBackend {
            draws: 0.into(),
            pending: false,
        };
        let erased: &dyn ModelBackend = &backend;
        let params = stream_test_params();
        let req = stream_test_request(&params);
        let deltas = std::sync::Mutex::new(Vec::new());
        let result = erased
            .turn_stream(&req, &|delta| deltas.lock().unwrap().push(delta), None)
            .await
            .unwrap();
        let expected = sample_assistant_turn();
        assert_eq!(result, expected);
        let expected_deltas: Vec<_> = expected
            .content
            .into_iter()
            .filter_map(|block| match block {
                ContentBlock::Text(text) => Some(StreamDelta::Text(text)),
                ContentBlock::Reasoning { text, .. } => Some(StreamDelta::Reasoning(text)),
                ContentBlock::ToolCall(_) => None,
            })
            .collect();
        assert_eq!(deltas.into_inner().unwrap(), expected_deltas);
        assert_eq!(backend.draws.into_inner(), 1);
    }

    #[tokio::test]
    async fn dyn_default_stream_cancels_before_poll_and_during_a_pending_draw() {
        let backend = StreamingFallbackBackend {
            draws: 0.into(),
            pending: true,
        };
        let erased: &dyn ModelBackend = &backend;
        let params = stream_test_params();
        let req = stream_test_request(&params);
        let on_delta = |_| panic!("cancelled draw produced a delta");
        let pending_cancel = CancelSignal::new();
        let pre_cancel = CancelSignal::new();
        pre_cancel.cancel();
        let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
        let mut pre = std::pin::pin!(erased.turn_stream(&req, &on_delta, Some(&pre_cancel)));
        assert!(matches!(
            pre.as_mut().poll(&mut cx),
            std::task::Poll::Ready(Err(BackendError::Cancelled { partial: None }))
        ));
        assert_eq!(backend.draws.load(std::sync::atomic::Ordering::Relaxed), 0);

        let mut pending =
            std::pin::pin!(erased.turn_stream(&req, &on_delta, Some(&pending_cancel)));
        assert!(pending.as_mut().poll(&mut cx).is_pending());
        assert_eq!(backend.draws.load(std::sync::atomic::Ordering::Relaxed), 1);
        pending_cancel.cancel();
        assert!(matches!(
            pending.as_mut().poll(&mut cx),
            std::task::Poll::Ready(Err(BackendError::Cancelled { partial: None }))
        ));
    }

    fn stream_test_params() -> SamplingParams {
        SamplingParams {
            max_tokens: 16,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        }
    }

    fn stream_test_request(params: &SamplingParams) -> TurnRequest<'_> {
        TurnRequest {
            system: None,
            messages: &[],
            tools: &[],
            params,
        }
    }

    struct TurnOnlyBackend;

    #[async_trait]
    impl ModelBackend for TurnOnlyBackend {
        async fn turn(&self, _req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
            Ok(AssistantTurn {
                content: vec![ContentBlock::Text("ok".to_string())],
                stop_reason: StopReason::EndTurn,
                usage: Usage {
                    input_tokens: 1,
                    output_tokens: 1,
                    cache_read_tokens: None,
                    cache_write_tokens: None,
                    reasoning_tokens: None,
                },
                cache_miss_reason: None,
                cache_diagnostics: None,
                cost_usd: None,
            })
        }
    }

    /// The default `output_cap` is the documented fallback, reachable
    /// through an `Arc<dyn ModelBackend>` — the routing shape the loop
    /// uses, and the assertion that the new sync default method did not
    /// break object safety.
    #[tokio::test]
    async fn output_cap_default_is_the_fallback_through_dyn() {
        let backend: Arc<dyn ModelBackend> = Arc::new(TurnOnlyBackend);
        assert_eq!(
            backend.output_cap(Some(1000)),
            OutputCapResolution {
                max_tokens: DEFAULT_MAX_TOKENS,
                source: MaxTokensSource::Fallback,
            },
            "a backend overriding only `turn` must inherit the fallback resolution"
        );
        assert_eq!(DEFAULT_MAX_TOKENS, 32768);
        // And the mock still turns — the default method changed nothing.
        let messages = vec![Message::User {
            content: vec![UserBlock::Text("ping".to_string())],
        }];
        let tools: Vec<Value> = vec![];
        let params = SamplingParams {
            max_tokens: 16,
            temperature: None,
            stop_sequences: vec![],
            effort: None,
        };
        let req = TurnRequest {
            system: None,
            messages: &messages,
            tools: &tools,
            params: &params,
        };
        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "ok");
    }

    /// The default `context_limit` is `None` — no advertised context budget —
    /// reachable through an `Arc<dyn ModelBackend>` — the routing shape the
    /// loop uses, and the assertion that the new sync default method did not
    /// break object safety. `None` is the compaction gate: a backend that
    /// advertises no limit is never compacted by construction (design 08,
    /// "Compaction is Ollama-only").
    #[tokio::test]
    async fn context_limit_default_is_none_through_dyn() {
        let backend: Arc<dyn ModelBackend> = Arc::new(TurnOnlyBackend);
        assert_eq!(
            backend.context_limit(),
            None,
            "a backend overriding only `turn` must inherit the `None` default"
        );
    }

    /// `as_str` returns exactly the four pinned strings — the wire/record
    /// spelling is load-bearing (transcripts, run records, stderr).
    #[test]
    fn max_tokens_source_as_str_is_pinned() {
        assert_eq!(MaxTokensSource::Explicit.as_str(), "explicit");
        assert_eq!(MaxTokensSource::Table.as_str(), "table");
        assert_eq!(MaxTokensSource::Derived.as_str(), "derived");
        assert_eq!(MaxTokensSource::Clamped.as_str(), "clamped");
        assert_eq!(MaxTokensSource::Fallback.as_str(), "fallback");
    }
}

#[cfg(test)]
mod pricing_tests {
    use super::{Usage, prices_for_model};

    fn usage(input: u32, output: u32, cache_read: u32, cache_write: u32) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            cache_read_tokens: Some(cache_read),
            cache_write_tokens: Some(cache_write),
            reasoning_tokens: None,
        }
    }

    /// The table is pinned against a REAL run rather than a price page: this
    /// is the per-rung split somnus reported on 2026-09-21, and the consumer
    /// independently put the run at about $1.13.
    #[test]
    fn ergo_global_prices() {
        for model in ["amazon.ergo-1.0", "global.amazon.ergo-1.0"] {
            assert_eq!(
                prices_for_model(model),
                Some(super::ModelPrices {
                    input_micros_per_mtok: 1_000_000,
                    output_micros_per_mtok: 3_000_000,
                    cache_read_micros_per_mtok: 30_000,
                    cache_write_micros_per_mtok: 1_250_000,
                })
            );
        }
    }

    #[test]
    fn the_sonnet_table_reproduces_a_measured_run() {
        let prices = prices_for_model("claude-sonnet-5").expect("sonnet is priced");
        let rung1 = prices.cost_micros(&usage(2, 26_393, 0, 47_891));
        let rung2 = prices.cost_micros(&usage(20, 15_594, 434_196, 50_921));
        assert_eq!(
            rung1 + rung2,
            1_130_674,
            "the consumer independently put it at about $1.13"
        );
    }

    /// The whole reason the unit had to change: cache reads are cheap in
    /// money and identical in tokens.
    #[test]
    fn a_cache_read_bills_at_a_fiftieth_of_a_completion_token() {
        let prices = prices_for_model("claude-sonnet-5").expect("sonnet is priced");
        let read = prices.cost_micros(&usage(0, 0, 1_000_000, 0));
        let output = prices.cost_micros(&usage(0, 1_000_000, 0, 0));
        assert_eq!(read, 300_000);
        assert_eq!(output, 15_000_000);
        assert_eq!(output / read, 50);
    }

    #[test]
    fn anthropics_cache_multipliers_hold_for_every_priced_model() {
        for model in ["claude-sonnet-5", "claude-opus-5", "claude-haiku-4-5"] {
            let p = prices_for_model(model).expect("priced");
            assert_eq!(p.cache_read_micros_per_mtok * 10, p.input_micros_per_mtok);
            assert_eq!(
                p.cache_write_micros_per_mtok * 4,
                p.input_micros_per_mtok * 5
            );
        }
    }

    /// No fallback price: billing an unknown model at somebody else's rate
    /// produces a confident wrong number.
    #[test]
    fn an_unpriced_model_is_none_rather_than_a_guess() {
        assert!(prices_for_model("glm-5.3").is_none());
        assert!(prices_for_model("").is_none());
    }

    #[test]
    fn an_absent_cache_field_costs_nothing_rather_than_panicking() {
        let prices = prices_for_model("claude-sonnet-5").expect("priced");
        let bare = Usage {
            input_tokens: 1_000_000,
            output_tokens: 0,
            cache_read_tokens: None,
            cache_write_tokens: None,
            reasoning_tokens: None,
        };
        assert_eq!(prices.cost_micros(&bare), 3_000_000);
    }
}

/// Provider fallback text never embeds image payloads.
pub(crate) fn image_delivery_note(images: &[ToolImage], vision: bool) -> String {
    if images.is_empty() {
        return String::new();
    }
    let n = images.len();
    if vision {
        format!("\n[{n} image(s) returned; attached in the next user message]")
    } else {
        let types = images
            .iter()
            .map(|image| image.media_type.as_str())
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "\n[{n} image(s) omitted: the configured model is not marked vision-capable; media_type(s): {types}]"
        )
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn image_serde_preserves_legacy_bytes_and_message_compatibility() {
        let legacy = r#"{"ToolResult":{"call_id":"c1","content":"x","is_error":false}}"#;
        let mut block = UserBlock::ToolResult {
            documents: Vec::new(),
            call_id: "c1".into(),
            content: "x".into(),
            is_error: false,
            images: vec![],
        };
        assert_eq!(serde_json::to_string(&block).unwrap(), legacy);
        assert_eq!(serde_json::from_str::<UserBlock>(legacy).unwrap(), block);
        let message: Message = serde_json::from_str(r#"{"User":{"content":[{"ToolResult":{"call_id":"c","content":"t","is_error":false}}]}}"#).unwrap();
        assert!(
            matches!(&message, Message::User {content} if matches!(&content[0],UserBlock::ToolResult {images,..} if images.is_empty()))
        );
        if let UserBlock::ToolResult { images, .. } = &mut block {
            images.push(ToolImage {
                media_type: "image/png".into(),
                data: "eA==".into(),
            });
        }
        let json = serde_json::to_string(&block).unwrap();
        assert_eq!(
            json,
            r#"{"ToolResult":{"call_id":"c1","content":"x","is_error":false,"images":[{"media_type":"image/png","data":"eA=="}]}}"#
        );
        assert_eq!(serde_json::from_str::<UserBlock>(&json).unwrap(), block);
    }
}

pub(crate) fn document_delivery_note(documents: &[ToolDocument]) -> String {
    if documents.is_empty() {
        String::new()
    } else {
        format!(
            "\n[{} document(s) omitted: this backend cannot accept document blocks; extracted text is included above]",
            documents.len()
        )
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;
    #[test]
    fn document_serde_and_delivery_note() {
        let doc = ToolDocument {
            media_type: "application/pdf".into(),
            data: "eA==".into(),
        };
        let block = UserBlock::ToolResult {
            call_id: "c".into(),
            content: "text".into(),
            is_error: false,
            images: vec![],
            documents: vec![doc.clone()],
        };
        let raw = serde_json::to_string(&block).unwrap();
        assert_eq!(serde_json::from_str::<UserBlock>(&raw).unwrap(), block);
        assert_eq!(document_delivery_note(&[]), "");
        let note = document_delivery_note(&[doc]);
        assert!(note.starts_with('\n'));
        assert!(note.contains("1 document(s)"));
        assert!(note.contains("cannot accept document blocks"));
    }
}
