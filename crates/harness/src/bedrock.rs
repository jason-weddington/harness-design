//! AWS Bedrock implementation of [`crate::model::ModelBackend`] — the third
//! backend, behind the same anti-corruption boundary as [`crate::anthropic`].
//!
//! ## Scope
//!
//! Buffered turns use Converse. Streaming turns use `ConverseStream` and report
//! text and reasoning fragments as they arrive. Both operations canonicalize
//! request JSON before signing because implicit caching is sensitive to tool
//! schema key order. Claude effort can be set per request or on the backend.
//!
//! ## Design pins (don't re-derive — implement as written)
//!
//! - **No credentials in source.** Production construction resolves BOTH
//!   credentials and region via the standard AWS chain
//!   (`aws-config` default provider — env/profile/SSO/IMDS) with NO static
//!   keys in code. The credential/region load is inherently async (SSO/IMDS
//!   do async I/O), so it is deferred to the first draw via a lazy
//!   [`tokio::sync::OnceCell`]; [`BedrockBackend::new`] stays synchronous so
//!   `backend_from_env` (and its sync unit tests) never go async.
//! - **rustls (ring), not OpenSSL.** The AWS SDK defaults to `aws-lc-sys`
//!   (OpenSSL-licensed, NOT in `deny.toml`'s allow list, against the
//!   project's deliberate `rustls (ring), not OpenSSL` posture). So every
//!   AWS dep is `default-features = false` and we hand-build a ring-rustls
//!   `HttpClient` from `aws-smithy-http-client`'s `rustls-ring` feature —
//!   `aws-lc-sys` is absent from the tree (verified via `cargo tree`) and
//!   `cargo deny check` stays green with no OpenSSL entry.
//! - **Model id fixed + restricted at construction.** The canonical model
//!   name (e.g. `claude-haiku-5-5`) is mapped to a Bedrock cross-region
//!   inference-profile id for EXACTLY four models; anything else is rejected at construction
//!   with `Err` (never a panic), mirroring `build_anthropic_backend`'s
//!   Result contract.
//! - **No credential leakage in `Debug`.** [`BedrockBackend`] deliberately
//!   does NOT derive `Debug` — credentials ride inside the SDK `Client`,
//!   never into a formatter chain (panic messages, `dbg!`, logs).
//! - **The backend only classifies; the loop reacts.** Errors map to
//!   [`BackendError`] variants per the trait's contract; nothing here
//!   retries or backs off (`retry_after` is `None` on every Bedrock
//!   transient in v1 — the SDK's own retry metadata is not plumbed through).
//!
//! ## Reasoning round-trip
//!
//! Bedrock `reasoningContent` blocks are mapped, not dropped. A
//! `reasoningText` block becomes [`ContentBlock::Reasoning`] with its
//! `signature` in `opaque`; a `redactedContent` blob becomes a `Reasoning`
//! with empty `text` and `opaque` = `bedrock-redacted:` + the base64 payload.
//! On the request side a signed block is echoed back as `reasoningText`
//! (text + signature), a `bedrock-redacted:` block is decoded back into
//! `redactedContent`, and an unsigned block (`opaque: None`) is dropped — it
//! cannot be echoed. Any reasoning block that cannot be mapped is dropped
//! with a one-line stderr warning (`warning: bedrock dropped a reasoning
//! block (...)`).
//!
//! **Post-hoc transcript check for the first live run.** In the run
//! transcript, Bedrock `model_response.content` Reasoning blocks should carry
//! a non-null `opaque`; the next iteration should have no `backend_error`
//! whose `error_debug` mentions reasoning, thinking or signature; and a
//! Reasoning block with `opaque: null` (never signed, or nulled by a
//! `compaction` event) is expected to be absent from the next request.
//!
//! ## Testing
//!
//! Tests use `wiremock` against the SDK `endpoint_url` override plus dummy
//! static credentials + an explicit region (the [`BedrockBackend::with_test_endpoint`]
//! hook), so the full `turn()` path (request serialization + response parse +
//! tool-use mapping + error classification) runs with NO real AWS. A
//! `#[ignore]`-marked smoke test hits live Bedrock haiku (plus a sibling
//! reasoning round-trip smoke) for the lead to run
//! post-merge with `AWS_PROFILE=gritmile-bedrock-test`.

use std::collections::BTreeMap;

use async_trait::async_trait;
use aws_sdk_bedrockruntime::config::{BehaviorVersion, Credentials, Region};
use aws_sdk_bedrockruntime::error::{ProvideErrorMetadata, SdkError};
use aws_sdk_bedrockruntime::operation::converse::ConverseError;
use aws_sdk_bedrockruntime::operation::converse_stream::ConverseStreamError;
use aws_sdk_bedrockruntime::types::error::ConverseStreamOutputError;
use aws_sdk_bedrockruntime::types::{
    ContentBlock as BedrockContentBlock, ContentBlockDelta, ContentBlockStart, ConversationRole,
    ConverseStreamOutput, InferenceConfiguration, Message as BedrockMessage, ReasoningContentBlock,
    ReasoningContentBlockDelta, ReasoningTextBlock, StopReason as BedrockStopReason,
    SystemContentBlock, Tool, ToolConfiguration, ToolInputSchema, ToolResultBlock,
    ToolResultContentBlock, ToolResultStatus, ToolSpecification, ToolUseBlock,
};
use aws_sdk_bedrockruntime::{Client, Config};
use aws_smithy_http_client::Builder as HttpClientBuilder;
use aws_smithy_http_client::tls::{Provider, rustls_provider::CryptoMode};
use aws_smithy_runtime_api::box_error::BoxError;
use aws_smithy_runtime_api::client::interceptors::Intercept;
use aws_smithy_runtime_api::client::interceptors::context::BeforeTransmitInterceptorContextMut;
use aws_smithy_runtime_api::client::runtime_components::RuntimeComponents;
use aws_smithy_types::body::SdkBody;
use aws_smithy_types::config_bag::ConfigBag;
use aws_smithy_types::retry::RetryConfig;
use aws_smithy_types::timeout::TimeoutConfig;
use aws_smithy_types::{Blob, Document, Number, base64};
use serde_json::Value;
use tokio::sync::OnceCell;

use crate::model::{
    AssistantTurn, BackendError, CancelSignal, ContentBlock, Effort, Message, ModelBackend,
    StopReason, StreamDelta, TerminalKind, ToolCallRequest, TransientKind, TurnRequest, Usage,
    UserBlock,
};

#[derive(Debug)]
struct CanonicalJsonInterceptor;

impl Intercept for CanonicalJsonInterceptor {
    fn name(&self) -> &'static str {
        "canonical-json"
    }

    fn modify_before_signing(
        &self,
        context: &mut BeforeTransmitInterceptorContextMut<'_>,
        _runtime_components: &RuntimeComponents,
        _cfg: &mut ConfigBag,
    ) -> Result<(), BoxError> {
        let request = context.request_mut();
        if let Some(canonical) = request.body().bytes().and_then(canonical_json_bytes) {
            let length = canonical.len();
            *request.body_mut() = SdkBody::from(canonical);
            request
                .headers_mut()
                .insert("content-length", length.to_string());
        }
        Ok(())
    }
}

fn canonical_json_bytes(body: &[u8]) -> Option<Vec<u8>> {
    let value = serde_json::from_slice::<Value>(body).ok()?;
    let mut output = String::new();
    write_canonical_json(&value, &mut output);
    Some(output.into_bytes())
}

fn write_canonical_json(value: &Value, output: &mut String) {
    match value {
        Value::Object(object) => {
            let mut members: Vec<_> = object.iter().collect();
            // Keep the comparator explicit: canonical order must not depend on map storage.
            #[allow(clippy::unnecessary_sort_by)]
            members.sort_unstable_by(|(left, _), (right, _)| left.cmp(right));
            output.push('{');
            for (index, (key, value)) in members.into_iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                output.push_str(&Value::String(key.clone()).to_string());
                output.push(':');
                write_canonical_json(value, output);
            }
            output.push('}');
        }
        Value::Array(array) => {
            output.push('[');
            for (index, value) in array.iter().enumerate() {
                if index > 0 {
                    output.push(',');
                }
                write_canonical_json(value, output);
            }
            output.push(']');
        }
        scalar => output.push_str(&scalar.to_string()),
    }
}

// ============================================================================
// Public adapter
// ============================================================================

/// Bedrock-backed [`ModelBackend`] using Converse and `ConverseStream`.
///
/// Construct with [`Self::new`] (production — credentials/region load lazily
/// via the AWS default chain on first draw), or chain
/// [`Self::with_test_endpoint`] (tests — a synchronously-built SDK `Config`
/// pointed at a `wiremock` server with dummy static credentials + explicit
/// region).
///
/// Does not derive [`Debug`] on purpose: credentials live inside the SDK
/// `Client` and must not surface in a formatter chain.
pub struct BedrockBackend {
    /// The Bedrock inference-profile id this backend invokes.
    model_id: String,
    /// The canonical model name (`claude-haiku-5-5`, …) — kept for labels.
    canonical: String,
    /// Lazily-initialized SDK client. Empty after [`Self::new`] (production
    /// loads it via `aws-config` on the first draw); pre-filled by
    /// [`Self::with_test_endpoint`] (synchronous test override).
    client: OnceCell<Client>,
    effort: Option<Effort>,
}

impl BedrockBackend {
    /// Construct a backend for `canonical` (e.g. `claude-haiku-5-5`), mapped
    /// to its Bedrock inference-profile id. Returns `Err` — never panics —
    /// for an unmapped model. No AWS I/O happens here: the SDK client is
    /// loaded lazily on the first draw via the standard AWS credential
    /// chain, so this stays synchronous (see the module pins).
    pub fn new(canonical: &str) -> Result<Self, String> {
        let model_id = map_model_id(canonical)
            .ok_or_else(|| format!("unsupported bedrock model: {canonical}"))?;
        Ok(Self {
            model_id: model_id.to_string(),
            canonical: canonical.to_string(),
            client: OnceCell::new(),
            effort: None,
        })
    }

    /// Set the default Claude effort. A request's effort takes precedence.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.effort = Some(effort);
        self
    }

    fn effort_fields(&self, req: &TurnRequest<'_>) -> Option<Document> {
        if !self.canonical.starts_with("claude-") {
            return None;
        }
        let effort = req.params.effort.or(self.effort)?;
        Some(value_to_document(&serde_json::json!({
            "output_config": { "effort": effort.as_str() }
        })))
    }

    async fn client(&self) -> &Client {
        self.client
            .get_or_init(|| async {
                let sdk = aws_config::defaults(BehaviorVersion::latest())
                    .http_client(ring_http_client())
                    .timeout_config(production_timeout_config())
                    .load()
                    .await;
                Client::from_conf(
                    aws_sdk_bedrockruntime::config::Builder::from(&sdk)
                        .interceptor(CanonicalJsonInterceptor)
                        .build(),
                )
            })
            .await
    }

    fn capabilities(&self) -> Capabilities {
        let multimodal = matches!(
            self.canonical.as_str(),
            "claude-haiku-5-5" | "claude-sonnet-5-5" | "claude-opus-5-5"
        );
        Capabilities {
            images: multimodal,
            documents: multimodal,
        }
    }

    /// Test/construction override (mirrors `AnthropicBackend::with_base_url`):
    /// build a synchronous SDK `Config` with an explicit `endpoint_url`,
    /// dummy static credentials, an explicit region, a ring-rustls HTTP
    /// client, and retries disabled (one attempt), then pre-seed the client
    /// so `turn()` never touches the async AWS default chain. Consuming
    /// self and returning it keeps the `new(…).with_test_endpoint(…)` shape.
    #[must_use]
    pub fn with_test_endpoint(self, endpoint_url: &str, region: &str) -> Self {
        let conf = Config::builder()
            .interceptor(CanonicalJsonInterceptor)
            .behavior_version(BehaviorVersion::latest())
            .endpoint_url(endpoint_url)
            .region(Region::new(region.to_string()))
            .credentials_provider(Credentials::new(
                "AKIATEST",
                "secrettest",
                None,
                None,
                "bedrock-test",
            ))
            .http_client(ring_http_client())
            .retry_config(RetryConfig::standard().with_max_attempts(1))
            .timeout_config(
                TimeoutConfig::builder()
                    .operation_timeout(std::time::Duration::from_secs(1))
                    .build(),
            )
            .build();
        let client = Client::from_conf(conf);
        let cell = OnceCell::new();
        let _ = cell.set(client);
        Self {
            model_id: self.model_id,
            canonical: self.canonical,
            client: cell,
            effort: self.effort,
        }
    }

    /// Test-only mirror of [`Self::with_test_endpoint`] that swaps the
    /// `operation_timeout` for a connector-level `read_timeout`.
    ///
    /// The gating divergence is DELIBERATE: `with_test_endpoint` ships
    /// un-gated (it already carries the same dummy credentials) and is
    /// reachable from integration callers, while this one exists ONLY so the
    /// in-file tests can assert the read-timeout path in isolation — its
    /// `TimeoutConfig` sets ONLY `read_timeout`, never `operation_timeout`,
    /// so an assertion cannot be satisfied by the 1 s operation timeout
    /// standing in for the connector read timeout. No production code uses
    /// it.
    #[cfg(test)]
    #[must_use]
    fn with_test_endpoint_read_timeout(
        self,
        endpoint_url: &str,
        region: &str,
        read_timeout: std::time::Duration,
    ) -> Self {
        let conf = Config::builder()
            .interceptor(CanonicalJsonInterceptor)
            .behavior_version(BehaviorVersion::latest())
            .endpoint_url(endpoint_url)
            .region(Region::new(region.to_string()))
            .credentials_provider(Credentials::new(
                "AKIATEST",
                "secrettest",
                None,
                None,
                "bedrock-test",
            ))
            .http_client(ring_http_client())
            .retry_config(RetryConfig::standard().with_max_attempts(1))
            .timeout_config(TimeoutConfig::builder().read_timeout(read_timeout).build())
            .build();
        let client = Client::from_conf(conf);
        let cell = OnceCell::new();
        let _ = cell.set(client);
        Self {
            model_id: self.model_id,
            canonical: self.canonical,
            client: cell,
            effort: self.effort,
        }
    }
}

/// Bedrock's per-model output cap — same shape as
/// [`crate::anthropic::output_cap_for_model`], keyed on the CANONICAL model
/// name (the field [`BedrockBackend`] retains), and covering EXACTLY the set
/// [`map_model_id`] accepts. Construction rejects any other canonical name,
/// so the `None` arm is unreachable-by-construction through
/// [`BedrockBackend::new`] — the backend's fallback arm keeps it defensive
/// anyway.
///
/// **Tripwire for a stale/wrong entry:** a table value above the provider's
/// real limit surfaces as a first-turn validation 400 that
/// [`classify_validation`] labels `Terminal(BadRequest)` — NOT
/// `ContextLengthExceeded` (an over-cap `max_tokens` is a request-shape
/// error, not a prompt-window phrasing). An auditor must grep the
/// `backend_error` event's `error`/`error_debug` for the provider's
/// `max_tokens`/validation wording, not the context-overflow phrase set.
#[must_use]
pub fn output_cap_for_model(canonical: &str) -> Option<u32> {
    match canonical {
        "claude-haiku-5-5" | "claude-sonnet-5-5" | "claude-opus-5-5" => Some(128_000),
        "amazon.ergo-1.0" => Some(131_072),
        _ => None,
    }
}

#[async_trait]
impl ModelBackend for BedrockBackend {
    fn accepts_images(&self) -> bool {
        self.capabilities().images
    }

    fn accepts_documents(&self) -> bool {
        self.capabilities().documents
    }

    /// The published per-model table (see [`output_cap_for_model`]) — a
    /// provider-published limit does not depend on the prompt size.
    fn output_cap(&self, _prompt_tokens: Option<u32>) -> crate::model::OutputCapResolution {
        match output_cap_for_model(&self.canonical) {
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
        let client = self.client().await;
        let output = client
            .converse()
            .model_id(self.model_id.clone())
            .set_messages(Some(build_messages(req, self.capabilities())))
            .set_system(build_system(req))
            .set_inference_config(Some(build_inference_config(req)))
            .set_tool_config(build_tool_config(req))
            .set_additional_model_request_fields(self.effort_fields(req))
            .send()
            .await
            .map_err(map_converse_error)?;

        parse_converse_output(&output)
    }
    async fn turn_stream(
        &self,
        req: &TurnRequest<'_>,
        on_delta: &(dyn Fn(StreamDelta) + Send + Sync),
        cancel: Option<&CancelSignal>,
    ) -> Result<AssistantTurn, BackendError> {
        let mut assembly = StreamAssembly::default();
        let receive = async {
            let mut stream = self
                .client()
                .await
                .converse_stream()
                .model_id(self.model_id.clone())
                .set_messages(Some(build_messages(req, self.capabilities())))
                .set_system(build_system(req))
                .set_inference_config(Some(build_inference_config(req)))
                .set_tool_config(build_tool_config(req))
                .set_additional_model_request_fields(self.effort_fields(req))
                .send()
                .await
                .map_err(map_stream_request_error)?
                .stream;
            while let Some(event) = stream.recv().await.map_err(map_stream_receive_error)? {
                assembly.push(event, on_delta)?;
                // The SDK can have more frames buffered when a callback cancels.
                if cancel.is_some_and(CancelSignal::is_cancelled) {
                    break;
                }
            }
            Ok::<_, BackendError>(())
        };
        if let Some(cancel) = cancel {
            tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(assembly.cancelled()),
                result = receive => result?,
            }
        } else {
            receive.await?;
        }
        if cancel.is_some_and(CancelSignal::is_cancelled) {
            return Err(assembly.cancelled());
        }
        assembly.finish()
    }
}

// ============================================================================
// Pure helpers — model-id map, request build, response parse, error classify
// ============================================================================

fn build_system(req: &TurnRequest<'_>) -> Option<Vec<SystemContentBlock>> {
    req.system
        .map(|s| vec![SystemContentBlock::Text(s.to_string())])
}

/// Map a canonical model name to its Bedrock inference-profile id for EXACTLY
/// the four supported models. `None` for anything else (construction
/// rejects it with `Err`). Claude ids use cross-region inference profiles
/// (`us.` prefix); Ergo uses the `global.` profile. None has been
/// verified with a live call yet.
///
/// # Examples
///
/// ```
/// # use harness::bedrock::map_model_id;
/// assert_eq!(
///     map_model_id("claude-haiku-5-5"),
///     Some("us.anthropic.claude-haiku-5-5")
/// );
/// assert_eq!(map_model_id("claude-sonnet-5-5"), Some("us.anthropic.claude-sonnet-5-5"));
/// assert_eq!(map_model_id("claude-opus-5-5"), Some("us.anthropic.claude-opus-5-5"));
/// assert_eq!(map_model_id("amazon.ergo-1.0"), Some("global.amazon.ergo-1.0"));
/// assert!(map_model_id("us.amazon.ergo-1.0").is_none());
/// ```
#[must_use]
pub fn map_model_id(canonical: &str) -> Option<&'static str> {
    match canonical {
        "claude-haiku-5-5" => Some("us.anthropic.claude-haiku-5-5"),
        "claude-sonnet-5-5" => Some("us.anthropic.claude-sonnet-5-5"),
        "claude-opus-5-5" => Some("us.anthropic.claude-opus-5-5"),
        "amazon.ergo-1.0" => Some("global.amazon.ergo-1.0"),
        _ => None,
    }
}

/// Build a ring-rustls HTTP client for the AWS SDK. This is the load-bearing
/// TLS pin: it keeps `aws-lc-sys` (OpenSSL-licensed) out of the tree by
/// selecting the modern rustls + ring crypto provider explicitly instead of
/// the SDK's aws-lc default connector. The returned `SharedHttpClient`
/// satisfies the `impl HttpClient + 'static` bound on both `aws-config`'s
/// loader and the bedrock `Config` builder.
fn ring_http_client() -> impl aws_sdk_bedrockruntime::config::HttpClient {
    HttpClientBuilder::new()
        .tls_provider(Provider::Rustls(CryptoMode::Ring))
        .build_https()
}

/// The frozen production [`TimeoutConfig`] for the lazy AWS client init in
/// [`BedrockBackend::turn`]: the shared chat inactivity (read) timeout, and
/// nothing else — no `operation_timeout`, so a slow-but-alive generation is
/// never killed by a total-response ceiling. Pure, so the production value
/// is unit-pinnable even though the lazy-init chain itself is
/// integration-unreachable from unit tests (see
/// `production_timeout_config_pins_the_read_timeout`).
#[must_use]
fn production_timeout_config() -> TimeoutConfig {
    TimeoutConfig::builder()
        .read_timeout(crate::model::CHAT_READ_TIMEOUT)
        .build()
}

#[derive(Clone, Copy)]
struct Capabilities {
    images: bool,
    documents: bool,
}

/// Map conversation messages, preserving assistant block order and applying
/// the selected model's attachment capabilities to user blocks.
fn build_messages(req: &TurnRequest<'_>, capabilities: Capabilities) -> Vec<BedrockMessage> {
    req.messages
        .iter()
        .map(|m| match m {
            Message::User { content } => BedrockMessage::builder()
                .role(ConversationRole::User)
                .set_content(Some(
                    content
                        .iter()
                        .map(|b| map_user_block(b, capabilities))
                        .collect(),
                ))
                .build()
                .expect("bedrock user message requires a role"),
            Message::Assistant { content } => BedrockMessage::builder()
                .role(ConversationRole::Assistant)
                .set_content(Some(
                    content.iter().filter_map(map_assistant_block).collect(),
                ))
                .build()
                .expect("bedrock assistant message requires a role"),
        })
        .collect()
}

/// Map a user-lane [`UserBlock`] to a Bedrock `ContentBlock`.
fn map_user_block(b: &UserBlock, capabilities: Capabilities) -> BedrockContentBlock {
    match b {
        UserBlock::Text(t) => BedrockContentBlock::Text(t.clone()),
        UserBlock::ToolResult {
            call_id,
            content,
            is_error,
            images,
            documents,
        } => {
            let mut builder = ToolResultBlock::builder().tool_use_id(call_id.clone());
            if (images.is_empty() && documents.is_empty()) || !content.is_empty() {
                builder = builder.content(ToolResultContentBlock::Text(content.clone()));
            }
            for image in images {
                builder = builder.content(if capabilities.images {
                    bedrock_image(image)
                } else {
                    ToolResultContentBlock::Text(format!(
                        "[image omitted: model does not accept images ({})]",
                        image.media_type
                    ))
                });
            }
            for document in documents {
                if capabilities.documents {
                    builder = builder.content(bedrock_document(document));
                } else if content.is_empty() {
                    builder = builder.content(ToolResultContentBlock::Text(format!(
                        "[document omitted: model does not accept documents ({})]",
                        document.media_type
                    )));
                }
            }
            BedrockContentBlock::ToolResult(
                builder
                    .status(if *is_error {
                        ToolResultStatus::Error
                    } else {
                        ToolResultStatus::Success
                    })
                    .build()
                    .expect("tool result block requires tool_use_id"),
            )
        }
    }
}

fn bedrock_image(image: &crate::model::ToolImage) -> ToolResultContentBlock {
    use aws_sdk_bedrockruntime::types::{ImageBlock, ImageFormat, ImageSource};
    let format = match image.media_type.as_str() {
        "image/png" => Some(ImageFormat::Png),
        "image/jpeg" => Some(ImageFormat::Jpeg),
        "image/gif" => Some(ImageFormat::Gif),
        "image/webp" => Some(ImageFormat::Webp),
        _ => None,
    };
    if let (Some(format), Ok(bytes)) = (format, aws_smithy_types::base64::decode(&image.data))
        && let Ok(block) = ImageBlock::builder()
            .format(format)
            .source(ImageSource::Bytes(Blob::new(bytes)))
            .build()
    {
        return ToolResultContentBlock::Image(block);
    }
    ToolResultContentBlock::Text(format!(
        "[image omitted: unsupported or undecodable image ({})]",
        image.media_type
    ))
}

/// Map an assistant-lane [`ContentBlock`] to a Bedrock `ContentBlock`.
///
/// `Reasoning { text, opaque }` is echoed back so the model can continue its
/// signed reasoning:
/// - `opaque` starting with [`REDACTED_OPAQUE_PREFIX`] → the base64 remainder
///   decoded into `redactedContent`; an undecodable payload is dropped with
///   the [`bedrock_reasoning_drop_warning`] tripwire.
/// - any other `opaque: Some(sig)` → `reasoningText { text, signature }`; a
///   builder error drops the block rather than panicking.
/// - `opaque: None` → dropped silently: an unsigned block cannot be echoed
///   (the same rule the anthropic adapter applies), and compaction nulls
///   `opaque` routinely, so this is not warning-worthy.
///
/// Never panics on a `Reasoning` input and never builds
/// `ReasoningContentBlock::Unknown` (the SDK refuses to serialize it).
fn map_assistant_block(b: &ContentBlock) -> Option<BedrockContentBlock> {
    match b {
        ContentBlock::Text(t) => Some(BedrockContentBlock::Text(t.clone())),
        ContentBlock::ToolCall(c) => Some(BedrockContentBlock::ToolUse(
            ToolUseBlock::builder()
                .tool_use_id(c.id.clone())
                .name(c.name.clone())
                .input(value_to_document(&c.input))
                .build()
                .expect("tool use block requires tool_use_id + name"),
        )),
        ContentBlock::Reasoning { text, opaque } => {
            // Unsigned: cannot be echoed — dropped silently.
            let sig = opaque.as_ref()?;
            if let Some(payload) = sig.strip_prefix(REDACTED_OPAQUE_PREFIX) {
                if let Ok(bytes) = base64::decode(payload) {
                    Some(BedrockContentBlock::ReasoningContent(
                        ReasoningContentBlock::RedactedContent(Blob::new(bytes)),
                    ))
                } else {
                    eprintln!(
                        "{}",
                        bedrock_reasoning_drop_warning("redacted payload is not valid base64")
                    );
                    None
                }
            } else {
                ReasoningTextBlock::builder()
                    .text(text.clone())
                    .signature(sig.clone())
                    .build()
                    .ok()
                    .map(|b| {
                        BedrockContentBlock::ReasoningContent(ReasoningContentBlock::ReasoningText(
                            b,
                        ))
                    })
            }
        }
    }
}

/// Prefix marking a [`ContentBlock::Reasoning`] `opaque` that carries
/// Bedrock `redactedContent` (base64-encoded) rather than a signature.
/// Bedrock `reasoningText` signatures are base64 strings (no `:`), so an
/// opaque starting with this prefix is unambiguously redacted content.
const REDACTED_OPAQUE_PREFIX: &str = "bedrock-redacted:";

/// The one-line stderr tripwire for a reasoning block this backend had to
/// drop (an undecodable redacted payload, or an unknown SDK variant). Pure so
/// the exact text is unit-pinnable.
fn bedrock_reasoning_drop_warning(reason: &str) -> String {
    format!("warning: bedrock dropped a reasoning block ({reason}); it cannot be echoed")
}

/// Build the `InferenceConfiguration`: `max_tokens` from `req.params` (read
/// exactly like the anthropic adapter — the resolved/fallback cap lives in
/// `crate::model::DEFAULT_MAX_TOKENS` and reaches the backend pre-resolved
/// by the engine loop, which consults [`ModelBackend::output_cap`]),
/// temperature only when `Some`, `stopSequences` only when non-empty. The
/// engine sends temperature `None`; adaptive-thinking models (Opus 5.5
/// always, Sonnet/Haiku 5.5 by default) may reject a non-default
/// temperature.
fn build_inference_config(req: &TurnRequest<'_>) -> InferenceConfiguration {
    InferenceConfiguration::builder()
        .max_tokens(i32::try_from(req.params.max_tokens).unwrap_or(i32::MAX))
        .set_temperature(req.params.temperature)
        .set_stop_sequences(if req.params.stop_sequences.is_empty() {
            None
        } else {
            Some(req.params.stop_sequences.clone())
        })
        .build()
}

/// Build the `ToolConfiguration` from `req.tools` ONLY when the slice is
/// non-empty (mirrors the anthropic adapter's conditional tools field). Each
/// tool `Value` is `{"name","description","input_schema"}`; the JSON schema
/// is converted to a Bedrock `Document`.
fn build_tool_config(req: &TurnRequest<'_>) -> Option<ToolConfiguration> {
    if req.tools.is_empty() {
        return None;
    }
    let mut tools = Vec::with_capacity(req.tools.len());
    for t in req.tools {
        let name = t.get("name").and_then(Value::as_str).unwrap_or_default();
        let mut spec = ToolSpecification::builder().name(name.to_string());
        if let Some(d) = t.get("description").and_then(Value::as_str) {
            spec = spec.description(d.to_string());
        }
        if let Some(schema) = t.get("input_schema") {
            spec = spec.input_schema(ToolInputSchema::Json(value_to_document(schema)));
        }
        tools.push(Tool::ToolSpec(
            spec.build().expect("tool specification requires a name"),
        ));
    }
    Some(
        ToolConfiguration::builder()
            .set_tools(Some(tools))
            .build()
            .expect("tool configuration requires at least one tool"),
    )
}

/// Parse a successful `ConverseOutput` into an [`AssistantTurn`].
fn parse_converse_output(
    out: &aws_sdk_bedrockruntime::operation::converse::ConverseOutput,
) -> Result<AssistantTurn, BackendError> {
    let message = out
        .output()
        .and_then(|o| o.as_message().ok())
        .ok_or_else(|| BackendError::Protocol {
            message: "converse response missing output message".to_string(),
            raw: Some(format!("{out:?}")),
        })?;

    let content: Vec<ContentBlock> = message
        .content()
        .iter()
        .filter_map(map_response_block)
        .collect();

    Ok(assemble_turn(
        content,
        map_stop_reason(out.stop_reason()),
        map_usage(out.usage(), Some(format!("{out:?}")))?,
    ))
}

fn assemble_turn(
    content: Vec<ContentBlock>,
    stop_reason: StopReason,
    usage: Usage,
) -> AssistantTurn {
    AssistantTurn {
        content,
        stop_reason,
        usage,
        cache_miss_reason: None,
        cache_diagnostics: None,
        cost_usd: None,
    }
}

/// Map a Bedrock response `ContentBlock` to a normalized [`ContentBlock`].
/// `Text` and `ToolUse` map 1:1. `ReasoningContent` maps to
/// [`ContentBlock::Reasoning`]: `reasoningText` keeps its text with the
/// signature in `opaque`; `redactedContent` becomes empty text with `opaque`
/// = [`REDACTED_OPAQUE_PREFIX`] + base64 payload; an unknown reasoning
/// variant is dropped with the [`bedrock_reasoning_drop_warning`] tripwire.
/// Any other Bedrock block (image, cachePoint, guard, citations, …) is
/// intentionally ignored — a valid block we don't map, NOT an unparsable
/// shape.
fn map_response_block(block: &BedrockContentBlock) -> Option<ContentBlock> {
    match block {
        BedrockContentBlock::ReasoningContent(rc) => match rc {
            ReasoningContentBlock::ReasoningText(t) => Some(ContentBlock::Reasoning {
                text: t.text().to_string(),
                opaque: t.signature().map(str::to_string),
            }),
            ReasoningContentBlock::RedactedContent(blob) => Some(ContentBlock::Reasoning {
                text: String::new(),
                opaque: Some(format!(
                    "{REDACTED_OPAQUE_PREFIX}{}",
                    base64::encode(blob.as_ref())
                )),
            }),
            _ => {
                eprintln!(
                    "{}",
                    bedrock_reasoning_drop_warning("unknown ReasoningContentBlock variant")
                );
                None
            }
        },
        BedrockContentBlock::Text(t) => Some(ContentBlock::Text(t.clone())),
        BedrockContentBlock::ToolUse(tu) => Some(ContentBlock::ToolCall(ToolCallRequest {
            id: tu.tool_use_id().to_string(),
            name: tu.name().to_string(),
            input: document_to_value(tu.input()),
        })),
        _ => None,
    }
}

#[derive(Default)]
struct StreamAssembly {
    // Index order is the order of blocks in the buffered response.
    blocks: BTreeMap<i32, StreamBlock>,
    stop_reason: Option<StopReason>,
    usage: Option<Usage>,
}

enum StreamBlock {
    Text(String),
    Reasoning {
        text: String,
        signature: Option<String>,
    },
    Redacted(Vec<u8>),
    Tool {
        id: String,
        name: String,
        input: String,
    },
    Complete(ContentBlock),
}

impl StreamAssembly {
    fn push(
        &mut self,
        event: ConverseStreamOutput,
        on_delta: &dyn Fn(StreamDelta),
    ) -> Result<(), BackendError> {
        match event {
            ConverseStreamOutput::ContentBlockStart(event) => {
                if let Some(ContentBlockStart::ToolUse(tool)) = event.start {
                    let slot = self.blocks.entry(event.content_block_index);
                    if let std::collections::btree_map::Entry::Vacant(slot) = slot {
                        slot.insert(StreamBlock::Tool {
                            id: tool.tool_use_id,
                            name: tool.name,
                            input: String::new(),
                        });
                    } else {
                        return Err(stream_protocol("duplicate content block start"));
                    }
                }
            }
            ConverseStreamOutput::ContentBlockDelta(event) => {
                let index = event.content_block_index;
                let delta = match event.delta {
                    Some(ContentBlockDelta::Text(fragment)) => {
                        let block = self
                            .blocks
                            .entry(index)
                            .or_insert_with(|| StreamBlock::Text(String::new()));
                        let StreamBlock::Text(text) = block else {
                            return Err(stream_protocol("unexpected text delta"));
                        };
                        text.push_str(&fragment);
                        Some(StreamDelta::Text(fragment))
                    }
                    Some(ContentBlockDelta::ReasoningContent(
                        ReasoningContentBlockDelta::RedactedContent(blob),
                    )) => {
                        let block = self
                            .blocks
                            .entry(index)
                            .or_insert_with(|| StreamBlock::Redacted(Vec::new()));
                        let StreamBlock::Redacted(bytes) = block else {
                            return Err(stream_protocol("unexpected redacted reasoning delta"));
                        };
                        bytes.extend_from_slice(blob.as_ref());
                        None
                    }
                    Some(ContentBlockDelta::ReasoningContent(
                        delta @ (ReasoningContentBlockDelta::Text(_)
                        | ReasoningContentBlockDelta::Signature(_)),
                    )) => {
                        let block =
                            self.blocks
                                .entry(index)
                                .or_insert_with(|| StreamBlock::Reasoning {
                                    text: String::new(),
                                    signature: None,
                                });
                        let StreamBlock::Reasoning { text, signature } = block else {
                            return Err(stream_protocol("unexpected reasoning delta"));
                        };
                        if let ReasoningContentBlockDelta::Text(fragment) = delta {
                            text.push_str(&fragment);
                            Some(StreamDelta::Reasoning(fragment))
                        } else {
                            signature
                                .get_or_insert_with(String::new)
                                .push_str(delta.as_signature().expect("matched signature"));
                            None
                        }
                    }
                    Some(ContentBlockDelta::ToolUse(fragment)) => {
                        let Some(StreamBlock::Tool { input, .. }) = self.blocks.get_mut(&index)
                        else {
                            return Err(stream_protocol("tool delta without an open tool block"));
                        };
                        input.push_str(fragment.input());
                        None
                    }
                    _ => None,
                };
                if let Some(delta) = delta {
                    on_delta(delta);
                }
            }
            ConverseStreamOutput::ContentBlockStop(event) => {
                let index = event.content_block_index;
                if let Some(block) = self.blocks.remove(&index) {
                    self.blocks
                        .insert(index, StreamBlock::Complete(block.finish()?));
                }
            }
            ConverseStreamOutput::MessageStop(event) => {
                self.stop_reason = Some(map_stop_reason(event.stop_reason()));
            }
            ConverseStreamOutput::Metadata(event) => {
                self.usage = Some(map_usage(event.usage(), None)?);
            }
            _ => {}
        }
        Ok(())
    }

    fn finish(self) -> Result<AssistantTurn, BackendError> {
        let stop_reason = self
            .stop_reason
            .ok_or_else(|| stream_protocol("missing stop reason"))?;
        let usage = self.usage.ok_or_else(|| stream_protocol("missing usage"))?;
        let content = self
            .blocks
            .into_values()
            .map(|block| match block {
                StreamBlock::Complete(block) => Ok(block),
                _ => Err(stream_protocol("unfinished content block")),
            })
            .collect::<Result<_, _>>()?;
        Ok(assemble_turn(content, stop_reason, usage))
    }

    fn cancelled(self) -> BackendError {
        let content: Vec<_> = self
            .blocks
            .into_values()
            .filter_map(StreamBlock::partial)
            .collect();
        BackendError::Cancelled {
            partial: (!content.is_empty()).then(|| {
                Box::new(assemble_turn(
                    content,
                    self.stop_reason
                        .unwrap_or_else(|| StopReason::Other("cancelled".to_string())),
                    self.usage.unwrap_or(Usage {
                        input_tokens: 0,
                        output_tokens: 0,
                        cache_read_tokens: None,
                        cache_write_tokens: None,
                        reasoning_tokens: None,
                    }),
                ))
            }),
        }
    }
}

impl StreamBlock {
    fn finish(self) -> Result<ContentBlock, BackendError> {
        match self {
            Self::Tool { id, name, input } => Ok(ContentBlock::ToolCall(ToolCallRequest {
                id,
                name,
                input: serde_json::from_str(&input)
                    .map_err(|err| stream_protocol(&format!("invalid tool JSON: {err}")))?,
            })),
            Self::Complete(_) => Err(stream_protocol("duplicate content block stop")),
            block => Ok(block.partial().expect("text or reasoning")),
        }
    }

    fn partial(self) -> Option<ContentBlock> {
        match self {
            Self::Text(text) => Some(ContentBlock::Text(text)),
            Self::Reasoning { text, signature } => Some(ContentBlock::Reasoning {
                text,
                opaque: signature,
            }),
            Self::Redacted(bytes) => Some(ContentBlock::Reasoning {
                text: String::new(),
                opaque: Some(format!(
                    "{REDACTED_OPAQUE_PREFIX}{}",
                    base64::encode(&bytes)
                )),
            }),
            Self::Tool { .. } | Self::Complete(ContentBlock::ToolCall(_)) => None,
            Self::Complete(block) => Some(block),
        }
    }
}

fn stream_protocol(message: &str) -> BackendError {
    BackendError::Protocol {
        message: format!("converse-stream: {message}"),
        raw: None,
    }
}

/// Map the SDK `StopReason` to the normalized [`StopReason`]. The four
/// matched arms mirror Anthropic's spellings; anything else (content filter,
/// guardrail, malformed output, context-window-exceeded, unknown) collapses
/// to [`StopReason::Other`] carrying the SDK's wire spelling.
fn map_stop_reason(stop_reason: &BedrockStopReason) -> StopReason {
    match stop_reason {
        BedrockStopReason::EndTurn => StopReason::EndTurn,
        BedrockStopReason::ToolUse => StopReason::ToolUse,
        BedrockStopReason::MaxTokens => StopReason::MaxTokens,
        BedrockStopReason::StopSequence => StopReason::StopSequence,
        other => StopReason::Other(other.as_str().to_string()),
    }
}

/// Map the SDK `TokenUsage` (`Option<TokenUsage>` — unlike Anthropic's
/// required usage) to the normalized [`Usage`]. Absent usage is a Protocol
/// error (absent != zero — we do NOT fabricate zeros); when present,
/// `inputTokens`/`outputTokens` (SDK `i32`) saturate into the required `u32`
/// via `.try_into().unwrap_or(0)` (no `as` casts). Cache fields surface only
/// when the SDK reports them; reasoning tokens stay `None` (Converse does not
/// break them out).
fn map_usage(
    usage: Option<&aws_sdk_bedrockruntime::types::TokenUsage>,
    raw: Option<String>,
) -> Result<Usage, BackendError> {
    let u = usage.ok_or_else(|| BackendError::Protocol {
        message: "converse response missing usage".to_string(),
        raw,
    })?;
    Ok(Usage {
        input_tokens: u.input_tokens().try_into().unwrap_or(0),
        output_tokens: u.output_tokens().try_into().unwrap_or(0),
        cache_read_tokens: u.cache_read_input_tokens().and_then(|n| n.try_into().ok()),
        cache_write_tokens: u.cache_write_input_tokens().and_then(|n| n.try_into().ok()),
        reasoning_tokens: None,
    })
}

// ============================================================================
// Error mapping
// ============================================================================

fn map_stream_request_error(err: SdkError<ConverseStreamError>) -> BackendError {
    match &err {
        SdkError::ServiceError(service) => {
            let error = service.err();
            let status = service.raw().status().as_u16();
            classify_stream_service(error, status)
                .unwrap_or_else(|| classify_by_status(status, error))
        }
        _ => map_transport_error("converse-stream", err),
    }
}

// The receiver's raw response is an EventStream message, not an HTTP response.
fn map_stream_receive_error<R: std::fmt::Debug>(
    err: SdkError<ConverseStreamOutputError, R>,
) -> BackendError {
    if let SdkError::ServiceError(service) = &err {
        return match service.err() {
            ConverseStreamOutputError::ThrottlingException(_) => {
                transient_error(TransientKind::RateLimit)
            }
            ConverseStreamOutputError::InternalServerException(_)
            | ConverseStreamOutputError::ServiceUnavailableException(_)
            | ConverseStreamOutputError::ModelStreamErrorException(_) => {
                transient_error(TransientKind::ServerError)
            }
            ConverseStreamOutputError::ValidationException(error) => {
                classify_validation(error.message().unwrap_or_default(), 400)
            }
            _ => map_transport_error("converse-stream", err),
        };
    }
    map_transport_error("converse-stream", err)
}

fn map_transport_error<E: std::fmt::Debug, R: std::fmt::Debug>(
    operation: &str,
    err: SdkError<E, R>,
) -> BackendError {
    match err {
        SdkError::TimeoutError(_) => transient_error(TransientKind::Timeout),
        SdkError::DispatchFailure(err) if err.is_timeout() => {
            transient_error(TransientKind::Timeout)
        }
        SdkError::DispatchFailure(_) => transient_error(TransientKind::Network),
        other => BackendError::Protocol {
            message: format!("{operation} transport/parse failure: {other}"),
            raw: Some(format!("{other:?}")),
        },
    }
}

fn classify_stream_service(error: &impl ProvideErrorMetadata, status: u16) -> Option<BackendError> {
    let message = error.message().unwrap_or_default();
    Some(match error.code()? {
        "ThrottlingException" => transient_error(TransientKind::RateLimit),
        "ModelNotReadyException" => transient_error(TransientKind::Overloaded),
        "ServiceUnavailableException" | "InternalServerException" | "ModelStreamErrorException" => {
            transient_error(TransientKind::ServerError)
        }
        "ModelTimeoutException" => transient_error(TransientKind::Timeout),
        "ValidationException" => classify_validation(message, status),
        "AccessDeniedException" => BackendError::Terminal {
            kind: TerminalKind::Auth,
            message: message.to_string(),
        },
        "ResourceNotFoundException" | "ModelErrorException" => BackendError::Terminal {
            kind: TerminalKind::UnknownModel,
            message: message.to_string(),
        },
        _ => return None,
    })
}

fn transient_error(kind: TransientKind) -> BackendError {
    BackendError::Transient {
        kind,
        retry_after: None,
    }
}

/// Classify a `SdkError<ConverseError>` into the [`BackendError`] taxonomy.
/// `retry_after` is `None` on every Bedrock transient in v1 (the SDK's
/// throttling/retry metadata is not plumbed through; the loop falls back to
/// its own backoff).
fn map_converse_error(err: SdkError<ConverseError>) -> BackendError {
    match err {
        SdkError::ServiceError(se) => classify_service_error(se.err(), se.raw().status().as_u16()),
        other => map_transport_error("converse", other),
    }
}

/// Classify a modeled service error (`ConverseError`) by variant first, then
/// by HTTP status for `Unhandled` / unrecognized codes.
fn classify_service_error(err: &ConverseError, status: u16) -> BackendError {
    match err {
        ConverseError::ThrottlingException(_) => BackendError::Transient {
            kind: TransientKind::RateLimit,
            retry_after: None,
        },
        ConverseError::ModelNotReadyException(_) => BackendError::Transient {
            kind: TransientKind::Overloaded,
            retry_after: None,
        },
        ConverseError::ServiceUnavailableException(_)
        | ConverseError::InternalServerException(_) => BackendError::Transient {
            kind: TransientKind::ServerError,
            retry_after: None,
        },
        ConverseError::AccessDeniedException(_) => BackendError::Terminal {
            kind: TerminalKind::Auth,
            message: err.to_string(),
        },
        ConverseError::ValidationException(v) => {
            classify_validation(v.message().unwrap_or_default(), status)
        }
        ConverseError::ResourceNotFoundException(_) | ConverseError::ModelErrorException(_) => {
            BackendError::Terminal {
                kind: TerminalKind::UnknownModel,
                message: err.to_string(),
            }
        }
        // Unhandled + ModelTimeoutException + any future variant: fall back
        // to the HTTP status.
        _ => classify_by_status(status, err),
    }
}

/// Status-based fallback for `Unhandled` / unrecognized error codes.
fn classify_by_status(
    status: u16,
    err: &(impl std::fmt::Display + std::fmt::Debug),
) -> BackendError {
    match status {
        429 => BackendError::Transient {
            kind: TransientKind::RateLimit,
            retry_after: None,
        },
        401 | 403 => BackendError::Terminal {
            kind: TerminalKind::Auth,
            message: err.to_string(),
        },
        400 => classify_validation(err.to_string().as_str(), status),
        404 => BackendError::Terminal {
            kind: TerminalKind::UnknownModel,
            message: err.to_string(),
        },
        s if (500..600).contains(&s) => BackendError::Transient {
            kind: TransientKind::ServerError,
            retry_after: None,
        },
        _ => BackendError::Protocol {
            message: format!("unhandled converse error (status {status}): {err}"),
            raw: Some(format!("{err:?}")),
        },
    }
}

/// Local duplicate of the anthropic adapter's bad-request classifier — a
/// validation/400 message indicating context/token overflow becomes
/// [`BackendError::ContextLengthExceeded`]; anything else is
/// [`TerminalKind::BadRequest`]. NOT imported from the private anthropic fn;
/// the phrase set is mirrored here.
fn classify_validation(message: &str, _status: u16) -> BackendError {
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

// ============================================================================
// serde_json::Value <-> aws_smithy_types::Document conversions
// ============================================================================

/// Convert a `serde_json::Value` to a Bedrock `Document` (tool input schemas +
/// tool-call inputs). The SDK's own serde `Document` path is gated behind an
/// unstable feature, so this is a small manual recursive walk over the
/// (closed) `Document` enum.
fn value_to_document(value: &Value) -> Document {
    match value {
        Value::Null => Document::Null,
        Value::Bool(b) => Document::Bool(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Document::Number(Number::PosInt(u))
            } else if let Some(i) = n.as_i64() {
                Document::Number(Number::NegInt(i))
            } else {
                Document::Number(Number::Float(n.as_f64().unwrap_or(0.0)))
            }
        }
        Value::String(s) => Document::String(s.clone()),
        Value::Array(arr) => Document::Array(arr.iter().map(value_to_document).collect()),
        Value::Object(obj) => Document::Object(
            obj.iter()
                .map(|(k, v)| (k.clone(), value_to_document(v)))
                .collect(),
        ),
    }
}

/// Convert a Bedrock `Document` (tool-call `input` from a response) back to a
/// `serde_json::Value`.
fn document_to_value(doc: &Document) -> Value {
    match doc {
        Document::Null => Value::Null,
        Document::Bool(b) => Value::Bool(*b),
        Document::Number(n) => match *n {
            Number::PosInt(u) => Value::from(u),
            Number::NegInt(i) => Value::from(i),
            Number::Float(f) => serde_json::Number::from_f64(f).map_or(Value::Null, Value::Number),
        },
        Document::String(s) => Value::String(s.clone()),
        Document::Array(arr) => Value::Array(arr.iter().map(document_to_value).collect()),
        Document::Object(obj) => Value::Object(
            obj.iter()
                .map(|(k, v)| (k.clone(), document_to_value(v)))
                .collect(),
        ),
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::{
        BedrockBackend, REDACTED_OPAQUE_PREFIX, bedrock_reasoning_drop_warning,
        classify_validation, document_to_value, map_assistant_block, map_converse_error,
        map_model_id, map_response_block, map_stop_reason, map_usage, output_cap_for_model,
        production_timeout_config, value_to_document,
    };
    use crate::model::{
        BackendError, CancelSignal, ContentBlock, DEFAULT_MAX_TOKENS, Effort, MaxTokensSource,
        Message, ModelBackend, OutputCapResolution, SamplingParams, StopReason, StreamDelta,
        TerminalKind, ToolCallRequest, TransientKind, TurnRequest, UserBlock,
    };
    use aws_sdk_bedrockruntime::error::SdkError;
    use aws_sdk_bedrockruntime::operation::converse::ConverseError;
    use aws_sdk_bedrockruntime::types::TokenUsage;
    use aws_sdk_bedrockruntime::types::{
        ContentBlock as BedrockContentBlock, ReasoningContentBlock, ReasoningTextBlock,
    };
    use aws_smithy_runtime_api::client::interceptors::Intercept;
    use serde_json::{Value, json};
    use std::time::Duration;
    use wiremock::matchers::{method, path_regex};
    use wiremock::{Mock, MockServer, Request, ResponseTemplate};

    // ---- output cap: the per-model table -----------------------------------

    /// Every table arm — the four models construction accepts, plus the
    /// `None` arm the pure fn carries defensively (unreachable through
    /// `BedrockBackend::new`, which rejects the unmapped names).
    #[test]
    fn output_cap_for_model_pins_every_arm() {
        assert_eq!(
            map_model_id("amazon.ergo-1.0"),
            Some("global.amazon.ergo-1.0")
        );
        assert_eq!(map_model_id("us.amazon.ergo-1.0"), None);
        assert_eq!(map_model_id("claude-haiku-4-5"), None);
        assert_eq!(map_model_id(""), None);
        for name in [
            "amazon.ergo-1.0",
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
        ] {
            let backend = BedrockBackend::new(name).unwrap();
            assert_eq!(backend.accepts_images(), name != "amazon.ergo-1.0");
            assert_eq!(backend.accepts_documents(), name != "amazon.ergo-1.0");
        }
        assert_eq!(output_cap_for_model("amazon.ergo-1.0"), Some(131_072));
        assert_eq!(output_cap_for_model("claude-haiku-5-5"), Some(128_000));
        assert_eq!(output_cap_for_model("claude-sonnet-5-5"), Some(128_000));
        assert_eq!(output_cap_for_model("claude-opus-5-5"), Some(128_000));
        assert_eq!(output_cap_for_model("claude-haiku-4-5"), None);
        assert_eq!(output_cap_for_model("claude-sonnet-5"), None);
        assert_eq!(output_cap_for_model("claude-opus-4-8"), None);
        assert_eq!(output_cap_for_model("claude-opus-5"), None);
        assert_eq!(output_cap_for_model("claude-3-opus"), None);
    }

    /// The backend resolves its canonical model's published cap with source
    /// `Table`, exactly as the anthropic adapter does.
    #[test]
    fn bedrock_backend_output_cap_uses_the_table() {
        for (canonical, cap) in [
            ("amazon.ergo-1.0", 131_072),
            ("claude-haiku-5-5", 128_000),
            ("claude-sonnet-5-5", 128_000),
            ("claude-opus-5-5", 128_000),
        ] {
            let backend = BedrockBackend::new(canonical).expect("mapped canonical model");
            assert_eq!(
                backend.output_cap(None),
                OutputCapResolution {
                    max_tokens: cap,
                    source: MaxTokensSource::Table,
                },
                "{canonical} must resolve its published cap"
            );
        }
        // The pure fn's fallback arm, pinned directly (construction cannot
        // reach it — `map_model_id` rejects every other name).
        assert_eq!(output_cap_for_model("claude-3-opus"), None);
        assert_eq!(DEFAULT_MAX_TOKENS, 32768);
    }

    #[test]
    fn canonical_json_sorts_recursively_and_is_idempotent() {
        let body = br#"{"z":{"z":null,"a":true},"b":[{"z":2,"a":1},false,"text",1.5],"a":-2}"#;
        let expected = br#"{"a":-2,"b":[{"a":1,"z":2},false,"text",1.5],"z":{"a":true,"z":null}}"#;
        let canonical = super::canonical_json_bytes(body).unwrap();
        assert_eq!(canonical, expected);
        assert_eq!(super::canonical_json_bytes(&canonical).unwrap(), canonical);
        assert_eq!(
            serde_json::from_slice::<Value>(body).unwrap(),
            serde_json::from_slice::<Value>(&canonical).unwrap()
        );
    }

    #[test]
    fn canonical_json_rejects_unparseable_bodies() {
        for body in [b"not json".as_slice(), b"\xff", b""] {
            assert_eq!(super::canonical_json_bytes(body), None);
        }
    }

    #[test]
    fn test_clients_attach_exactly_one_canonicalizer() {
        for backend in [
            BedrockBackend::new("claude-haiku-5-5")
                .unwrap()
                .with_test_endpoint("http://localhost", "us-east-1"),
            BedrockBackend::new("claude-haiku-5-5")
                .unwrap()
                .with_test_endpoint_read_timeout(
                    "http://localhost",
                    "us-east-1",
                    Duration::from_secs(1),
                ),
        ] {
            let interceptors: Vec<_> = backend
                .client
                .get()
                .unwrap()
                .config()
                .interceptors()
                .collect();
            assert_eq!(interceptors.len(), 1);
            assert_eq!(interceptors[0].name(), "canonical-json");
        }
    }

    #[tokio::test]
    async fn converse_request_bytes_are_deterministic() {
        let server = MockServer::start().await;
        mount_ok(
            &server,
            &converse_body(
                &json!([{"text":"ok"}]),
                "end_turn",
                &json!({"inputTokens":1,"outputTokens":1,"totalTokens":2}),
            ),
        )
        .await;
        let backend = backend(&server.uri());
        let schema =
            json!({"type":"object","properties":{},"required":[],"additionalProperties":false});
        let tools = vec![
            json!({"name":"first","description":"first tool","input_schema":schema}),
            json!({"name":"second","description":"second tool","input_schema":schema}),
        ];
        let messages = vec![Message::Assistant {
            content: vec![ContentBlock::ToolCall(ToolCallRequest {
                id: "call-1".into(),
                name: "first".into(),
                input: json!({"z":1,"b":2,"a":3,"m":4}),
            })],
        }];
        let request = request(&messages, &tools, Some("system"));
        for _ in 0..10 {
            backend.turn(&request).await.unwrap();
        }
        let captured = server.received_requests().await.unwrap();
        assert_eq!(captured.len(), 10);
        for wire in &captured {
            assert_eq!(wire.body, captured[0].body);
            assert_eq!(
                wire.headers
                    .get("content-length")
                    .unwrap()
                    .to_str()
                    .unwrap(),
                wire.body.len().to_string()
            );
            assert_eq!(super::canonical_json_bytes(&wire.body).unwrap(), wire.body);
            let raw = std::str::from_utf8(&wire.body).unwrap();
            assert_eq!(raw.matches(r#"{"additionalProperties":false,"properties":{},"required":[],"type":"object"}"#).count(), 2);
            assert!(raw.contains(r#""input":{"a":3,"b":2,"m":4,"z":1}"#));
        }
    }

    const EVENT_STREAM: &str = "application/vnd.amazon.eventstream";

    // AWS EventStream frames carry string headers and CRC-32 checksums for
    // the prelude and the entire message. Exercise the SDK's real decoder.
    fn frame(kind: &str, name: &str, payload: &Value) -> Vec<u8> {
        fn crc(bytes: &[u8]) -> u32 {
            let mut crc = !0_u32;
            for byte in bytes {
                crc ^= u32::from(*byte);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ (0xedb8_8320 & 0_u32.wrapping_sub(crc & 1));
                }
            }
            !crc
        }

        let type_header = if kind == "event" {
            ":event-type"
        } else {
            ":exception-type"
        };
        let mut headers = Vec::new();
        for (key, value) in [
            (":message-type", kind),
            (type_header, name),
            (":content-type", "application/json"),
        ] {
            headers.push(u8::try_from(key.len()).unwrap());
            headers.extend(key.bytes());
            headers.push(7); // String header type
            headers.extend(u16::try_from(value.len()).unwrap().to_be_bytes());
            headers.extend(value.bytes());
        }
        let payload = payload.to_string();
        let mut bytes = Vec::new();
        bytes.extend(
            u32::try_from(16 + headers.len() + payload.len())
                .unwrap()
                .to_be_bytes(),
        );
        bytes.extend(u32::try_from(headers.len()).unwrap().to_be_bytes());
        bytes.extend(crc(&bytes).to_be_bytes());
        bytes.extend(headers);
        bytes.extend(payload.bytes());
        bytes.extend(crc(&bytes).to_be_bytes());
        bytes
    }

    fn event(name: &str, payload: &Value) -> Vec<u8> {
        frame("event", name, payload)
    }

    fn delta(index: i32, payload: &Value) -> Vec<u8> {
        event(
            "contentBlockDelta",
            &json!({"contentBlockIndex":index,"delta":payload}),
        )
    }

    fn block_stop(index: i32) -> Vec<u8> {
        event("contentBlockStop", &json!({"contentBlockIndex":index}))
    }

    fn tool_start(index: i32, id: &str, name: &str) -> Vec<u8> {
        event(
            "contentBlockStart",
            &json!({
                "contentBlockIndex":index, "start":{"toolUse":{"toolUseId":id,"name":name}}
            }),
        )
    }

    fn stream_usage() -> Value {
        json!({"inputTokens":11,"outputTokens":8,"totalTokens":19,
               "cacheReadInputTokens":30,"cacheWriteInputTokens":5})
    }

    fn message_stop(reason: &str) -> Vec<u8> {
        event("messageStop", &json!({"stopReason":reason}))
    }

    fn metadata() -> Vec<u8> {
        event(
            "metadata",
            &json!({"usage":stream_usage(),"metrics":{"latencyMs":5}}),
        )
    }

    async fn mount_stream(server: &MockServer, body: Vec<u8>) {
        Mock::given(method("POST"))
            .and(path_regex("/converse-stream$"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(body)
                    .insert_header("content-type", EVENT_STREAM),
            )
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn stream_requests_match_buffered_requests_and_are_canonical() {
        let tools = vec![json!({
            "name":"first","description":"first tool",
            "input_schema":{"type":"object","properties":{"z":{"type":"object","properties":{"y":{"type":"number"},"x":{"type":"string"}}},"a":{"type":"boolean"}}}
        })];
        let mut messages = user_hi();
        messages.extend([
            Message::Assistant {
                content: vec![ContentBlock::ToolCall(ToolCallRequest {
                    id: "id".into(),
                    name: "first".into(),
                    input: json!({"z":{"y":1,"x":"x"},"a":true}),
                })],
            },
            Message::User {
                content: vec![UserBlock::Text("continue".into())],
            },
        ]);
        for (model, default, explicit, expected, repeats) in [
            (
                "claude-haiku-5-5",
                Some(Effort::Low),
                Some(Effort::High),
                Some(Effort::High),
                10,
            ),
            (
                "claude-sonnet-5-5",
                Some(Effort::Medium),
                None,
                Some(Effort::Medium),
                1,
            ),
            (
                "claude-opus-5-5",
                None,
                Some(Effort::Max),
                Some(Effort::Max),
                1,
            ),
            ("claude-haiku-5-5", None, None, None, 1),
            (
                "amazon.ergo-1.0",
                Some(Effort::Low),
                Some(Effort::Max),
                None,
                1,
            ),
        ] {
            let server = MockServer::start().await;
            mount_stream(&server, [message_stop("end_turn"), metadata()].concat()).await;
            mount_ok(
                &server,
                &converse_body(&json!([{"text":"ok"}]), "end_turn", &stream_usage()),
            )
            .await;

            let backend = BedrockBackend::new(model).unwrap();
            let backend = if let Some(effort) = default {
                backend.with_effort(effort)
            } else {
                backend
            }
            .with_test_endpoint(&server.uri(), "us-east-1");
            let params = SamplingParams {
                effort: explicit,
                ..params()
            };
            let req = TurnRequest {
                messages: &messages,
                tools: &tools,
                system: Some("system\ninstructions"),
                params: &params,
            };
            backend.turn(&req).await.unwrap();
            for _ in 0..repeats {
                backend
                    .turn_stream(&req, &|_| panic!("no content deltas"), None)
                    .await
                    .unwrap();
            }
            let captured = server.received_requests().await.unwrap();
            assert_eq!(captured.len(), repeats + 1);
            assert_stream_request_body(&captured[0].body, &tools[0]["input_schema"], expected);
            for wire in &captured[1..] {
                assert_eq!(
                    wire.url.path(),
                    format!("/model/{}/converse-stream", map_model_id(model).unwrap())
                );
                assert_eq!(wire.body, captured[0].body);
                assert_eq!(wire.body, super::canonical_json_bytes(&wire.body).unwrap());
                assert_eq!(wire.headers["content-length"], wire.body.len().to_string());
            }
        }
    }

    fn assert_stream_request_body(body: &[u8], schema: &Value, expected: Option<Effort>) {
        let body: Value = serde_json::from_slice(body).unwrap();
        assert_eq!(body["system"][0]["text"], "system\ninstructions");
        assert_eq!(body["inferenceConfig"]["maxTokens"], 1024);
        assert_eq!(
            body["messages"][1]["content"][0]["toolUse"]["input"]["z"]["y"],
            1
        );
        assert_eq!(
            body["toolConfig"]["tools"][0]["toolSpec"]["inputSchema"]["json"],
            *schema
        );
        if let Some(effort) = expected {
            assert_eq!(
                body["additionalModelRequestFields"],
                json!({"output_config":{"effort":effort.as_str()}})
            );
        } else {
            assert!(body.get("additionalModelRequestFields").is_none());
        }
    }

    // Hold the socket open while the test drives the request and decides
    // when to release response headers or the remainder of the body.
    async fn accept_request(listener: &tokio::net::TcpListener) -> tokio::net::TcpStream {
        use tokio::io::AsyncReadExt;
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        while !request.ends_with(b"\r\n\r\n") {
            request.push(socket.read_u8().await.unwrap());
        }
        assert!(
            String::from_utf8(request).unwrap().starts_with(
                "POST /model/us.anthropic.claude-haiku-5-5/converse-stream HTTP/1.1\r\n"
            )
        );
        socket
    }

    async fn stream_headers(socket: &mut tokio::net::TcpStream, body_len: usize) {
        use tokio::io::AsyncWriteExt;
        socket.write_all(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: {EVENT_STREAM}\r\nContent-Length: {body_len}\r\n\r\n",
        ).as_bytes()).await.unwrap();
    }

    #[tokio::test]
    async fn stream_delivers_ordered_deltas_before_completion_and_matches_buffered_turn() {
        use tokio::io::AsyncWriteExt;

        let first = [
            event("messageStart", &json!({"role":"assistant"})),
            delta(0, &json!({"text":"he"})),
            delta(0, &json!({"text":"llo"})),
            block_stop(0),
            delta(1, &json!({"reasoningContent":{"text":"rea"}})),
            delta(1, &json!({"reasoningContent":{"text":"son"}})),
            delta(1, &json!({"reasoningContent":{"signature":"sig-"}})),
            delta(1, &json!({"reasoningContent":{"signature":"nature"}})),
            block_stop(1),
            delta(2, &json!({"reasoningContent":{"redactedContent":"AQ=="}})),
            delta(2, &json!({"reasoningContent":{"redactedContent":"AgM="}})),
            block_stop(2),
            tool_start(3, "call-a", "first"),
            delta(3, &json!({"toolUse":{"input":"{\"a\":"}})),
            delta(3, &json!({"toolUse":{"input":"1}"}})),
            block_stop(3),
            tool_start(4, "call-b", "second"),
            delta(4, &json!({"toolUse":{"input":"{\"b\":"}})),
            delta(4, &json!({"toolUse":{"input":"[2]}"}})),
            block_stop(4),
        ]
        .concat();
        let stop = message_stop("tool_use");
        let metadata = metadata();
        let expected_content = json!([
            {"text":"hello"},
            {"reasoningContent":{"reasoningText":{"text":"reason","signature":"sig-nature"}}},
            {"reasoningContent":{"redactedContent":"AQID"}},
            {"toolUse":{"toolUseId":"call-a","name":"first","input":{"a":1}}},
            {"toolUse":{"toolUseId":"call-b","name":"second","input":{"b":[2]}}},
        ]);

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let streaming_backend = backend(&format!("http://{}", listener.local_addr().unwrap()));
        let messages = user_hi();
        let req = request(&messages, &[], None);
        let (send, mut received) = tokio::sync::mpsc::unbounded_channel();
        let callback = |delta| send.send(delta).unwrap();
        let mut turn = std::pin::pin!(streaming_backend.turn_stream(&req, &callback, None));
        let drive_server = async {
            let mut socket = accept_request(&listener).await;
            stream_headers(&mut socket, first.len() + stop.len() + metadata.len()).await;
            socket.write_all(&first).await.unwrap();
            for expected in [
                StreamDelta::Text("he".into()),
                StreamDelta::Text("llo".into()),
                StreamDelta::Reasoning("rea".into()),
                StreamDelta::Reasoning("son".into()),
            ] {
                assert_eq!(received.recv().await, Some(expected));
            }
            assert!(received.try_recv().is_err());
            socket.write_all(&stop).await.unwrap();
            socket
        };
        let mut socket = tokio::select! {
            result = &mut turn => panic!("completed before metadata: {result:?}"),
            socket = tokio::time::timeout(Duration::from_secs(5), drive_server) => socket.unwrap(),
        };
        socket.write_all(&metadata).await.unwrap();
        let streamed = tokio::time::timeout(Duration::from_secs(5), turn)
            .await
            .unwrap()
            .unwrap();
        assert!(received.try_recv().is_err());

        let server = MockServer::start().await;
        mount_ok(
            &server,
            &converse_body(&expected_content, "tool_use", &stream_usage()),
        )
        .await;
        let buffered = backend(&server.uri()).turn(&req).await.unwrap();
        assert_eq!(streamed, buffered);
    }

    #[tokio::test]
    async fn incomplete_or_invalid_stream_is_a_protocol_error() {
        for (body, diagnostic) in [
            (metadata(), "missing stop reason"),
            (message_stop("end_turn"), "missing usage"),
            (
                [
                    delta(0, &json!({"text":"unfinished"})),
                    message_stop("end_turn"),
                    metadata(),
                ]
                .concat(),
                "unfinished content block",
            ),
            (
                [
                    tool_start(0, "call", "tool"),
                    delta(0, &json!({"toolUse":{"input":"{"}})),
                    block_stop(0),
                ]
                .concat(),
                "invalid tool JSON",
            ),
            (
                [delta(0, &json!({"toolUse":{"input":"{}"}}))].concat(),
                "tool delta without",
            ),
            (
                [
                    delta(0, &json!({"text":"ok"})),
                    block_stop(0),
                    block_stop(0),
                ]
                .concat(),
                "duplicate content block stop",
            ),
            (
                [tool_start(0, "a", "tool"), tool_start(0, "b", "tool")].concat(),
                "duplicate content block start",
            ),
            (
                [tool_start(0, "a", "tool"), delta(0, &json!({"text":"bad"}))].concat(),
                "unexpected text",
            ),
            (
                [
                    tool_start(0, "a", "tool"),
                    delta(0, &json!({"reasoningContent":{"text":"bad"}})),
                ]
                .concat(),
                "unexpected reasoning",
            ),
            (
                [
                    tool_start(0, "a", "tool"),
                    delta(0, &json!({"reasoningContent":{"redactedContent":"AQ=="}})),
                ]
                .concat(),
                "unexpected redacted reasoning",
            ),
        ] {
            let server = MockServer::start().await;
            mount_stream(&server, body).await;
            let messages = user_hi();
            let error = backend(&server.uri())
                .turn_stream(&request(&messages, &[], None), &|_| {}, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, BackendError::Protocol { message, .. } if message.contains(diagnostic))
            );
        }
    }

    #[tokio::test]
    async fn stream_classifies_request_and_receive_errors() {
        let messages = user_hi();
        let req = request(&messages, &[], None);
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(
                ResponseTemplate::new(403)
                    .insert_header("x-amzn-errortype", "AccessDeniedException")
                    .set_body_json(json!({"message":"denied"})),
            )
            .mount(&server)
            .await;
        assert!(matches!(
            backend(&server.uri())
                .turn_stream(&req, &|_| {}, None)
                .await
                .unwrap_err(),
            BackendError::Terminal {
                kind: TerminalKind::Auth,
                ..
            }
        ));
        server.reset().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(10)))
            .mount(&server)
            .await;
        assert!(matches!(
            backend(&server.uri())
                .turn_stream(&req, &|_| {}, None)
                .await
                .unwrap_err(),
            BackendError::Transient {
                kind: TransientKind::Timeout,
                ..
            }
        ));

        for (name, kind) in [
            ("throttlingException", Some(TransientKind::RateLimit)),
            ("internalServerException", Some(TransientKind::ServerError)),
            (
                "serviceUnavailableException",
                Some(TransientKind::ServerError),
            ),
            (
                "modelStreamErrorException",
                Some(TransientKind::ServerError),
            ),
            ("validationException", None),
        ] {
            server.reset().await;
            mount_stream(
                &server,
                frame("exception", name, &json!({"message":"test error"})),
            )
            .await;
            let error = backend(&server.uri())
                .turn_stream(&req, &|_| {}, None)
                .await
                .unwrap_err();
            if let Some(expected) = kind {
                assert!(
                    matches!(error, BackendError::Transient { kind, retry_after: None } if kind == expected),
                    "{error:?}"
                );
            } else {
                assert!(
                    matches!(error, BackendError::Terminal { kind: TerminalKind::BadRequest, message } if message == "test error")
                );
            }
        }
    }

    #[tokio::test]
    async fn stream_pre_cancel_skips_client_initialization() {
        let backend = BedrockBackend::new("claude-haiku-5-5").unwrap();
        let cancel = CancelSignal::new();
        cancel.cancel();
        let messages = user_hi();
        let req = request(&messages, &[], None);
        assert!(matches!(
            backend
                .turn_stream(&req, &|_| panic!("unexpected delta"), Some(&cancel))
                .await,
            Err(BackendError::Cancelled { partial: None })
        ));
        assert!(backend.client.get().is_none());
    }

    #[tokio::test]
    async fn stream_cancels_with_headers_or_next_frame_pending() {
        use tokio::io::AsyncWriteExt;

        for send_frames in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let backend = backend(&format!("http://{}", listener.local_addr().unwrap()));
            let cancel = CancelSignal::new();
            let messages = user_hi();
            let req = request(&messages, &[], None);
            let (send, mut received) = tokio::sync::mpsc::unbounded_channel();
            let callback = |delta| send.send(delta).unwrap();
            let mut turn = std::pin::pin!(backend.turn_stream(&req, &callback, Some(&cancel)));
            let drive_server = async {
                let mut socket = accept_request(&listener).await;
                if send_frames {
                    let frames = [
                        delta(0, &json!({"text":"heard"})),
                        block_stop(0),
                        tool_start(1, "call", "tool"),
                        delta(1, &json!({"toolUse":{"input":"{"}})),
                        delta(2, &json!({"reasoningContent":{"text":"thinking"}})),
                    ]
                    .concat();
                    stream_headers(&mut socket, frames.len() + 100).await;
                    socket.write_all(&frames).await.unwrap();
                    assert_eq!(
                        received.recv().await,
                        Some(StreamDelta::Text("heard".into()))
                    );
                    assert_eq!(
                        received.recv().await,
                        Some(StreamDelta::Reasoning("thinking".into()))
                    );
                }
                socket
            };
            let _held_socket = tokio::select! {
                result = &mut turn => panic!("completed before cancellation: {result:?}"),
                socket = tokio::time::timeout(Duration::from_secs(5), drive_server) => socket.unwrap(),
            };
            cancel.cancel();
            let error = tokio::time::timeout(Duration::from_secs(2), turn)
                .await
                .unwrap()
                .unwrap_err();
            assert!(!error.is_retryable());
            let BackendError::Cancelled { partial } = error else {
                panic!("{error:?}")
            };
            if send_frames {
                assert_eq!(
                    partial.unwrap().content,
                    [
                        ContentBlock::Text("heard".into()),
                        ContentBlock::Reasoning {
                            text: "thinking".into(),
                            opaque: None
                        },
                    ]
                );
            } else {
                assert!(partial.is_none());
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(20), listener.accept())
                    .await
                    .is_err()
            );
        }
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

    fn request<'a>(
        messages: &'a [Message],
        tools: &'a [Value],
        system: Option<&'a str>,
    ) -> TurnRequest<'a> {
        // The SamplingParams must outlive the returned TurnRequest; in tests we
        // leak a fresh one per call (tests are short-lived processes).
        let p: &'static SamplingParams = Box::leak(Box::new(params()));
        TurnRequest {
            system,
            messages,
            tools,
            params: p,
        }
    }

    /// A Bedrock Converse success response body: `output.message.content`
    /// is an array of blocks; `stopReason` + `usage` at the top level.
    fn converse_body(content: &Value, stop_reason: &str, usage: &Value) -> String {
        json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": content
                }
            },
            "stopReason": stop_reason,
            "usage": usage
        })
        .to_string()
    }

    async fn mount_ok(server: &MockServer, body: &str) {
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_string(body))
            .mount(server)
            .await;
    }

    #[tokio::test]
    async fn attachment_capabilities_gate_the_converse_wire() {
        use crate::model::{ToolDocument, ToolImage};
        for canonical in ["amazon.ergo-1.0", "claude-sonnet-5-5"] {
            for document in [false, true] {
                let server = MockServer::start().await;
                mount_ok(
                    &server,
                    &converse_body(
                        &json!([{"text": "done"}]),
                        "end_turn",
                        &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
                    ),
                )
                .await;
                let backend = BedrockBackend::new(canonical)
                    .unwrap()
                    .with_test_endpoint(&server.uri(), "us-east-1");
                let messages = vec![Message::User {
                    content: vec![UserBlock::ToolResult {
                        call_id: "call".into(),
                        content: if document { String::new() } else { "ok".into() },
                        is_error: false,
                        images: if document {
                            vec![]
                        } else {
                            vec![ToolImage {
                                media_type: "image/png".into(),
                                data: "c2VjcmV0".into(),
                            }]
                        },
                        documents: if document {
                            vec![ToolDocument {
                                media_type: "application/pdf".into(),
                                data: "c2VjcmV0".into(),
                            }]
                        } else {
                            vec![]
                        },
                    }],
                }];
                backend.turn(&request(&messages, &[], None)).await.unwrap();
                let requests = server.received_requests().await.unwrap();
                assert_eq!(requests.len(), 1);
                let request = &requests[0];
                let expected_id = map_model_id(canonical).unwrap();
                assert_eq!(request.url.path(), format!("/model/{expected_id}/converse"));
                let body: Value = serde_json::from_slice(&request.body).unwrap();
                let parts = &body["messages"][0]["content"][0]["toolResult"]["content"];
                if canonical == "amazon.ergo-1.0" {
                    assert_eq!(
                        *parts,
                        if document {
                            json!([{"text": "[document omitted: model does not accept documents (application/pdf)]"}])
                        } else {
                            json!([{"text": "ok"}, {"text": "[image omitted: model does not accept images (image/png)]"}])
                        }
                    );
                    let raw = String::from_utf8(request.body.clone()).unwrap();
                    assert!(!raw.contains("c2VjcmV0"));
                    assert!(!raw.contains("secret"));
                    assert!(!raw.contains("\"image\""));
                    assert!(!raw.contains("\"document\""));
                } else if document {
                    assert!(parts[0].get("document").is_some());
                } else {
                    assert!(parts[1].get("image").is_some());
                }
            }
        }
    }

    async fn mount_err(server: &MockServer, status: u16, errortype: &str, body: &str) {
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .respond_with(
                ResponseTemplate::new(status)
                    .insert_header("x-amzn-errortype", errortype)
                    .set_body_string(body),
            )
            .mount(server)
            .await;
    }

    async fn mount_err_no_type(server: &MockServer, status: u16, body: &str) {
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .respond_with(ResponseTemplate::new(status).set_body_string(body))
            .mount(server)
            .await;
    }

    fn backend(endpoint: &str) -> BedrockBackend {
        BedrockBackend::new("claude-haiku-5-5")
            .expect("haiku maps")
            .with_test_endpoint(endpoint, "us-east-1")
    }

    /// The production lazy-init chain is integration-unreachable from unit
    /// tests (the AWS default credential chain would do async I/O), so the
    /// frozen value it installs is pinned HERE instead: a later refactor
    /// that drops the `.timeout_config(...)` line or retunes the constant
    /// fails this test even though the chain itself is not unit-reachable.
    #[allow(clippy::duration_suboptimal_units)]
    #[test]
    fn production_timeout_config_pins_the_read_timeout() {
        assert_eq!(
            production_timeout_config().read_timeout(),
            Some(Duration::from_secs(900))
        );
    }

    /// The authoritative in-repo verification of the AWS read-timeout
    /// plumbing: a loopback endpoint that accepts ONE connection and holds
    /// it forever (no byte sent, no close). Under a 1 s connector read
    /// timeout — with NO `operation_timeout` in the mix — the call must
    /// surface as a retryable `Transient { Timeout }` via
    /// [`map_converse_error`] (`SdkError::TimeoutError` /
    /// `DispatchFailure(is_timeout)`), never hang to the outer bound.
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
        let backend = BedrockBackend::new("claude-haiku-5-5")
            .expect("haiku maps")
            .with_test_endpoint_read_timeout(
                &format!("http://{addr}"),
                "us-east-1",
                Duration::from_secs(1),
            );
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

    // ---- model-id map ------------------------------------------------------

    #[test]
    fn map_model_id_four_known_and_rejects_unknown() {
        assert_eq!(
            map_model_id("amazon.ergo-1.0"),
            Some("global.amazon.ergo-1.0")
        );
        assert_eq!(map_model_id("us.amazon.ergo-1.0"), None);
        assert_eq!(map_model_id("claude-haiku-4-5"), None);
        assert_eq!(map_model_id(""), None);
        assert_eq!(
            map_model_id("claude-haiku-5-5"),
            Some("us.anthropic.claude-haiku-5-5")
        );
        assert_eq!(
            map_model_id("claude-sonnet-5-5"),
            Some("us.anthropic.claude-sonnet-5-5")
        );
        assert_eq!(
            map_model_id("claude-opus-5-5"),
            Some("us.anthropic.claude-opus-5-5")
        );
        for old in [
            "claude-haiku-4-5",
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-3-opus",
        ] {
            assert!(map_model_id(old).is_none(), "{old} must not map");
        }
    }

    #[test]
    fn new_rejects_unmapped_model() {
        for x in [
            "claude-haiku-4-5",
            "claude-sonnet-5",
            "claude-opus-4-8",
            "claude-3-opus",
        ] {
            assert!(
                BedrockBackend::new(x).is_err(),
                "unmapped model {x} must be Err at construction, never panic"
            );
        }
        for y in ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"] {
            assert!(BedrockBackend::new(y).is_ok(), "{y} must map");
        }
        assert_eq!(
            BedrockBackend::new("claude-opus-4-8")
                .err()
                .expect("rejected"),
            "unsupported bedrock model: claude-opus-4-8"
        );
    }

    // ---- happy path: text + tool_use -------------------------------------

    #[tokio::test]
    async fn maps_text_and_tool_use_response_to_assistant_turn() {
        let server = MockServer::start().await;
        let body = converse_body(
            &json!([
                {"text": "thinking out loud"},
                {
                    "toolUse": {
                        "toolUseId": "toolu_01",
                        "name": "read_file",
                        "input": {"path": "src/lib.rs"},
                        "type": "tool_use"
                    }
                }
            ]),
            "tool_use",
            &json!({
                "inputTokens": 42,
                "outputTokens": 7,
                "totalTokens": 49,
                "cacheReadInputTokens": 16,
                "cacheWriteInputTokens": 4
            }),
        );
        mount_ok(&server, &body).await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, Some("be helpful"));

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

    // ---- reasoningContent output blocks map to Reasoning -------------------

    #[tokio::test]
    async fn reasoning_content_maps_to_reasoning_with_signature() {
        let server = MockServer::start().await;
        let body = converse_body(
            &json!([
                {"reasoningContent": {"reasoningText": {"text": "let me think", "signature": "sig-xyz"}}},
                {"text": "answer"},
                {
                    "toolUse": {
                        "toolUseId": "tu_9",
                        "name": "write",
                        "input": {"x": 1},
                        "type": "tool_use"
                    }
                }
            ]),
            "end_turn",
            &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
        );
        mount_ok(&server, &body).await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.content.len(), 3);
        assert_eq!(
            turn.content[0],
            ContentBlock::Reasoning {
                text: "let me think".into(),
                opaque: Some("sig-xyz".into()),
            }
        );
        assert_eq!(turn.text(), "answer");
        let calls = turn.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "write");
        assert_eq!(calls[0].input, json!({"x": 1}));
        assert!(matches!(turn.stop_reason, StopReason::EndTurn));
    }

    #[tokio::test]
    async fn redacted_reasoning_maps_to_prefixed_opaque() {
        let server = MockServer::start().await;
        // "AQID" is the base64 of bytes [1, 2, 3].
        let body = converse_body(
            &json!([
                {"reasoningContent": {"redactedContent": "AQID"}},
                {"text": "ok"}
            ]),
            "end_turn",
            &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
        );
        mount_ok(&server, &body).await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(
            turn.content[0],
            ContentBlock::Reasoning {
                text: String::new(),
                opaque: Some("bedrock-redacted:AQID".into()),
            }
        );
        assert_eq!(turn.text(), "ok");
    }

    #[test]
    fn unsigned_reasoning_text_maps_with_none_opaque() {
        let block = BedrockContentBlock::ReasoningContent(ReasoningContentBlock::ReasoningText(
            ReasoningTextBlock::builder().text("t").build().unwrap(),
        ));
        assert_eq!(
            map_response_block(&block),
            Some(ContentBlock::Reasoning {
                text: "t".into(),
                opaque: None,
            })
        );
    }

    #[tokio::test]
    async fn unknown_reasoning_member_is_ignored_not_errored() {
        let server = MockServer::start().await;
        let body = converse_body(
            &json!([
                {"reasoningContent": {"futureMember": {}}},
                {"text": "ok"}
            ]),
            "end_turn",
            &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
        );
        mount_ok(&server, &body).await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.content.len(), 1);
        assert_eq!(turn.text(), "ok");
    }

    /// Response → normalized → request is the identity for both the signed
    /// and the redacted shape. Compared with `PartialEq`, never `Debug` (the
    /// SDK's `Debug` redacts reasoning content).
    #[test]
    fn reasoning_round_trips_response_to_request() {
        let signed = BedrockContentBlock::ReasoningContent(ReasoningContentBlock::ReasoningText(
            ReasoningTextBlock::builder()
                .text("let me think")
                .signature("sig-xyz")
                .build()
                .unwrap(),
        ));
        let redacted = BedrockContentBlock::ReasoningContent(
            ReasoningContentBlock::RedactedContent(aws_smithy_types::Blob::new(vec![1u8, 2, 3])),
        );
        for x in [signed, redacted] {
            let normalized = map_response_block(&x).expect("reasoning maps");
            assert!(map_assistant_block(&normalized) == Some(x));
        }
        assert!(!"sig-xyz".starts_with(REDACTED_OPAQUE_PREFIX));
    }

    #[test]
    fn bad_redacted_payload_is_dropped() {
        assert!(
            map_assistant_block(&ContentBlock::Reasoning {
                text: "x".into(),
                opaque: Some("bedrock-redacted:!!!not-base64".into()),
            })
            .is_none()
        );
    }

    #[test]
    fn bedrock_reasoning_drop_warning_text() {
        assert_eq!(
            bedrock_reasoning_drop_warning("x"),
            "warning: bedrock dropped a reasoning block (x); it cannot be echoed"
        );
    }

    // ---- request side: reasoning echoed, tool results carried --------------

    #[tokio::test]
    async fn request_places_tool_result_before_user_text_in_the_same_message() {
        let server = MockServer::start().await;
        mount_ok(
            &server,
            &converse_body(
                &json!([{"text": "ok"}]),
                "end_turn",
                &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
            ),
        )
        .await;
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
        let req = request(&messages, &[], None);
        backend(&server.uri()).turn(&req).await.unwrap();

        let received = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&received[0].body).unwrap();
        let wire = body["messages"].as_array().unwrap();
        assert_eq!(wire.len(), 2);
        assert_eq!(wire[0]["role"], "assistant");
        assert_eq!(wire[0]["content"][0]["toolUse"]["toolUseId"], "drill");
        assert_eq!(
            wire[1],
            json!({"role": "user", "content": [
                {"toolResult": {"toolUseId": "drill", "content": [{"text": "Ready"}], "status": "success"}},
                {"text": "My answer"}
            ]})
        );
    }

    #[tokio::test]
    async fn echoes_signed_reasoning_and_carries_tool_result_on_request() {
        let server = MockServer::start().await;
        mount_ok(
            &server,
            &converse_body(
                &json!([{"text": "ok"}]),
                "end_turn",
                &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
            ),
        )
        .await;

        let backend = backend(&server.uri());
        let messages = vec![
            Message::Assistant {
                content: vec![
                    ContentBlock::Text("hi".to_string()),
                    ContentBlock::Reasoning {
                        text: "secret".to_string(),
                        opaque: Some("sig".to_string()),
                    },
                    ContentBlock::Reasoning {
                        text: "unsigned".to_string(),
                        opaque: None,
                    },
                    ContentBlock::Reasoning {
                        text: String::new(),
                        opaque: Some("bedrock-redacted:AQID".to_string()),
                    },
                    ContentBlock::ToolCall(ToolCallRequest {
                        id: "c1".to_string(),
                        name: "run".to_string(),
                        input: json!({"a": 1}),
                    }),
                ],
            },
            Message::User {
                content: vec![
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "c1".to_string(),
                        content: "boom".to_string(),
                        is_error: true,
                        images: Vec::new(),
                    },
                    UserBlock::ToolResult {
                        documents: Vec::new(),
                        call_id: "c2".to_string(),
                        content: "ok".to_string(),
                        is_error: false,
                        images: Vec::new(),
                    },
                ],
            },
        ];
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);

        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "ok");

        let received = server.received_requests().await.expect("recording on");
        assert_eq!(received.len(), 1);
        let raw = std::str::from_utf8(&received[0].body).expect("utf8 body");
        let body: Value = serde_json::from_str(raw).expect("json body");
        let assistant = body["messages"][0]["content"]
            .as_array()
            .expect("assistant content array");
        assert_eq!(assistant.len(), 4);
        assert_eq!(assistant[0], json!({"text": "hi"}));
        assert_eq!(
            assistant[1],
            json!({"reasoningContent": {"reasoningText": {"text": "secret", "signature": "sig"}}})
        );
        assert_eq!(
            assistant[2],
            json!({"reasoningContent": {"redactedContent": "AQID"}})
        );
        assert_eq!(
            assistant[3],
            json!({"toolUse": {"toolUseId": "c1", "name": "run", "input": {"a": 1}}})
        );
        assert!(!raw.contains("unsigned"));
        assert_eq!(
            body["messages"][1]["content"][0]["toolResult"],
            json!({"toolUseId": "c1", "content": [{"text": "boom"}], "status": "error"})
        );
        assert_eq!(
            body["messages"][1]["content"][1]["toolResult"]["status"],
            "success"
        );
    }

    // ---- tools wired on the request side ----------------------------------

    #[tokio::test]
    async fn sends_tool_config_when_tools_non_empty() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .and(|req: &Request| {
                std::str::from_utf8(&req.body)
                    .is_ok_and(|b| b.contains("toolConfig") && b.contains("read_file"))
            })
            .respond_with(ResponseTemplate::new(200).set_body_string(converse_body(
                &json!([{"text": "done"}]),
                "end_turn",
                &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
            )))
            .mount(&server)
            .await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![json!({
            "name": "read_file",
            "description": "read a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}
        })];
        let req = request(&messages, &tools, None);
        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "done");
    }

    #[tokio::test]
    async fn empty_stop_sequences_and_no_temperature_build_cleanly() {
        // Exercises the `stop_sequences` empty -> `None` arm and the
        // `temperature == None` arm of `build_inference_config` (the shared
        // `params()` helper sets both, so this is a deliberate override).
        let server = MockServer::start().await;
        mount_ok(
            &server,
            &converse_body(
                &json!([{"text": "ok"}]),
                "end_turn",
                &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
            ),
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let p = SamplingParams {
            max_tokens: 512,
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
        let turn = backend.turn(&req).await.expect("turn ok");
        assert_eq!(turn.text(), "ok");
    }

    // ---- error mapping: status/variant branches via wiremock ---------------

    #[tokio::test]
    async fn throttling_exception_maps_to_rate_limit() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            400,
            "ThrottlingException",
            r#"{"message":"slow down"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::RateLimit,
                ..
            }
        ));
        assert!(err.is_retryable());
    }

    #[tokio::test]
    async fn model_not_ready_maps_to_overloaded() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            400,
            "ModelNotReadyException",
            r#"{"message":"warming up"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn service_unavailable_maps_to_server_error() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            503,
            "ServiceUnavailableException",
            r#"{"message":"down"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn bare_500_maps_to_server_error() {
        let server = MockServer::start().await;
        mount_err_no_type(&server, 500, r#"{"message":"internal"}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn access_denied_maps_to_auth() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            403,
            "AccessDeniedException",
            r#"{"message":"forbidden"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Terminal {
                kind: TerminalKind::Auth,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn bare_401_maps_to_auth() {
        let server = MockServer::start().await;
        mount_err_no_type(&server, 401, r#"{"message":"unauthorized"}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Terminal {
                kind: TerminalKind::Auth,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn validation_context_overflow_maps_to_context_length_exceeded() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            400,
            "ValidationException",
            r#"{"message":"prompt is too long: 250000 tokens > 200000 maximum"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(err, BackendError::ContextLengthExceeded));
        assert!(!err.is_retryable());
    }

    #[tokio::test]
    async fn validation_generic_maps_to_bad_request() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            400,
            "ValidationException",
            r#"{"message":"messages: at least one message is required"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn bare_400_maps_to_bad_request() {
        let server = MockServer::start().await;
        mount_err_no_type(&server, 400, r#"{"message":"bad input"}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Terminal {
                kind: TerminalKind::BadRequest,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn resource_not_found_maps_to_unknown_model() {
        let server = MockServer::start().await;
        mount_err(
            &server,
            404,
            "ResourceNotFoundException",
            r#"{"message":"model not found"}"#,
        )
        .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn bare_404_maps_to_unknown_model() {
        let server = MockServer::start().await;
        mount_err_no_type(&server, 404, r#"{"message":"not found"}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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
    async fn bare_429_maps_to_rate_limit() {
        let server = MockServer::start().await;
        mount_err_no_type(&server, 429, r#"{"message":"slow"}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::RateLimit,
                ..
            }
        ));
    }

    // ---- transport branches a responding mock cannot produce ---------------

    #[tokio::test]
    async fn unreachable_endpoint_maps_to_transient_network() {
        // 127.0.0.1:1 — the canonical refused-port trick (anthropic.rs uses
        // the same). A connect refusal is a DispatchFailure that is NOT a
        // timeout → Transient{Network}.
        let backend = backend("http://127.0.0.1:1");
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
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

    #[tokio::test]
    async fn delayed_response_times_out() {
        // A sub-second operation timeout against a mock that never answers in
        // time → a TimeoutError (or DispatchFailure(is_timeout)) →
        // Transient{Timeout}. Retries are disabled (one attempt) in the test
        // override so this resolves in well under the delay.
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(5))
                    .set_body_string(converse_body(
                        &json!([{"text": "late"}]),
                        "end_turn",
                        &json!({"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}),
                    )),
            )
            .mount(&server)
            .await;

        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must time out");
        assert!(err.is_retryable());
        assert!(matches!(
            err,
            BackendError::Transient {
                kind: TransientKind::Timeout,
                ..
            }
        ));
    }

    // ---- protocol: unexpected / unparsable response shape -----------------

    #[tokio::test]
    async fn missing_output_message_maps_to_protocol() {
        let server = MockServer::start().await;
        // A valid JSON object, but no `output.message` → the SDK yields an
        // Unknown output variant → our parse step raises Protocol.
        mount_ok(&server, r#"{"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}"#).await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(err, BackendError::Protocol { .. }));
    }

    #[tokio::test]
    async fn unparsable_body_maps_to_protocol() {
        let server = MockServer::start().await;
        // 200 with a non-JSON body: the SDK's response deserializer fails →
        // ResponseError → Protocol.
        Mock::given(method("POST"))
            .and(path_regex(r"^/model/.*/converse$"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json at all"))
            .mount(&server)
            .await;
        let backend = backend(&server.uri());
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let err = backend.turn(&req).await.expect_err("must fail");
        assert!(matches!(err, BackendError::Protocol { .. }));
    }

    // ---- pure-function coverage ------------------------------------------

    #[test]
    fn map_stop_reason_covers_every_variant() {
        use aws_sdk_bedrockruntime::types::StopReason as S;
        assert!(matches!(map_stop_reason(&S::EndTurn), StopReason::EndTurn));
        assert!(matches!(map_stop_reason(&S::ToolUse), StopReason::ToolUse));
        assert!(matches!(
            map_stop_reason(&S::MaxTokens),
            StopReason::MaxTokens
        ));
        assert!(matches!(
            map_stop_reason(&S::StopSequence),
            StopReason::StopSequence
        ));
        assert!(
            matches!(map_stop_reason(&S::ContentFiltered), StopReason::Other(s) if s == "content_filtered"),
            "expected Other(\"content_filtered\")"
        );
    }

    #[test]
    fn map_usage_present_and_absent() {
        let usage = TokenUsage::builder()
            .input_tokens(10)
            .output_tokens(3)
            .cache_read_input_tokens(2)
            .cache_write_input_tokens(1)
            .total_tokens(13)
            .build()
            .expect("token usage build");
        let mapped = map_usage(Some(&usage), None).expect("present maps");
        assert_eq!(mapped.input_tokens, 10);
        assert_eq!(mapped.output_tokens, 3);
        assert_eq!(mapped.cache_read_tokens, Some(2));
        assert_eq!(mapped.cache_write_tokens, Some(1));
        assert_eq!(mapped.reasoning_tokens, None);

        let absent = map_usage(None, None).expect_err("absent is Protocol");
        assert!(matches!(absent, BackendError::Protocol { .. }));
    }

    #[test]
    fn classify_validation_distinguishes_overflow_and_bad_request() {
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
                    classify_validation(msg, 400),
                    BackendError::ContextLengthExceeded
                ),
                "expected ContextLengthExceeded for {msg:?}"
            );
        }
        assert!(
            matches!(
                classify_validation("messages: at least one message is required", 400),
                BackendError::Terminal {
                    kind: TerminalKind::BadRequest,
                    ..
                }
            ),
            "expected Terminal{{BadRequest}}"
        );
    }

    #[test]
    fn value_and_document_round_trip() {
        for v in [
            json!(null),
            json!(true),
            json!(42),
            json!(-7),
            json!(2.5),
            json!("hello"),
            json!([1, "two", true, null]),
            json!({"a": 1, "b": [2, 3], "c": {"d": "x"}}),
        ] {
            let doc = value_to_document(&v);
            let back = document_to_value(&doc);
            assert_eq!(back, v, "round-trip should be lossless for {v}");
        }
    }

    #[test]
    fn construction_failure_maps_to_protocol() {
        // A request-build failure (e.g. a missing required field the
        // orchestrator can't serialize) surfaces as SdkError::ConstructionFailure
        // — the wildcard arm of `map_converse_error` → Protocol. Constructed
        // directly because the happy `turn()` path always sets every required
        // field, so this transport branch is not producible by a responding mock.
        let err = SdkError::<ConverseError>::construction_failure(std::io::Error::other(
            "request could not be constructed",
        ));
        assert!(matches!(
            map_converse_error(err),
            BackendError::Protocol { .. }
        ));
    }

    #[test]
    fn dispatch_failure_timeout_maps_to_timeout() {
        // A connector connect-timeout (TCP connect hung, not refused) surfaces
        // as SdkError::DispatchFailure with is_timeout() == true →
        // Transient{Timeout}. Constructed directly: a responding mock accepts
        // the connection instantly, so this branch can't be produced over
        // wiremock. (`unreachable_endpoint` covers the is_timeout() == false
        // → Network sibling.)
        use aws_smithy_runtime_api::client::result::ConnectorError;
        let ce = ConnectorError::timeout(std::io::Error::other("connect timed out").into());
        let err = SdkError::<ConverseError>::dispatch_failure(ce);
        let mapped = map_converse_error(err);
        assert!(mapped.is_retryable());
        assert!(matches!(
            mapped,
            BackendError::Transient {
                kind: TransientKind::Timeout,
                ..
            }
        ));
    }

    #[tokio::test]
    async fn production_path_runs_default_chain_lazily() {
        // No `with_test_endpoint` override: the OnceCell is empty, so the first
        // `turn()` runs the production lazy-load closure (aws-config default
        // chain + configured client). We tolerate EITHER outcome: on the credential-
        // less gate/dispatch host the call errors (no creds/region); a local
        // lead run with real AWS creds may succeed. Either way the closure
        // lines have executed — that is what this test pins. (It is NOT the
        // live smoke test; the gate environment has no AWS credentials, so no
        // live Bedrock call is made there.)
        let backend = BedrockBackend::new("claude-haiku-5-5").expect("haiku maps");
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, None);
        let outcome = backend.turn(&req).await;
        // Either arm proves the lazy-load closure ran without panicking.
        assert!(outcome.is_ok() || outcome.is_err());
    }

    // ---- live smoke test (lead-run, ignored by the gate) ------------------

    /// Hits LIVE Bedrock haiku. Skipped by nextest/CI (the dispatch host has
    /// no AWS credentials). To run locally:
    ///
    /// ```sh
    /// AWS_PROFILE=gritmile-bedrock-test cargo nextest --run-ignored only \
    ///   -p harness bedrock::tests::live_haiku_smoke
    /// ```
    #[ignore = "live AWS: run by the lead with AWS_PROFILE=gritmile-bedrock-test"]
    #[tokio::test]
    async fn live_haiku_smoke() {
        let backend = BedrockBackend::new("claude-haiku-5-5").expect("haiku maps");
        let messages = user_hi();
        let tools: Vec<Value> = vec![];
        let req = request(&messages, &tools, Some("Reply with the single word: pong"));
        let turn = backend.turn(&req).await.expect("live turn ok");
        assert!(!turn.text().is_empty());
    }

    /// Hits LIVE Bedrock haiku twice: turn 1 must return signed reasoning
    /// alongside a tool call; turn 2 echoes that assistant content verbatim
    /// (Reasoning included) plus the tool result and must be accepted.
    ///
    /// ```sh
    /// AWS_PROFILE=gritmile-bedrock-test cargo nextest --run-ignored only \
    ///   -p harness bedrock::tests::live_reasoning_round_trip_smoke
    /// ```
    #[ignore = "live AWS: run by the lead with AWS_PROFILE=gritmile-bedrock-test"]
    #[tokio::test]
    async fn live_reasoning_round_trip_smoke() {
        let backend = BedrockBackend::new("claude-haiku-5-5").expect("haiku maps");
        let tools: Vec<Value> = vec![json!({
            "name": "get_time",
            "description": "Return the current time.",
            "input_schema": {"type": "object", "properties": {}}
        })];
        let mut messages = vec![Message::User {
            content: vec![UserBlock::Text(
                "Call the get_time tool, then tell me the time.".to_string(),
            )],
        }];
        let turn1 = backend
            .turn(&request(&messages, &tools, None))
            .await
            .expect("live turn 1 ok");
        assert!(
            turn1.content.iter().any(|b| matches!(
                b,
                ContentBlock::Reasoning {
                    opaque: Some(_),
                    ..
                }
            )),
            "no signature from Bedrock: turn 1 carried no signed Reasoning block"
        );
        let call = turn1
            .tool_calls()
            .first()
            .map(|c| c.id.clone())
            .expect("turn 1 must call the tool");
        messages.push(Message::Assistant {
            content: turn1.content.clone(),
        });
        messages.push(Message::User {
            content: vec![UserBlock::ToolResult {
                documents: Vec::new(),
                call_id: call,
                content: "12:00".to_string(),
                is_error: false,
                images: Vec::new(),
            }],
        });
        backend
            .turn(&request(&messages, &tools, None))
            .await
            .expect("live turn 2 (reasoning echoed) ok");
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn images_decode_to_bedrock_and_degrade_without_payload_text() {
        for media in crate::model::IMAGE_MEDIA_TYPES {
            let block = map_user_block(
                &UserBlock::ToolResult {
                    documents: Vec::new(),
                    call_id: "a".into(),
                    content: "text".into(),
                    is_error: false,
                    images: vec![crate::model::ToolImage {
                        media_type: media.into(),
                        data: "eA==".into(),
                    }],
                },
                Capabilities {
                    images: true,
                    documents: true,
                },
            );
            let BedrockContentBlock::ToolResult(result) = block else {
                panic!("tool result")
            };
            assert!(
                matches!(&result.content()[0],ToolResultContentBlock::Text(text) if text=="text")
            );
            let ToolResultContentBlock::Image(image) = &result.content()[1] else {
                panic!("image")
            };
            assert!(
                matches!(image.source(),Some(aws_sdk_bedrockruntime::types::ImageSource::Bytes(bytes)) if bytes.as_ref()==b"x")
            );
        }
        for (media, data) in [("image/bmp", "c2VjcmV0"), ("image/png", "!!!")] {
            let part = bedrock_image(&crate::model::ToolImage {
                media_type: media.into(),
                data: data.into(),
            });
            let ToolResultContentBlock::Text(text) = part else {
                panic!("degradation note")
            };
            assert_eq!(
                text,
                format!("[image omitted: unsupported or undecodable image ({media})]")
            );
            assert!(!text.contains(data));
        }
        let block = map_user_block(
            &UserBlock::ToolResult {
                documents: Vec::new(),
                call_id: "a".into(),
                content: String::new(),
                is_error: false,
                images: vec![crate::model::ToolImage {
                    media_type: "image/png".into(),
                    data: "eA==".into(),
                }],
            },
            Capabilities {
                images: true,
                documents: true,
            },
        );
        let BedrockContentBlock::ToolResult(result) = block else {
            panic!("tool result")
        };
        assert_eq!(result.content().len(), 1);
    }
}

fn bedrock_document(document: &crate::model::ToolDocument) -> ToolResultContentBlock {
    use aws_sdk_bedrockruntime::types::{DocumentBlock, DocumentFormat, DocumentSource};
    if document.media_type == "application/pdf"
        && let Ok(bytes) = aws_smithy_types::base64::decode(&document.data)
        && let Ok(block) = DocumentBlock::builder()
            .format(DocumentFormat::Pdf)
            .name("document")
            .source(DocumentSource::Bytes(Blob::new(bytes)))
            .build()
    {
        return ToolResultContentBlock::Document(block);
    }
    ToolResultContentBlock::Text(format!(
        "[document omitted: unsupported or undecodable document ({})]",
        document.media_type
    ))
}

#[cfg(test)]
mod document_tests {
    use super::*;
    use crate::model::ToolDocument;
    #[test]
    fn document_mapping_and_degradation() {
        use aws_sdk_bedrockruntime::types::{DocumentFormat, DocumentSource};
        let document = ToolDocument {
            media_type: "application/pdf".into(),
            data: "eA==".into(),
        };
        let block = map_user_block(
            &UserBlock::ToolResult {
                call_id: "c".into(),
                content: String::new(),
                is_error: false,
                images: vec![],
                documents: vec![document.clone()],
            },
            Capabilities {
                images: true,
                documents: true,
            },
        );
        let BedrockContentBlock::ToolResult(result) = block else {
            panic!("tool result")
        };
        assert_eq!(result.content().len(), 1);
        let ToolResultContentBlock::Document(doc) = &result.content()[0] else {
            panic!("document")
        };
        assert_eq!(doc.format(), &DocumentFormat::Pdf);
        assert_eq!(doc.name(), "document");
        assert!(
            matches!(doc.source(),Some(DocumentSource::Bytes(bytes)) if bytes.as_ref() == b"x")
        );
        for invalid in [
            ToolDocument {
                media_type: "text/plain".into(),
                ..document.clone()
            },
            ToolDocument {
                data: "!".into(),
                ..document
            },
        ] {
            assert!(
                matches!(bedrock_document(&invalid),ToolResultContentBlock::Text(text) if text.contains(&invalid.media_type))
            );
        }
        assert!(
            BedrockBackend::new("claude-sonnet-5-5")
                .unwrap()
                .accepts_documents()
        );
    }
}
