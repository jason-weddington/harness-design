//! The tool abstraction: the [`Tool`] trait, its [`ToolResult`] output
//! contract, the [`ToolRegistry`] that maps names to tools, and the
//! [`ToolCtx`] that carries per-run plumbing (the offload sink) into a tool's
//! `run`.
//!
//! This is the *shape* only — no concrete tools (`read_file`, `bash`,
//! …) live here; those land in later items. The pieces here establish the
//! contract every tool obeys:
//!
//! - **Signal over firehose.** A [`ToolResult`]'s `summary` is always small and
//!   its inline `detail` is bounded to [`DETAIL_CAP`] characters. The full
//!   output is offloaded through a [`ToolCtx`]-provided sink and its path
//!   advertised, so trimming the inline copy stays safe — the agent can read
//!   the offload path for the rest.
//! - **The registry is the boundary.** The agent can only invoke what's been
//!   registered; an unregistered name yields a structured `is_error`
//!   [`ToolResult`], never a panic.
//! - **Deterministic ordering.** The registry is a [`BTreeMap`] so `list()`
//!   output is stable across runs (byte-exact prompt-cache friendliness).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::workspace::Workspace;

/// Inline-`detail` size cap, in characters (~25K). Anything longer is
/// truncated in place and the full copy is offloaded via the [`ToolCtx`] sink.
pub const DETAIL_CAP: usize = 25_000;

/// Sink that persists a tool's full output to a run-scoped location and returns
/// the path to advertise back to the agent.
///
/// This is the seam to the run-scoped working directory. The real
/// disk-writing implementation lands with the run-record work; v1 ships only
/// [`StubOffloadSink`] so the [`ToolResult`] cap logic can be wired and tested
/// without a filesystem.
pub trait OffloadSink: Send + Sync {
    /// Persist `contents` somewhere durable and return the path it now lives
    /// at. Implementations must be infallible from the caller's perspective —
    /// offloading is a best-effort safety net, not a failure surface.
    fn offload(&self, contents: &str) -> PathBuf;
}

/// A no-op [`OffloadSink`] for tests and pre-wiring: it never touches disk and
/// hands back a deterministic placeholder path. Real disk wiring is a later
/// item; this keeps the cap logic exercisable today.
#[derive(Debug, Default, Clone, Copy)]
pub struct StubOffloadSink;

impl OffloadSink for StubOffloadSink {
    fn offload(&self, _contents: &str) -> PathBuf {
        PathBuf::from("<offload-stub>")
    }
}

/// Per-run context handed to every [`Tool::run`] call.
///
/// It carries the run-scoped [`Workspace`] (which owns confined path
/// resolution) and the offload sink. Future items thread project config and
/// budgets through here.
#[derive(Clone)]
pub struct ToolCtx {
    workspace: Arc<Workspace>,
    sink: Arc<dyn OffloadSink>,
    /// Keeps a [`ToolCtx::stub`] workspace's temp directory alive; it is
    /// removed when the last clone of the context drops. `None` for
    /// [`ToolCtx::new`], whose workspace the caller owns.
    _stub_root: Option<Arc<tempfile::TempDir>>,
}

impl ToolCtx {
    /// Build a context backed by the given workspace and offload sink.
    #[must_use]
    pub fn new(workspace: Arc<Workspace>, sink: Arc<dyn OffloadSink>) -> Self {
        Self {
            workspace,
            sink,
            _stub_root: None,
        }
    }

    /// Build a context for tests and examples: a fresh temp-directory
    /// [`Workspace`], removed when the last clone of the context drops, plus
    /// the [`StubOffloadSink`]. Not for production
    /// runs — real runs build a [`ToolCtx`] via [`ToolCtx::new`] with a
    /// run-scoped workspace and a real sink (e.g.
    /// [`DiskOffloadSink`](crate::workspace::DiskOffloadSink)).
    ///
    /// # Panics
    /// Panics if the process temp directory cannot be created or canonicalized.
    /// That is only reachable in a broken test environment.
    #[must_use]
    pub fn stub() -> Self {
        let root = tempfile::Builder::new()
            .prefix("harness-stub-workspace-")
            .tempdir()
            .expect("create stub workspace root under the system temp dir");
        let workspace = Workspace::new(root.path(), None)
            .expect("stub workspace root is an existing directory");
        Self {
            _stub_root: Some(Arc::new(root)),
            ..Self::new(Arc::new(workspace), Arc::new(StubOffloadSink))
        }
    }

    /// The run-scoped workspace. Tools resolve model-supplied paths through it
    /// (never touching the raw strings directly).
    #[must_use]
    pub fn workspace(&self) -> &Workspace {
        &self.workspace
    }

    /// Offload `contents` through the configured sink, returning the path.
    #[must_use]
    pub fn offload(&self, contents: &str) -> PathBuf {
        self.sink.offload(contents)
    }
}

/// The result of running a [`Tool`].
///
/// `summary` is always small and goes straight into the model context.
/// `detail` is an optional, bounded ([`DETAIL_CAP`]) inline elaboration.
/// `offload_path` points at the full, untruncated output when it was offloaded.
/// `is_error` flags a steering error (a tool failure the agent should react
/// to) versus a successful call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResult {
    /// Always-small headline that lands in the model context.
    pub summary: String,
    /// Optional inline elaboration, bounded to [`DETAIL_CAP`] characters.
    pub detail: Option<String>,
    /// Path to the full, untruncated output when it was offloaded to disk.
    pub offload_path: Option<PathBuf>,
    /// Whether this result represents a (steering) error rather than success.
    pub is_error: bool,
    /// End a conversational turn after the tool batch unless user input is queued.
    /// Ignored under `StopPolicy::RequireFinish`. The caller decides whether to mark an error result.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ends_turn: bool,
    /// Image attachments, separate from text and offloads.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<crate::model::ToolImage>,
    /// Native document attachments alongside extracted text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub documents: Vec<crate::model::ToolDocument>,
}

impl ToolResult {
    /// Mark this result as ending the conversational turn.
    #[must_use]
    pub fn ending_turn(mut self) -> Self {
        self.ends_turn = true;
        self
    }

    /// Attach native documents to this result.
    #[must_use]
    pub fn with_documents(mut self, documents: Vec<crate::model::ToolDocument>) -> Self {
        self.documents = documents;
        self
    }
    /// Attach images to this result.
    #[must_use]
    pub fn with_images(mut self, images: Vec<crate::model::ToolImage>) -> Self {
        self.images = images;
        self
    }

    /// A successful result with just a summary.
    pub fn ok(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            detail: None,
            offload_path: None,
            is_error: false,
            ends_turn: false,
            images: Vec::new(),
            documents: Vec::new(),
        }
    }

    /// An error result with just a summary. Errors are a *steering* surface —
    /// actionable messages the agent reacts to, not loop-crashing exceptions.
    pub fn error(summary: impl Into<String>) -> Self {
        Self {
            summary: summary.into(),
            detail: None,
            offload_path: None,
            is_error: true,
            ends_turn: false,
            images: Vec::new(),
            documents: Vec::new(),
        }
    }

    /// Build a successful result whose `detail` is bounded to [`DETAIL_CAP`]
    /// characters.
    ///
    /// If `detail` fits within the cap it passes through unchanged and nothing
    /// is offloaded. If it exceeds the cap, the full text is offloaded through
    /// the `ctx` sink, the inline copy is truncated to the cap and flagged with
    /// a pointer to the offload path, and `offload_path` is recorded.
    pub fn with_detail(
        summary: impl Into<String>,
        detail: impl Into<String>,
        ctx: &ToolCtx,
    ) -> Self {
        let summary = summary.into();
        let detail = detail.into();

        if detail.chars().count() <= DETAIL_CAP {
            return Self {
                summary,
                detail: Some(detail),
                offload_path: None,
                is_error: false,
                ends_turn: false,
                images: Vec::new(),
                documents: Vec::new(),
            };
        }

        let offload_path = ctx.offload(&detail);
        let truncated: String = detail.chars().take(DETAIL_CAP).collect();
        let marked = format!(
            "{truncated}\n…[truncated at {DETAIL_CAP} chars; full output at {}]",
            offload_path.display()
        );
        Self {
            summary,
            detail: Some(marked),
            offload_path: Some(offload_path),
            is_error: false,
            ends_turn: false,
            images: Vec::new(),
            documents: Vec::new(),
        }
    }
}

/// A capability the agent can invoke.
///
/// **Dyn-compatibility:** the agent holds tools as `Arc<dyn Tool>` in the
/// [`ToolRegistry`], so the trait must be object-safe. A bare `async fn` in a
/// trait is not yet dyn-compatible on this toolchain, so we use the
/// [`mod@async_trait`] crate, which desugars `async fn run` into a method
/// returning a boxed future — keeping `dyn Tool` usable. (The alternative,
/// hand-writing `-> Pin<Box<dyn Future>>`, is the same desugaring spelled out;
/// the macro is chosen for readability.)
#[async_trait]
pub trait Tool: Send + Sync {
    /// The tool's stable name — the key it's registered and invoked under.
    fn name(&self) -> &str;

    /// The tool's JSON input schema, as advertised to the model.
    fn schema(&self) -> Value;

    /// Execute the tool against `input`, using `ctx` for run-scoped plumbing.
    async fn run(&self, input: Value, ctx: &ToolCtx) -> ToolResult;

    /// Whether this tool is proxied to an MCP server (see [`crate::mcp`]).
    /// True only for those tools; it drives the `RunStats` MCP counters
    /// (`mcp_tool_calls` / `mcp_tool_call_errors`). Defaults to `false`.
    fn is_mcp(&self) -> bool {
        false
    }
}

/// Maps tool names to tools. The registered set *is* the agent's capability
/// boundary — there is no separate permission layer. Backed by a [`BTreeMap`]
/// so `list()` is deterministically ordered.
#[derive(Clone, Default)]
pub struct ToolRegistry {
    tools: BTreeMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    /// An empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `tool` under `name`, replacing any existing tool with that
    /// name.
    pub fn register(&mut self, name: impl Into<String>, tool: Arc<dyn Tool>) {
        self.tools.insert(name.into(), tool);
    }

    /// Fetch a registered tool by name, if any.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.get(name).cloned()
    }

    /// Remove and return a registered tool by name, if any.
    pub fn remove(&mut self, name: &str) -> Option<Arc<dyn Tool>> {
        self.tools.remove(name)
    }

    /// The schemas of all registered tools, in deterministic name order.
    #[must_use]
    pub fn list(&self) -> Vec<Value> {
        self.tools.values().map(|tool| tool.schema()).collect()
    }

    /// Invoke a registered tool by name.
    ///
    /// Invoking an unregistered name is *not* a panic — it returns a structured
    /// `is_error` [`ToolResult`], because an unknown tool is a steering signal
    /// the agent should see and recover from, not a crash.
    pub async fn invoke(&self, name: &str, input: Value, ctx: &ToolCtx) -> ToolResult {
        match self.get(name) {
            Some(tool) => tool.run(input, ctx).await,
            None => ToolResult::error(format!(
                "unknown tool `{name}`: not registered (registered tools are the only callable surface)"
            )),
        }
    }
}

/// A trivial tool that echoes its input back as the result summary. Exists to
/// exercise the [`Tool`] trait and [`ToolRegistry`] in tests; not a real v1
/// tool.
#[derive(Debug, Default, Clone, Copy)]
pub struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    // The trait fixes the return type as `&str`; returning a `&'static str`
    // here would diverge from the trait signature, so the lint doesn't apply.
    #[allow(clippy::unnecessary_literal_bound)]
    fn name(&self) -> &str {
        "echo"
    }

    fn schema(&self) -> Value {
        json!({
            "name": "echo",
            "description": "Returns its JSON input unchanged as the result summary.",
            "input_schema": { "type": "object" },
        })
    }

    async fn run(&self, input: Value, _ctx: &ToolCtx) -> ToolResult {
        ToolResult::ok(input.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DETAIL_CAP, EchoTool, OffloadSink, StubOffloadSink, Tool, ToolCtx, ToolRegistry, ToolResult,
    };
    use serde_json::json;
    use std::sync::Arc;

    #[test]
    fn tool_result_serde_preserves_unmarked_bytes_and_round_trips_the_mark() {
        let legacy = r#"{"summary":"done","detail":null,"offload_path":null,"is_error":false}"#;
        let unmarked = ToolResult::ok("done");
        assert_eq!(serde_json::to_string(&unmarked).unwrap(), legacy);
        assert_eq!(
            serde_json::from_str::<ToolResult>(legacy).unwrap(),
            unmarked
        );
        assert!(!ToolResult::error("failed").ends_turn);
        assert!(!ToolResult::with_detail("done", "detail", &ToolCtx::stub()).ends_turn);

        let marked = ToolResult::error("failed").ending_turn();
        let serialized = serde_json::to_value(&marked).unwrap();
        assert_eq!(serialized["ends_turn"], true);
        assert_eq!(
            serde_json::from_value::<ToolResult>(serialized).unwrap(),
            marked
        );
    }

    #[test]
    fn ok_and_error_constructors_set_flags() {
        let ok = ToolResult::ok("done");
        assert!(!ok.is_error);
        assert_eq!(ok.summary, "done");
        assert!(ok.detail.is_none());
        assert!(ok.offload_path.is_none());

        let err = ToolResult::error("boom");
        assert!(err.is_error);
        assert_eq!(err.summary, "boom");
    }

    #[test]
    fn detail_under_cap_passes_through() {
        let ctx = ToolCtx::stub();
        let small = "a".repeat(DETAIL_CAP); // exactly at the cap is still inline
        let result = ToolResult::with_detail("sum", small.clone(), &ctx);

        assert_eq!(result.detail.as_deref(), Some(small.as_str()));
        assert!(result.offload_path.is_none());
        assert!(!result.is_error);
    }

    #[test]
    fn detail_over_cap_truncates_and_flags() {
        let ctx = ToolCtx::stub();
        let big = "b".repeat(DETAIL_CAP + 500);
        let result = ToolResult::with_detail("sum", big, &ctx);

        let detail = result.detail.expect("detail present");
        assert!(
            detail.contains("truncated"),
            "detail should be flagged truncated"
        );
        assert!(
            detail.starts_with(&"b".repeat(DETAIL_CAP)),
            "inline copy keeps the first {DETAIL_CAP} chars"
        );
        // The retained content (before the marker) is bounded to the cap.
        let kept = detail.split('\n').next().unwrap();
        assert_eq!(kept.chars().count(), DETAIL_CAP);
        assert_eq!(result.offload_path, Some("<offload-stub>".into()));
    }

    #[test]
    fn stub_workspace_root_is_removed_when_the_last_clone_drops() {
        let ctx = ToolCtx::stub();
        let root = ctx.workspace().root().to_path_buf();
        assert!(root.is_dir());
        let clone = ctx.clone();
        drop(ctx);
        assert!(root.is_dir(), "a live clone keeps the root");
        drop(clone);
        assert!(!root.exists(), "the root leaked: {}", root.display());
        // Each stub gets its own root.
        assert_ne!(
            ToolCtx::stub().workspace().root(),
            ToolCtx::stub().workspace().root()
        );
    }

    #[test]
    fn stub_sink_returns_placeholder_path() {
        let sink = StubOffloadSink;
        assert_eq!(
            sink.offload("anything"),
            std::path::PathBuf::from("<offload-stub>")
        );
        // Via a ctx (the stub sink is what backs it) too.
        let ctx = ToolCtx::stub();
        assert_eq!(ctx.offload("x"), std::path::PathBuf::from("<offload-stub>"));
    }

    #[test]
    fn result_round_trips_through_serde() {
        let result = ToolResult::error("nope");
        let text = serde_json::to_string(&result).expect("serialize");
        let back: ToolResult = serde_json::from_str(&text).expect("deserialize");
        assert_eq!(result, back);
    }

    #[test]
    fn schema_is_parseable_json_object() {
        let schema = EchoTool.schema();
        assert!(schema.is_object(), "schema must be a JSON object");
        // Re-parse the serialized form to confirm it is valid JSON.
        let text = serde_json::to_string(&schema).expect("serialize schema");
        let reparsed: serde_json::Value = serde_json::from_str(&text).expect("reparse schema");
        assert_eq!(reparsed["name"], "echo");
    }

    #[tokio::test]
    async fn echo_tool_returns_input_as_summary() {
        let ctx = ToolCtx::stub();
        let out = EchoTool.run(json!({"hello": "world"}), &ctx).await;
        assert!(!out.is_error);
        assert_eq!(out.summary, json!({"hello": "world"}).to_string());
    }

    #[tokio::test]
    async fn registry_register_get_list_and_invoke() {
        let mut registry = ToolRegistry::new();
        registry.register("echo", Arc::new(EchoTool));

        // get returns the registered tool.
        assert!(registry.get("echo").is_some());

        // list returns each tool's schema.
        let schemas = registry.list();
        assert_eq!(schemas.len(), 1);
        assert_eq!(schemas[0]["name"], "echo");

        // invoke routes to the tool.
        let ctx = ToolCtx::stub();
        let out = registry.invoke("echo", json!({"k": 1}), &ctx).await;
        assert!(!out.is_error);
        assert_eq!(out.summary, json!({"k": 1}).to_string());
    }

    #[tokio::test]
    async fn unknown_tool_returns_structured_error_not_panic() {
        let registry = ToolRegistry::new();
        let ctx = ToolCtx::stub();
        let out = registry.invoke("does_not_exist", json!(null), &ctx).await;

        assert!(out.is_error);
        assert!(out.summary.contains("does_not_exist"));
        assert!(registry.get("does_not_exist").is_none());
    }

    #[test]
    fn register_replaces_existing_name() {
        let mut registry = ToolRegistry::new();
        registry.register("echo", Arc::new(EchoTool));
        registry.register("echo", Arc::new(EchoTool));
        assert_eq!(registry.list().len(), 1);
    }

    #[test]
    fn remove_unregisters_tool_and_returns_it() {
        let mut registry = ToolRegistry::new();
        registry.register("echo", Arc::new(EchoTool));
        let removed = registry.remove("echo");
        assert!(removed.is_some());
        assert!(registry.get("echo").is_none());
        assert!(registry.list().is_empty());
        assert!(registry.remove("echo").is_none());
    }

    #[test]
    fn echo_tool_name_and_schema_are_stable() {
        // `name()` is the registry/dispatch key: the loop looks up tools by
        // the name the Tool advertises, so a drift here would silently break
        // dispatch. The schema must agree on the same name.
        let echo = EchoTool;
        assert_eq!(echo.name(), "echo", "EchoTool.name() is the dispatch key");
        assert_eq!(
            echo.schema()["name"],
            "echo",
            "schema name must match name()"
        );
        assert!(
            echo.schema()["input_schema"]["type"] == "object",
            "echo schema must advertise an object input",
        );
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn image_less_result_has_no_images_key() {
        for result in [
            ToolResult::ok("ok"),
            ToolResult::error("bad"),
            ToolResult::with_detail("ok", "detail", &ToolCtx::stub()),
        ] {
            assert!(
                serde_json::to_value(&result)
                    .unwrap()
                    .get("images")
                    .is_none()
            );
        }
        let result = ToolResult::ok("ok").with_images(vec![crate::model::ToolImage {
            media_type: "image/png".into(),
            data: "eA==".into(),
        }]);
        let json = serde_json::to_string(&result).unwrap();
        assert_eq!(serde_json::from_str::<ToolResult>(&json).unwrap(), result);
    }
}

#[cfg(test)]
mod document_tests {
    use super::*;
    #[test]
    fn document_free_and_document_round_trip() {
        for result in [
            ToolResult::ok("ok"),
            ToolResult::error("bad"),
            ToolResult::with_detail("ok", "detail", &ToolCtx::stub()),
        ] {
            assert!(result.documents.is_empty());
            assert!(
                !serde_json::to_string(&result)
                    .unwrap()
                    .contains("documents")
            );
        }
        let result = ToolResult::ok("text").with_documents(vec![crate::model::ToolDocument {
            media_type: "application/pdf".into(),
            data: "eA==".into(),
        }]);
        let raw = serde_json::to_string(&result).unwrap();
        assert_eq!(serde_json::from_str::<ToolResult>(&raw).unwrap(), result);
    }
}
