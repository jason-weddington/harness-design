//! Core run-record data model — the serializable state the inner loop is a
//! function of.
//!
//! This module is **types only** by design. It defines the run record itself,
//! the per-criterion checklist (claim vs. verify), the finish disposition, and
//! the event-log entries. Persistence (the `RunStore` trait + `SQLite`),
//! the tool layer, and the loop engine all live elsewhere; the
//! illegal-states-unrepresentable encoding here is what those layers build on.
//!
//! See `docs/design/02-run-record-schema.md` for the design rationale —
//! especially the split between durable state and disposable context, and the
//! "agent claims, harness verifies" mechanism enforced by the
//! [`CriterionStatus::Verified`] variant requiring [`Evidence`].
//!
//! The completion contract has three legs: **the agent claimed**, **the checks
//! verified** ([`Verification`]), and **work demonstrably happened**
//! ([`ChangeEvidence`]). [`Disposition::Done`] carries both evidence types;
//! [`Disposition::AlreadySatisfied`] is its peer for a task that turned out to
//! need no change at all — same evidence discipline, never pushable.
//!
//! ## Determinism
//!
//! Maps use [`BTreeMap`], never [`std::collections::HashMap`]. Serialized JSON
//! is therefore byte-stable across runs — the discipline that keeps the prompt
//! cache hitting and makes the event log replayable.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::exec::{ChangeEvidence, CheckReport};
use crate::model::Message;

/// Current run-record schema version. Bump deliberately when the on-disk
/// format changes; the value is carried on every [`RunRecord`] so a loader
/// can migrate or refuse stale data.
pub const SCHEMA_VERSION: u32 = 2;

// ===== Backend settings (additive on the v2 wire) =====================

/// Provider family a [`BackendSettings`] describes.
///
/// Externally tagged (the serde default for a plain enum), so the wire forms
/// are the bare strings `"Anthropic"`, `"Bedrock"`, and `"Ollama"` — the
/// same convention [`Phase`] and [`FailureMode`] already use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendKind {
    /// Anthropic API direct.
    Anthropic,
    /// AWS Bedrock (Converse API).
    Bedrock,
    /// Ollama (local daemon or cloud over the same `/api/chat` wire).
    Ollama,
}

/// Resolved backend construction settings, recorded on every [`RunRecord`].
///
/// These are the settings the backend was CONSTRUCTED with — the model id,
/// the think level, the `num_ctx` the adapter was pinned with, and the
/// per-turn output cap resolved at construction time — NOT
/// what any server reported back: no backend currently echoes the SERVED
/// model (Ollama's `ResponseBody`, `ollama.rs:894-902`, does not
/// deserialize the `model` field the server returns), so this field is NOT
/// proof of served identity (the `kb-02979` "engine LABEL != IDENTITY"
/// lesson). Deliberately closed: exactly `kind`, `model`, `think`,
/// `num_ctx`, `num_ctx_source`, `max_tokens`, `max_tokens_source`, and
/// `keep_alive` (omitted when unset) — no api key, base URL, or credential field may ever be added here (the
/// record is a plaintext blob; the exact-key unit test pins that
/// mechanically).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendSettings {
    /// Which provider family the backend was constructed as.
    pub kind: BackendKind,
    /// The model id as constructed — provider-verbatim, with NO
    /// `ollama:`/`bedrock:` prefix (see [`Self::model_label`]).
    pub model: String,
    /// The resolved think level (the `OLLAMA_THINK` env spelling, via
    /// [`crate::ollama::ThinkLevel::as_str`]); `None` = the knob was unset.
    /// `None` serializes as explicit `null`.
    #[serde(default)]
    pub think: Option<String>,
    /// The `num_ctx` the backend was pinned with; `None` = unset (the
    /// provider's own default applies). `None` serializes as explicit
    /// `null`.
    #[serde(default)]
    pub num_ctx: Option<u32>,
    /// How `num_ctx` was chosen: `"explicit"` or `"probe"` (from
    /// [`crate::ollama::NumCtxSource::as_str`]); `None` exactly when
    /// `num_ctx` is `None` (the `Default` source pins no value). `None`
    /// serializes as explicit `null`. Historical note: records written
    /// between commits `d76792d` and the num_ctx-resolver restore carry the
    /// LEGACY strings `"env"` / `"localhost_default"` in this field —
    /// disambiguate by `run_start.harness_version` when querying drift
    /// across history.
    #[serde(default)]
    pub num_ctx_source: Option<String>,
    /// The per-turn output cap resolved at construction time (the turn-1
    /// rule): the `--max-tokens` override verbatim, else
    /// [`crate::model::ModelBackend::output_cap`]` (None)`. Unlike
    /// `num_ctx`, a run ALWAYS has a cap — so the `"fallback"` source DOES
    /// reach records (it is not a "pins no value" case, unlike
    /// `num_ctx_source`'s `Default` arm). `Some(max_tokens)` co-occurs with
    /// `Some(max_tokens_source)` in every record this version writes;
    /// `None` (a pre-cap record) serializes as explicit `null`.
    #[serde(default)]
    pub max_tokens: Option<u32>,
    /// How [`Self::max_tokens`] was produced: `"explicit"`, `"table"`,
    /// `"derived"`, `"clamped"`, or `"fallback"` (from
    /// [`crate::model::MaxTokensSource::as_str`]). `None` serializes as
    /// explicit `null`.
    #[serde(default)]
    pub max_tokens_source: Option<String>,
    /// The `TALOS_OLLAMA_KEEP_ALIVE` env spelling
    /// ([`crate::ollama::KeepAlive::as_env_string`]); `None` = unset.
    /// DELIBERATELY omitted when `None` (unlike the explicit-null sibling
    /// fields) so unset records stay byte-identical and old records
    /// deserialize.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
}

impl BackendSettings {
    /// The human-readable model label — BYTE-IDENTICAL to the label talos
    /// carried as the second element of `backend_from_env`'s tuple before
    /// this field existed: Anthropic is the model id verbatim, Bedrock and
    /// Ollama are prefixed.
    #[must_use]
    pub fn model_label(&self) -> String {
        match self.kind {
            BackendKind::Anthropic => self.model.clone(),
            BackendKind::Bedrock => format!("bedrock:{}", self.model),
            BackendKind::Ollama => format!("ollama:{}", self.model),
        }
    }
}

// ===== Compaction facts (additive on the v2 wire) =====================

/// The compaction telemetry a [`RunRecord`] persists — mirroring the ten
/// compaction counters on the engine's `RunStats` field-for-field. The
/// DEFAULT-path durability seam: `RunStats` itself is never persisted, and
/// without this field a compacting run that did not pass `--transcript`
/// would leave zero durable trace of having compacted.
///
/// Per-occurrence analysis — which iteration compacted, each event's
/// tier/trigger, the elided call ids and their offload paths, per-event
/// prompt sizes — requires `--transcript` (the `compaction` JSONL event).
/// The ground truth for the compacted history itself on the default path is
/// [`RunRecord::messages`]: the compacted `messages` are checkpointed
/// verbatim, stubs included.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompactionFacts {
    /// Compactions that changed history (a tier-0 walk is silent and
    /// uncounted).
    pub compactions: u32,
    /// 0 = never compacted, 1 = reasoning tail-truncated only,
    /// 2 = at least one tool-result payload elided.
    pub highest_compaction_tier: u8,
    /// Run-level sum of `prompt_before − first post-compaction raw prompt`,
    /// saturating: savings immediately re-consumed report 0. Per-occurrence
    /// reclaim requires the transcript.
    pub compaction_tokens_reclaimed: u64,
    /// `UserBlock::ToolResult` payloads replaced by a compaction stub.
    pub tool_results_elided: u32,
    /// Disorientation signal 1: `read_file` calls aimed at an offload path a
    /// compaction wrote (the agent re-reading an elided payload).
    pub compaction_elided_rereads: u32,
    /// Disorientation signal 2: calls re-issued after the first compaction
    /// that the run had already made before it.
    pub compaction_repeated_calls: u32,
    /// Orphan `ToolResult` blocks seen during a compaction walk — runtime
    /// tripwire, 0 expected (the pair-integrity invariant cannot breach by
    /// construction).
    pub compaction_orphan_tool_results: u32,
    /// Disorientation signal 3, pre-drop half: summed reasoning CHARACTER
    /// length before the first reasoning-dropping compaction. Chars, not
    /// `reasoning_tokens`, because Ollama — the only backend that compacts —
    /// reports `reasoning_tokens: None` in every `map_response` branch (a
    /// grounded deviation from design 08's token metric, comparable at
    /// chars/4).
    pub compaction_pre_reasoning_chars_sum: u64,
    /// The turn-count denominator of the pre-drop mean: mean = sum/turns.
    pub compaction_pre_reasoning_turns: u32,
    /// Disorientation signal 3, post-drop half: per-turn reasoning CHARACTER
    /// length after the first reasoning-dropping compaction (per turn,
    /// because the SHAPE is the signal: one large turn is a re-plan, a
    /// sustained rise is genuine disorientation).
    pub post_compaction_reasoning_chars: Vec<u64>,
}

// ===== Top-level run record ============================================

/// The single serializable state the inner loop reduces over.
///
/// The critical structural choice is the split between **durable state**
/// (survives a context reset — `phase`, `durable_facts`, `budgets`,
/// `last_gate_result`, `disposition`) and **disposable context** (`messages`).
/// That split is what lets the harness do a fresh-context restart before
/// quality degrades, without losing task progress.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// Deterministic id: `{task_id}:{attempt_n}`. Stable across restarts,
    /// so re-dispatch of the same attempt addresses the same record
    /// (idempotent dispatch).
    pub run_id: String,
    /// Schema tag for migration. See [`SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Which attempt this is for the underlying task.
    pub attempt_n: u32,

    // ---- frozen at dispatch (the seam from GTD) ----
    /// Groomed task snapshot — what the harness was dispatched against.
    pub task: Task,
    /// Per-project knobs: gate commands + model-routing hint.
    pub project_config: ProjectConfig,

    // ---- DURABLE STATE (survives a context reset) ----
    /// Outer control-flow position. Driven by hard-coded Rust, not the model.
    pub phase: Phase,
    /// Cross-window carrier: the AC checklist + append-only findings.
    pub durable_facts: DurableFacts,
    /// Consumed + limits for the bounded inner loop.
    pub budgets: Budgets,
    /// Latest structured `run_checks` result (`None` before the first run).
    pub last_gate_result: Option<GateResult>,
    /// `None` until the run terminates with a disposition.
    pub disposition: Option<Disposition>,
    /// Telemetry from the finish-recovery protocol — `None` unless the run
    /// reached the recovery terminal (gates green but the agent never called
    /// `finish` after N nudges). See [`RecoveryFacts`].
    #[serde(default)]
    pub recovery_facts: Option<RecoveryFacts>,
    /// The resolved backend the run was CONSTRUCTED with (see
    /// [`BackendSettings`] — construction-time settings, NOT proof of served
    /// identity). `None` for records written before this field existed:
    /// `#[serde(default)]` makes the omission deserialize to `None`, so
    /// [`SCHEMA_VERSION`] stays 2 and no migration is written.
    #[serde(default)]
    pub backend_settings: Option<BackendSettings>,
    /// The run's compaction counters (see [`CompactionFacts`]) — the
    /// aggregate telemetry a compacting run leaves on the DEFAULT path,
    /// where no transcript was written and `RunStats` is never persisted.
    /// `None` for records written before this field existed:
    /// `#[serde(default)]` makes the omission deserialize to `None`, so
    /// [`SCHEMA_VERSION`] stays 2 and no migration is written (the same
    /// additive precedent as [`Self::backend_settings`]). Stamped at every
    /// terminal exit path inside the loop, so a run that compacted always
    /// carries `Some`.
    #[serde(default)]
    pub compaction_facts: Option<CompactionFacts>,

    // ---- DISPOSABLE CONTEXT (scratch; may be dropped/compacted) ----
    /// Current model context window. Rebuildable from the event log on
    /// crash-resume; intentionally dropped on a fresh-context restart.
    pub messages: Vec<Message>,
}

// ===== Task & project config ==========================================

/// Groomed task snapshot, frozen at dispatch. The agent never edits the AC
/// itself — that anti-drift rule is enforced by the checklist mechanism
/// (see [`ChecklistItem`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Task {
    pub task_id: String,
    pub title: String,
    pub description: String,
    /// One entry per groomed acceptance criterion.
    pub acceptance_criteria: Vec<AcceptanceCriterion>,
    /// Files the task is scoped to (read/edit allowed by convention).
    pub files_in_scope: Vec<String>,
    /// What the task explicitly does NOT cover.
    pub scope_out: Vec<String>,
}

/// One groomed AC, paired with the check that verifies it (if any).
///
/// A `check` shipped with the AC is the gold-standard verification path
/// (`Verified(test)` evidence). When `check` is `None` the agent may need
/// to write its own check, or the AC may genuinely need a human reviewer
/// (`ClaimedDone` + `Evidence::NeedsHuman`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptanceCriterion {
    pub id: String,
    pub criterion: String,
    /// Optional shipped check command (gold-standard verification).
    pub check: Option<String>,
}

/// Per-project knobs the harness reads at dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectConfig {
    /// Gate commands `run_checks` should run, keyed by gate name. `BTreeMap`
    /// (not `HashMap`) for deterministic JSON ordering — what keeps the
    /// prompt cache byte-stable across windows.
    pub run_checks: BTreeMap<String, String>,
    /// Routing hint for the model backend (e.g. `"sonnet"`, `"ollama:llama"`).
    pub model_routing_hint: Option<String>,
}

// ===== Phase ===========================================================

/// Outer control-flow position. The predictable outer sequence is hard-coded
/// Rust; the open, bounded inner loop is the `InnerLoop` phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Init,
    Orient,
    InnerLoop,
    Checks,
    Finalize,
    Done,
}

// ===== Durable facts & the AC checklist ===============================

/// The cross-window carrier — a `passes:false` AC checklist plus a free-form
/// `findings` log of established facts / decisions / ruled-out approaches.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DurableFacts {
    /// One entry per AC. Items are **immutable** by policy (the harness never
    /// edits ids or criterion text — drift attempts are a `Blocked`
    /// disposition, not a silent rewrite).
    pub checklist: Vec<ChecklistItem>,
    /// Append-only free-form memory carried across context resets.
    pub findings: Vec<String>,
}

/// One AC criterion, tracked through its state machine. The `status` is the
/// only field the inner loop mutates; `id` and `criterion` are fixed at
/// dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChecklistItem {
    pub id: String,
    pub criterion: String,
    pub status: CriterionStatus,
}

/// Per-criterion state machine.
///
/// The agent may move a criterion up to `ClaimedDone` (a *claim* — "I think
/// this is met"). Only the harness writes `Verified`, and only after running
/// the criterion's check and seeing it pass.
///
/// **Illegal-states-unrepresentable:** the `Verified` variant carries
/// [`Evidence`], so a verified criterion without backing evidence simply
/// cannot exist as a value of this type. The
/// `verified_without_evidence_fails_to_deserialize` test pins this guarantee
/// at the wire boundary too.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum CriterionStatus {
    NotStarted,
    InProgress,
    ClaimedDone,
    Verified(Evidence),
}

/// What backs a `Verified` status, in descending trust.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Evidence {
    /// A deterministic check passed. Strongest. The check is either shipped
    /// with the AC (gold standard) or written by the agent (the
    /// outer-review-backstopped case).
    Test { name: String, command: String },
    /// A calibrated, rubric-based LLM-judge passed. Probabilistic; weaker
    /// than `Test`.
    Judge { judge_id: String, rationale: String },
    /// No automatable check exists (genuinely subjective AC). The harness
    /// refuses to auto-verify; the outer review must decide.
    NeedsHuman,
}

// ===== Budgets =========================================================

/// Consumed + limits for the bounded inner loop.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budgets {
    pub consumed: BudgetConsumed,
    pub limits: BudgetLimits,
    /// Wall-clock start. Stored as a string (e.g. RFC 3339) so the type
    /// stays dependency-free; the format is the caller's contract, the
    /// record cares only that it round-trips byte-stably.
    pub wall_clock_start: String,
}

/// Spend so far, ticked by the loop after each step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct BudgetConsumed {
    pub iterations: u32,
    pub tokens: u64,
    /// Cost in micro-dollars (millionths of a dollar) to avoid floats and
    /// keep arithmetic deterministic.
    pub cost_micros: u64,
}

/// Caps the inner loop must not exceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetLimits {
    pub iterations: u32,
    /// Cumulative token budget for the whole run, in billed tokens. `0` =
    /// unbounded. Consumption is the BILLED-TOKEN SUM
    /// `input_tokens + output_tokens + cache_read_tokens +
    /// cache_write_tokens` (each `Usage` `Option` cache field unwrapped to 0
    /// at accumulation) — NOT `Usage::input_tokens` alone (the UNCACHED
    /// REMAINDER: a fully-cached prompt reads near zero) and NOT the
    /// Anthropic wire sum `input + cache_creation + cache_read` (which omits
    /// completions entirely). It is a cumulative run budget that terminates
    /// between turns, never a per-turn output cap. The field records the arm
    /// of the RECORD-CREATING invocation — resume does not refresh it (the
    /// per-invocation arm rides `run_start.config.token_budget` and
    /// `budget_breach.armed_tokens`) — so a reviewer can verify the terminal
    /// from `limits.tokens` vs `consumed.tokens` without the transcript. No
    /// `#[serde(default)]` is needed: `tokens` predates `wall_clock_secs` in
    /// the schema; [`SCHEMA_VERSION`] stays 2, no migration.
    pub tokens: u64,
    /// Cost in micro-dollars — NEVER incremented: every consumption site
    /// passes `initial_consumed.cost_micros` through unchanged, and no site
    /// increments it anywhere. Arming a cost ceiling is DEFERRED: no
    /// token→price source exists anywhere in this repo, a compiled
    /// per-model rate table's failure mode is going stale silently (a stale
    /// rate under-charges a metered lane with no error), and caller-supplied
    /// rates are a separate config surface. Cost is out of scope until a
    /// pricing source lands; this field stays hardcoded `0` at the engine's
    /// construction site.
    pub cost_micros: u64,
    /// Wall-clock budget in seconds. `0` means unbounded. The harness
    /// self-terminates gracefully when elapsed seconds ≥ this value, writing
    /// recovery facts before the worker's hard kill arrives.
    ///
    /// `#[serde(default)]` is MANDATORY for backward-compatible deserialization
    /// of pre-existing `run.sqlite` records that were written before this field
    /// existed — they deserialize with `wall_clock_secs = 0` (unbounded).
    /// [`SCHEMA_VERSION`] stays 2; no migration is required.
    #[serde(default)]
    pub wall_clock_secs: u64,
}

// ===== Gate result =====================================================

/// Latest structured `run_checks` output — per-gate pass/fail with bounded
/// failure extracts. The done-oracle reads from this, not from any model
/// self-report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateResult {
    /// `true` only if every gate in `gates` passed.
    pub passed: bool,
    /// Per-gate outcomes, keyed by gate name. `BTreeMap` for deterministic
    /// ordering.
    pub gates: BTreeMap<String, GateOutcome>,
}

/// Outcome of a single quality gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateOutcome {
    pub passed: bool,
    pub summary: String,
    /// Bounded extract of the failure for steering. The full log lives on
    /// disk; the harness advertises that path via the tool layer.
    pub failure_extract: Option<String>,
}

// ===== Verification ====================================================

/// The evidence attached to a [`Disposition::Done`] — the justification for
/// accepting the agent's claim that the task is complete. Leg 2 of the
/// completion contract (the agent claimed, **the checks verified**, and work
/// demonstrably happened); leg 3 is [`ChangeEvidence`].
///
/// The loop is the ONLY constructor of [`Disposition::Done`] and it only
/// constructs it after a green harness-run verification (or explicitly records
/// [`Self::NoChecksConfigured`] when the run had no checks wired in). This
/// makes the "Done carries evidence" property a type-system invariant, not a
/// documentation convention.
///
/// **Scope of that invariant: [`Disposition::Done`] and
/// [`Disposition::AlreadySatisfied`] only.** [`Disposition::Answer`] also
/// carries a `Verification`, but there it is pure telemetry: answer mode's
/// mechanical verifier is the *result schema*, not the gate, so an accepted
/// `Answer` may carry a RED [`Self::Checks`] report. A red gate on an answer
/// run describes the WORKSPACE, which the answering agent did not author —
/// recorded as inherited state, never as the justification for acceptance.
///
/// `Eq` is NOT derived because [`CheckReport`] derives `PartialEq` but not
/// `Eq` — keeping the door open for a future field that isn't `Eq`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Verification {
    /// The harness re-ran the configured checks and they passed — on
    /// [`Disposition::Done`] / [`Disposition::AlreadySatisfied`], where a red
    /// report is a rejection and never reaches a disposition. On
    /// [`Disposition::Answer`] this variant records whatever the gate
    /// reported, green or red, as telemetry about the workspace; see the
    /// type-level doc above.
    Checks(CheckReport),
    /// No checks were configured for this run — there was nothing to verify
    /// against, so the loop accepted the `done` claim on trust.
    NoChecksConfigured,
}

// ===== Disposition =====================================================

/// Terminal status of a run. The discriminator is "does running the same
/// thing again have any chance of working?" — `Blocked` no, `Failed` maybe,
/// `Done` already worked, and `AlreadySatisfied` was never work in the first
/// place. [`Self::Answer`] sits outside that axis entirely: the run produced a
/// schema-validated *deliverable* rather than a change, so there is nothing to
/// re-run and nothing to push.
///
/// `Eq` is NOT derived because [`Verification::Checks`] wraps a
/// [`CheckReport`] that is `PartialEq`-only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Disposition {
    /// Gates green and every criterion `Verified`. Carries the outcome
    /// summary, the verification evidence, and the leg-3
    /// [`ChangeEvidence`] that justify the claim.
    Done {
        summary: String,
        verification: Verification,
        /// Leg 3 of the completion contract: work demonstrably happened.
        /// `#[serde(default)]` so records written before this field existed
        /// still deserialize — the same additive-on-the-wire convention
        /// [`BudgetLimits::wall_clock_secs`] uses, hence no `SCHEMA_VERSION`
        /// bump and no migration.
        #[serde(default)]
        change: ChangeEvidence,
    },
    /// The task turned out to be **already satisfied**: the gates were green,
    /// nothing needed changing, and the agent said so deliberately. Held to
    /// the same evidence discipline as [`Disposition::Done`] — it carries both
    /// the verification and the change evidence — but the run is **never**
    /// pushable, because no work happened to push.
    AlreadySatisfied {
        /// What the agent checked and why the task was already complete.
        reason: String,
        verification: Verification,
        /// The tree observation as observed. `AlreadySatisfied` imposes no
        /// tree constraint, so a `TreeChanged` value here is recorded, not
        /// rejected.
        change: ChangeEvidence,
    },
    /// The run's deliverable was a **schema-validated payload**, not a change
    /// to the workspace — answer mode's terminal. The agent claimed
    /// (`finish(answer)`), the configured result schema verified, and the
    /// validated `result` IS the evidence (leg 3 for answer mode is the
    /// payload, not the diff). Never pushable: nothing changed to push.
    ///
    /// `change` deliberately has NO `#[serde(default)]`, unlike
    /// [`Self::Done`]'s — that attribute exists only for backward
    /// compatibility with pre-leg-3 records, and there are no legacy `Answer`
    /// records to be compatible with.
    Answer {
        /// The payload the model supplied, after it validated against the
        /// run's configured result schema.
        result: serde_json::Value,
        /// Recorded telemetry about the workspace's gate, NOT the
        /// justification for acceptance — answer mode's verifier is the
        /// schema. May be a RED [`Verification::Checks`] report.
        verification: Verification,
        /// The tree observation as observed. This variant RECORDS change
        /// evidence; it imposes no constraint of its own.
        change: ChangeEvidence,
    },
    /// The spec or environment is the problem; retrying unchanged cannot
    /// help (ambiguous AC, missing access, out-of-scope ask).
    Blocked { decision_needed: String },
    /// The run is the problem, the spec is fine; retrying might work.
    Failed { mode: FailureMode, summary: String },
}

/// Why a `Failed` run failed. Drives the outer harness's retry decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FailureMode {
    /// The agent looped / made no progress.
    Loop,
    /// A budget cap was hit (iterations, tokens, cost, or wall clock).
    BudgetExhausted,
    /// A tool kept erroring across retries (not transient).
    PersistentToolError,
    /// Network / infra blip; almost certainly worth retrying.
    TransientInfra,
    /// The loop exited without the agent calling `finish` at all (e.g. the
    /// model stopped generating tool calls). The task is the problem; retrying
    /// unchanged is unlikely to help.
    StoppedWithoutFinish,
    /// Gates went green but the agent never called `finish` after N nudges —
    /// a probably-done run the harness force-terminated. Distinct from
    /// [`FailureMode::Loop`] (which is a model-declared `finish(failed)`) so
    /// the outer harness can recognize the recovery terminal on the
    /// non-persistent `run` path too.
    FinishDiscipline,
    /// The model hit the per-turn `max_tokens` cap without emitting a tool
    /// call; the task is NOT the problem — a config change (raise the cap)
    /// plausibly fixes the retry.
    Truncated,
    /// The model could not satisfy the configured answer schema across
    /// `ANSWER_SCHEMA_REJECTION_STREAK_CAP` consecutive rejections with
    /// identical shown error lists — a broken transport (e.g. a backend
    /// flattening object tool parameters to JSON text, the kb-03340 incident
    /// class) or an unsatisfiable schema, NOT a task failure. The run's last
    /// bounded rejection payload and streak telemetry are on the transcript
    /// (`run_end.stats`) so the schema or the backend lane can be fixed
    /// before retrying.
    AnswerSchemaExhausted,
}

/// Structured report attached to a disposition — also the eval-case seed
/// (every failed dispatch becomes a replayable eval case from its log).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispositionReport {
    /// Per-AC final status + evidence.
    pub checklist_final: Vec<ChecklistItem>,
    /// What the run spent.
    pub budget_spent: BudgetConsumed,
    /// Pointer to the trajectory in the event log.
    pub event_log_ref: String,
}

/// Telemetry captured by the harness's recovery terminals — written on EITHER
/// a [`FailureMode::FinishDiscipline`] terminal (finish-recovery: green gates +
/// static-tree spin nudges exhausted, OR green gates + model stopped producing
/// tool calls nudges exhausted) OR the wall-clock
/// [`FailureMode::BudgetExhausted`]-on-timeout terminal — all build it from the
/// same loop-locals. `None` on every other outcome: `Done`, `AlreadySatisfied`,
/// `Blocked`, `BackendError`. A GREEN-static `MaxIterations` (gates green, tree static,
/// model never called finish — and finish-recovery disabled via `max_nudges == 0`
/// OR the `FinishDiscipline` terminal simply did not trip before the cap) also
/// captures recovery facts, so the WIP the recovery feature exists to preserve
/// is no longer silently forfeited. The residual forfeit window is narrowed to
/// a RED-gate `MaxIterations` (including finish-recovery disabled via
/// `max_nudges == 0` that reaches the cap on a red gate), which leaves
/// `recovery_facts = None` — a red gate has nothing worth preserving. So
/// `recovery_facts.is_some()` means "a recovery terminal fired OR a
/// green-static `MaxIterations` was reached", NOT specifically `FinishDiscipline`.
///
/// The [`FailureMode::FinishDiscipline`] terminal has two trip sites: (1) the
/// green-static-spin site, where the model keeps making non-mutating tool calls
/// without calling `finish` across K static iterations; and (2) the
/// stop-terminal site added in 0.4.x, where the model ran `run_checks` green
/// in-loop and then stopped producing tool calls entirely (`EndTurn` with no calls)
/// without calling `finish`. Both sites exhaust the nudge budget before
/// terminating and produce the same `RecoveryFacts` structure with the same
/// persistence discipline. A third arming case reaches the same (2)
/// stop-terminal site: a nudge armed by observed work (`tree_dirty` latched
/// by a successful `edit_file`/`bash`) with a gate that was NEVER verified
/// green in-loop — exhausting into the same `FailureMode::FinishDiscipline`
/// terminal and writing the same `RecoveryFacts` with
/// `gates_green_at_exit == false`.
///
/// The three fields record what the loop observed at the recovery terminal so
/// the outer harness (or a reviewer) can recognize a probably-done-but-unclaimed
/// run and decide whether to push it forward. All three are loop-local views,
/// NOT a model self-report: `gates_green_at_exit` is the last `run_checks`
/// `is_error` flag, `tree_dirty` is whether any successful `edit_file`/`bash`
/// call executed over the run, and `nudge_statuses` is the ordered one-sentence
/// model replies captured from turns that followed a nudge without producing
/// an accepted `finish(done)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryFacts {
    /// The loop-local `last_gate_green` value at the recovery terminal. `true`
    /// means the last `run_checks` returned `is_error=false` and no successful
    /// mutating tool call has invalidated it since — i.e. the gates were green
    /// at the moment the harness force-terminated.
    #[serde(default)]
    pub gates_green_at_exit: bool,
    /// At least one successful mutating tool call (`edit_file` or `bash` with
    /// `!is_error`) executed over the run. A tree that was never touched is
    /// unlikely to be a "probably done" run.
    #[serde(default)]
    pub tree_dirty: bool,
    /// The ordered one-sentence model replies captured from turns that followed
    /// a nudge without producing an accepted `finish(done)`. May be empty for a
    /// tool-calls-only turn.
    #[serde(default)]
    pub nudge_statuses: Vec<String>,
}

// ===== Event log =======================================================

/// Append-only audit-trail entries. Each carries a monotonic `seq` that
/// provides an ordering key for log reconstruction — `seq` is NOT an
/// idempotency or replay key. On crash-resume, an interrupted tool call
/// (unpaired `ToolCallStarted`) is NEVER re-executed; the harness pairs it
/// by `call_id` and synthesizes an `is_error=true` `ToolCallResult` instead.
///
/// `Eq` is not derived because [`Event::ToolCallStarted`] carries
/// [`serde_json::Value`] (which can hold floats); `PartialEq` is enough for
/// the comparisons we want.
///
/// **Compatibility note:** the [`Event::Continuation`] variant was added
/// together with [`crate::engine::resume_continue`]. Consumers with an
/// exhaustive `match` over `Event` must add an arm when they bump their
/// harness rev, and a store containing `Continuation` rows cannot be read by
/// a harness built before that change (the unknown variant fails to
/// deserialize).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Event {
    /// The harness called the model.
    ModelCall {
        seq: u64,
        model: String,
        prompt_tokens: u64,
        completion_tokens: u64,
    },
    /// A tool call was started (recorded *before* execution — pairs with
    /// `ToolCallResult` by `call_id`). On crash-resume, an unpaired
    /// `ToolCallStarted` means the call was interrupted: the harness
    /// synthesizes an `is_error=true` `ToolCallResult` instead of re-executing
    /// the call (re-execution is NEVER safe — side effects may have already
    /// happened). `call_id` is the provider-assigned id from the
    /// [`crate::model::ToolCallRequest`] that triggered this entry.
    ToolCallStarted {
        seq: u64,
        name: String,
        args: serde_json::Value,
        call_id: String,
    },
    /// A tool call completed (success or steering error).
    ToolCallResult {
        seq: u64,
        name: String,
        is_error: bool,
        summary: String,
        offload_path: Option<String>,
    },
    /// The outer phase advanced.
    PhaseTransition { seq: u64, from: Phase, to: Phase },
    /// A budget tick — periodic spend update.
    BudgetTick { seq: u64, consumed: BudgetConsumed },
    /// The terminal disposition was written.
    DispositionSet { seq: u64, disposition: Disposition },
    /// A finished run was woken with a new user message by
    /// [`crate::engine::resume_continue`]. Appended exactly once per
    /// `resume_continue` pass, AFTER crash-tail reconciliation (so any
    /// synthetic [`Event::ToolCallResult`] precedes it) and AFTER the pre-loop
    /// checkpoint that already holds the message.
    ///
    /// Added with `resume_continue`: consumers with exhaustive matches over
    /// [`Event`] must add an arm when they bump their harness rev, and a store
    /// containing `Continuation` rows cannot be read by an older harness.
    Continuation {
        seq: u64,
        /// The caller's message, verbatim.
        message: String,
        /// The terminal disposition loaded from the store, before it was
        /// cleared for this pass.
        prior_disposition: Disposition,
        /// How the message was placed in the history: exactly `"coalesced"`
        /// (pushed as the last block of a trailing `Message::User`) or
        /// `"new_user_message"` (a fresh `Message::User`).
        assembly: String,
        /// The number of synthetic tool results crash-tail reconciliation
        /// added before the message (0 when the tail was clean).
        reconciled_tool_calls: u32,
    },
}

// =======================================================================
// Tests
// =======================================================================

#[cfg(test)]
mod tests {
    use super::{
        AcceptanceCriterion, BackendKind, BackendSettings, BudgetConsumed, BudgetLimits, Budgets,
        ChecklistItem, CompactionFacts, CriterionStatus, Disposition, DispositionReport,
        DurableFacts, Event, Evidence, FailureMode, GateOutcome, GateResult, Phase, ProjectConfig,
        RecoveryFacts, RunRecord, SCHEMA_VERSION, Task, Verification,
    };
    use crate::exec::ChangeEvidence;
    use crate::exec::{CheckCommand, ChecksRunner};
    use crate::model::{ContentBlock, Message, ToolCallRequest, UserBlock};
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Duration;

    fn sample_project_config() -> ProjectConfig {
        let mut run_checks = BTreeMap::new();
        run_checks.insert("fmt".to_string(), "cargo fmt --check".to_string());
        run_checks.insert(
            "clippy".to_string(),
            "cargo clippy -- -D warnings".to_string(),
        );
        run_checks.insert("test".to_string(), "cargo nextest run".to_string());
        ProjectConfig {
            run_checks,
            model_routing_hint: Some("sonnet".to_string()),
        }
    }

    fn sample_task() -> Task {
        Task {
            task_id: "task-42".to_string(),
            title: "Add run-record types".to_string(),
            description: "Implement the serde-serializable run record.".to_string(),
            acceptance_criteria: vec![
                AcceptanceCriterion {
                    id: "ac1".to_string(),
                    criterion: "RunRecord exists with all fields.".to_string(),
                    check: Some("cargo nextest run -p harness".to_string()),
                },
                AcceptanceCriterion {
                    id: "ac2".to_string(),
                    criterion: "JSON round-trips byte-stably.".to_string(),
                    check: None,
                },
            ],
            files_in_scope: vec!["crates/harness/src/run_record.rs".to_string()],
            scope_out: vec!["RunStore / SQLite persistence".to_string()],
        }
    }

    fn sample_durable_facts() -> DurableFacts {
        DurableFacts {
            checklist: vec![
                ChecklistItem {
                    id: "ac1".to_string(),
                    criterion: "RunRecord exists with all fields.".to_string(),
                    status: CriterionStatus::Verified(Evidence::Test {
                        name: "round_trip_run_record".to_string(),
                        command: "cargo nextest run".to_string(),
                    }),
                },
                ChecklistItem {
                    id: "ac2".to_string(),
                    criterion: "JSON round-trips byte-stably.".to_string(),
                    status: CriterionStatus::InProgress,
                },
                ChecklistItem {
                    id: "ac3".to_string(),
                    criterion: "Docs accurate".to_string(),
                    status: CriterionStatus::ClaimedDone,
                },
                ChecklistItem {
                    id: "ac4".to_string(),
                    criterion: "Pending".to_string(),
                    status: CriterionStatus::NotStarted,
                },
            ],
            findings: vec![
                "Used BTreeMap, not HashMap, for determinism.".to_string(),
                "serde_json is the only structural dep.".to_string(),
            ],
        }
    }

    fn sample_budgets() -> Budgets {
        Budgets {
            consumed: BudgetConsumed {
                iterations: 7,
                tokens: 12_345,
                cost_micros: 6_780,
            },
            limits: BudgetLimits {
                iterations: 50,
                tokens: 1_000_000,
                cost_micros: 5_000_000,
                wall_clock_secs: 0,
            },
            wall_clock_start: "2026-06-22T00:00:00Z".to_string(),
        }
    }

    fn sample_gate_result() -> GateResult {
        let mut gates = BTreeMap::new();
        gates.insert(
            "fmt".to_string(),
            GateOutcome {
                passed: true,
                summary: "fmt clean".to_string(),
                failure_extract: None,
            },
        );
        gates.insert(
            "clippy".to_string(),
            GateOutcome {
                passed: false,
                summary: "1 warning".to_string(),
                failure_extract: Some("warning: unused variable `x`".to_string()),
            },
        );
        GateResult {
            passed: false,
            gates,
        }
    }

    fn sample_messages() -> Vec<Message> {
        // Exercise the load-bearing model::Message block types:
        // User(Text) → Assistant(Reasoning+ToolCall) → User(ToolResult)
        // The call_id "c1" pairs the ToolCall with the ToolResult so
        // round_trip_run_record proves tool_call pairing and the Reasoning
        // opaque blob survive RunRecord serde.
        vec![
            Message::User {
                content: vec![UserBlock::Text("Do the task.".to_string())],
            },
            Message::Assistant {
                content: vec![
                    ContentBlock::Reasoning {
                        text: "Let me think about this…".to_string(),
                        opaque: Some("sig-abc123".to_string()),
                    },
                    ContentBlock::ToolCall(ToolCallRequest {
                        id: "c1".to_string(),
                        name: "read_file".to_string(),
                        input: serde_json::json!({ "path": "src/lib.rs" }),
                    }),
                ],
            },
            Message::User {
                content: vec![UserBlock::ToolResult {
                    documents: Vec::new(),
                    call_id: "c1".to_string(),
                    content: "fn add(a: i32, b: i32) -> i32 { a + b }".to_string(),
                    is_error: false,
                    images: Vec::new(),
                }],
            },
        ]
    }

    fn sample_run_record() -> RunRecord {
        RunRecord {
            run_id: "run-2026-06-22-abc".to_string(),
            schema_version: SCHEMA_VERSION,
            attempt_n: 1,
            task: sample_task(),
            project_config: sample_project_config(),
            phase: Phase::InnerLoop,
            durable_facts: sample_durable_facts(),
            budgets: sample_budgets(),
            last_gate_result: Some(sample_gate_result()),
            disposition: None,
            recovery_facts: None,
            backend_settings: None,
            compaction_facts: None,
            messages: sample_messages(),
        }
    }

    fn round_trip<T>(value: &T)
    where
        T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
    {
        let json = serde_json::to_string(value).expect("serialize");
        let back: T = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(value, &back, "round-trip should be lossless");
    }

    // ---- round-trip tests ----

    // Additive documents keep the stored schema version unchanged.
    #[test]
    fn round_trip_run_record_with_documents() {
        let mut record = sample_run_record();
        round_trip(&record);
        record.messages.push(Message::User {
            content: vec![UserBlock::ToolResult {
                images: Vec::new(),
                call_id: "document-call".into(),
                content: "image".into(),
                is_error: false,
                documents: vec![crate::model::ToolDocument {
                    media_type: "application/pdf".into(),
                    data: "eA==".into(),
                }],
            }],
        });
        round_trip(&record);
    }

    #[test]
    fn round_trip_run_record_with_images() {
        let mut record = sample_run_record();
        round_trip(&record);
        record.messages.push(Message::User {
            content: vec![UserBlock::ToolResult {
                documents: Vec::new(),
                call_id: "image-call".into(),
                content: "image".into(),
                is_error: false,
                images: vec![crate::model::ToolImage {
                    media_type: "image/png".into(),
                    data: "eA==".into(),
                }],
            }],
        });
        round_trip(&record);
    }

    #[test]
    fn round_trip_run_record() {
        round_trip(&sample_run_record());
    }

    #[test]
    fn round_trip_all_phases() {
        for phase in [
            Phase::Init,
            Phase::Orient,
            Phase::InnerLoop,
            Phase::Checks,
            Phase::Finalize,
            Phase::Done,
        ] {
            round_trip(&phase);
        }
    }

    #[test]
    fn round_trip_all_criterion_statuses() {
        round_trip(&CriterionStatus::NotStarted);
        round_trip(&CriterionStatus::InProgress);
        round_trip(&CriterionStatus::ClaimedDone);
        round_trip(&CriterionStatus::Verified(Evidence::Test {
            name: "t".to_string(),
            command: "cargo test".to_string(),
        }));
        round_trip(&CriterionStatus::Verified(Evidence::Judge {
            judge_id: "j1".to_string(),
            rationale: "looks good".to_string(),
        }));
        round_trip(&CriterionStatus::Verified(Evidence::NeedsHuman));
    }

    #[tokio::test]
    async fn round_trip_disposition_all_variants() {
        // Done — NoChecksConfigured (no CheckReport fixture needed)
        round_trip(&Disposition::Done {
            summary: "task complete".to_string(),
            verification: Verification::NoChecksConfigured,
            change: ChangeEvidence::default(),
        });

        // Done — Checks (real CheckReport from a trivially-green runner)
        let runner = ChecksRunner::new(
            CheckCommand {
                program: "/bin/sh".to_string(),
                args: vec!["-c".to_string(), "exit 0".to_string()],
            },
            PathBuf::from("/"),
            Duration::from_secs(5),
        );
        let report = runner.run(&crate::tool::ToolCtx::stub()).await;
        round_trip(&Disposition::Done {
            summary: "checks green".to_string(),
            verification: Verification::Checks(report),
            change: ChangeEvidence::default(),
        });

        // AlreadySatisfied — a PEER of Done, held to the same evidence
        // discipline (verification + change), never pushable.
        round_trip(&Disposition::AlreadySatisfied {
            reason: "the flag was already set".to_string(),
            verification: Verification::NoChecksConfigured,
            change: ChangeEvidence::TreeUnchanged,
        });

        // Answer — the schema-validated payload rides along verbatim.
        round_trip(&Disposition::Answer {
            result: serde_json::json!({
                "verdict": "ok",
                "findings": ["a", "b"],
                "score": 3,
            }),
            verification: Verification::NoChecksConfigured,
            change: ChangeEvidence::TreeUnchanged,
        });

        round_trip(&Disposition::Blocked {
            decision_needed: "Which API version?".to_string(),
        });
        for mode in [
            FailureMode::Loop,
            FailureMode::BudgetExhausted,
            FailureMode::PersistentToolError,
            FailureMode::TransientInfra,
            FailureMode::StoppedWithoutFinish,
            FailureMode::FinishDiscipline,
            FailureMode::Truncated,
            FailureMode::AnswerSchemaExhausted,
        ] {
            round_trip(&Disposition::Failed {
                mode,
                summary: "stuck".to_string(),
            });
        }
    }

    #[test]
    fn round_trip_disposition_report() {
        let report = DispositionReport {
            checklist_final: sample_durable_facts().checklist,
            budget_spent: sample_budgets().consumed,
            event_log_ref: "run-2026-06-22-abc/events".to_string(),
        };
        round_trip(&report);
    }

    #[test]
    fn round_trip_all_event_variants() {
        let events = vec![
            Event::ModelCall {
                seq: 1,
                model: "claude-sonnet-5".to_string(),
                prompt_tokens: 1024,
                completion_tokens: 256,
            },
            Event::ToolCallStarted {
                seq: 2,
                name: "edit_file".to_string(),
                args: serde_json::json!({
                    "path": "crates/harness/src/run_record.rs",
                    "old_string": "foo",
                    "new_string": "bar",
                }),
                call_id: "tool-call-c2".to_string(),
            },
            Event::ToolCallResult {
                seq: 3,
                name: "edit_file".to_string(),
                is_error: false,
                summary: "1 occurrence replaced".to_string(),
                offload_path: Some("/run/log/3.txt".to_string()),
            },
            Event::PhaseTransition {
                seq: 4,
                from: Phase::Orient,
                to: Phase::InnerLoop,
            },
            Event::BudgetTick {
                seq: 5,
                consumed: BudgetConsumed {
                    iterations: 1,
                    tokens: 100,
                    cost_micros: 10,
                },
            },
            Event::DispositionSet {
                seq: 6,
                disposition: Disposition::Done {
                    summary: "task complete".to_string(),
                    verification: Verification::NoChecksConfigured,
                    change: ChangeEvidence::default(),
                },
            },
            Event::Continuation {
                seq: 7,
                message: "AC4 unmet because ...".to_string(),
                prior_disposition: Disposition::Done {
                    summary: "task complete".to_string(),
                    verification: Verification::NoChecksConfigured,
                    change: ChangeEvidence::default(),
                },
                assembly: "new_user_message".to_string(),
                reconciled_tool_calls: 0,
            },
        ];
        for ev in &events {
            // Event has only PartialEq (Value blocks Eq); round_trip needs PartialEq.
            let json = serde_json::to_string(ev).expect("serialize");
            let back: Event = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(ev, &back);
        }
    }

    #[test]
    fn continuation_event_serde_round_trip() {
        let ev = Event::Continuation {
            seq: 3,
            message: String::new(),
            prior_disposition: Disposition::Failed {
                mode: FailureMode::BudgetExhausted,
                summary: "out of tokens".to_string(),
            },
            assembly: "coalesced".to_string(),
            reconciled_tool_calls: 1,
        };
        let json = serde_json::to_value(&ev).expect("serialize");
        assert_eq!(json["Continuation"]["assembly"], "coalesced");
        assert_eq!(json["Continuation"]["reconciled_tool_calls"], 1);
        let back: Event = serde_json::from_value(json).expect("deserialize");
        assert_eq!(ev, back);
    }

    #[test]
    fn round_trip_run_record_with_disposition_set() {
        let mut r = sample_run_record();
        r.disposition = Some(Disposition::Blocked {
            decision_needed: "AC #2 conflicts with AC #5".to_string(),
        });
        round_trip(&r);
    }

    #[test]
    fn round_trip_run_record_with_no_gate_result_or_routing_hint() {
        let mut r = sample_run_record();
        r.last_gate_result = None;
        r.project_config.model_routing_hint = None;
        round_trip(&r);
    }

    #[test]
    fn round_trip_durable_facts_default_is_empty() {
        let df = DurableFacts::default();
        assert!(df.checklist.is_empty());
        assert!(df.findings.is_empty());
        round_trip(&df);
    }

    #[test]
    fn round_trip_budget_consumed_default_is_zero() {
        let bc = BudgetConsumed::default();
        assert_eq!(bc.iterations, 0);
        assert_eq!(bc.tokens, 0);
        assert_eq!(bc.cost_micros, 0);
        round_trip(&bc);
    }

    // ---- determinism ----

    #[test]
    fn json_key_ordering_is_deterministic_via_btreemap() {
        // Insert in a non-alphabetical order; BTreeMap reorders to sorted, so
        // the serialized JSON should put keys in alphabetical order — and
        // every serialization of the same value should be byte-identical.
        let mut run_checks = BTreeMap::new();
        run_checks.insert("zeta".to_string(), "z".to_string());
        run_checks.insert("alpha".to_string(), "a".to_string());
        run_checks.insert("mid".to_string(), "m".to_string());
        let cfg = ProjectConfig {
            run_checks,
            model_routing_hint: None,
        };

        let s1 = serde_json::to_string(&cfg).expect("serialize");
        let s2 = serde_json::to_string(&cfg).expect("serialize");
        assert_eq!(s1, s2, "serialization must be byte-stable");

        let alpha = s1.find("alpha").expect("alpha present");
        let mid = s1.find("mid").expect("mid present");
        let zeta = s1.find("zeta").expect("zeta present");
        assert!(alpha < mid, "alpha must precede mid in {s1}");
        assert!(mid < zeta, "mid must precede zeta in {s1}");
    }

    #[test]
    fn run_record_serialization_is_byte_stable_across_calls() {
        let r = sample_run_record();
        let s1 = serde_json::to_string(&r).expect("serialize");
        let s2 = serde_json::to_string(&r).expect("serialize");
        let s3 = serde_json::to_string(&r).expect("serialize");
        assert_eq!(s1, s2);
        assert_eq!(s2, s3);
    }

    #[test]
    fn event_tool_call_started_serialization_is_byte_stable() {
        // Event::ToolCallStarted carries a serde_json::Value (args) whose
        // serialization must be byte-stable across calls — the invariant that
        // keeps the prompt cache hitting.  The existing byte-stability test
        // (run_record_serialization_is_byte_stable_across_calls) covers only
        // sample_run_record(), which structurally cannot exercise Event because
        // RunRecord contains no Event values.
        let event = Event::ToolCallStarted {
            seq: 42,
            name: "edit_file".to_string(),
            args: serde_json::json!({
                "path": "crates/harness/src/lib.rs",
                "old_string": "fn foo()",
                "new_string": "fn bar()",
            }),
            call_id: "call-abc-123".to_string(),
        };
        let s1 = serde_json::to_string(&event).expect("serialize first time");
        let s2 = serde_json::to_string(&event).expect("serialize second time");
        assert_eq!(
            s1, s2,
            "Event::ToolCallStarted serialization must be byte-identical across calls"
        );
    }

    // ---- illegal states unrepresentable ----

    #[test]
    fn verified_without_evidence_fails_to_deserialize() {
        // The `Verified` variant takes `Evidence`. Trying to parse it as a
        // bare unit variant (no payload) must fail — that is the
        // "illegal-states-unrepresentable" guarantee surfaced at the wire
        // boundary so external data can't smuggle in a status the type
        // system would reject.
        let bare = r#""Verified""#;
        let res: Result<CriterionStatus, _> = serde_json::from_str(bare);
        assert!(
            res.is_err(),
            "deserializing `Verified` without Evidence must fail, got Ok({:?})",
            res.ok()
        );

        // And the valid forms (every Evidence variant) parse fine.
        let json_needs_human = r#"{"Verified":"NeedsHuman"}"#;
        let parsed: CriterionStatus =
            serde_json::from_str(json_needs_human).expect("Verified+NeedsHuman is valid");
        assert!(matches!(
            parsed,
            CriterionStatus::Verified(Evidence::NeedsHuman)
        ));

        let json_test = r#"{"Verified":{"Test":{"name":"t","command":"cargo test"}}}"#;
        let parsed: CriterionStatus =
            serde_json::from_str(json_test).expect("Verified+Test is valid");
        assert!(matches!(
            parsed,
            CriterionStatus::Verified(Evidence::Test { .. })
        ));

        let json_judge = r#"{"Verified":{"Judge":{"judge_id":"j","rationale":"r"}}}"#;
        let parsed: CriterionStatus =
            serde_json::from_str(json_judge).expect("Verified+Judge is valid");
        assert!(matches!(
            parsed,
            CriterionStatus::Verified(Evidence::Judge { .. })
        ));

        // And the agent-writable claim states still parse as bare unit
        // variants — that's the agent's lane.
        for unit in ["NotStarted", "InProgress", "ClaimedDone"] {
            let json = format!("\"{unit}\"");
            let parsed: CriterionStatus =
                serde_json::from_str(&json).expect("unit variant is valid");
            assert!(!matches!(parsed, CriterionStatus::Verified(_)));
        }
    }

    #[test]
    fn done_missing_verification_fails_to_deserialize() {
        // `Disposition::Done` now requires `verification`. A JSON payload that
        // omits it must fail — the illegal-states-unrepresentable guarantee
        // surfaced at the wire boundary.
        let missing_verification = r#"{"Done":{"summary":"x"}}"#;
        let res: Result<Disposition, _> = serde_json::from_str(missing_verification);
        assert!(
            res.is_err(),
            "Done without `verification` must fail to deserialize, got Ok({:?})",
            res.ok()
        );

        // And the valid form (NoChecksConfigured) parses fine.
        let valid = r#"{"Done":{"summary":"x","verification":"NoChecksConfigured"}}"#;
        let parsed: Disposition = serde_json::from_str(valid).expect("valid Done deserializes");
        assert!(
            matches!(
                parsed,
                Disposition::Done {
                    verification: Verification::NoChecksConfigured,
                    ..
                }
            ),
            "parsed Done should carry NoChecksConfigured; got {parsed:?}"
        );
    }

    /// `Answer` requires BOTH `verification` and `change` on the wire —
    /// neither is `#[serde(default)]`, because there are no legacy `Answer`
    /// records to stay compatible with. Mirrors
    /// [`done_missing_verification_fails_to_deserialize`].
    #[test]
    fn answer_missing_evidence_fails_to_deserialize() {
        let missing_verification = r#"{"Answer":{"result":{},"change":"TreeUnchanged"}}"#;
        let res: Result<Disposition, _> = serde_json::from_str(missing_verification);
        assert!(
            res.is_err(),
            "Answer without `verification` must fail to deserialize, got Ok({:?})",
            res.ok()
        );

        let missing_change = r#"{"Answer":{"result":{},"verification":"NoChecksConfigured"}}"#;
        let res: Result<Disposition, _> = serde_json::from_str(missing_change);
        assert!(
            res.is_err(),
            "Answer without `change` must fail to deserialize, got Ok({:?})",
            res.ok()
        );

        let valid = r#"{"Answer":{"result":{},"verification":"NoChecksConfigured","change":"TreeUnchanged"}}"#;
        let parsed: Disposition = serde_json::from_str(valid).expect("valid Answer deserializes");
        assert!(
            matches!(
                parsed,
                Disposition::Answer {
                    verification: Verification::NoChecksConfigured,
                    change: ChangeEvidence::TreeUnchanged,
                    ..
                }
            ),
            "parsed Answer should carry its evidence; got {parsed:?}"
        );
    }

    /// `change` is additive on the wire: a record written before leg-3
    /// existed still deserializes, landing on [`ChangeEvidence::default()`]
    /// — the same `#[serde(default)]` convention `BudgetLimits::wall_clock_secs`
    /// uses, hence no `SCHEMA_VERSION` bump and no migration.
    #[test]
    fn done_without_change_key_deserializes_to_default() {
        let legacy = r#"{"Done":{"summary":"x","verification":"NoChecksConfigured"}}"#;
        let parsed: Disposition = serde_json::from_str(legacy).expect("legacy Done deserializes");
        match parsed {
            Disposition::Done { change, .. } => {
                assert_eq!(change, ChangeEvidence::default());
            }
            other => panic!("expected Done; got {other:?}"),
        }
    }

    #[test]
    fn schema_version_constant_is_what_we_publish() {
        assert_eq!(SCHEMA_VERSION, 2);
        // And the field on RunRecord defaults to this in our sample.
        assert_eq!(sample_run_record().schema_version, SCHEMA_VERSION);
    }

    // ---- recovery_facts backward-compat + round-trip ----

    /// A pre-existing v2 `RunRecord` JSON that OMITS the `recovery_facts` key
    /// (every record written before this field existed) must deserialize with
    /// `recovery_facts == None`. This is the `#[serde(default)]` guarantee
    /// surfaced at the wire boundary — the field is additive, no migration
    /// needed, no `SCHEMA_VERSION` bump.
    #[test]
    fn recovery_facts_omitted_key_deserializes_to_none() {
        // Serialize a sample record, strip the `recovery_facts` key from the
        // JSON, and deserialize — must yield `recovery_facts == None`.
        let r = sample_run_record();
        let json = serde_json::to_string(&r).expect("serialize");
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("parse as Value");
        if let serde_json::Value::Object(ref mut map) = value {
            map.remove("recovery_facts");
        }
        let stripped = serde_json::to_string(&value).expect("re-serialize");
        let parsed: RunRecord = serde_json::from_str(&stripped).expect("deserialize");
        assert_eq!(
            parsed.recovery_facts, None,
            "omitted recovery_facts key must default to None (pre-additive v2 records)"
        );
        // And the rest of the record is unchanged.
        assert_eq!(parsed.run_id, r.run_id);
        assert_eq!(parsed.schema_version, r.schema_version);
    }

    /// A `RunRecord` carrying `Some(RecoveryFacts{ .. })` must round-trip through
    /// serde without loss — the additive field is safe under the
    /// equality-based `round_trip` helper (serialize → deserialize → `assert_eq`).
    #[test]
    fn recovery_facts_some_round_trips() {
        let mut r = sample_run_record();
        r.recovery_facts = Some(RecoveryFacts {
            gates_green_at_exit: true,
            tree_dirty: true,
            nudge_statuses: vec!["still writing the failing-case test".to_string()],
        });
        round_trip(&r);
    }

    /// `RecoveryFacts` itself round-trips with all fields populated, including
    /// an empty `nudge_statuses` vector (the tool-calls-only-after-nudge case).
    #[test]
    fn recovery_facts_struct_round_trips() {
        let full = RecoveryFacts {
            gates_green_at_exit: true,
            tree_dirty: false,
            nudge_statuses: vec!["status one".to_string(), "status two".to_string()],
        };
        round_trip(&full);

        let empty_statuses = RecoveryFacts {
            gates_green_at_exit: false,
            tree_dirty: false,
            nudge_statuses: vec![],
        };
        round_trip(&empty_statuses);
    }

    /// `RecoveryFacts` deserializes from JSON that omits every field — the
    /// `#[serde(default)]` on each field makes the bare `{}` form valid, which
    /// is the contract a forward-compatible loader relies on.
    #[test]
    fn recovery_facts_empty_object_deserializes_to_defaults() {
        let bare = "{}";
        let parsed: RecoveryFacts = serde_json::from_str(bare).expect("bare object is valid");
        assert!(!parsed.gates_green_at_exit);
        assert!(!parsed.tree_dirty);
        assert!(parsed.nudge_statuses.is_empty());
    }

    // ---- backend_settings: exact key set, label, legacy deser, round-trip ----

    /// The wire shape is EXACTLY these seven keys — nothing more. This is the
    /// mechanical guard that an api key, base URL, or AWS credential field is
    /// never added to a value that gets persisted as a plaintext blob.
    #[test]
    fn backend_settings_serializes_to_exactly_seven_keys() {
        let s = BackendSettings {
            kind: BackendKind::Anthropic,
            model: "m".to_string(),
            think: None,
            num_ctx: None,
            num_ctx_source: None,
            max_tokens: None,
            max_tokens_source: None,
            keep_alive: None,
        };
        let v: serde_json::Value = serde_json::to_value(&s).expect("serialize");
        let obj = v.as_object().expect("must be an object");
        let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "kind",
                "max_tokens",
                "max_tokens_source",
                "model",
                "num_ctx",
                "num_ctx_source",
                "think"
            ],
            "exact key set — a credential-bearing field must never be added"
        );
        // Externally tagged unit variant → the bare provider string.
        assert_eq!(v["kind"], "Anthropic");
        // `None` serializes as EXPLICIT null (no `skip_serializing_if`).
        assert!(v["think"].is_null(), "unset think must be explicit null");
        assert!(
            v["num_ctx"].is_null(),
            "unset num_ctx must be explicit null"
        );
        assert!(
            v["num_ctx_source"].is_null(),
            "unset num_ctx_source must be explicit null"
        );
        assert!(
            v["max_tokens"].is_null(),
            "unset max_tokens must be explicit null (pre-cap record)"
        );
        assert!(
            v["max_tokens_source"].is_null(),
            "unset max_tokens_source must be explicit null (pre-cap record)"
        );
    }

    /// With `keep_alive` set the wire shape is exactly eight keys, and JSON
    /// lacking the key (every record written before the field) reads `None`.
    #[test]
    fn backend_settings_keep_alive_is_the_eighth_key_and_legacy_reads_none() {
        let s = BackendSettings {
            kind: BackendKind::Ollama,
            model: "m".to_string(),
            think: None,
            num_ctx: None,
            num_ctx_source: None,
            max_tokens: None,
            max_tokens_source: None,
            keep_alive: Some("10m".to_string()),
        };
        let v = serde_json::to_value(&s).expect("serialize");
        assert_eq!(v.as_object().unwrap().len(), 8);
        assert_eq!(v["keep_alive"], "10m");
        let mut legacy = v.clone();
        legacy.as_object_mut().unwrap().remove("keep_alive");
        let back: BackendSettings = serde_json::from_value(legacy).expect("legacy");
        assert_eq!(back.keep_alive, None);
    }

    /// `model_label` returns BYTE-IDENTICAL labels to the second tuple
    /// element `backend_from_env` used to return per provider.
    #[test]
    fn backend_settings_model_label_matches_the_historical_labels() {
        fn settings(kind: BackendKind, model: &str) -> BackendSettings {
            BackendSettings {
                kind,
                model: model.to_string(),
                think: None,
                num_ctx: None,
                num_ctx_source: None,
                max_tokens: None,
                max_tokens_source: None,
                keep_alive: None,
            }
        }
        assert_eq!(
            settings(BackendKind::Anthropic, "claude-haiku-4-5").model_label(),
            "claude-haiku-4-5"
        );
        assert_eq!(
            settings(BackendKind::Bedrock, "claude-haiku-4-5").model_label(),
            "bedrock:claude-haiku-4-5"
        );
        assert_eq!(
            settings(BackendKind::Ollama, "qwen3.8:27b").model_label(),
            "ollama:qwen3.8:27b"
        );
    }

    /// A pre-existing v2 `RunRecord` JSON that OMITS the `backend_settings`
    /// key (every record written before this field existed) must deserialize
    /// with `backend_settings == None` — the `#[serde(default)]` guarantee at
    /// the wire boundary: additive, no migration, no `SCHEMA_VERSION` bump.
    #[test]
    fn backend_settings_omitted_key_deserializes_to_none() {
        let r = sample_run_record();
        let json = serde_json::to_string(&r).expect("serialize");
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("parse as Value");
        if let serde_json::Value::Object(ref mut map) = value {
            map.remove("backend_settings");
        }
        let stripped = serde_json::to_string(&value).expect("re-serialize");
        let parsed: RunRecord = serde_json::from_str(&stripped).expect("deserialize");
        assert_eq!(
            parsed.backend_settings, None,
            "omitted backend_settings key must default to None (pre-additive v2 records)"
        );
        // And the rest of the record is unchanged.
        assert_eq!(parsed.run_id, r.run_id);
        assert_eq!(parsed.schema_version, r.schema_version);
    }

    /// A `RunRecord` carrying `Some(BackendSettings { .. })` with every field
    /// populated must round-trip through serde without loss.
    #[test]
    fn backend_settings_some_round_trips() {
        let mut r = sample_run_record();
        r.backend_settings = Some(BackendSettings {
            kind: BackendKind::Ollama,
            model: "qwen3.8:27b".to_string(),
            think: Some("high".to_string()),
            num_ctx: Some(131_072),
            num_ctx_source: Some("explicit".to_string()),
            max_tokens: Some(986_188),
            max_tokens_source: Some("derived".to_string()),
            keep_alive: Some("10m".to_string()),
        });
        round_trip(&r);
    }

    // ---- compaction_facts: additive deser, exact key set, round-trip ----

    /// A `CompactionFacts` value serializes to EXACTLY these ten keys — the
    /// mirror of the ten compaction counters on the engine's `RunStats`, so
    /// a future counter must be added to BOTH or the default path silently
    /// under-reports.
    #[test]
    fn compaction_facts_serializes_to_exactly_ten_keys() {
        let f = CompactionFacts {
            compactions: 2,
            highest_compaction_tier: 2,
            compaction_tokens_reclaimed: 12_345,
            tool_results_elided: 7,
            compaction_elided_rereads: 1,
            compaction_repeated_calls: 3,
            compaction_orphan_tool_results: 0,
            compaction_pre_reasoning_chars_sum: 9_800,
            compaction_pre_reasoning_turns: 11,
            post_compaction_reasoning_chars: vec![400, 900],
        };
        let v: serde_json::Value = serde_json::to_value(&f).expect("serialize");
        let obj = v.as_object().expect("must be an object");
        let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec![
                "compaction_elided_rereads",
                "compaction_orphan_tool_results",
                "compaction_pre_reasoning_chars_sum",
                "compaction_pre_reasoning_turns",
                "compaction_repeated_calls",
                "compaction_tokens_reclaimed",
                "compactions",
                "highest_compaction_tier",
                "post_compaction_reasoning_chars",
                "tool_results_elided",
            ],
            "exact key set — the ten RunStats compaction counters, field for field"
        );
    }

    /// A pre-existing v2 `RunRecord` JSON that OMITS the `compaction_facts`
    /// key (every record written before this field existed) must deserialize
    /// with `compaction_facts == None` — the `#[serde(default)]` additive
    /// guarantee, mirroring `backend_settings`: no migration, no
    /// `SCHEMA_VERSION` bump.
    #[test]
    fn compaction_facts_omitted_key_deserializes_to_none() {
        let r = sample_run_record();
        let json = serde_json::to_string(&r).expect("serialize");
        let mut value: serde_json::Value = serde_json::from_str(&json).expect("parse as Value");
        if let serde_json::Value::Object(ref mut map) = value {
            map.remove("compaction_facts");
        }
        let stripped = serde_json::to_string(&value).expect("re-serialize");
        let parsed: RunRecord = serde_json::from_str(&stripped).expect("deserialize");
        assert_eq!(
            parsed.compaction_facts, None,
            "omitted compaction_facts key must default to None (pre-additive v2 records)"
        );
        // And the rest of the record is unchanged.
        assert_eq!(parsed.run_id, r.run_id);
        assert_eq!(parsed.schema_version, r.schema_version);
        assert_eq!(parsed.schema_version, 2, "the schema version did NOT bump");
    }

    /// A `RunRecord` carrying `Some(CompactionFacts { .. })` with every
    /// field populated must round-trip through serde without loss.
    #[test]
    fn compaction_facts_some_round_trips() {
        let mut r = sample_run_record();
        r.compaction_facts = Some(CompactionFacts {
            compactions: 1,
            highest_compaction_tier: 2,
            compaction_tokens_reclaimed: 95_000,
            tool_results_elided: 4,
            compaction_elided_rereads: 2,
            compaction_repeated_calls: 1,
            compaction_orphan_tool_results: 0,
            compaction_pre_reasoning_chars_sum: 40_000,
            compaction_pre_reasoning_turns: 11,
            post_compaction_reasoning_chars: vec![500, 700, 0],
        });
        round_trip(&r);
    }

    // ---- copy/clone/derive smoke ----

    #[test]
    fn small_types_are_copy_and_clone() {
        // Compile-time-ish smoke: these types are `Copy`, so let-binding
        // through a value doesn't move it.
        let p = Phase::Done;
        let p2 = p;
        assert_eq!(p, p2);

        let m = FailureMode::TransientInfra;
        let m2 = m;
        assert_eq!(m, m2);

        let bc = BudgetConsumed {
            iterations: 1,
            tokens: 2,
            cost_micros: 3,
        };
        let bc2 = bc;
        assert_eq!(bc, bc2);

        let bl = BudgetLimits {
            iterations: 10,
            tokens: 20,
            cost_micros: 30,
            wall_clock_secs: 0,
        };
        let bl2 = bl;
        assert_eq!(bl, bl2);
    }

    #[test]
    fn record_clone_is_equal_to_source() {
        let r = sample_run_record();
        let cloned = r.clone();
        assert_eq!(r, cloned);
    }
}
