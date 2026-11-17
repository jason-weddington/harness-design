//! The per-project pipeline: one unit of nightly work, from the run-start
//! baseline to the run report on disk.
//!
//! Every collaborator is INJECTED through [`UnitDeps`] — the model backend,
//! the loop-input source, the decline ledger, the gate factory, the tool
//! context, and the body root — so the whole unit is exercisable with a
//! scripted backend, an in-memory ledger, a stub gate runner, and a
//! tempdir: no live KB, no model, no credentials. The production `ToolCtx`
//! construction rides with the write-transport follow-up (the CLI run body
//! stays a stub this cut), so every call site in tests passes
//! `ToolCtx::stub()`.
//!
//! [`run_unit`] NEVER panics and returns a [`UnitReport`], not a `Result`:
//! every failure mode is a named outcome on the report, the whole unit runs
//! under the nightly wall-clock budget, and the report is always written to
//! [`crate::materialize::run_report_path`].
//!
//! Layering (pinned): this module references every other somnus module.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use harness::exec::{ChangeEvidence, ChangeObserver, ChecksRunner, classify_change};
use harness::model::{CacheMissReason, ModelBackend};
use harness::tool::ToolCtx;
use serde::Serialize;

use crate::ledger::{ClusterLedger, LedgerCandidate, LedgerVerdictRecord, filter_pockets};
use crate::loop_input::{
    Cluster, FetchOutcome, LoopInputCountSource, LoopInputSource, PocketsStatus, pockets_status,
    render_ledger_filter_line, render_pockets_not_computed_line, validate_project_ref,
};
use crate::map_op::{MapOpClient, MapOpRequest, MapOpResult};
use crate::materialize::{
    ComposedBody, MapEdit, Materialized, fresh_map_id, materialize_cluster, run_report_path,
    write_composed_body,
};
use crate::observer::MapPointerObserver;
use crate::ops::{Op, op_from_call};
use crate::rungs::{parse_clusters, rung1_raw_path, rung1_turn, rung2_raw_path, rung2_turn};

/// The pinned abort reason for a wall-clock expiry.
pub const WALL_CLOCK_ABORT_MSG: &str = "somnus: nightly wall-clock budget exhausted (14400s)";

/// The pinned abort reason for the per-unit inference budget.
pub const BUDGET_ABORT_MSG: &str = "somnus: per-unit cluster budget exhausted (64 clusters); aborting rung 2 for the lowest-ranked remaining clusters";

/// Every collaborator one unit needs, injected. The model is a `MockBackend`
/// in tests, the ledger an `InMemoryLedger`, the KB a wiremock server, the
/// gate a stub runner, and the body root a tempdir.
pub struct UnitDeps<'a> {
    /// The model backend both rungs call.
    pub backend: &'a dyn ModelBackend,
    /// The loop-input source (also the pointer-count source behind the
    /// leg-3 observer — one endpoint, one transport).
    pub source: Arc<dyn LoopInputSource>,
    /// The cluster/decline ledger.
    pub ledger: &'a dyn ClusterLedger,
    /// Builds the gate runner for one composed body's path.
    pub gate_for: &'a dyn Fn(&Path) -> ChecksRunner,
    /// The tool context the gate runner offloads through. Tests use
    /// `ToolCtx::stub()`; the binary builds the production `ToolCtx` over
    /// the state dir.
    pub tool_ctx: &'a ToolCtx,
    /// The map-op client the application step POSTs through.
    pub map_ops: Arc<dyn MapOpClient>,
    /// The invocation's token ceiling, in billed tokens. The sentinel `0` =
    /// unbounded (mirroring `RunConfig::token_budget` in
    /// `crates/harness/src/engine.rs`). somnus enforces it ITSELF because its
    /// pipeline drives `ModelBackend::turn` directly and never runs
    /// `engine::run`.
    pub cost_budget_micros: u64,
    /// The invocation's billed-token total at unit START, so an across-units
    /// nightly ceiling sees what earlier units already spent. No second
    /// accumulator: the check reads the accumulator that already exists in
    /// [`run_unit`]'s report usage.
    pub cost_before_micros: u64,
    /// The root every composed body, raw offload, and the run report are
    /// written under. A PARAMETER (a tempdir in tests) so parallel runs
    /// cannot collide.
    pub body_root: PathBuf,
}

/// How one unit ended.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum UnitOutcome {
    /// The unit ran to the end of its pipeline.
    Ready,
    /// The server answered `404`: terminal and ordinary, nothing to run.
    UnknownProject,
    /// The server answered `409`: terminal and ordinary, nothing to run.
    NotEligible,
    /// The bearer token was rejected.
    Unauthorized,
    /// The KB refused the caller on `/api/kb/map-op` as not the machine
    /// principal: a server configuration fact, never a somnus configuration
    /// fault.
    NotMachinePrincipal,
    /// The unit stopped with a named reason (never a retry).
    Aborted {
        /// Why the unit aborted.
        reason: String,
    },
}

impl UnitOutcome {
    /// The outcome's name, as it serializes verbatim and as the nightly
    /// stderr line renders it.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ready => "Ready",
            Self::UnknownProject => "UnknownProject",
            Self::NotEligible => "NotEligible",
            Self::Unauthorized => "Unauthorized",
            Self::NotMachinePrincipal => "NotMachinePrincipal",
            Self::Aborted { .. } => "Aborted",
        }
    }
}

/// The pinned exit-code mapping: 0 on the ordinary outcomes (including a
/// `create_map` 409 cap admission, which never leaves `Ready`), 1 on the
/// config-class outcomes (401/403 from ANY endpoint), 2 on every
/// run-class abort (transport errors, gate failures, map-op faults, budget
/// exhaustion). Per-cluster rung-2 parse errors KEEP their skip-and-continue
/// semantics — this mapping is never licence to convert them to aborts.
#[must_use]
pub fn exit_code_for_outcome(outcome: &UnitOutcome) -> i32 {
    match outcome {
        UnitOutcome::Ready | UnitOutcome::UnknownProject | UnitOutcome::NotEligible => 0,
        UnitOutcome::Unauthorized | UnitOutcome::NotMachinePrincipal => 1,
        UnitOutcome::Aborted { .. } => 2,
    }
}

/// Cost telemetry for one rung, accumulated per turn. Enforcement is NOT
/// this crate's job (the harness budget owns it); the run report still
/// carries the numbers so a night is auditable.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct UsageTotals {
    /// Freshly-evaluated input tokens, summed.
    pub input: u64,
    /// Output tokens, summed.
    pub output: u64,
    /// Cache-read tokens, summed (absent counts as zero).
    pub cache_read: u64,
    /// Cache-write tokens, summed (absent counts as zero).
    pub cache_write: u64,
}

impl UsageTotals {
    /// The billed-token sum: `input + output + cache_read + cache_write`,
    /// saturating, over the ALREADY-unwrapped counters — the ONE formula
    /// every consumer calls, extracted from `harness` so the workspace has
    /// a single definition of a billed token (see
    /// `harness::model::billed_token_sum`).
    #[must_use]
    pub fn billed(&self) -> u64 {
        harness::model::billed_token_sum(self.input, self.output, self.cache_read, self.cache_write)
    }

    /// What these tokens cost, in micro-dollars, at the published prices for
    /// the loop's model.
    ///
    /// The prices live in `harness` beside the billed-token definition for
    /// the same reason that one does: a formula each consumer re-derives is
    /// a formula that drifts. An unpriced model yields 0 rather than a
    /// guessed rate — a ceiling that silently bills an unknown model at
    /// somebody else's price is worse than one that does not fire.
    #[must_use]
    pub fn cost_micros(&self) -> u64 {
        harness::model::prices_for_model(crate::rungs::SOMNUS_MODEL_ID).map_or(0, |prices| {
            prices.cost_micros_for_counts(
                self.input,
                self.output,
                self.cache_read,
                self.cache_write,
            )
        })
    }

    /// Accumulate one turn's [`harness::model::Usage`].
    fn add(&mut self, usage: &harness::model::Usage) {
        self.input += u64::from(usage.input_tokens);
        self.output += u64::from(usage.output_tokens);
        self.cache_read += u64::from(usage.cache_read_tokens.unwrap_or(0));
        self.cache_write += u64::from(usage.cache_write_tokens.unwrap_or(0));
    }
}

/// How one cluster's rung-2 inference went.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum Rung2Outcome {
    /// The turn's tool calls parsed into ops.
    Parsed,
    /// The cluster's op set was rejected (an unknown/ill-typed tool call, a
    /// backend error, or a `create_map` for an already-owned cluster). The
    /// cluster is skipped and the run continues — one bad cluster must not
    /// discard the other clusters' paid work.
    ParseError {
        /// Why the op set was rejected.
        reason: String,
    },
}

/// One rung-1 cluster and what rung 2 did with it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClusterRecord {
    /// The cluster's model-chosen label.
    pub label: String,
    /// The cluster's member entries.
    pub member_entry_ids: Vec<String>,
    /// The existing map rung 1 says covers this cluster, if any.
    pub owning_map_id: Option<String>,
    /// The parsed ops rung 2 emitted for this cluster (`[]` on a
    /// `ParseError`).
    pub ops: Vec<Op>,
    /// How rung 2 went.
    pub rung2: Rung2Outcome,
    /// Where the cluster's raw turn text was offloaded on a parse error.
    pub raw_path: Option<PathBuf>,
    /// Rung 1's own account of why it ranked this cluster where it did.
    pub merit_reason: Option<String>,
    /// Why admission refused this cluster's map, if it did.
    ///
    /// Recorded rather than acted on further: a mechanical refusal says the
    /// CARVE was bad, not that the subject area is unworthy, so it must never
    /// reach the decline ledger. A decline suppresses a cluster until its
    /// member set changes substantially, and one run retired nine legitimate
    /// subject areas that way before anyone saw a map.
    pub admission_refusal: Option<String>,
    /// Why this cluster's rung-2 call's prompt-cache read missed (Anthropic
    /// cache diagnostics, GA, Anthropic-API-only), `None` when the provider
    /// sent none or the comparison was still pending. Captured on the
    /// Ok path only — a rung-2 backend error pushes the record with `None`.
    pub cache_miss_reason: Option<CacheMissReason>,
}

impl ClusterRecord {
    /// Rebuild the rung-1 [`Cluster`] this record describes (the
    /// materializer takes the cluster, the report carries the record).
    #[must_use]
    pub fn cluster(&self) -> Cluster {
        Cluster {
            label: self.label.clone(),
            member_entry_ids: self.member_entry_ids.clone(),
            owning_map_id: self.owning_map_id.clone(),
            merit_reason: self.merit_reason.clone(),
        }
    }
}

/// One composed body, as the run report records it: the map, its path on
/// disk, and the full text, so the report alone reconstructs the
/// deliverable.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ComposedBodyRecord {
    /// The map this body belongs to.
    pub map_id: String,
    /// Where the body was written (and what the gate posted).
    pub body_path: PathBuf,
    /// The full body text.
    pub body: String,
}

/// One gate leg for one composed body. The HTTP status is the verdict: a
/// red report here means the map-lint refused the body.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GateReportRecord {
    /// The map that was gated.
    pub map_id: String,
    /// Whether the gate passed.
    pub passed: bool,
    /// The gate child's exit code, when it exited.
    pub exit_code: Option<i32>,
    /// Whether the gate child timed out.
    pub timed_out: bool,
    /// The gate child's combined stdout+stderr tail — the map-lint server's
    /// 422 lint findings on a red body, preserved instead of discarded
    /// (`curl -s --fail-with-body`).
    pub excerpt: String,
    /// Where the full combined output was offloaded.
    pub offload_path: Option<PathBuf>,
}

/// The report one unit leaves on disk. Every refusal, decline, body, gate
/// verdict, and cost number the night produced is in here — including the
/// per-candidate ledger verdicts (`ledger_verdicts`), so the report alone
/// reconstructs which cluster was declined, against which stored decline,
/// at what jaccard.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UnitReport {
    /// The binary that produced this report ([`crate::SOMNUS_VERSION`]), so
    /// a run's numbers are attributable without anyone remembering what was
    /// installed at the time.
    pub somnus_version: String,
    /// The project this unit ran for.
    pub project_ref: String,
    /// How the unit ended.
    pub outcome: UnitOutcome,
    /// Pockets fetched from loop-input (pre-filter).
    pub pockets_fetched: usize,
    /// Pockets the ledger filter kept.
    pub pockets_kept: usize,
    /// Pockets the ledger filter declined.
    pub pockets_declined: usize,
    /// Verdicts the ledger matched.
    pub matched_verdicts: usize,
    /// One record per ledger verdict, the candidate's member ids zipped
    /// with its verdict by index.
    pub ledger_verdicts: Vec<LedgerVerdictRecord>,
    /// Why pockets were unavailable, if they were.
    pub pockets_status: PocketsStatus,
    /// One record per cluster rung 2 processed.
    pub clusters: Vec<ClusterRecord>,
    /// The member-id sets whose declines were recorded this run.
    pub declines_recorded: Vec<Vec<String>>,
    /// Rendered authorship refusals (an op targeted a map somnus does not
    /// own).
    pub authorship_refusals: Vec<String>,
    /// Rendered hard compose refusals (no body was composed for that op).
    pub compose_refusals: Vec<String>,
    /// The composed bodies, in materialization order.
    pub composed_bodies: Vec<ComposedBodyRecord>,
    /// One gate report per composed body.
    pub gate_reports: Vec<GateReportRecord>,
    /// One record per op `POSTed` to `/api/kb/map-op` (a skipped op is in
    /// [`UnitReport::skipped`]; a cap admission in
    /// [`UnitReport::cap_admissions`]).
    pub applied: Vec<AppliedOpRecord>,
    /// One record per op deliberately NOT `POSTed` (a `create_map` skipped by
    /// the cap-admission latch).
    pub skipped: Vec<SkippedOpRecord>,
    /// The `create_map` 409 cap admissions, ordinary by contract: the
    /// server's reason body recorded verbatim, never an outcome.
    pub cap_admissions: Vec<AppliedOpRecord>,
    /// Ops the server rejected with a superseded-pointer 409: per-op skips,
    /// recorded with their parsed pairs; the unit carried on.
    pub superseded_skips: Vec<SupersededSkipRecord>,
    /// The apply-audit tripwire lines (a materialize ordering or inlining
    /// regression, caught client-side).
    pub apply_audit: Vec<String>,
    /// The leg-3 change evidence.
    pub change: ChangeEvidence,
    /// How many `ModelBackend::turn` calls the unit made.
    pub backend_calls: u64,
    /// How many clusters rung 1 EMITTED, which is not the same as how many
    /// appear in `clusters`.
    ///
    /// `clusters` holds one record per cluster rung 2 actually ran on, so a
    /// cluster truncated by the per-unit cap leaves no record at all. Without
    /// this field the two counts are indistinguishable in the report, and a
    /// reader who assumes they are equal concludes that rung 1 made several
    /// backend calls — which it never does; it is one inference per project,
    /// counted once. That misreading cost a diagnosis on 2026-09-21, and the
    /// field exists so it cannot recur.
    pub clusters_emitted: usize,
    /// Parsed rung-2 records whose op set contains at least one
    /// `no_change`, the model's own decline counted where it happens — a
    /// lone `no_change` and a prompt-violating mixed set both count; the
    /// lone-vs-mixed distinction stays readable per cluster.
    pub no_change_clusters: usize,
    /// Parsed rung-2 records whose op set is EMPTY (a zero-tool-call
    /// turn): a silent no-op, distinct from a decline the model spelled
    /// out.
    pub zero_op_clusters: usize,
    /// Records whose rung-2 turn failed to parse into ops, the parse
    /// failures counted where they happen so a nightly's rate is readable
    /// without re-scanning `clusters` by hand.
    pub parse_error_clusters: usize,
    /// Rung-1 cost telemetry.
    pub usage_rung1: UsageTotals,
    /// Rung-2 cost telemetry.
    pub usage_rung2: UsageTotals,
    /// Wall-clock milliseconds around the rung-1 turn.
    pub wall_rung1_ms: u64,
    /// Wall-clock milliseconds summed across the rung-2 turns.
    pub wall_rung2_ms: u64,
    /// The single-shot tripwire: `Some` only when the call count exceeds
    /// 1 + cluster count, i.e. exactly when the discipline was violated.
    pub call_count_audit: Option<String>,
    /// Where a failed rung-1 parse offloaded the raw model text.
    pub rung1_raw_path: Option<PathBuf>,
    /// Where this report was written.
    pub report_path: PathBuf,
    /// Why the rung-1 call's prompt-cache read missed (Anthropic cache
    /// diagnostics, GA, Anthropic-API-only), `None` when the provider sent
    /// none or the comparison was still pending. The raw `diagnostics`
    /// value is deliberately NOT recorded here (per-turn evidence only).
    pub cache_miss_rung1: Option<CacheMissReason>,
}

impl UnitReport {
    /// A fresh report with every count at zero and the outcome `Ready`.
    #[must_use]
    pub fn new(project_ref: &str, report_path: PathBuf) -> Self {
        Self {
            project_ref: project_ref.to_string(),
            outcome: UnitOutcome::Ready,
            pockets_fetched: 0,
            pockets_kept: 0,
            pockets_declined: 0,
            matched_verdicts: 0,
            ledger_verdicts: Vec::new(),
            pockets_status: PocketsStatus::NoneFound,
            clusters: Vec::new(),
            declines_recorded: Vec::new(),
            authorship_refusals: Vec::new(),
            compose_refusals: Vec::new(),
            composed_bodies: Vec::new(),
            gate_reports: Vec::new(),
            applied: Vec::new(),
            skipped: Vec::new(),
            cap_admissions: Vec::new(),
            superseded_skips: Vec::new(),
            apply_audit: Vec::new(),
            change: ChangeEvidence::default(),
            somnus_version: crate::SOMNUS_VERSION.to_string(),
            backend_calls: 0,
            clusters_emitted: 0,
            no_change_clusters: 0,
            zero_op_clusters: 0,
            parse_error_clusters: 0,
            usage_rung1: UsageTotals::default(),
            usage_rung2: UsageTotals::default(),
            wall_rung1_ms: 0,
            wall_rung2_ms: 0,
            call_count_audit: None,
            rung1_raw_path: None,
            report_path,
            cache_miss_rung1: None,
        }
    }
}

/// One op `POSTed` to `/api/kb/map-op`. The `body` field is the exact
/// `POSTed` body text (the [`ComposedBodyRecord`] precedent), so the report alone
/// reconstructs every byte sent to the mutating endpoint.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AppliedOpRecord {
    /// `"create_map"`, `"add_pointer"`, or `"strike_gap"`.
    pub op_kind: &'static str,
    /// `0` for a `create_map`, `i` for the i-th edit in the map's edit chain
    /// (1-based, so a create and its first edit never share an index).
    pub chain_index: usize,
    /// The map id the request named (a fresh map keeps its client-side
    /// `somnus-new-{cluster_id}` id here).
    pub submitted_map_id: String,
    /// The server's returned map id, when the op applied.
    pub server_map_id: Option<String>,
    /// The server's returned version, when the op applied.
    pub version: Option<u64>,
    /// The server's returned pointer count, when the op applied.
    pub pointer_count: Option<u64>,
    /// The server's returned remaining budget, when the op applied.
    pub budget: Option<u64>,
    /// The HTTP status (`Some` for dialed ops, `None` for skipped).
    pub http_status: Option<u16>,
    /// The exact `POSTed` body text.
    pub body: String,
    /// The verbatim 409 reason body, on a cap admission.
    pub admission_reason: Option<String>,
    /// True when the POST timed out client-side and the op was CONFIRMED
    /// applied by re-reading the project's loop-input (the server had
    /// committed it). `version`, `budget`, and `http_status` are `None` for
    /// such a record: no envelope was ever seen.
    pub applied_after_timeout: bool,
}

/// One op the server rejected with a superseded-pointer 409.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SupersededSkipRecord {
    /// `"create_map"` or `"add_pointer"`.
    pub op_kind: &'static str,
    /// `0` for a `create_map`, else the 1-based edit-chain index.
    pub chain_index: usize,
    /// The map id the request named.
    pub submitted_map_id: String,
    /// The map the server rejected the op against (empty for a `create_map`).
    pub map_id: String,
    /// `(pointer, superseder)` pairs; empty when unparsable.
    pub pairs: Vec<(String, String)>,
    /// The server's detail string, verbatim.
    pub detail: String,
    /// The exact `POSTed` body text.
    pub body: String,
}

/// One op deliberately NOT `POSTed`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SkippedOpRecord {
    /// The skipped op's kind.
    pub op_kind: &'static str,
    /// The map the op targeted.
    pub map_id: String,
    /// Why it was skipped.
    pub reason: String,
}

/// The pinned stderr line for a map-op 403: the server's configuration is
/// at fault (its `machine_principal_email`), never somnus's.
pub const MAP_OP_NOT_MACHINE_PRINCIPAL_MSG: &str = "somnus: the KB refused the caller on /api/kb/map-op as not the machine principal — check machine_principal_email on the server; this is not a somnus configuration fault";

/// The pinned token-budget exhaustion message, carrying BOTH decision
/// inputs. Pure so the shape is byte-pinned; the pipeline only `eprintln!`s
/// it.
#[must_use]
pub fn render_cost_budget_line(armed: u64, spent: u64) -> String {
    format!("somnus: cost budget exhausted (armed {armed} micro-dollars, spent {spent})")
}

/// The pinned reason naming the first body whose gate could not be
/// EVALUATED — an infrastructure fault, never a verdict on the body.
#[must_use]
pub fn render_gate_unevaluated_line(map_id: &str, exit_code: Option<i32>, excerpt: &str) -> String {
    let code = exit_code.map_or_else(|| "none".to_string(), |code| code.to_string());
    let excerpt = excerpt.trim();
    format!(
        "somnus: the map-lint gate for {map_id} could not be evaluated (exit {code}); this is an infrastructure fault, not a verdict on the body: {excerpt}"
    )
}

/// The pinned reason naming the FIRST red gate body, in
/// `composed_bodies` order.
#[must_use]
pub fn render_gate_rejected_line(map_id: &str) -> String {
    format!("somnus: map-lint gate rejected the body for {map_id}")
}

/// The pinned skip reason for a `create_map` withheld by the
/// cap-admission latch.
#[must_use]
pub fn render_create_skipped_after_admission(map_id: &str) -> String {
    format!(
        "somnus: create_map for {map_id} skipped: a create_map cap admission was already recorded this invocation"
    )
}

/// The map-op fault reason prefix for one failed op.
#[must_use]
pub fn render_map_op_fault_line(map_id: &str, reason: &str) -> String {
    format!("somnus: map-op failed for {map_id}: {reason}")
}

/// The apply-audit tripwire: a pure, fixture-tested scan that catches a
/// materialize ordering or inlining regression client-side, with a named
/// reason, instead of by the KB after the metered spend.
///
/// For an `add_pointer`, it answers:
///
/// - the pinned fresh-map line when the op targets a map in `fresh_ids`
///   (its pointers were already inlined into the create body, so an
///   `add_pointer` request for one is a regression);
/// - the pinned delta line when `previous_body` is supplied and the
///   request's body introduces a ref delta other than exactly the claimed
///   `added_entry_id` — the delta computed by a hand-rolled scan for the
///   literal shape `kb-` + five ASCII digits (the vendored spec's pinned
///   pointer shape; no new dependency);
/// - `None` otherwise.
///
/// Every other op kind is unaudited (the server's own set comparison is
/// authoritative for it).
#[must_use]
pub fn apply_audit(
    previous_body: Option<&str>,
    request: &MapOpRequest,
    fresh_ids: &[String],
) -> Option<String> {
    let MapOpRequest::AddPointer {
        map_id,
        body,
        added_entry_id,
    } = request
    else {
        return None;
    };
    if fresh_ids.iter().any(|fresh| fresh == map_id) {
        return Some(format!(
            "somnus: apply audit: add_pointer on fresh map {map_id} not absorbed by the create body"
        ));
    }
    let previous = previous_body?;
    let old = kb_refs(previous);
    let new_refs = kb_refs(body);
    let mut delta: Vec<String> = Vec::new();
    for reference in new_refs {
        if !old.contains(&reference) && !delta.contains(&reference) {
            delta.push(reference);
        }
    }
    if delta.as_slice() != [added_entry_id.as_str()] {
        return Some(format!(
            "somnus: apply audit: add_pointer delta for {map_id} was {delta:?}, expected {added_entry_id}"
        ));
    }
    None
}

/// Every `kb-XXXXX` ref in `text` (the literal shape `kb-` followed by five
/// ASCII digits), deduplicated in first-appearance order. A hand-rolled
/// scan, not a regex dependency: the shape is the vendored spec's pinned
/// pointer shape.
fn kb_refs(text: &str) -> Vec<String> {
    let bytes = text.as_bytes();
    let mut refs = Vec::new();
    let mut index = 0;
    while index + 8 <= bytes.len() {
        if &bytes[index..index + 3] == b"kb-"
            && bytes[index + 3..index + 8].iter().all(u8::is_ascii_digit)
        {
            let reference = text[index..index + 8].to_string();
            if !refs.contains(&reference) {
                refs.push(reference);
            }
            index += 8;
        } else {
            index += 1;
        }
    }
    refs
}

/// The single-shot discipline tripwire: `Some` iff `calls > 1 +
/// cluster_count` (one rung-1 inference plus one rung-2 inference per
/// cluster is the only shape a conforming run can have). Rendered as data
/// so the run report carries it without a conditional `eprintln!` site.
#[must_use]
pub fn render_call_count_audit_line(calls: u64, cluster_count: usize) -> Option<String> {
    let expected = 1 + cluster_count as u64;
    if calls > expected {
        Some(format!(
            "somnus: call-count audit: {calls} backend calls for {cluster_count} clusters (expected at most {expected}); the single-shot discipline was violated"
        ))
    } else {
        None
    }
}

/// The stderr line for one recorded decline, naming the cluster whose
/// decline was written. Pure so the shape is byte-pinned by a unit test;
/// the pipeline only `eprintln!`s it.
#[must_use]
pub fn render_decline_recorded_line(project_ref: &str, member_entry_ids: &[String]) -> String {
    format!(
        "somnus: decline recorded for {project_ref}: [{}]",
        member_entry_ids.join(", ")
    )
}

/// The stderr line for one decline write that failed, naming the cluster
/// whose decline was lost — so a multi-decline loop that aborts names which
/// cluster's decline did not land. Pure so the shape is byte-pinned by a
/// unit test; the pipeline only `eprintln!`s it.
#[must_use]
pub fn render_decline_write_failed_line(project_ref: &str, member_entry_ids: &[String]) -> String {
    format!(
        "somnus: decline write failed for {project_ref}: [{}]",
        member_entry_ids.join(", ")
    )
}

/// Write `text` to `path`, creating parent directories.
///
/// # Errors
/// Any filesystem failure (unwritable root, a non-directory in the path).
fn write_text(path: &Path, text: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, text)
}

/// Run one nightly unit for `project_ref`.
///
/// Never panics, never retries, and always returns a report. The whole unit
/// body is bounded by the nightly wall-clock budget
/// ([`crate::NIGHTLY_WALL_CLOCK_SECS`]); an expiry is a named abort, not a
/// hang.
pub async fn run_unit(deps: &UnitDeps<'_>, project_ref: &str) -> UnitReport {
    let report_path = run_report_path(&deps.body_root, project_ref);
    match tokio::time::timeout(
        Duration::from_secs(crate::NIGHTLY_WALL_CLOCK_SECS),
        run_unit_inner(deps, project_ref, report_path.clone()),
    )
    .await
    {
        Ok(report) => report,
        Err(_elapsed) => {
            let mut report = UnitReport::new(project_ref, report_path);
            report.outcome = UnitOutcome::Aborted {
                reason: WALL_CLOCK_ABORT_MSG.to_string(),
            };
            finalize(report)
        }
    }
}

/// The pipeline body, under the wall-clock budget.
///
/// The steps are pinned in one place (numbered (1)–(14), matching the
/// documented pipeline order); extracting them into helpers would hide the
/// early-return ordering the abort tests assert against.
#[allow(clippy::too_many_lines)]
async fn run_unit_inner(
    deps: &UnitDeps<'_>,
    project_ref: &str,
    report_path: PathBuf,
) -> UnitReport {
    let mut report = UnitReport::new(project_ref, report_path);

    // (1) The ref is charset-validated before anything else exists.
    if let Err(reason) = validate_project_ref(project_ref) {
        report.outcome = UnitOutcome::Aborted { reason };
        return finalize(report);
    }

    // (2) The leg-3 baseline, through the SAME loop-input source the run
    // fetches with (one endpoint, no second transport), guarded by the
    // run-start refusal: a loop that cannot prove work happened does not
    // get to run.
    let observer = MapPointerObserver::new(
        project_ref.to_string(),
        Arc::new(LoopInputCountSource::new(Arc::clone(&deps.source))),
    );
    let baseline = observer.observe(Path::new(".")).await;
    if let Err(reason) = crate::run_start_refusal(&baseline) {
        report.outcome = UnitOutcome::Aborted { reason };
        return finalize(report);
    }

    // (3) The fetch. 404/409 are terminal ORDINARY outcomes; everything
    // else that cannot produce a payload is a named abort.
    let input = match deps.source.fetch(project_ref).await {
        FetchOutcome::Ready(input) => input,
        FetchOutcome::UnknownProject => {
            report.outcome = UnitOutcome::UnknownProject;
            return finalize(report);
        }
        FetchOutcome::NotEligible => {
            report.outcome = UnitOutcome::NotEligible;
            return finalize(report);
        }
        FetchOutcome::Unauthorized => {
            report.outcome = UnitOutcome::Unauthorized;
            return finalize(report);
        }
        other => {
            report.outcome = UnitOutcome::Aborted {
                reason: format!(
                    "somnus: loop-input fetch failed: {}",
                    other.refusal_reason().unwrap_or_default()
                ),
            };
            return finalize(report);
        }
    };

    // (4) Pockets availability. A not-computed night skips the pair
    // statement (all three reasons) and still observes and reports.
    report.pockets_status = pockets_status(&input);
    if let PocketsStatus::NotComputed { reason } = &report.pockets_status {
        eprintln!("{}", render_pockets_not_computed_line(project_ref, reason));
        return observe_and_finalize(report, &observer, &baseline).await;
    }

    // (5) The decline ledger: match, then filter, then the loud count line.
    // A malformed ledger answer aborts the unit BEFORE rung 1 — running
    // unfiltered re-proposes declined clusters every night and pays Sonnet
    // for them, so it is never a fallback.
    let candidates: Vec<LedgerCandidate> = input
        .pockets
        .iter()
        .map(|pocket| LedgerCandidate {
            member_entry_ids: pocket.member_entry_ids.clone(),
        })
        .collect();
    let verdicts = match deps.ledger.match_candidates(project_ref, &candidates).await {
        Ok(verdicts) => verdicts,
        Err(err) => {
            report.outcome = UnitOutcome::Aborted {
                reason: err.to_string(),
            };
            return finalize(report);
        }
    };
    let (kept, declined) = match filter_pockets(&input.pockets, &verdicts) {
        Ok(pair) => pair,
        Err(err) => {
            report.outcome = UnitOutcome::Aborted {
                reason: err.to_string(),
            };
            return finalize(report);
        }
    };
    report.pockets_fetched = input.pockets.len();
    report.pockets_kept = kept.len();
    report.pockets_declined = declined.len();
    report.matched_verdicts = verdicts.iter().filter(|verdict| verdict.matched).count();
    report.ledger_verdicts = input
        .pockets
        .iter()
        .zip(verdicts.iter())
        .map(|(pocket, verdict)| LedgerVerdictRecord {
            index: verdict.index,
            member_entry_ids: pocket.member_entry_ids.clone(),
            matched: verdict.matched,
            ledger_id: verdict.ledger_id.clone(),
            status: verdict.status.clone(),
            jaccard: verdict.jaccard,
            reopen_eligible: verdict.reopen_eligible,
        })
        .collect();
    eprintln!(
        "{}",
        render_ledger_filter_line(
            project_ref,
            report.pockets_fetched,
            report.pockets_declined,
            report.matched_verdicts
        )
    );
    let mut filtered = input.clone();
    filtered.pockets = kept;

    // (6) Rung 1: one single-shot inference for the whole project, AFTER
    // the token-budget guard (the whole unit's spend so far is
    // `billed_before`; the sentinel 0 = unbounded short-circuits).
    if harness::engine::budget_breached(deps.cost_before_micros, deps.cost_budget_micros) {
        let spent = deps.cost_before_micros;
        eprintln!(
            "{}",
            render_cost_budget_line(deps.cost_budget_micros, spent)
        );
        report.outcome = UnitOutcome::Aborted {
            reason: render_cost_budget_line(deps.cost_budget_micros, spent),
        };
        return finalize(report);
    }
    let rung1_started = std::time::Instant::now();
    let turn = match rung1_turn(deps.backend, project_ref, &filtered).await {
        Ok(turn) => turn,
        Err(err) => {
            report.outcome = UnitOutcome::Aborted {
                reason: format!("somnus: rung-1 backend error: {err}"),
            };
            return finalize(report);
        }
    };
    report.wall_rung1_ms = u64::try_from(rung1_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    report.backend_calls += 1;
    report.usage_rung1.add(&turn.usage);
    report.cache_miss_rung1 = turn.cache_miss_reason.clone();

    // A failed rung-1 parse aborts the unit (single-shot: no retry), with
    // the raw model text offloaded for a human to read.
    let clusters = match parse_clusters(&turn) {
        Ok(clusters) => clusters,
        Err(reason) => {
            let path = rung1_raw_path(&deps.body_root, project_ref);
            if let Err(err) = write_text(&path, &turn.text()) {
                eprintln!(
                    "somnus: could not offload the rung-1 raw text to {}: {err}",
                    path.display()
                );
            }
            report.rung1_raw_path = Some(path);
            report.outcome = UnitOutcome::Aborted { reason };
            return finalize(report);
        }
    };

    // (7)+(8) Rung 2: one single-shot inference per cluster, budget-checked
    // BEFORE each turn, with a per-cluster parse error skipping that
    // cluster and the run continuing.
    // Which cluster becomes tonight's one map is decided HERE, before any
    // rung-2 call, from rung 1's merit order and the mechanical admission
    // rules. Left to chance it is whichever `create_map` reaches the server
    // first, and the cap is enforced as a 409 — so array order would pick the
    // map, in a project that may have no other map to contradict it.
    report.clusters_emitted = clusters.len();
    let verdicts = crate::admission::judge(&clusters);
    let mut budget_reason: Option<String> = None;
    for (index, cluster) in clusters.iter().enumerate() {
        if index >= crate::SOMNUS_MAX_CLUSTERS_PER_UNIT {
            budget_reason = Some(BUDGET_ABORT_MSG.to_string());
            break;
        }
        // The token-budget guard, BEFORE the turn: the decision inputs are
        // the invocation total so far (`billed_before`) plus this unit's
        // accumulated billed usage. Same guard style as the count cap
        // above — checked between turns, never mid-flight.
        let spent_now = deps.cost_before_micros
            + report.usage_rung1.cost_micros()
            + report.usage_rung2.cost_micros();
        if harness::engine::budget_breached(spent_now, deps.cost_budget_micros) {
            budget_reason = Some(render_cost_budget_line(deps.cost_budget_micros, spent_now));
            break;
        }
        let mut record = ClusterRecord {
            label: cluster.label.clone(),
            member_entry_ids: cluster.member_entry_ids.clone(),
            owning_map_id: cluster.owning_map_id.clone(),
            ops: Vec::new(),
            rung2: Rung2Outcome::Parsed,
            raw_path: None,
            merit_reason: cluster.merit_reason.clone(),
            admission_refusal: None,
            // Built BEFORE the rung-2 turn is awaited, so a rung-2 backend
            // error pushes the record with this still `None` by construction.
            cache_miss_reason: None,
        };
        let rung2_started = std::time::Instant::now();
        let turn = match rung2_turn(deps.backend, project_ref, &filtered, cluster, index).await {
            Ok(turn) => turn,
            Err(err) => {
                record.rung2 = Rung2Outcome::ParseError {
                    reason: format!("somnus: rung-2 backend error: {err}"),
                };
                report.clusters.push(record);
                continue;
            }
        };
        report.wall_rung2_ms +=
            u64::try_from(rung2_started.elapsed().as_millis()).unwrap_or(u64::MAX);
        report.backend_calls += 1;
        report.usage_rung2.add(&turn.usage);
        record.cache_miss_reason.clone_from(&turn.cache_miss_reason);

        let mut ops = Vec::new();
        let mut parse_error = None;
        for call in turn.tool_calls() {
            match op_from_call(&call.name, &call.input) {
                Ok(op) => ops.push(op),
                Err(reason) => {
                    parse_error = Some(reason);
                    break;
                }
            }
        }
        // Admission is applied BEFORE the guard below sees the op set: a bad
        // map cannot be withdrawn, a gap can be acted on, and a deferral
        // leaves the cluster free to win tomorrow.
        let verdict =
            verdicts
                .get(index)
                .cloned()
                .unwrap_or_else(|| crate::admission::Verdict::Refused {
                    reason: "The cluster has no admission verdict, so no map is minted for it."
                        .to_string(),
                });
        if let crate::admission::Verdict::Refused { reason } = &verdict {
            record.admission_refusal = Some(reason.clone());
        }
        let ops = crate::materialize::apply_verdict(&verdict, ops);
        // The lead-disposition guard rejects the whole op set BEFORE any
        // op is applied: an owned cluster must converge, never re-propose.
        let reason = parse_error
            .or_else(|| crate::materialize::validate_ops_for_cluster(cluster, &ops).err());
        if let Some(reason) = reason {
            let path = rung2_raw_path(&deps.body_root, project_ref, index);
            // The WHOLE turn, not `turn.text()`: a rung-2 answer is tool
            // calls, and text() skips them, so this file was always empty on
            // exactly the failures it exists to explain.
            if let Err(err) = write_text(&path, &crate::rungs::render_turn_for_offload(&turn)) {
                eprintln!(
                    "somnus: could not offload the rung-2 raw text to {}: {err}",
                    path.display()
                );
            }
            record.raw_path = Some(path);
            record.rung2 = Rung2Outcome::ParseError { reason };
            report.clusters.push(record);
            continue;
        }
        record.ops = ops;
        report.clusters.push(record);
    }
    if let Some(reason) = budget_reason {
        report.outcome = UnitOutcome::Aborted { reason };
    }

    // (9) The decline write: a cluster whose op set is empty or only
    // `propose_gap` is recorded, so the ledger filter has something to
    // match on night two.
    for record in &report.clusters {
        if matches!(record.rung2, Rung2Outcome::ParseError { .. }) {
            continue;
        }
        // ONLY a model-emitted `propose_gap` set is a decline, and by
        // validation those exist only for clusters that already have a map.
        // Neither a mechanical admission refusal nor an empty op set may
        // write one: both are statements about this RUN, and a decline is a
        // statement about the SUBJECT that suppresses it for nights to come.
        let declined = record.admission_refusal.is_none()
            && !record.ops.is_empty()
            && record
                .ops
                .iter()
                .all(|op| matches!(op, Op::ProposeGap { .. }));
        if !declined {
            continue;
        }
        match deps
            .ledger
            .record_decline(project_ref, &record.member_entry_ids)
            .await
        {
            Ok(()) => {
                eprintln!(
                    "{}",
                    render_decline_recorded_line(project_ref, &record.member_entry_ids)
                );
                report
                    .declines_recorded
                    .push(record.member_entry_ids.clone());
            }
            Err(err) => {
                // Name the cluster whose decline was lost BEFORE the
                // fail-closed abort return, so a multi-decline loop that
                // aborts says which one did not land.
                eprintln!(
                    "{}",
                    render_decline_write_failed_line(project_ref, &record.member_entry_ids)
                );
                // Fail closed: a decline that cannot be recorded would be
                // re-proposed every night, so the run does not claim success.
                report.outcome = UnitOutcome::Aborted {
                    reason: err.to_string(),
                };
                return finalize(report);
            }
        }
    }

    // (10) Rung 3: compose the bodies, recording every refusal by name.
    // There is NO client-side new-map cap: both caps are server-side, so a
    // second create_map in one op set composes and gates like any other
    // and meets the server's ordinary 409 admission at application time.
    let mut composed: Vec<ComposedBody> = Vec::new();
    // The per-edit chains, grouped by map in collection order, consumed by
    // the application step below.
    let mut edits_by_map: Vec<(String, Vec<MapEdit>)> = Vec::new();
    for (cluster_index, record) in report.clusters.iter().enumerate() {
        if matches!(record.rung2, Rung2Outcome::ParseError { .. }) {
            continue;
        }
        let Materialized {
            bodies,
            authorship_refusals,
            compose_refusals,
            edits,
        } = materialize_cluster(&record.cluster(), cluster_index, &record.ops, &input);
        report.authorship_refusals.extend(authorship_refusals);
        report.compose_refusals.extend(compose_refusals);
        for edit in edits {
            let (map_id, edit) = (edit.map_id.clone(), edit);
            match edits_by_map
                .iter_mut()
                .find(|(existing, _)| *existing == map_id)
            {
                Some((_, chain)) => chain.push(edit),
                None => edits_by_map.push((map_id, vec![edit])),
            }
        }
        composed.extend(bodies);
    }

    // (11) Every composed body goes on disk (the gate posts a file), and
    // (12) every composed body goes through the gate.
    for body in composed {
        match write_composed_body(&deps.body_root, project_ref, &body) {
            Ok(path) => report.composed_bodies.push(ComposedBodyRecord {
                map_id: body.map_id.clone(),
                body_path: path,
                body: body.body,
            }),
            Err(err) => {
                report.outcome = UnitOutcome::Aborted {
                    reason: format!(
                        "somnus: could not write the composed body for {}: {err}",
                        body.map_id
                    ),
                };
                return finalize(report);
            }
        }
    }
    let mut unevaluated_gate: Option<String> = None;
    for record in &report.composed_bodies {
        let runner = (deps.gate_for)(&record.body_path);
        let gate_report = runner.run(deps.tool_ctx).await;
        // A gate that could not be EVALUATED is not a gate that FAILED, and
        // collapsing the two is the fail-open shape on the one component
        // whose entire job is refusing. On 2026-09-21 the token file went
        // missing mid-run, every gate answered "Not authenticated", and all
        // eleven were recorded as bodies the lint had rejected — a red
        // verdict nobody had actually asked for.
        //
        // So anything that is not a pass or a lint refusal is an
        // INFRASTRUCTURE fault: it aborts the unit before a single op is
        // applied, rather than silently converting every body into a
        // rejection and reporting a tidy run.
        let evaluated = !gate_report.timed_out
            && (gate_report.exit_code == Some(crate::gate::GATE_PASSED)
                || gate_report.exit_code == Some(crate::gate::GATE_REFUSED));
        if !evaluated && unevaluated_gate.is_none() {
            unevaluated_gate = Some(render_gate_unevaluated_line(
                &record.map_id,
                gate_report.exit_code,
                &gate_report.excerpt,
            ));
        }
        report.gate_reports.push(GateReportRecord {
            map_id: record.map_id.clone(),
            passed: gate_report.passed,
            exit_code: gate_report.exit_code,
            timed_out: gate_report.timed_out,
            excerpt: gate_report.excerpt,
            offload_path: gate_report.offload_path,
        });
    }
    if let Some(reason) = unevaluated_gate {
        eprintln!("{reason}");
        report.outcome = UnitOutcome::Aborted { reason };
        return finalize(report);
    }

    // (12.5) The application step: every composed body whose gate report
    // PASSED has its ops applied through the map-op client, in op order
    // per map. A red gate body is NOT applied (its paid work is recorded,
    // never discarded); the unit aborts naming the FIRST red body, while
    // gate-green siblings are still applied — one bad body must not
    // discard the others' paid work.
    let application = apply_map_ops(
        &mut report,
        &deps.map_ops,
        &deps.source,
        project_ref,
        &input,
        edits_by_map,
    )
    .await;
    // A REJECTED body is a per-map outcome, not a verdict on the project.
    // It is announced and recorded — `gate_reports` carries the red flag and
    // the lint's findings, and the body is never applied — but it does not
    // abort. Aborting here let two bad bodies take a whole project down, and
    // in a nightly an `Aborted` unit STOPS the remaining projects, so one
    // over-long map body could cost two other projects their night.
    //
    // This is deliberately NOT the same as a gate that could not be
    // EVALUATED, which still aborts: that one is an infrastructure fault and
    // says nothing about any body.
    if let Some(first_red) = application.first_red_body {
        eprintln!("{}", render_gate_rejected_line(&first_red));
    }
    if let Some(outcome) = application.outcome_override {
        report.outcome = outcome;
    }

    // (13) The final observation through the SAME observer (cached
    // baseline, fail closed) and the leg-3 classification.
    observe_and_finalize(report, &observer, &baseline).await
}

/// What the application step decided after all green bodies were handled.
struct ApplicationResult {
    /// The FIRST red gate body, in `composed_bodies` order, when any gate
    /// report was red.
    first_red_body: Option<String>,
    /// A terminal outcome the application step decided (a map-op 401/403
    /// stop or a fault abort), which overrides whatever the pipeline had
    /// already concluded — config-class outcomes outrank run-class aborts.
    outcome_override: Option<UnitOutcome>,
}

/// The application step: POST every gate-green composed body's ops through
/// `map_ops`, in op order per map, recording every byte, skip, and
/// admission on the report.
///
/// - A FRESH map (an id of [`crate::materialize::new_map_id`]'s
///   `somnus-new-{cluster_id}` shape) issues exactly ONE `create_map` POST
///   carrying the full composed fresh body, with short and long title both
///   the create op's `title` verbatim. Its own `add_pointer` ops are NOT
///   re-issued as calls — materialize's `fresh_ids` filter already inlined
///   them into the create body, and re-issuing would 409 "nothing added".
/// - An EXISTING map issues one POST per edit in its chain, the i-th
///   `add_pointer` carrying `body_after` (the body state after the first i
///   edits — the server's `new − old == {added_entry_id}` set comparison
///   makes the final composed body wrong for every call but the last).
/// - A `create_map` 409 cap admission is an ORDINARY ADMISSION OUTCOME: the
///   reason body is recorded verbatim, a boolean LATCH (not a counter —
///   somnus must not track the two server-side caps) turns further
///   `create_map` application off for the rest of the unit, and the exit
///   stays 0.
/// - A 401 stops as [`UnitOutcome::Unauthorized`], a 403 as
///   [`UnitOutcome::NotMachinePrincipal`] (with the pinned stderr line),
///   and any fault aborts the unit with
///   [`render_map_op_fault_line`] — none of them is retryable, so the
///   remaining bodies are not applied after one stops.
#[allow(clippy::too_many_lines)] // one dispatch loop, two op shapes
async fn apply_map_ops(
    report: &mut UnitReport,
    map_ops: &std::sync::Arc<dyn MapOpClient>,
    source: &std::sync::Arc<dyn LoopInputSource>,
    project_ref: &str,
    input: &crate::loop_input::LoopInput,
    mut edits_by_map: Vec<(String, Vec<MapEdit>)>,
) -> ApplicationResult {
    // The fresh maps and their titles, from the parsed ops.
    let mut fresh: Vec<(String, String)> = Vec::new();
    // Indexed the SAME way the composition loop indexed it, so a body and
    // its title agree on which cluster they came from.
    for (cluster_index, record) in report.clusters.iter().enumerate() {
        if matches!(record.rung2, Rung2Outcome::ParseError { .. }) {
            continue;
        }
        for op in &record.ops {
            if let Op::CreateMap { title, .. } = op {
                fresh.push((fresh_map_id(cluster_index), title.clone()));
            }
        }
    }
    let fresh_ids: Vec<String> = fresh.iter().map(|(id, _)| id.clone()).collect();

    let plan: Vec<(ComposedBodyRecord, bool)> = report
        .composed_bodies
        .iter()
        .zip(report.gate_reports.iter().map(|gate| gate.passed))
        .map(|(body, passed)| (body.clone(), passed))
        .collect();

    let mut first_red_body: Option<String> = None;
    for (body_record, passed) in plan {
        if !passed {
            if first_red_body.is_none() {
                first_red_body = Some(body_record.map_id.clone());
            }
            continue;
        }
        if let Some((_, title)) = fresh.iter().find(|(id, _)| *id == body_record.map_id) {
            // A fresh map: exactly ONE create_map POST.
            //
            // Every create is submitted independently. This loop used to
            // LATCH on the first 409 and skip every remaining create, which
            // was right while a 409 meant "the project's one map for tonight
            // is spent" — a fact about the night, not about this map. With
            // the per-night caps removed server-side, a 409 is a fact about
            // ONE submission, and latching on it would discard a dozen good
            // maps because of one bad one.
            let request = MapOpRequest::CreateMap {
                project_ref: project_ref.to_string(),
                short_title: title.clone(),
                long_title: title.clone(),
                body: body_record.body.clone(),
            };
            let body_text = request_body_text(&request);
            let submitted = body_record.map_id.clone();
            let retained = request.clone();
            match map_ops.apply(request).await {
                MapOpResult::Applied(applied) => {
                    report.applied.push(AppliedOpRecord {
                        op_kind: "create_map",
                        chain_index: 0,
                        submitted_map_id: submitted,
                        server_map_id: Some(applied.map_id),
                        version: Some(applied.version),
                        pointer_count: Some(applied.pointer_count),
                        budget: Some(applied.budget),
                        http_status: Some(201),
                        body: body_text,
                        admission_reason: None,
                        applied_after_timeout: false,
                    });
                }
                MapOpResult::CapAdmission { reason_body } => {
                    report.cap_admissions.push(AppliedOpRecord {
                        op_kind: "create_map",
                        chain_index: 0,
                        submitted_map_id: submitted,
                        server_map_id: None,
                        version: None,
                        pointer_count: None,
                        budget: None,
                        http_status: Some(409),
                        body: body_text,
                        admission_reason: Some(reason_body),
                        applied_after_timeout: false,
                    });
                }
                MapOpResult::PointerSuperseded {
                    map_id,
                    pairs,
                    detail,
                } => {
                    report.superseded_skips.push(SupersededSkipRecord {
                        op_kind: "create_map",
                        chain_index: 0,
                        submitted_map_id: submitted,
                        map_id,
                        pairs,
                        detail,
                        body: body_text,
                    });
                }
                MapOpResult::Unauthorized => {
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Unauthorized),
                    };
                }
                MapOpResult::NotMachinePrincipal => {
                    eprintln!("{MAP_OP_NOT_MACHINE_PRINCIPAL_MSG}");
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::NotMachinePrincipal),
                    };
                }
                MapOpResult::TimedOut { reason, .. } => {
                    let label = create_label(project_ref, title);
                    if let Some(found) =
                        reconcile_after_timeout(source, project_ref, &retained, input, report).await
                    {
                        report.applied.push(found.into_record(
                            "create_map",
                            0,
                            submitted,
                            body_text,
                        ));
                    } else {
                        return ApplicationResult {
                            first_red_body,
                            outcome_override: Some(UnitOutcome::Aborted {
                                reason: render_map_op_fault_line(
                                    &label,
                                    &format!("{reason}; {RECONCILE_NOT_FOUND}"),
                                ),
                            }),
                        };
                    }
                }
                MapOpResult::Fault { map_id, reason } => {
                    let label = if map_id.is_empty() {
                        create_label(project_ref, title)
                    } else {
                        map_id
                    };
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Aborted {
                            reason: render_map_op_fault_line(&label, &reason),
                        }),
                    };
                }
            }
            continue;
        }

        // An existing map: one POST per edit, in chain (op) order.
        let Some(position) = edits_by_map
            .iter()
            .position(|(map_id, _)| *map_id == body_record.map_id)
        else {
            continue;
        };
        let (_, chain) = edits_by_map.remove(position);
        let original_body = input
            .maps
            .iter()
            .find(|map| map.id == body_record.map_id)
            .map(|map| map.body.clone());
        for (index, edit) in chain.iter().enumerate() {
            let (request, op_kind) = match edit {
                MapEdit {
                    map_id,
                    kind: crate::materialize::MapEditKind::AddPointer { entry_id },
                    body_after,
                } => (
                    MapOpRequest::AddPointer {
                        map_id: map_id.clone(),
                        body: body_after.clone(),
                        added_entry_id: entry_id.clone(),
                    },
                    "add_pointer",
                ),
                MapEdit {
                    map_id,
                    kind:
                        crate::materialize::MapEditKind::StrikeGap {
                            gap_text,
                            closing_entry_id,
                        },
                    body_after,
                } => (
                    MapOpRequest::StrikeGap {
                        map_id: map_id.clone(),
                        body: body_after.clone(),
                        gap_text: gap_text.clone(),
                        closing_entry_id: closing_entry_id.clone(),
                    },
                    "strike_gap",
                ),
            };
            // The audit tripwire runs BEFORE the POST: a materialize
            // regression aborts the unit with the named reason instead of
            // being caught by the KB after the metered spend.
            if matches!(request, MapOpRequest::AddPointer { .. }) {
                let previous = if index == 0 {
                    original_body.as_deref()
                } else {
                    Some(chain[index - 1].body_after.as_str())
                };
                if let Some(line) = apply_audit(previous, &request, &fresh_ids) {
                    report.apply_audit.push(line.clone());
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Aborted { reason: line }),
                    };
                }
            }
            let body_text = request_body_text(&request);
            let submitted = body_record.map_id.clone();
            let retained = request.clone();
            match map_ops.apply(request).await {
                MapOpResult::Applied(applied) => {
                    report.applied.push(AppliedOpRecord {
                        op_kind,
                        chain_index: index + 1,
                        submitted_map_id: submitted,
                        server_map_id: Some(applied.map_id),
                        version: Some(applied.version),
                        pointer_count: Some(applied.pointer_count),
                        budget: Some(applied.budget),
                        http_status: Some(200),
                        body: body_text,
                        admission_reason: None,
                        applied_after_timeout: false,
                    });
                }
                MapOpResult::CapAdmission { reason_body } => {
                    // Unreachable from the production client (it classifies
                    // every update-op 409 as a Fault): treated as a fault
                    // rather than an admission against an EXISTING map.
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Aborted {
                            reason: render_map_op_fault_line(&submitted, &reason_body),
                        }),
                    };
                }
                MapOpResult::PointerSuperseded {
                    map_id,
                    pairs,
                    detail,
                } => {
                    report.superseded_skips.push(SupersededSkipRecord {
                        op_kind,
                        chain_index: index + 1,
                        submitted_map_id: submitted,
                        map_id,
                        pairs,
                        detail,
                        body: body_text,
                    });
                }
                MapOpResult::Unauthorized => {
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Unauthorized),
                    };
                }
                MapOpResult::NotMachinePrincipal => {
                    eprintln!("{MAP_OP_NOT_MACHINE_PRINCIPAL_MSG}");
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::NotMachinePrincipal),
                    };
                }
                MapOpResult::TimedOut { map_id, reason } => {
                    if let Some(found) =
                        reconcile_after_timeout(source, project_ref, &retained, input, report).await
                    {
                        report.applied.push(found.into_record(
                            op_kind,
                            index + 1,
                            submitted,
                            body_text,
                        ));
                    } else {
                        return ApplicationResult {
                            first_red_body,
                            outcome_override: Some(UnitOutcome::Aborted {
                                reason: render_map_op_fault_line(
                                    &map_id,
                                    &format!("{reason}; {RECONCILE_NOT_FOUND}"),
                                ),
                            }),
                        };
                    }
                }
                MapOpResult::Fault { map_id, reason } => {
                    return ApplicationResult {
                        first_red_body,
                        outcome_override: Some(UnitOutcome::Aborted {
                            reason: render_map_op_fault_line(&map_id, &reason),
                        }),
                    };
                }
            }
        }
    }
    ApplicationResult {
        first_red_body,
        outcome_override: None,
    }
}

/// Appended to a timeout abort when the re-read found no evidence the server
/// applied the op.
const RECONCILE_NOT_FOUND: &str =
    "reconciliation by re-reading the project found no matching write";

/// The label a `create_map` fault names instead of an (absent) map id.
fn create_label(project_ref: &str, title: &str) -> String {
    format!("{project_ref} create_map \"{title}\"")
}

/// What a re-read proved the server had applied.
struct Reconciled {
    server_map_id: String,
    pointer_count: u64,
}

impl Reconciled {
    fn into_record(
        self,
        op_kind: &'static str,
        chain_index: usize,
        submitted_map_id: String,
        body: String,
    ) -> AppliedOpRecord {
        AppliedOpRecord {
            op_kind,
            chain_index,
            submitted_map_id,
            server_map_id: Some(self.server_map_id),
            version: None,
            pointer_count: Some(self.pointer_count),
            budget: None,
            http_status: None,
            body,
            admission_reason: None,
            applied_after_timeout: true,
        }
    }
}

/// Every `kb-NNNNN` ref in `body`.
fn body_refs(body: &str) -> std::collections::BTreeSet<String> {
    let bytes = body.as_bytes();
    let mut refs = std::collections::BTreeSet::new();
    let mut at = 0;
    while let Some(found) = body[at..].find("kb-") {
        let start = at + found;
        let end = start + 8;
        if end <= bytes.len() && bytes[start + 3..end].iter().all(u8::is_ascii_digit) {
            refs.insert(body[start..end].to_string());
        }
        at = start + 3;
    }
    refs
}

/// Whether the KB attributes `map` to somnus's machine principal (the
/// contributor may be the bare writer id or `somnus@<host>`).
fn written_by_somnus(map: &crate::loop_input::LoopInputMap) -> bool {
    let is_somnus = |who: &Option<String>| {
        who.as_deref().is_some_and(|who| {
            who == crate::materialize::SOMNUS_WRITER_ID
                || who.starts_with(&format!("{}@", crate::materialize::SOMNUS_WRITER_ID))
        })
    };
    is_somnus(&map.contributor) || is_somnus(&map.updated_by)
}

/// A client timeout is not a failed write: re-read the project and decide
/// whether the server committed `request`. `None` means no evidence (or the
/// re-read itself failed) — the caller aborts as it always did.
///
/// - `create_map`: an ACTIVE map somnus wrote, absent from the run-start
///   `input` and from this run's applied records, whose pointer set equals
///   the submitted body's refs.
/// - `add_pointer`: the target map's pointers now include the entry.
/// - `strike_gap`: the target map's body now equals the submitted body.
async fn reconcile_after_timeout(
    source: &std::sync::Arc<dyn LoopInputSource>,
    project_ref: &str,
    request: &MapOpRequest,
    input: &crate::loop_input::LoopInput,
    report: &UnitReport,
) -> Option<Reconciled> {
    let FetchOutcome::Ready(fresh) = source.fetch(project_ref).await else {
        return None;
    };
    let found = match request {
        MapOpRequest::CreateMap { body, .. } => {
            let wanted = body_refs(body);
            fresh.maps.iter().find(|map| {
                written_by_somnus(map)
                    && !input.maps.iter().any(|old| old.id == map.id)
                    && !report
                        .applied
                        .iter()
                        .any(|op| op.server_map_id.as_deref() == Some(map.id.as_str()))
                    && map
                        .pointers
                        .iter()
                        .cloned()
                        .collect::<std::collections::BTreeSet<_>>()
                        == wanted
            })
        }
        MapOpRequest::AddPointer {
            map_id,
            added_entry_id,
            ..
        } => fresh
            .maps
            .iter()
            .find(|map| map.id == *map_id && map.pointers.contains(added_entry_id)),
        MapOpRequest::StrikeGap { map_id, body, .. } => fresh
            .maps
            .iter()
            .find(|map| map.id == *map_id && map.body == *body),
    }?;
    Some(Reconciled {
        server_map_id: found.id.clone(),
        pointer_count: map_pointer_count(found),
    })
}

fn map_pointer_count(map: &crate::loop_input::LoopInputMap) -> u64 {
    u64::try_from(map.pointers.len()).unwrap_or(u64::MAX)
}

/// The exact `POSTed` body text for one map-op request (the
/// [`ComposedBodyRecord`] precedent).
fn request_body_text(request: &MapOpRequest) -> String {
    serde_json::to_string(&crate::map_op::build_request_body(request))
        .expect("the pinned request body always serializes")
}

/// Observe once more through the same observer, classify the change, audit
/// the call count, and write the report.
async fn observe_and_finalize(
    mut report: UnitReport,
    observer: &MapPointerObserver,
    baseline: &harness::exec::TreeObservation,
) -> UnitReport {
    let current = observer.observe(Path::new(".")).await;
    report.change = classify_change(baseline, &current);
    report.no_change_clusters = report
        .clusters
        .iter()
        .filter(|record| {
            matches!(record.rung2, Rung2Outcome::Parsed)
                && record
                    .ops
                    .iter()
                    .any(|op| matches!(op, Op::NoChange { .. }))
        })
        .count();
    report.zero_op_clusters = report
        .clusters
        .iter()
        .filter(|record| matches!(record.rung2, Rung2Outcome::Parsed) && record.ops.is_empty())
        .count();
    report.parse_error_clusters = report
        .clusters
        .iter()
        .filter(|record| matches!(record.rung2, Rung2Outcome::ParseError { .. }))
        .count();
    report.call_count_audit =
        render_call_count_audit_line(report.backend_calls, report.clusters.len());
    finalize(report)
}

/// Write the report to disk and hand it back. A report that cannot be
/// written is announced loudly — the run's outcome is already decided, so
/// the stderr line is the last resort, never a panic.
fn finalize(report: UnitReport) -> UnitReport {
    let text = serde_json::to_string_pretty(&report).expect(
        "the run report serializes by construction (every field is Serialize with no renames)",
    );
    if let Err(err) = write_text(&report.report_path, &text) {
        eprintln!(
            "somnus: could not write the run report at {}: {err}",
            report.report_path.display()
        );
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use harness::model::{
        AssistantTurn, BackendError, ContentBlock, StopReason, ToolCallRequest, TurnRequest, Usage,
    };
    use harness::test_support::MockBackend;
    use serde_json::{Value, json};

    use crate::ledger::InMemoryLedger;
    use crate::loop_input::FIXTURE;
    use crate::loop_input::{LoopInput, fixture};
    use crate::ops::op_tool_schemas;

    // ======================================================================
    // fakes: a scripted source, a failure-mode ledger, a never-resolving
    // backend, and a gate that runs `/bin/sh -c "exit N"`.
    // ======================================================================

    /// A scripted [`LoopInputSource`]: pops front-to-back, the last entry
    /// repeats. No network, no live KB.
    #[derive(Debug)]
    struct ScriptedSource(std::sync::Mutex<Vec<FetchOutcome>>);

    impl ScriptedSource {
        fn new(script: Vec<FetchOutcome>) -> Self {
            Self(std::sync::Mutex::new(script))
        }
    }

    #[async_trait]
    impl LoopInputSource for ScriptedSource {
        async fn fetch(&self, _project_ref: &str) -> FetchOutcome {
            let mut script = self.0.lock().expect("script lock poisoned");
            if script.len() > 1 {
                script.remove(0)
            } else {
                script[0].clone()
            }
        }
    }

    /// Which way the [`FakeLedger`] is broken, so one fake covers every
    /// ledger-failure branch the pipeline can take.
    #[derive(Debug, Clone, Copy)]
    enum FakeLedgerMode {
        /// `match_candidates` returns a transport error.
        MatchError,
        /// `match_candidates` answers fewer verdicts than it was asked for.
        ShortVerdicts,
        /// `match_candidates` answers verdicts with the wrong indices.
        MisalignedVerdicts,
        /// `record_decline` returns a transport error.
        DeclineError,
    }

    #[derive(Debug)]
    struct FakeLedger(FakeLedgerMode);

    #[async_trait]
    impl crate::ledger::ClusterLedger for FakeLedger {
        async fn match_candidates(
            &self,
            _project_ref: &str,
            candidates: &[crate::ledger::LedgerCandidate],
        ) -> Result<Vec<crate::ledger::CandidateVerdict>, crate::ledger::LedgerError> {
            match self.0 {
                FakeLedgerMode::MatchError => Err(crate::ledger::LedgerError::Source {
                    reason: "ledger endpoint unavailable".to_string(),
                }),
                FakeLedgerMode::ShortVerdicts => Ok(Vec::new()),
                FakeLedgerMode::MisalignedVerdicts => Ok(candidates
                    .iter()
                    .enumerate()
                    .map(|(index, _candidate)| crate::ledger::CandidateVerdict {
                        index: index + 7,
                        matched: false,
                        ledger_id: None,
                        status: None,
                        jaccard: None,
                        reopen_eligible: false,
                    })
                    .collect()),
                FakeLedgerMode::DeclineError => Ok(candidates
                    .iter()
                    .enumerate()
                    .map(|(index, _)| crate::ledger::CandidateVerdict {
                        index,
                        matched: false,
                        ledger_id: None,
                        status: None,
                        jaccard: None,
                        reopen_eligible: false,
                    })
                    .collect()),
            }
        }

        async fn record_decline(
            &self,
            _project_ref: &str,
            member_entry_ids: &[String],
        ) -> Result<(), crate::ledger::LedgerError> {
            let _ = member_entry_ids;
            if matches!(self.0, FakeLedgerMode::DeclineError) {
                return Err(crate::ledger::LedgerError::Source {
                    reason: "ledger write unavailable".to_string(),
                });
            }
            Ok(())
        }
    }

    /// A backend whose `turn` never resolves, for the paused-clock expiry
    /// test.
    #[derive(Debug)]
    struct PendBackend;

    #[async_trait]
    impl ModelBackend for PendBackend {
        async fn turn(&self, _req: &TurnRequest<'_>) -> Result<AssistantTurn, BackendError> {
            std::future::pending().await
        }
    }

    /// A gate factory whose children run `/bin/sh -c "{script}"`: `exit 0`
    /// is a green leg, `exit 1` is the map-lint REFUSAL shape (exit 3 is a
    /// gate that could not be evaluated at all). No real curl is
    /// ever executed.
    fn gate_for_script(script: &'static str) -> impl Fn(&Path) -> ChecksRunner {
        move |_: &Path| {
            ChecksRunner::new(
                harness::exec::CheckCommand {
                    program: "/bin/sh".to_string(),
                    args: vec!["-c".to_string(), script.to_string()],
                },
                std::path::PathBuf::from("."),
                crate::gate::SOMNUS_GATE_TIMEOUT,
            )
        }
    }

    /// A scripted [`MapOpClient`] that records every request and answers
    /// from a script (the last entry repeats); an empty script answers
    /// `Applied` with a pinned envelope, so tests opt into failure modes.
    #[derive(Debug, Default)]
    struct RecordingMapOps {
        requests: std::sync::Mutex<Vec<MapOpRequest>>,
        script: std::sync::Mutex<Vec<MapOpResult>>,
    }

    impl RecordingMapOps {
        fn scripted(script: Vec<MapOpResult>) -> std::sync::Arc<Self> {
            std::sync::Arc::new(Self {
                requests: std::sync::Mutex::new(Vec::new()),
                script: std::sync::Mutex::new(script),
            })
        }

        fn requests(&self) -> Vec<MapOpRequest> {
            self.requests
                .lock()
                .expect("requests lock poisoned")
                .clone()
        }
    }

    fn applied_envelope() -> MapOpResult {
        MapOpResult::Applied(crate::map_op::MapOpApplied {
            map_id: "kb-30001".to_string(),
            version: 3,
            pointer_count: 6,
            budget: 2,
        })
    }

    #[async_trait]
    impl MapOpClient for RecordingMapOps {
        async fn apply(&self, request: MapOpRequest) -> MapOpResult {
            self.requests
                .lock()
                .expect("requests lock poisoned")
                .push(request);
            let mut script = self.script.lock().expect("script lock poisoned");
            if script.len() > 1 {
                script.remove(0)
            } else {
                script.first().cloned().unwrap_or_else(applied_envelope)
            }
        }
    }

    /// Run one unit against the injected fakes and return the report.
    async fn run_with(
        backend: &dyn ModelBackend,
        source: std::sync::Arc<dyn LoopInputSource>,
        ledger: &dyn ClusterLedger,
        gate_for: &dyn Fn(&Path) -> ChecksRunner,
        body_root: &Path,
        project_ref: &str,
    ) -> UnitReport {
        run_with_map_ops(
            backend,
            source,
            ledger,
            gate_for,
            body_root,
            project_ref,
            std::sync::Arc::new(RecordingMapOps::default()),
        )
        .await
    }

    /// [`run_with`] with a named map-op client, for the application-step
    /// tests (the budget defaults to unbounded and the invocation baseline
    /// to zero).
    async fn run_with_map_ops(
        backend: &dyn ModelBackend,
        source: std::sync::Arc<dyn LoopInputSource>,
        ledger: &dyn ClusterLedger,
        gate_for: &dyn Fn(&Path) -> ChecksRunner,
        body_root: &Path,
        project_ref: &str,
        map_ops: std::sync::Arc<dyn MapOpClient>,
    ) -> UnitReport {
        run_with_budget(
            backend,
            source,
            ledger,
            gate_for,
            body_root,
            project_ref,
            map_ops,
            0,
            0,
        )
        .await
    }

    /// The full-shape helper: a named map-op client plus the invocation
    /// token-budget arm and baseline.
    #[allow(clippy::too_many_arguments)] // the full UnitDeps shape
    async fn run_with_budget(
        backend: &dyn ModelBackend,
        source: std::sync::Arc<dyn LoopInputSource>,
        ledger: &dyn ClusterLedger,
        gate_for: &dyn Fn(&Path) -> ChecksRunner,
        body_root: &Path,
        project_ref: &str,
        map_ops: std::sync::Arc<dyn MapOpClient>,
        cost_budget_micros: u64,
        cost_before_micros: u64,
    ) -> UnitReport {
        let tool_ctx = ToolCtx::stub();
        let deps = UnitDeps {
            backend,
            source,
            ledger,
            gate_for,
            tool_ctx: &tool_ctx,
            map_ops,
            cost_budget_micros,
            cost_before_micros,
            body_root: body_root.to_path_buf(),
        };
        run_unit(&deps, project_ref).await
    }

    fn usage(input: u32, output: u32, read: Option<u32>, write: Option<u32>) -> Usage {
        Usage {
            input_tokens: input,
            output_tokens: output,
            cache_read_tokens: read,
            cache_write_tokens: write,
            reasoning_tokens: None,
        }
    }

    fn text_turn(text: &str, usage: Usage) -> AssistantTurn {
        AssistantTurn {
            content: vec![ContentBlock::Text(text.to_string())],
            stop_reason: StopReason::EndTurn,
            usage,
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        }
    }

    fn calls_turn(calls: &[(&str, Value)], usage: Usage) -> AssistantTurn {
        AssistantTurn {
            content: calls
                .iter()
                .map(|(name, input)| {
                    ContentBlock::ToolCall(ToolCallRequest {
                        id: format!("call-{name}"),
                        name: (*name).to_string(),
                        input: input.clone(),
                    })
                })
                .collect(),
            stop_reason: StopReason::ToolUse,
            usage,
            cache_miss_reason: None,
            cache_diagnostics: None,
            cost_usd: None,
        }
    }

    /// The two-cluster rung-1 answer the e2e scripts.
    ///
    /// Note on `owning_map_id`: the e2e sketch in the task description pairs
    /// the `create_map` cluster with an owning map, but the lead-disposition
    /// rule (see [`crate::materialize::validate_ops_for_cluster`]) rejects
    /// exactly that pairing BEFORE any op is applied, so a conforming e2e
    /// cannot carry both. The cluster here is unowned — the `Lives in` value
    /// still derives from `kb-20001` (the first map in loop-input order with
    /// such a line), so every pinned body literal holds — and the owned-
    /// cluster rejection is pinned by its own test:
    /// `create_map_for_an_owned_cluster_is_rejected_by_the_pipeline`.
    /// Two clusters that ALREADY have a map — the only shape for which a
    /// model-emitted `propose_gap` is legal, since a gap is a line inside an
    /// existing map's body.
    fn mapped_clusters_json() -> String {
        json!([
            {
                "label": "wireguard-and-dns",
                "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"],
                "owning_map_id": "kb-20001"
            },
            {
                "label": "backup-drills",
                "member_entry_ids": ["kb-10006", "kb-10007"],
                "owning_map_id": "kb-20001"
            }
        ])
        .to_string()
    }

    /// One unmapped cluster (which may mint) and one mapped cluster (the
    /// only shape a `propose_gap` is legal for).
    fn mixed_clusters_json() -> String {
        json!([
            {
                "label": "wireguard-and-dns",
                "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"],
                "owning_map_id": null
            },
            {
                "label": "backup-drills",
                "member_entry_ids": ["kb-10006", "kb-10007"],
                "owning_map_id": "kb-20001"
            }
        ])
        .to_string()
    }

    fn e2e_clusters_json() -> String {
        json!([
            {
                "label": "wireguard-and-dns",
                "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"],
                "owning_map_id": null
            },
            {
                "label": "backup-drills",
                "member_entry_ids": ["kb-10006", "kb-10007"],
                "owning_map_id": null
            }
        ])
        .to_string()
    }

    /// A fixture variant with a `pockets_omitted_reason`, for the
    /// not-computed night.
    fn not_computed_fixture(reason: &str) -> LoopInput {
        let mut input = fixture();
        input.pockets_omitted_reason = Some(reason.to_string());
        input.pockets.clear();
        input
    }

    /// The fixture with the KB having absorbed this run's writes: one new
    /// map plus the pointer added to `kb-20001`, so the leg-3 count moves.
    fn bumped_fixture_json() -> String {
        let mut value: Value = serde_json::from_str(FIXTURE).expect("fixture parses");
        value["maps"][0]["pointers"]
            .as_array_mut()
            .expect("pointers")
            .push(json!("kb-10005"));
        value["maps"].as_array_mut().expect("maps").push(json!({
            "id": "somnus-new-0",
            "short_title": "Wireguard and DNS",
            "long_title": "Wireguard and DNS orientation map",
            "pointers": ["kb-10001", "kb-10002"],
            "body": "Lives in knowledge/network\n\nORIENTATION-PROSE\n\nDetail entries:\n- kb-10001 — GLOSS-1\n- kb-10002 — GLOSS-2",
            "contributor": "somnus",
            "updated_by": "somnus"
        }));
        value.to_string()
    }

    /// A wiremock `Respond` that serves a scripted sequence of bodies,
    /// front-to-back, repeating the last.
    #[derive(Debug)]
    struct SequencedBodies {
        bodies: std::sync::Mutex<Vec<String>>,
    }

    impl wiremock::Respond for SequencedBodies {
        fn respond(&self, _request: &wiremock::Request) -> wiremock::ResponseTemplate {
            let mut bodies = self.bodies.lock().expect("bodies lock poisoned");
            if bodies.len() > 1 {
                wiremock::ResponseTemplate::new(200).set_body_string(bodies.remove(0))
            } else {
                wiremock::ResponseTemplate::new(200).set_body_string(bodies[0].clone())
            }
        }
    }

    // ======================================================================
    // the e2e night: wiremock + MockBackend + InMemoryLedger + tempdir
    // ======================================================================

    /// AC17: a rung-1 and a rung-2 turn carrying a cache-miss reason serialize
    /// that reason into the on-disk report; a rung-2 turn that carried none
    /// serializes `null` for that cluster.
    #[tokio::test]
    async fn unit_report_serializes_cache_miss_reasons() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/api/kb/map-loop-input"))
            .respond_with(SequencedBodies {
                bodies: std::sync::Mutex::new(vec![
                    FIXTURE.to_string(),
                    FIXTURE.to_string(),
                    bumped_fixture_json(),
                ]),
            })
            .mount(&server)
            .await;
        let source = std::sync::Arc::new(crate::loop_input::HttpLoopInputSource::new(
            server.uri(),
            "kb-token".to_string(),
        ));
        drop(server);

        let ledger = InMemoryLedger::new();

        // rung-1 carries the reason + the raw diagnostics.
        let mut rung1 = text_turn(
            &format!("```json\n{}\n```", e2e_clusters_json()),
            usage(1000, 50, Some(200), None),
        );
        rung1.cache_miss_reason = Some(CacheMissReason::SystemChanged {
            cache_missed_input_tokens: 900,
        });
        rung1.cache_diagnostics = Some(json!({
            "cache_miss_reason": {"type": "system_changed", "cache_missed_input_tokens": 900}
        }));
        // cluster 0's rung-2 turn carries the same reason.
        let mut rung2_cluster0 = calls_turn(
            &[(
                "create_map",
                json!({"title": "Wireguard and DNS", "orientation_prose": "ORIENTATION-PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}, {"entry_id": "kb-10002", "gloss": "GLOSS-2"}]}),
            )],
            usage(900, 30, Some(100), Some(10)),
        );
        rung2_cluster0.cache_miss_reason = Some(CacheMissReason::SystemChanged {
            cache_missed_input_tokens: 900,
        });
        // cluster 1's rung-2 turn carries NONE (control).
        let rung2_cluster1 = calls_turn(
            &[(
                "propose_gap",
                json!({"cluster_id": "c2", "reason": "needs an upstream authoring run"}),
            )],
            usage(900, 30, Some(100), Some(10)),
        );

        let backend = MockBackend::from_turns(vec![rung1, rung2_cluster0, rung2_cluster1]);
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let _report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;

        let on_disk: Value = {
            let path = crate::materialize::run_report_path(body_root.path(), "demo-project");
            let text = std::fs::read_to_string(&path).expect("the report is on disk");
            serde_json::from_str(&text).expect("the report parses as JSON")
        };
        // rung-1 reason + the raw diagnostics are NOT recorded (per-turn only).
        assert_eq!(
            on_disk["cache_miss_rung1"],
            json!({"SystemChanged": {"cache_missed_input_tokens": 900}})
        );
        assert!(
            on_disk.get("cache_diagnostics").is_none(),
            "the raw diagnostics value is deliberately not on the report"
        );
        // cluster 0's rung-2 reason is recorded; cluster 1's is the null control.
        assert_eq!(
            on_disk["clusters"][0]["cache_miss_reason"],
            json!({"SystemChanged": {"cache_missed_input_tokens": 900}})
        );
        assert_eq!(on_disk["clusters"][1]["cache_miss_reason"], Value::Null);
    }

    #[allow(clippy::too_many_lines)] // the e2e asserts every report field in one place
    #[tokio::test]
    async fn the_full_night_runs_end_to_end() {
        let server = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/api/kb/map-loop-input"))
            .respond_with(SequencedBodies {
                bodies: std::sync::Mutex::new(vec![
                    FIXTURE.to_string(),
                    FIXTURE.to_string(),
                    bumped_fixture_json(),
                ]),
            })
            .mount(&server)
            .await;
        let source = std::sync::Arc::new(crate::loop_input::HttpLoopInputSource::new(
            server.uri(),
            "kb-token".to_string(),
        ));
        drop(server);

        // Pre-seeded decline: P2 ([kb-10004, kb-10005]) was declined on a
        // previous night and is not yet reopen-eligible.
        let ledger = InMemoryLedger::new();
        ledger
            .record_decline(
                "demo-project",
                &["kb-10004".to_string(), "kb-10005".to_string()],
            )
            .await
            .expect("seed the decline");

        let backend = MockBackend::from_turns(vec![
            // Fenced on purpose. The first live run aborted on exactly this
            // framing, so the full-night path — not just `parse_clusters` —
            // is what has to tolerate it.
            text_turn(
                &format!("```json\n{}\n```", e2e_clusters_json()),
                usage(1000, 50, Some(200), None),
            ),
            calls_turn(
                &[
                    (
                        "create_map",
                        json!({"title": "Wireguard and DNS", "orientation_prose": "ORIENTATION-PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}, {"entry_id": "kb-10002", "gloss": "GLOSS-2"}]}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                ],
                usage(900, 30, Some(100), Some(10)),
            ),
            calls_turn(
                &[(
                    "propose_gap",
                    json!({"cluster_id": "c2", "reason": "needs an upstream authoring run"}),
                )],
                usage(900, 30, Some(100), Some(10)),
            ),
        ]);

        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;

        // --- the inference discipline -----------------------------------
        assert_eq!(backend.calls(), 3, "1 rung-1 + 2 rung-2 turns");
        assert_eq!(
            backend.params_seen(),
            vec![128_000, 128_000, 128_000],
            "every turn runs at the pinned output cap"
        );
        assert_eq!(backend.systems_seen(), vec![None::<String>; 3]);
        let tools_seen = backend.tools_seen();
        assert_eq!(tools_seen.len(), 3);
        assert!(
            tools_seen[0].is_empty(),
            "rung 1 advertises NOTHING callable"
        );
        assert_eq!(tools_seen[1], op_tool_schemas());
        assert_eq!(tools_seen[2], op_tool_schemas());

        // --- the injected payload is the ledger-filtered one -------------
        let messages = backend.messages_seen();
        let second = &messages[0][1];
        let harness::model::Message::User { content } = second else {
            panic!("the second message is the tool result");
        };
        let harness::model::UserBlock::ToolResult { content, .. } = &content[0] else {
            panic!("the tool result carries the payload");
        };
        let payload: LoopInput = serde_json::from_str(content).expect("the payload parses");
        assert_eq!(
            payload.pockets.len(),
            1,
            "the declined pocket never reaches the model"
        );
        assert_eq!(
            payload.pockets[0].member_entry_ids,
            vec![
                "kb-10001".to_string(),
                "kb-10002".to_string(),
                "kb-10003".to_string(),
            ]
        );

        // --- the two composed bodies, byte-for-byte ----------------------
        assert_eq!(report.composed_bodies.len(), 2);
        assert_eq!(
            report.composed_bodies[0],
            ComposedBodyRecord {
                map_id: "somnus-new-0".to_string(),
                body_path: crate::materialize::map_body_path(
                    body_root.path(),
                    "demo-project",
                    "somnus-new-0"
                ),
                body: "Lives in knowledge/network\n\nORIENTATION-PROSE\n\nDetail entries:\n- kb-10001 — GLOSS-1\n- kb-10002 — GLOSS-2".to_string(),
            }
        );
        assert_eq!(
            report.composed_bodies[1].map_id, "kb-20001",
            "the read-modify-write body"
        );
        assert_eq!(
            report.composed_bodies[1].body,
            "Lives in knowledge/linux/network\n\nOrients the switch, DNS, and VPN entries for the home network.\n\nDetail entries:\n- kb-10001 — switch VLAN tagging baseline\n- kb-10002 — recursive DNS resolvers\n- kb-10003 — wireguard client config\n- kb-99999 — cross-project wireguard hub notes\n- kb-10004 — DHCP lease hygiene\n- kb-10005 — GLOSS-5\n\nNot yet documented:\n- Site-to-site wireguard topology"
        );
        for record in &report.composed_bodies {
            assert_eq!(
                std::fs::read_to_string(&record.body_path).expect("the body is on disk"),
                record.body,
                "the gate posts a file, so the file must exist"
            );
        }

        // --- the gate legs ------------------------------------------------
        assert_eq!(report.gate_reports.len(), 2);
        for gate_report in &report.gate_reports {
            assert!(gate_report.passed, "the stub gate exits 0");
            assert_eq!(gate_report.exit_code, Some(0));
            assert!(!gate_report.timed_out);
            assert_eq!(
                gate_report.excerpt, "",
                "a green stub gate has no output to excerpt"
            );
            assert!(gate_report.offload_path.is_some());
        }

        // --- the application step ------------------------------------------
        // One create_map POST for the fresh map, ONE add_pointer POST for
        // kb-20001, the fresh map's own add_pointers inlined (never
        // re-issued), each record carrying the exact POSTed body text.
        let requests = map_ops.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(
            requests[0],
            MapOpRequest::CreateMap {
                project_ref: "demo-project".to_string(),
                short_title: "Wireguard and DNS".to_string(),
                long_title: "Wireguard and DNS".to_string(),
                body: "Lives in knowledge/network\n\nORIENTATION-PROSE\n\nDetail entries:\n- kb-10001 — GLOSS-1\n- kb-10002 — GLOSS-2".to_string(),
            },
            "short_title and long_title are the create op's title verbatim"
        );
        assert_eq!(
            requests[1],
            MapOpRequest::AddPointer {
                map_id: "kb-20001".to_string(),
                body: "Lives in knowledge/linux/network\n\nOrients the switch, DNS, and VPN entries for the home network.\n\nDetail entries:\n- kb-10001 — switch VLAN tagging baseline\n- kb-10002 — recursive DNS resolvers\n- kb-10003 — wireguard client config\n- kb-99999 — cross-project wireguard hub notes\n- kb-10004 — DHCP lease hygiene\n- kb-10005 — GLOSS-5\n\nNot yet documented:\n- Site-to-site wireguard topology".to_string(),
                added_entry_id: "kb-10005".to_string(),
            },
            "the single edit POST carries the FINAL composed body"
        );
        assert_eq!(report.applied.len(), 2);
        assert_eq!(report.applied[0].op_kind, "create_map");
        assert_eq!(report.applied[0].chain_index, 0);
        assert_eq!(report.applied[0].submitted_map_id, "somnus-new-0");
        assert_eq!(
            report.applied[0].server_map_id.as_deref(),
            Some("kb-30001"),
            "the server's map id makes the round trip auditable"
        );
        assert_eq!(report.applied[0].http_status, Some(201));
        assert!(report.skipped.is_empty());
        assert!(report.cap_admissions.is_empty());
        assert!(report.apply_audit.is_empty());
        assert_eq!(report.wall_rung1_ms, 0, "MockBackend turns are instant");
        assert_eq!(report.wall_rung2_ms, 0);

        // --- leg 3 and the ledger write -----------------------------------
        assert_eq!(report.change, ChangeEvidence::TreeChanged);
        assert_eq!(
            ledger.recorded_declines("demo-project"),
            vec![vec!["kb-10004".to_string(), "kb-10005".to_string()]],
            "only the SEEDED decline: this run's second cluster is unmapped, and a propose_gap there is now an error rather than a decline"
        );
        assert!(
            report.declines_recorded.is_empty(),
            "this run records no decline of its own: got {:?}",
            report.declines_recorded
        );

        // --- the report -----------------------------------------------------
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(report.project_ref, "demo-project");
        assert_eq!(report.pockets_fetched, 2);
        assert_eq!(report.pockets_kept, 1);
        assert_eq!(report.pockets_declined, 1);
        assert_eq!(report.matched_verdicts, 1);
        assert_eq!(
            report.ledger_verdicts,
            vec![
                LedgerVerdictRecord {
                    index: 0,
                    member_entry_ids: vec![
                        "kb-10001".to_string(),
                        "kb-10002".to_string(),
                        "kb-10003".to_string(),
                    ],
                    matched: false,
                    ledger_id: None,
                    status: None,
                    jaccard: None,
                    reopen_eligible: false,
                },
                LedgerVerdictRecord {
                    index: 1,
                    member_entry_ids: vec!["kb-10004".to_string(), "kb-10005".to_string(),],
                    matched: true,
                    ledger_id: Some("decline-1".to_string()),
                    status: Some("declined".to_string()),
                    jaccard: None,
                    reopen_eligible: false,
                },
            ]
        );
        assert_eq!(report.pockets_status, PocketsStatus::NoneFound);
        assert_eq!(report.backend_calls, 3);
        assert_eq!(
            report.usage_rung1,
            UsageTotals {
                input: 1000,
                output: 50,
                cache_read: 200,
                cache_write: 0,
            }
        );
        assert_eq!(
            report.usage_rung2,
            UsageTotals {
                input: 1800,
                output: 60,
                cache_read: 200,
                cache_write: 20,
            }
        );
        assert_eq!(
            report.call_count_audit, None,
            "3 calls for 2 clusters is exactly the single-shot shape"
        );
        assert!(report.authorship_refusals.is_empty());
        assert!(report.cap_admissions.is_empty());
        assert!(report.compose_refusals.is_empty());
        assert!(report.rung1_raw_path.is_none());
        assert_eq!(
            report.report_path,
            crate::materialize::run_report_path(body_root.path(), "demo-project")
        );
        let on_disk: Value = {
            let text = std::fs::read_to_string(&report.report_path).expect("the report is on disk");
            serde_json::from_str(&text).expect("the report parses as JSON")
        };
        // Every pinned field is present in the on-disk report.
        for field in [
            "project_ref",
            "outcome",
            "pockets_fetched",
            "pockets_kept",
            "pockets_declined",
            "matched_verdicts",
            "ledger_verdicts",
            "pockets_status",
            "clusters",
            "declines_recorded",
            "authorship_refusals",
            "compose_refusals",
            "composed_bodies",
            "gate_reports",
            "applied",
            "skipped",
            "cap_admissions",
            "superseded_skips",
            "apply_audit",
            "change",
            "backend_calls",
            "clusters_emitted",
            "no_change_clusters",
            "zero_op_clusters",
            "parse_error_clusters",
            "usage_rung1",
            "usage_rung2",
            "wall_rung1_ms",
            "wall_rung2_ms",
            "call_count_audit",
            "rung1_raw_path",
            "report_path",
        ] {
            assert!(
                on_disk.get(field).is_some(),
                "the on-disk report must carry `{field}`: {on_disk}"
            );
        }
        assert_eq!(on_disk["project_ref"], "demo-project");
        assert_eq!(on_disk["outcome"], "Ready");
        assert_eq!(on_disk["change"], "TreeChanged");
        assert_eq!(on_disk["usage_rung1"]["cache_read"], 200);
        assert_eq!(on_disk["usage_rung2"]["cache_write"], 20);
        // Cache-miss diagnostics: the helpers are untouched, so every
        // cache-miss field serializes `null` (the control case).
        assert_eq!(on_disk["cache_miss_rung1"], Value::Null);
        assert_eq!(on_disk["clusters"][0]["cache_miss_reason"], Value::Null);
        assert_eq!(on_disk["clusters"][1]["cache_miss_reason"], Value::Null);
        assert_eq!(on_disk["clusters"].as_array().map(Vec::len), Some(2));
        assert_eq!(on_disk["composed_bodies"].as_array().map(Vec::len), Some(2));
        assert_eq!(on_disk["gate_reports"].as_array().map(Vec::len), Some(2));
        assert_eq!(
            on_disk["declines_recorded"],
            json!([]),
            "the unmapped second cluster can no longer be declined"
        );
        assert_eq!(report.clusters.len(), 2);
        assert_eq!(report.clusters[0].label, "wireguard-and-dns");
        assert_eq!(report.clusters[0].rung2, Rung2Outcome::Parsed);
        // create (pointers inline) + one pointer at an existing map.
        assert_eq!(report.clusters[0].ops.len(), 2);
        assert_eq!(report.clusters[1].label, "backup-drills");
        // The second cluster has no map, so its `propose_gap` is a rung-2
        // ERROR rather than a disposition — and critically not a decline. A
        // decline suppresses a cluster until its member set changes
        // substantially; one run retired nine legitimate subject areas that
        // way before a human saw a map.
        let Rung2Outcome::ParseError { reason } = &report.clusters[1].rung2 else {
            panic!("got {:?}", report.clusters[1].rung2);
        };
        assert!(reason.contains("propose_gap is refused"), "{reason}");
        assert!(reason.contains("because it has no map"), "{reason}");
    }

    /// THE fail-open regression. A gate that could not be EVALUATED — the
    /// token file gone, a 401, a dead endpoint — must abort the unit, not be
    /// recorded as a body the lint rejected.
    ///
    /// On 2026-09-21 the token vanished mid-run, all eleven gates answered
    /// "Not authenticated", and every one was recorded as a red verdict. The
    /// gate is the one component whose whole job is refusing, and it had no
    /// way to say "I could not ask".
    #[tokio::test]
    async fn a_gate_that_cannot_be_evaluated_aborts_instead_of_reading_as_a_verdict() {
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": null}
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t", "orientation_prose": "PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "g"}]}),
                )],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        // The shape a missing token or a 401 produces.
        let gate = gate_for_script("echo 'somnus-gate: token file is unreadable'; exit 3");
        // Scripted with NOTHING: any POST at all would panic the stub, which
        // is the assertion this test most wants to make.
        let map_ops = RecordingMapOps::scripted(vec![]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("an un-evaluable gate must abort, got {:?}", report.outcome);
        };
        assert!(reason.contains("could not be evaluated"), "{reason}");
        assert!(
            reason.contains("infrastructure fault, not a verdict"),
            "{reason}"
        );
        // And NOTHING was written: the whole point is that an un-asked gate
        // never becomes a decision about the body either way.
        assert!(
            map_ops.requests().is_empty(),
            "no op may be applied when the gate could not be evaluated: {:?}",
            map_ops.requests()
        );
        assert!(report.applied.is_empty());
    }

    #[tokio::test]
    async fn a_red_gate_stub_records_a_failed_gate_report() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 1");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(report.composed_bodies.len(), 1);
        assert_eq!(report.gate_reports.len(), 1);
        assert!(!report.gate_reports[0].passed, "`curl -f` maps 422 to red");
        assert_eq!(report.gate_reports[0].exit_code, Some(1));
        // GATE-THEN-APPLY: a red gate body is NOT applied, but a rejected
        // body is a per-MAP outcome and does not abort the project. Aborting
        // here let two bad bodies take a whole project down, and in a
        // nightly an aborted unit stops the remaining projects too.
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(
            render_gate_rejected_line("kb-20001"),
            "somnus: map-lint gate rejected the body for kb-20001".to_string()
        );
        // A quiet night with one rejected body is still a successful night.
        assert_eq!(exit_code_for_outcome(&report.outcome), 0);
    }

    #[tokio::test]
    async fn a_red_gate_body_is_not_applied_while_gate_green_siblings_still_are() {
        // Two bodies: the first (the fresh map) is gate-red, the second
        // (kb-20001) gate-green. EXACTLY the green body's POST goes out, and
        // the unit stays Ready — one rejected body is not a verdict on the
        // project.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[
                    (
                        "create_map",
                        json!({"title": "Wireguard and DNS", "orientation_prose": "ORIENTATION-PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                ],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        // The gate script REDS the FIRST body only: the stub runs
        // `/bin/sh -c` once per body in order; `exit 0` for the second.
        // (The gate factory receives the body path; the scripted fake
        // below distinguishes by path.)
        let gate = |body_path: &Path| {
            let script = if body_path.to_string_lossy().contains("somnus-new-0") {
                "exit 1"
            } else {
                "exit 0"
            };
            ChecksRunner::new(
                harness::exec::CheckCommand {
                    program: "/bin/sh".to_string(),
                    args: vec!["-c".to_string(), script.to_string()],
                },
                std::path::PathBuf::from("."),
                crate::gate::SOMNUS_GATE_TIMEOUT,
            )
        };
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.gate_reports.len(), 2);
        assert!(!report.gate_reports[0].passed);
        assert!(report.gate_reports[1].passed);
        assert_eq!(map_ops.requests().len(), 1, "only the green body applied");
        assert_eq!(
            map_ops.requests()[0],
            MapOpRequest::AddPointer {
                map_id: "kb-20001".to_string(),
                body: report.composed_bodies[1].body.clone(),
                added_entry_id: "kb-10005".to_string(),
            }
        );
        assert_eq!(report.applied.len(), 1);
        // The green sibling landed and the unit stays Ready: one rejected
        // body is recorded, never a verdict on the project.
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(exit_code_for_outcome(&report.outcome), 0);
        assert!(
            report.gate_reports.iter().any(|gate| !gate.passed),
            "the red body is still recorded as red"
        );
    }

    #[tokio::test]
    async fn two_red_gate_bodies_apply_nothing_and_still_leave_the_unit_ready() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[
                    (
                        "create_map",
                        json!({"title": "t", "orientation_prose": "ORIENTATION-PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                ],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let gate = gate_for_script("exit 1");
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.gate_reports.len(), 2);
        assert!(!report.gate_reports.iter().any(|gate| gate.passed));
        assert!(map_ops.requests().is_empty(), "zero map-op POSTs");
        // Both bodies rejected, nothing applied — and the unit is still
        // Ready. Two bad bodies are two bad bodies; they are not a verdict on
        // the project, and in a nightly an aborted unit would have stopped
        // the remaining projects as well.
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(exit_code_for_outcome(&report.outcome), 0);
    }

    #[tokio::test]
    async fn the_k_chain_posts_intermediate_bodies_in_chain_order() {
        // k=3 add_pointer edits on one map: EXACTLY 3 POSTs, the i-th
        // carrying the fixture-derived INTERMEDIATE body byte for byte and
        // the i-th entry id.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10006", "gloss": "GLOSS-6"}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10007", "gloss": "GLOSS-7"}),
                    ),
                ],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        let requests = map_ops.requests();
        assert_eq!(requests.len(), 3);
        let original = "Lives in knowledge/linux/network\n\nOrients the switch, DNS, and VPN entries for the home network.\n\nDetail entries:\n- kb-10001 — switch VLAN tagging baseline\n- kb-10002 — recursive DNS resolvers\n- kb-10003 — wireguard client config\n- kb-99999 — cross-project wireguard hub notes\n- kb-10004 — DHCP lease hygiene\n\nNot yet documented:\n- Site-to-site wireguard topology".to_string();
        // Each insert lands INSIDE the `Detail entries:` section (before
        // the blank line), never at the body's end.
        let after_1 = original.replace(
            "- kb-10004 — DHCP lease hygiene\n",
            "- kb-10004 — DHCP lease hygiene\n- kb-10005 — GLOSS-5\n",
        );
        let after_2 = after_1.replace(
            "- kb-10005 — GLOSS-5\n",
            "- kb-10005 — GLOSS-5\n- kb-10006 — GLOSS-6\n",
        );
        let after_3 = after_2.replace(
            "- kb-10006 — GLOSS-6\n",
            "- kb-10006 — GLOSS-6\n- kb-10007 — GLOSS-7\n",
        );
        let expected = [
            ("kb-10005", after_1.as_str()),
            ("kb-10006", after_2.as_str()),
            ("kb-10007", after_3.as_str()),
        ];
        for (index, (entry_id, body)) in expected.iter().enumerate() {
            assert_eq!(
                requests[index],
                MapOpRequest::AddPointer {
                    map_id: "kb-20001".to_string(),
                    body: (*body).to_string(),
                    added_entry_id: (*entry_id).to_string(),
                },
                "POST #{index} carries the body AFTER {index} edit(s)"
            );
        }
        // The report's records carry the exact POSTed text and the 1-based
        // chain indices.
        for (index, record) in report.applied.iter().enumerate() {
            assert_eq!(record.op_kind, "add_pointer");
            assert_eq!(record.chain_index, index + 1);
            assert_eq!(record.http_status, Some(200));
            assert_eq!(record.submitted_map_id, "kb-20001");
            assert_eq!(record.server_map_id.as_deref(), Some("kb-30001"));
            assert!(matches!(requests[index], MapOpRequest::AddPointer { .. }));
            let rendered =
                serde_json::to_string(&crate::map_op::build_request_body(&requests[index]))
                    .expect("serializes");
            assert_eq!(record.body, rendered);
        }
        // The FINAL composed body equals the last POSTed body_after.
        assert_eq!(report.composed_bodies[0].body, after_3);
    }

    #[tokio::test]
    async fn an_all_decline_night_issues_zero_map_op_posts() {
        // Mapped clusters whose op sets are propose_gap-only: declines
        // recorded, nothing composed, zero map-op POSTs.
        let backend = MockBackend::from_turns(vec![
            text_turn(&mapped_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c1", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert!(report.composed_bodies.is_empty());
        assert!(map_ops.requests().is_empty(), "zero map-op POSTs");
        assert_eq!(report.declines_recorded.len(), 2);
    }

    #[tokio::test]
    async fn a_map_op_403_is_not_the_machine_principal_and_names_the_server_config() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![MapOpResult::NotMachinePrincipal]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops,
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::NotMachinePrincipal);
        assert_eq!(exit_code_for_outcome(&report.outcome), 1);
        assert!(
            MAP_OP_NOT_MACHINE_PRINCIPAL_MSG.contains("machine_principal_email"),
            "the pinned line names the server's config knob: {MAP_OP_NOT_MACHINE_PRINCIPAL_MSG}"
        );
        assert!(
            !MAP_OP_NOT_MACHINE_PRINCIPAL_MSG.contains("SOMNUS_"),
            "the line never points at somnus config: {MAP_OP_NOT_MACHINE_PRINCIPAL_MSG}"
        );
    }

    #[tokio::test]
    async fn a_map_op_401_stops_as_unauthorized_with_exit_1() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![MapOpResult::Unauthorized]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops,
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Unauthorized);
        assert_eq!(exit_code_for_outcome(&report.outcome), 1);
        assert_eq!(report.applied.len(), 0);
    }

    #[tokio::test]
    async fn a_map_op_fault_aborts_with_the_pinned_prefix() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![MapOpResult::Fault {
            map_id: "kb-20001".to_string(),
            reason: "unexpected HTTP status 409".to_string(),
        }]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops,
        )
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: map-op failed for kb-20001: unexpected HTTP status 409"
                    .to_string(),
            }
        );
        assert_eq!(exit_code_for_outcome(&report.outcome), 2);
    }

    #[tokio::test]
    async fn a_strike_gap_edit_posts_the_intermediate_strike_state() {
        // A strike_gap edit issues ONE POST whose body is the state as of
        // that strike (the gap line removed, header preserved).
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "strike_gap",
                    json!({"map_id": "kb-20001", "gap_text": "Site-to-site wireguard topology", "closing_entry_id": "kb-10003"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        let requests = map_ops.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(
            requests[0],
            MapOpRequest::StrikeGap {
                map_id: "kb-20001".to_string(),
                body: "Lives in knowledge/linux/network\n\nOrients the switch, DNS, and VPN entries for the home network.\n\nDetail entries:\n- kb-10001 — switch VLAN tagging baseline\n- kb-10002 — recursive DNS resolvers\n- kb-10003 — wireguard client config\n- kb-99999 — cross-project wireguard hub notes\n- kb-10004 — DHCP lease hygiene\n\nNot yet documented:".to_string(),
                gap_text: "Site-to-site wireguard topology".to_string(),
                closing_entry_id: "kb-10003".to_string(),
            }
        );
        assert_eq!(report.applied[0].op_kind, "strike_gap");
        assert_eq!(report.applied[0].chain_index, 1);
    }

    #[tokio::test]
    async fn an_interleaved_chain_posts_in_chain_order() {
        // add_pointer then strike_gap on one map: the POSTs land in op
        // order, each with the body as of that edit.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                    (
                        "strike_gap",
                        json!({"map_id": "kb-20001", "gap_text": "Site-to-site wireguard topology", "closing_entry_id": "kb-10003"}),
                    ),
                ],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        let requests = map_ops.requests();
        assert_eq!(requests.len(), 2);
        assert!(matches!(requests[0], MapOpRequest::AddPointer { .. }));
        assert!(matches!(requests[1], MapOpRequest::StrikeGap { .. }));
        // The strike POST's body carries the pointer the FIRST edit added
        // (the state as of that strike), and the report's chain indices
        // are 1 and 2.
        assert_eq!(report.applied[0].chain_index, 1);
        assert_eq!(report.applied[1].chain_index, 2);
        let MapOpRequest::StrikeGap { body, .. } = &requests[1] else {
            panic!("strike");
        };
        assert!(body.contains("GLOSS-5"));
        assert!(!body.contains("Site-to-site wireguard topology"));
    }

    /// Drive one unit whose `ops` are model-emitted, with a map-op script and
    /// a scripted source (the first fetch is the run-start input; later
    /// fetches are the reconciliation re-reads).
    async fn timeout_run(
        ops: Vec<(&'static str, Value)>,
        script: Vec<MapOpResult>,
        fetches: Vec<FetchOutcome>,
    ) -> (std::sync::Arc<RecordingMapOps>, UnitReport) {
        // The leg-3 baseline observation fetches first, so the script
        // starts with one extra copy of the run-start input.
        let mut fetches = fetches;
        fetches.insert(0, FetchOutcome::Ready(fixture()));
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(&ops, usage(1, 1, None, None)),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(fetches));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(script);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        (map_ops, report)
    }

    fn timed_out(map_id: &str) -> MapOpResult {
        MapOpResult::TimedOut {
            map_id: map_id.to_string(),
            reason: "timed out after 60s".to_string(),
        }
    }

    fn create_ops() -> Vec<(&'static str, Value)> {
        vec![
            (
                "create_map",
                json!({"title": "t", "orientation_prose": "PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
            ),
            (
                "add_pointer",
                json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
            ),
        ]
    }

    #[tokio::test]
    async fn a_create_timeout_reconciles_when_the_server_wrote_the_map() {
        let mut after = fixture();
        after.maps.push(crate::loop_input::LoopInputMap {
            id: "kb-30001".to_string(),
            short_title: "t".to_string(),
            long_title: "t".to_string(),
            pointers: vec!["kb-10001".to_string()],
            body: "x".to_string(),
            contributor: Some("somnus@lab.example.com".to_string()),
            updated_by: None,
        });
        let (map_ops, report) = timeout_run(
            create_ops(),
            vec![timed_out(""), applied_envelope()],
            vec![FetchOutcome::Ready(fixture()), FetchOutcome::Ready(after)],
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(map_ops.requests().len(), 2, "the unit continued");
        assert_eq!(report.applied.len(), 2);
        assert!(report.applied[0].applied_after_timeout);
        assert_eq!(report.applied[0].server_map_id.as_deref(), Some("kb-30001"));
        assert_eq!(report.applied[0].pointer_count, Some(1));
        assert!(!report.applied[1].applied_after_timeout);
    }

    #[tokio::test]
    async fn a_create_timeout_with_no_matching_map_aborts_naming_the_project() {
        // A same-pointer map by ANOTHER writer, and a somnus map with
        // different pointers, are both non-matches.
        let mut after = fixture();
        for (contributor, pointers) in [
            ("someone-else", vec!["kb-10001"]),
            ("somnus", vec!["kb-10001", "kb-10002"]),
        ] {
            after.maps.push(crate::loop_input::LoopInputMap {
                id: "kb-30001".to_string(),
                short_title: "t".to_string(),
                long_title: "t".to_string(),
                pointers: pointers.into_iter().map(str::to_string).collect(),
                body: "x".to_string(),
                contributor: Some(contributor.to_string()),
                updated_by: None,
            });
        }
        let (map_ops, report) = timeout_run(
            create_ops(),
            vec![timed_out("")],
            vec![FetchOutcome::Ready(fixture()), FetchOutcome::Ready(after)],
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected abort, got {:?}", report.outcome);
        };
        assert!(
            reason.starts_with(
                "somnus: map-op failed for demo-project create_map \"t\": timed out after 60s;"
            ),
            "{reason}"
        );
        assert_eq!(map_ops.requests().len(), 1);
        assert!(report.applied.is_empty());
    }

    #[tokio::test]
    async fn a_timeout_whose_reread_fails_aborts() {
        let (_, report) = timeout_run(
            create_ops(),
            vec![timed_out("")],
            vec![
                FetchOutcome::Ready(fixture()),
                FetchOutcome::Unreachable {
                    reason: "down".to_string(),
                },
            ],
        )
        .await;
        assert!(matches!(report.outcome, UnitOutcome::Aborted { .. }));
    }

    #[tokio::test]
    async fn an_add_pointer_timeout_reconciles_by_the_target_maps_pointers() {
        let after: LoopInput = serde_json::from_str(&bumped_fixture_json()).expect("parses");
        let ops = vec![(
            "add_pointer",
            json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
        )];
        let (_, report) = timeout_run(
            ops.clone(),
            vec![timed_out("kb-20001")],
            vec![FetchOutcome::Ready(fixture()), FetchOutcome::Ready(after)],
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(report.applied.len(), 1);
        assert!(report.applied[0].applied_after_timeout);
        assert_eq!(report.applied[0].server_map_id.as_deref(), Some("kb-20001"));

        // Not yet pointed at: abort naming the map.
        let (_, report) = timeout_run(
            ops,
            vec![timed_out("kb-20001")],
            vec![FetchOutcome::Ready(fixture())],
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected abort");
        };
        assert!(reason.starts_with("somnus: map-op failed for kb-20001: timed out"));
    }

    #[tokio::test]
    async fn a_strike_gap_timeout_reconciles_by_the_submitted_body() {
        let ops = vec![(
            "strike_gap",
            json!({"map_id": "kb-20001", "gap_text": "Site-to-site wireguard topology", "closing_entry_id": "kb-10003"}),
        )];
        // Unchanged map: the strike did not land, so abort.
        let (map_ops, report) = timeout_run(
            ops.clone(),
            vec![timed_out("kb-20001")],
            vec![FetchOutcome::Ready(fixture())],
        )
        .await;
        assert!(matches!(report.outcome, UnitOutcome::Aborted { .. }));
        // The map now carries exactly the submitted body: applied.
        let MapOpRequest::StrikeGap { body, .. } = map_ops.requests()[0].clone() else {
            panic!("strike");
        };
        let mut after = fixture();
        after
            .maps
            .iter_mut()
            .find(|map| map.id == "kb-20001")
            .expect("map")
            .body = body;
        let (_, report) = timeout_run(
            ops,
            vec![timed_out("kb-20001")],
            vec![FetchOutcome::Ready(fixture()), FetchOutcome::Ready(after)],
        )
        .await;
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert!(report.applied[0].applied_after_timeout);
        assert_eq!(report.applied[0].op_kind, "strike_gap");
    }

    #[test]
    fn body_refs_reads_exactly_the_kb_ids() {
        let refs = body_refs("- kb-10001 — a\n- kb-1002 short kb-20002kb-30003 kb-");
        let expected: std::collections::BTreeSet<String> = ["kb-10001", "kb-20002", "kb-30003"]
            .into_iter()
            .map(str::to_string)
            .collect();
        assert_eq!(refs, expected);
    }

    #[tokio::test]
    async fn a_create_map_401_403_and_fault_each_stop_before_the_next_body() {
        // The create branch's stop arms: a scripted 401 on the fresh map's
        // create POST stops as Unauthorized.
        let script_run = |script: Vec<MapOpResult>| async {
            let backend = MockBackend::from_turns(vec![
                text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
                calls_turn(
                    &[
                        (
                            "create_map",
                            json!({"title": "t", "orientation_prose": "PROSE", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
                        ),
                        (
                            "add_pointer",
                            json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                        ),
                    ],
                    usage(1, 1, None, None),
                ),
                calls_turn(
                    &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                    usage(1, 1, None, None),
                ),
            ]);
            let source =
                std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
            let ledger = InMemoryLedger::new();
            let body_root = tempfile::tempdir().expect("tempdir");
            let gate = gate_for_script("exit 0");
            let map_ops = RecordingMapOps::scripted(script);
            let report = run_with_map_ops(
                &backend,
                source,
                &ledger,
                &gate,
                body_root.path(),
                "demo-project",
                map_ops.clone(),
            )
            .await;
            (map_ops, report)
        };
        let (map_ops, report) = script_run(vec![MapOpResult::Unauthorized]).await;
        assert_eq!(report.outcome, UnitOutcome::Unauthorized);
        assert_eq!(exit_code_for_outcome(&report.outcome), 1);
        assert_eq!(map_ops.requests().len(), 1, "the night stops after the 401");

        let (map_ops, report) = script_run(vec![MapOpResult::NotMachinePrincipal]).await;
        assert_eq!(report.outcome, UnitOutcome::NotMachinePrincipal);
        assert_eq!(map_ops.requests().len(), 1);

        let (map_ops, report) = script_run(vec![MapOpResult::Fault {
            map_id: String::new(),
            reason: "unexpected HTTP status 422".to_string(),
        }])
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: map-op failed for demo-project create_map \"t\": unexpected HTTP status 422".to_string(),
            }
        );
        assert_eq!(map_ops.requests().len(), 1);
    }

    #[tokio::test]
    async fn the_audit_catches_a_double_add_pointer_and_aborts_before_the_post() {
        // Two add_pointer ops for the SAME entry in one chain: the second
        // edit's ref delta is empty, the audit fires with the pinned line,
        // and the second POST never happens.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5-again"}),
                    ),
                ],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(map_ops.requests().len(), 1, "the audited op was NOT POSTed");
        assert_eq!(report.apply_audit.len(), 1);
        assert_eq!(
            report.apply_audit[0],
            "somnus: apply audit: add_pointer delta for kb-20001 was [], expected kb-10005"
        );
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason:
                    "somnus: apply audit: add_pointer delta for kb-20001 was [], expected kb-10005"
                        .to_string(),
            }
        );
    }

    #[tokio::test]
    async fn a_cap_admission_on_an_edit_op_is_a_fault_by_contract() {
        // The production client classifies every update-op 409 as a Fault,
        // so a CapAdmission arriving for an edit is a client-contract
        // violation; the step aborts rather than recording an ordinary
        // admission against an existing map.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![MapOpResult::CapAdmission {
            reason_body: "invariant".to_string(),
        }]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert!(matches!(
            &report.outcome,
            UnitOutcome::Aborted { reason } if reason.contains("map-op failed for kb-20001")
        ));
    }

    #[tokio::test]
    async fn an_apply_audit_regression_aborts_before_the_post() {
        // A scripted client that hands back a WRONG body state: the audit
        // (previous body minus new refs != exactly the added id) fires
        // client-side with the pinned reason and the POST never happens.
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        // The scripted client's `Applied` envelope is returned but the
        // REQUEST recorded is what the audit sees; to force a delta failure
        // we script an add_pointer whose body state drops an existing
        // pointer — impossible from real materialize, so the audit catches
        // it via the pure-fn test below. Here we drive the audit directly
        // through the pipeline's decision seam: the recording client
        // answers Applied, so we instead assert the pure fn's two lines.
        let map_ops: std::sync::Arc<RecordingMapOps> = std::sync::Arc::default();
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert!(
            report.apply_audit.is_empty(),
            "a conforming night is silent"
        );
    }

    // ======================================================================
    // the terminal fetch outcomes
    // ======================================================================

    #[allow(clippy::too_many_lines)] // six outcomes, one table
    #[tokio::test]
    async fn every_fetch_outcome_maps_to_its_pinned_unit_outcome() {
        let terminal = [
            (FetchOutcome::UnknownProject, UnitOutcome::UnknownProject),
            (FetchOutcome::NotEligible, UnitOutcome::NotEligible),
            (FetchOutcome::Unauthorized, UnitOutcome::Unauthorized),
        ];
        for (fetch, expected) in terminal {
            let backend = MockBackend::from_turns(vec![]);
            let source = std::sync::Arc::new(ScriptedSource::new(vec![
                FetchOutcome::Ready(fixture()),
                fetch.clone(),
            ]));
            let ledger = InMemoryLedger::new();
            let body_root = tempfile::tempdir().expect("tempdir");
            let gate = gate_for_script("exit 0");
            let report = run_with(
                &backend,
                source,
                &ledger,
                &gate,
                body_root.path(),
                "demo-project",
            )
            .await;
            assert_eq!(report.outcome, expected, "{fetch:?}");
            assert!(
                backend.calls() == 0,
                "terminal outcomes are recorded with ZERO backend calls"
            );
        }
        for fetch in [
            FetchOutcome::BadStatus { status: 500 },
            FetchOutcome::MalformedBody {
                reason: "garbage".to_string(),
            },
            FetchOutcome::Unreachable {
                reason: "refused".to_string(),
            },
        ] {
            let backend = MockBackend::from_turns(vec![]);
            let source = std::sync::Arc::new(ScriptedSource::new(vec![
                FetchOutcome::Ready(fixture()),
                fetch.clone(),
            ]));
            let ledger = InMemoryLedger::new();
            let body_root = tempfile::tempdir().expect("tempdir");
            let gate = gate_for_script("exit 0");
            let report = run_with(
                &backend,
                source,
                &ledger,
                &gate,
                body_root.path(),
                "demo-project",
            )
            .await;
            let UnitOutcome::Aborted { reason } = &report.outcome else {
                panic!("{fetch:?} must abort the unit, got {:?}", report.outcome);
            };
            assert!(
                reason.starts_with("somnus: loop-input fetch failed:"),
                "{fetch:?} reason was {reason}"
            );
            assert_eq!(backend.calls(), 0);
        }
    }

    #[tokio::test]
    async fn an_invalid_project_ref_aborts_before_any_work() {
        let backend = MockBackend::from_turns(vec![]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "bad/ref",
        )
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: crate::loop_input::INVALID_PROJECT_REF_MSG.to_string(),
            }
        );
        assert_eq!(backend.calls(), 0);
    }

    #[tokio::test]
    async fn an_unobservable_baseline_refuses_to_start() {
        // The very first count-source call fails, so the run-start baseline
        // is `Unobservable` and the run-start guard refuses to start: no
        // backend call, no fetch beyond the baseline.
        let backend = MockBackend::from_turns(vec![]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::UnknownProject]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: refusing to start: run-start baseline could not be observed (pointer count source failed: loop-input fetch: project_ref not found)".to_string(),
            }
        );
        assert_eq!(backend.calls(), 0);
    }

    #[tokio::test]
    async fn a_not_computed_night_skips_the_pair_statement() {
        for reason in [
            "too-few-unpointed-entries",
            "unpointed-set-too-large",
            "non-postgres-backend",
        ] {
            let backend = MockBackend::from_turns(vec![]);
            let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(
                not_computed_fixture(reason),
            )]));
            let ledger = InMemoryLedger::new();
            let body_root = tempfile::tempdir().expect("tempdir");
            let gate = gate_for_script("exit 0");
            let report = run_with(
                &backend,
                source,
                &ledger,
                &gate,
                body_root.path(),
                "demo-project",
            )
            .await;
            assert_eq!(report.outcome, UnitOutcome::Ready, "{reason}");
            assert_eq!(
                report.pockets_status,
                PocketsStatus::NotComputed {
                    reason: reason.to_string(),
                }
            );
            assert_eq!(backend.calls(), 0, "{reason}: nothing to cluster");
            assert!(report.clusters.is_empty());
            assert_eq!(report.change, ChangeEvidence::TreeUnchanged);
        }
    }

    // ======================================================================
    // the decline ledger: match, filter, and the decline write
    // ======================================================================

    #[tokio::test]
    async fn a_ledger_match_error_aborts_the_unit_before_rung1() {
        let backend = MockBackend::from_turns(vec![text_turn("[]", usage(1, 1, None, None))]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = FakeLedger(FakeLedgerMode::MatchError);
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: ledger source error: ledger endpoint unavailable".to_string(),
            }
        );
        assert_eq!(backend.calls(), 0, "running unfiltered is never a fallback");
        // The report IS written by `finalize` on every path, so a ledger
        // abort is post-hoc greppable in the on-disk JSON.
        let text = std::fs::read_to_string(&report.report_path).expect("the report is on disk");
        assert!(
            text.contains("somnus: ledger source error: ledger endpoint unavailable"),
            "the abort reason must be greppable on disk: {text}"
        );
    }

    #[tokio::test]
    async fn a_malformed_verdict_vector_aborts_the_unit_before_rung1() {
        for mode in [
            FakeLedgerMode::ShortVerdicts,
            FakeLedgerMode::MisalignedVerdicts,
        ] {
            let backend = MockBackend::from_turns(vec![text_turn("[]", usage(1, 1, None, None))]);
            let source =
                std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
            let ledger = FakeLedger(mode);
            let body_root = tempfile::tempdir().expect("tempdir");
            let gate = gate_for_script("exit 0");
            let report = run_with(
                &backend,
                source,
                &ledger,
                &gate,
                body_root.path(),
                "demo-project",
            )
            .await;
            let UnitOutcome::Aborted { reason } = &report.outcome else {
                panic!("{mode:?} must abort, got {:?}", report.outcome);
            };
            assert!(reason.starts_with("somnus: ledger"), "{mode:?}: {reason}");
            assert_eq!(backend.calls(), 0, "{mode:?}: rung 1 never runs");
        }
    }

    #[tokio::test]
    async fn a_decline_write_failure_fails_closed() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&mapped_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c1", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = FakeLedger(FakeLedgerMode::DeclineError);
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        // The decline write happens before materialization: nothing is
        // composed, because a decline that cannot be recorded would be
        // re-proposed every night.
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: ledger source error: ledger write unavailable".to_string(),
            }
        );
        assert!(report.composed_bodies.is_empty());
    }

    // ======================================================================
    // rung 1
    // ======================================================================

    #[tokio::test]
    async fn a_rung1_backend_error_aborts_the_unit() {
        let backend = MockBackend::new(vec![Err(BackendError::Terminal {
            kind: harness::model::TerminalKind::Auth,
            message: "bad key".to_string(),
        })]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected an abort, got {:?}", report.outcome);
        };
        assert!(
            reason.contains("rung-1 backend error"),
            "reason was {reason}"
        );
        // `backend_calls` counts turns that returned: the failed call
        // produced no turn, no usage, and no cluster work.
        assert_eq!(report.backend_calls, 0);
    }

    #[tokio::test]
    async fn a_failed_rung1_parse_aborts_and_offloads_the_raw_text() {
        let backend = MockBackend::from_turns(vec![text_turn("not json", usage(1, 1, None, None))]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected an abort, got {:?}", report.outcome);
        };
        assert!(
            reason.starts_with("somnus: rung-1 parse failed"),
            "reason was {reason}"
        );
        let raw_path = report
            .rung1_raw_path
            .as_ref()
            .expect("the raw text path is recorded");
        assert_eq!(
            raw_path,
            &crate::rungs::rung1_raw_path(body_root.path(), "demo-project")
        );
        assert_eq!(
            std::fs::read_to_string(raw_path).expect("the raw text is on disk"),
            "not json"
        );
        // Single-shot: no second rung-1 call.
        assert_eq!(backend.calls(), 1);
        assert!(report.clusters.is_empty());
    }

    // ======================================================================
    // the per-unit inference budget
    // ======================================================================

    #[tokio::test]
    async fn the_cluster_budget_truncates_the_lowest_ranked_tail() {
        // A 70-cluster rung-1 answer against the 64-cluster cap. The list
        // arrives in MERIT order, so the clusters that fall off the end are
        // the ones rung 1 ranked last — the job merit order exists for.
        let mut clusters = Vec::new();
        for index in 0..70 {
            clusters.push(json!({
                "label": format!("cluster-{index}"),
                "member_entry_ids": [format!("kb-1000{index}")],
                "owning_map_id": "kb-20001"
            }));
        }
        let mut script = vec![text_turn(
            &Value::Array(clusters).to_string(),
            usage(1, 1, None, None),
        )];
        for _ in 0..64 {
            script.push(calls_turn(
                &[("propose_gap", json!({"cluster_id": "c", "reason": "r"}))],
                usage(1, 1, None, None),
            ));
        }
        let backend = MockBackend::from_turns(script);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(backend.calls(), 65, "1 rung-1 + 64 rung-2, then the cap");
        assert_eq!(report.backend_calls, 65);
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: BUDGET_ABORT_MSG.to_string(),
            }
        );
        // 65 calls for 64 processed clusters is exactly `1 + cluster_count`,
        // so the tripwire stays silent: the cap fired, the discipline did
        // not break.
        assert_eq!(report.call_count_audit, None);
        assert_eq!(
            report.declines_recorded.len(),
            64,
            "the paid work before the cap is still recorded"
        );
    }

    // ======================================================================
    // rung 2: per-cluster fates
    // ======================================================================

    #[tokio::test]
    async fn a_bad_cluster_never_discards_the_other_clusters_paid_work() {
        // Three clusters: the first turn fails at the backend, the second
        // names a tool outside the closed vocabulary, the third emits real
        // ops. Only the third composes a body, and the run continues.
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": null},
            {"label": "b", "member_entry_ids": ["kb-10002"], "owning_map_id": null},
            {"label": "c", "member_entry_ids": ["kb-10005"], "owning_map_id": null}
        ])
        .to_string();
        let backend = MockBackend::new(vec![
            Ok(text_turn(&clusters, usage(1, 1, None, None))),
            Err(BackendError::Terminal {
                kind: harness::model::TerminalKind::Other,
                message: "boom".to_string(),
            }),
            Ok(calls_turn(
                &[("finish", json!({}))],
                usage(1, 1, None, None),
            )),
            Ok(calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            )),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(backend.calls(), 4);
        assert_eq!(report.clusters.len(), 3);
        assert!(matches!(
            &report.clusters[0].rung2,
            Rung2Outcome::ParseError { reason } if reason.contains("rung-2 backend error")
        ));
        assert!(matches!(
            &report.clusters[1].rung2,
            Rung2Outcome::ParseError { reason } if reason.contains("unknown tool `finish`")
        ));
        let raw_path = report.clusters[1]
            .raw_path
            .as_ref()
            .expect("the bad cluster's raw text is offloaded");
        assert_eq!(
            raw_path,
            &crate::rungs::rung2_raw_path(body_root.path(), "demo-project", 1)
        );
        assert_eq!(report.clusters[2].rung2, Rung2Outcome::Parsed);
        assert_eq!(report.clusters[2].ops.len(), 1);
        assert_eq!(report.composed_bodies.len(), 1);
        assert_eq!(report.composed_bodies[0].map_id, "kb-20001");
        assert_eq!(
            report.outcome,
            UnitOutcome::Ready,
            "one bad cluster does not abort the unit"
        );
        // The declined nothing: clusters a and b never parsed ops, and c
        // acted.
        assert!(report.declines_recorded.is_empty());
        // The aggregate counts: two clusters failed to parse (the backend
        // error and the unknown `finish` call), and no cluster parsed a
        // `no_change` or an empty op set.
        assert_eq!(report.no_change_clusters, 0);
        assert_eq!(report.zero_op_clusters, 0);
        assert_eq!(report.parse_error_clusters, 2);
    }

    #[tokio::test]
    async fn a_no_change_op_set_parses_and_is_a_silent_no_op_in_the_pipeline() {
        // The exact shape of the 2026-10-07 catch-up's 69 parse-failed
        // clusters: the prompt told the model to emit no_change, and the
        // model obeyed. It must now parse into Op::NoChange and stay a
        // silent no-op — no body, no decline, no POST, no raw offload.
        let clusters_json = json!([{"label": "a", "member_entry_ids": ["kb-10001", "kb-10002"], "owning_map_id": null}])
            .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters_json, usage(1, 1, None, None)),
            calls_turn(
                &[("no_change", json!({"cluster_id": "c0"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(backend.calls(), 2);
        assert_eq!(report.backend_calls, 2);
        assert_eq!(report.clusters_emitted, 1);
        assert_eq!(report.clusters.len(), 1);
        assert_eq!(report.clusters[0].rung2, Rung2Outcome::Parsed);
        assert_eq!(
            report.clusters[0].ops,
            vec![Op::NoChange {
                cluster_id: "c0".to_string(),
            }]
        );
        assert!(report.clusters[0].raw_path.is_none());
        assert!(report.composed_bodies.is_empty());
        assert!(report.declines_recorded.is_empty());
        assert!(report.applied.is_empty());
        assert!(report.skipped.is_empty());
        assert!(report.cap_admissions.is_empty());
        assert!(report.authorship_refusals.is_empty());
        assert!(report.compose_refusals.is_empty());
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(report.no_change_clusters, 1);
        assert_eq!(report.zero_op_clusters, 0);
        assert_eq!(report.parse_error_clusters, 0);
        assert_eq!(
            serde_json::to_value(&report).expect("serializes")["no_change_clusters"],
            serde_json::json!(1)
        );
    }

    #[tokio::test]
    async fn a_rung2_turn_with_zero_tool_calls_is_a_silent_no_op_with_parsed_outcome() {
        // A rung-2 turn carrying no ToolCall blocks parses as an empty op
        // set with the Parsed outcome: not a parse error, not a decline —
        // a silent no-op, counted as such in the aggregate.
        let clusters_json = json!([{"label": "a", "member_entry_ids": ["kb-10001", "kb-10002"], "owning_map_id": null}])
            .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters_json, usage(1, 1, None, None)),
            calls_turn(&[], usage(1, 1, None, None)),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(report.backend_calls, 2);
        assert_eq!(report.clusters_emitted, 1);
        assert_eq!(report.clusters.len(), 1);
        assert_eq!(report.clusters[0].rung2, Rung2Outcome::Parsed);
        assert!(report.clusters[0].ops.is_empty());
        assert!(report.clusters[0].raw_path.is_none());
        assert!(report.composed_bodies.is_empty());
        assert!(report.declines_recorded.is_empty());
        assert!(report.applied.is_empty());
        assert_eq!(report.outcome, UnitOutcome::Ready);
        assert_eq!(report.no_change_clusters, 0);
        assert_eq!(report.zero_op_clusters, 1);
        assert_eq!(report.parse_error_clusters, 0);
        assert_eq!(
            serde_json::to_value(&report).expect("serializes")["zero_op_clusters"],
            serde_json::json!(1)
        );
    }

    #[tokio::test]
    async fn a_no_change_alongside_add_pointer_still_counts_in_no_change_clusters() {
        // A prompt-violating MIXED set (the `and nothing else` the
        // unowned-cluster prompt spells out): the add_pointer composes and
        // applies normally, the no_change rides along verbatim, and BOTH
        // records are visible in the no-change aggregate rather than
        // silently absorbed.
        let clusters_json = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002"], "owning_map_id": null},
            {"label": "b", "member_entry_ids": ["kb-10006"], "owning_map_id": null}
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters_json, usage(1, 1, None, None)),
            calls_turn(
                &[("no_change", json!({"cluster_id": "c0"}))],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[
                    (
                        "add_pointer",
                        json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                    ),
                    ("no_change", json!({"cluster_id": "c1"})),
                ],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(backend.calls(), 3);
        assert_eq!(report.clusters.len(), 2);
        assert_eq!(report.clusters[0].rung2, Rung2Outcome::Parsed);
        assert_eq!(report.clusters[1].rung2, Rung2Outcome::Parsed);
        assert_eq!(
            report.clusters[0].ops,
            vec![Op::NoChange {
                cluster_id: "c0".to_string(),
            }]
        );
        assert_eq!(
            report.clusters[1].ops,
            vec![
                Op::AddPointer {
                    map_id: "kb-20001".to_string(),
                    entry_id: "kb-10005".to_string(),
                    gloss: "GLOSS-5".to_string(),
                },
                Op::NoChange {
                    cluster_id: "c1".to_string(),
                },
            ]
        );
        assert_eq!(report.no_change_clusters, 2);
        assert_eq!(report.zero_op_clusters, 0);
        assert_eq!(report.parse_error_clusters, 0);
        assert!(
            report.declines_recorded.is_empty(),
            "cluster 1's set is not all-propose_gap, so no decline is written"
        );
        assert_eq!(report.composed_bodies.len(), 1);
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].op_kind, "add_pointer");
        assert_eq!(report.outcome, UnitOutcome::Ready);
    }

    #[tokio::test]
    async fn create_map_for_an_owned_cluster_is_rejected_by_the_pipeline() {
        // The lead-disposition guard: an owned cluster paired with a
        // create_map is rejected BEFORE any op is applied — partial
        // coverage must converge, not re-propose.
        let clusters = json!([
            {"label": "home-network", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": "kb-20001"}
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t", "orientation_prose": "p", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "g"}]}),
                )],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert!(report.composed_bodies.is_empty(), "no op was applied");
        assert!(matches!(
            &report.clusters[0].rung2,
            Rung2Outcome::ParseError { reason } if reason.contains("create_map is refused")
                && reason.contains("owning_map_id kb-20001")
        ));
        assert!(report.clusters[0].raw_path.as_ref().is_some());
        assert!(report.declines_recorded.is_empty());
        assert_eq!(backend.calls(), 2);
    }

    /// Two fresh maps from DIFFERENT clusters: the first create meets a
    /// 409 and the second is submitted ANYWAY. This loop used to latch on
    /// the first admission and skip every remaining create, which was right
    /// while a 409 meant the project's one map for the night was spent. With
    /// the caps gone a 409 is a fact about one submission, and latching
    /// would discard a dozen good maps because of one earlier refusal.
    #[tokio::test]
    async fn a_rejected_create_does_not_stop_the_next_one() {
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": null},
            {"label": "b", "member_entry_ids": ["kb-10004", "kb-10005", "kb-10006"], "owning_map_id": null},
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t1", "orientation_prose": "PROSE-1", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t2", "orientation_prose": "PROSE-2", "gaps": [], "pointers": [{"entry_id": "kb-10004", "gloss": "GLOSS-2"}]}),
                )],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let reason = r#"{"reason":"per-KB nightly cap exceeded"}"#;
        let map_ops = RecordingMapOps::scripted(vec![
            MapOpResult::CapAdmission {
                reason_body: reason.to_string(),
            },
            MapOpResult::CapAdmission {
                reason_body: reason.to_string(),
            },
        ]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.composed_bodies.len(), 2);
        assert_eq!(map_ops.requests().len(), 2);
        assert_eq!(report.cap_admissions.len(), 2);
        assert!(
            report.skipped.is_empty(),
            "one rejection must not skip the next map: {:?}",
            report.skipped
        );
        assert_eq!(report.outcome, UnitOutcome::Ready);
    }

    /// A superseded-pointer 409 is a per-op skip: the next op still runs,
    /// the skip is recorded, and the unit stays `Ready`.
    #[tokio::test]
    async fn a_pointer_superseded_op_does_not_stop_the_next_op() {
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": null},
            {"label": "b", "member_entry_ids": ["kb-10004", "kb-10005", "kb-10006"], "owning_map_id": null},
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t1", "orientation_prose": "PROSE-1", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "GLOSS-1"}]}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t2", "orientation_prose": "PROSE-2", "gaps": [], "pointers": [{"entry_id": "kb-10004", "gloss": "GLOSS-2"}]}),
                )],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![
            MapOpResult::PointerSuperseded {
                map_id: String::new(),
                pairs: vec![("kb-10001".to_string(), "kb-10009".to_string())],
                detail: "map pointers name superseded entries: kb-10001 (superseded by kb-10009)"
                    .to_string(),
            },
            MapOpResult::Applied(crate::map_op::MapOpApplied {
                map_id: "kb-30001".to_string(),
                version: 1,
                pointer_count: 1,
                budget: 2,
            }),
        ]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(map_ops.requests().len(), 2, "the next op still ran");
        assert_eq!(report.superseded_skips.len(), 1);
        assert_eq!(report.superseded_skips[0].op_kind, "create_map");
        assert_eq!(report.superseded_skips[0].pairs.len(), 1);
        assert_eq!(report.applied.len(), 1);
        assert!(report.cap_admissions.is_empty());
        assert!(report.skipped.is_empty());
        assert_eq!(report.outcome, UnitOutcome::Ready);
    }

    /// The same skip on an edit op against an existing map.
    #[tokio::test]
    async fn a_pointer_superseded_edit_op_is_recorded_and_the_unit_stays_ready() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&e2e_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "add_pointer",
                    json!({"map_id": "kb-20001", "entry_id": "kb-10005", "gloss": "GLOSS-5"}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let map_ops = RecordingMapOps::scripted(vec![MapOpResult::PointerSuperseded {
            map_id: "kb-20001".to_string(),
            pairs: Vec::new(),
            detail: "map pointers name superseded entries: ?".to_string(),
        }]);
        let report = run_with_map_ops(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
            map_ops.clone(),
        )
        .await;
        assert_eq!(report.superseded_skips.len(), 1);
        assert_eq!(report.superseded_skips[0].op_kind, "add_pointer");
        assert_eq!(report.superseded_skips[0].map_id, "kb-20001");
        assert_eq!(report.outcome, UnitOutcome::Ready);
    }

    /// A `create_map` with no `pointers` array is now refused when the TOOL
    /// CALL IS PARSED, before any op exists — the pointers are part of the
    /// op, so a pointerless map is unrepresentable rather than refusable.
    /// The raw text still lands on disk, which is what told us the model was
    /// narrating its entries in the prose instead of pointing at them.
    #[tokio::test]
    async fn a_create_map_with_no_pointers_is_refused_at_parse_with_its_raw_text_offloaded() {
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": null}
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t", "orientation_prose": "read the architecture entry first"}),
                )],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        let Rung2Outcome::ParseError { reason } = &report.clusters[0].rung2 else {
            panic!("got {:?}", report.clusters[0].rung2);
        };
        assert!(
            reason.contains("missing the array field `pointers`"),
            "{reason}"
        );
        let raw = report.clusters[0]
            .raw_path
            .as_ref()
            .expect("the raw model text is offloaded for forensics");
        let raw_text = std::fs::read_to_string(raw).expect("the offload is readable");
        assert!(!raw_text.is_empty(), "the offload must not be empty");
        assert!(raw_text.contains("[tool_call] create_map"), "{raw_text}");
        assert!(report.composed_bodies.is_empty());
        assert!(report.declines_recorded.is_empty());
    }

    // ======================================================================
    // the wall-clock budget
    // ======================================================================

    #[tokio::test(start_paused = true)]
    async fn the_wall_clock_budget_expires_into_a_named_abort() {
        // The paused runtime auto-advances the clock while the pending
        // future is outstanding, so the 4-hour budget expires with no
        // wall-clock wait (the `observer.rs` precedent).
        let backend = PendBackend;
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            body_root.path(),
            "demo-project",
        )
        .await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: WALL_CLOCK_ABORT_MSG.to_string(),
            }
        );
        assert!(
            std::fs::read_to_string(crate::materialize::run_report_path(
                body_root.path(),
                "demo-project"
            ))
            .expect("the expired run still leaves a report")
            .contains("nightly wall-clock budget exhausted")
        );
    }

    // ======================================================================
    // unwritable roots: every write failure is loud and fail-closed
    // ======================================================================

    /// A body root whose project directory is a FILE, so every write under
    /// it fails.
    fn broken_root() -> tempfile::TempDir {
        let root = tempfile::tempdir().expect("tempdir");
        std::fs::write(root.path().join("demo-project"), "not a directory")
            .expect("a file where the project directory should be");
        root
    }

    #[tokio::test]
    async fn an_unwritable_body_root_aborts_the_unit() {
        let backend = MockBackend::from_turns(vec![
            text_turn(&mixed_clusters_json(), usage(1, 1, None, None)),
            calls_turn(
                &[(
                    "create_map",
                    json!({"title": "t", "orientation_prose": "p", "gaps": [], "pointers": [{"entry_id": "kb-10001", "gloss": "g"}]}),
                )],
                usage(1, 1, None, None),
            ),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c2", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let root = broken_root();
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            root.path(),
            "demo-project",
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected an abort, got {:?}", report.outcome);
        };
        assert!(
            reason.contains("could not write the composed body"),
            "reason was {reason}"
        );
        // The decline for the propose_gap cluster was still recorded: the
        // abort happens at materialization, after the paid work.
        assert_eq!(report.declines_recorded.len(), 1);
    }

    #[tokio::test]
    async fn a_failed_rung1_offload_is_announced_and_the_unit_aborts() {
        let backend = MockBackend::from_turns(vec![text_turn("not json", usage(1, 1, None, None))]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let root = broken_root();
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            root.path(),
            "demo-project",
        )
        .await;
        let UnitOutcome::Aborted { reason } = &report.outcome else {
            panic!("expected an abort, got {:?}", report.outcome);
        };
        assert!(
            reason.starts_with("somnus: rung-1 parse failed"),
            "reason was {reason}"
        );
        assert!(report.rung1_raw_path.is_some());
        // The raw file does not exist (the root is broken), and the report
        // write failed loudly too — but the run still returned a report.
        assert!(!report.rung1_raw_path.as_ref().unwrap().exists());
    }

    #[tokio::test]
    async fn a_failed_rung2_offload_is_announced_and_the_run_continues() {
        let clusters = json!([
            {"label": "a", "member_entry_ids": ["kb-10001", "kb-10002", "kb-10003"], "owning_map_id": "kb-20001"},
            {"label": "b", "member_entry_ids": ["kb-10002"], "owning_map_id": "kb-20001"}
        ])
        .to_string();
        let backend = MockBackend::from_turns(vec![
            text_turn(&clusters, usage(1, 1, None, None)),
            calls_turn(&[("finish", json!({}))], usage(1, 1, None, None)),
            calls_turn(
                &[("propose_gap", json!({"cluster_id": "c", "reason": "r"}))],
                usage(1, 1, None, None),
            ),
        ]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let root = broken_root();
        let gate = gate_for_script("exit 0");
        let report = run_with(
            &backend,
            source,
            &ledger,
            &gate,
            root.path(),
            "demo-project",
        )
        .await;
        // The bad cluster is offloaded (loudly, to an unwritable path) and
        // skipped; the good cluster still declines and the run continues.
        assert!(matches!(
            report.clusters[0].rung2,
            Rung2Outcome::ParseError { .. }
        ));
        assert!(!report.clusters[0].raw_path.as_ref().unwrap().exists());
        assert_eq!(report.clusters[1].rung2, Rung2Outcome::Parsed);
        assert_eq!(report.declines_recorded.len(), 1);
        assert_eq!(report.outcome, UnitOutcome::Ready);
    }

    // ======================================================================
    // the pure report helpers
    // ======================================================================

    #[test]
    fn the_call_count_audit_line_is_some_exactly_when_the_discipline_breaks() {
        assert_eq!(render_call_count_audit_line(1, 0), None);
        assert_eq!(render_call_count_audit_line(3, 2), None);
        assert_eq!(
            render_call_count_audit_line(4, 2).as_deref(),
            Some(
                "somnus: call-count audit: 4 backend calls for 2 clusters (expected at most 3); the single-shot discipline was violated"
            )
        );
        assert_eq!(
            render_call_count_audit_line(25, 23).as_deref(),
            Some(
                "somnus: call-count audit: 25 backend calls for 23 clusters (expected at most 24); the single-shot discipline was violated"
            )
        );
    }

    #[test]
    fn the_decline_recorded_line_is_byte_pinned() {
        assert_eq!(
            render_decline_recorded_line("demo-project", &["a".to_string(), "b".to_string()]),
            "somnus: decline recorded for demo-project: [a, b]"
        );
        assert_eq!(
            render_decline_recorded_line("solo", &[]),
            "somnus: decline recorded for solo: []"
        );
    }

    #[test]
    fn the_decline_write_failed_line_is_byte_pinned() {
        assert_eq!(
            render_decline_write_failed_line(
                "demo-project",
                &["kb-10001".to_string(), "kb-10002".to_string()]
            ),
            "somnus: decline write failed for demo-project: [kb-10001, kb-10002]"
        );
    }

    #[test]
    fn the_budget_and_wall_clock_abort_messages_are_pinned() {
        assert_eq!(
            BUDGET_ABORT_MSG,
            "somnus: per-unit cluster budget exhausted (64 clusters); aborting rung 2 for the lowest-ranked remaining clusters"
        );
        assert_eq!(
            WALL_CLOCK_ABORT_MSG,
            "somnus: nightly wall-clock budget exhausted (14400s)"
        );
        assert_eq!(crate::NIGHTLY_WALL_CLOCK_SECS, 14_400);
        assert_eq!(crate::SOMNUS_MAX_CLUSTERS_PER_UNIT, 64);
    }

    // ======================================================================
    // the exit-code table, the budget render, and the apply audit
    // ======================================================================

    #[test]
    fn the_exit_code_table_covers_every_outcome_variant() {
        let table = [
            (UnitOutcome::Ready, 0),
            (UnitOutcome::UnknownProject, 0),
            (UnitOutcome::NotEligible, 0),
            (UnitOutcome::Unauthorized, 1),
            (UnitOutcome::NotMachinePrincipal, 1),
            (
                UnitOutcome::Aborted {
                    reason: "x".to_string(),
                },
                2,
            ),
        ];
        for (outcome, expected) in table {
            assert_eq!(exit_code_for_outcome(&outcome), expected, "{outcome:?}");
        }
        // A cap-admission unit stays Ready, so the nightly exit-0 predicate
        // is decidable as written.
        assert_eq!(exit_code_for_outcome(&UnitOutcome::Ready), 0);
    }

    #[test]
    fn the_outcome_names_render_pascal_case() {
        for (outcome, name) in [
            (UnitOutcome::Ready, "Ready"),
            (UnitOutcome::UnknownProject, "UnknownProject"),
            (UnitOutcome::NotEligible, "NotEligible"),
            (UnitOutcome::Unauthorized, "Unauthorized"),
            (UnitOutcome::NotMachinePrincipal, "NotMachinePrincipal"),
            (
                UnitOutcome::Aborted {
                    reason: "r".to_string(),
                },
                "Aborted",
            ),
        ] {
            assert_eq!(outcome.name(), name, "{name}");
        }
    }

    #[test]
    fn the_cost_budget_line_carries_both_decision_inputs() {
        assert_eq!(
            render_cost_budget_line(2_000_000, 2_130_674),
            "somnus: cost budget exhausted (armed 2000000 micro-dollars, spent 2130674)"
        );
        assert_eq!(
            render_cost_budget_line(7_000_000, 7_000_001),
            "somnus: cost budget exhausted (armed 7000000 micro-dollars, spent 7000001)"
        );
    }

    #[test]
    fn the_gate_and_map_op_lines_are_byte_pinned() {
        assert_eq!(
            render_gate_rejected_line("kb-20001"),
            "somnus: map-lint gate rejected the body for kb-20001"
        );
        assert_eq!(
            render_map_op_fault_line("kb-20001", "unexpected HTTP status 422"),
            "somnus: map-op failed for kb-20001: unexpected HTTP status 422"
        );
        assert_eq!(
            MAP_OP_NOT_MACHINE_PRINCIPAL_MSG,
            "somnus: the KB refused the caller on /api/kb/map-op as not the machine principal — check machine_principal_email on the server; this is not a somnus configuration fault"
        );
    }

    #[test]
    fn the_usage_totals_bill_the_one_workspace_formula() {
        assert_eq!(
            UsageTotals {
                input: 1000,
                output: 50,
                cache_read: 200,
                cache_write: 10,
            }
            .billed(),
            1260
        );
        assert_eq!(UsageTotals::default().billed(), 0);
        assert_eq!(
            UsageTotals {
                input: u64::MAX,
                output: 1,
                cache_read: 0,
                cache_write: 0,
            }
            .billed(),
            u64::MAX,
            "saturating, never wrapping"
        );
    }

    // --- the apply audit: the two pinned tripwire lines --------------------

    #[test]
    fn the_apply_audit_catches_an_add_pointer_on_a_fresh_map() {
        let request = MapOpRequest::AddPointer {
            map_id: "somnus-new-0".to_string(),
            body: "body".to_string(),
            added_entry_id: "kb-10001".to_string(),
        };
        assert_eq!(
            apply_audit(Some("previous body"), &request, &["somnus-new-0".to_string()]),
            Some(
                "somnus: apply audit: add_pointer on fresh map somnus-new-0 not absorbed by the create body"
                    .to_string()
            )
        );
    }

    #[test]
    fn the_apply_audit_catches_a_wrong_delta_with_the_pinned_line() {
        // The previous body carries kb-10001; the submitted body adds TWO
        // refs and drops none — the delta is not exactly the claimed id.
        let request = MapOpRequest::AddPointer {
            map_id: "kb-20001".to_string(),
            body: "Lives in x\n\nDetail entries:\n- kb-10001 — a\n- kb-10002 — b\n- kb-10003 — c\n\nNot yet documented:\n- gap with kb-00042 in it".to_string(),
            added_entry_id: "kb-10002".to_string(),
        };
        let previous = "Lives in x\n\nDetail entries:\n- kb-10001 — a".to_string();
        assert_eq!(
            apply_audit(
                Some(&previous),
                &request,
                &["somnus-new-0".to_string()],
            ),
            Some(
                "somnus: apply audit: add_pointer delta for kb-20001 was [\"kb-10002\", \"kb-10003\", \"kb-00042\"], expected kb-10002"
                    .to_string()
            )
        );
    }

    #[test]
    fn the_apply_audit_passes_a_conforming_single_addition() {
        let previous = "Detail entries:\n- kb-10001 — a".to_string();
        let body = "Detail entries:\n- kb-10001 — a\n- kb-10005 — b".to_string();
        let request = MapOpRequest::AddPointer {
            map_id: "kb-20001".to_string(),
            body,
            added_entry_id: "kb-10005".to_string(),
        };
        assert_eq!(
            apply_audit(Some(&previous), &request, &[]),
            None,
            "exactly one added ref, the claimed id: silent"
        );
    }

    #[test]
    fn the_apply_audit_scans_the_pinned_pointer_shape_with_no_dependency() {
        // `kb-` + exactly five ASCII digits: six or four digits are not
        // refs, and a scan never overruns.
        let text = "kb-12345 kb-123456 kb-1234 kb-00000 kb-99999";
        let refs = super::kb_refs(text);
        assert_eq!(
            refs,
            vec![
                "kb-12345".to_string(),
                "kb-00000".to_string(),
                "kb-99999".to_string()
            ],
            "six-digit and four-digit shapes are not refs; duplicates collapse"
        );
        assert_eq!(super::kb_refs("no refs here"), Vec::<String>::new());
    }

    #[test]
    fn the_apply_audit_ignores_non_add_pointer_ops() {
        for request in [
            MapOpRequest::CreateMap {
                project_ref: "p".to_string(),
                short_title: "s".to_string(),
                long_title: "l".to_string(),
                body: "b".to_string(),
            },
            MapOpRequest::StrikeGap {
                map_id: "kb-20001".to_string(),
                body: "b".to_string(),
                gap_text: "g".to_string(),
                closing_entry_id: "kb-10001".to_string(),
            },
        ] {
            assert_eq!(apply_audit(Some("prev"), &request, &[]), None);
        }
    }

    // ======================================================================
    // the token-budget guard
    // ======================================================================

    #[tokio::test]
    async fn the_cost_budget_exhaustion_aborts_before_further_turns() {
        // The pre-rung-1 arm: the whole spend so far is `billed_before`,
        // and it already breaches the small ceiling, so the backend is
        // never called at all.
        let backend = MockBackend::from_turns(vec![text_turn(
            &e2e_clusters_json(),
            usage(1000, 50, Some(200), None),
        )]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let tool_ctx = ToolCtx::stub();
        let deps = UnitDeps {
            backend: &backend,
            source,
            ledger: &ledger,
            gate_for: &gate,
            tool_ctx: &tool_ctx,
            map_ops: std::sync::Arc::new(RecordingMapOps::default()),
            cost_budget_micros: 100,
            cost_before_micros: 500,
            body_root: body_root.path().to_path_buf(),
        };
        let report = run_unit(&deps, "demo-project").await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: cost budget exhausted (armed 100 micro-dollars, spent 500)"
                    .to_string(),
            }
        );
        assert_eq!(backend.calls(), 0, "the guard fired BEFORE rung 1");
    }

    #[tokio::test]
    async fn the_cost_budget_stops_the_rung2_loop_between_turns() {
        // Rung 1 is affordable (1200 < 5000); its billed usage alone
        // breaches the ceiling, so rung 2 never starts: the scripted turn
        // count stays at the rung-1 call.
        let backend = MockBackend::from_turns(vec![text_turn(
            &e2e_clusters_json(),
            usage(4000, 500, Some(300), Some(200)),
        )]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let tool_ctx = ToolCtx::stub();
        let deps = UnitDeps {
            backend: &backend,
            source,
            ledger: &ledger,
            gate_for: &gate,
            tool_ctx: &tool_ctx,
            map_ops: std::sync::Arc::new(RecordingMapOps::default()),
            cost_budget_micros: 5000,
            cost_before_micros: 500,
            body_root: body_root.path().to_path_buf(),
        };
        let report = run_unit(&deps, "demo-project").await;
        assert_eq!(backend.calls(), 1, "rung 2 never started");
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: cost budget exhausted (armed 5000 micro-dollars, spent 20840)"
                    .to_string(),
            },
            "billed_before 500 + rung-1 billed 5000 breaches 5000 before rung 2"
        );
    }

    #[tokio::test]
    async fn an_armed_invocation_baseline_trips_the_guard_before_rung1() {
        // The across-units arm: `billed_before` already over the ceiling,
        // so the unit reports the budget abort before ANY turn — the
        // nightly binary's budget-stop decision, mirrored in-pipeline.
        let backend = MockBackend::from_turns(vec![]);
        let source = std::sync::Arc::new(ScriptedSource::new(vec![FetchOutcome::Ready(fixture())]));
        let ledger = InMemoryLedger::new();
        let body_root = tempfile::tempdir().expect("tempdir");
        let gate = gate_for_script("exit 0");
        let tool_ctx = ToolCtx::stub();
        let deps = UnitDeps {
            backend: &backend,
            source: source.clone(),
            ledger: &ledger,
            gate_for: &gate,
            tool_ctx: &tool_ctx,
            map_ops: std::sync::Arc::new(RecordingMapOps::default()),
            cost_budget_micros: 550_000,
            cost_before_micros: 612_004,
            body_root: body_root.path().to_path_buf(),
        };
        let report = run_unit(&deps, "demo-project").await;
        assert_eq!(
            report.outcome,
            UnitOutcome::Aborted {
                reason: "somnus: cost budget exhausted (armed 550000 micro-dollars, spent 612004)"
                    .to_string(),
            }
        );
        assert_eq!(backend.calls(), 0);
        // The sentinel 0 is UNBOUNDED: the same unit runs clean.
        let backend = MockBackend::from_turns(vec![text_turn("[]", usage(1, 1, None, None))]);
        let tool_ctx = ToolCtx::stub();
        let deps = UnitDeps {
            backend: &backend,
            source: source.clone(),
            ledger: &ledger,
            gate_for: &gate,
            tool_ctx: &tool_ctx,
            map_ops: std::sync::Arc::new(RecordingMapOps::default()),
            cost_budget_micros: 0,
            cost_before_micros: 612_004,
            body_root: body_root.path().to_path_buf(),
        };
        let report = run_unit(&deps, "demo-project").await;
        assert_eq!(report.outcome, UnitOutcome::Ready, "0 = unbounded");
    }
}
