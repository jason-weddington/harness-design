//! Document attachment additions keep `TRANSCRIPT_VERSION` at 6 and leave
//! `EVENT_KINDS` unchanged: additive keys only. `tool_result.documents` holds
//! `[{media_type, base64_chars}]`, never document bytes. `model_request.documents`
//! holds `{count, base64_chars, delivered}`, where delivery is the backend's
//! `accepts_documents()` flag. Compaction elisions include `documents_dropped`
//! only when greater than zero. The seven contract violation kinds include
//! `error_result_with_documents` and `invalid_tool_document`.
//!
//! Opt-in full run transcript: a JSONL sink recording every model
//! request/turn, tool call, and tool result for one [`crate::engine::run`] /
//! [`crate::engine::run_persisted`] / [`crate::engine::resume`] invocation.
//!
//! **Default OFF everywhere.** This module only defines the interface and
//! writes the file; it is wired into the engine loop opt-in via
//! [`crate::engine::RunConfig::with_transcript`], and from there into `talos
//! run --transcript <path>` and `coding_eval` (`CODING_EVAL_TRANSCRIPTS`).
//! Writing is **best-effort**: a filesystem failure at any point silently
//! disables the writer for the rest of the run — it can never change a run's outcome, its [`crate::engine::RunStats`],
//! or the messages sent to the model. Timestamps are observational only: they
//! read `std::time::SystemTime`/`std::time::Instant` directly, never the
//! injected [`crate::time::Clock`] (routing them through the clock would
//! change what the loop *does*, not just what it reports — see the
//! clock-discrimination tests in `engine.rs`).
//!
//! ## Event kinds
//!
//! One JSON object per line, tagged by an `"event"` key (see [`EVENT_KINDS`]).
//! Every line also carries `"ts"` (an RFC 3339 UTC second-resolution
//! timestamp, `YYYY-MM-DDTHH:MM:SSZ`, via [`crate::time::format_rfc3339`]) and
//! `"elapsed_ms"` (milliseconds since [`TranscriptWriter::open`], as a u64).
//!
//! A transcript file may hold several **run blocks** back to back (append
//! mode — the same path can be reused across a crash-resume). Each block
//! starts with a `run_start` line; a reader splits blocks on that line. A
//! block is **complete** iff its last line is `run_end` — a block with no
//! trailing `run_end` means the writing process was killed (e.g. a worker
//! hard-timeout) or the writer disabled itself on a failure partway through.
//!
//! - **`run_start`** — emitted once per invocation, before the first
//!   iteration. Fields: `transcript_version` (this module's
//!   [`TRANSCRIPT_VERSION`]), `harness_version` (`CARGO_PKG_VERSION`),
//!   `label` (the [`TranscriptConfig::label`] verbatim), `run_id` (the
//!   persisted run id, or `null` for the no-persistence [`crate::engine::run`]
//!   path), `backend_settings` (the SAME structured
//!   [`crate::run_record::BackendSettings`] value stamped on the record —
//!   `kind`, `model`, `think`, `num_ctx`, `num_ctx_source`, `max_tokens`,
//!   `max_tokens_source` of the backend the run was CONSTRUCTED with, where
//!   `max_tokens`/`max_tokens_source` are the turn-1 output-cap resolution
//!   and its provenance (`"explicit"`/`"table"`/`"derived"`/`"clamped"`/`"fallback"`);
//!   `null` for the no-persistence
//!   [`crate::engine::run`] path — additive when it landed, and now simply
//!   part of the v2 wire), `resume` (true whenever the pass re-enters an
//!   existing record (resume Crash/FreshContext, `resume_continue`, and
//!   `run_turn` after the first turn)), `continuation` (a top-level key
//!   present ONLY on a [`crate::engine::resume_continue`] pass, ABSENT on
//!   every other entry point: an object with exactly `message` (the
//!   caller's message verbatim), `prior_disposition` (the serialized
//!   terminal [`crate::run_record::Disposition`] the run was woken from),
//!   `assembly` (`"coalesced"` or `"new_user_message"`) and
//!   `reconciled_tool_calls` (synthetic tool results crash-tail
//!   reconciliation added, `0` when none)), `tree_baseline` (the
//!   serialized [`crate::exec::TreeObservation`] the leg-3 precondition
//!   compares against, with `porcelain` capped for rendering and its
//!   untruncated `porcelain_chars` count alongside), `system` (the exact
//!   rendered system prompt), `tools` (the exact tool-schema array), `messages`
//!   (the full starting [`crate::model::Message`] history — for `Crash` this
//!   is the reconciled history, for `FreshContext` the fresh task seed), and
//!   `config` (an object with exactly `max_iterations`, `max_tokens` (the
//!   EFFECTIVE turn-1 cap: the `--max-tokens` override verbatim when one was
//!   flagged, else the backend's construction-time
//!   [`crate::model::ModelBackend::output_cap`] resolution — identical to
//!   iteration 1's cap by construction; the per-iteration value rides each
//!   `model_request`), `max_tokens_source` (`"explicit"` when overridden,
//!   else the [`crate::model::MaxTokensSource::as_str`] of that same
//!   resolution: `"explicit"`/`"table"`/`"derived"`/`"clamped"`/`"fallback"`;
//!   on an Ollama run a per-iteration `max_tokens` of exactly 131072 means
//!   the clamp was active, and the pre-clamp value is
//!   `num_ctx - prompt_tokens - 16384`), `mode`
//!   — `"answer"` when the run has an answer schema configured, `"build"`
//!   otherwise, so an audit can select answer runs without inspecting the
//!   schema — `change_observer` (the configured
//!   [`crate::exec::ChangeObserver::label`]: `"git"` by default, `"custom"`
//!   or a provider's own label otherwise), `checks` — the check command
//!   display string, or `null` —
//!   `answer_schema` (the compiled answer-mode result schema VERBATIM, so a
//!   reader can re-verify any `finish(answer)` verdict off the record; `null`
//!   in build mode), `wall_clock_secs`, `token_budget` (the per-invocation
//!   token arm, in billed tokens; `0` = unbounded — the per-invocation-arm
//!   evidence on resumes too, since `run_start` is emitted once per
//!   invocation), `static_tree_k`, `max_nudges`,
//!   `max_retries`, `compact_threshold_pct` (the RESOLVED in-run compaction
//!   trigger threshold in force for the run — the percent of the advertised
//!   context window at which the previous turn's raw prompt triggers
//!   compaction; `0` = disabled; the compiled default is
//!   [`crate::engine::COMPACT_THRESHOLD_PCT`]. This is how an A/B experiment
//!   proves its two arms really differ rather than assuming it).
//!
//!   ```json
//!   {"event":"run_start","ts":"2026-09-15T02:00:00Z","elapsed_ms":0,
//!    "transcript_version":6,"harness_version":"0.10.0","label":"claude-sonnet-5",
//!    "run_id":"task-42:1",
//!    "backend_settings":{"kind":"Anthropic","model":"claude-sonnet-5","think":null,"num_ctx":null,"num_ctx_source":null,"max_tokens":128000,"max_tokens_source":"table"},
//!    "resume":false,
//!    "tree_baseline":{"Observed":{"porcelain":"","porcelain_chars":0,"head":"abc123"}},
//!    "system":"You are an autonomous coding agent...","tools":[{"name":"echo","...":"..."}],
//!    "messages":[{"User":{"content":[{"Text":"do the task"}]}}],
//!    "config":{"max_iterations":10,"max_tokens":128000,"max_tokens_source":"table","mode":"build",
//!              "change_observer":"git","checks":"cargo test","answer_schema":null,
//!              "wall_clock_secs":0,"token_budget":0,"static_tree_k":3,"max_nudges":2,"max_retries":3,
//!              "compact_threshold_pct":90}}
//!   ```
//!
//! - **`memory_slice`** — legacy transcript event kind retained in
//!   [`EVENT_KINDS`] for historical transcript compatibility. Emitted with
//!   `items`, `chars`, `degraded`, `source`, `memory_tools`,
//!   `memory_tools_dropped`, and optional `kb_session_id`.
//!
//!   ```json
//!   {"event":"memory_slice","ts":"2026-09-15T02:00:00Z","elapsed_ms":0,
//!    "items":2,"chars":137,"degraded":null,"source":"kb@host/project",
//!    "memory_tools":["kb_search"],"memory_tools_dropped":[]}
//!   ```
//!
//! - **`memory_advice`** — emitted once per non-`None` memory decision on a
//!   dispatched non-finish tool call, immediately after the decision and
//!   BEFORE that call's `tool_result` (and before the tool is invoked).
//!   Fields: exactly `iteration`, `call_id`, `tool` (the tool name),
//!   `entry_id`, `advised` (what the memory advised: `"annotate"` or
//!   `"deny_once"`), `mode_applied` (what the engine applied:
//!   `"annotate"`, `"deny_once"` or `"suppressed"`) and `reason` (why:
//!   `"as_advised"`, `"mode_ceiling"`, `"entry_already_denied"`,
//!   `"deny_cap_reached"`, `"blank_advice"` or `"retry_of_denied"`). A
//!   `deny_once` call's `tool_result` carries the deny message, `is_error:
//!   true`, `offload_path: null` and `duration_ms: 0`; an `annotate` call's
//!   `tool_result.content` ends with the `[KB memory] …` annotation block.
//!
//!   ```json
//!   {"event":"memory_advice","ts":"2026-09-15T02:00:02Z","elapsed_ms":2004,
//!    "iteration":1,"call_id":"c1","tool":"bash","entry_id":"kb-1",
//!    "advised":"deny_once","mode_applied":"deny_once","reason":"as_advised"}
//!   ```
//!
//! - **`belief_check`** — `memory_mode` `"belief-check"` only: emitted once
//!   per checked model turn (a turn with at least one non-finish call, on an
//!   active memory that supports the check), after that turn's
//!   `model_response` (and `belief_check_outcome`, when one is due) and
//!   BEFORE that turn's first `memory_advice` or `tool_result`. Fields:
//!   exactly `iteration` (u32), `entry_id` (string or `null`: the top
//!   match's entry; `null` when there is no response or no match), `score`
//!   (f64 or `null`, same nullability as `entry_id`), `threshold` (f64 or
//!   `null`: the server's threshold; `null` iff there is no response),
//!   `matcher_version` (string or `null`: the server's integer as a decimal
//!   string such as `"1"`; `null` iff there is no response), `injected`
//!   (bool), `suppressed_reason` (`null` iff `injected`, else one of
//!   `"below_threshold"`, `"window"`, `"timeout"`, `"error"` or
//!   `"kb_reason"`), `kb_reason` (string or `null`: the server's reason iff
//!   `suppressed_reason` is `"kb_reason"`), `suppressed_calls` (u32: calls
//!   not executed; 0 unless injected), `suppressed_call_ids` (array of
//!   string: their ids in turn order; `[]` unless injected), `candidates`
//!   and `scored` (u32 or `null`: copied from the response; `null` iff there
//!   is no response; `scored < candidates` is a partial check). On a
//!   `timeout` or `error` every response-derived field is `null`. The KB's
//!   own timeout appears as `suppressed_reason` `"kb_reason"` with
//!   `kb_reason` `"timeout"`, while the client-side 2s bound appears as
//!   `suppressed_reason` `"timeout"`. On an injected turn NONE of the turn's
//!   calls runs (a `finish` in the batch included): each gets a normal
//!   `tool_result` with `is_error: true`, `offload_path: null`,
//!   `duration_ms: 0` and content starting with
//!   `"[KB belief-check] This call was not executed. "`, then the corrected
//!   fact and ` (kb: <entry_id>)`.
//!
//!   ```json
//!   {"event":"belief_check","ts":"2026-09-15T02:00:02Z","elapsed_ms":2004,
//!    "iteration":1,"entry_id":"kb-00101","score":0.9132,"threshold":0.85,
//!    "matcher_version":"1","injected":true,"suppressed_reason":null,
//!    "kb_reason":null,"suppressed_calls":1,"suppressed_call_ids":["c1"],
//!    "candidates":3,"scored":3}
//!   ```
//!
//! - **`belief_check_outcome`** — exactly one per injected `belief_check`.
//!   Emitted right after the NEXT successful model turn's `model_response`
//!   (before that turn's own `belief_check`, `memory_advice` and
//!   `tool_result` events), or — when the loop invocation ends before
//!   another turn — just before `run_end`. Fields: exactly `iteration` (u32:
//!   the injection's iteration), `entry_id` (string: the injected entry) and
//!   `next_action_changed` (bool or `null`): `true` iff the next turn's set
//!   of non-finish calls (name plus canonical input hash, order- and
//!   duplicate-insensitive) differs from the suppressed set; `null` when the
//!   run ended before another turn. `next_action_changed` is true when the
//!   next turn's non-finish calls differ, including when it has none; it
//!   does not establish that the correction was right.
//!
//!   ```json
//!   {"event":"belief_check_outcome","ts":"2026-09-15T02:00:04Z",
//!    "elapsed_ms":4000,"iteration":1,"entry_id":"kb-00101",
//!    "next_action_changed":true}
//!   ```
//!
//! - **`mcp_connected`** — emitted once per connected MCP server (see
//!   [`crate::mcp`] and [`crate::engine::RunConfig::with_mcp_reports`]),
//!   after `run_start` (and `memory_slice`, when present), on EVERY loop
//!   invocation including a resume, in report order. Fields: exactly `name`,
//!   `tools` (the registered tool names in server listing order),
//!   `protocol_version`, `server_name` and `server_version` (string or
//!   `null`), `auth` (`"bearer"` or `"none"` — never the token), `connect_ms`
//!   and `unregistered` (the reported tool names that are missing from the
//!   registry or are not MCP tools; `[]` when healthy — a runtime tripwire).
//!
//!   ```json
//!   {"event":"mcp_connected","ts":"2026-09-15T02:00:00Z","elapsed_ms":0,
//!    "name":"docs","tools":["search"],"protocol_version":"2025-11-25",
//!    "server_name":"docs-server","server_version":"1.0","auth":"bearer",
//!    "connect_ms":42,"unregistered":[]}
//!   ```
//!
//! - **`mcp_connect_failed`** — emitted once per MCP server whose connect or
//!   registration failed (the run proceeds without its tools), alongside the
//!   `mcp_connected` lines in report order. Fields: exactly `name`, `error`
//!   (the [`crate::mcp::McpError`] Display, bearer token redacted),
//!   `error_kind` ([`crate::mcp::McpError::kind`]), `http_status` (integer or
//!   `null`), `auth` and `connect_ms`.
//!
//!   ```json
//!   {"event":"mcp_connect_failed","ts":"2026-09-15T02:00:00Z","elapsed_ms":0,
//!    "name":"docs","error":"HTTP 401: unauthorized","error_kind":"http_status",
//!    "http_status":401,"auth":"none","connect_ms":3}
//!   ```
//!
//! - **`compaction`** — emitted at the top of a pass whose previous-turn raw
//!   prompt (`input + cache_read + cache_write` tokens) reached the run's
//!   configured compaction threshold
//!   (`run_start.config.compact_threshold_pct`, the compiled default being
//!   [`crate::engine::COMPACT_THRESHOLD_PCT`]) percent of the backend's
//!   advertised context limit (the percentage leg), OR the cap the next turn
//!   would get fell below `crate::engine::COMPACT_OUTPUT_HEADROOM_TOKENS` on
//!   a `derived`/`clamped` resolution (the headroom leg; see
//!   [`crate::engine::resolve_compact_trigger`]) — `"threshold"` is reported
//!   when both legs fire; `reserve` is the cap this pass sends; the headroom
//!   leg fires on its MAGNITUDE, never by adding it to the prompt — and once
//!   from the `BackendError::ContextLengthExceeded` interception (same payload,
//!   different `trigger`). Fields: `iteration` (the pass the compaction
//!   precedes, 1-based), `trigger` (`"threshold"` — the top-of-pass
//!   percentage predicate; `"headroom"` — the top-of-pass derived-cap rule;
//!   or `"context_length_exceeded"` — the error-path
//!   interception; the branch taken is a first-class recorded value, not
//!   reconstructed from adjacent events), `limit`, `raw_prompt_tokens`,
//!   `reserve`, `threshold_pct` (the RESOLVED threshold the run was
//!   configured with — the same value `run_start.config.compact_threshold_pct`
//!   carries), `tier` (1 = reasoning tail-truncated only,
//!   2 = at least one tool-result payload elided), `elided` (an array of
//!   `{call_id, tool_name, offload_path}` — one entry per elided result, in
//!   history order, with `images_dropped` and `documents_dropped` only when their counts are greater than
//!   zero; image bytes are discarded, and only text is offloaded),
//!   `orphan_tool_results`, `orphan_tool_calls` (runtime
//!   tripwires, 0 expected), `reasoning_blocks_truncated`,
//!   `reasoning_chars_dropped`, `prompt_tokens_before` (the raw prompt the
//!   trigger fired on — the same value as `raw_prompt_tokens`, recorded so
//!   the trigger numbers and the reclaim computation read one field set),
//!   `message_count_before`, `block_count_before`, `message_count_after`,
//!   `block_count_after` (the same per-message content-length sums
//!   `model_request` records; a compaction mutates blocks in place, so the
//!   counts are equal before and after). A tier-0 walk (nothing changed) is
//!   SILENT: no event is emitted, so a run whose prompt stays over the
//!   threshold with nothing older than the retention window emits no
//!   compaction event per pass. The cache-rewrite cost measurement
//!   (design 08) lives here in the JSONL: read the
//!   `model_response.usage.cache_read_tokens` of the turn immediately
//!   following each `compaction` event — a drop to ~0 is a full prefix
//!   rewrite.
//!
//!   ```json
//!   {"event":"compaction","ts":"2026-09-15T02:00:05Z","elapsed_ms":5001,
//!    "iteration":42,"trigger":"threshold","limit":262144,"raw_prompt_tokens":230000,
//!    "reserve":16384,"threshold_pct":90,"tier":2,
//!    "elided":[{"call_id":"c17","tool_name":"read_file","offload_path":"/…/offload-0007.txt"}],
//!    "orphan_tool_results":0,"orphan_tool_calls":0,
//!    "reasoning_blocks_truncated":31,"reasoning_chars_dropped":412800,
//!    "prompt_tokens_before":230000,"message_count_before":83,"block_count_before":197,
//!    "message_count_after":83,"block_count_after":197}
//!   ```
//!
//! - **`model_request`** — emitted once per logical iteration, right after
//!   `stats.iterations` is incremented and before the retry loop; NOT
//!   re-emitted per retry. Fields: `iteration` (1-based), `message_count`
//!   (`messages.len()` at send time), `block_count` (total content blocks
//!   summed across those messages), `max_tokens` (the EXACT
//!   `req.params.max_tokens` sent that iteration — the per-turn cap, which
//!   on the derived lane moves as the prompt grows), `compact_trigger`
//!   (`"threshold"` / `"headroom"` / `"context_length_exceeded"` / `null`: the
//!   rule this pass's top-of-pass compaction resolved, `null` when compaction
//!   is disabled or the pass has no advertised limit or no measured prompt;
//!   present even when the walk changed nothing, since a tier-0 walk emits no
//!   `compaction` event — the event's `trigger` is the join key, and per-leg
//!   rewrite cost is read as the following
//!   `model_response.usage.cache_read_tokens`), `images`
//!   (`{count, base64_chars, delivered}`, omitted when count is zero). Image
//!   counts and base64 character totals cover all tool-result attachments in
//!   outgoing history; `delivered` is `backend.accepts_images()`. No image
//!   payload is logged. Deliberately lean — it
//!   does not re-dump history; a reader reconstructs it (see
//!   "Reconstruction" below).
//!
//!   ```json
//!   {"event":"model_request","ts":"2026-09-15T02:00:00Z","elapsed_ms":1,
//!    "iteration":1,"message_count":1,"block_count":1,"max_tokens":128000,
//!    "compact_trigger":null}
//!   ```
//!
//! - **`backend_error`** — emitted for every failed draw in the retry loop.
//!   Fields: `iteration`,
//!   `attempt` (0-based index of this failed call within the iteration),
//!   `retryable`, `will_retry` (retryable with attempts available and no stop requested),
//!   `error` (`Display`), `error_debug` (`Debug` — carries `Protocol`'s `raw`/
//!   `kind`/`retry_after`), `latency_ms` (this failed call only),
//!   `retry_delay_ms` (the computed backoff delay in ms when `will_retry`,
//!   else `null`). Cancellation reported by the draw sets both retry flags
//!   to false and uses sanitized error fields without partial content.
//!   A stop before the draw emits no error for that draw.
//!
//!   ```json
//!   {"event":"backend_error","ts":"2026-09-15T02:00:01Z","elapsed_ms":1002,
//!    "iteration":1,"attempt":0,"retryable":true,"will_retry":true,
//!    "error":"transient backend failure (Network; retry_after=None)",
//!    "error_debug":"Transient { kind: Network, retry_after: None }",
//!    "latency_ms":5,"retry_delay_ms":500}
//!   ```
//!
//! - **`model_response`** — emitted for a successful turn, BEFORE it is
//!   consumed into `messages`. Fields: `iteration`, `attempts` (total
//!   `backend.turn` calls this iteration, successful one included),
//!   `latency_ms` (the successful call only), `stop_reason`
//!   ([`crate::model::StopReason`], externally tagged), `usage`
//!   ([`crate::model::Usage`]), `content` (the full
//!   `Vec<`[`crate::model::ContentBlock`]`>`, tool-call inputs verbatim),
//!   `cache_miss_reason` (an externally tagged
//!   [`crate::model::CacheMissReason`], `null` when the provider sent no
//!   diagnostics or the comparison was still pending), and `cache_diagnostics`
//!   (the raw response `diagnostics` value verbatim, `null` when the provider
//!   sent none — the raw evidence behind `cache_miss_reason`).
//!
//!   ```json
//!   {"event":"model_response","ts":"2026-09-15T02:00:02Z","elapsed_ms":2003,
//!    "iteration":1,"attempts":1,"latency_ms":998,"stop_reason":"ToolUse",
//!    "usage":{"input_tokens":100,"output_tokens":20,"cache_read_tokens":null,
//!             "cache_write_tokens":null,"reasoning_tokens":null},
//!    "content":[{"ToolCall":{"id":"c1","name":"echo","input":{"i":1}}}],
//!    "cache_miss_reason":null,
//!    "cache_diagnostics":null}
//!   ```
//!
//! - **`tool_result`** — emitted once per executed call, in call order, after
//!   the result is produced. Fields: `iteration`, `call_id`, `tool_name`,
//!   `is_error`, `content` (exactly the string fed back as the
//!   [`crate::model::UserBlock::ToolResult`]'s `content`), `offload_path`
//!   (always present — the offload path display string for calls routed
//!   through [`crate::tool::ToolRegistry::invoke`], `null` for finish-routed
//!   calls), `duration_ms`, `images` (`[{media_type, base64_chars}]`, present
//!   only when non-empty; metadata only, never the base64 data). Attachments
//!   and documents are not reconstructible: readers set both attachment lists empty. ONLY for
//!   a call routed through the harness's
//!   finish-acceptance path does it ALSO carry `finish_accepted`,
//!   `finish_verification` (the [`crate::exec::CheckReport`], or `null` when
//!   no checks ran), `finish_change` (the
//!   [`crate::exec::ChangeEvidence`], or `null` when the call returned before
//!   observing the tree), `tree_current` (the
//!   [`crate::exec::TreeObservation`] that evidence was classified from, or
//!   `null`), `finish_answer` (answer mode's branch discriminator) and
//!   `finish_rejection` (WHY a well-formed claim was not accepted) — those
//!   keys are absent on every other `tool_result`, including a
//!   second `finish` in the same batch (which executes as a plain tool call).
//!
//!   `finish_rejection` is `null` when the claim was accepted (and on a
//!   MALFORMED claim, which is reported through `finish_accepted: false`
//!   plus the fed-back content instead). Otherwise it is exactly one of
//!   `"no_change"` (a `done` on an unchanged tree), `"already_satisfied_checks"`
//!   (an `already_satisfied` on a red gate), `"schema_invalid"` (a
//!   `finish(answer)` whose `result` failed schema validation),
//!   `"modified_workspace"` (a `finish(answer)` whose `result` validated but
//!   whose tree CHANGED since the run started — answer mode's inverted leg-3
//!   precondition) or `"wrong_mode_disposition"` (a build-mode `done` /
//!   `already_satisfied` claimed on an answer-mode run). It pairs with
//!   `finish_accepted: false`, and two zero-row audit queries on an answer
//!   run depend on it — see the `crates/talos/src/main.rs` module doc.
//!
//!   `finish_answer` is `null` for every non-`answer` claim — INCLUDING a
//!   build-mode `finish(answer)`, which parses as an unrecognized disposition
//!   and never reaches the answer path. On an `answer` claim it is
//!   `{"branch": ..., "errors": [..], "raw": ...}`, where `branch` is one of
//!   `"missing_result"` (no `result` key was supplied), `"invalid"` (a
//!   `result` was supplied and failed schema validation) or `"valid"` (it
//!   validated) — or `"invalid_coerced"` / `"valid_coerced"` when the
//!   `result` arrived as JSON TEXT (some backends flatten object parameters
//!   to strings) and was parsed before validation; the verdict is then about
//!   the parsed value. `branch` reports the SCHEMA verdict ONLY: a `"valid"` claim
//!   can still have been rejected by the inverted tree precondition, in which
//!   case `finish_accepted` is `false` and `finish_rejection` is
//!   `"modified_workspace"`. `errors` holds the SAME bounded error list the
//!   model was shown and is empty on every branch but `"invalid"`.
//!   `raw` is `null` on `"missing_result"` / `"valid"` / `"valid_coerced"`
//!   and the bounded PRE-COERCION payload string — the `result` exactly as
//!   delivered by the backend, serialized and truncated to the same 4,000-char
//!   bound as the fed-back error content — on `"invalid"` /
//!   `"invalid_coerced"`, so a reader can tell WHAT ARRIVED (`raw`) from
//!   WHAT THE COERCER DID (`branch`).
//!
//!   ```json
//!   {"event":"tool_result","ts":"2026-09-15T02:00:02Z","elapsed_ms":2004,
//!    "iteration":1,"call_id":"c1","tool_name":"echo","is_error":false,
//!    "content":"{\"i\":1}","offload_path":null,"duration_ms":0}
//!   {"event":"tool_result","ts":"2026-09-15T02:00:03Z","elapsed_ms":3000,
//!    "iteration":2,"call_id":"c2","tool_name":"finish","is_error":true,
//!    "content":"finish(done) rejected: verification failed","offload_path":null,
//!    "duration_ms":12,"finish_accepted":false,
//!    "finish_verification":{"passed":false,"excerpt":"FAIL_DETAIL","exit_code":3,"offload_path":null},
//!    "finish_change":null,"tree_current":null,"finish_answer":null}
//!   ```
//!
//! - **`harness_message`** — emitted for every finish-recovery nudge
//!   injection. Fields: `iteration`, `kind` (`"nudge"` today — any future
//!   harness-injected user-lane message gets a new `kind`, documented here,
//!   plus its own reconstruction-test script), `placement`
//!   (`"new_user_message"` at the stop-terminal nudge site, where a fresh
//!   `Message::User` is pushed; `"appended_to_tool_results"` at the
//!   green-static nudge site, where a `UserBlock::Text` is appended to the
//!   existing tool-results `Message::User`), `text` (the exact injected
//!   string), `last_gate_green` (`true` iff the nudge was armed by a green
//!   gate, i.e. `armed_by == "gate_green"` — the green-gate leg of the
//!   runtime tripwire; `false` on the work-observed leg),
//!   `iters_since_tree_change`, `static_tree_k`, `nudge_number` (1-based),
//!   `max_nudges`, plus the additive keys `armed_by` (`"gate_green"` when a
//!   green gate armed the nudge, `"work_observed"` when only the latched
//!   `tree_dirty` fact did — the gate was never verified green in-loop) and
//!   `tree_dirty` (the latched latch value at emit time; `false` at the
//!   green-static site, whose guard already implies a green gate).
//!
//!   ```json
//!   {"event":"harness_message","ts":"2026-09-15T02:00:05Z","elapsed_ms":5000,
//!    "iteration":4,"kind":"nudge","placement":"appended_to_tool_results",
//!    "text":"You have not called finish...","last_gate_green":true,
//!    "iters_since_tree_change":3,"static_tree_k":3,"nudge_number":1,"max_nudges":2,
//!    "armed_by":"gate_green","tree_dirty":false}
//!   ```
//!
//! - **`iteration_end`** — emitted immediately before the wall-clock breach
//!   check, so exactly once for each iteration that reaches end-of-iteration
//!   bookkeeping (NOT emitted for iterations that return earlier — finish,
//!   the recovery terminals, the stop terminal, a backend error — nor for the
//!   `continue`d stop-site nudge iteration). Fields: `iteration`, `mutated`,
//!   `last_gate_green`, `tree_dirty`, `iters_since_tree_change`,
//!   `nudges_fired`. Reads no clock.
//!
//!   ```json
//!   {"event":"iteration_end","ts":"2026-09-15T02:00:03Z","elapsed_ms":3001,
//!    "iteration":1,"mutated":false,"last_gate_green":false,"tree_dirty":false,
//!    "iters_since_tree_change":1,"nudges_fired":0}
//!   ```
//!
//! - **`run_end`** — emitted exactly once per invocation, on every exit path
//!   including a `?`-propagated [`crate::store::StoreError`]. Fields:
//!   `outcome` (one of `"Finished"` | `"StoppedWithoutFinish"` |
//!   `"MaxIterations"` | `"BudgetExhausted"` | `"Cancelled"` | `"BackendError"` — matching
//!   talos's `outcome_str` byte for byte — or `"StoreError"`, transcript-only),
//!   `disposition` (the [`crate::run_record::Disposition`] for `Finished`,
//!   `null` otherwise), `detail` (the `BudgetExhausted` summary /
//!   `BackendError`'s `Display` / `StoreError`'s `Display`, `null` otherwise),
//!   `stats` (an object with `iterations`, `input_tokens`, `output_tokens`,
//!   `cache_read_tokens`, `cache_write_tokens`, `gates_green_at_exit`,
//!   `nudges_fired`, `tree_dirty`, `iters_since_tree_change_at_exit`,
//!   `peak_iters_since_tree_change`, `mutating_iters`, `bash_calls_ok`,
//!   `edit_file_calls_ok`, `no_change_rejections`,
//!   `already_satisfied_check_rejections`, `answer_schema_rejections`,
//!   `modified_workspace_rejections`, `last_answer_schema_rejection_raw`,
//!   `answer_schema_rejection_streak_peak`,
//!   `answer_schema_rejection_streak_resets`,
//!   `tree_baseline_unobservable`,
//!   `compactions`, `highest_compaction_tier`, `compaction_tokens_reclaimed`,
//!   `tool_results_elided`, `tool_images_dropped` (attachments discarded by
//!   tier-2 compaction), `compaction_elided_rereads`,
//!   `compaction_repeated_calls`, `compaction_orphan_tool_results`,
//!   `compaction_pre_reasoning_chars_sum`, `compaction_pre_reasoning_turns`,
//!   `post_compaction_reasoning_chars`, `memory_annotations`,
//!   `memory_denies`, `memory_kb_tool_calls`, `memory_deny_overrides`,
//!   `memory_degraded` (a string or `null`), `mcp_tool_calls`,
//!   `mcp_tool_call_errors`, `memory_events_sent`, `memory_events_failed`,
//!   `memory_events_capped`, `memory_digests_sent`,
//!   `memory_digests_failed`, `cache_miss_model_changed`,
//!   `cache_miss_system_changed`, `cache_miss_tools_changed`,
//!   `cache_miss_messages_changed`, `cache_miss_other`,
//!   `cache_missed_input_tokens` — matching
//!   `render_run_end_stats` byte-for-byte in key set; then
//!   `memory_belief_eligible_turns`, `memory_belief_checks`,
//!   `memory_belief_injections`, `memory_belief_suppressed_calls`,
//!   `memory_belief_timeouts`, `memory_belief_errors`,
//!   `memory_belief_actions_changed` and `memory_belief_wait_ms`, present
//!   ONLY when `run_start.config.memory_mode` is `"belief-check"`; absent, not
//!   zero, in every other mode).
//!   `wall_clock` is intentionally omitted — the
//!   caller (`run`/`run_persisted`/`resume`) sets `stats.wall_clock` only
//!   AFTER `run_loop_impl` (and therefore this event) returns.
//!
//!   The finish-recovery terminal appears as `outcome: "Finished"` with
//!   `disposition: {"Failed":{"mode":"FinishDiscipline","summary":"..."}}`.
//!   The truncated terminal appears as `outcome:"Finished"` with
//!   `disposition:{"Failed":{"mode":"Truncated",...}}`.
//!
//!   ```json
//!   {"event":"run_end","ts":"2026-09-15T02:00:10Z","elapsed_ms":10000,
//!    "outcome":"Finished",
//!    "disposition":{"Done":{"summary":"ok","verification":"NoChecksConfigured",
//!                            "change":"TreeChanged"}},
//!    "detail":null,
//!    "stats":{"iterations":1,"input_tokens":0,"output_tokens":0,
//!             "cache_read_tokens":0,"cache_write_tokens":0,"gates_green_at_exit":false,
//!             "nudges_fired":0,"tree_dirty":false,"iters_since_tree_change_at_exit":0,
//!             "peak_iters_since_tree_change":0,"mutating_iters":0,"bash_calls_ok":0,
//!             "edit_file_calls_ok":0,"no_change_rejections":0,
//!             "already_satisfied_check_rejections":0,"answer_schema_rejections":0,
//!             "modified_workspace_rejections":0,
//!             "last_answer_schema_rejection_raw":null,
//!             "answer_schema_rejection_streak_peak":0,
//!             "answer_schema_rejection_streak_resets":0,
//!             "tree_baseline_unobservable":false,
//!             "compactions":0,"highest_compaction_tier":0,"compaction_tokens_reclaimed":0,
//!             "tool_results_elided":0,"compaction_elided_rereads":0,
//!             "compaction_repeated_calls":0,"compaction_orphan_tool_results":0,
//!             "compaction_pre_reasoning_chars_sum":0,"compaction_pre_reasoning_turns":0,
//!             "post_compaction_reasoning_chars":[],
//!             "memory_annotations":0,"memory_denies":0,"memory_kb_tool_calls":0,
//!             "memory_deny_overrides":0,"memory_degraded":null,
//!             "mcp_tool_calls":0,"mcp_tool_call_errors":0,
//!             "memory_events_sent":0,"memory_events_failed":0,
//!             "memory_events_capped":0,"memory_digests_sent":0,
//!             "memory_digests_failed":0,
//!             "cache_miss_model_changed":0,"cache_miss_system_changed":0,
//!             "cache_miss_tools_changed":0,"cache_miss_messages_changed":0,
//!             "cache_miss_other":0,"cache_missed_input_tokens":0}}
//!   ```
//!
//! - **`contract_violation`** — emitted when a runtime invariant the type
//!   system cannot enforce is broken. Terminal audits run at the same choke
//!   point as `run_end` and carry `kind`, `run_id` (or `null`), plus
//!   kind-specific evidence. Image audits run mid-loop at the tool-result
//!   feed-back point and carry `kind` plus the fields listed below; they
//!   drop the offending attachments without terminating the run. The five
//!   `kind` values:
//!
//!   - `"done_with_unchanged_tree"` — the leg-3 invariant: a
//!     `Disposition::Done` reached the terminal carrying
//!     [`crate::exec::ChangeEvidence::TreeUnchanged`]. Carries `change`.
//!   - `"answer_without_schema"` — a `Disposition::Answer` reached the
//!     terminal on a run with NO answer schema configured, so nothing could
//!     have validated its `result`. Carries an empty `errors` array.
//!   - `"answer_result_fails_schema"` — a `Disposition::Answer` reached the
//!     terminal carrying a `result` that does not validate against the run's
//!     configured schema. Carries the non-empty `errors` array from
//!     re-running that validation at the choke point.
//!
//!   - `"error_result_with_images"` — an error tool result carried images.
//!     Carries `call_id`, `tool_name`, `image_count`; all images are dropped.
//!   - `"invalid_tool_image"` — an attachment has an unsupported media type
//!     or undecodable base64. Carries `call_id`, `media_type`; that image
//!     is dropped. Neither image-audit kind carries `run_id` or image data.
//!
//! - **`budget_breach`** — emitted from the wall-clock breach site (top of a
//!   loop iteration, or the post-loop evaluation) BEFORE the terminal
//!   persistence write, exactly once per breach, on the persisted and
//!   non-persisted paths alike. Records the decision's inputs so a breach is
//!   queryable from the transcript alone. The event carries BOTH budget
//!   variants under the same tag, identified by its field set and by
//!   `run_end.detail` (no `budget` discriminator key is added):
//!
//!   - **wall-clock variant** — fields: `armed_secs` (the run's
//!     `config.wall_clock_secs` — the sentinel `0` never reaches this event,
//!     since an unbounded budget never breaches), `elapsed_secs` (the SAME
//!     `duration_since(loop_start).as_secs()` value the breach predicate
//!     just compared — the loop's own decision input, never a fresh writer
//!     timestamp), `iteration` (`stats.iterations` at the breach site — the
//!     number of COMPLETED iterations; a top-of-iteration breach therefore
//!     reports the count before the pass that would have started).
//!   - **token variant** — emitted from the token breach consults (the same
//!     top-of-loop and post-loop placements, immediately AFTER the
//!     wall-clock consult). Fields: `armed_tokens` (the run's
//!     `config.token_budget` — the sentinel `0` never reaches this event
//!     either, since an unbounded budget never breaches),
//!     `consumed_tokens` (the SAME whole-run `budget_consumed_now(...).tokens`
//!     value the breach predicate just compared — carried-over
//!     `budgets.consumed` plus this invocation's accumulation, never a fresh
//!     writer timestamp), `iteration` (the same completed-iteration count).
//!
//!   A run carries at most one `budget_breach` line: the breach is terminal
//!   for EITHER variant. When both budgets breach simultaneously the
//!   wall-clock consult runs first, so the emitted line is the wall-clock
//!   variant — the token consult never runs.
//!
//!   ```json
//!   {"event":"budget_breach","ts":"2026-09-15T02:25:00Z","elapsed_ms":1500000,
//!    "armed_secs":1500,"elapsed_secs":1500,"iteration":41}
//!   {"event":"budget_breach","ts":"2026-09-15T02:25:00Z","elapsed_ms":1500000,
//!    "armed_tokens":200000,"consumed_tokens":200000,"iteration":41}
//!   ```
//!
//! Image-bearing `tool_result` events additionally contain `images`: an array
//! of `{media_type, base64_chars}` metadata, omitted when empty. Image bytes
//! never appear in the transcript.
//!
//! ## Nested shapes (externally tagged serde)
//!
//! - `stop_reason`: `"ToolUse"` (unit variant) or `{"Other":".."}` (newtype).
//! - `content` blocks: `{"Text":".."}`, `{"Reasoning":{"text":"..","opaque":".."}}`,
//!   `{"ToolCall":{"id":"..","name":"..","input":{}}}`.
//! - `messages`: `{"User":{"content":[{"ToolResult":{"call_id":"..","content":"..","is_error":false}}]}}`
//!   or `{"Assistant":{"content":[...]}}`.
//! - `disposition`: `{"Done":{"summary":"..","verification":"NoChecksConfigured",
//!   "change":"TreeChanged"}}` or `{..,"Checks":{"passed":true,"excerpt":"..",
//!   "exit_code":0,"offload_path":null,"duration":{"secs":1,"nanos":0}}}`;
//!   `{"AlreadySatisfied":{"reason":"..","verification":"NoChecksConfigured",
//!   "change":"TreeUnchanged"}}`.
//! - `change`: `"TreeChanged"` / `"TreeUnchanged"` (unit variants) or
//!   `{"Unobservable":{"reason":".."}}`.
//!
//! `ToolResult` image attachments are not reconstructible from this transcript.
//! Checkpoints carry images; transcript readers set `images: []`.
//! Object key order within a line is unspecified.
//!
//! ## Reconstruction contract
//!
//! The text message history is reconstructible from one run block using only
//! `run_start.messages` + `model_response` + `tool_result` +
//! `harness_message` + `compaction` (a reader ignores `model_request`,
//! `backend_error`, `iteration_end`, `memory_slice`, `memory_advice`,
//! `belief_check` and `belief_check_outcome`):
//!
//! 1. Start from `run_start.messages`.
//! 2. On `model_response`, push `Message::Assistant { content }`.
//! 3. On `tool_result`, append a `UserBlock::ToolResult { call_id, content,
//!    is_error, images: Vec::new(), documents: Vec::new() }` to a pending batch. Images and documents are not
//!    reconstructible: only metadata is logged, and readers set both lists empty.
//! 4. On `harness_message` with `placement == "appended_to_tool_results"`,
//!    append a `UserBlock::Text(text)` to that same pending batch.
//! 5. On `harness_message` with `placement == "new_user_message"`, first flush
//!    any non-empty pending batch as one `Message::User`, then push a fresh
//!    `Message::User { content: [Text(text)] }`.
//! 6. On `compaction`, apply the recorded transformation deterministically:
//!    the reader already holds the original `model_response` content —
//!    including each `ToolCallRequest`'s `input` — so tier 0/1/2 are all
//!    reconstructible as pure functions of recorded values. Tier 1 replaces
//!    the `text` of every `ContentBlock::Reasoning` in an Assistant message
//!    older than the 10 most recent Assistant messages with its last 2000
//!    chars and drops `opaque`; tier 2 replaces the `content` of every
//!    `UserBlock::ToolResult` whose matching `ToolCall` sits in such a
//!    message (the most recent `run_checks` pair excluded) with the pinned
//!    stub — `[compacted at iteration N: tool NAME result elided; call_id ID;
//!    args: ARGS; full output at PATH]` — where `ARGS` is the retained
//!    call's `input` rendered compact and truncated to its first 1000 chars
//!    with the literal `…(args truncated)` suffix.
//!    `message_count`/`block_count` are unchanged by construction
//!    (no block is ever removed), which is why the event records them.
//! 7. On the NEXT `model_request`, flush any non-empty pending batch as one
//!    `Message::User` before comparing.
//!
//! At every `model_request`, the rebuilt history's length and total block
//! count must equal that event's `message_count`/`block_count` — a mismatch
//! means an engine injection site (a new `messages.push`/`content.push`) was
//! added without a matching transcript event.
//!
//! `offload_path` values (and `"[full check output: ..]"` pointers embedded in
//! rejection content) are valid only while the caller's offload directory
//! still exists: persistent for `talos run`, deleted at trial end by both eval
//! runners. Events are harness-level (pre-adapter) — the provider's raw wire
//! payload is never captured. `talos ralph` does not write transcripts (scoped
//! out of this module). A resume that errors before reaching the loop body
//! (`UnknownRunId`, a reconcile store error) writes nothing at all — there is
//! no partial block.
//!
//! Callers should point the transcript path OUTSIDE the agent's workspace, so
//! the file itself never becomes something the agent reads, edits, or
//! otherwise contaminates its own context with.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{Map, Value};

/// Schema version stamped on every `run_start` event as
/// `transcript_version`. Bump when the event shapes documented on this
/// module change incompatibly. 2 adds the `compaction` event and the
/// compaction counters on `run_end.stats` (in-run compaction, design 08,
/// `docs/design/08-context-budget.md`). 3 adds the `budget_breach` event —
/// emitted from the relocated wall-clock breach sites (top-of-loop and
/// post-loop) so the breach decision's inputs (`armed_secs`, `elapsed_secs`,
/// `iteration`) are queryable from the transcript. The answer-schema
/// rejection-streak telemetry (the `run_end.stats` keys
/// `last_answer_schema_rejection_raw`, `answer_schema_rejection_streak_peak`
/// and `answer_schema_rejection_streak_resets`, plus the `finish_answer.raw`
/// key on `tool_result`) is ADDITIVE — new keys only, no existing key's
/// shape changed — so no bump was written for it (the same additive
/// convention as `run_record.rs`'s `SCHEMA_VERSION`). The token budget
/// (the `budget_breach` token variant's `armed_tokens`/`consumed_tokens`/
/// `iteration` field set, and the `run_start.config.token_budget` key) is
/// the same additive shape — new keys only, no existing key's shape changed
/// — so NO bump was written for it either: `budget_breach` already exists
/// (the token variant is discriminated by field set plus `run_end.detail`,
/// not by a new tag) and `EVENT_KINDS` is unchanged. [`TRANSCRIPT_VERSION`]
/// stayed 3. 4 adds the `memory_slice` and `memory_advice` events,
/// `run_start.config.memory_mode`, and the five memory keys on
/// `run_end.stats`. 5 adds the `mcp_connected` / `mcp_connect_failed`
/// events (and the additive `mcp_tool_calls` / `mcp_tool_call_errors` keys on
/// `run_end.stats`). The `memory_events_sent` / `memory_events_failed` /
/// `memory_events_capped` keys on `run_end.stats` are additive too, so they
/// did not bump it, and so are the `memory_digests_sent` /
/// `memory_digests_failed` keys (turn digests): the version stays 5. So too
/// are the cache-diagnostics keys added with the Anthropic cache-diagnostics
/// work — the six `cache_miss_model_changed` / `cache_miss_system_changed` /
/// `cache_miss_tools_changed` / `cache_miss_messages_changed` /
/// `cache_miss_other` / `cache_missed_input_tokens` counters on
/// `run_end.stats`, and the `cache_miss_reason` / `cache_diagnostics` keys on
/// `model_response`: new keys only, no existing key's shape changed, so the
/// version stays 5. 6 adds the `belief_check` / `belief_check_outcome` events
/// and the `memory_belief_*` `run_end.stats` keys (belief-check mode only).
pub const TRANSCRIPT_VERSION: u32 = 6;

/// The complete, closed set of `"event"` tag values a transcript line can
/// carry — see the module docs for each event's fields. `contract_violation`
/// folds in a pre-existing hole: it was already emitted from the `run_end`
/// choke point and documented, but absent from this array before v2.
/// `budget_breach` joins at v3, documented with its emission (no
/// previously-emitted hole this time — the event and its array entry land
/// together). `memory_slice` and `memory_advice` join at v4.
/// `mcp_connected` and `mcp_connect_failed` join at v5. `belief_check` and
/// `belief_check_outcome` join at v6.
pub const EVENT_KINDS: [&str; 17] = [
    "run_start",
    "compaction",
    "model_request",
    "backend_error",
    "model_response",
    "tool_result",
    "harness_message",
    "iteration_end",
    "run_end",
    "contract_violation",
    "budget_breach",
    "memory_slice",
    "memory_advice",
    "mcp_connected",
    "mcp_connect_failed",
    "belief_check",
    "belief_check_outcome",
];

/// Opt-in configuration for a run's transcript sink.
///
/// `path` is where the JSONL file lives (append mode; a caller may reuse the
/// same path across a crash-resume — see the module docs on multi-block
/// files). `label` identifies the run in the `run_start` event (e.g. a model
/// label) and is carried verbatim, with no interpretation by this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriptConfig {
    /// Where the JSONL transcript is written. A relative path resolves
    /// against the caller's current working directory.
    pub path: PathBuf,
    /// Free-form label carried verbatim into `run_start.label`.
    pub label: String,
}

/// Parse an opt-in transcript boolean flag read from the environment
/// variable named `var_name` (the name is only used to build the `Err`
/// message).
///
/// The input is trimmed first. Empty (including `None`) or `"0"` means off;
/// `"1"` means on. Anything else is an error naming `var_name` and the
/// offending (untrimmed-echoed-as-trimmed) value.
///
/// # Errors
/// Returns `Err` when the trimmed value is non-empty and neither `"0"` nor
/// `"1"`.
pub fn parse_transcripts_flag(var_name: &str, v: Option<&str>) -> Result<bool, String> {
    let raw = v.map(str::trim).unwrap_or_default();
    match raw {
        "" | "0" => Ok(false),
        "1" => Ok(true),
        other => Err(format!(
            "{var_name}: expected `0`, `1`, or empty, got `{other}`"
        )),
    }
}

/// Best-effort JSONL writer for one transcript sink.
///
/// Disabled (`file: None`) either because no [`TranscriptConfig`] was
/// supplied to [`Self::open`], or because opening, serializing, or writing
/// failed at some point — the first failure disables the writer for the rest
/// of its life, printing exactly one `warning: transcript disabled (..): ..`
/// line to stderr. Every method is infallible from the caller's
/// perspective: a transcript failure never surfaces as an `Err` the engine
/// loop has to handle.
pub(crate) struct TranscriptWriter {
    file: Option<File>,
    path: PathBuf,
    start: Instant,
}

impl TranscriptWriter {
    /// Open the writer. `None` (transcripts off) does NO filesystem I/O at
    /// all and returns a disabled writer. `Some(cfg)` best-effort creates
    /// `cfg.path`'s parent directory (errors ignored — the subsequent open
    /// call surfaces any real problem) and opens the file in
    /// create-if-missing, APPEND mode — never truncate, so a reused path
    /// (crash-resume) accumulates run blocks rather than clobbering earlier
    /// ones. An open failure disables the writer (after printing the one
    /// warning line) rather than propagating.
    pub(crate) fn open(cfg: Option<&TranscriptConfig>) -> Self {
        let Some(cfg) = cfg else {
            return Self {
                file: None,
                path: PathBuf::new(),
                start: Instant::now(),
            };
        };
        if let Some(parent) = cfg.path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut writer = Self {
            file: None,
            path: cfg.path.clone(),
            start: Instant::now(),
        };
        match OpenOptions::new().create(true).append(true).open(&cfg.path) {
            Ok(file) => writer.file = Some(file),
            Err(err) => writer.disable(&err.to_string()),
        }
        writer
    }

    /// Whether the writer currently holds an open file — `false` either
    /// because transcripts are off, or because a prior open/serialize/write
    /// failure disabled it.
    pub(crate) fn is_enabled(&self) -> bool {
        self.file.is_some()
    }

    /// Emit one transcript line tagged `event`, with `fields` (a JSON
    /// object) as the event-specific payload. A no-op when disabled — call
    /// sites should guard any expensive payload construction with
    /// [`Self::is_enabled`] first, since this method still has to be called
    /// with an already-built `Value`.
    ///
    /// Inserts `event`, `ts` (RFC 3339 UTC, second resolution, via
    /// [`crate::time::format_rfc3339`] over `SystemTime::now()`), and
    /// `elapsed_ms` (milliseconds since [`Self::open`], via
    /// `Instant::now()`) into `fields`, serializes the result, and writes the
    /// line plus a trailing `\n` in a single unbuffered `write_all`. Any
    /// serialize or write failure disables the writer (see the struct docs).
    pub(crate) fn emit(&mut self, event: &str, fields: Value) {
        if self.file.is_none() {
            return;
        }
        let ts = crate::time::format_rfc3339(std::time::SystemTime::now());
        let elapsed_ms = u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX);

        let mut obj = match fields {
            Value::Object(map) => map,
            other => {
                // Contract violation by the caller (every call site in this
                // crate passes an object) — fall back to wrapping rather than
                // dropping the payload, so a mistake is visible in the file
                // instead of silently losing data.
                let mut m = Map::new();
                m.insert("value".to_string(), other);
                m
            }
        };
        obj.insert("event".to_string(), Value::String(event.to_string()));
        obj.insert("ts".to_string(), Value::String(ts));
        obj.insert("elapsed_ms".to_string(), Value::from(elapsed_ms));

        let line = match serde_json::to_string(&Value::Object(obj)) {
            Ok(line) => line,
            Err(err) => {
                self.disable(&err.to_string());
                return;
            }
        };

        // `file` is Some — checked at the top of this method, and nothing
        // above can have cleared it (self.disable does, but every path that
        // calls it returns immediately).
        let file = self.file.as_mut().expect("file is Some (checked above)");
        let mut line = line;
        line.push('\n');
        if let Err(err) = file.write_all(line.as_bytes()) {
            self.disable(&err.to_string());
        }
    }

    /// Disable the writer after a failure, printing exactly one warning line
    /// to stderr. Idempotent in effect (subsequent calls are unreachable —
    /// every call site returns right after calling this), but not asserted
    /// as such since `is_enabled()` already prevents a caller from reaching a
    /// second warning through the normal `emit`/`open` paths.
    fn disable(&mut self, error: &str) {
        eprintln!(
            "warning: transcript disabled ({}): {error}",
            self.path.display()
        );
        self.file = None;
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::{TranscriptConfig, TranscriptWriter, parse_transcripts_flag};
    use serde_json::json;
    use std::io::Read as _;

    // ---- parse_transcripts_flag ------------------------------------------

    #[test]
    fn parse_transcripts_flag_covers_the_pinned_tuples() {
        assert_eq!(parse_transcripts_flag("X_VAR", None), Ok(false));
        assert_eq!(parse_transcripts_flag("X_VAR", Some("")), Ok(false));
        assert_eq!(parse_transcripts_flag("X_VAR", Some("   ")), Ok(false));
        assert_eq!(parse_transcripts_flag("X_VAR", Some("0")), Ok(false));
        assert_eq!(parse_transcripts_flag("X_VAR", Some(" 0 ")), Ok(false));
        assert_eq!(parse_transcripts_flag("X_VAR", Some("1")), Ok(true));
        assert_eq!(parse_transcripts_flag("X_VAR", Some(" 1 ")), Ok(true));
    }

    #[test]
    fn parse_transcripts_flag_error_is_pinned_verbatim() {
        assert_eq!(
            parse_transcripts_flag("X_VAR", Some("yes")),
            Err("X_VAR: expected `0`, `1`, or empty, got `yes`".to_string())
        );
    }

    // ---- TranscriptWriter --------------------------------------------------

    #[test]
    fn open_none_is_disabled_with_no_filesystem_io() {
        let writer = TranscriptWriter::open(None);
        assert!(!writer.is_enabled());
    }

    #[test]
    fn parent_is_a_regular_file_disables_the_writer() {
        let parent_file = tempfile::NamedTempFile::new().expect("create temp file");
        let path = parent_file.path().join("t.jsonl");
        let cfg = TranscriptConfig {
            path,
            label: "t".to_string(),
        };
        let writer = TranscriptWriter::open(Some(&cfg));
        assert!(!writer.is_enabled());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dev_full_disables_after_first_emit_and_does_not_panic_on_second() {
        let cfg = TranscriptConfig {
            path: std::path::PathBuf::from("/dev/full"),
            label: "t".to_string(),
        };
        let mut writer = TranscriptWriter::open(Some(&cfg));
        assert!(writer.is_enabled(), "opening /dev/full for append succeeds");

        writer.emit("run_start", json!({}));
        assert!(
            !writer.is_enabled(),
            "a write to /dev/full always fails (ENOSPC)"
        );

        // Must not panic.
        writer.emit("run_end", json!({}));
        assert!(!writer.is_enabled());
    }

    #[test]
    fn happy_path_two_emits_produce_two_valid_lines() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("t.jsonl");
        let cfg = TranscriptConfig {
            path: path.clone(),
            label: "t".to_string(),
        };
        let mut writer = TranscriptWriter::open(Some(&cfg));
        assert!(writer.is_enabled());

        writer.emit("run_start", json!({"label": "t"}));
        writer.emit("run_end", json!({"outcome": "Finished"}));

        let contents = std::fs::read_to_string(&path).expect("read transcript");
        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 2, "two emits produce two lines");

        for line in lines {
            let value: serde_json::Value = serde_json::from_str(line).expect("valid JSON line");
            let obj = value.as_object().expect("each line is a JSON object");
            assert!(obj.contains_key("event"));
            let ts = obj
                .get("ts")
                .expect("ts present")
                .as_str()
                .expect("ts is a string");
            assert_eq!(ts.len(), 20, "ts is YYYY-MM-DDTHH:MM:SSZ (20 chars)");
            assert!(ts.ends_with('Z'));
            assert!(obj.contains_key("elapsed_ms"));
        }
    }

    #[test]
    fn two_writers_on_the_same_path_append_rather_than_truncate() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let path = dir.path().join("t.jsonl");
        let cfg = TranscriptConfig {
            path: path.clone(),
            label: "t".to_string(),
        };

        let mut first = TranscriptWriter::open(Some(&cfg));
        first.emit("run_start", json!({}));
        first.emit("run_end", json!({}));
        drop(first);

        let first_contents = {
            let mut s = String::new();
            std::fs::File::open(&path)
                .expect("open after first writer")
                .read_to_string(&mut s)
                .expect("read after first writer");
            s
        };
        let first_lines: Vec<String> = first_contents.lines().map(str::to_string).collect();
        assert_eq!(first_lines.len(), 2);

        let mut second = TranscriptWriter::open(Some(&cfg));
        second.emit("run_start", json!({}));
        second.emit("run_end", json!({}));
        drop(second);

        let final_contents = std::fs::read_to_string(&path).expect("read after second writer");
        let final_lines: Vec<&str> = final_contents.lines().collect();
        assert_eq!(final_lines.len(), 4, "append mode: 2 + 2 lines");
        assert_eq!(
            final_lines[0], first_lines[0],
            "first block's lines are unchanged"
        );
        assert_eq!(
            final_lines[1], first_lines[1],
            "first block's lines are unchanged"
        );
    }
}
