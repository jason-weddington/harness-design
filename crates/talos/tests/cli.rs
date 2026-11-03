//! Integration tests for `talos run`, spawning the compiled binary via
//! `env!("CARGO_BIN_EXE_talos")` so `cargo-llvm-cov` can collect
//! child-process coverage.
//!
//! Tests here exercise the full `main()` wiring (spec parsing, CLI errors,
//! `Workspace`+`ToolCtx`+store+`Persistence`+`run_persisted`+exit map) without any
//! live API key or real model. The deterministic `BackendError` path is the key
//! coverage driver: a refused-connection Ollama request exercises everything
//! up to and including the store write that `run_persisted` performs on every
//! terminal path.

use std::io::Write as _;
use std::process::{Command, Stdio};

/// Compiled `talos` binary path (injected by cargo at integration-test time).
const TALOS_BIN: &str = env!("CARGO_BIN_EXE_talos");

/// A minimal valid [`harness::task_spec::TaskSpec`] JSON.
fn valid_spec_json() -> &'static str {
    r#"{
        "title": "Integration test task",
        "description": "A task used by CLI integration tests.",
        "acceptance_criteria": [],
        "files_to_modify": [],
        "gate_command": ""
    }"#
}

// ============================================================================
// (a) Malformed spec → exit 1 + JSON error, no record
// ============================================================================

/// Malformed stdin spec exits 1; stderr is a one-line JSON `{"error": ...}`;
/// no store record is written (store file must not exist).
#[test]
fn malformed_spec_stdin_exits_1_with_json_error_no_record() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"this is not valid json at all")
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");

    assert_eq!(output.status.code(), Some(1), "malformed spec must exit 1");

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stderr_str.trim()).unwrap_or_else(|_| {
        panic!("stderr must be valid JSON; got: {stderr_str:?}");
    });
    assert!(
        parsed.get("error").is_some(),
        "stderr JSON must have an `error` key; got: {parsed}"
    );

    // Spec parsing fails before the store is opened → the store file must
    // not exist.
    assert!(
        !store_path.exists(),
        "no store file must be written when spec parsing fails"
    );
}

// ============================================================================
// (b) No --workspace → exit 1
// ============================================================================

/// Missing `--workspace` is a clap usage error; the CLI must exit 1 (not
/// clap's default exit 2) since the locked exit-code contract has no code 2.
#[test]
fn missing_workspace_flag_exits_1() {
    let output = Command::new(TALOS_BIN)
        .args(["run"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "missing --workspace must exit 1"
    );
}

// ============================================================================
// (c) Deterministic BackendError via refused-connection Ollama
// ============================================================================

/// Full wiring test without a live API key: valid spec + Ollama pointed at a
/// refused port. Asserts:
/// - exit code 1 (`BackendError` → 1 in the locked map)
/// - stdout summary is valid JSON with `outcome == "BackendError"`
/// - the `SQLite` store has a run record whose disposition is
///   `Failed { mode: TransientInfra }` (connection-refused is retryable →
///   `BackendError::Transient { kind: Network }` → `TransientInfra`)
#[tokio::test(flavor = "current_thread")]
async fn backend_error_via_refused_port_writes_store_record() {
    use harness::engine::run_id;
    use harness::run_record::{Disposition, FailureMode};
    use harness::store::{RunStore as _, SqliteRunStore};

    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();

    let task_id = "cli-test-backend-err";
    let attempt: u32 = 1;

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            task_id,
            "--attempt",
            "1",
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused:
        // the FIRST TURN must fail (BackendError at run time), not backend
        // construction.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        // Explicit `num_ctx` keeps the /api/show probe OFF: the refused
        // port must fail the FIRST TURN (BackendError at run time), not
        // backend construction (which would exit 1 before any artifacts).
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        // The talos dispatch lanes export these into the talos process env
        // (inherited through cargo nextest) — scrub them so the recorded
        // `backend_settings` below is deterministic on every lane.
        .env_remove("OLLAMA_THINK")
        .env_remove("TALOS_BEDROCK")
        // Isolate this run's implicit prune pass from the real
        // `$HOME/.local/state/talos` — without this, an unmodified nextest
        // run would point `remove_dir_all` at the developer's or the
        // dispatch user's real state root. `--state-retention-days 0` is a
        // second, independent belt: it disables pruning outright.
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");

    // BackendError → exit code 1 (NOT 20 — that is task-Failed).
    assert_eq!(
        output.status.code(),
        Some(1),
        "BackendError must exit 1, not 20"
    );

    // stdout is a machine-readable JSON summary.
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value = serde_json::from_str(stdout_str.trim()).unwrap_or_else(|_| {
        panic!("stdout must be valid JSON summary; got: {stdout_str:?}");
    });
    assert_eq!(
        summary.get("outcome").and_then(serde_json::Value::as_str),
        Some("BackendError"),
        "summary outcome must be \"BackendError\"; got: {summary}"
    );

    // The run record must exist in the store — engine::run_persisted writes
    // a terminal checkpoint on every path including BackendError.
    let store = SqliteRunStore::open(&store_path).expect("store must be openable after run");
    let rid = run_id(task_id, attempt);
    let record = store
        .load(&rid)
        .await
        .expect("store load must not error")
        .unwrap_or_else(|| {
            panic!("run record for {rid:?} must exist in the store after BackendError")
        });

    assert!(
        matches!(
            record.disposition,
            Some(Disposition::Failed {
                mode: FailureMode::TransientInfra,
                ..
            })
        ),
        "disposition must be Failed{{TransientInfra}}; got: {:?}",
        record.disposition
    );

    assert_resolved_backend_settings(&record, &summary);
}

/// The record and the stdout summary carry the SAME resolved Ollama
/// construction settings: the verbatim model, no think knob, and the
/// explicitly pinned `num_ctx` (the test env sets it, keeping the probe
/// OFF — `num_ctx_source` records that pin as `explicit`).
fn assert_resolved_backend_settings(
    record: &harness::run_record::RunRecord,
    summary: &serde_json::Value,
) {
    assert_eq!(
        record.backend_settings,
        Some(harness::run_record::BackendSettings {
            kind: harness::run_record::BackendKind::Ollama,
            model: "x".into(),
            think: None,
            num_ctx: Some(32768),
            num_ctx_source: Some("explicit".into()),
            max_tokens: Some(16384),
            max_tokens_source: Some("derived".into()),
            keep_alive: None,
        }),
        "record.backend_settings must be the resolved construction settings"
    );
    // ...and the stdout summary carries the SAME structured value.
    assert_eq!(summary["backend_settings"]["kind"], "Ollama");
    assert_eq!(summary["backend_settings"]["model"], "x");
    assert!(
        summary["backend_settings"]["think"].is_null(),
        "unset think must be explicit null in the summary"
    );
    assert_eq!(summary["backend_settings"]["num_ctx"], 32768);
    assert_eq!(summary["backend_settings"]["num_ctx_source"], "explicit");
    // The resolved per-turn output cap and its provenance — the turn-1
    // derivation from the pinned num_ctx (32768 - 16384 margin).
    assert_eq!(summary["backend_settings"]["max_tokens"], 16384);
    assert_eq!(summary["backend_settings"]["max_tokens_source"], "derived");
}

// ============================================================================
// (c2) --transcript: opt-in JSONL transcript, off by default
// ============================================================================

/// `--transcript <path>` into a not-yet-created parent directory writes the
/// exact 7-line transcript for the refused-port `BackendError` retry
/// exhaustion (default `max_retries=3`, `retry_backoff_base=500ms`).
#[tokio::test(flavor = "current_thread")]
async fn transcript_flag_writes_pinned_seven_lines_on_backend_error() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    // Parent (`t/`) is deliberately NOT pre-created — the writer must
    // best-effort `create_dir_all` it.
    let transcript_path = dir.path().join("t").join("run.jsonl");

    let task_id = "cli-test-transcript";
    let attempt: u32 = 1;

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            task_id,
            "--attempt",
            "1",
            "--transcript",
            transcript_path.to_str().unwrap(),
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        // Explicit `num_ctx` keeps the /api/show probe OFF: the refused
        // port must fail the FIRST TURN (BackendError at run time), not
        // backend construction (which would exit 1 before any artifacts).
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("OLLAMA_THINK")
        .env_remove("TALOS_BEDROCK")
        // Isolate the implicit prune pass from the real state root — see the
        // comment in `backend_error_via_refused_port_writes_store_record`.
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value = serde_json::from_str(stdout_str.trim())
        .unwrap_or_else(|_| panic!("stdout must be valid JSON summary; got: {stdout_str:?}"));
    let summary_outcome = summary
        .get("outcome")
        .and_then(serde_json::Value::as_str)
        .expect("summary must carry an outcome string");
    assert_eq!(summary_outcome, "BackendError");

    let contents = std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
    let lines: Vec<serde_json::Value> = contents
        .lines()
        .map(|l| serde_json::from_str(l).expect("each transcript line is valid JSON"))
        .collect();
    assert_eq!(lines.len(), 7, "expected exactly 7 transcript lines");

    // Line 1: run_start.
    assert_eq!(lines[0]["event"], "run_start");
    assert_run_start_label_and_settings(&lines[0]);
    assert_eq!(
        lines[0]["run_id"],
        harness::engine::run_id(task_id, attempt)
    );
    assert_eq!(lines[0]["resume"], false);

    // Line 2: model_request (iteration 1).
    assert_eq!(lines[1]["event"], "model_request");
    assert_eq!(lines[1]["iteration"], 1);

    // Lines 3-6: 4 backend_error entries (DEFAULT_MAX_RETRIES=3 -> 4 calls).
    let expected_will_retry = [true, true, true, false];
    let expected_retry_delay_ms = [Some(500), Some(1000), Some(2000), None];
    for attempt_idx in 0..4usize {
        let line = &lines[2 + attempt_idx];
        assert_eq!(line["event"], "backend_error");
        assert_eq!(line["iteration"], 1);
        assert_eq!(line["attempt"], attempt_idx);
        assert_eq!(line["retryable"], true);
        assert_eq!(line["will_retry"], expected_will_retry[attempt_idx]);
        match expected_retry_delay_ms[attempt_idx] {
            Some(ms) => assert_eq!(line["retry_delay_ms"], ms),
            None => assert!(line["retry_delay_ms"].is_null()),
        }
    }

    // Line 7: run_end, outcome matching the stdout RunSummary.
    assert_eq!(lines[6]["event"], "run_end");
    assert_eq!(lines[6]["outcome"], summary_outcome);
}

/// The `run_start` line's free-text `label` and structured
/// `backend_settings` must agree — one source, two renderings — and the
/// label's `num_ctx` is the explicitly pinned 32768 (the test env sets
/// `OLLAMA_NUM_CTX`, keeping the probe OFF).
fn assert_run_start_label_and_settings(run_start: &serde_json::Value) {
    assert_eq!(
        run_start["label"], "ollama:x think=unset num_ctx=32768",
        "num_ctx is the EXPLICIT env pin (OLLAMA_NUM_CTX=32768) — \
         not a probe, which a refused port would have failed"
    );
    assert_eq!(
        run_start["backend_settings"],
        serde_json::json!({
            "kind": "Ollama",
            "model": "x",
            "think": null,
            "num_ctx": 32768,
            "num_ctx_source": "explicit",
            "max_tokens": 16384,
            "max_tokens_source": "derived"
        }),
        "run_start.backend_settings must carry the resolved construction settings"
    );
}

/// Recursively check whether `root` contains any file with a `.jsonl`
/// extension — used to prove the transcript writer never fires when
/// `--transcript` is absent.
fn walk_has_jsonl(root: &std::path::Path) -> bool {
    let Ok(entries) = std::fs::read_dir(root) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if walk_has_jsonl(&path) {
                return true;
            }
        } else if path.extension().is_some_and(|e| e == "jsonl") {
            return true;
        }
    }
    false
}

/// No `--transcript` flag: with `XDG_STATE_HOME`/`HOME` pointed at a fresh
/// tempdir, a run writes zero `*.jsonl` files anywhere under it, and stderr
/// never mentions "transcript" — proving the feature is fully inert by
/// default (no env fallback exists to accidentally trip it).
#[tokio::test(flavor = "current_thread")]
async fn no_transcript_flag_writes_no_jsonl_and_is_silent() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let state_home = dir.path().join("state-home");
    std::fs::create_dir_all(&state_home).unwrap();

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            "cli-test-no-transcript",
            "--attempt",
            "1",
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env_remove("OLLAMA_THINK")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", &state_home)
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");

    assert!(
        !walk_has_jsonl(dir.path()),
        "no *.jsonl file may exist anywhere under the tempdir when --transcript is absent"
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr_str.contains("transcript"),
        "stderr must not mention \"transcript\" when the flag is absent; got: {stderr_str:?}"
    );
}

// ============================================================================
// (c3) --transcript with no value: bare flag defaults into the state dir
// ============================================================================

/// Bare `--transcript` (no path argument) defaults to
/// `<state_home>/talos/<task-id>/transcript.jsonl`, sitting next to the run's
/// `run.sqlite`. Also pins the dispatch worker's stdout contract
/// (`agent_gtd_dispatch/talos.py::map_talos_result` reads the LAST stdout
/// line): a bare-flag run must still emit exactly one stdout line, and that
/// line must parse as a JSON object.
#[tokio::test(flavor = "current_thread")]
async fn bare_transcript_flag_defaults_into_state_dir() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let state_home = dir.path().join("state-home");
    std::fs::create_dir_all(&state_home).unwrap();

    let task_id = "cli-test-bare-transcript";

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--task-id",
            task_id,
            "--attempt",
            "1",
            "--transcript",
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env_remove("OLLAMA_THINK")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", &state_home)
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let stdout_lines: Vec<&str> = stdout_str.trim_end().lines().collect();
    assert_eq!(
        stdout_lines.len(),
        1,
        "bare --transcript must not add any stdout line beyond the single \
         RunSummary line the dispatch worker reads as the run's classification; \
         got: {stdout_str:?}"
    );
    let summary: serde_json::Value = serde_json::from_str(stdout_lines[0])
        .unwrap_or_else(|_| panic!("stdout line must be valid JSON; got: {stdout_str:?}"));
    assert!(summary.is_object(), "stdout summary must be a JSON object");

    let state_dir = state_home.join("talos").join(task_id);
    let transcript_path = state_dir.join("transcript.jsonl");
    let run_store_path = state_dir.join("run.sqlite");
    assert!(
        transcript_path.exists(),
        "bare --transcript must write transcript.jsonl into the run's state dir; \
         expected {}",
        transcript_path.display()
    );
    assert!(
        run_store_path.exists(),
        "run.sqlite must exist next to transcript.jsonl in the same state dir"
    );

    let contents = std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
    let first_line = contents
        .lines()
        .next()
        .expect("transcript must have at least one line");
    let first: serde_json::Value =
        serde_json::from_str(first_line).expect("first transcript line must be valid JSON");
    assert_eq!(first["event"], "run_start");
}

/// `--transcript <path>` with an explicit value must still write exactly that
/// file, and must NOT ALSO write a `transcript.jsonl` into the run's default
/// state dir — pins that the new bare-flag default cannot silently redirect
/// an explicit caller.
#[tokio::test(flavor = "current_thread")]
async fn explicit_transcript_path_is_not_redirected_to_state_dir() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let state_home = dir.path().join("state-home");
    std::fs::create_dir_all(&state_home).unwrap();
    let custom_path = dir.path().join("custom.jsonl");

    let task_id = "cli-test-explicit-transcript";

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--task-id",
            task_id,
            "--attempt",
            "1",
            "--transcript",
            custom_path.to_str().unwrap(),
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env_remove("OLLAMA_THINK")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", &state_home)
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");

    assert!(
        custom_path.exists(),
        "an explicit --transcript path must be written exactly as given"
    );

    let default_transcript = state_home
        .join("talos")
        .join(task_id)
        .join("transcript.jsonl");
    assert!(
        !default_transcript.exists(),
        "an explicit --transcript path must not ALSO write transcript.jsonl \
         into the run's default state dir"
    );
}

// ============================================================================
// (c3) --max-tokens: the per-turn cap's ONE external observable
// ============================================================================

/// Shared driver for the `--max-tokens` tests: spawn `talos run` with an
/// explicit `--transcript` path (the refused-port Ollama path still writes a
/// full transcript whose first line is `run_start`), an optional
/// `--max-tokens` value, and return the parsed `run_start` line. The cap now
/// lands in THREE places: `run_start.config` (`max_tokens` — the effective
/// turn-1 cap — plus `max_tokens_source`), the run record's
/// `backend_settings` (and the stdout summary's copy of it).
///
/// `compact_threshold_pct_arg` adds an optional `--compact-threshold-pct`
/// value — `None` leaves the flag off (the default-90 arm).
///
/// `wall_clock_secs_arg` adds an optional `--wall-clock-secs` value — `None`
/// leaves the flag off (the unbounded-default arm). `TALOS_WALL_CLOCK_SECS` is
/// env-removed alongside `TALOS_COMPACT_THRESHOLD_PCT` /
/// `TALOS_STATE_RETENTION_DAYS`, so a dev/CI host exporting the variable
/// cannot flip the default arm.
#[allow(clippy::too_many_arguments)]
fn run_start_line(
    max_tokens_arg: Option<&str>,
    compact_threshold_pct_arg: Option<&str>,
    wall_clock_secs_arg: Option<&str>,
) -> serde_json::Value {
    run_start_line_env(
        max_tokens_arg,
        compact_threshold_pct_arg,
        wall_clock_secs_arg,
        &[],
    )
}

/// [`run_start_line`] with extra env vars applied last (they override the
/// fixture's defaults, e.g. `OLLAMA_NUM_CTX`).
fn run_start_line_env(
    max_tokens_arg: Option<&str>,
    compact_threshold_pct_arg: Option<&str>,
    wall_clock_secs_arg: Option<&str>,
    extra_env: &[(&str, &str)],
) -> serde_json::Value {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("run.jsonl");

    let mut cmd = Command::new(TALOS_BIN);
    cmd.args([
        "run",
        "--workspace",
        workspace.to_str().unwrap(),
        "--run-store",
        dir.path().join("run.sqlite").to_str().unwrap(),
        "--offload-dir",
        offload_dir.to_str().unwrap(),
        "--task-id",
        "cli-test-max-tokens",
        "--attempt",
        "1",
        "--transcript",
        transcript_path.to_str().unwrap(),
        "--state-retention-days",
        "0",
    ]);
    if let Some(value) = max_tokens_arg {
        cmd.arg("--max-tokens").arg(value);
    }
    if let Some(value) = compact_threshold_pct_arg {
        cmd.arg("--compact-threshold-pct").arg(value);
    }
    if let Some(value) = wall_clock_secs_arg {
        cmd.arg("--wall-clock-secs").arg(value);
    }
    cmd.env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused —
        // the run terminates via the refused-port BackendError path, which
        // still writes the full transcript including run_start.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        // Explicit `num_ctx` keeps the /api/show probe OFF (see
        // `backend_error_via_refused_port_writes_store_record`).
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("OLLAMA_THINK")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .env_remove("TALOS_COMPACT_THRESHOLD_PCT")
        .env_remove("TALOS_WALL_CLOCK_SECS");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(
        output.status.code(),
        Some(1),
        "the refused-port fixture run must exit 1 (BackendError)"
    );

    let contents = std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
    let run_start: serde_json::Value = contents
        .lines()
        .map(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .expect("each transcript line is valid JSON")
        })
        .find(|l| l["event"] == "run_start")
        .expect("the transcript must carry a run_start line");
    run_start
}

/// No `--max-tokens` flag: the cap RESOLVES from the backend. The fixture
/// pins `OLLAMA_NUM_CTX=32768`, so the turn-1 derivation is
/// `32768 - 16384 (OUTPUT_TOKEN_MARGIN) = 16384` with source `derived` — on
/// BOTH `run_start.config` and `run_start.backend_settings`.
#[tokio::test(flavor = "current_thread")]
async fn run_start_resolves_max_tokens_from_backend_when_unset() {
    let run_start = run_start_line(None, None, None);
    assert_eq!(
        run_start["config"]["max_tokens"], 16384,
        "run_start.config.max_tokens must carry the backend-resolved turn-1 cap"
    );
    assert_eq!(
        run_start["config"]["max_tokens_source"], "derived",
        "run_start.config.max_tokens_source must name the derivation"
    );
    assert_eq!(
        run_start["backend_settings"]["max_tokens"], 16384,
        "backend_settings must carry the same resolved cap (one source)"
    );
    assert_eq!(
        run_start["backend_settings"]["max_tokens_source"], "derived",
        "backend_settings must carry the same provenance (one source)"
    );
}

/// `OLLAMA_NUM_CTX=1048576`, no flag: the derived cap is clamped.
#[tokio::test(flavor = "current_thread")]
async fn run_start_clamps_derived_max_tokens_at_1m_ctx() {
    let run_start = run_start_line_env(None, None, None, &[("OLLAMA_NUM_CTX", "1048576")]);
    assert_eq!(run_start["config"]["max_tokens"], 131_072);
    assert_eq!(run_start["config"]["max_tokens_source"], "clamped");
    assert_eq!(run_start["backend_settings"]["max_tokens"], 131_072);
    assert_eq!(
        run_start["backend_settings"]["max_tokens_source"],
        "clamped"
    );
}

/// `TALOS_MAX_TOKENS=4096`, no flag: equivalent to the flag.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_env_max_tokens_as_explicit() {
    let run_start = run_start_line_env(None, None, None, &[("TALOS_MAX_TOKENS", "4096")]);
    assert_eq!(run_start["config"]["max_tokens"], 4096);
    assert_eq!(run_start["config"]["max_tokens_source"], "explicit");
    assert_eq!(run_start["backend_settings"]["max_tokens"], 4096);
    assert_eq!(
        run_start["backend_settings"]["max_tokens_source"],
        "explicit"
    );
}

/// An invalid `TALOS_MAX_TOKENS` fails closed: exit 1, stderr names the var.
#[test]
fn invalid_talos_max_tokens_exits_1() {
    let dir = tempfile::tempdir().unwrap();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            dir.path().join("run.sqlite").to_str().unwrap(),
            "--offload-dir",
            dir.path().join("offload").to_str().unwrap(),
            "--task-id",
            "cli-test-bad-max-tokens",
            "--attempt",
            "1",
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env("OLLAMA_NUM_CTX", "32768")
        .env("TALOS_MAX_TOKENS", "abc")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("TALOS_MAX_TOKENS"), "{stderr}");
}

/// `--max-tokens 4096`: the `run_start` event carries the flagged value.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_flagged_max_tokens() {
    let run_start = run_start_line(Some("4096"), None, None);
    assert_eq!(
        run_start["config"]["max_tokens"], 4096,
        "run_start.config.max_tokens must carry the --max-tokens flag value"
    );
    assert_eq!(
        run_start["config"]["max_tokens_source"], "explicit",
        "an override must be labelled explicit, never resolved"
    );
    assert_eq!(
        run_start["backend_settings"]["max_tokens"], 4096,
        "backend_settings must carry the flagged cap too (one source)"
    );
    assert_eq!(
        run_start["backend_settings"]["max_tokens_source"],
        "explicit"
    );
}

// ============================================================================
// (c4) --compact-threshold-pct: the compaction knob's ONE external observable
// ============================================================================

/// No `--compact-threshold-pct` flag: `run_start.config.compact_threshold_pct`
/// carries the compiled default of 90.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_default_compact_threshold_pct_when_unset() {
    let run_start = run_start_line(None, None, None);
    assert_eq!(
        run_start["config"]["compact_threshold_pct"], 90,
        "unset must resolve to the compiled engine default"
    );
}

/// `--compact-threshold-pct 5`: the `run_start` event carries the flagged
/// value — the A/B experiment's proof its arms really differ.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_flagged_compact_threshold_pct() {
    let run_start = run_start_line(None, Some("5"), None);
    assert_eq!(
        run_start["config"]["compact_threshold_pct"], 5,
        "run_start.config.compact_threshold_pct must carry the --compact-threshold-pct flag value"
    );
}

// ============================================================================
// --wall-clock-secs: the time budget knob's ONE external observable
// ============================================================================

/// No `--wall-clock-secs` flag (and `TALOS_WALL_CLOCK_SECS` env-removed by
/// the helper): `run_start.config.wall_clock_secs` carries the compiled
/// compiled default of 0 — unbounded, since only a caller knows its own
/// external timeout.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_default_wall_clock_secs_when_unset() {
    let run_start = run_start_line(None, None, None);
    assert_eq!(
        run_start["config"]["wall_clock_secs"], 0,
        "unset must resolve to the compiled DEFAULT_WALL_CLOCK_SECS of 0 (unbounded)"
    );
}

/// `--wall-clock-secs 42`: the `run_start` event carries the flagged value.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_flagged_wall_clock_secs() {
    let run_start = run_start_line(None, None, Some("42"));
    assert_eq!(
        run_start["config"]["wall_clock_secs"], 42,
        "run_start.config.wall_clock_secs must carry the --wall-clock-secs flag value"
    );
}

/// `--wall-clock-secs 0`: the sentinel DISABLE — the run records 0
/// (unbounded), exactly as the flag semantics pin on the engine.
#[tokio::test(flavor = "current_thread")]
async fn run_start_carries_disabled_wall_clock_secs() {
    let run_start = run_start_line(None, None, Some("0"));
    assert_eq!(
        run_start["config"]["wall_clock_secs"], 0,
        "an explicit --wall-clock-secs 0 must record the unbounded sentinel"
    );
}

/// `TALOS_WALL_CLOCK_SECS` env beats the default, and the flag beats the
/// env — the exact `--state-retention-days` / `--compact-threshold-pct`
/// precedence, pinned end-to-end at the real resolution site.
#[tokio::test(flavor = "current_thread")]
async fn wall_clock_secs_env_beats_default_and_flag_beats_env() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("run.jsonl");

    let base = |extra: &mut Command| {
        extra
            .args([
                "run",
                "--workspace",
                workspace.to_str().unwrap(),
                "--run-store",
                dir.path().join("run.sqlite").to_str().unwrap(),
                "--offload-dir",
                offload_dir.to_str().unwrap(),
                "--task-id",
                "cli-test-wall-clock-secs",
                "--attempt",
                "1",
                "--transcript",
                transcript_path.to_str().unwrap(),
                "--state-retention-days",
                "0",
            ])
            .env("TALOS_BACKEND", "ollama")
            .env("OLLAMA_MODEL", "x")
            // Port 1 on loopback is reserved; connections are always refused —
            // the run terminates via the refused-port BackendError path, which
            // still writes the full transcript including run_start.
            .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
            .env("OLLAMA_NUM_CTX", "32768")
            .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
            .env_remove("TALOS_MAX_TOKENS")
            .env_remove("OLLAMA_THINK")
            .env_remove("TALOS_BEDROCK")
            .env("XDG_STATE_HOME", dir.path().join("state-home"))
            .env("HOME", dir.path())
            .env_remove("TALOS_STATE_RETENTION_DAYS")
            .env_remove("TALOS_COMPACT_THRESHOLD_PCT")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
    };

    let run_start_for = |flag: Option<&str>, env_val: Option<&str>| -> serde_json::Value {
        let mut cmd = Command::new(TALOS_BIN);
        base(&mut cmd);
        if let Some(v) = flag {
            cmd.arg("--wall-clock-secs").arg(v);
        }
        if let Some(v) = env_val {
            cmd.env("TALOS_WALL_CLOCK_SECS", v);
        } else {
            cmd.env_remove("TALOS_WALL_CLOCK_SECS");
        }
        let mut child = cmd.spawn().expect("spawn talos");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(valid_spec_json().as_bytes())
            .unwrap();
        let output = child.wait_with_output().expect("wait for talos");
        assert_eq!(
            output.status.code(),
            Some(1),
            "the refused-port fixture run must exit 1 (BackendError)"
        );
        let contents =
            std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
        std::fs::remove_file(&transcript_path).expect("reset transcript between spawns");
        contents
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(l)
                    .expect("each transcript line is valid JSON")
            })
            .find(|l| l["event"] == "run_start")
            .expect("the transcript must carry a run_start line")
    };

    // env beats default…
    assert_eq!(
        run_start_for(None, Some("300"))["config"]["wall_clock_secs"],
        300
    );
    // …and the flag beats the env.
    assert_eq!(
        run_start_for(Some("42"), Some("300"))["config"]["wall_clock_secs"],
        42
    );
}

/// `TALOS_COMPACT_THRESHOLD_PCT` env beats the default, and the flag beats
/// the env — the exact `--state-retention-days` precedence.
#[tokio::test(flavor = "current_thread")]
async fn compact_threshold_pct_env_beats_default_and_flag_beats_env() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("run.jsonl");

    let base = |extra: &mut Command| {
        extra
            .args([
                "run",
                "--workspace",
                workspace.to_str().unwrap(),
                "--run-store",
                dir.path().join("run.sqlite").to_str().unwrap(),
                "--offload-dir",
                offload_dir.to_str().unwrap(),
                "--task-id",
                "cli-test-compact-threshold",
                "--attempt",
                "1",
                "--transcript",
                transcript_path.to_str().unwrap(),
                "--state-retention-days",
                "0",
            ])
            .env("TALOS_BACKEND", "ollama")
            .env("OLLAMA_MODEL", "x")
            // Port 1 on loopback is reserved; connections are always refused —
            // the run terminates via the refused-port BackendError path, which
            // still writes the full transcript including run_start.
            .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
            .env("OLLAMA_NUM_CTX", "32768")
            .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
            .env_remove("TALOS_MAX_TOKENS")
            .env_remove("OLLAMA_THINK")
            .env_remove("TALOS_BEDROCK")
            .env("XDG_STATE_HOME", dir.path().join("state-home"))
            .env("HOME", dir.path())
            .env_remove("TALOS_STATE_RETENTION_DAYS")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
    };

    let run_start_for = |flag: Option<&str>, env_val: Option<&str>| -> serde_json::Value {
        let mut cmd = Command::new(TALOS_BIN);
        base(&mut cmd);
        if let Some(v) = flag {
            cmd.arg("--compact-threshold-pct").arg(v);
        }
        if let Some(v) = env_val {
            cmd.env("TALOS_COMPACT_THRESHOLD_PCT", v);
        } else {
            cmd.env_remove("TALOS_COMPACT_THRESHOLD_PCT");
        }
        let mut child = cmd.spawn().expect("spawn talos");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(valid_spec_json().as_bytes())
            .unwrap();
        let output = child.wait_with_output().expect("wait for talos");
        assert_eq!(
            output.status.code(),
            Some(1),
            "the refused-port fixture run must exit 1 (BackendError)"
        );
        let contents =
            std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
        std::fs::remove_file(&transcript_path).expect("reset transcript between spawns");
        contents
            .lines()
            .map(|l| {
                serde_json::from_str::<serde_json::Value>(l)
                    .expect("each transcript line is valid JSON")
            })
            .find(|l| l["event"] == "run_start")
            .expect("the transcript must carry a run_start line")
    };

    // env beats default…
    assert_eq!(
        run_start_for(None, Some("7"))["config"]["compact_threshold_pct"],
        7
    );
    // …and the flag beats the env.
    assert_eq!(
        run_start_for(Some("5"), Some("7"))["config"]["compact_threshold_pct"],
        5
    );
}

/// A NON-NUMERIC `TALOS_COMPACT_THRESHOLD_PCT` is a hard construction
/// error — JSON error on stderr, exit 1, and NO transcript file written
/// (the error precedes the run). Never a silent fallback to the default.
#[tokio::test(flavor = "current_thread")]
async fn non_numeric_compact_threshold_pct_env_exits_1_with_json_error() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("run.jsonl");

    let mut cmd = Command::new(TALOS_BIN);
    cmd.args([
        "run",
        "--workspace",
        workspace.to_str().unwrap(),
        "--run-store",
        dir.path().join("run.sqlite").to_str().unwrap(),
        "--offload-dir",
        offload_dir.to_str().unwrap(),
        "--task-id",
        "cli-test-compact-threshold-bad-env",
        "--attempt",
        "1",
        "--transcript",
        transcript_path.to_str().unwrap(),
        "--state-retention-days",
        "0",
    ])
    .env("TALOS_BACKEND", "ollama")
    .env("OLLAMA_MODEL", "x")
    .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    .env("OLLAMA_NUM_CTX", "32768")
    .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
    .env_remove("TALOS_MAX_TOKENS")
    .env_remove("OLLAMA_THINK")
    .env_remove("TALOS_BEDROCK")
    .env("XDG_STATE_HOME", dir.path().join("state-home"))
    .env("HOME", dir.path())
    .env_remove("TALOS_STATE_RETENTION_DAYS")
    .env("TALOS_COMPACT_THRESHOLD_PCT", "not-a-number")
    .stdin(Stdio::piped())
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn().expect("spawn talos");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait for talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "a non-numeric threshold env must exit 1, never run with a fallback"
    );
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr_str.contains("TALOS_COMPACT_THRESHOLD_PCT"),
        "the JSON error must name the variable; got: {stderr_str:?}"
    );
    // The error is a construction error: no run ever started, so no
    // transcript may exist.
    assert!(
        !transcript_path.exists(),
        "a construction error must not write a transcript"
    );
}

// ============================================================================
// (d) --help is not a usage error: plain help on stdout, exit 0
// ============================================================================

/// `--help` surfaces as `Err` from `try_parse` but must NOT take the
/// JSON-error exit-1 path — help goes to stdout plainly with exit 0.
#[test]
fn help_flag_exits_0_with_plain_help() {
    let output = Command::new(TALOS_BIN)
        .args(["run", "--help"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(output.status.code(), Some(0), "--help must exit 0");
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout_str.contains("--workspace"),
        "help text must be on stdout; got: {stdout_str:?}"
    );
    // Answer mode's two flags are part of the advertised surface. The
    // compact possible-values line is pinned too: `RunMode`'s variants carry
    // `//` comments rather than `///` doc comments precisely so clap renders
    // this one-liner instead of a per-variant help block.
    assert!(
        stdout_str.contains("--mode"),
        "help must advertise --mode; got: {stdout_str:?}"
    );
    assert!(
        stdout_str.contains("--schema"),
        "help must advertise --schema; got: {stdout_str:?}"
    );
    assert!(
        stdout_str.contains("possible values: build, answer"),
        "help must list the RunMode values compactly; got: {stdout_str:?}"
    );
    assert!(
        !stdout_str.trim_start().starts_with('{'),
        "help must be plain text, not a JSON error object"
    );
}

/// `--version` surfaces as `Err` from `try_parse` but must NOT take the
/// JSON-error exit-1 path — version goes to stdout plainly with exit 0.
///
/// It also pins the **dispatch-fleet contract** (see `crates/talos/build.rs` and
/// `scripts/publish-talos.sh`): the output is `talos <TOKEN>` where `<TOKEN>` is
/// `<semver>-g<short-sha>`, a single URL/path-safe string. `talos-update.sh`
/// extracts it via `talos --version | awk '{print $2}'` and uses it verbatim as
/// an artifact-host path component, so a token free of spaces, slashes, and plus-signs is
/// load-bearing, not cosmetic.
#[test]
fn version_flag_exits_0_with_fleet_token() {
    let output = Command::new(TALOS_BIN)
        .args(["--version"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(output.status.code(), Some(0), "--version must exit 0");
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stdout_str.trim_start().starts_with('{'),
        "version must be plain text, not a JSON error object"
    );

    // `awk '{print $2}'` — the exact extraction talos-update.sh uses.
    let mut fields = stdout_str.split_whitespace();
    assert_eq!(
        fields.next(),
        Some("talos"),
        "line 1 field 1 must be `talos`"
    );
    let token = fields.next().expect("a version token in field 2");

    // The token is `git describe --tags` stamped at build time (build.rs): a
    // release tag like `0.5.0`, else `<tag>-<n>-g<short-sha>`, else a bare sha
    // (no-tag fallback) or `unknown` (non-git build). Assert only the durable
    // fleet contract — a non-empty single token — not a specific version, which
    // changes every release. Path-safety is asserted below.
    assert!(!token.is_empty(), "token must be non-empty; got: {token:?}");
    // URL/path-safe: no `+`, no `/`, no whitespace (split_whitespace already
    // guarantees the last), so it drops into an artifact-host path unescaped.
    assert!(
        token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-'),
        "token must be URL/path-safe (alnum, `.`, `-` only); got: {token:?}"
    );
}

// ============================================================================
// (e) --file spec input tests
// ============================================================================

/// Valid spec via `--file` with deterministic `BackendError` via refused-port Ollama.
/// Asserts:
/// - exit code 1 (`BackendError` → 1)
/// - stdout summary is valid JSON with `outcome == "BackendError"`
/// - spec is read from file, NOT stdin (stdin set to `Stdio::null()`)
#[test]
fn valid_spec_via_file_input_backend_error_via_refused_port() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    let spec_file = dir.path().join("spec.json");
    std::fs::create_dir_all(&offload_dir).unwrap();

    // Write valid spec to a temp file
    std::fs::write(&spec_file, valid_spec_json()).expect("write spec file");

    let task_id = "file-input-test";

    let output = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--file",
            spec_file.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            task_id,
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        // Explicit `num_ctx` keeps the /api/show probe OFF: the refused
        // port must fail the FIRST TURN (BackendError at run time), not
        // backend construction (which would exit 1 before any artifacts).
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        // Isolate the implicit prune pass from the real state root — see the
        // comment in `backend_error_via_refused_port_writes_store_record`.
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "BackendError via --file must exit 1"
    );

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value = serde_json::from_str(stdout_str.trim()).unwrap_or_else(|_| {
        panic!("stdout must be valid JSON summary; got: {stdout_str:?}");
    });
    assert_eq!(
        summary.get("outcome").and_then(serde_json::Value::as_str),
        Some("BackendError"),
        "summary outcome must be \"BackendError\"; got: {summary}"
    );
}

/// Malformed JSON in `--file` exits 1; stderr is a one-line JSON `{"error": ...}`;
/// no store record is written (store file must not exist).
#[test]
fn malformed_spec_file_exits_1_with_json_error_no_record() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    let spec_file = dir.path().join("malformed.json");
    std::fs::create_dir_all(&offload_dir).unwrap();

    // Write invalid JSON to a temp file
    std::fs::write(&spec_file, "this is not valid json at all").expect("write spec file");

    let output = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--file",
            spec_file.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "malformed --file must exit 1"
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stderr_str.trim()).unwrap_or_else(|_| {
        panic!("stderr must be valid JSON; got: {stderr_str:?}");
    });
    assert!(
        parsed.get("error").is_some(),
        "stderr JSON must have an `error` key; got: {parsed}"
    );

    // Spec parsing fails before the store is opened → the store file must
    // not exist.
    assert!(
        !store_path.exists(),
        "no store file must be written when spec parsing fails"
    );
}

/// Nonexistent `--file` path exits 1; stderr is a one-line JSON `{"error": ...}`.
#[test]
fn nonexistent_file_path_exits_1_with_json_error() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    let nonexistent_file = dir.path().join("does_not_exist.json");
    std::fs::create_dir_all(&offload_dir).unwrap();

    let output = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--file",
            nonexistent_file.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "nonexistent --file must exit 1"
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stderr_str.trim()).unwrap_or_else(|_| {
        panic!("stderr must be valid JSON; got: {stderr_str:?}");
    });
    assert!(
        parsed.get("error").is_some(),
        "stderr JSON must have an `error` key; got: {parsed}"
    );
}

// ============================================================================
// `talos ralph` subcommand integration tests
//
// `ralph` is a thin CLI over `harness::ralph::run_ralph`: it is NOT run-record
// persisted this cut, so these tests assert the ralph exit-code map
// (0 StopConditionMet / 20 task-side / 1 infra) and the RalphSummary JSON,
// not store records.
// ============================================================================

/// `talos ralph --help` exits 0 and prints usage text to stdout (NOT a JSON
/// error object). Mirrors `help_flag_exits_0_with_plain_help` for `run`.
#[test]
fn ralph_help_flag_exits_0_with_usage() {
    let output = Command::new(TALOS_BIN)
        .args(["ralph", "--help"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(output.status.code(), Some(0), "ralph --help must exit 0");
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout_str.contains("--stop-when") && stdout_str.contains("--objective"),
        "ralph --help must mention ralph flags; got: {stdout_str:?}"
    );
    assert!(
        !stdout_str.trim_start().starts_with('{'),
        "help must be plain text, not a JSON error object"
    );
}

/// A missing required flag (here `--objective` omitted) is a clap usage
/// error; the CLI must exit 1 (not clap's default exit 2) with a JSON
/// `{"error": ...}` on stderr.
#[test]
fn ralph_missing_required_flag_exits_1_with_json_error() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();

    let output = Command::new(TALOS_BIN)
        .args([
            "ralph",
            "--workspace",
            workspace.to_str().unwrap(),
            "--stop-when",
            "true",
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "missing --objective must exit 1"
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stderr_str.trim()).unwrap_or_else(|_| {
        panic!("stderr must be valid JSON; got: {stderr_str:?}");
    });
    assert!(
        parsed.get("error").is_some(),
        "stderr JSON must have an `error` key; got: {parsed}"
    );
}

/// A whitespace-only `--stop-when '   '` is rejected with a JSON error and
/// exit 1 BEFORE any filesystem/backend work. An empty oracle would exit 0
/// every call and declare the objective met on iteration 1 — a false-done
/// vector — so it must be rejected up front.
#[test]
fn ralph_whitespace_stop_when_exits_1_with_json_error() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();

    let output = Command::new(TALOS_BIN)
        .args([
            "ralph",
            "--workspace",
            workspace.to_str().unwrap(),
            "--objective",
            "do something",
            "--stop-when",
            "   ",
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "whitespace-only --stop-when must exit 1"
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let parsed: serde_json::Value = serde_json::from_str(stderr_str.trim()).unwrap_or_else(|_| {
        panic!("stderr must be valid JSON; got: {stderr_str:?}");
    });
    assert!(
        parsed.get("error").is_some(),
        "stderr JSON must have an `error` key; got: {parsed}"
    );

    // Rejected BEFORE any filesystem/backend work: the offload dir we passed
    // exists (we created it), but the default state dir must not have been
    // touched. The stdout must be empty (no RalphSummary printed).
    assert!(
        output.stdout.is_empty(),
        "no RalphSummary must be printed when --stop-when is rejected; got: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
}

/// `git` with inherited git-hook env removed, so it targets its own cwd repo.
fn scrubbed_git() -> std::process::Command {
    let mut cmd = std::process::Command::new("git");
    for var in [
        "GIT_DIR",
        "GIT_INDEX_FILE",
        "GIT_WORK_TREE",
        "GIT_PREFIX",
        "GIT_OBJECT_DIRECTORY",
        "GIT_COMMON_DIR",
    ] {
        cmd.env_remove(var);
    }
    cmd
}

/// Deterministic no-API-key ralph run: `git init` a temp workspace, run with
/// `TALOS_BACKEND=ollama` + `OLLAMA_MODEL=x` + `OLLAMA_BASE_URL` pointing at a
/// refused-connection port, `--stop-when 'false'`, `--max-ralph-iterations 1`.
///
/// The single inner `engine::run` hits `BackendError` (recorded on the
/// iteration, the outer loop continues), the stop-command `false` is not met
/// (exit 1, non-zero), and the single outer pass exhausts `max_outer_iterations`
/// → `RalphTerminal::MaxIterationsExhausted` → exit 20 and a `RalphSummary`
/// JSON on stdout. Mirrors `backend_error_via_refused_port_writes_store_record`
/// for the refused-connection setup.
#[test]
fn ralph_refused_ollama_exhausts_max_iterations_exit_20() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path();
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();

    // `run_ralph` does NOT run `git init` — the workspace must already be a
    // git work tree. Initialize it (and a commit-free work tree is fine: the
    // first iteration's `git status --porcelain` is empty, so no commit is
    // attempted, and the progress signal is empty so stuck advances — but
    // with max_outer_iterations=1 the loop exhausts before stuck_k fires).
    scrubbed_git()
        .arg("init")
        .current_dir(workspace)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .expect("git init must succeed");

    let output = Command::new(TALOS_BIN)
        .args([
            "ralph",
            "--workspace",
            workspace.to_str().unwrap(),
            "--objective",
            "build the thing",
            "--stop-when",
            "false",
            "--max-ralph-iterations",
            "1",
            "--offload-dir",
            offload_dir.to_str().unwrap(),
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        // Explicit `num_ctx` keeps the /api/show probe OFF: the refused
        // port must fail the FIRST TURN (BackendError at run time), not
        // backend construction (which would exit 1 before any artifacts).
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        // `ralph` self-touches its own `talos-ralph` state dir (AC-19); point
        // it at an isolated state root rather than the real
        // `$HOME/.local/state/talos`.
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    // MaxIterationsExhausted → exit code 20 (NOT 1 — the inner BackendError is
    // recorded on the iteration, the outer loop continues, and the single
    // outer pass exhausts the outer cap).
    assert_eq!(
        output.status.code(),
        Some(20),
        "ralph MaxIterationsExhausted must exit 20; stderr was: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // stdout is a machine-readable RalphSummary JSON.
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value = serde_json::from_str(stdout_str.trim()).unwrap_or_else(|_| {
        panic!("stdout must be valid RalphSummary JSON; got: {stdout_str:?}");
    });

    // Exact field set — no run_id / record_path (ralph is not persisted).
    let obj = summary.as_object().expect("summary must be an object");
    let mut keys: Vec<&str> = obj.keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        vec![
            "commit_rejects",
            "commit_retries_total",
            "objective",
            "outer_iterations",
            "terminal",
            "total_inner_iterations"
        ],
        "RalphSummary must have exactly the six expected fields; got: {summary}"
    );
    assert_eq!(
        summary
            .get("commit_retries_total")
            .and_then(serde_json::Value::as_u64),
        Some(0),
        "no hook-rejected commit, so no retry fired; got: {summary}"
    );
    assert_eq!(
        summary
            .get("commit_rejects")
            .and_then(serde_json::Value::as_u64),
        Some(0),
        "no hook-rejected commit, so no reject was counted; got: {summary}"
    );
    assert_eq!(
        summary.get("terminal").and_then(serde_json::Value::as_str),
        Some("MaxIterationsExhausted"),
        "summary terminal must be \"MaxIterationsExhausted\"; got: {summary}"
    );
    assert_eq!(
        summary.get("objective").and_then(serde_json::Value::as_str),
        Some("build the thing")
    );
    assert_eq!(
        summary
            .get("outer_iterations")
            .and_then(serde_json::Value::as_u64),
        Some(1),
        "exactly one outer pass must have run; got: {summary}"
    );
}

// ============================================================================
// `--state-retention-days`: talos prunes its own XDG state dir on run start
// ============================================================================
//
// Every test here uses `build_prune_fixture`, which creates an ISOLATED
// `XDG_STATE_HOME`/`HOME` under a fresh tempdir. This is load-bearing: an
// unmodified test that spawned `talos run` without pointing these at a
// tempdir would point the implicit prune pass at the real
// `$HOME/.local/state/talos` — exactly how the leaked
// `mined-eval/synth-task-*` debris accumulated on the dispatch hosts.

/// Seconds per day, mirroring `crates/talos/src/main.rs::SECS_PER_DAY` — kept
/// local since integration tests cannot see the binary crate's private
/// constants.
const TEST_SECS_PER_DAY: u64 = 86_400;

/// Age `path`'s own mtime by `days` days: `File::open` (works on a directory
/// opened read-only on this platform) + `set_times`. No new dependency.
fn age_dir(path: &std::path::Path, days: u64) {
    let mtime =
        std::time::SystemTime::now() - std::time::Duration::from_secs(days * TEST_SECS_PER_DAY);
    std::fs::File::open(path)
        .and_then(|f| f.set_times(std::fs::FileTimes::new().set_modified(mtime)))
        .expect("set_times must succeed on a directory opened read-only");
}

/// Fixture for `--state-retention-days` integration tests: an isolated
/// `XDG_STATE_HOME`/`HOME`, a `talos_root` (`<state_home>/talos`) holding a
/// 40-day-old `stale-task` dir and a fresh `fresh-task` dir. Tests pass
/// `--task-id live-task` and deliberately omit `--run-store`/`--offload-dir`
/// so both default under `<state_home>/talos/live-task/` and the prune root
/// IS `talos_root`.
struct PruneFixture {
    _dir: tempfile::TempDir,
    home: std::path::PathBuf,
    workspace: std::path::PathBuf,
    state_home: std::path::PathBuf,
    talos_root: std::path::PathBuf,
    aged: std::path::PathBuf,
    fresh: std::path::PathBuf,
}

fn build_prune_fixture() -> PruneFixture {
    let dir = tempfile::tempdir().expect("create temp dir");
    let home = dir.path().to_path_buf();
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    let state_home = dir.path().join("state-home");
    let talos_root = state_home.join("talos");
    let aged = talos_root.join("stale-task");
    std::fs::create_dir_all(&aged).unwrap();
    age_dir(&aged, 40);
    let fresh = talos_root.join("fresh-task");
    std::fs::create_dir_all(&fresh).unwrap();

    PruneFixture {
        _dir: dir,
        home,
        workspace,
        state_home,
        talos_root,
        aged,
        fresh,
    }
}

/// Spawn `talos run` against `fx` with the given extra CLI args and env
/// overrides, feeding `valid_spec_json()` on stdin, and return the process
/// output.
fn spawn_prune_run(
    fx: &PruneFixture,
    extra_args: &[&str],
    env_overrides: &[(&str, Option<&str>)],
) -> std::process::Output {
    let mut cmd = Command::new(TALOS_BIN);
    cmd.args([
        "run",
        "--workspace",
        fx.workspace.to_str().unwrap(),
        "--task-id",
        "live-task",
        "--attempt",
        "1",
    ])
    .args(extra_args)
    .env("TALOS_BACKEND", "ollama")
    .env("OLLAMA_MODEL", "x")
    // Port 1 on loopback is reserved; connections are always refused.
    .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    .env_remove("OLLAMA_THINK")
    .env("OLLAMA_NUM_CTX", "32768")
    .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
    .env_remove("TALOS_MAX_TOKENS")
    .env_remove("TALOS_BEDROCK")
    .env("XDG_STATE_HOME", &fx.state_home)
    .env("HOME", &fx.home)
    .env_remove("TALOS_STATE_RETENTION_DAYS");
    for (key, value) in env_overrides {
        match value {
            Some(v) => {
                cmd.env(key, v);
            }
            None => {
                cmd.env_remove(key);
            }
        }
    }
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();
    child.wait_with_output().expect("wait for talos")
}

fn read_prune_report(fx: &PruneFixture) -> serde_json::Value {
    let report_path = fx.talos_root.join("prune-last.json");
    let contents =
        std::fs::read_to_string(&report_path).expect("prune-last.json must exist after a run");
    serde_json::from_str(&contents).expect("prune-last.json must be valid JSON")
}

/// `--state-retention-days 1`: the 40-day `stale-task` dir is older than the
/// 1-day window and gets removed; `fresh-task` and this run's own
/// `live-task` dir (both created "now") survive; stdout stays a single
/// `BackendError` summary line; stderr never mentions pruning;
/// `prune-last.json` records the removal.
#[test]
fn state_retention_flag_one_day_prunes_aged_leaves_fresh_and_live() {
    let fx = build_prune_fixture();
    assert!(
        fx.aged.exists(),
        "fixture invariant: aged dir must exist before spawn"
    );
    let live_task_dir = fx.talos_root.join("live-task");

    let output = spawn_prune_run(&fx, &["--state-retention-days", "1"], &[]);

    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");
    assert!(
        !fx.aged.exists(),
        "40-day dir must be pruned under 1-day retention"
    );
    assert!(fx.fresh.exists(), "fresh dir must survive");
    assert!(
        live_task_dir.exists(),
        "this run's own live-task dir must survive"
    );

    // Worker-contract safety: exactly one stdout line, parsing as JSON with
    // outcome == "BackendError" — a prune line must never become plausible
    // last-stdout/last-stderr noise on the exit-1 infra-failure path the
    // dispatch worker classifies on.
    let stdout_str = String::from_utf8_lossy(&output.stdout);
    assert_eq!(
        stdout_str.trim().lines().count(),
        1,
        "expected exactly one stdout line; got: {stdout_str:?}"
    );
    let summary: serde_json::Value =
        serde_json::from_str(stdout_str.trim()).expect("stdout line must be valid JSON");
    assert_eq!(
        summary.get("outcome").and_then(serde_json::Value::as_str),
        Some("BackendError")
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr_str.contains("prune"),
        "stderr must never mention pruning; got: {stderr_str:?}"
    );

    let report = read_prune_report(&fx);
    assert_eq!(report["removed"], 1);
    assert_eq!(report["retention_days"], 1);
    assert_eq!(report["source"], "flag");
    assert_eq!(report["disabled"], false);
    assert!(
        report["removed_names"]
            .as_array()
            .expect("removed_names must be an array")
            .iter()
            .any(|v| v == "stale-task"),
        "removed_names must contain \"stale-task\"; got: {report}"
    );
}

/// `--state-retention-days 0` disables pruning entirely: the aged dir
/// survives, and `prune-last.json` still gets written with `disabled: true`
/// and zero counts, so an operator can confirm retention is off on a host.
#[test]
fn state_retention_flag_zero_disables_pruning() {
    let fx = build_prune_fixture();
    assert!(fx.aged.exists());

    let output = spawn_prune_run(&fx, &["--state-retention-days", "0"], &[]);

    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");
    assert!(
        fx.aged.exists(),
        "disabled retention (flag=0) must not remove anything"
    );

    let report = read_prune_report(&fx);
    assert_eq!(report["disabled"], true);
    assert_eq!(report["removed"], 0);
    assert_eq!(report["examined"], 0);
    assert_eq!(report["retention_days"], 0);
    assert_eq!(report["source"], "flag");
}

/// No `--state-retention-days` flag, `TALOS_STATE_RETENTION_DAYS=0` in the
/// child env: this proves the env fallback is wired through `env_accessor`
/// in `run_cmd` itself, not only in the pure resolver's unit tests.
#[test]
fn state_retention_env_zero_disables_pruning_wired_through_run_cmd() {
    let fx = build_prune_fixture();
    assert!(fx.aged.exists());

    let output = spawn_prune_run(&fx, &[], &[("TALOS_STATE_RETENTION_DAYS", Some("0"))]);

    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");
    assert!(
        fx.aged.exists(),
        "disabled retention (env=0) must not remove anything"
    );

    let report = read_prune_report(&fx);
    assert_eq!(report["source"], "env");
    assert_eq!(report["retention_days"], 0);
}

/// No flag, no env: the compiled 30-day default applies, so the 40-day
/// `stale-task` dir is still pruned.
#[test]
fn state_retention_default_thirty_days_prunes_aged() {
    let fx = build_prune_fixture();
    assert!(fx.aged.exists());

    let output = spawn_prune_run(&fx, &[], &[]);

    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");
    assert!(
        !fx.aged.exists(),
        "40-day dir must be pruned under the 30-day default"
    );
    assert!(fx.fresh.exists());

    let report = read_prune_report(&fx);
    assert_eq!(report["source"], "default");
    assert_eq!(report["retention_days"], 30);
}

/// Silence: a run that DOES prune (removes the aged dir) produces stderr
/// byte-identical to the same run with `--state-retention-days 0` (which
/// prunes nothing) — pruning has NO stdout/stderr writer on any path.
#[test]
fn prune_pass_produces_byte_identical_stderr_whether_or_not_it_prunes() {
    let fx_pruning = build_prune_fixture();
    let fx_disabled = build_prune_fixture();

    let pruning_output = spawn_prune_run(&fx_pruning, &["--state-retention-days", "1"], &[]);
    let disabled_output = spawn_prune_run(&fx_disabled, &["--state-retention-days", "0"], &[]);

    assert!(
        !fx_pruning.aged.exists(),
        "the pruning run must actually have removed the aged dir"
    );
    assert!(
        fx_disabled.aged.exists(),
        "the disabled run must not have removed anything"
    );

    assert_eq!(
        pruning_output.stderr, disabled_output.stderr,
        "stderr must be byte-identical whether or not a prune pass actually removed anything"
    );
    for stderr in [&pruning_output.stderr, &disabled_output.stderr] {
        let text = String::from_utf8_lossy(stderr);
        assert!(
            !text.contains("prune"),
            "stderr must never mention pruning; got: {text:?}"
        );
    }
}

// ============================================================================
// (g) Answer mode — `talos run --mode answer --schema <path>`
// ============================================================================

/// A minimal JSON Schema for an answer `result`.
fn answer_schema_json() -> &'static str {
    r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"],"additionalProperties":false}"#
}

/// The shared assertion for every answer-mode flag-shape rejection: exit 1,
/// empty stdout, exactly one line of stderr parsing as a JSON object whose
/// `error` contains `needle`, and NO run store written.
///
/// The `--run-store` non-existence check mirrors
/// `malformed_spec_stdin_exits_1_with_json_error_no_record`: it is what pins
/// the ORDERING, proving the rejection happened before the store was opened.
fn assert_answer_mode_rejection(args: &[&str], store_path: &std::path::Path, needle: &str) {
    let output = Command::new(TALOS_BIN)
        .args(args)
        // Null stdin is load-bearing: these checks must precede the input
        // read, so a wrong ordering surfaces a DIFFERENT error (or hangs on a
        // pipe) instead of the pinned substring.
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn talos");

    assert_eq!(
        output.status.code(),
        Some(1),
        "a flag-shape rejection must exit 1 (args: {args:?})"
    );
    assert!(
        output.stdout.is_empty(),
        "nothing may reach stdout; got: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = stderr_str.trim_end().lines().collect();
    assert_eq!(
        lines.len(),
        1,
        "stderr must be ONE line; got: {stderr_str:?}"
    );
    let parsed: serde_json::Value = serde_json::from_str(lines[0])
        .unwrap_or_else(|_| panic!("stderr must be valid JSON; got: {stderr_str:?}"));
    let message = parsed
        .get("error")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_else(|| panic!("stderr JSON must have a string `error`; got: {parsed}"));
    assert!(
        message.contains(needle),
        "error must contain {needle:?}; got: {message:?}"
    );

    assert!(
        !store_path.exists(),
        "no store may be opened when the invocation is rejected"
    );
}

/// AC-4: `--mode answer` without `--schema` is rejected before stdin is read.
#[test]
fn answer_mode_without_schema_exits_1_with_json_error_no_record() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let store_path = dir.path().join("run.sqlite");

    assert_answer_mode_rejection(
        &[
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--mode",
            "answer",
        ],
        &store_path,
        "--schema is required with --mode answer",
    );
}

/// AC-5: `--schema` in build mode is rejected — with the mode defaulted AND
/// with it named explicitly, so neither spelling slips through.
#[test]
fn schema_in_build_mode_exits_1_with_json_error_no_record() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let store_path = dir.path().join("run.sqlite");
    let schema_path = dir.path().join("schema.json");
    std::fs::write(&schema_path, answer_schema_json()).unwrap();

    let base: Vec<String> = vec![
        "run".to_string(),
        "--workspace".to_string(),
        dir.path().to_str().unwrap().to_string(),
        "--run-store".to_string(),
        store_path.to_str().unwrap().to_string(),
        "--schema".to_string(),
        schema_path.to_str().unwrap().to_string(),
    ];

    // (a) mode defaulted.
    let defaulted: Vec<&str> = base.iter().map(String::as_str).collect();
    assert_answer_mode_rejection(
        &defaulted,
        &store_path,
        "--schema is only valid with --mode answer",
    );

    // (b) mode named explicitly.
    let mut explicit = base.clone();
    explicit.push("--mode".to_string());
    explicit.push("build".to_string());
    let explicit: Vec<&str> = explicit.iter().map(String::as_str).collect();
    assert_answer_mode_rejection(
        &explicit,
        &store_path,
        "--schema is only valid with --mode answer",
    );
}

/// AC-8: a whitespace-only answer prompt is rejected — an empty question
/// would send the agent off to answer nothing.
#[test]
fn whitespace_only_answer_prompt_exits_1_with_json_error_no_record() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let store_path = dir.path().join("run.sqlite");
    let schema_path = dir.path().join("schema.json");
    std::fs::write(&schema_path, answer_schema_json()).unwrap();

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--mode",
            "answer",
            "--schema",
            schema_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"   \n\t\n  ")
        .unwrap();
    let output = child.wait_with_output().expect("wait for talos");

    assert_eq!(output.status.code(), Some(1), "an empty prompt must exit 1");
    assert!(output.stdout.is_empty(), "nothing may reach stdout");

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    let lines: Vec<&str> = stderr_str.trim_end().lines().collect();
    assert_eq!(
        lines.len(),
        1,
        "stderr must be ONE line; got: {stderr_str:?}"
    );
    let parsed: serde_json::Value =
        serde_json::from_str(lines[0]).expect("stderr must be valid JSON");
    let message = parsed["error"].as_str().expect("a string `error`");
    assert!(
        message.contains("answer prompt must be non-empty"),
        "got: {message:?}"
    );
    assert!(!store_path.exists(), "no store may be opened");
}

/// AC-9: a bad `--schema` is rejected before the store is opened, in all
/// three ways it can be bad.
#[test]
fn bad_schema_exits_1_before_the_store_is_opened() {
    let dir = tempfile::tempdir().expect("create temp dir");

    // (a) the path does not exist.
    let store_a = dir.path().join("a.sqlite");
    let missing = dir.path().join("no-such-schema.json");
    let missing_str = missing.to_str().unwrap().to_string();
    assert_answer_mode_rejection(
        &[
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--run-store",
            store_a.to_str().unwrap(),
            "--mode",
            "answer",
            "--schema",
            &missing_str,
        ],
        &store_a,
        "--schema",
    );
    // The error must name the supplied path, not just the flag.
    let output = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--run-store",
            store_a.to_str().unwrap(),
            "--mode",
            "answer",
            "--schema",
            &missing_str,
        ])
        .stdin(Stdio::null())
        .output()
        .expect("spawn talos");
    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr_str.contains(&missing_str),
        "the error must name the supplied path; got: {stderr_str:?}"
    );

    // (b) the file is not JSON.
    let store_b = dir.path().join("b.sqlite");
    let not_json = dir.path().join("not-json.txt");
    std::fs::write(&not_json, "this is not json at all").unwrap();
    for needle in ["--schema", "JSON"] {
        assert_answer_mode_rejection(
            &[
                "run",
                "--workspace",
                dir.path().to_str().unwrap(),
                "--run-store",
                store_b.to_str().unwrap(),
                "--mode",
                "answer",
                "--schema",
                not_json.to_str().unwrap(),
            ],
            &store_b,
            needle,
        );
    }

    // (c) valid JSON, invalid JSON Schema — parses, then fails to compile.
    let store_c = dir.path().join("c.sqlite");
    let bad_schema = dir.path().join("bad-schema.json");
    std::fs::write(&bad_schema, r#"{"type":"not-a-type"}"#).unwrap();
    assert_answer_mode_rejection(
        &[
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--run-store",
            store_c.to_str().unwrap(),
            "--mode",
            "answer",
            "--schema",
            bad_schema.to_str().unwrap(),
        ],
        &store_c,
        "invalid --schema",
    );
}

/// AC-29: the whole answer branch of `run_cmd` after flag validation, proven
/// end-to-end WITHOUT a model.
///
/// Mirrors `transcript_flag_writes_pinned_seven_lines_on_backend_error` — the
/// same refused-port Ollama setup, so the run reaches the first backend call
/// and dies there deterministically. Everything the answer branch does
/// happens BEFORE that call, so `run_start` (emitted before the first turn)
/// is a complete record of the wiring: the read-only registry, the answer
/// system prompt, the seeded question + schema, no checks, no nudges.
#[tokio::test(flavor = "current_thread")]
async fn answer_mode_end_to_end_wires_the_read_only_run() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("t").join("run.jsonl");
    let schema_path = dir.path().join("schema.json");
    std::fs::write(&schema_path, answer_schema_json()).unwrap();

    let question = "What does exit code 30 mean in this repo?";

    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            store_path.to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            "cli-test-answer",
            "--attempt",
            "1",
            "--mode",
            "answer",
            "--schema",
            schema_path.to_str().unwrap(),
            "--transcript",
            transcript_path.to_str().unwrap(),
            "--state-retention-days",
            "0",
        ])
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        // Port 1 on loopback is reserved; connections are always refused.
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env_remove("OLLAMA_THINK")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");

    // Plain, non-JSON text: in answer mode the input is the question and is
    // NEVER parsed as a `TaskSpec`.
    child
        .stdin
        .take()
        .unwrap()
        .write_all(question.as_bytes())
        .unwrap();

    let output = child.wait_with_output().expect("wait for talos");
    assert_eq!(output.status.code(), Some(1), "BackendError must exit 1");

    let stdout_str = String::from_utf8_lossy(&output.stdout);
    let summary: serde_json::Value = serde_json::from_str(stdout_str.trim())
        .unwrap_or_else(|_| panic!("stdout must be valid JSON summary; got: {stdout_str:?}"));
    assert_eq!(summary["outcome"], "BackendError");

    let stderr_str = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr_str.contains("invalid TaskSpec"),
        "the free-text question must never reach the TaskSpec parser; got: {stderr_str:?}"
    );

    // The store EXISTS — input read, schema parse + compile, and store open
    // all succeeded before the backend failed.
    assert!(
        store_path.exists(),
        "the run store must be opened once the answer wiring succeeds"
    );

    let contents = std::fs::read_to_string(&transcript_path).expect("transcript file must exist");
    let lines: Vec<serde_json::Value> = contents
        .lines()
        .map(|l| serde_json::from_str(l).expect("each transcript line is valid JSON"))
        .collect();
    assert_answer_run_start(&lines[0], question);
}

/// Everything answer mode wired, read off the `run_start` line: the
/// read-only registry, the answer system prompt, the seeded question +
/// schema, no gate, no nudges, and the recorded mode.
///
/// Factored out of `answer_mode_end_to_end_wires_the_read_only_run` so each
/// function stays under the workspace's `too_many_lines` clippy bound.
fn assert_answer_run_start(run_start: &serde_json::Value, question: &str) {
    assert_eq!(run_start["event"], "run_start");

    // The READ-ONLY registry: no `edit_file`, no `run_checks`.
    let tool_names: Vec<&str> = run_start["tools"]
        .as_array()
        .expect("tools is an array")
        .iter()
        .map(|t| t["name"].as_str().expect("each tool has a name"))
        .collect();
    assert_eq!(
        tool_names,
        vec!["bash", "finish", "list_files", "read_file"]
    );

    // The ANSWER system prompt, byte-for-byte from the harness renderer.
    let tool_lines: Vec<harness::prompt::ToolLine> = run_start["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| harness::prompt::ToolLine {
            name: t["name"].as_str().unwrap().to_string(),
            description: t["description"].as_str().unwrap_or_default().to_string(),
        })
        .collect();
    assert_eq!(
        run_start["system"],
        serde_json::Value::String(harness::prompt::render_answer_system_prompt(&tool_lines)),
        "answer mode must send the answer system prompt"
    );

    // The seed: the engine's `# Task` wrapper, then the question and the
    // schema file's bytes verbatim.
    let first_text = run_start["messages"][0]["User"]["content"][0]["Text"]
        .as_str()
        .expect("the first message's first block is text");
    assert!(
        first_text.starts_with("# Task"),
        "the seed must be wrapped under `# Task`; got: {first_text:?}"
    );
    assert!(
        first_text.contains(question),
        "the question must reach the model verbatim; got: {first_text:?}"
    );
    assert!(
        first_text.contains(answer_schema_json()),
        "the schema file's bytes must reach the model verbatim; got: {first_text:?}"
    );

    // No gate, no nudges, and the mode recorded for auditing.
    assert!(
        run_start["config"]["checks"].is_null(),
        "answer mode wires no gate this cut"
    );
    assert_eq!(run_start["config"]["max_nudges"], 0);
    assert_eq!(run_start["config"]["mode"], "answer");
}

// ============================================================================
// `talos run --instruction-file` / `--gate-command`
// ============================================================================

/// Spawn `talos run` with the refused-port environment and extra args.
/// `stdin_bytes` of `None` means null stdin. Returns the finished output.
fn run_instruction(
    dir: &std::path::Path,
    extra: &[&str],
    stdin_bytes: Option<&[u8]>,
) -> std::process::Output {
    let store = dir.join("run.sqlite");
    let mut cmd = Command::new(TALOS_BIN);
    cmd.args([
        "run",
        "--workspace",
        dir.to_str().unwrap(),
        "--run-store",
        store.to_str().unwrap(),
        "--state-retention-days",
        "0",
    ])
    .args(extra)
    .env("TALOS_BACKEND", "ollama")
    .env("OLLAMA_MODEL", "x")
    .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
    .env("OLLAMA_NUM_CTX", "32768")
    .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
    .env_remove("TALOS_MAX_TOKENS")
    .env_remove("OLLAMA_THINK")
    .env_remove("TALOS_BEDROCK")
    .env("XDG_STATE_HOME", dir.join("state-home"))
    .env("HOME", dir)
    .env_remove("TALOS_STATE_RETENTION_DAYS")
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }
    let mut child = cmd.spawn().expect("spawn talos");
    if let Some(bytes) = stdin_bytes {
        let mut stdin = child.stdin.take().unwrap();
        // BrokenPipe is fine: talos must not read stdin at all.
        let _ = stdin.write_all(bytes);
    }
    child.wait_with_output().expect("wait for talos")
}

/// Assert the run exited 1 with a one-line JSON `error` on stderr, nothing on
/// stdout, and no run store. Returns the error string.
fn assert_rejected(output: &std::process::Output, dir: &std::path::Path) -> String {
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty(), "stdout must be empty");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(stderr.trim().lines().count(), 1, "stderr: {stderr:?}");
    let v: serde_json::Value = serde_json::from_str(stderr.trim()).expect("stderr is JSON");
    assert!(!dir.join("run.sqlite").exists(), "store must not exist");
    v["error"].as_str().expect("error key").to_string()
}

fn write_file(dir: &std::path::Path, name: &str, bytes: &[u8]) -> String {
    let p = dir.join(name);
    std::fs::write(&p, bytes).unwrap();
    p.to_str().unwrap().to_string()
}

/// Run an instruction-file refused-port run with a transcript; returns
/// `(summary, run_start)`.
fn instruction_transcript_run(
    dir: &std::path::Path,
    extra: &[&str],
    stdin_bytes: Option<&[u8]>,
) -> (serde_json::Value, serde_json::Value) {
    let t = dir.join("t.jsonl");
    let mut args = vec!["--transcript", t.to_str().unwrap()];
    args.extend_from_slice(extra);
    let out = run_instruction(dir, &args, stdin_bytes);
    assert_eq!(out.status.code(), Some(1));
    let summary: serde_json::Value =
        serde_json::from_str(String::from_utf8_lossy(&out.stdout).trim()).expect("summary JSON");
    assert_eq!(summary["outcome"], "BackendError");
    let first = std::fs::read_to_string(&t).unwrap();
    let run_start = serde_json::from_str(first.lines().next().unwrap()).unwrap();
    (summary, run_start)
}

fn assert_instruction_run_start(
    run_start: &serde_json::Value,
    expected_text: &str,
    expect_checks: Option<&str>,
) {
    assert_eq!(run_start["event"], "run_start");
    assert_eq!(run_start["config"]["mode"], "build");
    assert_eq!(
        run_start["config"]["max_nudges"],
        harness::engine::DEFAULT_MAX_NUDGES
    );
    let names: Vec<&str> = run_start["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"edit_file"));
    assert_eq!(names.contains(&"run_checks"), expect_checks.is_some());
    match expect_checks {
        Some(c) => assert_eq!(run_start["config"]["checks"], c),
        None => assert!(run_start["config"]["checks"].is_null()),
    }
    let tool_lines: Vec<harness::prompt::ToolLine> = run_start["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| harness::prompt::ToolLine {
            name: t["name"].as_str().unwrap().to_string(),
            description: t["description"].as_str().unwrap_or_default().to_string(),
        })
        .collect();
    assert_eq!(
        run_start["system"],
        serde_json::Value::String(harness::prompt::render_system_prompt(
            &tool_lines,
            expect_checks
        ))
    );
    let text = run_start["messages"][0]["User"]["content"][0]["Text"]
        .as_str()
        .unwrap();
    assert_eq!(text, harness::prompt::render_task_prompt(expected_text));
    assert!(!text.contains("## Acceptance Criteria"));
    assert!(!text.contains("## Files to Modify"));
}

#[test]
fn run_help_lists_instruction_file_and_gate_command() {
    let out = Command::new(TALOS_BIN)
        .args(["run", "--help"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains("--instruction-file"));
    assert!(s.contains("--gate-command"));
}

#[test]
fn instruction_file_with_file_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let i = write_file(dir.path(), "i.md", b"do it");
    let f = write_file(dir.path(), "s.json", valid_spec_json().as_bytes());
    let out = run_instruction(dir.path(), &["--instruction-file", &i, "--file", &f], None);
    assert_rejected(&out, dir.path());
}

#[test]
fn instruction_file_with_schema_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let i = write_file(dir.path(), "i.md", b"do it");
    let s = write_file(dir.path(), "s.json", b"{}");
    let out = run_instruction(
        dir.path(),
        &["--instruction-file", &i, "--mode", "answer", "--schema", &s],
        None,
    );
    assert_rejected(&out, dir.path());
}

#[test]
fn gate_command_without_instruction_file_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let out = run_instruction(dir.path(), &["--gate-command", "true"], None);
    assert_rejected(&out, dir.path());

    let dir = tempfile::tempdir().unwrap();
    let f = write_file(dir.path(), "s.json", valid_spec_json().as_bytes());
    let out = run_instruction(dir.path(), &["--gate-command", "true", "--file", &f], None);
    assert_rejected(&out, dir.path());
}

#[test]
fn instruction_file_with_answer_mode_gives_build_only_error() {
    let dir = tempfile::tempdir().unwrap();
    let i = write_file(dir.path(), "i.md", b"do it");
    let out = run_instruction(
        dir.path(),
        &["--instruction-file", &i, "--mode", "answer"],
        None,
    );
    assert_eq!(
        assert_rejected(&out, dir.path()),
        "--instruction-file is only valid with --mode build"
    );
    assert_eq!(
        String::from_utf8_lossy(&out.stderr).trim(),
        r#"{"error":"--instruction-file is only valid with --mode build"}"#
    );
}

#[test]
fn instruction_file_missing_empty_invalid_and_blank_gate_are_input_errors() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("nope.md");
    let out = run_instruction(
        dir.path(),
        &["--instruction-file", missing.to_str().unwrap()],
        None,
    );
    let err = assert_rejected(&out, dir.path());
    assert!(
        err.starts_with(&format!(
            "failed to read instruction file `{}`: ",
            missing.display()
        )),
        "{err}"
    );

    for body in [&b""[..], &b" \n\t "[..]] {
        let i = write_file(dir.path(), "e.md", body);
        let out = run_instruction(dir.path(), &["--instruction-file", &i], None);
        assert_rejected(&out, dir.path());
        assert_eq!(
            String::from_utf8_lossy(&out.stderr).trim(),
            r#"{"error":"instruction file must be non-empty"}"#
        );
    }

    let bad = write_file(dir.path(), "bad.md", &[0xff, 0xfe]);
    let out = run_instruction(dir.path(), &["--instruction-file", &bad], None);
    let err = assert_rejected(&out, dir.path());
    assert!(
        err.starts_with("failed to read instruction file `"),
        "{err}"
    );

    let i = write_file(dir.path(), "i.md", b"do it");
    for gate in ["", "   "] {
        let out = run_instruction(
            dir.path(),
            &["--instruction-file", &i, "--gate-command", gate],
            None,
        );
        assert_rejected(&out, dir.path());
        assert_eq!(
            String::from_utf8_lossy(&out.stderr).trim(),
            r#"{"error":"--gate-command must be non-empty"}"#
        );
    }
}

#[test]
fn instruction_file_seed_is_verbatim_and_stdin_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let content = "\n## Heading\nsentinel-xyzzy é\n\n";
    let i = write_file(dir.path(), "i.md", content.as_bytes());
    let (_, run_start) = instruction_transcript_run(
        dir.path(),
        &["--instruction-file", &i],
        Some(valid_spec_json().as_bytes()),
    );
    assert_instruction_run_start(&run_start, content, None);
    let text = run_start["messages"][0]["User"]["content"][0]["Text"]
        .as_str()
        .unwrap();
    assert!(text.contains("sentinel-xyzzy"));
    assert!(!text.contains("Integration test task"));
}

#[test]
fn instruction_file_with_gate_registers_run_checks() {
    let dir = tempfile::tempdir().unwrap();
    let i = write_file(dir.path(), "i.md", b"fix the bug");
    let (_, run_start) = instruction_transcript_run(
        dir.path(),
        &["--instruction-file", &i, "--gate-command", "true"],
        None,
    );
    assert_instruction_run_start(&run_start, "fix the bug", Some("/bin/sh -c true"));
}

#[test]
fn instruction_file_explicit_mode_build_matches_default() {
    let dir = tempfile::tempdir().unwrap();
    let i = write_file(dir.path(), "i.md", b"fix the bug");
    let (_, run_start) = instruction_transcript_run(
        dir.path(),
        &["--instruction-file", &i, "--mode", "build"],
        None,
    );
    assert_instruction_run_start(&run_start, "fix the bug", None);
}

// ============================================================================
// --mcp: generic MCP client wiring (fail-open)
// ============================================================================

/// What one spawned `talos run` produced.
struct McpRun {
    code: Option<i32>,
    stderr: String,
    transcript: String,
    lines: Vec<serde_json::Value>,
    store_exists: bool,
}

/// Spawn `talos run` on the refused-port Ollama backend (the
/// `transcript_flag_writes_pinned_seven_lines_on_backend_error` setup) with
/// `extra` args. `token` sets `TALOS_MCP_TOKEN_KB`; otherwise it is removed.
/// `answer` switches to `--mode answer --schema <file>` with a free-text
/// question on stdin.
fn run_talos_mcp(extra: &[&str], token: Option<&str>, answer: bool) -> McpRun {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("ws");
    std::fs::create_dir_all(&workspace).unwrap();
    let store_path = dir.path().join("run.sqlite");
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("t").join("run.jsonl");
    let schema_path = dir.path().join("schema.json");
    std::fs::write(&schema_path, answer_schema_json()).unwrap();

    let mut args: Vec<String> = [
        "run",
        "--workspace",
        workspace.to_str().unwrap(),
        "--run-store",
        store_path.to_str().unwrap(),
        "--offload-dir",
        offload_dir.to_str().unwrap(),
        "--task-id",
        "cli-test-mcp",
        "--attempt",
        "1",
        "--transcript",
        transcript_path.to_str().unwrap(),
        "--state-retention-days",
        "0",
    ]
    .iter()
    .map(|s| (*s).to_string())
    .collect();
    if answer {
        args.extend(
            [
                "--mode",
                "answer",
                "--schema",
                schema_path.to_str().unwrap(),
            ]
            .map(str::to_string),
        );
    }
    args.extend(extra.iter().map(|s| (*s).to_string()));

    let mut cmd = Command::new(TALOS_BIN);
    cmd.args(&args)
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("OLLAMA_THINK")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    match token {
        Some(t) => cmd.env("TALOS_MCP_TOKEN_KB", t),
        None => cmd.env_remove("TALOS_MCP_TOKEN_KB"),
    };
    let mut child = cmd.spawn().expect("spawn talos");
    let input = if answer {
        "What is in this repo?"
    } else {
        valid_spec_json()
    };
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait for talos");
    let transcript = std::fs::read_to_string(&transcript_path).unwrap_or_default();
    let lines = transcript
        .lines()
        .map(|l| serde_json::from_str(l).expect("each transcript line is valid JSON"))
        .collect();
    McpRun {
        code: output.status.code(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        transcript,
        lines,
        store_exists: store_path.exists(),
    }
}

fn mcp_events(lines: &[serde_json::Value]) -> Vec<String> {
    lines
        .iter()
        .map(|l| l["event"].as_str().expect("event").to_string())
        .collect()
}

fn tool_names(run_start: &serde_json::Value) -> Vec<String> {
    run_start["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .map(|t| t["name"].as_str().expect("name").to_string())
        .collect()
}

/// The 8-line refused-backend shape with one MCP line at index 1.
fn assert_eight_lines(lines: &[serde_json::Value], mcp_event: &str) {
    let expected: Vec<String> = [
        "run_start",
        mcp_event,
        "model_request",
        "backend_error",
        "backend_error",
        "backend_error",
        "backend_error",
        "run_end",
    ]
    .map(str::to_string)
    .to_vec();
    assert_eq!(mcp_events(lines), expected);
}

fn mcp_body(req: &wiremock::Request) -> serde_json::Value {
    serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null)
}

/// A fake MCP server listing one tool, `kb_echo`. `init_status` != 200
/// makes `initialize` fail with that status and a body echoing the
/// Authorization header.
async fn fake_mcp_server(init_status: u16) -> wiremock::MockServer {
    use wiremock::matchers::{body_partial_json, method};
    use wiremock::{Mock, ResponseTemplate};
    let server = wiremock::MockServer::start().await;
    let ok = |req: &wiremock::Request, result: serde_json::Value| {
        ResponseTemplate::new(200).set_body_json(
            serde_json::json!({"jsonrpc": "2.0", "id": mcp_body(req)["id"], "result": result}),
        )
    };
    Mock::given(method("POST"))
        .and(body_partial_json(
            serde_json::json!({"method": "initialize"}),
        ))
        .respond_with(move |req: &wiremock::Request| {
            if init_status == 200 {
                ok(
                    req,
                    serde_json::json!({
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fake", "version": "1.0"},
                    }),
                )
            } else {
                let auth = req
                    .headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("none")
                    .to_string();
                ResponseTemplate::new(init_status).set_body_string(format!("denied: {auth}"))
            }
        })
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(body_partial_json(
            serde_json::json!({"method": "notifications/initialized"}),
        ))
        .respond_with(ResponseTemplate::new(202))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(body_partial_json(
            serde_json::json!({"method": "tools/list"}),
        ))
        .respond_with(move |req: &wiremock::Request| {
            ok(
                req,
                serde_json::json!({"tools": [{
                    "name": "kb_echo",
                    "description": "Echo for tests",
                    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
                }]}),
            )
        })
        .mount(&server)
        .await;
    server
}

fn mcp_flag(server: &wiremock::MockServer) -> String {
    format!("kb={}/mcp", server.uri())
}

/// AC-15: without `--mcp`, no `mcp_*` line and no stderr warning.
#[tokio::test(flavor = "current_thread")]
async fn no_mcp_flag_writes_no_mcp_lines_or_warnings() {
    let run = run_talos_mcp(&[], None, false);
    assert_eq!(run.code, Some(1));
    assert_eq!(run.lines.len(), 7);
    assert!(!run.stderr.contains("mcp_connect_failed"), "{}", run.stderr);
    assert!(
        mcp_events(&run.lines)
            .iter()
            .all(|e| !e.starts_with("mcp_"))
    );
    let stats = &run.lines[6]["stats"];
    assert_eq!(stats["mcp_tool_calls"], 0);
    assert_eq!(stats["mcp_tool_call_errors"], 0);
    for key in [
        "memory_events_sent",
        "memory_events_failed",
        "memory_events_capped",
        "memory_digests_sent",
        "memory_digests_failed",
    ] {
        assert_eq!(stats[key], 0, "{key}");
    }
}

/// AC-17(a): a refused MCP server fails open — same exit, one extra line.
#[tokio::test(flavor = "current_thread")]
async fn mcp_refused_server_fails_open() {
    let run = run_talos_mcp(&["--mcp", "kb=http://127.0.0.1:1/mcp"], None, false);
    assert_eq!(run.code, Some(1), "BackendError must exit 1");
    assert_eight_lines(&run.lines, "mcp_connect_failed");
    let f = &run.lines[1];
    assert_eq!(f["name"], "kb");
    assert!(!f["error"].as_str().expect("error").is_empty());
    assert_eq!(f["error_kind"], "transport");
    assert_eq!(f["auth"], "none");
    assert!(f["connect_ms"].is_u64());

    let warning: serde_json::Value = run
        .stderr
        .lines()
        .find_map(|l| {
            serde_json::from_str::<serde_json::Value>(l)
                .ok()
                .filter(|v| v.get("mcp_connect_failed").is_some())
        })
        .expect("one mcp_connect_failed stderr line");
    assert_eq!(warning["mcp_connect_failed"]["name"], "kb");
    assert_eq!(warning["mcp_connect_failed"]["auth"], "none");
    assert_eq!(
        warning["mcp_connect_failed"]["token_env"],
        "TALOS_MCP_TOKEN_KB"
    );
    assert_eq!(run.stderr.matches("mcp_connect_failed").count(), 1);

    let plain = run_talos_mcp(&[], None, false);
    assert_eq!(tool_names(&run.lines[0]), tool_names(&plain.lines[0]));
    assert_eq!(run.lines[0]["system"], plain.lines[0]["system"]);
}

/// AC-17(b): a connected server's tool is advertised like a native one.
#[tokio::test(flavor = "current_thread")]
async fn mcp_connected_server_registers_its_tools() {
    let server = fake_mcp_server(200).await;
    let run = run_talos_mcp(&["--mcp", &mcp_flag(&server)], None, false);
    assert_eq!(run.code, Some(1));
    assert_eight_lines(&run.lines, "mcp_connected");
    let c = &run.lines[1];
    assert_eq!(c["tools"], serde_json::json!(["kb_echo"]));
    assert_eq!(c["auth"], "none");
    assert_eq!(c["unregistered"], serde_json::json!([]));
    assert_eq!(c["server_name"], "fake");
    let tool = run.lines[0]["tools"]
        .as_array()
        .expect("tools")
        .iter()
        .find(|t| t["name"] == "kb_echo")
        .expect("kb_echo advertised");
    let mut keys: Vec<&String> = tool.as_object().expect("obj").keys().collect();
    keys.sort();
    assert_eq!(keys, ["description", "input_schema", "name"]);
    assert_eq!(tool["description"], "Echo for tests");
    assert_eq!(
        tool["input_schema"],
        serde_json::json!({"type": "object", "properties": {"text": {"type": "string"}}})
    );
    assert!(
        run.lines[0]["system"]
            .as_str()
            .expect("system")
            .contains("- kb_echo — Echo for tests")
    );
    assert!(!run.stderr.contains("mcp_connect_failed"), "{}", run.stderr);
}

/// AC-17(c): the token is sent, reported as `bearer`, and never printed.
#[tokio::test(flavor = "current_thread")]
async fn mcp_token_is_sent_and_never_printed() {
    let server = fake_mcp_server(200).await;
    let run = run_talos_mcp(&["--mcp", &mcp_flag(&server)], Some("secret-tok"), false);
    let received = server.received_requests().await.expect("captured");
    let init = received
        .iter()
        .find(|r| mcp_body(r)["method"] == "initialize")
        .expect("initialize");
    assert_eq!(
        init.headers
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
        Some("Bearer secret-tok")
    );
    assert_eq!(run.lines[1]["event"], "mcp_connected");
    assert_eq!(run.lines[1]["auth"], "bearer");
    assert!(!run.transcript.contains("secret-tok"));
    assert!(!run.stderr.contains("secret-tok"));
}

/// AC-17(c2): an echoed token in a 401 body is redacted everywhere.
#[tokio::test(flavor = "current_thread")]
async fn mcp_401_echoing_the_token_is_redacted() {
    let server = fake_mcp_server(401).await;
    let run = run_talos_mcp(&["--mcp", &mcp_flag(&server)], Some("secret-tok"), false);
    assert_eq!(run.code, Some(1));
    assert_eight_lines(&run.lines, "mcp_connect_failed");
    assert_eq!(run.lines[1]["http_status"], 401);
    assert_eq!(run.lines[1]["auth"], "bearer");
    assert!(run.stderr.contains("mcp_connect_failed"));
    assert!(!run.transcript.contains("secret-tok"));
    assert!(!run.stderr.contains("secret-tok"));
}

/// AC-17(d)/(e): malformed or ambiguous `--mcp` flags exit 1 before any I/O.
#[test]
fn mcp_bad_flags_exit_1_before_the_store() {
    for (flags, want) in [
        (vec!["--mcp", "kb"], "--mcp expects NAME=URL"),
        (
            vec!["--mcp", "kb=ftp://x"],
            "url must start with http:// or https://",
        ),
        (
            vec!["--mcp", "kb=http://a", "--mcp", "KB=http://b"],
            "both read TALOS_MCP_TOKEN_KB",
        ),
    ] {
        let run = run_talos_mcp(&flags, None, false);
        assert_eq!(run.code, Some(1), "{flags:?}");
        let last = run.stderr.lines().last().expect("stderr line");
        let v: serde_json::Value = serde_json::from_str(last).expect("JSON error");
        assert!(
            v["error"].as_str().expect("error").contains(want),
            "{flags:?}: {last}"
        );
        assert!(!run.store_exists, "{flags:?}");
        assert!(run.lines.is_empty(), "{flags:?}");
    }
}

/// AC-17(f): answer mode registers MCP tools too.
#[tokio::test(flavor = "current_thread")]
async fn mcp_tools_register_in_answer_mode() {
    let server = fake_mcp_server(200).await;
    let run = run_talos_mcp(&["--mcp", &mcp_flag(&server)], None, true);
    assert_eq!(run.code, Some(1));
    assert_eq!(run.lines[0]["config"]["mode"], "answer");
    assert_eq!(run.lines[1]["event"], "mcp_connected");
    assert!(tool_names(&run.lines[0]).contains(&"kb_echo".to_string()));
}

// ============================================================================
// `--memory` (personal-kb adapter)
// ============================================================================

/// The shared `/prevention` response fixture (one copy, in the harness crate).
const KB_FIXTURE: &str =
    include_str!("../../harness/testdata/personal_kb/prevention_response.json");

/// A one-connection fake KB: a std listener on loopback that reads ONE
/// request head (up to CRLFCRLF), replies 200 with `body`, sends the head
/// over the channel and exits (mirrors main.rs `fake_show_daemon`).
fn fake_kb(body: &str) -> (u16, std::sync::mpsc::Receiver<String>) {
    use std::io::Read as _;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind fake kb");
    let port = listener.local_addr().expect("addr").port();
    let body = body.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut byte) {
                Ok(1) => head.push(byte[0]),
                _ => break,
            }
        }
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
        let _ = tx.send(String::from_utf8_lossy(&head).into_owned());
    });
    (port, rx)
}

/// What one memory spawn left behind.
struct MemoryRun {
    stderr: String,
    lines: Vec<serde_json::Value>,
}

/// Spawn `talos run` with `run_start_line`'s argv and env plus `flags` and
/// `PERSONAL_KB_URL = kb_url`; `kb_project_file` is written to the
/// workspace's `.kb_project` when given. Asserts exit 1 (refused backend).
fn memory_run(flags: &[&str], kb_url: &str, kb_project_file: Option<&str>) -> MemoryRun {
    let dir = tempfile::tempdir().expect("create temp dir");
    let workspace = dir.path().join("workspace");
    std::fs::create_dir_all(&workspace).unwrap();
    if let Some(body) = kb_project_file {
        std::fs::write(workspace.join(".kb_project"), body).unwrap();
    }
    let offload_dir = dir.path().join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let transcript_path = dir.path().join("run.jsonl");
    let mut child = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            workspace.to_str().unwrap(),
            "--run-store",
            dir.path().join("run.sqlite").to_str().unwrap(),
            "--offload-dir",
            offload_dir.to_str().unwrap(),
            "--task-id",
            "cli-test-memory",
            "--attempt",
            "1",
            "--transcript",
            transcript_path.to_str().unwrap(),
            "--state-retention-days",
            "0",
        ])
        .args(flags)
        .env("TALOS_BACKEND", "ollama")
        .env("OLLAMA_MODEL", "x")
        .env("OLLAMA_BASE_URL", "http://127.0.0.1:1")
        .env("OLLAMA_NUM_CTX", "32768")
        .env_remove("TALOS_OLLAMA_KEEP_ALIVE")
        .env_remove("TALOS_MAX_TOKENS")
        .env_remove("OLLAMA_THINK")
        .env_remove("TALOS_BEDROCK")
        .env("XDG_STATE_HOME", dir.path().join("state-home"))
        .env("HOME", dir.path())
        .env_remove("TALOS_STATE_RETENTION_DAYS")
        .env_remove("TALOS_COMPACT_THRESHOLD_PCT")
        .env_remove("TALOS_WALL_CLOCK_SECS")
        // Hosts export a real key; never send it to a test fake.
        .env_remove("PERSONAL_KB_API_KEY")
        .env("PERSONAL_KB_URL", kb_url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();
    let output = child.wait_with_output().expect("wait for talos");
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert_eq!(
        output.status.code(),
        Some(1),
        "refused backend; stderr: {stderr}"
    );
    let lines = std::fs::read_to_string(&transcript_path)
        .expect("transcript file must exist")
        .lines()
        .map(|l| serde_json::from_str(l).expect("JSON line"))
        .collect();
    MemoryRun { stderr, lines }
}

fn no_kb_tools(run_start: &serde_json::Value) {
    let tools = run_start["tools"].as_array().expect("run_start.tools");
    assert!(
        tools
            .iter()
            .all(|t| !t["name"].as_str().unwrap_or("").starts_with("kb_")),
        "{tools:?}"
    );
}

#[test]
fn memory_off_makes_no_kb_connection() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    listener.set_nonblocking(true).expect("nonblocking");
    let port = listener.local_addr().unwrap().port();
    let run = memory_run(
        &[],
        &format!("http://127.0.0.1:{port}"),
        Some("fake-project\n"),
    );
    let err = listener
        .accept()
        .expect_err("no connection with memory off");
    assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
    assert!(
        run.lines
            .iter()
            .all(|l| l["event"] != "memory_slice" && l["event"] != "memory_advice")
    );
    assert_eq!(run.lines[0]["config"]["memory_mode"], "off");
    let run_end = run.lines.last().expect("lines");
    assert_eq!(run_end["event"], "run_end");
    for key in [
        "memory_events_sent",
        "memory_events_failed",
        "memory_events_capped",
        "memory_digests_sent",
        "memory_digests_failed",
    ] {
        assert_eq!(run_end["stats"][key], 0, "{key}");
    }
}

#[test]
fn memory_annotate_unreachable_kb_degrades_and_run_proceeds() {
    let run = memory_run(
        &["--memory", "annotate", "--kb-project", "p"],
        "http://127.0.0.1:1",
        None,
    );
    let slice = &run.lines[1];
    assert_eq!(slice["event"], "memory_slice", "{slice}");
    assert!(
        slice["degraded"]
            .as_str()
            .unwrap_or("")
            .starts_with("prevention fetch failed: unreachable"),
        "{slice}"
    );
    assert_eq!(
        slice["source"],
        "personal-kb 127.0.0.1:1 project=p gate=- index=0 dropped=0 truncated=0"
    );
    assert_eq!(slice["memory_tools"], serde_json::json!([]));
    assert_eq!(run.lines[0]["config"]["memory_mode"], "annotate");
    assert!(
        run.stderr
            .contains("warning: memory degraded to off (prevention fetch failed: unreachable"),
        "{}",
        run.stderr
    );
    no_kb_tools(&run.lines[0]);
}

#[test]
fn memory_belief_check_is_recorded_and_fails_open() {
    let run = memory_run(
        &["--memory", "belief-check", "--kb-project", "p"],
        "http://127.0.0.1:1",
        None,
    );
    assert_eq!(run.lines[0]["config"]["memory_mode"], "belief-check");
    assert_eq!(run.lines[1]["event"], "memory_slice", "{}", run.lines[1]);
    assert!(
        run.stderr.contains("warning: memory degraded to off"),
        "{}",
        run.stderr
    );
    let run_end = run.lines.last().expect("run_end");
    assert_eq!(run_end["event"], "run_end", "{run_end}");
    assert_eq!(run_end["stats"]["memory_belief_checks"], 0, "{run_end}");
    assert_eq!(
        run_end["stats"]["memory_belief_eligible_turns"], 0,
        "{run_end}"
    );
    assert!(!run.lines.iter().any(|l| l["event"] == "belief_check"));
}

#[test]
fn memory_deny_once_fake_kb_appends_slice() {
    let (port, rx) = fake_kb(KB_FIXTURE);
    let run = memory_run(
        &["--memory", "deny-once"],
        &format!("http://127.0.0.1:{port}"),
        Some("# comment\n\nfake-project\n"),
    );
    let head = rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("talos made no /prevention request");
    let first = head.lines().next().unwrap_or("");
    assert!(first.starts_with("GET /api/kb/prevention?"), "{head}");
    assert!(first.contains("project=fake-project"), "{head}");
    assert!(first.contains("session_id="), "{head}");
    let sent_session = first
        .split(['?', '&', ' '])
        .find_map(|kv| kv.strip_prefix("session_id="))
        .expect("session_id query param")
        .replace("%3A", ":");
    assert!(
        sent_session.starts_with("talos:cli-test-memory:1:"),
        "{head}"
    );
    assert!(!head.contains("cwd="), "{head}");
    let lower = head.to_ascii_lowercase();
    assert!(
        lower.contains("authorization: bearer local-no-auth"),
        "{head}"
    );
    assert!(lower.contains("x-kb-harness: talos"), "{head}");
    assert!(lower.contains("x-kb-mode: headless"), "{head}");

    let fixture: serde_json::Value = serde_json::from_str(KB_FIXTURE).unwrap();
    let slice_text = fixture["slice_text"].as_str().unwrap();
    let run_start = &run.lines[0];
    assert_eq!(run_start["config"]["memory_mode"], "deny-once");
    assert!(
        run_start["system"]
            .as_str()
            .unwrap()
            .ends_with(&format!("\n\n# Knowledge base memory\n\n{slice_text}")),
        "{}",
        run_start["system"]
    );
    let slice = &run.lines[1];
    assert_eq!(slice["event"], "memory_slice", "{slice}");
    assert_eq!(slice["items"], 2);
    assert_eq!(slice["chars"], 230);
    assert_eq!(slice["degraded"], serde_json::Value::Null);
    assert_eq!(
        slice["source"],
        format!(
            "personal-kb 127.0.0.1:{port} project=fake-project gate=on tool_map=6 index=1 dropped=0 truncated=0"
        )
    );
    assert_eq!(slice["memory_tools"], serde_json::json!([]));
    assert_eq!(slice["memory_tools_dropped"], serde_json::json!([]));
    assert_eq!(slice["kb_session_id"], sent_session.as_str(), "{slice}");
    no_kb_tools(run_start);
    // The fake serves one connection, so the KB MCP connect fails open.
    assert!(
        run.stderr.contains("\"mcp_connect_failed\"") && run.stderr.contains("PERSONAL_KB_API_KEY"),
        "{}",
        run.stderr
    );
    assert!(
        run.lines
            .iter()
            .any(|l| l["event"] == "mcp_connect_failed" && l["name"] == "kb")
    );
    // The one-connection fake is gone by flush time, so the final turn
    // digest is refused and counted as failed.
    let stats = &run.lines.last().expect("lines")["stats"];
    assert_eq!(stats["memory_digests_failed"], 1, "{stats}");
    assert_eq!(stats["memory_digests_sent"], 0, "{stats}");
}

/// A multi-connection fake KB: accepts up to `max_conns` connections in
/// turn, reads each request head (up to CRLFCRLF) and then exactly
/// `Content-Length` body bytes, and answers `GET /api/kb/prevention` with
/// `prevention_body`, `POST /api/kb/turn` with a `recorded` response, and
/// anything else 404 — always `Connection: close`. Every `(head, body)` is
/// sent over the channel.
fn fake_kb_multi(
    prevention_body: &str,
    max_conns: usize,
) -> (u16, std::sync::mpsc::Receiver<(String, String)>) {
    use std::io::Read as _;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind fake kb");
    let port = listener.local_addr().expect("addr").port();
    let prevention_body = prevention_body.to_string();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..max_conns {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                match stream.read(&mut byte) {
                    Ok(1) => head.push(byte[0]),
                    _ => break,
                }
            }
            let head = String::from_utf8_lossy(&head).into_owned();
            let length = head
                .lines()
                .find_map(|l| {
                    let (name, value) = l.split_once(':')?;
                    name.trim()
                        .eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let mut body = vec![0u8; length];
            let _ = stream.read_exact(&mut body);
            let first = head.lines().next().unwrap_or("");
            let (status, reply) = if first.starts_with("GET /api/kb/prevention") {
                ("200 OK", prevention_body.clone())
            } else if first.starts_with("POST /api/kb/turn ") {
                (
                    "200 OK",
                    r#"{"recorded":true,"reason":"recorded","redactions":[]}"#.to_string(),
                )
            } else {
                ("404 Not Found", String::new())
            };
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            let _ = tx.send((head, String::from_utf8_lossy(&body).into_owned()));
        }
    });
    (port, rx)
}

#[test]
fn memory_annotate_posts_a_final_turn_digest() {
    let (port, rx) = fake_kb_multi(KB_FIXTURE, 8);
    let run = memory_run(
        &["--memory", "annotate"],
        &format!("http://127.0.0.1:{port}"),
        Some("fake-project\n"),
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut received = Vec::new();
    while !received
        .iter()
        .any(|(h, _): &(String, String)| h.starts_with("POST /api/kb/turn "))
    {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        received.push(
            rx.recv_timeout(left)
                .expect("talos made no /api/kb/turn POST"),
        );
    }
    while let Ok(more) = rx.try_recv() {
        received.push(more);
    }
    let turns: Vec<&(String, String)> = received
        .iter()
        .filter(|(h, _)| h.starts_with("POST /api/kb/turn "))
        .collect();
    assert_eq!(turns.len(), 1, "{received:?}");
    let (head, body) = turns[0];
    let lower = head.to_ascii_lowercase();
    for needle in [
        "authorization: bearer local-no-auth",
        "x-kb-harness: talos",
        "x-kb-mode: headless",
        "x-kb-engine: x",
    ] {
        assert!(lower.contains(needle), "{needle}: {head}");
    }
    let body: serde_json::Value = serde_json::from_str(body).expect("JSON digest");
    let session = body["session_id"].as_str().expect("session_id");
    assert!(session.starts_with("talos:cli-test-memory:1:"), "{body}");
    assert_eq!(body["event_id"], format!("{session}:0"));
    assert_eq!(body["turn_index"], 0);
    assert_eq!(body["harness"], "talos");
    assert_eq!(body["mode"], "headless");
    assert_eq!(body["items"], serde_json::json!([]));
    assert_eq!(body["final_message"], serde_json::Value::Null);
    assert_eq!(body["truncated"], false);
    assert!(
        body["user_prompt"]
            .as_str()
            .expect("user_prompt")
            .contains("Integration test task"),
        "{body}"
    );
    let slice = run
        .lines
        .iter()
        .find(|l| l["event"] == "memory_slice")
        .expect("memory_slice");
    assert_eq!(slice["kb_session_id"], session);
    let stats = &run.lines.last().expect("lines")["stats"];
    assert_eq!(stats["memory_digests_sent"], 1, "{stats}");
    assert_eq!(stats["memory_digests_failed"], 0, "{stats}");
}

#[test]
fn run_help_lists_memory_flags() {
    let output = Command::new(TALOS_BIN)
        .args(["run", "--help"])
        .output()
        .expect("spawn talos");
    assert_eq!(output.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&output.stdout);
    for needle in [
        "--memory",
        "--kb-project",
        "possible values: off, annotate, deny-once, belief-check",
        "possible values: build, answer",
    ] {
        assert!(stdout.contains(needle), "{needle}: {stdout}");
    }
}

#[test]
fn memory_flag_rejects_an_unknown_mode() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let output = Command::new(TALOS_BIN)
        .args([
            "run",
            "--workspace",
            dir.path().to_str().unwrap(),
            "--memory",
            "deny_once",
        ])
        .stdin(Stdio::null())
        .output()
        .expect("spawn talos");
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    let line = stderr.trim();
    assert_eq!(line.lines().count(), 1, "{stderr}");
    let v: serde_json::Value = serde_json::from_str(line).expect("JSON error line");
    assert!(
        v["error"].as_str().unwrap_or("").contains("deny_once"),
        "{v}"
    );
}

// ============================================================================
// TALOS_OLLAMA_KEEP_ALIVE end to end
// ============================================================================

/// Spawn `talos run` against `base_url` with `TALOS_OLLAMA_KEEP_ALIVE` set to
/// `keep_alive` (or removed). Returns the process output and the store path.
fn run_with_keep_alive(
    dir: &std::path::Path,
    base_url: &str,
    keep_alive: Option<&str>,
) -> (std::process::Output, std::path::PathBuf) {
    let store_path = dir.join("run.sqlite");
    let offload_dir = dir.join("offload");
    std::fs::create_dir_all(&offload_dir).unwrap();
    let mut cmd = Command::new(TALOS_BIN);
    cmd.args([
        "run",
        "--workspace",
        dir.to_str().unwrap(),
        "--run-store",
        store_path.to_str().unwrap(),
        "--offload-dir",
        offload_dir.to_str().unwrap(),
        "--task-id",
        "cli-keep-alive",
        "--attempt",
        "1",
        "--state-retention-days",
        "0",
    ])
    .env("TALOS_BACKEND", "ollama")
    .env("OLLAMA_MODEL", "x")
    .env("OLLAMA_BASE_URL", base_url)
    .env("OLLAMA_NUM_CTX", "32768")
    .env_remove("OLLAMA_THINK")
    .env_remove("TALOS_BEDROCK")
    .env("XDG_STATE_HOME", dir.join("state-home"))
    .env("HOME", dir)
    .env_remove("TALOS_STATE_RETENTION_DAYS");
    match keep_alive {
        Some(v) => cmd.env("TALOS_OLLAMA_KEEP_ALIVE", v),
        None => cmd.env_remove("TALOS_OLLAMA_KEEP_ALIVE"),
    };
    let mut child = cmd
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn talos");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(valid_spec_json().as_bytes())
        .unwrap();
    (
        child.wait_with_output().expect("wait for talos"),
        store_path,
    )
}

/// A mock Ollama whose `/api/chat` answers a non-retryable 400.
async fn bad_request_ollama() -> wiremock::MockServer {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, ResponseTemplate};
    let server = wiremock::MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(
            ResponseTemplate::new(400).set_body_json(serde_json::json!({"error": "test"})),
        )
        .mount(&server)
        .await;
    server
}

/// Run against the mock; return the first `/api/chat` body and the
/// recorded `backend_settings` JSON.
async fn keep_alive_e2e(keep_alive: Option<&str>) -> (serde_json::Value, serde_json::Value) {
    use harness::engine::run_id;
    use harness::store::{RunStore as _, SqliteRunStore};
    let server = bad_request_ollama().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let (output, store_path) = run_with_keep_alive(dir.path(), &server.uri(), keep_alive);
    assert_eq!(output.status.code(), Some(1), "400 must exit 1");
    let received = server.received_requests().await.expect("captured");
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).expect("json body");
    let store = SqliteRunStore::open(&store_path).expect("store");
    let record = store
        .load(&run_id("cli-keep-alive", 1))
        .await
        .expect("load")
        .expect("record exists");
    let settings = serde_json::to_value(record.backend_settings.expect("settings")).unwrap();
    (body, settings)
}

#[tokio::test(flavor = "current_thread")]
async fn keep_alive_duration_reaches_wire_and_record() {
    let (body, settings) = keep_alive_e2e(Some("10m")).await;
    assert_eq!(body["keep_alive"], "10m");
    assert!(body["options"].get("keep_alive").is_none());
    assert_eq!(settings["keep_alive"], "10m");
}

#[tokio::test(flavor = "current_thread")]
async fn keep_alive_forever_is_a_number_on_the_wire_and_a_string_in_the_record() {
    let (body, settings) = keep_alive_e2e(Some("-1")).await;
    assert_eq!(body["keep_alive"], -1);
    assert!(body["keep_alive"].is_number());
    assert_eq!(settings["keep_alive"], "-1");
}

#[tokio::test(flavor = "current_thread")]
async fn keep_alive_unset_is_absent_from_wire_and_record() {
    let (body, settings) = keep_alive_e2e(None).await;
    assert!(body.get("keep_alive").is_none());
    assert!(settings.get("keep_alive").is_none());
}

#[test]
fn keep_alive_invalid_exits_1_naming_var_and_value() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (output, _) = run_with_keep_alive(dir.path(), "http://127.0.0.1:1", Some("bogus"));
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("TALOS_OLLAMA_KEEP_ALIVE") && stderr.contains("bogus"),
        "{stderr}"
    );
}
