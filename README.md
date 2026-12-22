# harness-design

A learning project to understand agent harness design by building one in Rust —
intended to serve as a headless-dispatch build engine for Agent GTD, supporting
Anthropic API models (Haiku/Sonnet/Opus), AWS Bedrock (Converse API), and local Ollama models. See
[`CLAUDE.md`](./CLAUDE.md) for goals.

## Dev setup

Requires Rust (pinned in `rust-toolchain.toml`; install via
[rustup](https://rustup.rs)). Install the quality-gate tooling as prebuilt
binaries:

```bash
# cargo-binstall (one-time): https://github.com/cargo-bins/cargo-binstall
cargo binstall -y cargo-nextest cargo-llvm-cov cargo-deny cargo-machete \
  typos-cli cargo-sort cargo-release cocogitto
# lefthook + gitleaks are not on binstall — grab their GitHub release binaries
# and put them on PATH (e.g. ~/.cargo/bin).
```

Activate the git hooks (every fresh clone must do this):

```bash
lefthook install
```

## Build & test

```bash
cargo build --workspace
cargo nextest run --workspace      # fast test runner
cargo test --doc --workspace -- --test-threads=4  # doctests (nextest skips these)
```

## Backends

`harness::openrouter::OpenRouterBackend` is a library backend consumed in-process;
it is not selectable from `talos`.

`talos run` selects a model backend from the environment (see `backend_from_env` in `crates/talos/src/main.rs`). Precedence: a `TALOS_BEDROCK` value that is non-empty after trimming selects the AWS Bedrock backend (Converse API) ahead of everything else; otherwise `TALOS_BACKEND` picks `anthropic` (default) or `ollama`.

- `TALOS_BEDROCK` — set to any non-empty (after `.trim()`) value to run on AWS Bedrock (Converse API) instead of the Anthropic API or Ollama. This is for work machines that cannot call the Anthropic API directly. Credentials AND region resolve via the standard AWS chain (env/profile/SSO/IMDS — no keys in source). It wins over `TALOS_BACKEND` / `ANTHROPIC_*` / `OLLAMA_*`; an unset, empty, or whitespace-only value falls through to the `TALOS_BACKEND` match. Only `claude-haiku-5-5` / `claude-sonnet-5-5` / `claude-opus-5-5` (via `ANTHROPIC_MODEL`) are mapped to Bedrock inference-profile ids; anything else is rejected at construction.
- `TALOS_BACKEND` — `anthropic` (default when unset) | `ollama`.
- `ANTHROPIC_API_KEY` — required for the anthropic backend.
- `ANTHROPIC_MODEL` — optional. Used by both backends; default `claude-haiku-4-5` for anthropic and `claude-haiku-5-5` under `TALOS_BEDROCK`.
- `OLLAMA_MODEL` — required for ollama.
- `OLLAMA_BASE_URL` — optional; default `http://localhost:11434`.
- `OLLAMA_API_KEY` — optional bearer token.
- `OLLAMA_NUM_CTX` — optional. A non-empty `u32` is used verbatim and NO probe is made; empty/whitespace is treated as unset. When unset and `OLLAMA_BASE_URL` is a localhost/`127.0.0.1` URL, talos probes the daemon's `POST /api/show` and pins the model's own advertised context length — a probe failure exits `1` with a JSON error on stderr rather than falling back to a constant. When unset and the base URL is non-localhost (Ollama Cloud, a LAN host), no `num_ctx` is set (Ollama's own default applies), so set this variable explicitly for those topologies.
- `OLLAMA_THINK` — `off|on|low|medium|high|max`.
- `TALOS_MAX_TOKENS` — optional positive `u32`; the env equivalent of `talos run --max-tokens` (every backend; `talos ralph` ignores it). The flag wins; an invalid or zero value exits `1`. Unset, Ollama's derived per-turn output cap (`num_ctx - prompt - 16384`) is clamped to 131072 (run record source `clamped`) so cloud models with an output cap below their context (e.g. mistral-large-4) don't reject turn 1.
- `TALOS_OLLAMA_KEEP_ALIVE` — optional; integer seconds (`-1` keep loaded forever, `0` unload right after the response) or a Go-style duration like `10m`/`1h30m`/`500ms`, sent as the top-level `keep_alive` field on every `/api/chat` request. A request value overrides the Ollama server's own default; unset/empty omits the field, so the server's `OLLAMA_KEEP_ALIVE` default applies. It is deliberately NOT named `OLLAMA_KEEP_ALIVE`: that is the Ollama *server's* variable, and a client reading it would silently inherit a server value (e.g. `-1`) from a shared environment — the opposite of freeing the GPU. Invalid values exit `1` before any probe. To verify on the host, run `ollama ps` after a run: the `UNTIL` column should show the requested expiry (or the model gone for `0`), not "Forever".
- `TALOS_STATE_RETENTION_DAYS` — optional `u64` days of age-based retention talos applies to its own XDG state dir (`run.sqlite`, `offload/`, transcripts) on every `talos run` start; precedence is `--state-retention-days` flag > this env var > the compiled default of `30`, `0` disables pruning entirely, the env fallback does NOT survive dispatch's sudo boundary (only `TALOS_BACKEND` is kept), and the result is recorded per host in `<state-root>/talos/prune-last.json`.
- `--transcript` — opt-in JSONL run transcript, off by default; a bare `--transcript` defaults to `transcript.jsonl` in the run's state dir next to `run.sqlite`, while `--transcript <path>` uses that path verbatim (no env fallback — see `RunArgs::transcript` in `crates/talos/src/main.rs`).

## Answer mode (`talos run --mode answer`)

**Answer mode** turns talos into a sub-agent that returns *data* instead of a diff: `talos run --mode answer --schema result.json` reads a free-text question (stdin or `--file`), investigates the workspace, and terminates with a `finish(answer)` whose `result` payload conforms to the JSON Schema you supplied. It is the talos-side half of the "talos as the sub-agent of a dynamic workflow" design — see `docs/design/06-answer-mode-and-workflows.md`.

```bash
echo 'Which crates depend on the exec module, and why?' | \
talos run \
  --workspace /path/to/repo \
  --mode answer \
  --schema /path/to/result-schema.json \
  --task-id answer-exec-deps
# exit 40; stdout carries the validated payload at .disposition.Answer.result
```

- **`--mode <build|answer>`** (default `build`) — `build` is the pre-existing `TaskSpec` path, unchanged. `answer` REQUIRES `--schema`; `build` REJECTS it. Both shape errors are checked *before* stdin is read, so a wrongly flagged invocation fails immediately instead of blocking on a pipe.
- **`--schema <path>`** — the JSON Schema the answer's `result` must satisfy. Its raw bytes are shown to the model (key order and formatting survive verbatim) and separately compiled into the validator the harness enforces; a schema-invalid `result` is fed back as a tool-result error, not a termination. The path is used exactly as supplied — resolved against the process CWD, not canonicalized, not confined to `--workspace`, the same as `--file`.
- **Read-only tool registry.** An answer run gets `read_file`, `list_files`, `bash` and `finish` — no `edit_file`, and no `run_checks` (there is no `TaskSpec`, hence no gate command, this cut). Answer-mode `read_file` is the line-numbered variant: each returned line is prefixed with its 1-based absolute line number (`N<TAB>`, like `cat -n`) so agents can cite line references — safe precisely because there is no `edit_file` whose exact-match `old_string` the prefix could poison; build mode keeps raw output for that reason. Dropping `edit_file` is the convenience, not the enforcement: it keeps many answer agents sharing one checkout off each other's toes and stops the prompt advertising a capability the run would then reject.
- **The tree-UNCHANGED precondition (the enforcement).** Build mode requires evidence that work *happened* before it accepts `finish(done)`. Answer mode inverts it: an accepted `finish(answer)` requires the working tree to be **unchanged** relative to the run-start baseline. A changed tree is rejected with the changed paths as evidence and the loop continues, so an agent that wrote a scratch file can revert and finish. The rule holds no matter which tool did the mutating — `bash` included. An *unobservable* workspace (not a git work tree, `git` missing, the status call timed out) fails **open** and is recorded: the accepted `Disposition::Answer` carries `change: Unobservable{reason}` and `RunStats::tree_baseline_unobservable` is `true`, so you can always tell a verified read-only answer from an unverifiable one. Symmetrically, `finish(done)` and `finish(already_satisfied)` are rejected in answer mode with steering toward `answer`.
- **Exit 40**, not 0, 20 or 30. `agent-gtd-dispatch`'s `talos.py::map_talos_result` sets `push=True` only on exit 0 with parseable stdout (talos.py:285-306) — and a validated answer has nothing to push, so 0 would be wrong. It is not a task failure, so 20 would be wrong. It is not an already-satisfied build run, so 30 would be wrong; keeping 40 distinct from 30 lets a future mapper arm tell answer-with-payload from already-satisfied. Today both 30 and 40 fall to that mapper's unknown-exit-code catch-all (talos.py:342-346), which fails safe (status `failed`, `push=False`) — the right landing spot until the worker grows an arm for answer mode. Answer mode is deliberately unreachable from dispatch in this cut.
- **Reading the result.** `RunSummary` gains no field: the payload rides out on stdout through the embedded, externally-tagged `Disposition`, so the orchestrator's read path is `.disposition.Answer.result`, with `.disposition.Answer.change` as the read-only evidence.

Two operator notes:

1. **Concurrent answer agents on one host MUST each pass a distinct `--task-id`** (or a distinct `--run-store` plus `--offload-dir`). The default `talos-run` resolves to one state dir and one run id (`talos-run:1`), so parallel runs would collide on the same `run.sqlite` and the same run record.
2. **`tree_dirty` and `mutating_iters` are not the read-only oracle.** In answer mode they count *successful `bash` calls*, not observed tree changes, so a run that only grepped will still report them set. The authoritative read-only evidence is `Disposition::Answer.change` (and, on a transcript, the `run_end` stats `edit_file_calls_ok` and any `finish_rejection: "modified_workspace"` rows).

## Instruction-file mode (`talos run --instruction-file`)

**Instruction-file mode** runs build mode on a free-text instruction instead of a `TaskSpec`: `talos run --instruction-file instruction.md` reads the file and uses its bytes as the seed.

```bash
talos run --workspace /app --instruction-file instruction.md --gate-command 'uv run pytest -q' --task-id harbor --transcript /logs/agent/transcript.jsonl
```

The file bytes are the seed verbatim, wrapped only by the engine's shared `# Task` heading like every other seed (no trim, no TaskSpec template).

The flag conflicts with `--file`, `--schema` and `--mode answer`, and stdin is not read.

`--gate-command` requires `--instruction-file`, must be non-empty, and is registered as `run_checks` exactly like `TaskSpec.gate_command` (finish-recovery armed, `finish(done)` claim-verified). Omitting it means no checks.

The transcript's `run_start.messages[0]` first Text block equals `# Task` + blank line + the instruction file bytes, and input mode and gate presence are recorded only in `run_start`, so pass `--transcript` when a run must be auditable.

## Memory (`talos run --memory`)

`--memory` connects a run to the personal knowledge base: it enables the KB's session slice (known gotchas appended to the system prompt), `before_tool` advice on `bash` calls that match a KB lesson, and the KB's MCP tools (`kb_search` and friends, from `<PERSONAL_KB_URL>/mcp`).

```bash
PERSONAL_KB_URL=http://127.0.0.1:8765 talos run --workspace /app --memory deny-once --kb-project harness-design --transcript run.jsonl < task.json
```

The four modes: `off` (the default; byte-identical to a talos without memory), `annotate` (slice, KB tools, and a KB fact appended to each matching `bash` result), `deny-once` (as `annotate`, but the first matching `bash` call per KB entry is refused, at most 2 per run, and an unchanged retry is allowed), and `belief-check` (as `annotate`, plus a pre-dispatch check: after each turn with a non-finish call, the turn's text and reasoning go to the KB's `/api/kb/belief-check` under a 2 s fail-open bound, and a match at or above the server's threshold suppresses every call of that turn with a `[KB belief-check]` tool result carrying the corrected fact).

The KB project is `--kb-project` when given; otherwise the first non-comment line of the nearest `.kb_project` file at or above `--workspace`; with neither, memory is degraded to off.

`PERSONAL_KB_URL` (default `http://127.0.0.1:8765`, no credentials in the URL) and `PERSONAL_KB_API_KEY` (sent as a Bearer token; a loopback URL with no key uses `local-no-auth`, a remote URL with no key degrades memory) are read only when `--memory` is not `off`.

Memory fails open: a missing project, an unreachable or misconfigured KB, or a malformed response prints one `warning: memory degraded to off (...)` line and the run proceeds with an unchanged exit code; a failed KB MCP connect only drops the KB tools. The transcript's `memory_slice` line records the source, the slice size and any degraded reason.

## Harbor adapter

`harbor/` is a small uv-managed Python package, `talos_harbor`, whose `TalosAgent` runs talos as a [Harbor](https://github.com/harbor-framework/harbor) installed agent inside a trial container (`--agent-import-path talos_harbor.agent:TalosAgent`). See [`harbor/README.md`](./harbor/README.md) for usage from another repo, the trial-image requirements, and its gate chain. Tier-2 mined tasks run on Harbor through `scripts/tier2-harbor.sh`; the runbook is [`docs/design/10-tier2-on-harbor.md`](./docs/design/10-tier2-on-harbor.md).

## Ralph mode (`talos ralph`)

The **Ralph loop** drives an agent toward an objective by re-invoking the inner engine with a **fresh context every outer iteration** — durable state lives *outside* the context window (the code on disk, the git history, and a notes file the agent reads-then-appends), so each pass starts cold and still makes forward progress. Each iteration does exactly one unit of work; the **harness owns a git commit per iteration** (a deliberate ralph-only exception to the worker-owns-git rule). Distinct from finish-recovery (which nudges the *same* context when a gate is red) — Ralph *restarts* the context. Core: `crates/harness/src/ralph.rs`.

Two commands, deliberately **never collapsed** — get this wrong and the loop misbehaves:

- **`--gate` (inner, per-iteration):** the `run_checks` command the inner engine uses to verify a `finish(done)` claim. The harness forces the agent to loop until this is green *before* it can finish, so the tree is already green when the per-iteration commit fires.
- **`--stop-when` (outer objective oracle):** a command run via `/bin/sh -c` whose exit `0` means "objective met, stop the whole loop." This is the goal, not the per-iteration bar.

**The load-bearing gotcha (why gate ≠ stop-when):** ralph commits ONLY green `finish(done)` finishes — the harness guarantees the inner `--gate` set is green *before* it commits, so the per-iteration `git commit` (which runs the repo's pre-commit hook and is **not** `--no-verify`'d) sees a green tree. Any *non-green* inner outcome, OR a green commit whose pre-commit hook rejects it, is **reverted** to the last green commit (`git reset --hard HEAD` + `git clean -fd`, ignored files like `target/` preserved, the iteration's `PROGRESS.md` append discarded — a clean do-over) and the loop retries with a fresh context. After `--max-do-overs` (default 3) *consecutive* do-overs with no green commit between them, the loop terminates with a `DoOversExhausted` terminal (exit 20, a task-side failure like `Stuck` — not the exit-1 infra `Error`). So the pre-commit hook must be **check-only** (never a `--fix`/formatter hook that mutates — see kb-03099) and must match the inner `--gate` set. Two things must **not** be in the commit hook: (1) the `--stop-when` threshold (e.g. a coverage floor) — it's false until the objective is met, so it would fail every commit and burn do-overs; and (2) a **conventional-commit-msg** hook — ralph's commit messages are `ralph: iteration N — <objective>`, which such a hook rejects.

Example — grind an unhealthy repo up to 90% test coverage on a local Ollama model:

```bash
TALOS_BACKEND=ollama OLLAMA_MODEL=qwen3.6:35b OLLAMA_BASE_URL=http://localhost:11434 OLLAMA_THINK=on \
talos ralph \
  --workspace /path/to/repo \
  --objective 'Raise coverage to 90%. Each iteration: run coverage, pick the single highest-value untested function, write ONE test for it, verify it passes, append a note to PROGRESS.md, then finish.' \
  --stop-when 'uv run --frozen pytest --cov=<pkg> --cov-fail-under=90 -q' \
  --gate 'uv run --frozen ruff check . && uv run --frozen ruff format --check . && uv run --frozen pytest -q' \
  --notes-file PROGRESS.md \
  --max-ralph-iterations 25
```

The workspace **must already be a git work tree** — `run_ralph` does *not* run `git init`. Backend selection reuses the same `TALOS_BEDROCK` / `TALOS_BACKEND` / `ANTHROPIC_*` / `OLLAMA_*` env as `talos run`. Other flags: `--inner-max-iterations` (inner cap per pass, default 500), `--stuck-k` (consecutive no-progress passes before giving up — progress = a git diff *outside* the notes file, default 3), `--max-do-overs` (consecutive non-green / rejected-green-commit do-overs before `DoOversExhausted` — each reverted to the last green commit — default 3), `--ralph-wall-clock-secs` (0 = unbounded; also `TALOS_RALPH_WALL_CLOCK_SECS`), `--stop-when-timeout-secs` / `--gate-timeout-secs` (default 300). Ralph is **not** run-record persisted this cut — it prints a `RalphSummary` JSON (objective / terminal / outer_iterations / total_inner_iterations) to stdout and exits: **0** `StopConditionMet` · **20** `Stuck` / `MaxIterationsExhausted` / `TimeBudgetExhausted` / `DoOversExhausted` · **1** `Error` (git/spawn/revert failure). Watch progress via the `ralph: iteration N` commits and the notes file, not stdout.

## Quality gates

Run by lefthook locally and re-run in CI (`.github/workflows/ci.yml`), which is
the real enforcement boundary since local hooks can be skipped with
`--no-verify`.

| Stage | Gates |
|---|---|
| commit-msg | conventional commits (`cog verify`) |
| pre-commit | `cargo fmt --check`, `cargo clippy -- -D warnings`, `typos`, `cargo sort --check`, `gitleaks`, `cargo nextest run` |
| pre-push | coverage `--fail-under-lines 98`, `cargo test --doc`, `cargo machete`, `cargo deny check` |
| CI (scheduled) | `cargo audit` (advisories disclosed after merge) |

What the Rust compiler enforces for free (so there's no separate gate): full
type checking, null-safety (`Option`), memory/thread safety (borrow checker),
match exhaustiveness, unused imports/variables, and `unsafe` is `forbid`-den
project-wide. The gates only add what rustc can't see.

**Docs-only skip:** `scripts/docs-only.sh` is a fail-safe predicate wired into `lefthook.yml` via `skip:` blocks: pre-commit `clippy` + `test` and all four pre-push gates (`coverage`, `doctest`, `machete`, `deny`) skip themselves when EVERY changed path is under `docs/` or is a top-level `*.md`. The skip is proof-based and fail-safe — an empty changeset, a mixed changeset, a rename out of a source directory, a missing upstream, or a broken/deleted predicate all run everything. The pre-push skip additionally requires a configured upstream, so the first `git push -u` of a new branch always runs every gate. CI always runs the full set and is the audit for a wrong local skip: if CI fails clippy/test/coverage on a commit whose local hook printed `(skip) by condition`, `scripts/docs-only.sh` has regressed — and `lefthook run pre-commit --verbose` shows the resolved path list and the `docs-only:` reason line.

**Coverage ratchet:** the `--fail-under-lines` literal lives in `lefthook.yml`
and `.github/workflows/ci.yml`. Bump both upward as coverage improves; never let
it regress.

## Release

Decoupled from deploy (matches the Python projects). At a meaningful boundary:

```bash
./release.sh   # cog bump --auto -> tag -> push origin main --tags
```

## Publishing talos to the dispatch fleet

talos is self-hosting — we dispatch talos features to talos — so the binary
changes every wave. Rather than each dispatch host compiling it (slow, especially
the aarch64 Pi), the fast x86_64 dev box builds **both** arches and publishes them
to an artifact host over ssh; the fleet's `talos-update.sh`
(in `agent-gtd-dispatch`) then just pulls the binary.

```bash
./scripts/publish-talos.sh    # gate -> build x86_64 + aarch64 -> scp to the artifact host -> advance 'latest'
```

- **Version token.** `talos --version` prints `talos <semver>-g<short-sha>`
  (stamped by `crates/talos/build.rs`). It is a single URL/path-safe string; the
  consumer reads it via `talos --version | awk '{print $2}'`.
- **Artifact layout.** `<host>:/srv/talos/<TOKEN>/<arch>/talos` where `<arch>` ∈
  `{x86_64, aarch64}` (matching `uname -m`), plus `<host>:/srv/talos/latest`
  holding the current `<TOKEN>` on one line — advanced only after both arches
  upload. Artifacts are immutable per-`<TOKEN>` (a gate-failing or dirty-tree
  build never ships; an existing `<TOKEN>` dir is never overwritten).
- **One-time toolchain setup** (on the x86_64 publisher): `cargo binstall cargo-zigbuild` plus zig (`uv tool install ziglang` or a zig on `PATH`); `rust-toolchain.toml` installs both std targets. Binaries are built against the pinned `GLIBC_FLOOR` (2.39, Ubuntu 24.04) regardless of the host's glibc, and `scripts/check-glibc-floor.sh` refuses to publish a binary requiring a newer one. The macOS artifact is unaffected.
- **Target.** `TALOS_PUBLISH_HOST` (the artifact host's ssh target, required; there is no default host) and
  `TALOS_PUBLISH_DIR` (default `/srv/talos`). Both scripts first source a gitignored `publish.local.env` at the repo root when it exists, so a maintainer can link that to their own config instead of exporting the variables.

### macOS binary

`publish-talos.sh` cannot build for macOS (cross-compiling needs an Apple SDK
plus a C cross toolchain, and `ring` adds one), so the Mac builds its own. Run
this ON THE MAC after a Linux publish:

```bash
./scripts/publish-talos-mac.sh    # build the commit `latest` names -> <host>:/srv/talos/<TOKEN>/aarch64-apple-darwin/talos
```

It is a **follower**: it reads `latest`, builds exactly that commit in a
detached worktree (persistent target dir, so rebuilds are incremental), asserts
`talos --version` equals the token, and uploads without overwriting. It never
touches `latest`, and the `latest` invariant stays "both Linux arches present",
so a Mac that lags never blocks the fleet. `talos-update.sh` ignores the extra
directory. Interactive machines (the Mac, the Linux dev box) install with
`~/scripts/pull_talos.sh`, which reads the same artifact tree and places the
binary at `~/.local/bin/talos`.
