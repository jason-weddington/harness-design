# harness-design: workflow for agents

This file is the repo's working agreement and stands on its own. `CLAUDE.md` holds the longer project background (goals, evals, grooming, session discipline); nothing here depends on reading it.

## What this repo is

A Cargo virtual workspace. `crates/harness` is the core library (model backends, engine loop, tools, the Ralph outer loop), `crates/talos` is the CLI and build-engine binary, `crates/somnus` is a nightly loop built on `harness` as a library. `harbor/` is a separate uv project (Python 3.12) holding the Harbor installed-agent adapter. This is production infrastructure: the published `talos` binary runs dispatch builds, and `somnus` runs unattended. A change here can break a consumer nobody is watching.

## Where we are: in daily use, no customers

Jason's own projects are the only known users, and nobody pays for this. Vortac builds the `harness` crate in from a pinned commit as its built-in coding tool, and the voice engine behind Language Tutor builds it in from a release tag. The published `talos` binary has no production consumer since Agent GTD dispatch was retired in December 2026, though it is still used by hand and for benchmarks; the nightly `somnus` job is switched off. What comes next is Vortac's launch, when its customers will run this code; the date is in Vortac's own `AGENTS.md`. Judge every decision against that:

- Build what Vortac's launch or today's daily use needs. If neither would miss it, stop and tell the lead.
- We update every consumer ourselves, so a bug gets fixed forward. Handle problems that have happened or plainly will, not ones nobody has seen.
- Four things must be right even now: never lose or damage the user's files, transcripts or knowledge base; never leak a secret (this repo is public); never report work as done without evidence; and never break an unattended run silently.

The lead updates this section when Vortac launches.

## How work happens

The Vortac factory builds and lands work. A task goes on the Vortac board (project `harness-design`), is groomed adversarially into a spec with acceptance criteria, built by a builder runner on its own branch, reviewed against the spec, and landed by the factory after the gate passes. Branches look like `feat/<task-id-suffix>-<slug>`. Builders commit on their branch and never push to `main`; the factory squash-lands.

By hand (the lead, or a session with no factory): branch, commit, run the gate, then `git checkout main && git merge --squash <branch> && git commit` and `git push origin main`. Never commit code directly to `main`.

**Docs-only commits** (every changed path under `docs/` or a top-level `*.md`) may go straight to `main`. `scripts/docs-only.sh` is a fail-safe predicate that makes the heavy hooks skip themselves for such a changeset; an empty, mixed or unresolvable changeset runs everything.

## Commit convention

Conventional commits, enforced by `cog verify` in the commit-msg hook: `feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`. Type them honestly, because `cog bump --auto` derives the release version from them. Commit bodies are prose: one line per paragraph, no hard-wrapping.

## Setup and gates

Toolchain is pinned in `rust-toolchain.toml`. Every fresh clone runs `lefthook install`. Tools install as prebuilt binaries (`cargo binstall`); `uv` must be on PATH for the harbor hooks.

```bash
cargo build --workspace
cargo nextest run --workspace     # the test runner
cargo test --doc --workspace -- --test-threads=4  # nextest does NOT run doctests
```

Checks run at most 4 tests at once, and nextest reads that limit from `.config/nextest.toml`.

Hooks (lefthook; `lefthook.yml` is the source of truth):

- **commit-msg:** conventional commits.
- **pre-commit:** `cargo fmt --check`, `clippy -D warnings`, `typos`, `cargo sort --check`, `gitleaks`, `cargo nextest run`; harbor lint/type/test when `harbor/**` changed.
- **pre-push:** coverage `--fail-under-lines 98`, `cargo test --doc`, `cargo machete`, `cargo deny check`.
- **CI** re-runs all of it plus a daily `cargo audit`.

**Coverage ratchet:** `--fail-under-lines` is `98`, set in both `lefthook.yml` and `.github/workflows/ci.yml`. Raise both when coverage improves, never lower it. Licenses are restricted to `MIT`/`Apache-2.0` in `deny.toml`; a dependency under another license is a deliberate decision, not a drive-by add. `unsafe` is forbidden project-wide.

**Run the binary.** This workspace ships binaries and a green gate does not prove a binary does anything. Before reporting work on `talos` or `somnus` as done, run the actual command (`cargo run -p talos -- run --help`, `cargo run -p somnus -- run ...`) and read what comes back.

## Design rules for harness changes

Harness features must be spec-agnostic and nearly free when the spec already did the work. Ship behaviour changes behind a default-off knob; flip the default only after the tier-2 evals show benefit and the tier-1 spec-shaped fixtures stay clean. Seams that consumers depend on (`ChangeObserver`, exported billed-token and pricing definitions, budget predicates, `UserBlock`/`AssistantTurn` serde shapes) change additively, and stored transcripts and run records must keep deserializing.

## Release and publish

Release is decoupled from deploy. At a meaningful boundary run `./release.sh`: it cuts the version (`cog bump --auto`; do not hand-pin versions), tags, publishes a fresh talos fleet binary (`scripts/publish-talos.sh`), then pushes `main` and tags to every configured remote. It refuses to run when a leak guard is configured and fails. No crates.io publish.

To publish a talos binary mid-work without a release, commit first (the version token embeds HEAD's short SHA, so the tree must be clean), then run `./scripts/publish-talos.sh`. It builds the Linux arches against a pinned glibc floor, uploads to the artifact host named by `TALOS_PUBLISH_HOST` (environment or the gitignored `publish.local.env`; there is no default), and advances `latest` only after every binary uploads. The macOS binary is published separately by `scripts/publish-talos-mac.sh` on a Mac. Host names, the artifact host and the fleet-pull command are maintainer-local and live outside this repo.

The Agent GTD dispatch fleet is retired, so a release has no fleet-update step. Vortac and the voice engine pick up a change when their own pin moves: after a release, tell the lead of the project that needs it which tag to use.

## Knowledge and docs

Design records live in `docs/design/`, the forward view in `docs/roadmap.md` ("Where we are"), and session history in `docs/session-summaries.md`. Store durable decisions and lessons in the Vortac knowledge base (`kb_store`, project `harness-design`) and search it (`kb_search`) before non-trivial work.
