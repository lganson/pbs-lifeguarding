# AGENTS.md

Instructions, conventions, and guardrails for AI coding agents working in the **PBS-Lifeguarding** repository (`lganson/PBS-Lifeguarding`).

---

## Strict Git & MCP Safety Guardrails

Under no circumstances should the agent violate these rules:
1. **Never commit directly to `main`**: Always create or switch to a feature branch following the branch naming standard below. Never commit or push directly to `main` without explicit human instruction.
2. **PRs & Auto-Merge Policy**: Agents may push feature branches, open a Pull Request, and **automatically merge it** (preserving clean commits via merge) **only after** both gates pass:
   * All GitHub Actions CI checks on the PR are green; AND
   * A fresh, independent `pr-reviewer` sub-agent has posted an approving review on the GitHub PR (using `github:create_pull_request_review` or `gh pr review --comment` if the GitHub MCP token lacks private repo access, starting with `**Verdict: Approved**` when the token belongs to the PR author) with zero unresolved blockers or suggestions.
3. **Never leak secrets or real IRB/participant data**: Never commit `.env` files, API keys, raw participant/pool videos, audio recordings, or unredacted transcripts. Use synthetic test fixtures only.

---

## Operational Guardrails

1. **Branch Naming Standard (Conventional Commit Format)**:
   * Branch names **must** follow conventional commit type format with the GitHub issue number and a concise 2–3 word descriptor:
     * Format: `<issue-id>-<type>/<2-3-words>` (or `<type>/<2-3-words>` for non-issue chores)
     * Examples: `1-chore/app-scaffold`, `2-feat/video-ingest`, `3-feat/live-annotation-ui`
2. **Stack Branches, Never Write Stubs**:
   * If a story depends on another unmerged story, branch off the dependent feature branch (stacked branch).
   * **Never** invent temporary stub routers, fake DB models, or duplicate schemas while waiting; stubs cause silent merge collisions and drift.
3. **Preserve Existing Test Invariants**:
   * **Never** modify, weaken, or delete an existing test to make new code pass.
   * If an existing test fails because of a new feature interaction, fix the architecture rather than relaxing the assertion.
4. **Click Through in Playwright E2E / Visual Verification (No Orphan Pages)**:
   * Playwright verification **must navigate via real UI links and buttons** like an actual user rather than jumping directly via deep routes (except for initial entry).
   * Every new screen must be reachable from the persistent navigation shell or parent workflow screen.
5. **Always Run the Full Verification Suite Before Staging / PR**:
   * Running only a single test file is strictly prohibited before staging or preparing a PR.
   * Run the full Python suite (`uv run pytest`, `uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy pbs_lifeguarding`).
6. **Inline Conflict Resolution Only**:
   * Never blindly use "Use theirs" or "Use ours" when resolving git merge conflicts. Inspect every hunk inline, preserve existing routes/migrations/schemas, and rerun the full test suite before committing.
7. **Mirror Constraints Across All Layers**:
   * Validations defined in UI or API (e.g., `[0.0, 1.0]` normalized coordinates, positive durations, locked session rules) must be mirrored in Pydantic/SQLModel schemas and SQLite constraints where applicable.
8. **Immutable Data Invariants (Research Auditability)**:
   * **Never mutate** raw ingested videos under `data/raw/`, finalized `ExpertSession` audio/telemetry/transcripts, or locked `CanonicalEvent` records.
   * Post-watch refinements are only permitted while `ExpertSession.is_locked == False`.
9. **Pluggable AI Boundary (Local-First / IRB Readiness)**:
   * Never call cloud LLM/VLM/ASR SDKs (Gemini, OpenAI, etc.) directly from route handlers or UI code. All AI operations must go through `TranscriptionProvider`, `ConsensusProvider`, `GroundingProvider`, and `TrackingProvider` protocols so local open-weight models can be swapped in via config.
10. **One `Closes #` Per Line in PR Descriptions**:
    * In PR descriptions, list each closed GitHub issue on its own line:
      ```markdown
      Closes #1
      ```
11. **Small, Logical Commits & Small PRs**:
    * Break work into **small, atomic, logical commits** (e.g., infra/config, models + tests, API/services + tests, UI, docs) so changes are easy to track, review, and bisect. Never bundle unrelated changes into one large commit.
    * A PR should resolve one story (or at most two tightly coupled stories). Split larger work into stacked PRs.
12. **Independent Sub-Agent PR Review & Fix Loop**:
    * After creating a Pull Request, always launch a fresh, independent `pr-reviewer` sub-agent (with `EnableWriteTools: false`, `EnableMCPTools: true` or `gh` CLI read/review access) to review the PR diff. **The same agent that authored the code must never be the sole reviewer.**
    * The `pr-reviewer` sub-agent **must post its review directly on the GitHub PR** (via `github:create_pull_request_review` or `gh pr review --comment`, starting with `**Verdict: Approved**` or `**Verdict: Changes requested**` when the account is the PR author).
    * **Review-Fix Loop:** Whenever the reviewer returns `Changes requested` or actionable suggestions, automatically fix them in small logical commits, re-run the full verification suite, push, and launch a fresh `pr-reviewer` sub-agent in a loop until approved (max 4 rounds before escalating ambiguous design choices to the user).
    * Once `pr-reviewer` posts `**Verdict: Approved**` and all CI checks pass, merge the PR and sync local `main`.
13. **Keep the Directory Map Up to Date**:
    * Whenever you add, move, rename, or remove a top-level directory, major module, or key planning/config file, **you must update the Directory Map in this file (`AGENTS.md`) in the same commit/PR**.

---

## Domain Naming Conventions

Always align code, API routes, and SQLModel/SQLite tables with these canonical names:

- **`Video` (`videos`)**: Ingested video asset (`sha256`, `raw_path`, `processed_path`, `width`, `height`, `fps`, `frame_count`, `duration_s`, `is_vfr`, `is_cfr_normalized`).
- **`ExpertSession` (`expert_sessions`)**: Single expert's live annotation session (`video_id`, `expert_name`, `allow_pause`, `allow_rewind`, `allow_scrub`, `audio_path`, `is_locked`, `created_at`, `finalized_at`).
- **`TranscriptSegment` (`transcript_segments`)**: Aligned transcript segment (`session_id`, `start_video_s`, `end_video_s`, `start_rec_ms`, `end_rec_ms`, `text`, `words_json`).
- **`ClickMarker` (`click_markers`)**: Normalized `[0, 1]` top-left spatial click (`session_id`, `x_norm`, `y_norm`, `video_time_s`, `recording_ms`, `note`).
- **`PlaybackEvent` (`playback_events`)**: Playback telemetry event (`session_id`, `recording_ms`, `video_time_s`, `state`).
- **`CanonicalEvent` (`canonical_events`)**: Consensus event (`video_id`, `track_id`, `canonical_label`, `category`, `start_time_s`, `end_time_s`, `expert_count`, `total_experts`, `agreement_score`, `is_locked`).
- **`Track` (`tracks`)**: Tracked object trajectory (`video_id`, `label`, `seed_source`, `tracker_model`).
- **`TrackKeyframe` (`track_keyframes`)**: Normalized `[0, 1]` top-left bounding box at frame/time (`track_id`, `frame_idx`, `video_time_s`, `x_norm`, `y_norm`, `w_norm`, `h_norm`, `visible`).
- **`ProcessingJob` (`processing_jobs`)**: Async background job state (`job_type`, `target_id`, `status`, `progress`, `error_message`).
- **`TranscriptionProvider`**, **`ConsensusProvider`**, **`GroundingProvider`**, **`TrackingProvider`**: Abstract Python protocols for swappable local vs. cloud AI backends.

---

## Important Directory Map

> **Living Document Rule:** Update this table whenever directories, major services, or planning docs are added, moved, or removed.

| Path | Description |
| :--- | :--- |
| `AGENTS.md` | Agent guardrails, TDD workflow, UI visual verification loop, and living directory map. |
| `README.md` | Project overview, architecture summary, and local setup instructions. |
| `SETUP_AND_MIGRATION.md` | Complete fresh-machine setup, local AI model setup, `.env` reference, and data migration guide. |
| `.gitignore` | Python, uv, SQLite, local media `data/`, and temporary artifact exclusions. |
| `pyproject.toml` | Python 3.12 project config, dependencies (`nicegui`, `sqlmodel`, `av`, `imageio-ffmpeg`), and `ruff`/`mypy`/`pytest` settings. |
| `.github/workflows/ci.yml` | GitHub Actions CI pipeline running `ruff`, `mypy`, and `pytest`. |
| `pbs_lifeguarding/` | Core Python package (config, SQLModel domain models, SQLite DB, FastAPI/NiceGUI entrypoint). |
| `pbs_lifeguarding/api/` | FastAPI REST routers (`videos.py`, `sessions.py`, `transcription.py`, `consensus.py`, `tracking.py`, `export.py`). |
| `pbs_lifeguarding/providers/` | Pluggable AI provider protocols & backends (`transcription.py`, `consensus.py`, `grounding.py`, `tracking.py`). |
| `pbs_lifeguarding/services/` | Domain services (`video_ingest.py`, `sessions.py`, `transcription.py`, `irr.py`, `consensus.py`, `tracking.py`, `export.py`). |
| `pbs_lifeguarding/static/` | Browser-side vanilla JS helpers (`live_annotator.js`, `tracking_qc.js`). |
| `pbs_lifeguarding/ui/` | NiceGUI UI pages (`videos_page.py`, `annotate_page.py`, `consensus_page.py`, `tracking_page.py`, `settings_page.py`) and shared `AppShell` (`shell.py`). |
| `unity/PbsLifeguarding/` | Standalone Unity C# loader, UV interpolator, and eye-tracking AOI hit-test reference scripts. |
| `tests/` | `pytest` unit and API tests with isolated temporary SQLite/storage fixtures. |

---

## Development & Quality Workflow (TDD First)

1. **Branch from `main` (or parent stacked branch)**: `git checkout -b <issue-id>-<type>/<2-3-words>`
2. **Write Failing Tests First (Red)**: Write failing `pytest` unit/API tests covering acceptance criteria before writing implementation code.
3. **Implement Minimal Passing Code (Green)**: Build cleanly, adhering to Domain Naming Conventions and mirroring validation constraints.
4. **Run the UI Visual Verification Loop** *(mandatory for any story touching `pbs_lifeguarding/ui/` or `pbs_lifeguarding/static/`)*.
5. **Refactor & Run Full Suite**:
   * `uv run pytest`
   * `uv run ruff check .`
   * `uv run ruff format --check .`
   * `uv run mypy pbs_lifeguarding`
6. **Update `AGENTS.md` Directory Map** if you added/moved any major files or folders.
7. **Commit in Small, Logical Units with Conventional Commits**: `<type>(<scope>): <message>`.
8. **Post-PR Independent Review-Fix Loop & Auto-Merge**: Open PR, run independent `pr-reviewer` sub-agent, fix any feedback, verify CI green, merge, sync `main`.

---

## UI Visual Verification Loop (Mandatory for UI Stories)

For **every story that creates or modifies UI**:
1. Start the local NiceGUI server (`uv run python -m pbs_lifeguarding`).
2. Navigate via real UI links/buttons using Playwright MCP (`browser_navigate`, `browser_click`).
3. Verify `browser_console_messages` and `browser_network_requests` have **zero uncaught console errors or unexpected 4xx/5xx responses**.
4. Capture and visually inspect screenshots (`browser_resize` + `browser_take_screenshot`) at **Desktop (`1440x900`)** and **Tablet (`1024x768`)**.
5. Fix any visual/layout/console defects and re-verify (max 4 iterations).
6. Remove any temporary screenshot files from the workspace before committing.
