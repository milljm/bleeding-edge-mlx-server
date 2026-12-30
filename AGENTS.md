# Agent rules — mlx-edge

Quality contract for AI coding agents (and humans) working in this repo.
The gate is machine-enforced: CI fails below the threshold, so do not merge
work that has not passed it locally.

## Quality gate (non-negotiable)

```bash
python -m pylint src/mlx_edge tests      # must score >= 9.5 (fail-under in pyproject.toml)
python -m unittest discover -s tests     # must stay green
```

- Pylint config lives in `pyproject.toml` under `[tool.pylint.*]` — single source of truth.
- Do **not** weaken the gate: no new global disables, no raised limits, no `# pylint: skip-file`.
- Any new inline disable must sit on the offending line with a one-line rationale
  comment (see existing examples in `src/mlx_edge/`).

## Documented allowances (intentional patterns — do not "fix" them)

- **Lazy function-level imports** (`import-outside-toplevel` disabled globally):
  keeps CLI startup fast and lets optional engine deps (`mlx`, `mlx_audio`, `numpy`)
  degrade gracefully. Import lazily inside functions like the rest of the codebase.
- **`do_GET` / `do_POST` / …** method names: stdlib `BaseHTTPRequestHandler`
  dispatch contract (allowlisted in `good-names`).
- **`format` as a parameter name**: mandated by `log_message` overrides
  (allowlisted in `ignored-argument-names`).
- **Line length 120**; `min-similarity-lines = 10` (shorter repeats are API idioms).

## Known complexity debt (do not grow)

These symbols carry scoped pylint disables for size/complexity. Extend them only
with care — if you add branches/params, re-run the gate and refactor first if it drops:

- `gateway.make_handler`, `gateway.GatewayHandler.do_GET/do_POST`
- `gateway._proxy_to`, `gateway._pipe_sse` (SSE pipeline knob cluster)
- `progress.ProgressTracker.apply`, `channels.rewrite_choice_delta`
- `audio_server.build_handler`, `logs.token_debug_lines`
- `scan._infer_engine`, `hub.HubJob._run`
- `gateway` as a module (`too-many-lines`): one cohesive HTTP gateway.

## Conventions (details in CONTRIBUTING.md)

- `mlx_edge` stays **stdlib-only at runtime**; engines run as child processes, never imported.
- Module shape: one-line docstring → `from __future__ import annotations` → stdlib imports → `mlx_edge` imports.
- Docstrings: modules and classes always; public functions once they reach 10 statements
  (`docstring-min-length = 10`). Short terse helpers stay bare.
- Tests (`tests/test_<module>.py`, stdlib unittest): keep the `# pylint: disable=…`
  convention header at the top of each test file; tests have no docstrings by design.
- Shared small helpers live in leaf modules (`jsonio`, `quants`, `modelnames`,
  `seqsync`) rather than being duplicated across feature modules.
