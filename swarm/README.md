# Swarm prototype

A small test of `docs/agent-swarm/design-v1.md` on this repo. The parser (`enterprise/ingest.py`) stands in
for "the model": it is deterministic, it can be scored, and it had real gaps.

    python3 swarm/run.py --waves 2x3            # 2 waves x 3 headless Claude Code agents
    python3 swarm/run.py --waves 1x3 --dry-run  # print the prompts only
    python3 swarm/deck.py                       # visible deck score of this checkout
    python3 swarm/gate.py <ref> --base swarm/main
    python3 -m pytest -q swarm/tests

| design piece | here |
|---|---|
| lanes | correctness, data_integrity, optimization, uncertainty (read-only); steward = `run.py` |
| board | `swarm/runs/<id>/board.json`, summarised into each later agent's prompt |
| G0 policy, G5 safety | `policy.py`, deterministic: paths, network/exec/env, secrets, emails, real names from the sensitive sources |
| G1 tests | social/tests, enterprise/tests, test_conflicts.py |
| G2 visible deck | `deck/visible` (19 cases). Parser changes must beat main; other changes must not regress |
| G3 hidden deck | `enclave/` (real-name sources + 4 held-out formats). Pass/fail only, 3 queries per lane per run |
| G6 human | LLM/prompt code, and parser changes with no measured gain -> `swarm/review/<id>` branches |
| merge queue | `merge_queue.py`: queue rebases, union merge for test files, CAS fast-forward of `swarm/main` |
| "patient data" | `real-*`, `long-01`, their fixture copies, `archive/`: excluded from agent checkouts, used only in G3/G5 |
| credentials | agent env has GitHub/cloud tokens removed; no MCP servers; no web tools |
| audit | every tool call in `runs/<id>/audit/*.jsonl`, flagged by `audit.py` |

## Known gaps (test-grade, not production)

- No OS sandbox. Agents run as the same user as the orchestrator; read denial is by Claude Code permission rules
  and sparse checkout. Code an agent writes runs in G1 unsandboxed; G0 blocks the obvious patterns
  (absolute paths, `enclave`, subprocess, network imports) but a determined agent could get around a regex.
- The enclave lives in the same repo. In a real setup it is a separate account and network.
