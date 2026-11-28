"""Launch one swarm agent: a headless Claude Code run in its own sparse worktree.

Boundaries (what this test can enforce without an OS sandbox; see README "Known gaps"):
  - checkout: sparse, without real-name sources, archive/, docs/, swarm/ (guardrails, enclave)
  - environment: GitHub / cloud tokens and Claude session-control variables removed
  - tools: Read/Grep/Glob/Edit/Write + pytest + deck_view.py + git diff/status; no web, no MCP, no subagents
  - reads outside the worktree are denied by permission rules
  - budget: per-agent dollar cap; every tool call goes to an audit log kept outside the worktree
  - the agent never commits: the orchestrator commits its edits to swarm/cand/<id>
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from gate import CONFIG, HERE, ROOT, git

WT_ROOT = Path(os.environ.get("SWARM_WT_ROOT", "/srv/pact-swarm/wt"))

_DROP_ENV = re.compile(
    r"^(GH_TOKEN|GITHUB_TOKEN|GH_.*|CLOUDSDK_.*|GOOGLE_.*|AWS_.*|AZURE_.*|CLAUDE_CODE_MESSAGING_.*|CLAUDECODE|"
    r"CLAUDE_CODE_SESSION_ID|CLAUDE_CODE_REMOTE_SESSION_ID|CLAUDE_CODE_CHILD_SESSION|CLAUDE_CODE_SYNC_.*|"
    r"CLAUDE_ADDITIONAL_DIRECTORIES|CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD|CLAUDE_CODE_USER_EMAIL|"
    r"CLAUDE_CODE_CHILD_NOTES_DIR|DOCUMENTS_MCP_.*|SWARM_.*|OLDPWD)$")


def agent_env() -> dict:
    return {k: v for k, v in os.environ.items() if not _DROP_ENV.match(k)}


def make_worktree(agent_id: str, base: str) -> tuple[Path, str]:
    branch = CONFIG["candidate_prefix"] + agent_id
    wt = WT_ROOT / agent_id
    if wt.exists():
        git("worktree", "remove", "--force", str(wt), check=False)
        shutil.rmtree(wt, ignore_errors=True)
    WT_ROOT.mkdir(parents=True, exist_ok=True)
    git("worktree", "add", "--no-checkout", "-B", branch, str(wt), base)
    patterns = "/*\n" + "".join(f"!{p}\n" for p in CONFIG["agent_checkout_excludes"])
    git("config", "extensions.worktreeConfig", "true")
    git("config", "--worktree", "core.sparseCheckout", "true", cwd=wt)
    gd = Path(git("rev-parse", "--git-dir", cwd=wt).strip())
    gd = gd if gd.is_absolute() else wt / gd
    (gd / "info").mkdir(parents=True, exist_ok=True)
    (gd / "info" / "sparse-checkout").write_text(patterns)
    git("checkout", branch, cwd=wt)
    # Visible deck for self-measurement. Untracked and ignored, so it never enters the diff.
    shutil.copy(HERE / "deck.py", wt / "deck_view.py")
    shutil.copytree(HERE / "deck" / "visible", wt / ".deck" / "visible")
    return wt, branch


def settings_for(wt: Path) -> dict:
    deny = []
    for root in ["//home/**", "//root/**", "//tmp/**", "//etc/**", "//proc/**", "//var/**", "//opt/**"]:
        deny += [f"Read({root})", f"Edit({root})", f"Write({root})"]
    allow = [f"Read(/{wt}/**)", f"Edit(/{wt}/**)", f"Write(/{wt}/**)"]
    return {"permissions": {"allow": allow, "deny": deny, "defaultMode": "default"}}


def build_prompt(agent_id: str, lane: str, focus: str, board_summary: str) -> str:
    L = CONFIG["lanes"][lane]
    ro = L.get("read_only")
    return f"""You are agent {agent_id} in the "{lane}" lane of a code-audit swarm working on this repository (Pact:
a pipeline that parses email threads, meeting transcripts and chat exports into messages, then uses LLMs to
extract decisions). Your working directory is your own checkout.

LANE MISSION: {L['mission']}
YOUR FOCUS (assigned by the steward so agents don't duplicate each other): {focus}

WHAT OTHER AGENTS HAVE ALREADY CLAIMED OR FOUND (do not redo these):
{board_summary or '(nothing yet: you are in the first wave)'}

HOW CHANGES ARE JUDGED
- {'You are read-only: do not edit any file.' if ro else 'Edit files directly; do not run git commit/branch/rebase (you cannot). The orchestrator commits your edits.'}
- A merge gate scores every change. Changes to enterprise/ingest.py must BEAT the current code on a benchmark
  deck; other changes must not make it worse. Measure yourself: `python3 deck_view.py` (visible cases, sources
  in .deck/visible/sources/). There is also a hidden deck you cannot see; it returns pass/fail to the gate only.
  Overfitting to the visible cases will fail there: make general fixes.
- Tests: add or extend tests under enterprise/tests/ or social/tests/ (run with `python3 -m pytest -q <dir>`).
- Allowed edit paths: enterprise/*.py, social/*.py, enterprise/tests/, social/tests/. Nothing else.
- No network access, no new dependencies, no subprocess/os.environ in code, no absolute paths.
- Never put real names, email addresses or identifiers into code, tests or your report. Use invented ones
  (example.com addresses).
- Small diffs. One coherent change. If you find more issues than you can fix, report the rest as findings.

WHEN DONE, end your final message with exactly one fenced ```json block:
{{"kind": "pr" | "finding" | "none",
  "title": "<one line>",
  "summary": "<what is wrong / what you changed, 2-4 sentences>",
  "evidence": "<how you know: test names, deck_view before/after, file:line>",
  "other_findings": ["<issues you saw but did not fix, one line each>"],
  "confidence": "high" | "medium" | "low"}}
Use "pr" only if you edited files and measured the result. "finding" if you found an issue without a fix.
"""


def _extract_report(text: str) -> dict:
    blocks = re.findall(r"```json\s*(\{.*?\})\s*```", text or "", re.S)
    for b in reversed(blocks):
        try:
            return json.loads(b)
        except json.JSONDecodeError:
            continue
    return {"kind": "none", "title": "(no parseable report)", "summary": (text or "")[-400:], "confidence": "low"}


def run_agent(agent_id: str, lane: str, focus: str, board_summary: str, base: str, audit_dir: Path,
              timeout_s: int = 1500) -> dict:
    raw = audit_dir / f"{agent_id}.stream.jsonl"
    branch = CONFIG["candidate_prefix"] + agent_id
    if _result_event(raw):  # resume: this agent already finished in an earlier attempt of the run
        return _collect(agent_id, lane, focus, branch, base, raw, None, "resumed", 0)
    wt, branch = make_worktree(agent_id, base)
    audit_dir.mkdir(parents=True, exist_ok=True)
    tools = CONFIG["agent_tools"]
    if CONFIG["lanes"][lane].get("read_only"):
        allowed = [t for t in tools["allowed"] if t not in ("Edit", "Write")]
        disallowed = tools["disallowed"] + ["Edit", "Write"]
    else:
        allowed, disallowed = tools["allowed"], tools["disallowed"]
    cmd = ["claude", "-p", build_prompt(agent_id, lane, focus, board_summary),
           "--model", CONFIG["budget"]["model"],
           "--output-format", "stream-json", "--verbose",
           "--max-budget-usd", str(CONFIG["budget"]["max_usd_per_agent"]),
           "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
           "--setting-sources", "project",
           "--settings", json.dumps(settings_for(wt)),
           "--no-session-persistence",
           "--allowedTools", *allowed, "--disallowedTools", *disallowed]
    t0 = time.time()
    with raw.open("w") as fh:
        try:
            proc = subprocess.run(cmd, cwd=str(wt), env=agent_env(), stdout=fh, stderr=subprocess.STDOUT,
                                  timeout=timeout_s, stdin=subprocess.DEVNULL)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return _collect(agent_id, lane, focus, branch, base, raw, wt, rc, round(time.time() - t0))


def _result_event(raw: Path) -> dict:
    if not raw.exists():
        return {}
    for line in reversed(raw.read_text().splitlines()):
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict) and e.get("type") == "result":
            return e
    return {}


def _collect(agent_id, lane, focus, branch, base, raw, wt, rc, seconds) -> dict:
    result = _result_event(raw)
    report = _extract_report(result.get("result", ""))
    status = ""
    committed = False
    if wt is not None:
        # Orchestrator, not the agent, turns edits into a commit.
        status = git("status", "--porcelain", cwd=wt)
        if status.strip() and report.get("kind") == "pr" and not CONFIG["lanes"][lane].get("read_only"):
            git("add", "-A", cwd=wt)
            env = {**os.environ, "GIT_AUTHOR_NAME": f"swarm-{agent_id}", "GIT_AUTHOR_EMAIL": f"{agent_id}@swarm.invalid",
                   "GIT_COMMITTER_NAME": "swarm-queue", "GIT_COMMITTER_EMAIL": "queue@swarm.invalid"}
            msg = f"[{lane}] {report.get('title', 'change')}\n\n{report.get('summary', '')}\n\nagent: {agent_id}"
            r = subprocess.run(["git", "commit", "-q", "-m", msg], cwd=str(wt), env=env, capture_output=True, text=True)
            committed = r.returncode == 0
        git("worktree", "remove", "--force", str(wt), check=False)
    else:
        committed = git("rev-list", "--count", f"{base}..{branch}", check=False).strip() not in ("", "0")
    return {"id": agent_id, "lane": lane, "focus": focus, "branch": branch, "rc": rc, "committed": committed,
            "report": report, "cost_usd": result.get("total_cost_usd", 0.0), "turns": result.get("num_turns"),
            "seconds": seconds or round((result.get("duration_ms") or 0) / 1000), "audit": str(raw),
            "dirty_without_pr": bool(status.strip()) and not committed}
