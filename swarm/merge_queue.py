"""Merge queue. Agents never rebase or merge; the queue does it, one candidate at a time.

For each candidate in arrival order:
  1. rebase it onto the current integration tip (server-side, by the queue, in a scratch worktree);
     shared test files use git's union merge (see .gitattributes), so two agents adding tests don't conflict
  2. run the gate against that tip
  3. merge -> fast-forward the integration branch; human -> park as swarm/review/<id>; reject -> record why
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from gate import CONFIG, ROOT, git, public_view, run_gate

INTEGRATION = CONFIG["integration_branch"]


def rebase_onto_tip(cand_branch: str, tip: str) -> tuple[str | None, str]:
    """Replay the candidate's commits onto tip. Returns (new_sha, note)."""
    fork = git("merge-base", tip, cand_branch).strip()
    commits = git("rev-list", "--reverse", f"{fork}..{cand_branch}").split()
    if not commits:
        return None, "no commits"
    wt = Path(tempfile.mkdtemp(prefix="swarm-rebase-"))
    git("worktree", "add", "--detach", "--force", str(wt), tip)
    try:
        for c in commits:
            r = subprocess.run(["git", "cherry-pick", "--allow-empty", c], cwd=str(wt), capture_output=True, text=True)
            if r.returncode != 0:
                subprocess.run(["git", "cherry-pick", "--abort"], cwd=str(wt), capture_output=True)
                return None, f"conflict replaying {c[:8]} onto {tip[:8]}: {r.stdout.strip()[-200:]}"
        return git("rev-parse", "HEAD", cwd=wt).strip(), f"rebased {len(commits)} commit(s) onto {tip[:8]}"
    finally:
        git("worktree", "remove", "--force", str(wt), check=False)


def process(queue: list[dict], g3_used: dict, log=print) -> list[dict]:
    """queue items: {id, lane, branch, report}. Returns one record per item."""
    results = []
    for item in queue:
        tip = git("rev-parse", INTEGRATION).strip()
        new, note = rebase_onto_tip(item["branch"], tip)
        rec = {"id": item["id"], "lane": item["lane"], "rebase": note}
        if new is None:
            rec.update(decision="reject", stopped_at="queue", why=note)
            results.append(rec)
            log(f"  [{item['id']}] queue reject: {note}")
            continue
        tmp_ref = f"refs/swarm/queue/{item['id']}"
        git("update-ref", tmp_ref, new)
        verdict = run_gate(tmp_ref, tip, item["lane"], item.get("report", ""), g3_used)
        rec["verdict"] = verdict
        rec["decision"] = verdict["decision"]
        if verdict["decision"] == "merge":
            git("update-ref", f"refs/heads/{INTEGRATION}", new, tip)  # CAS: only if tip unchanged
            rec["merged_as"] = new
        elif verdict["decision"] == "human":
            git("branch", "-f", f"swarm/review/{item['id']}", new)
            rec["review_branch"] = f"swarm/review/{item['id']}"
        git("update-ref", "-d", tmp_ref, check=False)
        pv = public_view(verdict)
        log(f"  [{item['id']}] {rec['decision'].upper():6s} {pv.get('stopped_at', '')} {str(pv.get('why', ''))[:150]}")
        results.append(rec)
    return results
