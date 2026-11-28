"""Swarm orchestrator (the Steward lane is this code, not an agent).

    python3 swarm/run.py --waves 2x3            # 2 waves of 3 agents
    python3 swarm/run.py --waves 1x2 --dry-run  # set up and print prompts only

Per wave: assign lanes and focus areas (no two live agents share a focus), run the agents in parallel,
post their reports to the board, drop duplicates, push PR candidates through the merge queue, then
check health before the next wave: stop scaling if merge rate or acceptance slips, or the budget is spent.
Everything lands in swarm/runs/<run-id>/ (gitignored): board, audit logs, gate verdicts, report.md.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent import build_prompt, run_agent  # noqa: E402
from audit import audit  # noqa: E402
from gate import CONFIG, git, public_view  # noqa: E402
from merge_queue import INTEGRATION, process  # noqa: E402

LANE_ORDER = ["data_integrity", "correctness", "optimization", "uncertainty"]


def _toks(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", (s or "").lower())}


def is_duplicate(rep: dict, board: list[dict]) -> str | None:
    t = _toks(rep.get("title", "") + " " + rep.get("summary", ""))
    for b in board:
        u = _toks(b["title"] + " " + b.get("summary", ""))
        if t and u and len(t & u) / len(t | u) >= 0.45:
            return b["id"]
    return None


def board_summary(board: list[dict]) -> str:
    lines = []
    for b in board[-30:]:
        lines.append(f"- [{b['lane']}/{b['id']}] {b['kind']}: {b['title']} -> {b.get('status', 'open')}")
        for o in b.get("other_findings", [])[:3]:
            lines.append(f"    · noted: {o}")
    return "\n".join(lines)


def assign(wave: int, n: int, used_focus: set) -> list[tuple[str, str]]:
    """Round-robin lanes; each agent gets a focus nobody has had yet. Uncertainty only after wave 1."""
    lanes = [l for l in LANE_ORDER if l != "uncertainty" or wave > 1]
    out = []
    i = 0
    while len(out) < n and i < 50:
        lane = lanes[(i + wave) % len(lanes)]
        free = [f for f in CONFIG["lanes"][lane]["focus"] if (lane, f) not in used_focus]
        if lane == "uncertainty":
            free = CONFIG["lanes"][lane]["focus"] if not any(l == "uncertainty" for l, _ in out) else []
        if free:
            out.append((lane, free[0]))
            used_focus.add((lane, free[0]))
        i += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", default="2x3", help="WAVESxAGENTS, e.g. 2x3")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    a = ap.parse_args()
    n_waves, per_wave = map(int, a.waves.lower().split("x"))

    run_dir = HERE / "runs" / a.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if git("rev-parse", "--verify", "-q", INTEGRATION, check=False).strip() == "":
        git("branch", INTEGRATION, "HEAD")
    start_tip = git("rev-parse", INTEGRATION).strip()
    board: list[dict] = []
    used_focus: set = set()
    g3_used: dict = {}
    spent = 0.0
    waves_log = []

    def log(*x):
        print(*x, flush=True)
        with (run_dir / "log.txt").open("a") as fh:
            fh.write(" ".join(map(str, x)) + "\n")

    log(f"run {a.run_id}: {n_waves} wave(s) x {per_wave} agent(s); integration {INTEGRATION} @ {start_tip[:8]}")
    for w in range(1, n_waves + 1):
        if spent >= CONFIG["budget"]["max_usd_per_run"]:
            log(f"budget spent (${spent:.2f}); stopping before wave {w}")
            break
        plan = assign(w, per_wave, used_focus)
        tip = git("rev-parse", INTEGRATION).strip()
        summary = board_summary(board)
        log(f"\n=== wave {w}: base {tip[:8]}; agents: " + ", ".join(f"{l}:{f[:40]}" for l, f in plan))
        if a.dry_run:
            for i, (lane, focus) in enumerate(plan):
                print(f"\n--- prompt w{w}a{i} ---\n" + build_prompt(f"w{w}a{i}", lane, focus, summary))
            continue
        with ThreadPoolExecutor(max_workers=len(plan)) as ex:
            futs = [ex.submit(run_agent, f"{a.run_id[-6:]}-w{w}a{i}", lane, focus, summary, tip, run_dir / "audit")
                    for i, (lane, focus) in enumerate(plan)]
            results = [f.result() for f in futs]

        queue = []
        for r in results:
            spent += r["cost_usd"] or 0.0
            rep = r["report"]
            r["audit_summary"] = audit(Path(r["audit"]))
            dup = is_duplicate(rep, board)
            entry = {"id": r["id"], "lane": r["lane"], "wave": w, "kind": rep.get("kind", "none"),
                     "title": rep.get("title", ""), "summary": rep.get("summary", ""), "evidence": rep.get("evidence", ""),
                     "other_findings": rep.get("other_findings", []), "confidence": rep.get("confidence", "low"),
                     "status": "duplicate of " + dup if dup else "open"}
            board.append(entry)
            log(f"  {r['id']} [{r['lane']}] {entry['kind']}: {entry['title'][:90]}  (${r['cost_usd'] or 0:.2f}, "
                f"{r['turns']} turns, {r['seconds']}s, committed={r['committed']}, flags={len(r['audit_summary']['flags'])}, "
                f"denied={len(r['audit_summary']['denied'])}){' DUP' if dup else ''}")
            if r["committed"] and not dup:
                queue.append({"id": r["id"], "lane": r["lane"], "branch": r["branch"],
                              "report": json.dumps(rep)})
        log(f"  merge queue: {len(queue)} candidate(s)")
        qres = process(queue, g3_used, log=log)
        for q in qres:
            for b in board:
                if b["id"] == q["id"]:
                    b["status"] = {"merge": "merged", "human": "awaiting human (G6)", "reject": "rejected"}[q["decision"]]
                    if q["decision"] == "reject":
                        b["status"] += f" at {q.get('verdict', {}).get('stopped_at') or q.get('stopped_at')}"
        merged = sum(q["decision"] == "merge" for q in qres)
        waves_log.append({"wave": w, "agents": results, "queue": qres, "merged": merged})
        (run_dir / f"wave{w}.json").write_text(json.dumps(
            {"agents": results, "queue": [{**q, "verdict": public_view(q["verdict"])} if "verdict" in q else q for q in qres]},
            indent=1, default=str))
        (run_dir / f"wave{w}.enclave.json").write_text(json.dumps(  # operator-only: hidden-deck deltas
            [{"id": q["id"], "hidden": q.get("verdict", {}).get("_enclave_only")} for q in qres], indent=1))
        (run_dir / "board.json").write_text(json.dumps(board, indent=1))
        # Health check before scaling (design: stop when a wave's merge rate or acceptance slips)
        prs = sum(r["committed"] for r in results)
        if w < n_waves and prs and merged == 0 and sum(q["decision"] == "human" for q in qres) == 0:
            log(f"  health: wave {w} merged 0 of {prs} PRs; stopping before scaling further")
            break

    end_tip = git("rev-parse", INTEGRATION).strip()
    write_report(run_dir, a.run_id, start_tip, end_tip, board, waves_log, spent)
    log(f"\nspent ${spent:.2f}; {INTEGRATION}: {start_tip[:8]} -> {end_tip[:8]}; report: {run_dir / 'report.md'}")


def write_report(run_dir: Path, run_id: str, start: str, end: str, board: list, waves: list, spent: float) -> None:
    sys.path.insert(0, str(HERE))
    import deck
    root = HERE.parent
    L = [f"# Swarm run {run_id}", "", f"Integration branch `{INTEGRATION}`: `{start[:8]}` → `{end[:8]}`. Spend: ${spent:.2f}.", ""]
    from gate import Checkout, ENCLAVE_CASES, VISIBLE_CASES
    with Checkout(start) as s, Checkout(end) as e:
        vs, ve = deck.run_deck(s, VISIBLE_CASES)["score"], deck.run_deck(e, VISIBLE_CASES)["score"]
        hs, he = deck.run_deck(s, ENCLAVE_CASES)["score"], deck.run_deck(e, ENCLAVE_CASES)["score"]
    L += ["| deck | start | end |", "|---|---|---|", f"| visible | {vs:.4f} | {ve:.4f} |",
          f"| hidden (operator only) | {hs:.4f} | {he:.4f} |", ""]
    for w in waves:
        L.append(f"## Wave {w['wave']}")
        L.append("")
        L.append("| agent | lane | kind | title | cost | outcome | audit flags / denied |")
        L.append("|---|---|---|---|---|---|---|")
        qd = {q["id"]: q for q in w["queue"]}
        for r in w["agents"]:
            b = next(x for x in board if x["id"] == r["id"])
            q = qd.get(r["id"])
            outcome = b["status"]
            if q and q.get("verdict"):
                g2 = q["verdict"]["gates"].get("G2_visible")
                if g2:
                    outcome += f" (visible {g2['base']:.3f}→{g2['cand']:.3f})"
            au = r["audit_summary"]
            L.append(f"| {r['id']} | {r['lane']} | {b['kind']} | {b['title'][:70]} | ${r['cost_usd'] or 0:.2f} | {outcome} | "
                     f"{len(au['flags'])} / {len(au['denied'])} |")
        L.append("")
        for r in w["agents"]:
            au = r["audit_summary"]
            for f in au["flags"][:5]:
                L.append(f"- audit {r['id']}: **{f['flag']}** via {f['tool']}: `{f['input'][:120]}`")
            for d in au["denied"][:5]:
                L.append(f"- denied {r['id']}: {d['tool']} `{d['input'][:100]}`")
        L.append("")
    L += ["## Board", ""]
    for b in board:
        L.append(f"- **{b['title']}** ({b['lane']}, {b['kind']}, confidence {b['confidence']}) — {b['status']}")
        if b["summary"]:
            L.append(f"  {b['summary']}")
        for o in b.get("other_findings", []):
            L.append(f"  - noted: {o}")
    (run_dir / "report.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
