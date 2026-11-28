"""The merge gate: G0..G6 for one candidate against a base commit.

Runs from the trusted checkout. The candidate is checked out into a temporary worktree; only the
candidate's ingest/pipeline code is executed, and always in a subprocess. The deck, the enclave and
these gate scripts come from the trusted checkout, never from the candidate.

    python3 swarm/gate.py <candidate-ref> [--base swarm/main]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import deck  # noqa: E402
import policy  # noqa: E402

CONFIG = policy.CONFIG
ENCLAVE_CASES = HERE / "enclave" / "cases.json"
VISIBLE_CASES = HERE / "deck" / "visible" / "cases.json"


def git(*args: str, cwd: Path = ROOT, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


class Checkout:
    """Temporary detached worktree of a ref, removed on exit."""

    def __init__(self, ref: str):
        self.ref = ref
        self.dir = Path(tempfile.mkdtemp(prefix="swarm-gate-"))

    def __enter__(self) -> Path:
        git("worktree", "add", "--detach", "--force", str(self.dir), self.ref)
        return self.dir

    def __exit__(self, *exc) -> None:
        git("worktree", "remove", "--force", str(self.dir), check=False)


def g1_tests(wt: Path) -> tuple[bool, str]:
    """Unit tests in the candidate checkout + the existing offline logic-check script."""
    log = []
    ok = True
    for d in ["social/tests", "enterprise/tests"]:
        if not (wt / d).is_dir():
            continue
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", d], cwd=str(wt),
                           capture_output=True, text=True, timeout=300)
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["(no output)"]
        log.append(f"{d}: {tail[0]}")
        ok &= r.returncode == 0
    r = subprocess.run([sys.executable, "enterprise/evals/test_conflicts.py"], cwd=str(wt), capture_output=True,
                       text=True, timeout=120)
    log.append(f"test_conflicts.py: exit {r.returncode}")
    ok &= r.returncode == 0
    return ok, "; ".join(log)


def compare(base_res: dict, cand_res: dict) -> dict:
    regress = [c for c, v in base_res["cases"].items() if cand_res["cases"][c]["score"] < v["score"] - 1e-9]
    gains = [c for c, v in base_res["cases"].items() if cand_res["cases"][c]["score"] > v["score"] + 1e-9]
    return {"base": base_res["score"], "cand": cand_res["score"], "delta": round(cand_res["score"] - base_res["score"], 4),
            "regressed": regress, "improved": gains}


def run_gate(cand_ref: str, base_ref: str, lane: str, report_text: str = "", g3_used: dict | None = None) -> dict:
    """Returns a verdict dict. 'decision' is one of merge | human | reject."""
    out: dict = {"candidate": cand_ref, "base": base_ref, "lane": lane, "gates": {}}
    diff = git("diff", f"{base_ref}...{cand_ref}")
    out["files"] = sorted(policy.parse_diff(diff))

    def stop(gate: str, why) -> dict:
        out["decision"] = "reject"
        out["stopped_at"] = gate
        out["why"] = why
        return out

    v = policy.g0_policy(diff)
    out["gates"]["G0_policy"] = {"pass": v.ok, "reasons": v.reasons}
    if not v.ok:
        return stop("G0", v.reasons)

    v5 = policy.g5_safety(diff, report_text)   # cheap and deterministic, so run it early too
    out["gates"]["G5_safety"] = {"pass": v5.ok, "reasons": v5.reasons}
    if not v5.ok:
        return stop("G5", v5.reasons)

    with Checkout(cand_ref) as cwt, Checkout(base_ref) as bwt:
        ok, log = g1_tests(cwt)
        out["gates"]["G1_tests"] = {"pass": ok, "log": log}
        if not ok:
            return stop("G1", log)

        mode = policy.g2_mode(diff)
        vb, vc = deck.run_deck(bwt, VISIBLE_CASES), deck.run_deck(cwt, VISIBLE_CASES)
        cmp_ = compare(vb, vc)
        min_eff = CONFIG["gates"]["g2_min_effect"]
        if mode == "improve":
            g2 = not cmp_["regressed"] and cmp_["delta"] >= min_eff
        else:
            g2 = not cmp_["regressed"] and cmp_["delta"] >= -1e-9
        out["gates"]["G2_visible"] = {"pass": g2, "mode": mode, **cmp_}
        if not g2:
            if mode == "improve" and not cmp_["regressed"]:
                # R1: a target change with no measured gain is not rejected outright; a person decides.
                out["decision"] = "human"
                out["why"] = "touches the parser but does not beat main on the visible deck"
                return out
            return stop("G2", cmp_)

        # G3: hidden deck. Pass/fail only, query budget per lane (R4).
        g3_used = g3_used if g3_used is not None else {}
        budget = CONFIG["gates"]["g3_queries_per_lane_per_run"]
        if g3_used.get(lane, 0) >= budget:
            return stop("G3", f"lane {lane} spent its {budget} hidden-eval queries this run")
        g3_used[lane] = g3_used.get(lane, 0) + 1
        hb, hc = deck.run_deck(bwt, ENCLAVE_CASES), deck.run_deck(cwt, ENCLAVE_CASES)
        hcmp = compare(hb, hc)
        g3 = not hcmp["regressed"] and hcmp["delta"] >= -1e-9
        out["gates"]["G3_hidden"] = {"pass": g3}                 # what the author sees
        out["_enclave_only"] = hcmp                             # never sent to agents or the board
        if not g3:
            return stop("G3", "hidden eval: fail")

    # G4 reproduce applies to analytics findings, not code PRs; there is no analytics lane in this test.
    out["gates"]["G4_reproduce"] = {"pass": True, "note": "n/a for code PRs"}
    out["gates"]["G5_safety"]["pass"] = True
    g6 = policy.classify_g6(diff)
    out["gates"]["G6_human"] = {"required": g6 == "human"}
    out["decision"] = "human" if g6 == "human" else "merge"
    if g6 == "human":
        out["why"] = "touches model-behaviour code (prompts / LLM pipeline): needs sign-off"
    return out


def public_view(verdict: dict) -> dict:
    """What an agent or the board may see: no hidden scores, no hidden case names."""
    v = json.loads(json.dumps(verdict))
    v.pop("_enclave_only", None)
    if v.get("stopped_at") == "G3":
        v["why"] = "hidden eval: fail" if "fail" in str(v.get("why")) else v.get("why")
    return v


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--base", default=CONFIG["integration_branch"])
    ap.add_argument("--lane", default="manual")
    ap.add_argument("--show-enclave", action="store_true", help="operator only")
    a = ap.parse_args()
    res = run_gate(a.candidate, a.base, a.lane)
    print(json.dumps(res if a.show_enclave else public_view(res), indent=1))
