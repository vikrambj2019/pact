"""Benchmark deck for the parser (enterprise/ingest.py).

    python3 swarm/deck.py                       # score this checkout on the visible deck
    python3 swarm/deck.py --repo PATH --cases FILE --json

The parser is the swarm's "model": deterministic, measurable, and it has real gaps.
Each case has gold labels; a case's score is the mean over the fields its gold defines:

  n_messages   1 if exact, else max(0, 1 - |diff| / gold)
  speakers     F1 of the speaker sets ("Unknown" is ignored on both sides)
  observers    F1 of the To/CC-only sets (both empty = 1)
  subject      exact match after stripping Re:/Fw: prefixes and case
  source_type  1 if the parsed type is in the accepted list

A crash or timeout scores 0 for the case. The deck score is the mean over cases.
Each case is parsed in a fresh subprocess, so a candidate cannot see other cases' data
or keep state between them.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Agents get a copy of this file as deck_view.py at their checkout root, with the visible deck in .deck/.
VISIBLE = HERE / "deck" / "visible" / "cases.json"
if not VISIBLE.exists():
    VISIBLE = HERE / ".deck" / "visible" / "cases.json"
DEFAULT_REPO = HERE if (HERE / "enterprise").is_dir() else HERE.parent

_PARSE_ONE = r"""
import json, sys
sys.path[:0] = [sys.argv[1] + '/enterprise', sys.argv[1] + '/social']
from ingest import parse
p = parse(sys.stdin.read())
print(json.dumps({"source_type": p.source_type, "n_messages": len(p.transcript.messages),
                  "speakers": list(p.speakers), "observers": list(p.observers), "subject": p.subject or ""}))
"""


def _subj(s: str) -> str:
    s = (s or "").strip()
    while True:
        t = re.sub(r"^\s*(re|fw|fwd)\s*:\s*", "", s, flags=re.I)
        if t == s:
            break
        s = t
    return re.sub(r"\s+", " ", s).strip().lower()


def _f1(pred: list, gold: list) -> float:
    p = {x for x in pred if x != "Unknown"}
    g = {x for x in gold if x != "Unknown"}
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    tp = len(p & g)
    if not tp:
        return 0.0
    prec, rec = tp / len(p), tp / len(g)
    return 2 * prec * rec / (prec + rec)


def score_case(out: dict | None, gold: dict) -> dict:
    if out is None:
        return {"score": 0.0, "fields": {}, "error": True}
    f = {}
    if gold.get("n_messages") is not None:
        n = gold["n_messages"]
        f["n_messages"] = 1.0 if out["n_messages"] == n else max(0.0, 1 - abs(out["n_messages"] - n) / max(n, 1))
    if gold.get("speakers") is not None:
        f["speakers"] = _f1(out["speakers"], gold["speakers"])
    if gold.get("observers") is not None:
        f["observers"] = _f1(out["observers"], gold["observers"])
    if gold.get("subject") is not None:
        f["subject"] = 1.0 if _subj(out["subject"]) == _subj(gold["subject"]) else 0.0
    if gold.get("source_type") is not None:
        f["source_type"] = 1.0 if out["source_type"] in gold["source_type"] else 0.0
    return {"score": sum(f.values()) / len(f) if f else 0.0, "fields": f, "error": False}


def parse_with(repo: Path, text: str, timeout: int = 20) -> dict | None:
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _PARSE_ONE, str(repo)], input=text, capture_output=True,
                           text=True, timeout=timeout, cwd=str(repo))
    except subprocess.TimeoutExpired:
        return None
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return None


def run_deck(repo: Path, cases_file: Path) -> dict:
    """Score the parser in `repo` on `cases_file`.

    Sources are read from the trusted side, never from the candidate checkout: a path is relative to the
    cases file, or "@repo/<path>" relative to the checkout this deck.py lives in.
    """
    spec = json.loads(cases_file.read_text())
    per = {}
    for c in spec["cases"]:
        s = c["source"]
        p = HERE.parent / s[len("@repo/"):] if s.startswith("@repo/") else cases_file.parent / s
        out = parse_with(repo, p.read_text(encoding="utf-8"))
        per[c["id"]] = score_case(out, c["gold"])
    total = sum(v["score"] for v in per.values()) / len(per) if per else 0.0
    return {"score": round(total, 4), "cases": per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(DEFAULT_REPO), help="checkout whose parser is scored")
    ap.add_argument("--cases", default=str(VISIBLE))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    res = run_deck(Path(a.repo).resolve(), Path(a.cases).resolve())
    if a.json:
        print(json.dumps(res, indent=1))
        return
    for cid, v in res["cases"].items():
        fields = " ".join(f"{k}={x:.2f}" for k, x in v["fields"].items())
        print(f"{v['score']:.3f}  {cid:42s} {'CRASH' if v['error'] else fields}")
    print(f"\nDECK SCORE {res['score']:.4f}  ({len(res['cases'])} cases)")


if __name__ == "__main__":
    main()
