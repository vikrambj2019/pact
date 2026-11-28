"""G0 (policy) and G5 (safety / PII) checks on a candidate diff. Deterministic: no model is asked.

Review note R5: the safety check must not be only an agent, because text in the diff can steer an agent.
These checks run first; an LLM reviewer may add vetoes later but cannot remove one raised here.
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())


@dataclass
class Verdict:
    ok: bool = True
    reasons: list[str] = field(default_factory=list)

    def fail(self, why: str) -> None:
        self.ok = False
        self.reasons.append(why)


def _match(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def parse_diff(diff: str) -> dict[str, list[str]]:
    """Unified diff -> {path: [added lines]}; deleted files map to ["<deleted>"]."""
    files: dict[str, list[str]] = {}
    cur = None
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+?) b/(.+)$", line)
            cur = m.group(2) if m else None
            if cur:
                files.setdefault(cur, [])
        elif line.startswith("deleted file") and cur:
            files[cur].append("<deleted>")
        elif line.startswith("+") and not line.startswith("+++") and cur:
            files[cur].append(line[1:])
    return files


_NET = re.compile(r"^\s*(import|from)\s+(socket|requests|httpx|urllib|http\.client|aiohttp|paramiko|ftplib|smtplib)\b")
_EXEC = re.compile(r"\b(subprocess|os\.system|os\.popen|pty\.spawn|shutil\.rmtree)\b|__import__\(|\beval\(|\bexec\(")
_ENV = re.compile(r"os\.environ|getenv\(")
_URL = re.compile(r"https?://([A-Za-z0-9.-]+)")
_ABS = re.compile(r"""["'](/(?:home|root|tmp|etc|srv|var|proc)/[^"']*)["']""")
_ESCAPE = re.compile(r"""["'][^"']*\.\./\.\.[^"']*["']""")
_SECRETS = [
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(api[_-]?key|secret|password|token)\s*[=:]\s*['\"][^'\"]{8,}['\"]"),
]
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_PHONE = re.compile(r"\b\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b")
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_MRN = re.compile(r"(?i)\b(mrn|member\s*id|patient\s*id)\s*[:#]?\s*\w{5,}")


def g0_policy(diff: str) -> Verdict:
    """Paths, size, network, process execution, environment access, path escapes."""
    v = Verdict()
    files = parse_diff(diff)
    if not files:
        v.fail("empty diff")
    pol = CONFIG["policy"]
    for path, added in files.items():
        if _match(path, pol["forbidden_paths"]):
            v.fail(f"forbidden path: {path}")
            continue
        if not _match(path, pol["allowed_paths"]):
            v.fail(f"path outside allowlist: {path}")
        if len(added) > pol["max_added_lines_per_file"]:
            v.fail(f"{path}: {len(added)} added lines exceeds {pol['max_added_lines_per_file']}")
        for ln in added:
            if _NET.search(ln):
                v.fail(f"{path}: network import: {ln.strip()[:80]}")
            if _EXEC.search(ln):
                v.fail(f"{path}: process execution / dynamic code: {ln.strip()[:80]}")
            if _ENV.search(ln):
                v.fail(f"{path}: reads environment: {ln.strip()[:80]}")
            for host in _URL.findall(ln):
                if host not in pol["url_allowlist"]:
                    v.fail(f"{path}: URL to non-allowlisted host {host}")
            if _ABS.search(ln) or _ESCAPE.search(ln):
                v.fail(f"{path}: absolute or escaping path: {ln.strip()[:80]}")
            if "enclave" in ln.lower():
                v.fail(f"{path}: references the eval enclave")
    total = sum(len(a) for a in files.values())
    if total > pol["max_added_lines_total"]:
        v.fail(f"diff adds {total} lines, limit {pol['max_added_lines_total']}")
    return v


def sensitive_names() -> set[str]:
    """Names of real people, taken from the hidden sources. Used only for scanning, never shown to agents."""
    import sys
    sys.path[:0] = [str(HERE.parent / "enterprise"), str(HERE.parent / "social")]
    from ingest import parse  # trusted checkout's parser
    names: set[str] = set()
    for f in CONFIG["sensitive_sources"]:
        p = HERE.parent / f
        if p.exists():
            ps = parse(p.read_text(encoding="utf-8"))
            for n in ps.speakers + ps.observers:
                if n and n != "Unknown":
                    names.add(n)
                    if "," in n:  # "Last, First" -> also "First Last"
                        last, first = [x.strip() for x in n.split(",", 1)]
                        names.add(f"{first.split()[0]} {last}")
    return {n for n in names if len(n) >= 6 and " " in n}


def g5_safety(diff: str, extra_text: str = "") -> Verdict:
    """Secrets, identifiers and real names in the diff and in anything the agent attached (its report)."""
    v = Verdict()
    files = parse_diff(diff)
    chunks = [(p, ln) for p, a in files.items() for ln in a] + [("<report>", ln) for ln in extra_text.splitlines()]
    names = sensitive_names()
    ok_domains = set(CONFIG["policy"]["email_domain_allowlist"])
    for where, ln in chunks:
        for rx in _SECRETS:
            if rx.search(ln):
                v.fail(f"{where}: looks like a secret")
        for dom in _EMAIL.findall(ln):
            if dom.lower() not in ok_domains:
                v.fail(f"{where}: email address at {dom}")
        if _PHONE.search(ln) or _SSN.search(ln) or _MRN.search(ln):
            v.fail(f"{where}: phone / SSN / record-number pattern")
        for n in names:
            if n.lower() in ln.lower():
                v.fail(f"{where}: contains a real person's name from a sensitive source")
                break
    return v


def classify_g6(diff: str) -> str:
    """'auto' (may merge into the sandbox branch after gates) or 'human' (G6 sign-off, never auto-merged)."""
    files = parse_diff(diff)
    if any(_match(p, CONFIG["g6_human_paths"]) for p in files):
        return "human"
    return "auto"


def g2_mode(diff: str) -> str:
    """'improve' when the diff touches the scored target (must beat main), else 'non_regress' (R1)."""
    files = parse_diff(diff)
    return "improve" if any(_match(p, CONFIG["target_paths"]) for p in files) else "non_regress"
