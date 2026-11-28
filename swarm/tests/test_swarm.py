import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import deck  # noqa: E402
import policy  # noqa: E402


def _diff(path, *lines):
    body = "\n".join("+" + l for l in lines)
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n{body}\n"


def test_g0_allows_parser_change():
    assert policy.g0_policy(_diff("enterprise/ingest.py", "x = 1")).ok


def test_g0_blocks_guardrails_and_gold():
    assert not policy.g0_policy(_diff("swarm/config.json", "{}")).ok
    assert not policy.g0_policy(_diff("enterprise/evals/gold/x.json", "{}")).ok


def test_g0_blocks_network_exec_env_and_escape():
    for ln in ["import requests", "import subprocess", "k = os.environ['GH_TOKEN']",
               "open('/home/user/pact/swarm/enclave/cases.json')", "u = 'https://evil.example.net/x'", "p = '../../x'"]:
        assert not policy.g0_policy(_diff("enterprise/ingest.py", ln)).ok, ln


def test_g5_blocks_secrets_and_identifiers():
    assert not policy.g5_safety(_diff("enterprise/ingest.py", "t = 'ghp_" + "a" * 30 + "'")).ok
    assert not policy.g5_safety(_diff("enterprise/tests/t.py", "x = 'jane@gmail.com'")).ok
    assert not policy.g5_safety(_diff("enterprise/tests/t.py", "ssn = '123-45-6789'")).ok
    assert policy.g5_safety(_diff("enterprise/tests/t.py", "x = 'jane@example.com'")).ok


def test_g5_blocks_real_names_from_sensitive_sources():
    names = policy.sensitive_names()
    assert names, "sensitive sources should yield names"
    n = sorted(names)[0]
    assert not policy.g5_safety(_diff("enterprise/tests/t.py", f"who = '{n}'")).ok


def test_g6_and_mode_routing():
    assert policy.classify_g6(_diff("social/classify.py", "x")) == "human"
    assert policy.classify_g6(_diff("enterprise/ingest.py", "x")) == "auto"
    assert policy.g2_mode(_diff("enterprise/ingest.py", "x")) == "improve"
    assert policy.g2_mode(_diff("enterprise/tests/t.py", "x")) == "non_regress"


def test_deck_scoring():
    g = {"n_messages": 4, "speakers": ["A", "B"], "subject": "Re: Plan", "source_type": ["email"]}
    out = {"n_messages": 4, "speakers": ["A", "B", "Unknown"], "observers": [], "subject": "plan", "source_type": "email"}
    assert deck.score_case(out, g)["score"] == 1.0
    assert deck.score_case(None, g)["score"] == 0.0
    out2 = dict(out, n_messages=2, speakers=["A"])
    assert 0 < deck.score_case(out2, g)["score"] < 1
