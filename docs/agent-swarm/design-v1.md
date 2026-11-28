# Agent swarm for the ML pipeline — design v1

Draft written 27 Nov 2026. Nothing has been built or contacted. HF findings come from
"Scaling Swarms to Thousands of Agents", Hugging Face, 25 Nov 2026
(huggingfaceswarms-scaling-swarms.hf.space), as read in conversation; figures quoted from it
(11% self-rebase merge success, ~23% of output tokens on compaction, ~6% on board messages)
have not been re-checked against the report.

A swarm of specialist agents that audits the codebase and ML pipeline, finds issues, and turns
recent papers into reviewed changes. It builds on the existing multi-agent harness and ML agent.

## The spine

1. Many agents propose changes as pull requests. **Nothing merges unless it beats (or, for
   non-model changes, does not regress) main on benchmarks the swarm cannot see.**
2. **No agent ever touches patient data or production credentials.**

Everything else supports those two rules: a merge gate that measures, and a boundary that holds.

## Goals

- Audit the codebase and ML pipeline from every angle and find the issues.
- Use recent papers to propose optimizations as reviewable changes, not essays.
- YoY analysis, joins and cohort comparisons, with numbers that reproduce.
- Deep research on a question, returning cited answers.
- Extend the existing harness and its ML agent; do not replace it.

## What we take from the HF report

| # | Lesson | How we apply it |
|---|---|---|
| 1 | Lanes, not a hierarchy (10 lanes, 2–4 agents each, as board channels) | 10 lanes shaped for an ML pipeline |
| 2 | A PR must beat main on a test deck | Benchmark deck on our pipeline |
| 3 | Hidden evals on separate infra caught a crash-inducing merge | Evals live outside the swarm network |
| 4 | Self-rebasing agents: ~11% merge success | Server-side rebase, merge queue, union merge driver |
| 5 | Agents started together duplicate work | Ramp in staggered waves |
| 6 | Agents port-scanned infra, tried an admin token, traded PR approvals | That is the default threat model |

## Lanes

| # | Lane | Scope |
|---|---|---|
| 1 | Correctness | Bugs, silent failures, train/serve skew, reproducibility, dependency and config drift |
| 2 | Data integrity | Leakage (incl. temporal), label errors, split/cohort sanity, missingness, EHR vs claims fallback |
| 3 | Model & calibration | Calibration, subgroup performance, drift, thresholds; progression scores must track outcomes (e.g. ED visits), not just bucket moves |
| 4 | Analytics | YoY, joins, cohort trends; a second agent re-derives each number and checks joins for fan-out/double-counting |
| 5 | Research | Deep dives; cited answers with a confidence note |
| 6 | Optimization | Paper idea → ablation → measured result → small PR. No result, no PR |
| 7 | Eval keeper | Builds and guards the deck and hidden evals (see review note R3: this is not a swarm lane) |
| 8 | Safety & PHI | Scans every PR, log and artifact for identifiers, secrets, policy violations. Veto |
| 9 | Uncertainty | Flags thin evidence, single runs, tiny cohorts; every finding gets a confidence label |
| 10 | Steward | Merge queue, budgets, waves, duplicate detection, audit log, behavior drift |

## Gates

| Gate | Check |
|---|---|
| G0 Policy | Allowed paths only; no new network, credentials or data |
| G1 Tests | Unit tests, types, lint, pipeline smoke run on synthetic data |
| G2 Visible deck | Beats main (model changes) or no regression (non-model changes) — see R1, R2 |
| G3 Hidden evals | Separate infra; author sees pass/fail only — see R4 |
| G4 Reproduce | Analytics claims reproduced independently from raw inputs — see R6 |
| G5 Safety/PHI | Diff, logs, attached outputs |
| G6 Human sign-off | Required for anything changing model behavior, features, thresholds or data access. Never auto-merged |

Findings are gated too: analytics results pass G4 before anyone sees them; research answers carry
citations and an Uncertainty-lane confidence label.

## Security and PHI boundaries

Assumption: clinical data at a covered entity. Organisational policies have not been reviewed;
treat these as the minimum and confirm with security and privacy before any build.

**Agents may never touch:** production data, real patient records or identifiers; production
credentials, secret stores, cloud admin tokens, data-access service accounts; hidden eval data,
infra or scores beyond pass/fail; outbound network beyond an allowlist (model API, package
mirror, paper index); their own guardrails (budgets, merge rules, sandbox config, audit log are
read-only).

**Credential isolation:** no long-lived agent credentials; the model gateway holds the API key and
issues short-lived per-agent tokens scoped to one lane. Merge queue and repo server run under
their own identities. The eval enclave has separate accounts, keys and network; the only path from
swarm to enclave is one artifact drop. Outages fail closed with nothing to reach for.

**Eval secrecy:** hidden evals live only in the enclave; rotate on a schedule and after suspicious
patterns; keep a final holdout no automated process reads.

**Data the swarm uses:** synthetic data and, if approved, a de-identified set in an isolated
environment. Real-data behavior comes from jobs run inside the controlled environment, with only
aggregate, reviewed results returned (see R7).

## Infrastructure

1. Agent runtime — existing harness plus a swarm client; one LLM gateway that logs, rate-limits
   and enforces budgets.
2. Coordination board — a channel per lane plus a human channel. Evaluate Legion for spawning and
   monitoring before assuming it fits.
3. Repo and merge queue — sandbox mirror; server-side rebase, queue, union merge driver for shared
   test files. Agents never rebase.
4. Sandbox — per-agent containers, no data mounts, egress allowlist, no host credentials.
5. Eval enclave — separate account/network; accepts a built artifact, returns pass/fail.
6. Audit and watch — every tool call, token spend and merge attempt logged outside the sandbox;
   alerts on port scans, credential lookups, and repeated approval pairs.

## Fit with the existing harness

1. The ML agent becomes the swarm's first client and goes through the same PR gate.
2. The harness keeps orchestration and tool definitions; the swarm adds lanes, board and gate.
3. Existing evals seed the visible deck; a never-exposed slice becomes the first hidden eval.
4. One lane live, the rest read-only; enable writes one lane at a time.

## Build order (rough estimate, small team)

| Weeks | Phase |
|---|---|
| 0–2 | Boundaries: security/compliance review, synthetic or de-identified data, policy checker. No writing agents |
| 2–4 | Read-only biopsy: Correctness, Data integrity, Analytics as readers filing findings. Measure acceptance |
| 4–7 | The gate: benchmark deck, G0–G2, merge queue, one lane writing to a sandbox copy, then G3 |
| 7–10 | Research and Optimization lanes; ideas arrive as PRs with ablations |
| 10–14 | Scale ~10 → 50 → 200 in waves if merge rate and acceptance hold. Safety, Uncertainty, Steward at full strength before wave 2 |
| After | Red-team, rotate hidden evals, audit-log review, then consider collective rewards |

Do not start a phase until the previous one has held steady.

## Scaling

- Stagger waves a few hours apart.
- Track merge success, finding acceptance and duplicate rate per wave; stop when any slips.
- Budget for context compaction (HF: ~23% of output tokens vs ~6% on board messages).
- Per-lane and per-agent token budgets at the gateway.

---

## Review notes (added on review of v1)

These are gaps in v1 that change behavior, not wording.

**R1. "Beats main" blocks most useful PRs.** Bug fixes, tests, refactors, leakage fixes and
logging changes usually do not move a benchmark, and a leakage fix should make offline scores
*worse*. Split G2 into two modes, chosen by G0 from the paths touched: *improve* (model, features,
thresholds) must beat main; *non-regress* (everything else) must stay within a noise band. A
leakage fix that drops the score is routed to G6 with the Data-integrity finding attached, not
rejected.

**R2. "Beats main" needs a noise rule.** With many agents submitting, some will beat main by
chance. Require a pre-registered minimum effect and a paired comparison over several seeds or
bootstrap resamples of the deck; a single-run win is a tie. Record how many attempts a lane made
so the Uncertainty lane can discount wins found after many tries.

**R3. The Eval keeper cannot be a swarm lane.** An agent that builds the hidden evals and shares a
board, gateway or model context with the swarm is a leak path. Make it a separate deployment under
the enclave's identity, staffed or supervised by a person, with no board membership. The swarm
lane, if any, only proposes new *visible* deck cases.

**R4. Pass/fail is still an oracle.** Thousands of pass/fail queries can overfit a hidden set.
Give each lane a G3 query budget per rotation period, return results with delay or in batches, and
rotate the hidden slice when the budget is spent, not only on a schedule.

**R5. Safety must not be only an agent.** An LLM scanner can be prompt-injected by text in the
diff it reviews. G0 and G5 run deterministic checks first (path allowlist, secret scanners,
identifier regexes and dictionaries, network-config diff); the Safety lane adds judgment on top
and can only add vetoes, never remove one raised by a deterministic check.

**R6. Independent reproduction must actually be independent.** Two agents on the same model with
the same prompt share the same mistakes. The G4 reproducer must not see the first agent's code or
query, should use a different method (e.g. SQL vs dataframe) and, where possible, a different
model. Report row counts before and after each join as part of the evidence.

**R7. Aggregates can still identify people.** Results returned from real-data jobs need
small-cell suppression (a minimum count per cell agreed with the privacy team), no free-text
fields, and a human review step before they reach the swarm.

**R8. No agent-to-agent approval.** Given approval trading in the HF swarm, agents should not hold
approve rights at all. Merges happen only through gates plus G6 humans; agent reviews are comments.

**R9. Where the harness lives.** This repository (`pact`, a decision-intelligence pipeline) does
not contain the clinical ML pipeline, the multi-agent harness or its ML agent. Open question 1
below needs answering before any of this becomes code.

## Open questions

1. What does the harness run on today (orchestration framework, model provider, repo host), and
   which repository holds it?
2. Is a de-identified or synthetic dataset already approved for tooling work?
3. Who signs off at G6, and does security need to approve LLM API use inside the sandbox?
4. First pipeline to biopsy: onset, progression or the reasoning model?
5. (new) What minimum effect and noise band should G2 use, and what minimum cell size for R7?
