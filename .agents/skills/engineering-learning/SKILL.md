---
name: engineering-learning
description: Project-aware engineering learning and implementation quality gate for NanoServe. Invoke explicitly for phase learning, code walkthroughs, decision reviews, debugging, interview preparation, or after every implementation. After any implementation, run both the critic and optimization-gate modes before declaring the work complete.
---

# NanoServe Engineering Learning and Quality Gate

This on-demand, project-aware skill teaches from first principles and enforces
a post-change quality loop. Teaching output must always be written as a
Markdown file in `docs/learning/` unless the user explicitly requests another
location.

## Required project inspection

Before teaching or reviewing, inspect only relevant files, then read
`AGENTS.md`, `docs/agent-context/rules.md`, `context.md`, `summary.md`, and
`optimization-ledger.md` when present. State what is implemented, proposed,
and unverified. Never convert synthetic, tensor-level, or tiny-model evidence
into an end-to-end production claim.

## Invocation modes

- `$engineering-learning phase learning`
- `$engineering-learning concept deep dive: <concept>`
- `$engineering-learning code walkthrough: <file or feature>`
- `$engineering-learning decision review: <decision>`
- `$engineering-learning debugging mentor: <failure>`
- `$engineering-learning interview preparation: <feature>`
- `$engineering-learning revision: <concept>`
- `$engineering-learning phase assessment: <feature>`
- `$engineering-learning critic`
- `$engineering-learning optimization gate`

`critic` and `optimization gate` are mandatory quality modes after every
implementation, performance optimization, refactor, dependency change,
benchmark, or documentation-backed behavior change.

## Mandatory post-implementation sequence

1. **Critic gate.** Read `references/critic-gate.md`. Inspect the diff and
   lifecycle for correctness, edge cases, capacity, observability,
   documentation, and test gaps. Write a Markdown critic report. Any
   unresolved correctness, lifecycle, capacity, security, or reproducibility
   blocker prevents completion.
2. **Optimization-betterment gate.** Read `references/optimization-gate.md`.
   Turn every material drawback or below-target result into root-cause
   analysis, a research-backed strategy, regression tests, and a reproducible
   comparison. Implement the highest-value safe improvement, rerun local
   verification, and record promotion or no-go evidence in the blocker ledger.
3. **Learning handoff.** Write a concise Markdown report explaining the
   implementation, critic findings, optimization decision, and unresolved
   conceptual gaps.

The optimization gate may close only when the target is met, three materially
different research-backed strategies have been rejected with evidence, or an
external blocker has a reproducible diagnosis, owner, and next experiment.

## Verification policy

Before CI or a pull request, run Black, flake8, mypy where dependencies are
available, focused tests, the full test suite, and the relevant local GPU smoke
test on the RTX 3050 when the model fits. Record environment limitations.
Run `python scripts/verify_learning_gates.py --base <base-commit>`; CI runs the
same verifier. Verify GitHub Markdown descriptions before continuing.

## Teaching framework

For learning responses, classify concepts as P1 Essential, P2 Important, or P3
Optional and teach in prerequisite order using actual files. For each P1/P2
concept cover intuition, motivation, technical definition, internal working,
project application, alternatives, production engineering, interview answers,
and one to three understanding questions.

## Persistent records

Maintain Markdown records under `docs/learning/`: `progress.md`, phase
roadmaps, `decisions.md`, `assessments.md`, `critic-reports/`, and
`optimization-reports/`. Do not modify application code during learning-only
mode; critic and optimization modes may modify code only when implementation is
explicitly requested.
