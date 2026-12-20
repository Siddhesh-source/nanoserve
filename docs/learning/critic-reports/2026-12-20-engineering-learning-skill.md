# Critic Gate: Engineering-Learning Skill

## Scope and baseline

- Scope: PR #44, the project-level `engineering-learning` skill and learning records.
- Baseline: NanoServe master before PR #44.
- Reviewed: skill metadata and modes, critic/optimization references, persistent
  records, local agent instructions, and CI workflow.

## Findings

### High — mandatory gates are not mechanically enforced

The skill and `AGENTS.md` require critic and optimization reports after every
implementation, but CI has no check that detects implementation-file changes
without those reports. A future contributor or agent can therefore merge code
while skipping the gates. This is an enforceability and reproducibility gap.

**Required remediation:** add a deterministic verifier and run it in CI. It
must require both report classes when implementation paths change, while
allowing documentation-only changes to proceed without a false failure.

### Medium — report relevance is human-reviewed

The current format requires reports but does not machine-check that they name
the changed phase or contain a decision. The verifier should at least require
non-empty Markdown reports with the required gate headings; semantic relevance
remains a critic responsibility.

### Low — local-only instructions are not distributed

`AGENTS.md` and `docs/agent-context/` are intentionally ignored and local-only.
The tracked skill and CI verifier must therefore carry the enforceable project
behavior for fresh clones.

## Existing verification

- Skill files and Markdown records are present.
- PR #44 CI passed style and Python 3.10/3.11 tests.
- No automated post-implementation report check exists.

## Decision

**BLOCKED.** The skill is useful but not enforceable until the verifier and CI
job are implemented. The optimization-betterment gate will address this exact
gap.
