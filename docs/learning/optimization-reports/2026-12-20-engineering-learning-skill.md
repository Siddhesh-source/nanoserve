# Optimization-Betterment Gate: Engineering-Learning Skill

## Target

Make the critic and optimization-betterment gates enforceable for fresh clones,
not merely dependent on an agent remembering the skill instructions.

## Baseline and root cause

Before this improvement, PR #44 added the skill, references, and local agent
rules, but CI had no way to detect an implementation change without the two
required Markdown reports. The root cause was procedural enforcement without a
deterministic repository check. This is an operability and reproducibility
blocker.

## Strategy

Added `scripts/verify_learning_gates.py`. It compares the current revision with
the PR base, detects runtime, test, benchmark, example, dependency, and build
changes, and requires non-empty reports in both `critic-reports/` and
`optimization-reports/`. Documentation-only changes are intentionally exempt to
avoid forcing meaningless reports.

Added a `learning-gates` CI job with full checkout history and the same verifier,
and documented the local command in the skill and learning README.

## Before and after

| Condition | Before | After |
|---|---|---|
| Code change without reports | Passed CI | Fails the learning-gates job |
| Code change with both reports | No automated check | Passes deterministic validation |
| Documentation-only change | No reports required | No reports required |
| Empty report | Not detected | Fails validation |

## Verification

- Verifier path classification tests cover runtime, test, dependency, and
  documentation-only paths.
- Report-directory selection tests cover both mandatory report classes.
- Black, flake8, and the full test suite are required before merge.
- CI will validate the verifier on the follow-up PR itself.

## Promotion decision

**Promoted.** The skill is now mechanically enforceable in CI and locally. The
semantic quality of each report remains a human/critic responsibility; the
verifier intentionally checks presence and minimum substance rather than
pretending to understand engineering judgment.

## Remaining limitation

The verifier cannot determine whether a report is semantically relevant to the
exact diff. That limitation is explicit and is covered by the critic gate's
required evidence review. A future improvement may add structured phase IDs,
but that is not needed to close this enforcement blocker.
