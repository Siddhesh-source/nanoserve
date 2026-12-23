# Critic report: namespaced prefix cache isolation

## Scope and baseline

- Issue: #77
- Baseline: `master` at `6e053b4`
- Goal: prevent identical token prefixes from crossing tenant namespaces while
  preserving same-namespace reuse and existing default behavior.
- Changed paths: `nanoserve/cache.py`, `nanoserve/engine/scheduler.py`,
  `nanoserve/api.py`, `docs/ARCHITECTURE.md`, and isolation tests.

## Boundary review

Prefix-index keys now contain `(namespace, token_prefix)`. Lookup, allocation,
registration, eviction, and refcount cleanup use the namespaced key. A live
sequence stores its namespace, and registration rejects attempts to publish it
under another namespace. Scheduler admission carries the request namespace
through lookup and allocation; API request state carries it to the scheduler.
The OpenAI `user` field selects the namespace when present, otherwise the
service default is used.

This namespace is a cache-isolation label, not authentication. The API's user
field is client-controlled unless the deployment maps it from a trusted
identity. The architecture documentation states that production deployments
must use an authenticated tenant principal.

## Findings

### Blockers

None found in the implemented cache boundary. Same-namespace hits, cross-
namespace misses, namespace validation, registration mismatch rejection, and
API propagation are covered by tests.

### High and medium findings

None found in the reviewed diff.

### Low and informational findings

- The formal gstack CSO launcher is unavailable in this environment, so CSO is
  **not assessed**. This report does not claim a formal security audit.
- Cross-model cache isolation remains a deployment responsibility; the current
  namespace is intended to be extended with model identity if multiple models
  share one cache.
- Namespace cardinality is unbounded at the API contract level. A future
  operational policy may need quotas or normalization beyond whitespace trim.

## Verification

- Black, line length 100: pass.
- flake8: pass.
- Focused cache/engine/API suite: 82 passed.
- Full suite: 247 passed, 8 skipped.
- Coverage: 90.20%.
- Formal CSO: not assessed; launcher prerequisite unavailable.

## Decision

**PASS WITH OPEN FOLLOW-UP.** Prefix reuse is namespaced and lifecycle-safe.
Formal security audit and trusted identity integration remain follow-up work.
