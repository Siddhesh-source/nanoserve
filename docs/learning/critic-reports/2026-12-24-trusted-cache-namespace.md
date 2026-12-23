# Critic report: trusted cache namespace resolution

## Scope and baseline

- Baseline: `f2b419c` (namespaced prefix-cache isolation)
- Goal: remove the client-controlled `user` field from the cache security
  boundary while preserving OpenAI API compatibility and same-tenant reuse.
- Changed paths: `nanoserve/api.py`, `tests/test_api.py`,
  `docs/ARCHITECTURE.md`, and project context.

## Reviewed lifecycle

1. The request is authenticated before namespace resolution.
2. `create_app` optionally invokes the deployment-controlled
   `namespace_resolver(Request)` hook.
3. Missing resolver configuration uses the service's fixed default namespace.
4. Invalid or failing resolver output returns an error and never falls back to
   `payload.user`.
5. The resolved namespace is carried through service submission, scheduler
   admission, cache lookup, allocation, registration, and cleanup.

## Findings

### Blockers

None found in the implemented boundary.

### High and medium findings

None found. The client-controlled `user` value is now deliberately ignored for
cache identity, and the resolver failure paths fail closed.

### Low and informational findings

- The resolver is an integration hook, not an identity provider. Each
  production deployment must connect it to its authenticated principal or
  gateway claims.
- Cross-model cache isolation remains a follow-up if multiple models share one
  cache instance.
- Comprehensive CSO runtime and scanner evidence remains unavailable because
  exact hash-pinned dependencies and a qualified Docker environment are not
  present.

## Verification

- Black: pass.
- flake8: pass.
- Focused API suite: 21 passed.
- Full suite after the final change: pending at report creation; prior full
  gate was 248 passed, 8 skipped, with 90.11% coverage.
- New tests cover client override rejection, trusted resolver selection, empty
  and non-string resolver output, and resolver exceptions.

## Decision

**PASS WITH OPEN FOLLOW-UP.** The client-controlled namespace gap is fixed in
the application boundary. Production identity wiring and comprehensive CSO
verification remain deployment follow-ups, not unresolved correctness defects
in this change.
