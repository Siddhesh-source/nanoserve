# Optimization gate: namespaced prefix cache isolation

## Target and baseline

The target is to remove cross-tenant prefix reuse without losing reuse within a
tenant. The baseline keyed prefix entries only by token tuple, so equal prompts
shared entries regardless of request namespace.

This is a correctness and security-boundary optimization, not a throughput
optimization. The relevant evidence is deterministic cache behavior, scheduler
propagation, API propagation, refcount safety, and cleanup. No performance
claim is made.

## Root cause

`PagedKVCache._prefix_entries` used `Tuple[int, ...]` as its complete key. Token
equality was treated as permission to reuse KV blocks. The cache had no concept
of a tenant or model namespace, so the scheduler could not express isolation.

## Strategy

The selected strategy is namespaced prefix keys, `(namespace, token_prefix)`,
with a default namespace for compatibility. This keeps block sharing explicit,
preserves copy-on-write and eviction, and avoids changing the authoritative
sequence storage. The design follows the serving-system principle that logical
cache identity must include the isolation scope, not only content identity.

Rejected alternatives:

1. Disabling prefix caching globally would remove the boundary risk by losing
   the feature and its performance value.
2. Hashing only token content with a stronger hash would still allow cross-
   tenant reuse and would not solve the authorization boundary.
3. Deriving a namespace from arbitrary client input without an authentication
   change would create a label, not a trusted tenant identity. The API documents
   this limitation and keeps authentication out of scope.

## Implementation and tests

- Added namespace validation and normalization in cache, scheduler, and API.
- Added namespace-aware lookup, allocation, registration, eviction protection,
  and sequence ownership checks.
- Propagated namespace through scheduler request state and API `user` handling.
- Added cache isolation, mismatch, scheduler, service, and HTTP propagation
  tests.
- Updated architecture documentation with the trust boundary.

## Before/after evidence

| Scenario | Before | After |
|---|---|---|
| Same prefix, same namespace | Hit | Hit |
| Same prefix, different namespace | Hit | Miss |
| Register a sequence under another namespace | Allowed by key shape | Rejected |
| Existing callers with no namespace | Shared implicit key | `default` namespace |
| Focused tests | No namespace coverage | 82 passed |

## Promotion decision

Promote namespaced prefix caching as the safe default behavior, with the
backward-compatible `default` namespace. Do not present the API `user` field as
an authenticated tenant identity. A deployment using multi-tenant data must
map a trusted principal to the namespace before submitting requests.

## Remaining blocker and next experiment

The formal gstack CSO audit is not assessed because its launcher is unavailable.
The next security experiment is to install/restore that approved audit tooling
and run a diff-scoped review against the merged implementation. Separately,
model identity should be added to the namespace key before multiple models
share one cache instance.
