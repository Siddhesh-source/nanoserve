# Optimization gate: trusted cache namespace resolution

## Target and baseline

The target is a cache isolation boundary that cannot be selected by an
untrusted request field. The baseline used `ChatCompletionRequest.user` as the
prefix-cache namespace, which made the label client-controlled and unsuitable
as a tenant authorization boundary.

## Root cause and classification

- Classification: security, correctness, and operability.
- Root cause: API request data was passed directly into cache identity.
- Failure mode: callers could choose arbitrary labels and deployments could
  accidentally treat those labels as authenticated tenant identity.

## Strategy selection

Selected: add an optional `namespace_resolver(Request)` deployment hook, invoke
it only after API authentication, validate its result, fail closed on errors,
and use the fixed service default when no resolver is configured.

Rejected alternatives:

1. Continue using `payload.user`: preserves the vulnerable trust boundary.
2. Add a client-supplied tenant header: still attacker-controlled without a
   trusted gateway overwrite.
3. Disable prefix caching: removes useful behavior and does not solve identity
   modeling elsewhere.
4. Parse JWTs inside NanoServe without a configured identity contract: would
   create a second authentication implementation and unclear key/issuer
   ownership.

## Implementation and tests

- Added the typed `NamespaceResolver` integration contract.
- Ignored `payload.user` for cache identity.
- Added fail-closed validation for empty, non-string, and exception results.
- Documented the trust boundary and deployment responsibility.
- Added adversarial API tests for client override, trusted resolution, invalid
  output, and identity-provider failure.

## Before/after evidence

| Scenario | Before | After |
|---|---|---|
| Client supplies `user=attacker-controlled-value` | Could select namespace | Ignored; service default remains active |
| Trusted deployment identity | No integration hook | Resolver supplies validated namespace |
| Resolver returns invalid identity | Not applicable | Fails closed with server error |
| Resolver fails | Not applicable | Returns service unavailable; no fallback |
| Focused API tests | 17 passed | 21 passed |

## Promotion decision

Promote the resolver boundary as the safe application default. Keep the default
namespace for single-tenant and local deployments. A multi-tenant deployment
must provide a resolver backed by its authenticated identity layer before
claiming tenant isolation.

## Remaining blocker and next experiment

The remaining blocker is external audit readiness, not the namespace code:
`requirements.txt` needs exact hash-pinned public dependencies and the CSO run
needs a qualified Docker/scanner environment. The next experiment is a fresh
comprehensive CSO audit plus a multi-model cache test that includes model ID in
the cache namespace.
