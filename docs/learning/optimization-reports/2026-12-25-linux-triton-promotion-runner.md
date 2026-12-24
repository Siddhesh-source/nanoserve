# Optimization gate: Linux/Triton promotion runner

## Target

Make the direct fused-attention experiment reproducible in the environment it
requires: Linux x86_64, CUDA, and the declared Triton extra. The local Windows
machine has CUDA but no Triton, so this phase does not claim a kernel result.

## Implementation

- Added `--decode-path {generic,direct,direct_triton}` to the real capacity
  benchmark.
- Added `scripts/kaggle_direct_triton.py`.
- The runner installs `.[triton]`, executes `check_acceleration_env.py`, runs
  `tests/test_paged_attention.py`, then runs generic and direct-Triton matrices
  at concurrency 1/4/16/32.

## Local evidence

The portable suite passed with 259 tests, 7 skips, and 90.62% coverage. The
local probe reports CUDA available and Triton absent, so the remote Linux lane
is the only valid place to execute this specific candidate.

## Promotion decision

**Ready for one controlled promotion run after push.** This is permitted under
the remote-GPU rule because the external dependency blocker is diagnosed,
the exact command is scripted, and the local correctness gate is green. If the
remote result misses the target, do not resubmit immediately; perform root
cause analysis and record the result first.

## Submission status

The tested revision was pushed as commit `9c48aca`. Submission was attempted
with the installed Kaggle CLI, but authentication failed because neither
`KAGGLE_API_TOKEN` nor `C:\Users\LENOVO\.kaggle\kaggle.json` is present. No
kernel was submitted and no GPU time was consumed. Provide Kaggle credentials,
then rerun the exact scripted command.
