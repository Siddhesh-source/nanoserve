# Invocation

Invoke the skill explicitly from the NanoServe project with:

```text
$engineering-learning phase learning
```

Useful requests:

```text
$engineering-learning teach me the current model loading phase from first principles
$engineering-learning deep dive into autoregressive decoding and KV caches
$engineering-learning walk me through nanoserve/model.py and tests/test_correctness.py
$engineering-learning review whether FP16 TinyLlama is the right next model decision
$engineering-learning mentor me through this failing correctness test without fixing it first
$engineering-learning prepare me for an interview about NanoServe's sampling design
$engineering-learning assess whether I understand the completed model loading phase
$engineering-learning revise the concepts I marked as requiring revision
```

The skill is explicit-only and should not run during ordinary feature implementation unless the user invokes `$engineering-learning`.

Every teaching session is saved as a Markdown file under `docs/learning/sessions/` and returned as a clickable file link. The chat response is only a short handoff.
