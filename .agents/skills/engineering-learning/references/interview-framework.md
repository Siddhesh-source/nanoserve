# Interview Framework

Use this reference for Interview Preparation, Code Ownership, and Phase Assessment modes.

## Answer structure

Build answers in this order: state the problem and design goal; name the chosen mechanism; explain the execution flow and key invariant; tie it to a NanoServe file, function, or test; state one trade-off and failure mode; explain verification.

## 20–30 second answer

Use two to four sentences. It should be understandable without code and include the project-specific design and reason.

## 60–90 second answer

Add the internal mechanism, important shapes or state, a trade-off, an operational failure, and the evidence used to validate it. Do not recite implementation trivia.

## Question ladder

- **Recall with context:** What problem does this component solve in NanoServe?
- **Prediction:** What output, shape, memory use, or state change should this input produce?
- **Failure diagnosis:** What evidence would distinguish a tokenizer bug from a model-logit bug?
- **Trade-off:** Why choose this approach over a simpler or faster alternative?
- **Extension:** What would change to support batching, streaming, or a KV cache?

## Strong and weak answer signals

Strong answers separate correctness from performance, name assumptions and boundaries, use tests or measurements as evidence, explain rejected alternatives, and describe a failure investigation without guessing.

Weak answers repeat library names without mechanisms, treat roadmap items as implemented, give benchmark numbers without conditions, or say “it should work” without verification.
