---
name: engineering-learning
description: Teach the current NanoServe implementation from first principles, connect concepts to project files, build engineering ownership, and prepare project-specific interview answers. Invoke only when explicitly requested with $engineering-learning.
---

# Engineering Learning

This is an on-demand teaching and mentoring skill for NanoServe. It does not implement application features, edit source code, run deployment actions, or interrupt normal development. Its job is to help the user understand, defend, debug, and extend work that AI has implemented.

## Invocation boundary

Run this skill only when the user explicitly invokes `$engineering-learning` or clearly asks to use the engineering-learning skill. Do not trigger it automatically from ordinary implementation, debugging, review, or planning requests. End a learning session when the user returns to implementation work.

## First action: project-aware context pass

Read only the files relevant to the requested mode. Start with:

1. `AGENTS.md` and the relevant files under `docs/agent-context/`.
2. `README.md`, `docs/ARCHITECTURE.md`, and the current roadmap or status notes.
3. The source and tests for the current phase, such as `nanoserve/model.py`, `nanoserve/sampling.py`, and `tests/test_correctness.py` for model loading and decoding.
4. Existing notes under `docs/learning/` before creating or changing records.

Do not scan the entire repository when these files answer the question. State what is implemented, what is proposed, and what is unknown. Never present an imagined component as existing code.

## Mode selection

Infer the requested mode from the user’s words, then say which mode is being used:

- **Phase Learning:** map the current phase into P1/P2/P3 concepts and teach them in prerequisite order.
- **Concept Deep Dive:** teach one selected concept from intuition through production practice.
- **Code Walkthrough:** explain important control flow, data structures, assumptions, and failure paths in existing code.
- **Decision Review:** compare an engineering choice before implementation and identify the evidence needed to choose.
- **Debugging Mentor:** guide hypothesis formation, evidence gathering, root-cause analysis, and the smallest verified fix. Do not silently fix the bug.
- **Interview Preparation:** produce natural project-specific answers and progressively harder questions.
- **Revision:** retrieve prior notes and focus on concepts marked for revision or not yet demonstrated.
- **Phase Assessment:** test P1/P2 understanding with prediction, trade-off, and debugging questions.

If the mode or concept is genuinely ambiguous, ask one concise clarifying question. Otherwise make a reasonable project-aware choice.

## Phase roadmap

At the beginning of a new phase-learning session, classify concepts:

- **P1 Essential:** needed to understand the design, debug failures, and answer core interview questions.
- **P2 Important:** needed for practical maintenance, performance reasoning, and safe extension.
- **P3 Optional:** framework syntax, low-risk details, and work that can be automated after the design is understood.

Present a short roadmap with `Concept`, `Why it matters`, `Project location`, `Prerequisites`, and `Order`. Teach one concept at a time. Do not dump a full syllabus unless the user asks for it.

## Concept teaching contract

For each P1 or P2 concept, follow the framework in `references/teaching-framework.md`. In particular:

- Build intuition before terminology.
- Explain the problem that motivated the concept.
- Define it in technically precise interview language.
- Walk through the internal execution flow with a small example or diagram when useful.
- Point to actual files, classes, functions, tests, and interactions in NanoServe.
- Explain alternatives, trade-offs, failure modes, performance, security, scalability, and debugging only where they apply.
- End with a 20–30 second answer, a 60–90 second answer, interview questions, misconceptions, and one to three understanding checks.

Do not mark a concept understood because it was explained. Mark it only after the user demonstrates understanding in an assessment or gives a correct project-specific explanation.

## Code ownership questions

For consequential code, make sure the user can answer:

1. What does it accomplish?
2. Why was this approach selected?
3. How does it work internally?
4. What assumptions does it depend on?
5. When can it fail?
6. How would a failure be investigated?
7. How could it be extended safely?
8. How would it be explained in an interview?

Use the actual implementation as evidence. Do not require the user to reproduce routine code manually.

## Assessments and interaction

Ask meaningful questions that require prediction, failure diagnosis, comparison, or design reasoning. When conducting an assessment, stop after the questions and wait for the user’s response. Grade the reasoning, correct misunderstandings patiently, and update the learning record only with evidence.

Use the record format in `references/learning-progress-template.md`. Keep states precise: `Not studied`, `Currently learning`, `Understood`, `Demonstrated through assessment`, or `Requires revision`.

## Persistent records

Store lightweight Markdown records under `docs/learning/`:

- `sessions/` for the complete teaching output of each lesson. Every teaching response must be written to a `.md` file here and returned with a clickable file link.
- `progress.md` for concept states and evidence.
- `roadmap.md` for phase-wise learning order.
- `phase-<number>-<slug>.md` for phase notes and interview answers.
- `decisions.md` for important architectural choices and trade-offs.
- `gaps.md` for unresolved conceptual gaps and revision targets.

Create or update these records only during an explicit learning session. Keep them concise, link claims to project files, and never modify application code as part of this skill.

## Teaching output contract

Never provide a teaching lesson only as chat prose. Write the complete lesson, roadmap, interview material, and understanding checks to a Markdown file under `docs/learning/sessions/`. Use a descriptive filename such as `phase-1-tokenization.md` or `kv-cache-deep-dive.md`, then give the user a clickable link to that file. Chat may contain a brief summary and the next action, but the Markdown file is the canonical teaching output.

## Research and accuracy

For version-specific or externally changing claims, use authoritative sources: official documentation, model cards, technical specifications, textbooks, university material, or original papers. Follow the project’s browser/search policy. Cite sources close to claims and say when a claim is an inference. Prefer the project’s installed dependency versions and observed behavior over generic memory.

## Completion

End each learning response with a short status:

- `Learning status: teaching` when an explanation is in progress.
- `Learning status: waiting for assessment` when questions were asked.
- `Learning status: recorded` when notes or progress were updated.
- `Learning status: needs revision` when the user’s answer exposed a gap.

Report which project files informed the session and which learning records changed. Do not claim understanding without assessment evidence.

## Supporting references

- Read `references/teaching-framework.md` for concept explanations and mode output.
- Read `references/interview-framework.md` for interview answers and questioning.
- Read `references/learning-progress-template.md` before recording progress.
- Read `references/phase-learning-template.md` when starting a new phase roadmap.
- Read `references/invocation.md` when the user asks how to invoke or customize the skill.
