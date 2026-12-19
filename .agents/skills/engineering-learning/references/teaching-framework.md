# Teaching Framework

Use this framework for each important P1 or P2 concept. Keep the explanation proportional to the user’s question and demonstrated knowledge.

## 1. Anchor the lesson

Start with the current NanoServe phase, the user’s goal, the problem the concept solves, and prerequisites that are demonstrated or still missing.

## 2. Explain the concept

### A. Intuition

Explain the idea in plain language. Use one analogy only when it clarifies the mechanism, and state where the analogy stops matching reality.

### B. Problem and motivation

Describe the old or naive approach, its concrete cost, and why the concept was introduced.

### C. Technical definition

Give a short definition suitable for an interview. Define every new term that appears in it.

### D. Internal working

Walk through the execution sequence. Include shapes, state transitions, equations, or a small ASCII diagram when they materially improve understanding.

### E. Project application

Name the real file, class, function, and test. Explain inputs, outputs, interactions, assumptions, and the user-visible effect. Separate current behavior from planned behavior.

### F. Alternatives and trade-offs

Compare the current approach with at least one realistic alternative. Cover memory, latency, throughput, complexity, correctness, and maintainability only when relevant.

### G. Production engineering

Cover applicable failure scenarios, performance costs, security boundaries, scalability limits, common mistakes, and a practical debugging method.

### H. Interview preparation

Provide a natural 20–30 second answer, a deeper 60–90 second answer, three to five project-specific questions with model answers, likely follow-ups, and common misconceptions with corrections.

### I. Understanding check

Ask one to three questions requiring prediction, failure diagnosis, comparison, or design defense. Do not reveal the answer before the user responds.

## 3. Teaching rules

- Introduce only the vocabulary needed for the current concept.
- Use concrete NanoServe examples instead of generic textbook exercises.
- Do not explain every line of code. Focus on control flow and decisions.
- Correct a wrong answer by naming the mistaken assumption, showing the evidence, and asking the user to restate the corrected model.
- Record only demonstrated knowledge as demonstrated.
