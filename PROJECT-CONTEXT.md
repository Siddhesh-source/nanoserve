# NanoServe: LLM Inference Engineering - Project Context

**Version:** 1.0  
**Timeline:** 4-5 weeks  
**Build Cost:** $0  
**Last Updated:** December 19, 2026

## Executive Summary

NanoServe is a production-grade LLM serving engine built from scratch in Python and PyTorch. It implements modern inference optimizations including paged KV cache, continuous batching, prefix caching, and speculative decoding. The project targets inference engineering roles at companies like Baseten ($13B valuation), Modal ($355M Series C), and Fireworks AI ($15B valuation talks).

**Core Value Proposition:** Most junior engineers cannot explain what happens inside vLLM or SGLang. NanoServe demonstrates deep understanding through implementation, testing, and measurement against industry-standard tools.

---

## Market Context & Hiring Landscape

### Industry Signals
- **Baseten:** $300M raised (Jan 2026), reported valuations up to $13B
- **Modal:** $355M Series C, $300M+ annual revenue
- **Fireworks AI:** In talks at $15B valuation
- **Together AI:** $1B+ annualized revenue
- **Job Market:** Inference and performance roles specifically ask for vLLM/SGLang internals knowledge

### Why This Project Stands Out
1. **Rarity:** Few juniors have built serving internals themselves
2. **Depth:** Goes beyond API usage to core algorithms
3. **Proof:** Measured results against industry-standard vLLM
4. **Practical:** Works on free GPU tiers (Kaggle, Colab)

---

## Project Scope: 12 Features with Completion Criteria

### CORE FEATURES (Required for Demo)

#### 1. Model Loading and Decoding
**What:** Load Hugging Face weights for small open models (0.5-1.5B parameters); implement greedy and sampling decode  
**Done When:** Greedy output matches Hugging Face reference token-for-token (100% match)  
**Test:** Unit test comparing outputs on 50+ diverse prompts  
**Deliverable:** `model.py`, `sampling.py`, correctness test suite

#### 2. Paged KV Cache
**What:** Fixed-size memory blocks with block table per sequence (inspired by vLLM PagedAttention)  
**Done When:** Memory usage chart shows clear advantage over naive concatenated cache  
**Test:** Memory profiling at 1, 4, 16, 32 concurrent sequences  
**Deliverable:** `cache.py`, memory benchmark, comparison chart

#### 3. Continuous Batching
**What:** Scheduler adds/removes sequences every step (not static batching)  
**Done When:** Throughput measured at 1-32 concurrent users shows superlinear gains  
**Test:** Throughput comparison: continuous vs static batching  
**Deliverable:** `scheduler.py`, throughput benchmark, comparison chart

#### 4. OpenAI-Compatible API
**What:** Streaming `/v1/chat/completions` endpoint  
**Done When:** Works unmodified with official OpenAI Python client  
**Test:** Integration test with `openai` package; curl test; streaming test  
**Deliverable:** `api.py`, FastAPI/Flask server, integration tests

#### 5. Benchmark Harness
**What:** Automated measurement of TTFT, tokens/sec, p50/p95 latency, GPU memory  
**Done When:** Single command reproduces all charts in README  
**Test:** Deterministic results with fixed random seed  
**Deliverable:** `benchmark.py`, automated chart generation script

#### 6. Correctness Tests
**What:** Unit tests for cache, scheduler, sampling; CI on CPU with tiny model  
**Done When:** >90% code coverage, all tests pass in GitHub Actions  
**Test:** pytest suite running on GitHub Actions with CPU-only PyTorch  
**Deliverable:** `.github/workflows/test.yml`, complete test suite

---

### V1 FEATURES (Makes It Credible)

#### 7. Prefix Caching
**What:** Reuse cached blocks for shared prompt prefixes (system prompts, few-shot examples)  
**Done When:** TTFT reduced ≥50% for requests with shared prefixes  
**Test:** Benchmark with/without prefix caching on identical system prompts  
**Deliverable:** Enhanced `cache.py`, prefix matching algorithm, benchmark

#### 8. Speculative Decoding
**What:** Small draft model proposes tokens; main model verifies in parallel  
**Done When:** Acceptance rate and speed-up documented (target: 1.5x)  
**Test:** Measure acceptance rate, latency, throughput with/without speculation  
**Deliverable:** `speculative.py`, draft model integration, metrics

#### 9. Chunked Prefill
**What:** Split long prompts into chunks so decode requests aren't blocked  
**Done When:** p95 latency for decode users improves under mixed workload  
**Test:** Mixed workload: 50% long prefill (2048 tokens) + 50% short decode  
**Deliverable:** Enhanced scheduler, chunking logic, latency benchmarks

#### 10. Weight Quantization
**What:** int8 weights using existing kernel library (e.g., bitsandbytes)  
**Done When:** Quality (perplexity) and speed compared to fp16 baseline  
**Test:** Perplexity on validation set; throughput comparison  
**Deliverable:** Quantization integration, quality/speed analysis

---

### IMPRESSIVE FEATURES (What Interviewers Remember)

#### 11. Custom Triton Kernel
**What:** Fused operation (e.g., RMSNorm + residual, or paged attention decode)  
**Done When:** Faster than naive PyTorch with correctness test  
**Test:** Numerical correctness test; speed benchmark vs PyTorch  
**Deliverable:** `.triton` kernels, benchmark showing speed-up

#### 12. vLLM Comparison
**What:** Same model, GPU, load pattern benchmarked against vLLM  
**Done When:** Report shows what fraction of vLLM throughput achieved + analysis  
**Test:** Identical benchmark script run on both engines  
**Deliverable:** Comparison document, honest gap analysis, charts

---

## Technical Architecture

### System Components

```
┌─────────────────────────────────────────────────┐
│          OpenAI-Compatible API Server           │
│            (FastAPI / Flask)                    │
└─────────────────┬───────────────────────────────┘
                  │
         ┌────────▼────────┐
         │   Scheduler     │
         │  - Continuous   │
         │    batching     │
         │  - Chunked      │
         │    prefill      │
         └────────┬────────┘
                  │
    ┌─────────────┼─────────────┐
    │             │             │
┌───▼────┐  ┌────▼─────┐  ┌───▼────┐
│ KV     │  │  Model   │  │Sampler │
│ Cache  │  │  Step    │  │        │
│- Paged │  │- PyTorch │  │- Greedy│
│- Prefix│  │- Triton  │  │- Top-p │
│  reuse │  │ kernels  │  │- Spec. │
└────────┘  └──────────┘  └────────┘
```

### Data Flow

1. **Request Arrival:** Client sends chat completion request via OpenAI API
2. **Admission Control:** Scheduler checks available KV cache blocks
3. **Prefix Matching:** Cache checks for reusable prompt prefixes
4. **Batch Formation:** Scheduler groups compatible sequences (prefill + decode)
5. **Model Forward:** PyTorch/Triton runs attention + FFN with block tables
6. **Sampling:** Greedy/top-p/speculative sampling generates next tokens
7. **Streaming:** Tokens streamed back via SSE, blocks freed when done

---

## Technology Stack (Free Tier)

| Component | Technology | Free Allowance | Notes |
|-----------|-----------|----------------|-------|
| **GPU** | Kaggle notebooks (T4/P100) | ~30 GPU hours/week | T4 lacks bf16; use fp16 |
| **Backup GPU** | Google Colab free | T4 when available | No guaranteed time |
| **Framework** | PyTorch 2.0+ | Open source | torchscript for optimization |
| **Kernels** | Triton (optional) | Open source | Check GPU compatibility |
| **API** | FastAPI | Open source | Async + streaming support |
| **Models** | Hugging Face Hub | Free (check licenses) | TinyLlama-1.1B, Pythia-1B |
| **Comparison** | vLLM | Open source | Install in same environment |
| **CI** | GitHub Actions | Free for public repos | CPU-only PyTorch |
| **Testing** | pytest, pytest-cov | Open source | Aim for >90% coverage |

### Model Recommendations
- **Development:** `TinyLlama-1.1B-Chat` (fits easily in 16GB, fast iteration)
- **Benchmarks:** `Pythia-1B` or `OPT-1.3B` (documented baselines)
- **Draft Model:** `TinyLlama-1.1B-Chat` as draft for 1.3B+ main model

---

## Strict Project Rules

### RULE 1: Correctness First, Speed Second
- **Mandate:** Greedy decoding must match Hugging Face reference 100%
- **Test:** Automated correctness suite runs on every commit
- **Why:** Wrong outputs = worthless engine; speed means nothing without correctness

### RULE 2: Measure Everything, Guess Nothing
- **Mandate:** Every performance claim backed by reproducible benchmark
- **Test:** `make benchmark` regenerates all charts from scratch
- **Why:** Interviewers will reproduce your numbers; unverifiable claims damage credibility

### RULE 3: Honest Failure Analysis
- **Mandate:** Document what doesn't work and why
- **Example:** "Reached 50% of vLLM throughput; gap due to unoptimized attention kernel"
- **Why:** Understanding gaps shows depth; hiding them shows inexperience

### RULE 4: No Personal Data in Free Tiers
- **Mandate:** Only public datasets or synthetic data
- **Reason:** Kaggle/Colab may train on user data
- **Enforcement:** Code review checks for data sources

### RULE 5: One Account Per Provider
- **Mandate:** No multi-accounting to bypass free tier limits
- **Enforcement:** Ethical responsibility; focus on efficiency instead

### RULE 6: Incremental Development
- **Mandate:** Core features first, then v1, then impressive
- **Why:** Working core + mediocre extras > perfect plan with no demo
- **Checkpoint:** Working demo by week 3; polish in week 4-5

### RULE 7: Code Quality Standards
- **Mandate:** 
  - Type hints on all functions
  - Docstrings for public APIs
  - >90% test coverage for core logic
  - Black formatting, flake8 linting
- **Why:** Code will be read by interviewers; quality = professionalism

### RULE 8: Repository Standards
- **Mandate:**
  - README starts with results table + demo GIF
  - Architecture diagram required
  - 60-second demo video linked
  - Permissive license (MIT/Apache-2.0)
- **Why:** Busy reviewers decide in 60 seconds if repo is worth exploring

### RULE 9: Benchmark Reproducibility
- **Mandate:**
  - Fixed random seeds
  - Environment specified (requirements.txt + versions)
  - Single command runs all benchmarks
  - Charts auto-generated from data
- **Why:** "Works on my machine" is not acceptable for systems work

### RULE 10: Version Control Discipline
- **Mandate:**
  - Atomic commits with clear messages
  - Each feature in separate branch
  - CI must pass before merge
  - Tag releases (v0.1-core, v0.2-v1, v1.0-complete)
- **Why:** Clean history shows professional engineering habits

---

## Development Timeline

### Week 1: Foundation
- **Day 1-2:** Model loading, naive decode, Hugging Face comparison
- **Day 3-4:** Correctness test suite, benchmark harness skeleton
- **Day 5-7:** Basic API server, end-to-end smoke test
- **Checkpoint:** Can serve requests (slowly), outputs match reference

### Week 2: Core Optimizations
- **Day 8-10:** Paged KV cache implementation + memory benchmarks
- **Day 11-13:** Continuous batching scheduler + throughput benchmarks
- **Day 14:** OpenAI client integration test, CI setup
- **Checkpoint:** Throughput exceeds naive batching, all tests green

### Week 3: Advanced Features
- **Day 15-17:** Prefix caching + TTFT benchmarks
- **Day 18-20:** Speculative decoding + acceptance rate analysis
- **Day 21:** First vLLM comparison, gap analysis
- **Checkpoint:** One advanced feature working, comparison complete

### Week 4: Polish & Documentation
- **Day 22-24:** Chunked prefill OR Triton kernel (pick one)
- **Day 25-26:** Architecture diagrams, README polish, demo video
- **Day 27-28:** Write-up document (800-1200 words)
- **Checkpoint:** Repository ready for applications

### Week 5 (Optional): Second Advanced Feature
- **Day 29-33:** Weight quantization OR second Triton kernel
- **Day 34-35:** Final benchmarks, blog post, social media posts
- **Checkpoint:** Portfolio piece complete

---

## Target Metrics (Replace with Actual Measurements)

| Metric | Target | How to Measure |
|--------|--------|---------------|
| **Correctness** | 100% token match | Compare 100+ prompts vs HF |
| **vLLM Throughput** | 50-70% | Same GPU, model, load pattern |
| **Prefix Cache TTFT** | 50%+ reduction | Shared system prompt benchmark |
| **Speculative Speed-up** | 1.3-1.8x | With/without comparison |
| **Memory Efficiency** | 2-3x vs naive | Per-sequence memory usage |
| **Continuous Batching** | 2x+ at 16 users | vs static batching |
| **Test Coverage** | >90% | pytest-cov on core modules |
| **Build Time** | <5 min | GitHub Actions CI |

**Note:** These are targets, not guarantees. Document actual results honestly.

---

## Risk Mitigation

### Risk: GPU Quota Exhaustion
**Impact:** High - blocks all benchmarks  
**Mitigation:**
- Script everything for quick re-runs
- Save checkpoints after each experiment
- Spread work across weeks (Kaggle resets weekly)
- Use Colab as backup GPU source

### Risk: Scope Creep
**Impact:** Medium - delays demo  
**Mitigation:**
- Strict priority: Core → v1 → Impressive
- Week 3 checkpoint: working demo or cut features
- MVP mindset: working simple > planned complex

### Risk: Slow Performance vs vLLM
**Impact:** Low - expected for educational implementation  
**Mitigation:**
- Honest analysis of gap (kernel efficiency, batching logic)
- Focus on understanding, not competing
- Document what optimizations are missing

### Risk: Free Tier Changes
**Impact:** Medium - could block development  
**Mitigation:**
- Check quotas at project start
- Multiple GPU sources (Kaggle + Colab)
- CPU-only development path for logic

### Risk: Model License Violations
**Impact:** High - legal/ethical  
**Mitigation:**
- Check license before using any model
- Document licenses in README
- Prefer Apache-2.0 or MIT licensed models

---

## Success Criteria

### Minimum Viable (Core Complete)
- ✅ Serves requests via OpenAI API
- ✅ Outputs match Hugging Face 100%
- ✅ Paged cache + continuous batching working
- ✅ Benchmarks show improvement over naive baseline
- ✅ CI passing with >80% coverage

### Strong (V1 Complete)
- ✅ All above + prefix caching OR speculative decoding
- ✅ vLLM comparison with honest gap analysis
- ✅ Architecture diagram + demo video
- ✅ 90%+ test coverage

### Exceptional (Impressive Complete)
- ✅ All above + custom Triton kernel OR chunked prefill
- ✅ Both prefix caching AND speculative decoding
- ✅ Blog post with surprising insights
- ✅ Social proof (GitHub stars, shares)

---

## Deliverables Checklist

### Code
- [ ] `nanoserve/` - Main package
  - [ ] `model.py` - Loading and forward pass
  - [ ] `cache.py` - Paged KV cache with prefix matching
  - [ ] `scheduler.py` - Continuous batching scheduler
  - [ ] `sampling.py` - Greedy, top-p, speculative
  - [ ] `api.py` - FastAPI server
  - [ ] `benchmark.py` - Measurement harness
- [ ] `tests/` - Test suite (>90% coverage)
- [ ] `benchmarks/` - Reproducible benchmark scripts
- [ ] `kernels/` - Triton kernels (if applicable)

### Documentation
- [ ] `README.md` - Results table, demo GIF, quick start
- [ ] `ARCHITECTURE.md` - System design, data flow
- [ ] `BENCHMARKS.md` - Detailed performance analysis
- [ ] `docs/writeup.md` - 800-1200 word reflection

### Infrastructure
- [ ] `.github/workflows/test.yml` - CI
- [ ] `requirements.txt` - Pinned dependencies
- [ ] `Makefile` - Common commands
- [ ] `LICENSE` - MIT or Apache-2.0

### Media
- [ ] Demo GIF (60 seconds)
- [ ] Architecture diagram (SVG/PNG)
- [ ] Performance charts (auto-generated)
- [ ] 2-minute demo video

---

## Interview Preparation

### Technical Questions This Prepares You For

1. **Why does paging the KV cache help?**
   - Your answer: Memory fragmentation, variable sequence lengths, efficient memory reuse

2. **What limits throughput vs latency?**
   - Your answer: Throughput = compute-bound (batch size, kernels), Latency = memory-bound (TTFT) + compute (decode)

3. **How does speculative decoding stay exact?**
   - Your answer: Draft tokens verified by main model; rejected tokens discarded, no quality loss

4. **Where does your engine lose to vLLM?**
   - Your answer: Kernel efficiency (C++ vs Python), operator fusion, years of optimization

5. **How would you debug a 10% throughput regression?**
   - Your answer: Profile GPU utilization, check memory transfer, compare batch sizes, kernel timing

### CV Line (Fill with Real Numbers)
*Built NanoServe, an LLM serving engine from scratch (paged KV cache, continuous batching, prefix caching, speculative decoding): matches Hugging Face greedy outputs exactly and reaches X% of vLLM throughput on a T4; prefix caching cut time to first token by Y%.*

---

## References & Resources

### Core Papers
- PagedAttention (vLLM): https://arxiv.org/abs/2309.06180
- Speculative Decoding: https://arxiv.org/abs/2211.17192
- Flash Attention: https://arxiv.org/abs/2205.14135

### Implementation References
- vLLM: https://github.com/vllm-project/vllm
- SGLang: https://github.com/sgl-project/sglang
- TGI (Hugging Face): https://github.com/huggingface/text-generation-inference

### Learning Resources
- Triton Tutorial: https://triton-lang.org/
- PyTorch Profiler: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
- FastAPI Streaming: https://fastapi.tiangolo.com/advanced/custom-response/

---

## Project Governance

**Owner:** [Your Name]  
**License:** MIT  
**Status:** In Development  
**Target Completion:** [Start Date] + 5 weeks  
**Maintenance:** Active through hiring cycle, then maintenance mode

### Communication Channels
- **Issues:** Technical bugs, feature requests
- **Discussions:** Architecture questions, design choices
- **Pull Requests:** Welcome for optimizations, bug fixes (not scope changes)

### Contribution Guidelines
- Correctness tests required for all changes
- Benchmark impact documented for performance changes
- No dependencies without justification
- Follow existing code style (Black, type hints)

---

**Last Updated:** December 19, 2026  
**Document Version:** 1.0  
**Project Phase:** Pre-Development
