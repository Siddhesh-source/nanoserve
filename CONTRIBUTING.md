# Contributing to NanoServe

Thank you for your interest in contributing to NanoServe! This document provides guidelines and information for contributors.

## Project Philosophy

NanoServe is an educational project designed to demonstrate deep understanding of LLM inference internals. All contributions should maintain this focus:

1. **Correctness over speed** - Implementations must be provably correct
2. **Clarity over cleverness** - Code should teach, not obscure
3. **Measured improvements** - All performance claims must be benchmarked
4. **Honest analysis** - Document what doesn't work and why

## How to Contribute

### Reporting Bugs

Before creating bug reports, please check existing issues. When creating a bug report, include:

- **Description**: Clear description of the bug
- **Reproduction steps**: Minimal code to reproduce
- **Expected behavior**: What should happen
- **Actual behavior**: What actually happens
- **Environment**: Python version, PyTorch version, GPU type
- **Logs**: Relevant error messages or stack traces

### Suggesting Enhancements

Enhancement suggestions are tracked as GitHub issues. When creating an enhancement suggestion:

- **Use a clear title** describing the enhancement
- **Provide detailed description** of the suggested enhancement
- **Explain why** this enhancement would be useful
- **Consider scope** - does it align with the educational goals?

### Pull Requests

1. **Fork** the repository
2. **Create a branch** from `main` (`git checkout -b feature/my-feature`)
3. **Make your changes** following our coding standards
4. **Add tests** for new functionality
5. **Ensure tests pass** (`pytest`)
6. **Update documentation** as needed
7. **Commit** with clear messages
8. **Push** to your fork
9. **Open a Pull Request**

## Development Setup

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/nanoserve.git
cd nanoserve

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install in development mode
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install

# Run tests
pytest
```

## Coding Standards

### Python Style

- **Black** for formatting (line length: 100)
- **flake8** for linting
- **Type hints** required for all functions
- **Docstrings** for all public APIs (Google style)

```python
def forward(
    self,
    input_ids: torch.Tensor,
    block_tables: torch.Tensor,
) -> torch.Tensor:
    """Execute forward pass with paged attention.
    
    Args:
        input_ids: Token IDs, shape (batch_size, seq_len)
        block_tables: Block indices per sequence, shape (batch_size, max_blocks)
        
    Returns:
        Logits tensor, shape (batch_size, seq_len, vocab_size)
    """
    pass
```

### Testing Requirements

- **Coverage**: >90% for core modules (`model`, `cache`, `scheduler`, `sampling`)
- **Correctness tests**: Compare outputs with reference implementations
- **Performance tests**: Measure and assert expected improvements
- **Unit tests**: Test components in isolation
- **Integration tests**: Test end-to-end flows

Example test structure:

```python
def test_paged_cache_memory_efficiency():
    """Paged cache should use less memory than naive concatenation."""
    cache_paged = PagedKVCache(block_size=16, num_blocks=100)
    cache_naive = NaiveKVCache()
    
    # Add same sequences to both
    for seq in sequences:
        cache_paged.add(seq)
        cache_naive.add(seq)
    
    memory_paged = cache_paged.memory_usage()
    memory_naive = cache_naive.memory_usage()
    
    assert memory_paged < memory_naive * 0.5, f"Expected 2x improvement, got {memory_naive/memory_paged}x"
```

### Commit Messages

Follow conventional commits:

```
feat: add prefix caching support
fix: correct block allocation in cache
docs: update architecture diagram
test: add speculative decoding tests
perf: optimize attention kernel
refactor: simplify scheduler logic
```

### Documentation

All new features require:
- **Code comments**: Explain non-obvious logic
- **Docstrings**: Public API documentation
- **README updates**: If user-facing
- **Architecture docs**: If changing system design
- **Benchmark results**: For performance features

## What to Contribute

### High Priority
- **Bug fixes** with tests
- **Performance optimizations** with benchmarks
- **Missing tests** to improve coverage
- **Documentation improvements**
- **Benchmark methodology** enhancements

### Medium Priority
- **New sampling strategies** (e.g., nucleus, typical)
- **Additional Triton kernels**
- **Memory profiling tools**
- **Example scripts**

### Not Currently Accepting
- **Scope changes** that drift from educational focus
- **Dependencies** without strong justification
- **Features without tests**
- **Unverified performance claims**

## Review Process

1. **Automated checks** must pass (CI, linting, tests)
2. **Code review** by maintainer
3. **Benchmark verification** for performance changes
4. **Documentation review**
5. **Merge** when approved

Expect feedback within 1 week for most PRs.

## Performance Contributions

If contributing performance optimizations:

1. **Benchmark before** to establish baseline
2. **Implement** the optimization
3. **Benchmark after** to measure improvement
4. **Profile** to understand why it's faster
5. **Document** the results in PR description

Include:
- Benchmark script used
- Hardware specifications
- Baseline vs optimized numbers
- Statistical significance (multiple runs)

## Questions?

- **GitHub Issues**: For bugs and features
- **GitHub Discussions**: For questions and ideas
- **Email**: [maintainer email] for private matters

## Code of Conduct

### Our Standards

- **Respectful** communication
- **Constructive** feedback
- **Collaborative** problem-solving
- **Inclusive** environment

### Unacceptable Behavior

- Harassment or discrimination
- Trolling or insulting comments
- Personal or political attacks
- Publishing others' private information

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for helping make NanoServe better! 🚀
