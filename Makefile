.PHONY: help install test benchmark lint format clean

help:
	@echo "NanoServe - LLM Inference Engine"
	@echo ""
	@echo "Available targets:"
	@echo "  install    - Install dependencies"
	@echo "  test       - Run test suite"
	@echo "  coverage   - Run tests with coverage report"
	@echo "  benchmark  - Run all benchmarks"
	@echo "  memory-benchmark - Compare paged KV memory"
	@echo "  throughput-benchmark - Compare batching throughput"
	@echo "  real-throughput-benchmark - Run real-model GPU comparison"
	@echo "  lint       - Run linters (flake8, mypy)"
	@echo "  format     - Format code with black"
	@echo "  clean      - Remove generated files"
	@echo "  serve      - Start development server"

install:
	pip install -r requirements.txt
	pre-commit install

test:
	pytest tests/ -v

coverage:
	pytest tests/ --cov=nanoserve --cov-config=.coveragerc --cov-report=html --cov-report=term --cov-fail-under=90

benchmark:
	python benchmarks/run_all.py
	@echo "Results saved to results/"

memory-benchmark:
	python benchmarks/memory.py

throughput-benchmark:
	python -m benchmarks.throughput

real-throughput-benchmark:
	python -m benchmarks.real_throughput

lint:
	flake8 nanoserve/ tests/
	mypy nanoserve/

format:
	black nanoserve/ tests/ benchmarks/ examples/

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage

serve:
	python -m nanoserve.api --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --port 8000
