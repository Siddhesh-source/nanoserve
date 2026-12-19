"""Correctness tests: compare NanoServe outputs with Hugging Face reference.

These tests ensure greedy decoding produces token-perfect outputs
compared to the transformers library.
"""

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nanoserve.model import load_model
from nanoserve.sampling import greedy_sample


# Use tiny model for fast CI
TEST_MODEL = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"


# Test prompts covering diverse scenarios
TEST_PROMPTS = [
    "Hello world",
    "The quick brown fox",
    "In the beginning",
    "Once upon a time",
    "To be or not to be",
    "1 + 1 =",
    "The capital of France is",
    "What is 2+2?",
    "My name is",
    "The answer to life",
    # Short prompts
    "A",
    "Hi",
    "Yes",
    # Longer prompts
    "The quick brown fox jumps over the lazy dog.",
    "In a galaxy far far away, there lived a hero.",
    # Questions
    "What is the meaning of life?",
    "How does photosynthesis work?",
    "Why is the sky blue?",
    # Code-like
    "def hello():",
    "import numpy as np",
    # Mixed case/punctuation
    "Hello, World!",
    "HELLO WORLD",
    "hello world",
    # Numbers
    "123",
    "2023",
    "3.14159",
    # Special cases
    "",  # Empty string
    " ",  # Single space
    "  ",  # Multiple spaces
    "\n",  # Newline
    # Additional diverse prompts keep the phase above the 50-prompt target.
    "Write a haiku about winter.",
    "The sum of the first ten integers is",
    "Explain recursion in one sentence:",
    "SELECT * FROM users WHERE id = 1;",
    '{"name": "NanoServe", "version":',
    "Roses are red, violets are",
    "The rain in Spain",
    "A quiet library at midnight",
    "猫と犬",
    "こんにちは世界",
    "Email: example@example.com",
    "Path: C:/Users/test/project",
    "-42 + 17 =",
    "0xFF in decimal is",
    "Temperature: -3.5 degrees",
    "user@example.org: password=",
    "Once, twice, three times",
    "A/B testing measures",
    "function add(a, b) {",
    "class Greeter:",
    "for i in range(10):",
    "HTTP/1.1 200 OK",
    "2026-12-19T00:00:00Z",
    "Use <tag> around this text",
    "Unicode: café naïve résumé",
    "A long prompt with several clauses, commas, and punctuation should still "
    "decode correctly.",
    "Summarize: machine learning models predict patterns from data.",
    "Question: can a small language model run on a laptop?",
    "The quick brown fox jumps over the lazy dog again.",
    "In three words, describe a sunset.",
]

assert len(TEST_PROMPTS) >= 50


@pytest.fixture(scope="module")
def nanoserve_model():
    """Load NanoServe model once for all tests."""
    return load_model(TEST_MODEL, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def reference_model():
    """Load reference Hugging Face model once for all tests."""
    model = AutoModelForCausalLM.from_pretrained(TEST_MODEL, torch_dtype=torch.float32)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(TEST_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


class TestGreedyCorrectness:
    """Test greedy decoding matches Hugging Face exactly."""

    @pytest.mark.parametrize("prompt", TEST_PROMPTS)
    def test_single_token_generation(self, nanoserve_model, reference_model, prompt):
        """Test single token generation matches reference."""
        ref_model, ref_tokenizer = reference_model

        # Skip empty prompts for single token test
        if not prompt.strip():
            pytest.skip("Empty prompt")

        # Encode with reference tokenizer (NanoServe uses same tokenizer)
        input_ids = ref_tokenizer.encode(prompt, return_tensors="pt")

        # NanoServe forward pass
        with torch.no_grad():
            nano_logits = nanoserve_model.forward(input_ids)
            nano_token = greedy_sample(nano_logits[0, -1, :])

        # Reference forward pass
        with torch.no_grad():
            ref_outputs = ref_model(input_ids)
            ref_logits = ref_outputs.logits
            ref_token = greedy_sample(ref_logits[0, -1, :])

        assert nano_token.item() == ref_token.item(), (
            f"Token mismatch for prompt '{prompt}': "
            f"NanoServe={nano_token.item()}, Reference={ref_token.item()}"
        )

    @pytest.mark.parametrize(
        "prompt",
        [
            "Hello world",
            "The quick brown fox",
            "Once upon a time",
            "What is 2+2?",
            "The meaning of life is",
        ],
    )
    def test_multi_token_generation(self, nanoserve_model, reference_model, prompt):
        """Test multi-token greedy generation matches reference."""
        ref_model, ref_tokenizer = reference_model
        max_new_tokens = 5

        # Encode prompt
        input_ids = ref_tokenizer.encode(prompt, return_tensors="pt")

        # NanoServe generation
        nano_ids = nanoserve_model.generate(input_ids, max_new_tokens=max_new_tokens)
        nano_tokens = nano_ids[0, input_ids.shape[1] :].tolist()

        # Reference generation
        ref_tokens = []
        ref_ids = input_ids.clone()
        for _ in range(max_new_tokens):
            with torch.no_grad():
                outputs = ref_model(ref_ids)
                next_token = greedy_sample(outputs.logits[0, -1, :])
                ref_tokens.append(next_token.item())
                ref_ids = torch.cat(
                    [ref_ids, next_token.unsqueeze(0).unsqueeze(0)], dim=1
                )

        assert nano_tokens == ref_tokens, (
            f"Token sequence mismatch for prompt '{prompt}':\n"
            f"NanoServe: {nano_tokens}\n"
            f"Reference: {ref_tokens}"
        )

    def test_logits_match(self, nanoserve_model, reference_model):
        """Test that logits match reference numerically."""
        ref_model, ref_tokenizer = reference_model
        prompt = "Hello world"

        input_ids = ref_tokenizer.encode(prompt, return_tensors="pt")

        # Get logits from both models
        with torch.no_grad():
            nano_logits = nanoserve_model.forward(input_ids)
            ref_outputs = ref_model(input_ids)
            ref_logits = ref_outputs.logits

        # Check shapes match
        assert nano_logits.shape == ref_logits.shape

        # Check logits are close (allow small numerical differences)
        assert torch.allclose(
            nano_logits, ref_logits, rtol=1e-4, atol=1e-5
        ), "Logits don't match reference within tolerance"

    def test_batch_correctness(self, nanoserve_model, reference_model):
        """Test batch processing matches reference."""
        ref_model, ref_tokenizer = reference_model
        prompts = ["Hello", "World", "Test"]

        # Encode batch (pad to same length)
        encoded = ref_tokenizer(prompts, padding=True, return_tensors="pt")
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        # NanoServe batch forward
        with torch.no_grad():
            nano_logits = nanoserve_model.forward(
                input_ids, attention_mask=attention_mask
            )
            nano_tokens = greedy_sample(nano_logits[:, -1, :])

        # Reference batch forward
        with torch.no_grad():
            ref_outputs = ref_model(input_ids, attention_mask=attention_mask)
            ref_tokens = greedy_sample(ref_outputs.logits[:, -1, :])

        assert torch.equal(
            nano_tokens, ref_tokens
        ), "Batch tokens don't match reference"


class TestCorrectnessReport:
    """Generate correctness report."""

    def test_generate_correctness_report(
        self, nanoserve_model, reference_model, tmp_path
    ):
        """Generate a correctness report comparing all test prompts."""
        ref_model, ref_tokenizer = reference_model

        results = []
        matches = 0
        total = 0

        for prompt in TEST_PROMPTS:
            if not prompt.strip():
                continue  # Skip empty prompts

            try:
                input_ids = ref_tokenizer.encode(prompt, return_tensors="pt")

                # Generate single token from both models
                with torch.no_grad():
                    nano_logits = nanoserve_model.forward(input_ids)
                    nano_token = greedy_sample(nano_logits[0, -1, :]).item()

                    ref_outputs = ref_model(input_ids)
                    ref_token = greedy_sample(ref_outputs.logits[0, -1, :]).item()

                match = nano_token == ref_token
                if match:
                    matches += 1
                total += 1

                results.append(
                    {
                        "prompt": prompt,
                        "nano_token": nano_token,
                        "ref_token": ref_token,
                        "match": match,
                    }
                )
            except Exception as e:
                results.append(
                    {
                        "prompt": prompt,
                        "error": str(e),
                    }
                )

        # Calculate accuracy
        accuracy = (matches / total * 100) if total > 0 else 0

        # Write report
        report_path = tmp_path / "correctness_report.txt"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("NanoServe Correctness Report\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Model: {TEST_MODEL}\n")
            f.write(f"Test Prompts: {len(TEST_PROMPTS)}\n")
            f.write(f"Valid Tests: {total}\n")
            f.write(f"Matches: {matches}\n")
            f.write(f"Accuracy: {accuracy:.2f}%\n\n")

            f.write("Results:\n")
            f.write("-" * 50 + "\n")
            for result in results:
                if "error" in result:
                    f.write(
                        f"Prompt: {result['prompt']!r} - ERROR: {result['error']}\n"
                    )
                else:
                    status = "✓" if result["match"] else "✗"
                    f.write(
                        f"{status} Prompt: {result['prompt']!r} - "
                        f"Nano: {result['nano_token']}, Ref: {result['ref_token']}\n"
                    )

        print(f"\nCorrectness report written to: {report_path}")
        print(f"Accuracy: {accuracy:.2f}% ({matches}/{total})")

        # Assert 100% accuracy
        assert accuracy == 100.0, f"Correctness check failed: {accuracy:.2f}% accuracy"
