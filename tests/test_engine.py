"""Integration tests for prefill/decode scheduling and KV ownership."""

import pytest
import torch
import builtins
from types import SimpleNamespace

from nanoserve.cache import KVCacheConfig, PagedKVCache
import nanoserve.engine.backend as backend_module
from nanoserve.engine.backend import _RetainedPast, _RetainedPastArena
from nanoserve.engine import (
    EngineStepResult,
    HuggingFaceBackend,
    ModelBatchItem,
    PrefillDecodeScheduler,
    RequestPhase,
    SpeculativeDecodeResult,
)
from nanoserve.model import Model


def test_engine_public_exports_are_backed_by_modular_components() -> None:
    """Keep the compatibility import path while enforcing module ownership."""

    assert HuggingFaceBackend.__module__ == "nanoserve.engine.backend"
    assert PrefillDecodeScheduler.__module__ == "nanoserve.engine.scheduler"
    assert ModelBatchItem.__module__ == "nanoserve.engine.types"


def test_backend_adapts_legacy_kv_tuples_to_transformers_cache() -> None:
    """The backend keeps the legacy cache boundary while satisfying newer HF APIs."""

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)
    key = torch.zeros((1, 1, 2, 2))
    value = torch.ones_like(key)

    adapted = backend._as_model_cache(backend.model.model, ((key, value),))

    assert hasattr(adapted, "get_seq_length")
    legacy = backend._as_legacy_past(adapted)
    assert torch.equal(legacy[0][0], key)
    assert torch.equal(legacy[0][1], value)


def test_backend_keeps_an_already_modern_cache_instance() -> None:
    """Modern Transformers caches must pass through without reconstruction."""

    class ModernCache:
        def update(self, *args):
            return args

        def get_seq_length(self):
            return 2

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)
    modern = ModernCache()

    assert backend._as_model_cache(backend.model.model, modern) is modern


def test_backend_rejects_unknown_cache_container() -> None:
    """Unsupported cache containers fail at the adapter boundary."""

    with pytest.raises(TypeError, match="supported cache container"):
        HuggingFaceBackend._as_legacy_past(object())


def test_backend_stage_profiler_records_named_stage(monkeypatch) -> None:
    """Stage profiling records timing without requiring CUDA hardware."""

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    backend = HuggingFaceBackend(FakeModelWrapper(), cache, profile_stages=True)
    monkeypatch.setattr(backend, "profile_stages", True)

    with backend._measure_stage("decode_forward"):
        pass

    assert backend.stage_metrics["decode_forward"] >= 0.0


def test_direct_triton_reports_missing_optional_dependency(monkeypatch) -> None:
    """The fused path fails before execution with an actionable dependency error."""

    original_import = builtins.__import__

    def missing_triton(name, *args, **kwargs):
        if name == "triton":
            raise ImportError("test missing triton")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing_triton)
    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="optional 'triton' dependency"):
        HuggingFaceBackend(FakeModelWrapper(), cache, use_direct_triton=True)


class FakeBackend:
    """Small backend that records batches and emits deterministic tokens."""

    def __init__(self) -> None:
        self.prefill_batches = []
        self.decode_batches = []

    def prefill(self, batch):
        self.prefill_batches.append(batch)

    def decode(self, batch):
        self.decode_batches.append(batch)
        return {item.request_id: 1 for item in batch}


class FakeSpeculativeBackend(FakeBackend):
    """Backend seam test double for transactional scheduler speculation."""

    speculative_available = True

    def __init__(self, fail_commit: bool = False) -> None:
        super().__init__()
        self.commits = []
        self.fail_commit = fail_commit

    def decode_speculative(self, batch, max_draft_tokens):
        return {
            item.request_id: SpeculativeDecodeResult(
                tokens=(7, 8), proposed_tokens=2, accepted_tokens=1, fallback_tokens=1
            )
            for item in batch
        }

    def commit_speculative(self, item, tokens):
        if self.fail_commit:
            raise RuntimeError("speculative commit failed")
        self.commits.append((item.request_id, tokens))

    def release(self, request_id):
        return None


class RetainedBudgetBackend(FakeBackend):
    """Backend double exposing a deterministic retained-KV estimate."""

    retains_model_past = True

    def __init__(self) -> None:
        super().__init__()
        self.evicted = []

    def retained_model_past_bytes_for_tokens(self, token_count):
        return token_count * 10

    def evict_model_past(self, request_id):
        self.evicted.append(request_id)


class FakeCausalLM:
    """Minimal cache-producing model for the Hugging Face adapter contract."""

    def __init__(self) -> None:
        self.batch_sizes = []
        self.past_lengths = []

    def __call__(
        self,
        input_ids,
        attention_mask,
        past_key_values,
        use_cache,
        position_ids=None,
    ):
        self.batch_sizes.append(input_ids.shape[0])
        past_length = 0 if past_key_values is None else past_key_values[0][0].shape[2]
        self.past_lengths.append(past_length)
        total_length = past_length + input_ids.shape[1]
        batch_size = input_ids.shape[0]
        key = torch.arange(total_length * 2, dtype=torch.float32).reshape(1, 1, total_length, 2)
        key = key.expand(batch_size, -1, -1, -1).contiguous()
        value = key + 100
        logits = torch.zeros((batch_size, input_ids.shape[1], 4), dtype=torch.float32)
        logits[:, :, 2] = 1
        return SimpleNamespace(logits=logits, past_key_values=((key, value),))


class FakeModelWrapper:
    """Model wrapper shape consumed by ``HuggingFaceBackend``."""

    device = "cpu"

    def __init__(self) -> None:
        self.model = FakeCausalLM()


def make_scheduler(blocks: int = 16, budget: int = 3) -> PrefillDecodeScheduler:
    cache = PagedKVCache(KVCacheConfig(blocks, 4, 1, 1, 2))
    return PrefillDecodeScheduler(cache, max_batch_size=2, prefill_budget_tokens=budget)


def test_prefill_is_chunked_before_decode() -> None:
    scheduler = make_scheduler(budget=3)
    request_id = scheduler.submit((1, 2, 3, 4, 5), 2, request_id="request")
    backend = FakeBackend()

    first = scheduler.step(backend)
    second = scheduler.step(backend)
    third = scheduler.step(backend)

    assert first.prefilled_tokens == 3
    assert second.prefilled_tokens == 2
    assert second.decoded_tokens == 1
    assert third.decoded_tokens == 1
    assert backend.prefill_batches[0][0].token_ids == (1, 2, 3)
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.COMPLETED.value


def test_fair_prefill_prevents_short_request_starvation() -> None:
    """Fair chunking lets a short prompt decode while a long prompt continues."""

    def run(policy: str) -> tuple[EngineStepResult, FakeBackend]:
        scheduler = PrefillDecodeScheduler(
            PagedKVCache(KVCacheConfig(32, 4, 1, 1, 2)),
            max_batch_size=2,
            prefill_budget_tokens=4,
            prefill_policy=policy,
            prefill_chunk_size=2,
        )
        scheduler.submit(tuple(range(8)), 2, request_id="long")
        scheduler.submit((9, 10), 1, request_id="short")
        backend = FakeBackend()
        return scheduler.step(backend), backend

    fair_result, fair_backend = run("fair")
    insertion_result, insertion_backend = run("insertion")

    assert fair_result.completed == ("short",)
    assert [item.request_id for item in fair_backend.prefill_batches[0]] == [
        "long",
        "short",
    ]
    assert insertion_result.completed == ()
    assert [item.request_id for item in insertion_backend.prefill_batches[0]] == ["long"]


def test_adaptive_prefill_isolates_short_request_before_long_prompt() -> None:
    """Adaptive chunking completes a short prompt without a mixed long batch."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(32, 4, 1, 1, 2)),
        max_batch_size=2,
        prefill_budget_tokens=4,
        prefill_policy="adaptive",
        prefill_chunk_size=2,
    )
    scheduler.submit(tuple(range(8)), 2, request_id="long")
    scheduler.submit((9, 10), 1, request_id="short")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.completed == ("short",)
    assert [item.request_id for item in backend.prefill_batches[0]] == ["short"]
    assert scheduler.get_request("long")["phase"] == RequestPhase.PREFILL.value


def test_adaptive_prefill_threshold_controls_isolation() -> None:
    """A workload threshold can keep a medium prompt on the long-prompt path."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(32, 4, 1, 1, 2)),
        max_batch_size=2,
        prefill_budget_tokens=4,
        prefill_policy="adaptive",
        prefill_chunk_size=4,
        adaptive_short_threshold=2,
    )
    scheduler.submit(tuple(range(8)), 1, request_id="long")
    scheduler.submit((9, 10, 11, 12), 1, request_id="medium")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.completed == ()
    assert [item.request_id for item in backend.prefill_batches[0]] == ["long"]
    assert scheduler.get_request("medium")["phase"] == RequestPhase.PREFILL.value


def test_slo_adaptive_waits_for_pressure_before_isolating_short_requests() -> None:
    """SLO-adaptive uses insertion under pressure, then serves waited shorts."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(64, 4, 1, 1, 2)),
        max_batch_size=3,
        prefill_budget_tokens=4,
        prefill_policy="slo_adaptive",
        prefill_chunk_size=2,
        adaptive_slo_max_concurrency=2,
        adaptive_slo_wait_steps=1,
    )
    scheduler.submit(tuple(range(8)), 1, request_id="long")
    scheduler.submit((9, 10), 1, request_id="short")
    scheduler.submit((11, 12), 1, request_id="short-2")
    backend = FakeBackend()

    first = scheduler.step(backend)
    second = scheduler.step(backend)

    assert first.completed == ()
    assert [item.request_id for item in backend.prefill_batches[0]] == ["long"]
    assert second.completed == ("short", "short-2")
    assert scheduler.metrics()["slo_isolation_steps"] == 1.0


def test_slo_adaptive_rejects_invalid_policy_controls() -> None:
    """SLO controls reject invalid wait and pressure values."""

    cache = PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2))
    with pytest.raises(ValueError, match="adaptive_slo_wait_steps"):
        PrefillDecodeScheduler(cache, 2, prefill_policy="slo_adaptive", adaptive_slo_wait_steps=-1)
    with pytest.raises(ValueError, match="adaptive_slo_max_concurrency"):
        PrefillDecodeScheduler(
            cache, 2, prefill_policy="slo_adaptive", adaptive_slo_max_concurrency=0
        )


def test_slo_adaptive_makes_progress_for_long_only_workload() -> None:
    """SLO-adaptive must not stall when no short request is present."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(64, 4, 1, 1, 2)),
        max_batch_size=1,
        prefill_budget_tokens=4,
        prefill_policy="slo_adaptive",
        prefill_chunk_size=2,
    )
    request_id = scheduler.submit(tuple(range(8)), 1, request_id="long")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.prefilled_tokens == 4
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.PREFILL.value


def test_scheduler_skips_cached_prompt_prefix() -> None:
    """A complete cached prefix is omitted from the next backend prefill batch."""

    cache = PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2))
    cache.allocate_sequence("seed", num_tokens=4)
    cache.register_prefix("seed", (1, 2, 3, 4))
    cache.release_sequence("seed")
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, prefill_budget_tokens=8)
    request_id = scheduler.submit((1, 2, 3, 4, 5), 1, request_id="request")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.prefilled_tokens == 1
    assert backend.prefill_batches[0][0].token_ids == (5,)
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.COMPLETED.value


def test_completion_releases_reserved_kv_blocks() -> None:
    scheduler = make_scheduler()
    request_id = scheduler.submit((1,), 1, request_id="request")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.completed == (request_id,)
    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.metrics()["completed_requests"] == 1


def test_speculative_decode_commits_verified_window_transactionally() -> None:
    """Only the verified window is appended and its accounting is exposed."""

    scheduler = PrefillDecodeScheduler(
        make_scheduler().cache, max_batch_size=1, speculative_tokens=2
    )
    request_id = scheduler.submit((1,), 4, request_id="request")
    backend = FakeSpeculativeBackend()

    result = scheduler.step(backend)

    assert result.decoded_tokens == 2
    assert backend.commits == [(request_id, (7, 8))]
    assert scheduler.get_request(request_id)["generated_tokens"] == (7, 8)
    assert scheduler.cache.get_num_tokens(request_id) == 3
    metrics = scheduler.metrics()
    assert metrics["speculative_proposed_tokens"] == 2
    assert metrics["speculative_accepted_tokens"] == 1
    assert metrics["speculative_rollbacks"] == 1


def test_speculative_commit_failure_releases_request_cache() -> None:
    """Commit failure must fail the request and release all allocated blocks."""

    scheduler = PrefillDecodeScheduler(
        make_scheduler().cache, max_batch_size=1, speculative_tokens=2
    )
    request_id = scheduler.submit((1,), 4, request_id="request")

    with pytest.raises(RuntimeError, match="speculative commit failed"):
        scheduler.step(FakeSpeculativeBackend(fail_commit=True))

    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.FAILED.value


def test_hugging_face_commit_writes_verified_kv_without_second_prefill() -> None:
    """Direct speculative commit writes target KV without another model pass."""

    class NoPrefillBackend(HuggingFaceBackend):
        def _prefill_group(self, batch):
            raise AssertionError("speculative commit must not re-run prefill")

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("request", num_tokens=1, reserved_tokens=3)
    cache.append_tokens("request", 2)
    item = ModelBatchItem(
        request_id="request",
        token_ids=(7, 8),
        block_table=cache.get_block_table("request"),
        sequence_length=1,
    )
    keys = torch.tensor([[[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]]])
    values = keys + 10
    backend = NoPrefillBackend(object(), cache)
    backend._pending_speculative["request"] = (item, (7, 8), ((keys, values),))

    backend.commit_speculative(item, (7, 8))

    stored_keys, stored_values = cache.read("request", 0)
    assert torch.equal(stored_keys[1:], keys[0, :, 1:, :].transpose(0, 1))
    assert torch.equal(stored_values[1:], values[0, :, 1:, :].transpose(0, 1))


def test_speculative_decode_truncates_tokens_after_eos() -> None:
    """Tokens after EOS are never committed from a speculative window."""

    scheduler = PrefillDecodeScheduler(
        make_scheduler().cache, max_batch_size=1, speculative_tokens=2
    )
    request_id = scheduler.submit((1,), 4, request_id="request", eos_token_id=7)

    result = scheduler.step(FakeSpeculativeBackend())

    assert result.decoded_tokens == 1
    assert result.completed == (request_id,)
    assert scheduler.get_request(request_id)["generated_tokens"] == (7,)
    assert scheduler.metrics()["logical_kv_tokens"] == 0.0


def test_speculation_falls_back_when_backend_does_not_advertise_capability() -> None:
    """Existing backends keep the normal one-token lifecycle unchanged."""

    scheduler = PrefillDecodeScheduler(
        make_scheduler().cache, max_batch_size=1, speculative_tokens=2
    )
    request_id = scheduler.submit((1,), 1, request_id="request")

    result = scheduler.step(FakeBackend())

    assert result.completed == (request_id,)
    assert scheduler.metrics()["speculative_proposed_tokens"] == 0


def test_prefill_materializes_only_work_completed_by_the_backend() -> None:
    scheduler = make_scheduler(budget=2)
    request_id = scheduler.submit((1, 2, 3, 4), 2, request_id="request")
    backend = FakeBackend()

    first = scheduler.step(backend)

    assert first.prefilled_tokens == 2
    assert scheduler.cache.get_num_tokens(request_id) == 2
    assert scheduler.cache.logical_tokens == 2


def test_capacity_blocks_admission_without_corrupting_waiting_queue() -> None:
    scheduler = make_scheduler(blocks=1)
    first = scheduler.submit((1, 2), 2, request_id="first")
    second = scheduler.submit((3, 4), 2, request_id="second")
    backend = FakeBackend()

    result = scheduler.step(backend)

    assert result.admitted == (first,)
    assert scheduler.get_request(second)["phase"] == RequestPhase.WAITING.value


def test_scheduler_propagates_namespace_to_prefix_cache() -> None:
    """Scheduler admission and prefix registration retain the request namespace."""

    scheduler = make_scheduler()
    request_id = scheduler.submit((1, 2, 3, 4), 1, request_id="tenant-a", namespace="tenant-a")
    scheduler.step(FakeBackend())
    scheduler.step(FakeBackend())

    assert scheduler.get_request(request_id)["namespace"] == "tenant-a"
    assert scheduler.cache.match_prefix((1, 2, 3, 4), namespace="tenant-a") == 4
    assert scheduler.cache.match_prefix((1, 2, 3, 4), namespace="tenant-b") == 0


def test_retained_model_past_budget_blocks_and_releases_fifo_admission() -> None:
    """Model-side reservations constrain admission and release on completion."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2)),
        max_batch_size=2,
        prefill_budget_tokens=8,
        max_retained_model_past_bytes=50,
    )
    first = scheduler.submit((1, 2), 2, request_id="first")
    second = scheduler.submit((3, 4), 2, request_id="second")
    backend = RetainedBudgetBackend()

    result = scheduler.step(backend)

    assert result.admitted == (first,)
    assert scheduler.waiting_count == 1
    assert scheduler.metrics()["reserved_retained_model_past_bytes"] == 40

    scheduler.step(backend)
    next_result = scheduler.step(backend)

    assert next_result.admitted == (second,)
    assert scheduler.metrics()["reserved_retained_model_past_bytes"] == 40


def test_retained_model_past_budget_releases_on_cancel() -> None:
    """Cancellation must release the model-side reservation as well as blocks."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2)),
        max_batch_size=1,
        max_retained_model_past_bytes=50,
    )
    request_id = scheduler.submit((1, 2), 2, request_id="cancel")
    scheduler.step(RetainedBudgetBackend())

    scheduler.cancel(request_id)

    assert scheduler.metrics()["reserved_retained_model_past_bytes"] == 0
    assert scheduler.cache.allocated_blocks == 0


def test_retained_model_past_budget_releases_on_backend_failure() -> None:
    """A failed model step must not strand a retained-past reservation."""

    class FailingRetainedBackend(RetainedBudgetBackend):
        def decode(self, batch):
            raise RuntimeError("retained backend failure")

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2)),
        max_batch_size=1,
        max_retained_model_past_bytes=50,
    )
    request_id = scheduler.submit((1, 2), 2, request_id="failure")

    with pytest.raises(RuntimeError, match="retained backend failure"):
        scheduler.step(FailingRetainedBackend())

    assert scheduler.get_request(request_id)["phase"] == RequestPhase.FAILED.value
    assert scheduler.metrics()["reserved_retained_model_past_bytes"] == 0
    assert scheduler.cache.allocated_blocks == 0


def test_retained_budget_requires_estimator_for_retaining_backend() -> None:
    """A retaining backend without an estimate cannot silently bypass the budget."""

    class MissingEstimateBackend(FakeBackend):
        retains_model_past = True

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2)),
        max_batch_size=1,
        max_retained_model_past_bytes=50,
    )
    scheduler.submit((1,), 1, request_id="missing-estimate")

    with pytest.raises(TypeError, match="must estimate retained model past"):
        scheduler.step(MissingEstimateBackend())

    assert scheduler.waiting_count == 1
    assert scheduler.cache.allocated_blocks == 0


def test_incremental_retained_budget_evicts_idle_mirrors_without_deadlock() -> None:
    """Incremental policy time-slices mirrors while preserving request progress."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2)),
        max_batch_size=2,
        prefill_budget_tokens=8,
        max_retained_model_past_bytes=60,
        retained_model_past_reservation_policy="incremental",
    )
    first = scheduler.submit((1, 2), 4, request_id="first")
    second = scheduler.submit((3, 4), 4, request_id="second")
    backend = RetainedBudgetBackend()

    for _ in range(8):
        scheduler.step(backend)
        if scheduler.running_count == 0 and scheduler.waiting_count == 0:
            break

    assert scheduler.get_request(first)["phase"] == RequestPhase.COMPLETED.value
    assert scheduler.get_request(second)["phase"] == RequestPhase.COMPLETED.value
    assert backend.evicted
    assert scheduler.metrics()["reserved_retained_model_past_bytes"] == 0
    assert scheduler.cache.allocated_blocks == 0


def test_incremental_retained_budget_rejects_request_larger_than_budget() -> None:
    """Incremental mode must not admit a request that can never finish safely."""

    scheduler = PrefillDecodeScheduler(
        PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2)),
        max_batch_size=1,
        max_retained_model_past_bytes=30,
        retained_model_past_reservation_policy="incremental",
    )
    request_id = scheduler.submit((1, 2), 2, request_id="too-large")

    scheduler.step(RetainedBudgetBackend())

    assert scheduler.get_request(request_id)["phase"] == RequestPhase.WAITING.value
    assert scheduler.cache.allocated_blocks == 0


def test_cancel_releases_running_request_cache() -> None:
    scheduler = make_scheduler()
    request_id = scheduler.submit((1, 2), 2, request_id="request")
    scheduler.step(FakeBackend())

    scheduler.cancel(request_id)

    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.get_request(request_id)["phase"] == RequestPhase.CANCELLED.value


def test_decode_failure_releases_all_affected_requests() -> None:
    scheduler = make_scheduler()
    first = scheduler.submit((1,), 2, request_id="first")
    second = scheduler.submit((2,), 2, request_id="second")
    scheduler.step(FakeBackend())

    class FailingBackend(FakeBackend):
        def decode(self, batch):
            raise RuntimeError("backend failure")

    with pytest.raises(RuntimeError, match="backend failure"):
        scheduler.step(FailingBackend())

    assert scheduler.cache.allocated_blocks == 0
    assert scheduler.get_request(first)["phase"] == RequestPhase.FAILED.value
    assert scheduler.get_request(second)["phase"] == RequestPhase.FAILED.value


def test_backend_speculative_decode_rejects_missing_context_before_model_call() -> None:
    """Speculative verification must not create pending state without full context."""

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2))
    backend = HuggingFaceBackend(FakeModelWrapper(), cache, draft_model=FakeModelWrapper())
    item = ModelBatchItem(
        "request", (1,), (), sequence_length=1, remaining_tokens=1, context_tokens=()
    )

    with pytest.raises(ValueError, match="full context_tokens"):
        backend.decode_speculative((item,), max_draft_tokens=2)

    assert backend._pending_speculative == {}


def test_prefill_cache_write_failure_marks_request_failed_and_releases_blocks() -> None:
    """A cache write exception must not strand a prefill allocation."""

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2))
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, prefill_budget_tokens=4)
    request_id = scheduler.submit((1, 2), 1, request_id="write-failure")
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)

    def fail_write(*_args, **_kwargs):
        raise RuntimeError("cache write failed")

    cache.write = fail_write
    with pytest.raises(RuntimeError, match="cache write failed"):
        scheduler.step(backend)

    assert scheduler.get_request(request_id)["phase"] == RequestPhase.FAILED.value
    assert cache.allocated_blocks == 0


def test_hugging_face_backend_writes_kv_and_releases_past() -> None:
    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, prefill_budget_tokens=8)
    request_id = scheduler.submit((1, 2), 1, request_id="request")
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)

    result = scheduler.step(backend)

    assert result.completed == (request_id,)
    assert cache.allocated_blocks == 0
    assert not hasattr(backend, "_past_key_values")


def test_backend_reuses_model_past_and_releases_the_duplicate_state(
    monkeypatch,
) -> None:
    """The opt-in mirror avoids cache reads after prefill and is lifecycle-scoped."""

    cache = PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("request", reserved_tokens=4)
    cache.append_tokens("request", 2)
    backend = HuggingFaceBackend(FakeModelWrapper(), cache, reuse_model_past=True)
    item = ModelBatchItem("request", (1, 2), cache.get_block_table("request"), 0)

    backend.prefill((item,))
    cache.append_tokens("request", 1)

    def fail_read(*_args, **_kwargs):
        raise AssertionError("retained model past should avoid paged-cache reconstruction")

    monkeypatch.setattr(cache, "read", fail_read)
    monkeypatch.setattr(cache, "read_batch", fail_read)
    decoded = backend.decode(
        (ModelBatchItem("request", (2,), cache.get_block_table("request"), 2),)
    )

    assert decoded["request"] == 2
    assert backend._model_past["request"][0][0].shape[2] == 2
    backend.release("request")
    assert "request" not in backend._model_past


def test_backend_append_model_past_updates_preallocated_state(monkeypatch) -> None:
    """Append-only retained KV grows by one token without full-past replacement."""

    cache = PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("request", reserved_tokens=4)
    cache.append_tokens("request", 2)
    backend = HuggingFaceBackend(
        FakeModelWrapper(),
        cache,
        reuse_model_past=True,
        append_model_past=True,
    )
    backend.prefill(
        (
            ModelBatchItem(
                "request", (1, 2), cache.get_block_table("request"), 0, remaining_tokens=2
            ),
        )
    )
    retained = backend._model_past["request"]
    assert retained[0][0].shape[2] == 2
    assert backend.preallocates_retained_model_past is True

    cache.append_tokens("request", 1)
    backend.decode((ModelBatchItem("request", (2,), cache.get_block_table("request"), 2),))

    assert retained[0][0].shape[2] == 3
    assert backend.retained_model_past_bytes > 3 * 1 * 1 * 2 * 2 * 4
    backend.release("request")
    assert backend.retained_model_past_requests == 0


def test_backend_append_model_past_batches_shared_arena_updates() -> None:
    """Multiple retained requests append through one shared token arena."""

    cache = PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2, dtype=torch.float32))
    for request_id in ("first", "second"):
        cache.allocate_sequence(request_id, reserved_tokens=4)
        cache.append_tokens(request_id, 1)
    backend = HuggingFaceBackend(
        FakeModelWrapper(),
        cache,
        reuse_model_past=True,
        append_model_past=True,
        retained_arena_min_batch_size=2,
    )
    batch = tuple(
        ModelBatchItem(request_id, (1,), cache.get_block_table(request_id), 0, remaining_tokens=2)
        for request_id in ("first", "second")
    )

    backend.prefill(batch)
    assert backend._retained_past_arena is None

    cache.append_tokens("first", 1)
    cache.append_tokens("second", 1)
    backend.decode(
        tuple(
            ModelBatchItem(request_id, (2,), cache.get_block_table(request_id), 1)
            for request_id in ("first", "second")
        )
    )

    assert backend._retained_past_arena is not None
    assert backend._retained_past_arena._used_end == 6
    assert backend._model_past["first"][0][0].shape[2] == 2
    assert backend._model_past["second"][0][0].shape[2] == 2
    assert backend._model_past["first"][0][0][0, 0, 1, 0].item() == 2
    backend.release("first")
    backend.release("second")
    assert backend.retained_model_past_requests == 0


def test_retained_kv_arena_handles_growth_reuse_and_validation() -> None:
    """The arena preserves data while growing and safely reuses released spans."""

    past = ((torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)),)
    with pytest.raises(ValueError, match="capacity must be positive"):
        _RetainedPastArena(past, 0)
    with pytest.raises(ValueError, match="smaller than"):
        _RetainedPast(past, 1)

    legacy = _RetainedPast(past, 3)
    assert legacy[0][0].shape[2] == 2
    assert legacy.allocated_bytes > 0
    with pytest.raises(ValueError, match="not contiguous"):
        legacy.append(((torch.zeros(1, 1, 1, 2), torch.ones(1, 1, 1, 2)),), 0)

    arena = _RetainedPastArena(past, 2)
    first = arena.reserve(past, 3)
    second = arena.reserve(past, 3)
    assert first.view()[0][0].shape[2] == 2
    assert arena.allocated_bytes > 0
    arena.append_batch([])
    update = (
        (
            torch.full((1, 1, 1, 2), 7.0),
            torch.full((1, 1, 1, 2), 9.0),
        ),
    )
    arena.append_batch([(first, update, 2)])
    assert first.view()[0][0][0, 0, 2, 0].item() == 7
    with pytest.raises(ValueError, match="not contiguous"):
        arena.append_batch([(first, update, 2)])
    arena.release(first)
    arena.release(second)
    reused = arena.reserve(past, 2)
    assert reused.offset == 0


def test_backend_reports_retained_model_past_bytes_and_request_count() -> None:
    """Capacity instrumentation reflects retained tensors and release cleanup."""

    cache = PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("request", reserved_tokens=4)
    cache.append_tokens("request", 2)
    backend = HuggingFaceBackend(FakeModelWrapper(), cache, reuse_model_past=True)
    backend.prefill((ModelBatchItem("request", (1, 2), cache.get_block_table("request"), 0),))

    assert backend.retained_model_past_requests == 1
    assert backend.retained_model_past_bytes == 2 * 1 * 2 * 2 * 4
    assert backend.retains_model_past is True
    assert backend.retained_model_past_bytes_for_tokens(3) == 3 * 1 * 1 * 2 * 2 * 4
    backend.release("request")
    assert backend.retained_model_past_requests == 0
    assert backend.retained_model_past_bytes == 0


def test_backend_evicts_retained_model_past_without_releasing_request() -> None:
    """Live mirror eviction preserves backend ownership for later reconstruction."""

    cache = PagedKVCache(KVCacheConfig(8, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("request", reserved_tokens=4)
    cache.append_tokens("request", 2)
    backend = HuggingFaceBackend(FakeModelWrapper(), cache, reuse_model_past=True)
    backend.prefill((ModelBatchItem("request", (1, 2), (), 0),))

    backend.evict_model_past("request")

    assert backend.retained_model_past_requests == 0
    assert backend.retained_model_past_evictions == 1
    assert cache.get_block_table("request")


def test_hugging_face_scheduler_commits_speculative_tokens() -> None:
    """Real prefill, verification, paged-KV commit, and completion stay aligned."""

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"
    hf_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    wrapped = Model(hf_model, tokenizer, hf_model.config, "cpu")
    prompt = tokenizer.encode("Hello world", return_tensors="pt")
    expected = wrapped.generate(prompt, max_new_tokens=3)[0, prompt.shape[1] :].tolist()
    cache = PagedKVCache(
        KVCacheConfig(
            32,
            4,
            hf_model.config.num_hidden_layers,
            hf_model.config.num_attention_heads,
            hf_model.config.hidden_size // hf_model.config.num_attention_heads,
            dtype=torch.float32,
        )
    )
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=1, speculative_tokens=2)
    request_id = scheduler.submit(tuple(prompt[0].tolist()), 3, request_id="request")
    backend = HuggingFaceBackend(wrapped, cache, draft_model=wrapped)

    result = scheduler.step(backend)

    assert result.completed == (request_id,)
    assert scheduler.get_request(request_id)["generated_tokens"] == tuple(expected)
    assert scheduler.metrics()["speculative_accepted_tokens"] >= 1


def test_event_records_capture_request_level_latency_fields() -> None:
    scheduler = make_scheduler()
    request_id = scheduler.submit((1,), 2, request_id="request")
    backend = FakeBackend()

    scheduler.step(backend)
    scheduler.step(backend)
    scheduler.step(backend)

    event = scheduler.event_records()[0]
    metrics = scheduler.metrics()
    assert event["request_id"] == request_id
    assert event["status"] == RequestPhase.COMPLETED.value
    assert event["generated_tokens"] == 2
    assert event["queue_ms"] is not None
    assert event["ttft_ms"] is not None
    assert len(event["inter_token_ms"]) == 1
    assert metrics["p95_inter_token_ms"] >= 0


def test_hugging_face_backend_decodes_multiple_requests_in_one_forward() -> None:
    cache = PagedKVCache(KVCacheConfig(16, 4, 1, 1, 2, dtype=torch.float32))
    scheduler = PrefillDecodeScheduler(cache, max_batch_size=2, prefill_budget_tokens=8)
    first = scheduler.submit((1,), 2, request_id="first")
    second = scheduler.submit((2,), 2, request_id="second")
    backend = HuggingFaceBackend(FakeModelWrapper(), cache)

    scheduler.step(backend)
    scheduler.step(backend)

    assert first in scheduler._terminal
    assert second in scheduler._terminal
    assert backend.model.model.batch_sizes[:2] == [2, 2]
    assert backend.model.model.past_lengths[:2] == [0, 0]
    assert not hasattr(backend, "_past_key_values")


def test_gpt_neox_decode_reads_paged_blocks_without_compacting() -> None:
    """The GPT-NeoX path should decode from block storage directly."""

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nanoserve.sampling import greedy_sample

    model_name = "hf-internal-testing/tiny-random-GPTNeoXForCausalLM"
    hf_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    prompt = tokenizer.encode("Paged attention", return_tensors="pt")
    wrapped = Model(hf_model, tokenizer, hf_model.config, "cpu")
    cache = PagedKVCache(
        KVCacheConfig(
            32,
            2,
            hf_model.config.num_hidden_layers,
            hf_model.config.num_attention_heads,
            hf_model.config.hidden_size // hf_model.config.num_attention_heads,
            dtype=torch.float32,
        )
    )
    backend = HuggingFaceBackend(wrapped, cache)
    cache.allocate_sequence("request", reserved_tokens=prompt.shape[1] + 1)
    cache.append_tokens("request", prompt.shape[1])
    backend.prefill(
        (
            ModelBatchItem(
                "request",
                tuple(prompt[0].tolist()),
                cache.get_block_table("request"),
                0,
            ),
        )
    )
    cache.append_tokens("request", 1)

    def fail_if_compacted(*_args, **_kwargs):
        raise AssertionError("decode attempted compact KV reconstruction")

    cache.read_batch = fail_if_compacted
    result = backend.decode(
        (
            ModelBatchItem(
                "request",
                (int(prompt[0, -1]),),
                cache.get_block_table("request"),
                prompt.shape[1],
            ),
        )
    )
    expected = greedy_sample(hf_model(prompt).logits[:, -1, :]).item()
    assert result["request"] == expected


def test_gpt_neox_rotary_embedding_resolution_is_version_tolerant() -> None:
    """Rotary ownership changes must not force a compact fallback or crash decode."""

    sentinel = object()

    class LazyAttention:
        def _init_rope(self):
            self.rotary_emb = sentinel

    class Transformer:
        rotary_emb = None

    assert HuggingFaceBackend._resolve_rotary_embedding(LazyAttention(), Transformer()) is sentinel


def test_llama_direct_decode_uses_paged_attention_and_writes_kv(monkeypatch) -> None:
    """The Llama direct path must execute its real layer boundary and persist new KV."""

    class FakeRotary:
        def __call__(self, value, position_ids):
            return torch.zeros_like(value), torch.zeros_like(value)

    class FakeAttention(torch.nn.Module):
        num_heads = 2
        num_key_value_heads = 1
        head_dim = 2

        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(4, 4, bias=False)
            self.k_proj = torch.nn.Linear(4, 2, bias=False)
            self.v_proj = torch.nn.Linear(4, 2, bias=False)
            self.o_proj = torch.nn.Linear(4, 4, bias=False)
            self.rotary_emb = FakeRotary()

    class FakeLayer(torch.nn.Module):
        use_parallel_residual = False

        def __init__(self):
            super().__init__()
            self.self_attn = FakeAttention()
            self.input_layernorm = torch.nn.Identity()
            self.post_attention_layernorm = torch.nn.Identity()
            self.mlp = torch.nn.Identity()

    transformer = SimpleNamespace(
        embed_tokens=torch.nn.Embedding(8, 4),
        layers=torch.nn.ModuleList([FakeLayer()]),
        norm=torch.nn.Identity(),
    )
    hf_model = SimpleNamespace(
        model=transformer,
        lm_head=torch.nn.Linear(4, 8, bias=False),
    )
    wrapper = SimpleNamespace(model=hf_model, device="cpu")
    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    cache.allocate_sequence("llama", reserved_tokens=1)
    cache.append_tokens("llama", 1)
    backend = HuggingFaceBackend(wrapper, cache, use_direct_llama=True)
    captured = {}

    def fake_paged_attention(query, key_blocks, value_blocks, lengths, block_size, **kwargs):
        captured["block_size"] = block_size
        captured["lengths"] = lengths
        return torch.zeros_like(query)

    monkeypatch.setattr(backend_module, "paged_decode_attention", fake_paged_attention)
    monkeypatch.setattr(
        backend_module,
        "apply_llama_rotary_pos_emb",
        lambda query, key, cos, sin: (query, key),
    )

    result = backend.decode((ModelBatchItem("llama", (1,), cache.get_block_table("llama"), 1),))

    assert result["llama"] in range(8)
    assert captured == {"block_size": 4, "lengths": (0,)}
    assert cache.read("llama", 0, 1)[0].shape == (1, 1, 2)
