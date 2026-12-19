"""Tests for paged KV cache allocation and storage."""

import pytest
import torch

from nanoserve.cache import CacheCapacityError, KVCacheConfig, PagedKVCache


@pytest.fixture
def cache() -> PagedKVCache:
    return PagedKVCache(KVCacheConfig(8, 4, 2, 2, 3, dtype=torch.float32))


def test_sequences_get_fixed_size_block_tables(cache: PagedKVCache) -> None:
    first = cache.allocate_sequence("first", num_tokens=5)
    second = cache.allocate_sequence("second", num_tokens=4)

    assert len(first) == 2
    assert len(second) == 1
    assert cache.get_block_table("first") == first
    assert cache.allocated_blocks == 3


def test_append_reuses_partial_final_block(cache: PagedKVCache) -> None:
    cache.allocate_sequence("seq", num_tokens=3)

    assert cache.append_tokens("seq", 1) == ()
    assert cache.append_tokens("seq", 1) != ()
    assert cache.get_num_tokens("seq") == 5


def test_reserved_capacity_allows_growth_without_new_allocation(
    cache: PagedKVCache,
) -> None:
    cache.allocate_sequence("seq", num_tokens=3, reserved_tokens=8)
    allocated_before = cache.allocated_blocks

    cache.append_tokens("seq", 5)

    assert cache.get_num_tokens("seq") == 8
    assert cache.allocated_blocks == allocated_before


def test_append_after_overreservation_does_not_consume_free_blocks(
    cache: PagedKVCache,
) -> None:
    """Growing within a pre-reserved allocation must never use a negative delta."""

    cache.allocate_sequence("seq", num_tokens=0, reserved_tokens=8)
    free_before = cache.free_blocks

    cache.append_tokens("seq", 1)

    assert cache.free_blocks == free_before
    assert cache.get_num_tokens("seq") == 1


def test_release_returns_blocks_for_reuse(cache: PagedKVCache) -> None:
    blocks = cache.allocate_sequence("seq", num_tokens=8)
    cache.release_sequence("seq")

    assert cache.free_blocks == 8
    assert cache.allocate_sequence("replacement", num_tokens=8) == blocks


def test_failed_growth_is_atomic(cache: PagedKVCache) -> None:
    cache.allocate_sequence("seq", num_tokens=4)
    cache.allocate_sequence("other", num_tokens=20)
    table_before = cache.get_block_table("seq")

    with pytest.raises(CacheCapacityError):
        cache.append_tokens("seq", 100)

    assert cache.get_block_table("seq") == table_before
    assert cache.get_num_tokens("seq") == 4


def test_write_and_read_cross_block_boundary(cache: PagedKVCache) -> None:
    cache.allocate_sequence("seq", num_tokens=6)
    keys = torch.arange(36, dtype=torch.float32).reshape(6, 2, 3)
    values = keys + 100

    cache.write("seq", 1, 1, keys[:4], values[:4])
    read_keys, read_values = cache.read("seq", 1)

    assert torch.equal(read_keys[1:5], keys[:4])
    assert torch.equal(read_values[1:5], values[:4])


def test_read_batch_uses_block_tables_and_reports_lengths(cache: PagedKVCache) -> None:
    cache.allocate_sequence("first", num_tokens=5)
    cache.allocate_sequence("second", num_tokens=2)
    first_keys = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    second_keys = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) + 100
    cache.write("first", 0, 0, first_keys, first_keys + 1)
    cache.write("second", 0, 0, second_keys, second_keys + 1)

    keys, values, lengths = cache.read_batch(("first", "second"), 0)

    assert lengths == (5, 2)
    assert torch.equal(keys[0, :5], first_keys)
    assert torch.equal(values[1, :2], second_keys + 1)
    assert torch.equal(keys[1, 2:], torch.zeros_like(keys[1, 2:]))


def test_gather_blocks_preserves_physical_block_layout(cache: PagedKVCache) -> None:
    """Direct attention receives blocks in table order without compacting them."""

    cache.allocate_sequence("first", num_tokens=5)
    cache.allocate_sequence("second", num_tokens=2)
    first_keys = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    second_keys = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3) + 100
    cache.write("first", 0, 0, first_keys, first_keys + 1)
    cache.write("second", 0, 0, second_keys, second_keys + 1)

    keys, values, lengths = cache.gather_blocks(("first", "second"), 0)

    assert lengths == (5, 2)
    assert torch.equal(keys[0].reshape(-1, 2, 3)[:5], first_keys)
    assert torch.equal(values[1].reshape(-1, 2, 3)[:2], second_keys + 1)


def test_cache_metrics_separate_logical_reserved_and_padding_tokens(
    cache: PagedKVCache,
) -> None:
    cache.allocate_sequence("seq", num_tokens=3, reserved_tokens=8)

    assert cache.logical_tokens == 3
    assert cache.reserved_tokens == 8
    assert cache.padding_tokens == 5


def test_invalid_write_range_is_rejected(cache: PagedKVCache) -> None:
    cache.allocate_sequence("seq", num_tokens=2)
    values = torch.zeros((3, 2, 3))

    with pytest.raises(ValueError, match="write range"):
        cache.write("seq", 0, 0, values, values)


@pytest.mark.parametrize("sequence_count", [1, 4, 16, 32])
def test_concurrent_sequence_allocation(sequence_count: int) -> None:
    cache = PagedKVCache(KVCacheConfig(64, 4, 1, 1, 2, dtype=torch.float32))

    for index in range(sequence_count):
        cache.allocate_sequence(str(index), num_tokens=4)

    assert cache.allocated_blocks == sequence_count
    assert cache.free_blocks == 64 - sequence_count
