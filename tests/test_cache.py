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


def test_read_batch_equal_lengths_preserves_contiguous_rows(cache: PagedKVCache) -> None:
    """The equal-length fast path returns the same logical rows as scalar reads."""

    cache.allocate_sequence("first", num_tokens=5)
    cache.allocate_sequence("second", num_tokens=5)
    first_keys = torch.arange(30, dtype=torch.float32).reshape(5, 2, 3)
    second_keys = first_keys + 100
    cache.write("first", 0, 0, first_keys, first_keys + 1)
    cache.write("second", 0, 0, second_keys, second_keys + 1)

    keys, values, lengths = cache.read_batch(("first", "second"), 0)

    assert lengths == (5, 5)
    assert torch.equal(keys[0], first_keys)
    assert torch.equal(keys[1], second_keys)
    assert torch.equal(values[0], first_keys + 1)
    assert torch.equal(values[1], second_keys + 1)


def test_write_batch_matches_scalar_writes(cache: PagedKVCache) -> None:
    """Batched writes preserve logical values across block boundaries."""

    cache.allocate_sequence("first", num_tokens=6)
    cache.allocate_sequence("second", num_tokens=6)
    keys = torch.arange(36, dtype=torch.float32).reshape(2, 3, 2, 3)
    values = keys + 100

    cache.write_batch(("first", "second"), 0, (1, 2), keys, values)

    first_keys, first_values = cache.read("first", 0)
    second_keys, second_values = cache.read("second", 0)
    assert torch.equal(first_keys[1:4], keys[0])
    assert torch.equal(first_values[1:4], values[0])
    assert torch.equal(second_keys[2:5], keys[1])
    assert torch.equal(second_values[2:5], values[1])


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


def test_prefix_cache_reuses_longest_complete_block_prefix(cache: PagedKVCache) -> None:
    """Only complete blocks are shared, and the longest matching entry wins."""

    prefix = (1, 2, 3, 4, 5, 6, 7, 8)
    cache.allocate_sequence("seed", num_tokens=len(prefix))
    assert cache.register_prefix("seed", prefix) == 8
    cache.register_prefix("seed", prefix[:4])
    cache.release_sequence("seed")

    assert cache.match_prefix(prefix + (9,)) == 8
    assert cache.match_prefix(prefix[:6] + (9,)) == 4
    assert cache.match_prefix((99, 2, 3, 4)) == 0
    assert cache.prefix_entries == 2
    assert cache.prefix_hits == 2
    assert cache.prefix_misses == 1
    assert cache.prefix_hit_tokens == 12


def test_prefix_cache_isolated_by_namespace(cache: PagedKVCache) -> None:
    """Identical token prefixes do not cross namespace boundaries."""

    prefix = (1, 2, 3, 4)
    cache.allocate_sequence("tenant-a-seed", num_tokens=4, namespace="tenant-a")
    cache.register_prefix("tenant-a-seed", prefix, namespace="tenant-a")
    cache.release_sequence("tenant-a-seed")

    assert cache.match_prefix(prefix, namespace="tenant-a") == 4
    assert cache.match_prefix(prefix, namespace="tenant-b") == 0
    assert cache.match_prefix(prefix) == 0


def test_prefix_cache_rejects_empty_namespace(cache: PagedKVCache) -> None:
    """Namespace validation prevents accidental fallback to shared state."""

    with pytest.raises(ValueError, match="namespace"):
        cache.match_prefix((1, 2, 3, 4), namespace="")
    with pytest.raises(ValueError, match="namespace"):
        cache.allocate_sequence("request", reserved_tokens=4, namespace=" ")


def test_prefix_registration_cannot_move_sequence_between_namespaces(cache: PagedKVCache) -> None:
    """A live sequence cannot publish its blocks under another namespace."""

    cache.allocate_sequence("request", num_tokens=4, namespace="tenant-a")

    with pytest.raises(ValueError, match="does not match"):
        cache.register_prefix("request", (1, 2, 3, 4), namespace="tenant-b")


def test_prefix_cache_evicts_lru_entries_under_capacity_pressure() -> None:
    """Reusable entries may be dropped, but live sequence ownership remains explicit."""

    cache = PagedKVCache(KVCacheConfig(2, 4, 1, 1, 2, dtype=torch.float32))
    for sequence_id, prefix in (("a", (1, 2, 3, 4)), ("b", (5, 6, 7, 8))):
        cache.allocate_sequence(sequence_id, num_tokens=4)
        cache.register_prefix(sequence_id, prefix)
        cache.release_sequence(sequence_id)

    assert cache.prefix_entries == 2
    cache.allocate_sequence("live", reserved_tokens=8)

    assert cache.prefix_entries == 0
    assert cache.prefix_evictions == 2
    cache.release_sequence("live")
    assert cache.free_blocks == cache.config.num_blocks


def test_prefix_cache_eviction_does_not_invalidate_shared_live_sequence() -> None:
    """Evicting the index cannot free a block still owned by an active request."""

    cache = PagedKVCache(KVCacheConfig(2, 4, 1, 1, 2, dtype=torch.float32))
    prefix = (1, 2, 3, 4)
    cache.allocate_sequence("seed", num_tokens=4)
    cache.register_prefix("seed", prefix)
    cache.release_sequence("seed")
    cache.allocate_sequence("live", num_tokens=4, reserved_tokens=4, prefix_tokens=prefix)
    cache.allocate_sequence("pressure", reserved_tokens=4)

    cache.clear_prefix_cache()
    assert cache.get_num_tokens("live") == 4
    assert cache.get_block_table("live")
    cache.release_sequence("live")
    cache.release_sequence("pressure")
    assert cache.free_blocks == cache.config.num_blocks


def test_prefix_cache_eviction_preserves_frequently_hit_prefix() -> None:
    """Eviction prefers low-reuse entries over a frequently hit prefix."""

    cache = PagedKVCache(KVCacheConfig(4, 4, 1, 1, 2, dtype=torch.float32))
    hot = (1, 2, 3, 4)
    cold = (5, 6, 7, 8, 9, 10, 11, 12)
    cache.allocate_sequence("hot", num_tokens=4)
    cache.register_prefix("hot", hot)
    cache.release_sequence("hot")
    cache.allocate_sequence("cold", num_tokens=8)
    cache.register_prefix("cold", cold)
    cache.release_sequence("cold")
    for _ in range(3):
        assert cache.match_prefix(hot) == 4

    cache.allocate_sequence("pressure", reserved_tokens=12)

    assert cache.match_prefix(hot) == 4
    cache.release_sequence("pressure")


def test_prefix_cache_copy_on_write_isolates_shared_sequences(
    cache: PagedKVCache,
) -> None:
    """Mutating one shared sequence must not change another sequence's prefix."""

    prefix = (1, 2, 3, 4)
    cache.allocate_sequence("seed", num_tokens=4)
    keys = torch.zeros((1, 2, 3), dtype=torch.float32)
    values = keys + 10
    for position in range(4):
        cache.write("seed", 0, position, keys, values)
    cache.register_prefix("seed", prefix)
    cache.release_sequence("seed")
    cache.allocate_sequence("first", num_tokens=4, reserved_tokens=4, prefix_tokens=prefix)
    cache.allocate_sequence("second", num_tokens=4, reserved_tokens=4, prefix_tokens=prefix)

    keys = torch.ones((1, 2, 3), dtype=torch.float32)
    values = keys + 10
    cache.write("first", 0, 0, keys, values)

    second_keys, second_values = cache.read("second", 0, 1)
    assert torch.equal(second_keys, torch.zeros_like(second_keys))
    assert torch.equal(second_values, torch.full_like(second_values, 10))
    assert cache.get_block_table("first") != cache.get_block_table("second")


def test_clearing_prefix_index_does_not_break_live_sequence(
    cache: PagedKVCache,
) -> None:
    """Prefix ownership can be dropped while a live request still references blocks."""

    prefix = (1, 2, 3, 4)
    cache.allocate_sequence("seed", num_tokens=4)
    cache.register_prefix("seed", prefix)
    cache.release_sequence("seed")
    cache.allocate_sequence("request", num_tokens=4, reserved_tokens=4, prefix_tokens=prefix)

    cache.clear_prefix_cache()

    assert cache.prefix_entries == 0
    assert cache.get_num_tokens("request") == 4
    cache.release_sequence("request")
    assert cache.free_blocks == cache.config.num_blocks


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
