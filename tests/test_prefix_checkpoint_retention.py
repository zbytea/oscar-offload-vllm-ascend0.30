"""Exercise active GDN prompt ownership under v0.30 pool turnover on CPU."""

from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from reference_paths import VLLM
from oscar_ascend import plugin
from oscar_ascend.integration.prefix_checkpoint import (
    PrefixCheckpointLeases, policy_for_scheduler, split_prefix_checkpoint)
from test_runtime_native import definitions, native_specs, native_groups
from test_bounded_whole_prefill_native import native_class
from test_prefix_caching import _coordinator_with_hashing
from test_prefix_checkpoint_integration import configure_scheduler, standalone_split


def _setup(mp, pool_size, strategy, *, layout=None):
    native = native_specs.__wrapped__(mp)
    interface, ours, _ = native
    convert = ours.transform_native_specs

    def real_specs(specs):
        configured = {}
        for name, spec in specs.items():
            args = {"page_size_padded": 817152}
            if isinstance(spec, interface.MambaSpec):
                args.update(shapes=((6, 2560), (12, 128, 128)), num_speculative_blocks=3)
            configured[name] = replace(spec, **args)
        return convert(configured, metadata_bytes=4)

    mp.setattr(ours, "transform_native_specs", real_specs)
    grouped = native_groups.__wrapped__(native, mp, NS(param=True))
    if layout:
        from oscar_ascend.integration.compact_gdn import regroup
        _, _, _, utils, config, groups = grouped
        config.parallel_config.tensor_parallel_size = 4
        config.parallel_config.pipeline_parallel_size = 1
        specs = {name: g.kv_cache_spec for g in groups for name in g.layer_names}
        grouped_specs = ours.compact_gdn_specs(specs, config, mixed=layout == "mixed")
        grouped = (*grouped[:-1], utils.get_kv_cache_groups(config, grouped_specs))
        plan = utils.get_kv_cache_config_from_groups
        mp.setattr(utils, "get_kv_cache_config_from_groups", lambda *args: regroup([plan(*args)])[0])
    original = _coordinator_with_hashing(grouped, mp)
    cache = type(original)(replace(original.kv_cache_config, num_blocks=pool_size),
        max_model_len=262144, use_eagle=True, enable_caching=True,
        enable_kv_cache_events=False, dcp_world_size=1, pcp_world_size=1,
        hash_block_size=original.hash_block_size, max_in_flight_tokens=16384,
        scheduler_block_size=original.scheduler_block_size)
    cls = native_class()
    base = cls.__mro__[1]
    splitter = standalone_split(base, mp)
    scheduler = base()
    scheduler.cache_config = grouped[4].cache_config
    configure_scheduler(scheduler, cache)
    scheduler._oscar_prefix_checkpoint_policy = policy_for_scheduler(scheduler)
    if strategy == "lease":
        cache._oscar_prefix_checkpoint_leases = PrefixCheckpointLeases(
            cache, scheduler._oscar_prefix_checkpoint_policy)
        plugin._patch_prefix_checkpoint_coordinator(type(cache))
    else:
        assert strategy == "control"
    return cache, scheduler, splitter, interface, cls


def _advance(cache, request, scheduled, committed):
    before = request.num_computed_tokens
    cache.remove_skipped_blocks(request.request_id, before)
    cache.allocate_new_blocks(request.request_id, before + scheduled + 3, before + scheduled)
    cache.cache_blocks(request, before + committed)
    request.num_computed_tokens += committed


@pytest.mark.parametrize("strategy", ["control", "lease"])
def test_real_native_turnover_and_checkpoint_lease_retention(monkeypatch, strategy):
    cache, scheduler, splitter, _, _ = _setup(monkeypatch, 800, strategy)
    manager = definitions(
        VLLM + "v1/core/kv_cache_manager.py", "retention_native_repeat_lookup", set(), {},
        monkeypatch, methods=[("KVCacheManager", name) for name in
                              ("get_computed_blocks", "prefix_cache_lookup_enabled")])
    lookup = NS(enable_caching=True, enable_kv_cache_events=False, coordinator=cache,
                create_kv_cache_blocks=lambda blocks: blocks)
    lookup.prefix_cache_lookup_enabled = manager.prefix_cache_lookup_enabled.__get__(lookup)
    requests = []
    leases = getattr(cache, "_oscar_prefix_checkpoint_leases", None)
    held = leases.blocks_by_request if leases else {}
    prompt = 32768
    try:
        for index in range(20):
            request = NS(request_id=f"request-{index}", num_prompt_tokens=prompt,
                         num_tokens=prompt, num_computed_tokens=0, shared_prefix_boundary=0,
                         block_hashes=[(index * 1000 + i).to_bytes(8, "big")
                                       for i in range((prompt + 2048) // cache.hash_block_size)])
            while request.num_computed_tokens < prompt:
                cache.new_step_starts()
                proposed = min(16384, prompt - request.num_computed_tokens)
                planned = split_prefix_checkpoint(scheduler, request, proposed)
                count = splitter(scheduler, request, proposed if planned is None else planned)
                assert 0 < count <= proposed
                _advance(cache, request, count, count)
            requests.append(request)
        assert len(held) == (20 if leases else 0)
        assert all(len(blocks) == 3 for blocks in held.values())
        repeat = NS(request_id="repeat", num_tokens=prompt, skip_reading_prefix_cache=False,
                    block_hashes=requests[0].block_hashes[:prompt // cache.hash_block_size])
        assert manager.get_computed_blocks(lookup, repeat)[1] == 32256
        for _ in range(2048):
            cache.new_step_starts()
            for request in requests:
                request.num_tokens += 1
                _advance(cache, request, scheduled=4, committed=1)
        # Force the FIFO through every available block. A cache hit after
        # this point requires a genuine active owner for all three states.
        pool = cache.block_pool
        scratch = pool.get_new_blocks(pool.get_num_free_blocks())
        assert pool.get_num_free_blocks() == 0
        pool.free_blocks(scratch)
        cache.free(requests[0].request_id)
        assert len(held) == (19 if leases else 0)
        _, hit, junction = manager.get_computed_blocks(lookup, repeat)
        assert (hit, junction) == ((32256, 0) if leases else (0, 32256))
        for request in requests[1:]:
            cache.free(request.request_id)
        assert not held
        assert pool.get_num_free_blocks() == 799
        assert all(b.ref_cnt == 0 for b in pool.blocks if not b.is_null)
    finally:
        plugin.unregister()
