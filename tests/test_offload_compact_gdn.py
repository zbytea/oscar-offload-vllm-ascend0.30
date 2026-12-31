"""CPU packed_v2 transfers across compact and mixed v0.30 pools.

Exercise registered scatter/gather bytes with the SDK-shaped PointerStore.  The
two pools deliberately have different capacities and different physical IDs.
"""
from dataclasses import dataclass, replace
import math
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import allocate_release_cache, reshape_release_states
from oscar_ascend.integration.compact_gdn import regroup
from oscar_ascend.offload.config import ALIGNMENT, transfer_config
from oscar_ascend.offload.identity import rotation_artifact_identity
from oscar_ascend.offload.layout import export_layer_cache, registration_regions
from oscar_ascend.offload.plans import PayloadPlan, expected_keys, packed_gdn_key, prefix_plan
from oscar_ascend.offload.state import copy_canonical_mamba
from oscar_ascend.offload.transport import StrictMemcacheTransport
from oscar_ascend.runtime import AscendRuntimeProvider, canonical_rotation_name
from reference_paths import ASCEND, VLLM
from test_offload_identity import namespace_case
from test_offload_native_bridge import PointerStore, bridge_module
from test_compact_gdn import _target
from test_runtime_native import definitions, native_groups, native_specs
from tools.serving_variants import variant_config


def _full(i):
    return f"model.layers.{4 * i + 3}.self_attn.attn" if i < 16 else "mtp.layers.0.self_attn.attn"


def _worker(native_groups, bridge, case, mp, store, *, count, compact=True, mixed=False):
    api, ours, _, utils, _, _ = native_groups
    cfg, original = _target(native_groups)
    config, _, _, fingerprint = case
    original = {(_full(int(k.split(".")[1])) if k.startswith("full.") else k): spec
                for k, spec in original.items()}
    # Test the production physical strides without invoking the NPU kernels.
    if mixed:
        config = dict(config, mixed_length_threshold=16384)
    provider = AscendRuntimeProvider(variant_config(dict(
        config, enable_prefix_caching=True, kv_offload={"enabled": True}), "candidate"))
    provider._offload_rotation_identity = rotation_artifact_identity({"model_fingerprint": fingerprint})
    cfg.kv_transfer_config = NS(**transfer_config(provider.config))
    cfg.num_speculative_tokens = 3
    cfg.scheduler_config.max_num_batched_tokens = 16384
    cfg.compilation_config = NS(cudagraph_capture_sizes=[])
    if compact:
        specs = provider.transform_kv_cache_specs(NS(vllm_config=cfg, parallel_config=cfg.parallel_config), original)
    else:
        specs = ours.transform_native_specs(original, metadata_bytes=4)
    assert specs[_full(0)].compact_gdn is (compact and not mixed)
    assert specs[_full(0)].mixed_gdn is mixed
    groups = utils.get_kv_cache_groups(cfg, specs)
    plan = utils.get_kv_cache_config_from_groups(cfg, groups, count * 17 * specs[_full(0)].page_size_bytes)
    plan, = regroup([plan])
    groups = plan.kv_cache_groups
    assert [len(g.layer_names) for g in groups] == ([17, 24, 24] if compact else [17, 16, 16, 16])
    runner = NS(device="npu", kv_cache_config=plan, vllm_config=cfg, runner_only_attn_layers=set(),
                model_config=NS(get_num_attention_heads=lambda _: 6), parallel_config=cfg.parallel_config,
                _get_layer_kv_cache_specs=lambda _: specs, cache_config=cfg.cache_config,
                _kv_cache_spec_attn_group_iterator=lambda: (
                    NS(backend=None, layer_names=g.layer_names, kv_cache_spec=g.kv_cache_spec)
                    for g in groups),
                _is_c8_mxfp_kv_cache=lambda _: False, _uses_page_strided_kv_layout=lambda _: False)
    copies = definitions(
        VLLM + "model_executor/layers/mamba/mamba_utils.py", "vllm.model_executor.layers.mamba.mamba_utils",
        {"MambaCopySpec", "get_conv_copy_spec", "get_temporal_copy_spec"},
        dict(dataclass=dataclass, torch=torch, is_conv_state_dim_first=lambda: False), mp)
    runner._get_ascend_mamba_state_copy_funcs = lambda: {
        groups[1].kv_cache_spec.mamba_type: (copies.get_conv_copy_spec, copies.get_temporal_copy_spec)}
    with mp.context() as device:
        device.setitem(sys.modules, "torch", NS(device=lambda d: NS(type=d), int8=torch.int8,
            zeros=lambda size, dtype, device: torch.zeros(size, dtype=dtype)))
        raw = allocate_release_cache(runner, plan, provider)
    assert raw[_full(0)].data_ptr() % ALIGNMENT == 0
    runner.device = "cpu"
    native = definitions(ASCEND + "worker/model_runner_v1.py", "offload_gdn_reshape", set(),
        dict(torch=torch, math=math, get_dtype_size=lambda t: torch.empty((), dtype=t).element_size(),
             MambaSpec=api.MambaSpec, AttentionSpec=api.AttentionSpec, requires_padded_page_layout=lambda _: False,
             is_deepseek_v41_cache=lambda _: False, is_glm5_next_cache_spec=lambda _: False,
             AscendSFAIndexerCacheSpec=type("Indexer", (), {})),
        mp, methods=[("NPUModelRunner", "_reshape_kv_cache_tensors")])
    rotation = NS(key_transposed=torch.eye(256), value_transposed=torch.eye(256),
                  inverse_value_transposed=torch.eye(256), hadamard=False)
    provider._rotations = lambda layers, _: dict.fromkeys(layers, rotation)
    names = [canonical_rotation_name(_full(i)) for i in range(17)]
    for matrices in (provider.bf16_rotations, provider.bf16_key_rotations, provider.bf16_key_means):
        matrices["cpu", 256] = dict.fromkeys(names, None)
    provider.ensure_workspace = lambda *_: NS(geometry=NS(tokens=16384, total_bytes=1))
    views = provider.reshape_kv_cache_tensors(runner, plan, raw, lambda p, r:
        reshape_release_states(runner, native._reshape_kv_cache_tensors, p, r))
    runner.compilation_config = NS(static_forward_context={k: NS(kv_cache=v) for k, v in views.items()})

    worker = object.__new__(bridge.OscarAscendStoreConnector)
    worker.cache_config = plan
    worker._group_for_layer = {name: gid for gid, g in enumerate(groups) for name in g.layer_names}
    worker.rank, worker.world_size, worker.dp_index = 0, 4, 0
    # Only local rank 0 participates here. Async uses per-rank size/byte checks.
    worker.load_async = True
    worker._synchronize = lambda: None
    worker.transport = StrictMemcacheTransport(store, scheduler=False,
        _watchdog=NS(run=lambda operation, call: call(), close=lambda: None))
    with mp.context() as patch:
        patch.setattr("oscar_ascend.integration.runtime_api.require_runtime", lambda: provider)
        worker.register_kv_caches(views)
    # All layers share one registered allocation.
    assert len(registration_regions(worker.exports)) == 1
    return worker, views, provider


def test_original_and_compact_namespaces_are_isolated(native_groups, bridge_module, namespace_case, monkeypatch):
    store = PointerStore()
    legacy, _, _ = _worker(native_groups, bridge_module, namespace_case, monkeypatch, store, count=4, compact=False)
    compact, _, _ = _worker(native_groups, bridge_module, namespace_case, monkeypatch, store, count=4)
    assert legacy.namespace != compact.namespace
    request = NS(request_id="r", block_hashes=[bytes([i]) for i in range(3)])
    plan = prefix_plan(request, 1, 0, 2304, (), compact.geometry, 768)
    prior = expected_keys(legacy.namespace, 4, plan, legacy.geometry)
    current = expected_keys(compact.namespace, 4, plan, compact.geometry)
    # Same packed_v2 inventory shape but no reuse across different physical layouts.
    assert len(prior) == len(current) == 4 * (1 + 2 + 3)
    assert set(prior).isdisjoint(current)
    legacy.transport.close()
    compact.transport.close()


def _transfer_checkpoint(src, dst, store, live, restored, source, target, accepted, local_tokens, *, native=False):
    """Exercise a real scatter/gather and check all 48 recurrent states."""
    # Guard the null page, which can alias FULL tag initialization.
    for i in range(48):
        for t in restored[f"gdn.{i}"]:
            t[0].fill_(211)
    for i in range(48):
        name = f"gdn.{i}"
        conv, temporal = live[name]
        ids = source[src._group_for_layer[name]]
        for row in range(6):
            conv[ids[5], row].fill_(i * 3 + row + 1)
        for column in range(4):
            temporal[ids[5 + column]].fill_(i * 4 + column + 1)
    states = copy_canonical_mamba(src.runner, source, 5, accepted, clone=False)
    assert len(states) == 96
    if accepted == 1:
        req = NS(request_id="r", _oscar_native=native, block_hashes=[bytes([i]) for i in range(6)])
        plan = prefix_plan(req, 1, 0, 4608, source, src.geometry, 768)
        if native:
            req._oscar_native = False
            other = prefix_plan(req, 1, 0, 4608, source, src.geometry, 768)
            assert set(expected_keys(src.namespace, 1, plan, src.geometry)).isdisjoint(
                expected_keys(src.namespace, 1, other, src.geometry))
    else:
        plan = PayloadPlan("r", 1, 1, 0, 4606, source, "private/bf16" if native else "private", native=native)
    stats = src._save_resolved(plan, NS(committed_tokens=plan.committed_tokens, block_ids=source, mamba=states))
    assert stats["gdn_bytes"] == 48 * 414 * 1024
    assert set(store.objects) == set(expected_keys(src.namespace, 1, plan, src.geometry))
    for chunk in range(3):
        assert len(store.objects[packed_gdn_key(src.namespace, 0, plan, chunk)]) == 16 * 414 * 1024
    src.transport.close()
    plan = replace(plan, block_ids=target, local_tokens=local_tokens)
    reads = expected_keys(dst.namespace, 1, plan, dst.geometry, loading=True)
    for key in set(store.objects).difference(reads):
        del store.objects[key]
    dst._load_payload(plan)
    for i in range(48):
        name = f"gdn.{i}"
        conv, temporal = restored[name]
        page = target[dst._group_for_layer[name]][5]
        assert torch.all(temporal[page] == i * 4 + accepted)
        for row in range(6):
            expected = i * 3 + row + accepted if row + accepted <= 6 else 0
            assert torch.all(conv[page, row] == expected)
        assert torch.all(temporal[0] == 211) and torch.all(conv[0] == 211)
    return plan, stats


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("accepted,local_tokens", [
    (1, 0),       # Shared PC including both windows.
    (1, 2304),    # Existing local FULL page and sink must remain intact.
    (4, 0),       # MTP private swap with a partial final FULL page.
])
def test_compact_gdn_round_trip(native_groups, bridge_module, namespace_case, monkeypatch,
                                 accepted, local_tokens, mixed):
    store = PointerStore()
    src, live, provider = _worker(native_groups, bridge_module, namespace_case, monkeypatch, store, count=12, mixed=mixed)
    dst, restored, _ = _worker(native_groups, bridge_module, namespace_case, monkeypatch, store, count=10, mixed=mixed)
    assert src.namespace == dst.namespace
    assert src.geometry == dst.geometry
    assert src.cache_config.num_blocks != dst.cache_config.num_blocks
    # Even an alias of the same shape, owner and row stride must not be
    # exported at the wrong layer offset.
    bad = replace(provider.layers[_full(0)], window_tags=provider.layers[_full(1)].window_tags)
    with pytest.raises(ValueError, match="physical snapshot byte layout"):
        export_layer_cache(_full(0), live[_full(0)], state=bad)
    # Use disjoint physical IDs across groups. The GDN endpoint (logical
    # page 5) is followed by three speculative slots on the source side.
    source = ((2, 1), (0,) * 5 + (4, 5, 6, 7), (0,) * 5 + (8, 9, 10, 11))
    target = ((6, 2), (0,) * 5 + (8,), (0,) * 5 + (7,))
    # Page-local tags wrap through recent + speculative rows. The FULL
    # endpoint is exactly aligned for PC and two tokens short for swap.
    tag_rows = []
    for logical, count in enumerate((2304, 2304 if accepted == 1 else 2302)):
        tags = torch.full((323,), -1, dtype=torch.int64)
        if logical == 0:
            tags[:64] = torch.arange(64)
        positions = torch.arange(count - 259, count)
        tags[64 + positions % 259] = positions
        tag_rows.append(tags)
    for i in range(17):
        name = _full(i)
        for logical, page in enumerate(source[0]):
            for j, c in enumerate(src.exports[name].components):
                if c.name == "tags":
                    c.tensor[page].copy_(tag_rows[logical])
                else:
                    c.tensor[page].fill_(i * 8 + logical * 4 + j + 1)
        for c in dst.exports[name].components:
            for page in target[0]:
                c.tensor[page].fill_(190)
    plan, _ = _transfer_checkpoint(src, dst, store, live, restored, source, target, accepted, local_tokens)
    for i in range(17):
        export = dst.exports[_full(i)]
        sink = export.format_metadata["sink_tokens"]
        assert sink == 64 and export.components[1].shape[1] == 323
        for logical, page in enumerate(target[0]):
            for j, c in enumerate(export.components):
                value = tag_rows[logical] if c.name == "tags" else i * 8 + logical * 4 + j + 1
                if logical == 0 and local_tokens:
                    assert torch.all(c.tensor[page] == 190)
                elif j == 0 or plan.version:
                    assert torch.all(c.tensor[page] == value)
                elif c.name == "tags":
                    exact = slice(sink, None) if logical else slice(sink)
                    unused = slice(sink) if logical else slice(sink, None)
                    assert torch.equal(c.tensor[page, exact], value[exact])
                    assert torch.all(c.tensor[page, unused] == 190)
                else:
                    assert torch.all(c.tensor[page, :sink] == (190 if logical else value))
                    assert torch.all(c.tensor[page, sink:] == (value if logical else 190))
    dst.transport.close()


@pytest.mark.parametrize("private,local", [(False, 0), (False, 2304), (True, 2304)])
def test_mixed_native_gdn_round_trip(native_groups, bridge_module, namespace_case, monkeypatch, private, local):
    """Native 768-token pages, all 17 FULL layers and both 24-layer state groups."""
    store = PointerStore()
    src, live, provider = _worker(native_groups, bridge_module, namespace_case, monkeypatch,
                                  store, count=15, mixed=True)
    dst, restored, _ = _worker(native_groups, bridge_module, namespace_case, monkeypatch,
                                store, count=11, mixed=True)
    assert src.namespace == dst.namespace
    assert src.geometry == dst.geometry
    state = provider.layers[_full(0)]
    assert state.spec.page_size_bytes == 768 * 1024
    swapped = replace(state, native_kv=state.native_kv[::-1])
    with pytest.raises(ValueError, match="physical native BF16 layout"):
        export_layer_cache(_full(0), live[_full(0)], state=swapped)

    source = ((2, 1, 3, 14, 13, 12), (0,) * 5 + (4, 5, 6, 7), (0,) * 5 + (8, 9, 10, 11))
    target = ((10, 1, 2, 6, 4, 9), (0,) * 5 + (8,), (0,) * 5 + (7,))
    for i in range(17):
        name = _full(i)
        for stream, tensor in enumerate(src._native_layers[name].native_kv):
            for logical, page in enumerate(source[0]):
                tensor[page * 6:page * 6 + 6].fill_(i * 12 + logical * 2 + stream + 1)
        for tensor in dst._native_layers[name].native_kv:
            for page in target[0]:
                tensor[page * 6:page * 6 + 6].fill_(-1)
    _, stats = _transfer_checkpoint(src, dst, store, live, restored, source, target, 4 if private else 1,
                                    local, native=True)
    assert stats["window_bytes"] == 0
    assert stats["packed_bytes"] == 17 * 6 * 768 * 1024
    for i in range(17):
        for stream, tensor in enumerate(dst._native_layers[_full(i)].native_kv):
            for logical, page in enumerate(target[0]):
                expected = -1 if logical * 768 < local else i * 12 + logical * 2 + stream + 1
                assert torch.all(tensor[page * 6:page * 6 + 6] == expected)
    dst.transport.close()


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("local", [0, 2304])
def test_external_history_is_not_a_shorter_terminal(native_groups, bridge_module, monkeypatch,
                                                     compact, local):
    """Exercise v0.30 FULL/GDN lookup, reuse callbacks and swap remapping."""
    from oscar_ascend.offload.scheduler import SnapshotAck
    from test_compact_gdn import compact_groups
    from test_prefix_caching import _cache_seed, _coordinator_with_hashing

    native = native_groups
    if compact:
        native = compact_groups(native_groups)
        utils = native[3]
        planner = utils.get_kv_cache_config_from_groups
        monkeypatch.setattr(utils, "get_kv_cache_config_from_groups",
                            lambda *args: regroup([planner(*args)])[0])
    cache = _coordinator_with_hashing(native, monkeypatch)

    def ids(rid):
        return tuple(tuple(b.block_id for b in group) for group in cache.get_blocks(rid))

    scheduler = NS(kv_cache_manager=NS(coordinator=cache, get_blocks=ids),
                   cache_config=native[4].cache_config, parallel_config=NS(tensor_parallel_size=1))
    sender = object.__new__(bridge_module.OscarAscendStoreConnector)
    sender.scheduler_state = None
    sender._init_load_state(True)
    sender._restores = []
    sender.bind_scheduler(scheduler)
    state = sender.scheduler_state
    guard = state.window_guard
    pool = cache.block_pool
    # Seed valid GDN checkpoints at *every* boundary, as another earlier
    # request may have left them. Only the remote terminal has recent rows.
    req, total = _cache_seed(cache)
    req.all_token_ids = list(range(total + 1))
    rid = req.request_id
    gen = state.observe_request(req)
    sender._prefix_matches = {rid: PayloadPlan(rid, gen, 0, 0, total, (), "shared", local_tokens=local)}
    refs = [b.ref_cnt for b in pool.blocks]
    sender.update_state_after_alloc(req, ids(rid), total - local)
    assert [b.ref_cnt for b in pool.blocks] == refs
    assert guard.missing == set(ids(rid)[0][local // 2304:3])
    assert cache.find_longest_cache_hit(req.block_hashes, total)[1] == total
    assert guard.native_lookup(req.block_hashes, total - 1)[1] == 3 * 2304
    blocks, hit, uncached = cache.find_longest_cache_hit(req.block_hashes, total - 1)
    assert hit == local
    assert hit + uncached == 3 * 2304
    assert all(len(group) * mgr.block_size == hit
               for group, mgr in zip(blocks, cache.single_type_managers))

    # A private swap also copies empty interior windows. Remember logical
    # positions through ID reuse *before* its asynchronous save receipt.
    snap = state.before_preempt(req)
    assert snap.missing_recent == tuple((0, i) for i in range(local // 2304, 3))
    cache.free(rid)
    assert guard.missing
    recycled = pool.get_new_blocks(pool.get_num_free_blocks())
    assert not guard.missing
    pool.free_blocks(recycled)
    assert state.acknowledge(SnapshotAck(*snap.identity, total, 0, "swap"))
    sender._swap_payloads = {snap.identity: NS(restore_queued=False)}
    _cache_seed(cache, request_id=rid)
    # Even if the saved page 0 lacked recent rows, a new local APC hit
    # now owning that page supplies them. Only mark the restored suffix.
    swap_local = 2304 if compact else 0
    sender.update_state_after_alloc(req, ids(rid), total - swap_local)
    complete = max(local, swap_local)
    assert guard.missing == set(ids(rid)[0][complete // 2304:3])
    assert cache.find_longest_cache_hit(req.block_hashes, total - 1)[1] == complete
    assert cache.find_longest_cache_hit(req.block_hashes, total)[1] == total
    cache.free(rid)
    assert pool.reset_prefix_cache()
    assert not guard.missing
    rebuilt, _ = _cache_seed(cache, request_id="complete")
    assert cache.find_longest_cache_hit(rebuilt.block_hashes, total - 1)[1] == 3 * 2304
    guard.close()
    assert cache.find_longest_cache_hit == guard.native_lookup


def test_mixed_bf16_skips_packed_window_guard(bridge_module):
    """An earlier INT2 transfer must not change native lookup, preemption or resume."""
    from oscar_ascend.integration.mixed_length import bind_geometry
    from oscar_ascend.offload.scheduler import OffloadLifecycleError, SnapshotAck

    manager = NS(block_size=2304, kv_cache_spec=NS(storage_block_size=2304))
    coord = NS(lcm_block_size=2304, single_type_managers=[manager], block_pool=NS(),
               find_longest_cache_hit=lambda hashes, limit: (([],), limit, 0))
    ids = ((1, 2, 3, 4, 5, 6),)
    cache = NS(coordinator=coord, get_blocks=lambda rid: ids,
               estimate_cached_tokens=lambda req: coord.find_longest_cache_hit([], 4608)[1])
    scheduler = NS(kv_cache_manager=cache, cache_config=NS(enable_prefix_caching=True, mamba_cache_mode="align"),
                   parallel_config=NS(tensor_parallel_size=1))
    bind_geometry(scheduler, [(manager, "block_size", 768), (manager, "kv_cache_spec", NS())])
    sender = object.__new__(bridge_module.OscarAscendStoreConnector)
    sender.scheduler_state = None
    sender._init_load_state(True)
    sender._restores = []
    sender.bind_scheduler(scheduler)
    state = sender.scheduler_state
    guard = state.window_guard
    guard.missing.add(7)
    req = NS(request_id="short", _oscar_native=True, num_prompt_tokens=4609,
             num_computed_tokens=4608, all_token_ids=list(range(4609)))
    gen = state.observe_request(req)
    sender._prefix_matches = {"short": PayloadPlan("short", gen, 0, 0, 4608, (), "p/bf16", native=True)}
    assert cache.estimate_cached_tokens(req) == 4608
    req._oscar_native = False
    with pytest.raises(OffloadLifecycleError, match="prefix restore changed KV format"):
        sender.update_state_after_alloc(req, ids, 4608)
    req._oscar_native = True
    sender.update_state_after_alloc(req, ids, 4608)
    assert sender._restores[-1].native and guard.missing == {7}

    snap = state.before_preempt(req)
    assert snap.native and not snap.missing_recent
    assert state.acknowledge(SnapshotAck(*snap.identity, 4608, 0, "private/bf16"))
    sender._swap_payloads = {snap.identity: NS(restore_queued=False)}
    req._oscar_native = False
    with pytest.raises(OffloadLifecycleError, match="private restore changed KV format"):
        state.match_resume(req, 2304)
    req._oscar_native = True
    assert state.match_resume(req, 2304) == (2304, False)
    sender.update_state_after_alloc(req, ids, 2304)
    assert sender._restores[-1].native and sender._restores[-1].local_tokens == 2304
    assert guard.missing == {7}
    guard.close()
