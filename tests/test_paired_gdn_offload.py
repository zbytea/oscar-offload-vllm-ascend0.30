"""CPU packed_v2 interoperability across real v0.30 three- and two-group views.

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
from oscar_ascend.integration.paired_gdn import regroup
from oscar_ascend.offload.config import ALIGNMENT, transfer_config
from oscar_ascend.offload.identity import rotation_artifact_identity
from oscar_ascend.offload.plans import PayloadPlan, expected_keys, packed_gdn_key, prefix_plan
from oscar_ascend.offload.state import copy_canonical_mamba
from oscar_ascend.offload.transport import StrictMemcacheTransport
from oscar_ascend.runtime import AscendRuntimeProvider, canonical_rotation_name
from reference_paths import ASCEND, VLLM
from test_offload_identity import namespace_case
from test_offload_native_bridge import PointerStore, bridge_module
from test_paired_gdn_groups import _target
from test_runtime_native import definitions, native_groups, native_specs
from tools.serving_variants import variant_config


def _full(i):
    return f"model.layers.{4 * i + 3}.self_attn.attn" if i < 16 else "mtp.layers.0.self_attn.attn"


def _worker(native_groups, bridge, case, mp, store, *, paired, mixed):
    api, ours, _, utils, _, _ = native_groups
    cfg, original = _target(native_groups)
    config, _, _, fingerprint = case
    original = {(_full(int(k.split(".")[1])) if k.startswith("full.") else k): spec
                for k, spec in original.items()}
    # Test the production physical strides without invoking the NPU kernels.
    provider = AscendRuntimeProvider(variant_config(dict(
        config, mixed_length_threshold=16384 if mixed else None,
        enable_prefix_caching=True, kv_offload={"enabled": True}), "candidate"))
    assert provider.mixed_length is mixed
    provider._offload_rotation_identity = rotation_artifact_identity({"model_fingerprint": fingerprint})
    cfg.kv_transfer_config = NS(**transfer_config(provider.config))
    cfg.num_speculative_tokens = 3
    cfg.scheduler_config.max_num_batched_tokens = 16384
    cfg.compilation_config = NS(cudagraph_capture_sizes=[])
    specs = ours.transform_native_specs(original, metadata_bytes=4)
    if paired:
        specs = ours.pair_gdn_specs(specs, cfg)
        assert specs[_full(0)].paired_gdn
    groups = utils.get_kv_cache_groups(cfg, specs)
    count = 14 if paired else 16
    plan = utils.get_kv_cache_config_from_groups(cfg, groups, count * 17 * specs[_full(0)].page_size_bytes)
    plan, = regroup([plan])
    groups = plan.kv_cache_groups
    assert [len(g.layer_names) for g in groups] == ([17, 24, 24] if paired else [17, 16, 16, 16])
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
    return worker, views


def _fill_or_check_full(worker, pages, native, *, check):
    for i in range(17):
        name = _full(i)
        for j, p in enumerate(pages):
            if native:
                # 768 BF16 tokens in six 128-token kernel blocks.
                components = [kv[p * 6:(p + 1) * 6] for kv in worker._native_layers[name].native_kv]
            else:
                components = [c.tensor[p] for c in worker.exports[name].components]
            for index, tensor in enumerate(components):
                value = i * 8 + j * 2 + index + 1
                if check:
                    assert torch.all(tensor == value)
                else:
                    tensor.fill_(value)


@pytest.mark.parametrize("paired_source,mixed,native,accepted", [
    (False, False, False, 1),  # Legacy pure OSCAR -> paired pure OSCAR.
    (False, True, True, 1),    # Legacy mixed BF16 -> paired mixed BF16.
    (True, True, False, 1),    # Paired mixed INT2 -> legacy mixed INT2.
    (True, False, False, 4),   # MTP private swap, accepted temporal state and cropped conv.
    (True, True, True, 2),
])
def test_gdn_packed_v2_cross_layout(native_groups, bridge_module, namespace_case, monkeypatch,
                                    paired_source, mixed, native, accepted):
    store = PointerStore()

    def worker(paired):
        return _worker(native_groups, bridge_module, namespace_case, monkeypatch,
                       store, paired=paired, mixed=mixed)

    src, live = worker(paired_source)
    dst, restored = worker(not paired_source)
    assert src.namespace == dst.namespace
    assert src.geometry == dst.geometry
    assert src.cache_config.num_blocks != dst.cache_config.num_blocks
    # Disjoint IDs per group. GDN logical row 2 is followed by three MTP slots.
    source_full = (1, 2, 3) if native else (1,)
    source = (source_full,) + tuple((0, 0, p, p + 1, p + 2, p + 3)
                                    for p in (4, 8, 12)[:len(src.cache_config.kv_cache_groups) - 1])
    target = ((3, 1, 2) if native else (3,),) + tuple(
        (0, 0, p) for p in (9, 6, 5)[:len(dst.cache_config.kv_cache_groups) - 1])
    _fill_or_check_full(src, source_full, native, check=False)
    for i in range(48):
        name = f"gdn.{i}"
        conv, temporal = live[name]
        ids = source[src._group_for_layer[name]]
        for row in range(6):
            conv[ids[2], row].fill_(i * 3 + row + 1)
        for column in range(4):
            temporal[ids[2 + column]].fill_(i * 4 + column + 1)
    states = copy_canonical_mamba(src.runner, source, 2, accepted, clone=False)
    assert len(states) == 96
    if accepted == 1:
        req = NS(request_id="r", _oscar_native=native, block_hashes=[bytes([i]) for i in range(3)])
        plan = prefix_plan(req, 1, 0, 2304, source, src.geometry, 768)
    else:
        plan = PayloadPlan("r", 1, 1, 0, 2302, source, "private", native=native)
    stats = src._save_resolved(plan, NS(committed_tokens=plan.committed_tokens, block_ids=source, mamba=states))
    assert stats["gdn_bytes"] == 48 * 414 * 1024
    assert set(store.objects) == set(expected_keys(src.namespace, 1, plan, src.geometry))
    for chunk in range(3):
        assert len(store.objects[packed_gdn_key(src.namespace, 0, plan, chunk)]) == 16 * 414 * 1024
    src.transport.close()
    dst._load_payload(replace(plan, block_ids=target))
    _fill_or_check_full(dst, target[0], native, check=True)
    for i in range(48):
        name = f"gdn.{i}"
        conv, temporal = restored[name]
        page = target[dst._group_for_layer[name]][2]
        assert torch.all(temporal[page] == i * 4 + accepted)
        for row in range(6):
            expected = i * 3 + row + accepted if row + accepted <= 6 else 0
            assert torch.all(conv[page, row] == expected)
        assert torch.count_nonzero(temporal[0]) == torch.count_nonzero(conv[0]) == 0
    dst.transport.close()
