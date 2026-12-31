"""Exercise compact v0.30 state views, physical copy, and page reuse on CPU."""
import dataclasses
from dataclasses import dataclass, replace
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import (
    allocate_release_cache,
    init_release_zero_meta,
    prepare_cache_block_copies,
    reshape_release_states,
    zero_release_cache_blocks,
)
from oscar_ascend.integration.compact_gdn import INVALID_TAG, PACKED, WINDOW, STATE, packed_geometry, regroup
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.runtime import AscendRuntimeProvider
from reference_paths import ASCEND, VLLM
from test_compact_gdn import _plan, compact_groups
from test_runtime_native import definitions, native_groups, native_specs


def _allocate(native_groups, monkeypatch, *, warmup=False, blocks=4, mixed=False):
    config = _plan(compact_groups(native_groups, mixed=mixed), blocks=blocks)
    if not warmup:
        config, = regroup([config])

    def specs(cfg):
        return {name: group.kv_cache_spec for group in cfg.kv_cache_groups
                for name in group.layer_names}

    runner = NS(
        device="npu", kv_cache_config=config, runner_only_attn_layers=set(),
        model_config=NS(get_num_attention_heads=lambda _: 6), parallel_config=NS(),
        _get_layer_kv_cache_specs=specs,
        vllm_config=NS(kv_transfer_config=None, scheduler_config=NS(max_num_batched_tokens=16384),
                       compilation_config=NS(cudagraph_capture_sizes=[])),
    )
    with monkeypatch.context() as patch:
        sizes = []

        def allocate(size, dtype, device):
            sizes.append(size)
            return torch.zeros(size, dtype=dtype)

        patch.setitem(sys.modules, "torch", NS(device=lambda d: NS(type=d), zeros=allocate, int8=torch.int8))
        raw = allocate_release_cache(runner, config)
    assert sizes == [17 * (786432 if mixed else 665600) * config.num_blocks]
    assert len(runner._oscar_physical_copy_segments) == (34 if mixed else 10)
    runner.device = "cpu"
    return runner, config, raw


def _reshape(runner, config, raw):
    def legacy(*args):
        pytest.fail("native reshape would combine the two independent convolution slabs")

    return reshape_release_states(runner, legacy, config, raw)


@pytest.mark.parametrize("blocks", [1, 4])
@pytest.mark.parametrize("warmup", [False, True])
def test_paired_layer_addresses_follow_group_and_descriptor(native_groups, monkeypatch, warmup, blocks):
    runner, config, raw = _allocate(native_groups, monkeypatch, warmup=warmup, blocks=blocks)
    views = _reshape(runner, config, raw)
    assert len(views) == 48
    blocks = config.num_blocks
    conv, ssm = 30720, 393216
    for group in config.kv_cache_groups[1:]:
        spec = group.kv_cache_spec
        addresses = set()
        for index, name in enumerate(group.layer_names):
            slab, lane = divmod(index % 6, 3)
            stride = 4 * (WINDOW if slab else PACKED)
            base = slab * blocks * 4 * PACKED + lane * STATE
            for state, shape, dtype, offset in zip(views[name], spec.shapes, spec.dtypes, (0, conv), strict=True):
                assert state[0].is_contiguous() and state.shape == (blocks, *shape) and state.dtype == dtype
                assert state.stride(0) * state.element_size() == stride
                for page in range(blocks):
                    assert state[page].data_ptr() == raw[name].data_ptr() + base + page * stride + offset
                    assert state[page].data_ptr() not in addresses
                    addresses.add(state[page].data_ptr())
        assert len(addresses) == blocks * (32 if warmup else 48)


@pytest.mark.parametrize("blocks", [1, 4])
@pytest.mark.parametrize("warmup", [False, True])
def test_mixed_gdn_state_addresses(native_groups, monkeypatch, blocks, warmup):
    runner, config, raw = _allocate(native_groups, monkeypatch, blocks=blocks, warmup=warmup, mixed=True)
    views = _reshape(runner, config, raw)
    assert len(views) == 48
    start = raw["full.0"].data_ptr()
    slab = 393216
    for group in config.kv_cache_groups[1:]:
        for i, name in enumerate(group.layer_names):
            conv, ssm = views[name]
            assert conv.stride(0) == ssm.stride(0) == slab // 2
            assert conv[0].numel() * 2 == 30720 and ssm[0].numel() * 2 == slab
            assert conv[0].is_contiguous() and ssm[0].is_contiguous()
            for page in range(blocks):
                assert ssm[page].data_ptr() == start + (i * blocks + page) * slab
                conv_base = start + ((24 + i // 12) * blocks + page) * slab
                assert conv[page].data_ptr() == conv_base + (i % 12) * 30720


@pytest.mark.parametrize("mixed", [False, True])
def test_native_speculative_state_copy_metadata(native_groups, monkeypatch, mixed):
    """Verify Ascend binding and the v0.30 MTP kernel's pointer and stride inputs."""
    runner, config, raw = _allocate(native_groups, monkeypatch, mixed=mixed)
    views = _reshape(runner, config, raw)
    context = {name: NS() for name in views}
    binder = definitions(
        ASCEND + "patch/worker/patch_bind_kv_cache.py", "compact_gdn_binder", {"bind_kv_cache_to_layers"},
        {"extract_layer_index": lambda name, _: int(name.split(".")[1]),
         "DeepseekV41CacheLayer": type(None),
         "utils": NS(share_replayssm_ring_trackers=lambda *_: None)}, monkeypatch)
    binder.bind_kv_cache_to_layers(views, context, kv_cache_groups=config.kv_cache_groups)

    interface = native_groups[0]
    funcs = (object(), object())
    native = definitions(
        VLLM + "v1/worker/mamba_utils.py", "compact_gdn_mtp",
        {"MambaSpecDecodeGPUContext", "_get_mamba_spec_for_layer", "_reinterpret_u64_as_i64",
         "get_mamba_groups", "get_mamba_group_ids"},
        {"MambaSpec": interface.MambaSpec, "UniformTypeKVCacheSpecs": interface.UniformTypeKVCacheSpecs,
         "dataclasses": dataclasses, "torch": torch, "is_conv_state_dim_first": lambda: False,
         "get_conv_copy_spec": funcs[0], "get_temporal_copy_spec": funcs[1]}, monkeypatch)
    copies = {config.kv_cache_groups[1].kv_cache_spec.mamba_type: funcs}
    metadata = native.MambaSpecDecodeGPUContext.create(
        32, config, copies, torch.device("cpu"), make_buffer=torch.empty)
    tables = [torch.empty((32, 16), dtype=torch.int32) for _ in range(2)]
    metadata._populate_metadata(config, context, copies, tables)
    assert metadata.mamba_group_ids == [1, 2]
    assert metadata.block_table_ptrs.tolist() == [table.data_ptr() for table in tables]
    assert metadata.state_group_indices.tolist() == [0] * 48 + [1] * 48
    assert metadata.state_block_strides.tolist() == (
        [393216] * 96 if mixed else ([4 * PACKED] * 6 + [4 * WINDOW] * 6) * 8)
    assert metadata.state_base_addrs.tolist() == [
        state.data_ptr() for group in config.kv_cache_groups[1:]
        for name in group.layer_names for state in views[name]]


@pytest.mark.parametrize("mixed", [False, True])
def test_state_isolation_full_aliases_and_invalid_tags(native_groups, monkeypatch, mixed):
    runner, config, raw = _allocate(native_groups, monkeypatch, mixed=mixed)
    provider = AscendRuntimeProvider(dict(sink_tokens=64, recent_tokens=256, mixed_length=mixed,
                                          speculative_config={"num_speculative_tokens": 3}))
    rotation = NS(key_transposed=torch.eye(256), value_transposed=torch.eye(256),
                  inverse_value_transposed=torch.eye(256), hadamard=False)
    monkeypatch.setattr(provider, "_rotations", lambda layers, _: dict.fromkeys(layers, rotation))
    monkeypatch.setattr(provider, "ensure_workspace", lambda *_: NS(geometry=NS(tokens=16384, total_bytes=1)))
    views = provider.reshape_kv_cache_tensors(
        runner, config, raw, lambda cfg, owners: _reshape(runner, cfg, owners))
    assert len(views) == 65 and not runner.runner_only_attn_layers
    assert INVALID_TAG < 0
    for group in config.kv_cache_groups[1:]:
        for name in group.layer_names:
            assert all(torch.all(state == 0) for state in views[name])
    # Fill all 48 GDN layers on two distinct live IDs, and both slabs on
    # two FULL IDs. No layer or physical ID may disturb another live view.
    for gid, group in enumerate(config.kv_cache_groups[1:], 1):
        for i, name in enumerate(group.layer_names):
            for j, state in enumerate(views[name]):
                state[gid].fill_(gid * 60 + 2 * i + j)
    for i in range(17):
        layer = provider.layers[f"full.{i}"]
        offset, stride = packed_geometry(layer)
        if mixed:
            from oscar_ascend.integration.mixed_length import Geometry, native_segments
            assert (offset, stride) == (0, 393216)
            assert Geometry.from_spec(layer.spec) == Geometry(768, 6)
            for tn, bn in zip(layer.native_kv, layer.native_bnsd_kv, strict=True):
                assert bn.shape == (config.num_blocks * 6, 1, 128, 256)
                assert tn.data_ptr() == bn.data_ptr() and tn.nbytes == bn.nbytes
            assert native_segments(layer, 0) == (
                (layer.packed[0].data_ptr(), 393216),
                (layer.window_key[0].data_ptr(), 393216))
        else:
            assert (offset, stride) == (i % 4 * PACKED, (4 if i < 16 else 1) * PACKED)
        assert offset + config.num_blocks * stride <= layer.raw.numel()
        assert layer.snapshots.required_bytes == 333336
        for block in (0, 3):
            packed = layer.packed[block]
            assert packed.data_ptr() == layer.raw.data_ptr() + offset + stride * block
            assert layer.window_key[block].data_ptr() == (
                layer.raw.data_ptr() + layer.snapshots.interval(config.num_blocks, block)[0])
            assert torch.all(layer.window_tags[block] == INVALID_TAG)
            packed.fill_(i + block)
            layer.window_key[block].fill_(i * 2 + block)
            layer.window_value[block].fill_(i * 3 + block)
            layer.window_tags[block].fill_(i * 4 + block)
    for i, layer in enumerate(provider.layers.values()):
        for block in (0, 3):
            for k, view in enumerate((layer.packed, layer.window_key, layer.window_value, layer.window_tags), 1):
                assert torch.all(view[block] == i * k + block)
    init_release_zero_meta(runner, lambda _: None, provider.layers)
    assert len(runner._oscar_zero_components) == (51 if mixed else 27)
    if mixed:
        # Reassign a formerly INT2 ID to a native request. Fill its entire
        # K/V, including what used to be tags, without disturbing either GDN ID.
        runner._oscar_native_zero = {3}
        zero_release_cache_blocks(runner, [3], lambda *_: None)
        for i, layer in enumerate(provider.layers.values()):
            for tensor in layer.native_kv:
                assert not torch.count_nonzero(tensor[18:24].view(torch.int16))
                tensor[18:24].fill_(i + 1)
            assert torch.all(layer.packed[0] == i)
        runner._oscar_native_zero = set()
    zero_release_cache_blocks(runner, [3, 3], lambda *_: None)
    for i, layer in enumerate(provider.layers.values()):
        assert torch.all(layer.packed[3] == 0) and torch.all(layer.window_tags[3] == INVALID_TAG)
        assert torch.all(layer.window_tags[0] == i * 4)
    for gid, group in enumerate(config.kv_cache_groups[1:], 1):
        for i, name in enumerate(group.layer_names):
            for j, state in enumerate(views[name]):
                assert torch.all(state[gid] == gid * 60 + 2 * i + j)
                assert torch.all(state[3] == 0)


@pytest.mark.parametrize("mixed", [False, True])
def test_copy_moves_both_lanes_at_the_same_physical_id(native_groups, monkeypatch, mixed):
    runner, config, raw = _allocate(native_groups, monkeypatch, mixed=mixed)
    views = _reshape(runner, config, raw)
    group = config.kv_cache_groups[2]
    states = views[group.layer_names[15]] + views[group.layer_names[23]]
    for index, state in enumerate(states):
        for page in range(config.num_blocks):
            state[page].fill_(10 * index + page)
    definitions(ASCEND + "worker/utils.py", "vllm_ascend.worker.utils",
                {"copy_kv_cache_blocks_inplace"}, {"torch": torch}, monkeypatch)

    @dataclass
    class Step:
        new_block_ids_to_zero: list
        kv_cache_block_copies: list

    # Swap two pages and verify that neither adjacent ID was touched.
    output = prepare_cache_block_copies(runner, Step([], [
        NS(src_block_id=1, dst_block_id=3), NS(src_block_id=3, dst_block_id=1)]))
    assert output.kv_cache_block_copies == []
    for index, state in enumerate(states):
        for page, old in enumerate((0, 3, 2, 1)):
            assert torch.all(state[page] == 10 * index + old)
