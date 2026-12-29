"""Exercise paired v0.30 state views, physical copy, and page reuse on CPU."""
import dataclasses
from dataclasses import dataclass, replace
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend.integration.cache_release import (
    PAIRED_INVALID_TAG,
    allocate_release_cache,
    init_release_zero_meta,
    prepare_cache_block_copies,
    reshape_release_states,
    zero_release_cache_blocks,
)
from oscar_ascend.integration.paired_gdn import regroup
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.runtime import AscendRuntimeProvider
from reference_paths import ASCEND, VLLM
from test_paired_gdn_groups import _plan, paired_groups
from test_runtime_native import definitions, native_groups, native_specs


def _allocate(native_groups, monkeypatch, *, warmup=False):
    config = _plan(paired_groups(native_groups), blocks=4)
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
    assert sizes == [17 * 847872 * config.num_blocks]
    assert len(runner._oscar_physical_copy_segments) == 17 * 4
    runner.device = "cpu"
    return runner, config, raw


def _reshape(runner, config, raw):
    def legacy(*args):
        pytest.fail("native reshape would combine the two independent convolution slabs")

    return reshape_release_states(runner, legacy, config, raw)


@pytest.mark.parametrize("warmup", [False, True])
def test_paired_layer_addresses_follow_group_and_descriptor(native_groups, monkeypatch, warmup):
    runner, config, raw = _allocate(native_groups, monkeypatch, warmup=warmup)
    views = _reshape(runner, config, raw)
    assert len(views) == 48
    blocks = config.num_blocks
    conv, ssm = 30720, 393216
    for group in config.kv_cache_groups[1:]:
        spec = group.kv_cache_spec
        addresses = set()
        for index, name in enumerate(group.layer_names):
            lane = int(index >= 16)
            expected = (lane * conv, 2 * conv + lane * ssm)
            for state, shape, dtype, offset in zip(views[name], spec.shapes, spec.dtypes, expected, strict=True):
                assert state.is_contiguous() and state.shape == (blocks, *shape) and state.dtype == dtype
                assert state.data_ptr() == raw[name].data_ptr() + offset * blocks
                assert state.data_ptr() not in addresses
                addresses.add(state.data_ptr())
        assert len(addresses) == (32 if warmup else 48)


def test_native_speculative_state_copy_metadata(native_groups, monkeypatch):
    """Verify Ascend binding and the v0.30 MTP kernel's pointer and stride inputs."""
    runner, config, raw = _allocate(native_groups, monkeypatch)
    views = _reshape(runner, config, raw)
    context = {name: NS() for name in views}
    binder = definitions(
        ASCEND + "patch/worker/patch_bind_kv_cache.py", "paired_gdn_binder", {"bind_kv_cache_to_layers"},
        {"extract_layer_index": lambda name, _: int(name.split(".")[1]),
         "DeepseekV41CacheLayer": type(None),
         "utils": NS(share_replayssm_ring_trackers=lambda *_: None)}, monkeypatch)
    binder.bind_kv_cache_to_layers(views, context, kv_cache_groups=config.kv_cache_groups)

    interface = native_groups[0]
    funcs = (object(), object())
    native = definitions(
        VLLM + "v1/worker/mamba_utils.py", "paired_gdn_mtp",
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
    assert metadata.state_block_strides.tolist() == [30720, 393216] * 48
    assert metadata.state_base_addrs.tolist() == [
        state.data_ptr() for group in config.kv_cache_groups[1:]
        for name in group.layer_names for state in views[name]]


@pytest.mark.parametrize("mixed", [False, True])
def test_state_isolation_full_aliases_and_invalid_tags(native_groups, monkeypatch, mixed):
    runner, config, raw = _allocate(native_groups, monkeypatch)
    provider = AscendRuntimeProvider(dict(mixed_length=mixed, sink_tokens=64, recent_tokens=256,
                                          speculative_config={"num_speculative_tokens": 3}))
    rotation = NS(key_transposed=torch.eye(256), value_transposed=torch.eye(256),
                  inverse_value_transposed=torch.eye(256), hadamard=False)
    monkeypatch.setattr(provider, "_rotations", lambda layers, _: dict.fromkeys(layers, rotation))
    monkeypatch.setattr(provider, "ensure_workspace", lambda *_: NS(geometry=NS(tokens=16384, total_bytes=1)))
    views = provider.reshape_kv_cache_tensors(
        runner, config, raw, lambda cfg, owners: _reshape(runner, cfg, owners))
    assert len(views) == 65 and not runner.runner_only_attn_layers
    assert PAIRED_INVALID_TAG < 0
    for group in config.kv_cache_groups[1:]:
        for name in group.layer_names:
            assert all(torch.all(state == 0) for state in views[name])
    # The first and last paired owners use different groups for lane one.
    for i, group in ((0, config.kv_cache_groups[1]), (15, config.kv_cache_groups[2])):
        layer = provider.layers[f"full.{i}"]
        first = views[group.layer_names[i]]
        second = views[group.layer_names[16 + i % 8]]
        assert first[1].data_ptr() == layer.packed.data_ptr()
        assert second[1].data_ptr() == layer.window_key.data_ptr()
        if mixed:
            assert layer.native_kv[0].data_ptr() == first[1].data_ptr()
            assert layer.native_kv[1].data_ptr() == second[1].data_ptr()
        else:
            assert layer.native_kv is None
        assert torch.all(layer.window_tags == PAIRED_INVALID_TAG)
        for value, state in enumerate(first + second, 1):
            state[1].fill_(value)
        layer.packed[2].fill_(3)
        layer.window_tags[2].fill_(29)
        if mixed:
            layer.native_kv[1][18:24].fill_(5)
        else:
            layer.window_key[3].fill_(5)
        for value, state in enumerate(first + second, 1):
            assert torch.all(state[1] == value) and torch.all(state[0] == 0)
        assert torch.all(layer.window_tags[2] == 29)
        if mixed:
            assert torch.all(second[1][3] == 5)
        else:
            assert torch.all(layer.window_key[3] == 5)

    init_release_zero_meta(runner, lambda _: None, provider.layers)
    runner._oscar_native_zero = {3} if mixed else set()
    zero_release_cache_blocks(runner, [2, 2, 3], lambda *_: None)
    for state in first + second:
        assert torch.all(state[2:] == 0)
    assert torch.all(layer.window_tags[2] == PAIRED_INVALID_TAG)
    assert torch.all(layer.window_tags[3] == (0 if mixed else PAIRED_INVALID_TAG))
    for value, state in enumerate(first + second, 1):
        assert torch.all(state[1] == value)


def test_copy_moves_both_lanes_at_the_same_physical_id(native_groups, monkeypatch):
    runner, config, raw = _allocate(native_groups, monkeypatch)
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


def test_reject_third_lane_and_incompatible_state_shape(native_groups, monkeypatch):
    runner, config, raw = _allocate(native_groups, monkeypatch)
    full, left, right = config.kv_cache_groups
    # Move an independent layer onto the already doubled first owner.
    collision = dict(raw)
    collision[left.layer_names[1]] = raw[left.layer_names[0]]
    with pytest.raises(OscarReadinessError, match="overlapping"):
        _reshape(runner, config, collision)
    malformed = replace(left.kv_cache_spec, shapes=((5, 2560), (12, 128, 128)))
    broken = replace(config, kv_cache_groups=[full, replace(left, kv_cache_spec=malformed), right])
    with pytest.raises(OscarReadinessError, match="slab size"):
        _reshape(runner, broken, raw)
