"""Run OSCAR TP4 regrouping against the pinned v0.30 planner and coordinator."""

import copy
import sys
from collections import Counter
from dataclasses import replace
from functools import partial
from types import ModuleType, SimpleNamespace as NS

import pytest

from oscar_ascend import plugin
from oscar_ascend.integration.paired_gdn import regroup
from oscar_ascend.integration.runtime_api import OscarReadinessError
from oscar_ascend.offload.config import transfer_config
from oscar_ascend.runtime import AscendRuntimeProvider
from reference_paths import VLLM
from test_runtime_native import (
    _native_coordinator, definitions, native_groups, native_specs,
)
from tools.serving_variants import variant_config


def _target(native_groups):
    interface, _, _, _, original_config, groups = native_groups
    config = copy.deepcopy(original_config)
    config.parallel_config.tensor_parallel_size = 4
    config.parallel_config.pipeline_parallel_size = 1
    page = 817152
    full = interface.FullAttentionSpec(block_size=768, num_kv_heads=1, head_size=256,
                                       dtype=groups[0].kv_cache_spec.dtype, page_size_padded=page)
    gdn = replace(groups[1].kv_cache_spec, shapes=((6, 2560), (12, 128, 128)),
                  page_size_padded=page, num_speculative_blocks=3)
    specs = {f"full.{i}": full for i in range(17)} | {f"gdn.{i}": gdn for i in range(48)}
    return config, specs


def paired_groups(native_groups):
    """Build the target physical specs before v0.30 allocates per-rank owners."""
    interface, ours, registry, utils, _, _ = native_groups
    config, specs = _target(native_groups)
    converted = ours.transform_native_specs(specs, metadata_bytes=4)
    paired = ours.pair_gdn_specs(converted, config)
    assert paired["full.0"].paired_gdn and paired["full.0"].page_size_bytes == 847872
    assert paired["gdn.0"].page_size_bytes == 847872
    return interface, ours, registry, utils, config, utils.get_kv_cache_groups(config, paired)


def _plan(native, blocks=746):
    _, _, _, utils, config, groups = native
    return utils.get_kv_cache_config_from_groups(
        config, groups, 17 * groups[0].kv_cache_spec.page_size_bytes * blocks)


def test_unchanged_native_workers(native_groups):
    configs = [_plan(native_groups), _plan(native_groups)]
    assert regroup(configs) is configs
    assert regroup([]) == []


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("aligned", [False, True])
def test_pairing_independent_of_routing_and_store(native_groups, monkeypatch, mixed, offload, aligned):
    config, specs = _target(native_groups)
    target = dict(mixed_length_threshold=16384 if mixed else None, sink_tokens=64, recent_tokens=256,
                  speculative_config={"num_speculative_tokens": 3}, enable_prefix_caching=True,
                  kv_offload={"enabled": offload})
    if aligned:
        target = variant_config(target, "candidate")
    config.kv_transfer_config = NS(**transfer_config(target)) if offload else None
    provider = AscendRuntimeProvider(target)
    runner = NS(vllm_config=config, parallel_config=config.parallel_config)
    monkeypatch.delenv("OSCAR_ATTENTION_RUN_ID", raising=False)
    converted = provider.transform_kv_cache_specs(runner, specs)
    assert provider.mixed_length is mixed
    full = converted["full.0"]
    assert full.paired_gdn and full.block_size == 2304
    assert full.metadata_bytes == (4 if aligned else 2)
    assert {s.page_size_bytes for s in converted.values()} == {847872}
    assert converted["gdn.47"].shapes == specs["gdn.47"].shapes
    assert specs["full.0"].page_size_bytes == 817152


def test_pairing_leaves_other_configurations_unchanged(native_groups):
    ours = native_groups[1]
    config, raw = _target(native_groups)
    specs = ours.transform_native_specs(raw, metadata_bytes=4)
    offload, tp8, pp2, no_prefix = [copy.deepcopy(config) for _ in range(4)]
    offload.kv_transfer_config = NS(kv_role="kv_both")
    tp8.parallel_config.tensor_parallel_size = 8
    pp2.parallel_config.pipeline_parallel_size = 2
    no_prefix.cache_config.enable_prefix_caching = False
    for other in (offload, tp8, pp2, no_prefix):
        assert ours.pair_gdn_specs(specs, other) is specs
    for name in ("gdn.47", "full.16"):
        incomplete = {key: value for key, value in specs.items() if key != name}
        assert ours.pair_gdn_specs(incomplete, config) is incomplete
    for width in (0, 1, 2, 4):
        other = {name: replace(spec, num_speculative_blocks=width) if name.startswith("gdn.") else spec
                 for name, spec in specs.items()}
        assert ours.pair_gdn_specs(other, config) is other
    uneven = dict(specs)
    uneven["gdn.47"] = replace(uneven["gdn.47"], num_speculative_blocks=2)
    assert ours.pair_gdn_specs(uneven, config) is uneven


@pytest.mark.parametrize("mixed", [False, True])
def test_engine_core_planner_alias_is_reversible(native_groups, monkeypatch, mixed):
    plugin.unregister()
    module = ModuleType("vllm.v1.engine.core")
    callback = plugin._callbacks[module.__name__]
    monkeypatch.setattr(plugin, "_callbacks", {module.__name__: callback})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    target = {"mixed_length": mixed}
    monkeypatch.setattr(plugin, "_read_target_config", lambda: target)
    config = _plan(paired_groups(native_groups))
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return [config]

    module.get_kv_cache_configs = original
    try:
        monkeypatch.delenv("OSCAR_ENABLED", raising=False)
        plugin.register()
        assert module.get_kv_cache_configs is original
        plugin.unregister()
        monkeypatch.setenv("OSCAR_ENABLED", "1")
        plugin.register()
        plugin.register()
        assert module.get_kv_cache_configs is not original
        updated, = module.get_kv_cache_configs("model", "specs", available_memory=[1])
        assert calls == [(("model", "specs"), {"available_memory": [1]})]
        assert [len(g.layer_names) for g in updated.kv_cache_groups] == [17, 24, 24]
        assert len(config.kv_cache_groups) == 4
    finally:
        plugin.unregister()
    assert module.get_kv_cache_configs is original


def test_native_plan_and_scheduler_share_pairing(native_groups, monkeypatch):
    native = paired_groups(native_groups)
    _, _, _, utils, config, groups = native
    planner = definitions(
        VLLM + "v1/core/kv_cache_utils.py", "paired_gdn_scheduler",
        {"get_kv_cache_configs", "_project_kv_cache_groups_to_worker",
         "_check_enough_kv_cache_memory", "_max_memory_usage_bytes_from_groups",
         "_estimate_max_model_len_from_groups", "generate_scheduler_kv_cache_config"},
        {**vars(utils), "copy": copy, "partial": partial}, monkeypatch)
    config.model_config = NS(max_model_len=262144, original_max_model_len=262144)
    config.speculative_config = NS(num_speculative_tokens=3, use_multi_module_mtp=lambda: False)
    specs = {name: g.kv_cache_spec for g in groups for name in g.layer_names}
    # The planner must first shrink three rank budgets to the smallest rank
    # using the original 17-owner stride, then hand off the final descriptors.
    budgets = [17 * 847872 * n for n in (750, 746, 749, 748)]
    workers = planner.get_kv_cache_configs(config, [specs.copy() for _ in budgets], budgets)
    before = copy.deepcopy(workers)
    assert workers[0].transfer_group_ids == (0, 1, 2, 3)
    assert workers[0].transfer_group_index_by_layer["gdn.47"] == 3
    updated = regroup(workers)
    assert workers == before
    for new, old in zip(updated, workers, strict=True):
        assert new is not old
        assert new.kv_cache_tensors is old.kv_cache_tensors
        assert new.num_blocks == old.num_blocks == 746
        assert new.transfer_group_ids == (0, 1, 2)
        assert new.transfer_group_index_by_layer["gdn.47"] == 2
        assert utils.resolve_kv_cache_block_sizes(new, config) == (2304, 768)
        full, left, right, extra = old.kv_cache_groups
        assert new.kv_cache_groups == [
            full,
            replace(left, layer_names=left.layer_names + extra.layer_names[:8]),
            replace(right, layer_names=right.layer_names + extra.layer_names[8:]),
        ]
        owners = {name: i for desc in new.kv_cache_tensors for i, name in enumerate(desc.layers)}
        for group in new.kv_cache_groups[1:]:
            per_owner = Counter(owners[name] for name in group.layer_names)
            assert Counter(per_owner.values()) == {1: 8, 2: 8}
    scheduler = planner.generate_scheduler_kv_cache_config(updated)
    assert scheduler == updated[0] and scheduler is not updated[0]
    assert all(worker.kv_cache_groups == scheduler.kv_cache_groups for worker in updated)


def test_native_coordinator_uses_two_state_groups(native_groups, monkeypatch):
    native = paired_groups(native_groups)
    utils = native[3]
    planner = utils.get_kv_cache_config_from_groups
    monkeypatch.setattr(utils, "get_kv_cache_config_from_groups",
                        lambda *args: regroup([planner(*args)])[0])
    cache = _native_coordinator(native, monkeypatch)
    assert [m.block_size for m in cache.single_type_managers] == [2304, 768, 768]
    blocks = [m.allocate_new_blocks("probe", 9665, 9662) for m in cache.single_type_managers]
    active = [[b.block_id for b in row if not b.is_null] for row in blocks]
    assert list(map(len, active)) == [5, 4, 4]
    assert len({i for row in active for i in row}) == 13


def test_preserves_identical_native_flags(native_groups):
    original = _plan(paired_groups(native_groups))
    full, *states = original.kv_cache_groups
    groups = [replace(full, is_eagle_group=True)] + [
        replace(group, enable_kv_transfer=False) for group in states]
    updated, = regroup([replace(original, kv_cache_groups=groups)])
    assert updated.kv_cache_groups[0].is_eagle_group
    assert updated.transfer_group_ids == (0,)


def test_group_and_rank_mismatch_is_atomic(native_groups):
    native = paired_groups(native_groups)
    valid = _plan(native)
    before = copy.deepcopy(valid)
    full, g0, g1, g2 = valid.kv_cache_groups
    invalid_extra = [
        replace(g2, layer_names=g2.layer_names[:-1]),
        replace(g2, layer_names=g1.layer_names),
        replace(g2, is_eagle_group=True),
        replace(g2, enable_kv_transfer=False),
        replace(g2, kv_cache_spec=replace(g2.kv_cache_spec, num_speculative_blocks=2)),
    ]
    invalid = [replace(valid, kv_cache_groups=[full, g0, g1, bad]) for bad in invalid_extra]
    invalid.extend([
        _plan(native_groups), _plan(native, 745),
        replace(valid, kv_cache_groups=[replace(full, is_eagle_group=True), g0, g1, g2]),
        replace(valid, kv_cache_groups=[full, g0, g1]),
        replace(valid, kv_cache_groups=[full, g1, g0, g2],
                kv_cache_tensors=[valid.kv_cache_tensors[i] for i in (0, 2, 1, 3)]),
    ])
    for other in invalid:
        with pytest.raises(OscarReadinessError, match="paired GDN"):
            regroup([valid, other])
        assert valid == before
    with pytest.raises(OscarReadinessError, match="paired GDN"):
        regroup([_plan(native_groups), valid])


def test_descriptor_mismatch_fails_closed(native_groups):
    valid = _plan(paired_groups(native_groups))
    *rest, desc = valid.kv_cache_tensors
    for malformed in (
        replace(desc, layers=desc.layers[::-1]),
        replace(desc, offset=desc.layer_stride),
        replace(desc, host_resident=True),
        replace(desc, block_stride=desc.block_stride // 2),
        replace(desc, layer_stride=desc.layer_stride // 2),
        replace(desc, size=desc.size + desc.layer_stride),
    ):
        with pytest.raises(OscarReadinessError, match="owner order"):
            regroup([replace(valid, kv_cache_tensors=[*rest, malformed])])
