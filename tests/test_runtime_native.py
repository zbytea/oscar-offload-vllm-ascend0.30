"""Archive #27/#28/#34/#36/#37-49/#78/#142/#155: execute pinned native contracts.

Native class/method AST nodes are compiled unchanged from the read-only
reference tree. Dependencies outside each tested contract are supplied by
the harness; this is host compatibility evidence, not an NPU/vLLM launch.
"""
import ast
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Sequence
import copy
from dataclasses import dataclass, field, fields, replace
from enum import Enum, IntEnum
import importlib.util
import math
import itertools
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace, MethodType
from functools import cached_property
from contextlib import nullcontext
from typing import NamedTuple, ClassVar, Generic, TypeVar, overload

import pytest
import torch

from reference_paths import VLLM, ASCEND
from oscar_ascend.runtime import AscendRuntimeProvider
from oscar_ascend.integration.runtime_api import OscarReadinessError

ROOT = Path(__file__).resolve().parents[1]


def definitions(path, name, names, namespace, monkeypatch, *, methods=None):
    tree = ast.parse((ROOT / path).read_text())
    chosen = [node for node in tree.body
              if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    for cls, method in methods or ():
        native_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
        chosen.append(next(node for node in native_class.body if isinstance(node, ast.FunctionDef) and node.name == method))
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    code = ast.fix_missing_locations(ast.Module(body=[future, *chosen], type_ignores=[]))
    module = ModuleType(name)
    module.__dict__.update(namespace)
    monkeypatch.setitem(sys.modules, name, module)
    exec(compile(code, str(ROOT / path), "exec"), module.__dict__)
    return module


def load_our_module(name, monkeypatch):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name.replace(".", "/") + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def native_specs(monkeypatch):
    dtype_size = lambda dtype: torch.empty((), dtype=dtype).element_size()
    registry = definitions(
        VLLM + "v1/kv_cache_spec_registry.py", "vllm.v1.kv_cache_spec_registry",
        {"KVCacheSpecMetadata", "KVCacheSpecRegistry"},
        {"dataclass": dataclass, "_REGISTRY_KVCACHESPEC_LIST": {}, "_REGISTRY_ROLE_MANAGERS": {}}, monkeypatch)
    interface = definitions(
        VLLM + "v1/kv_cache_interface.py", "vllm.v1.kv_cache_interface",
        {"KVQuantMode", "get_kv_quant_mode", "KVCacheSpec", "AttentionSpec", "FullAttentionSpec", "MambaSpec",
         "MLAAttentionSpec", "SlidingWindowMLASpec", "HiddenStateCacheSpec", "SlidingWindowSpec",
         "ChunkedLocalAttentionSpec", "CircularBufferSpec", "SparseCacheRole", "KVCacheGroupRole", "KVCacheSpecKind", "EncoderOnlyAttentionSpec",
         "HiSparseHotSpec", "HiSparseResidentSpec", "iter_layer_specs", "compute_layout_strides",
         "compute_layer_kv_cache_shape_bytes", "get_mamba_prefill_checkpoint_position",
         "is_mamba_prefill_checkpoint_valid",
         "UniformTypeKVCacheSpecs", "KVCacheTensor", "KVCacheGroupSpec", "KVCacheConfig"},
        {"dataclass": dataclass, "cdiv": lambda x, y: (x + y - 1) // y, "_DIM_L": 0, "_DIM_B": 1, "field": field, "fields": fields, "replace": replace, "Enum": Enum, "IntEnum": IntEnum,
         "torch": torch, "copy": copy, "prod": math.prod, "Counter": Counter, "get_dtype_size": dtype_size, "cached_property": cached_property,
         "MambaAttentionBackendEnum": SimpleNamespace(MAMBA2="mamba2"),
         "KVCacheSpecRegistry": registry.KVCacheSpecRegistry}, monkeypatch)
    utils = ModuleType("vllm.utils.torch_utils")
    utils.get_dtype_size = dtype_size
    managers = definitions(
        VLLM + "v1/core/single_type_kv_cache_manager.py", "vllm.v1.core.single_type_kv_cache_manager",
        {"SingleTypeKVCacheManager", "FullAttentionManager", "MambaManager", "SlidingWindowManager",
         "get_manager_for_kv_cache_spec"},
        {**interface.__dict__, "__name__": "vllm.v1.core.single_type_kv_cache_manager",
         "ABC": ABC, "abstractmethod": abstractmethod, "defaultdict": defaultdict,
         "cdiv": lambda x, y: (x + y - 1) // y, "itertools": itertools}, monkeypatch)
    ascend_mamba = definitions(
        ASCEND + "patch/platform/patch_mamba_manager.py", "native_mamba_manager_contract",
        {"AscendMambaManager"}, {"MambaManager": managers.MambaManager, "MambaSpec": interface.MambaSpec}, monkeypatch)
    managers.MambaManager = ascend_mamba.AscendMambaManager
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, managers.__name__, managers)
    ours = load_our_module("oscar_ascend.integration.specs", monkeypatch)
    ours.register_oscar_spec()
    registry.KVCacheSpecRegistry.register(interface.MambaSpec, managers.MambaManager, interface.MambaSpec)
    return interface, ours, registry


def test_real_native_spec_conversion_and_registry_preserve_gdn(native_specs):
    interface, ours, registry = native_specs
    full = interface.FullAttentionSpec(block_size=768, num_kv_heads=1, head_size=256,
                                       dtype=torch.bfloat16, page_size_padded=801792)
    gdn = interface.MambaSpec(block_size=768, shapes=((3, 2560), (12, 128, 128)),
                              dtypes=(torch.bfloat16, torch.bfloat16), page_size_padded=801792,
                              num_speculative_blocks=3, mamba_cache_mode="align")
    converted = ours.transform_native_specs({"full": full, "gdn": gdn})
    assert converted["gdn"] is gdn
    spec = converted["full"]
    assert isinstance(spec, interface.FullAttentionSpec)
    assert (spec.block_size, spec.page_size_bytes, spec.real_page_size_bytes) == (2304, 801792, 313344)
    assert registry.KVCacheSpecRegistry.get_uniform_type_base_spec(spec) is ours.OscarFullAttentionSpec
    assert registry.KVCacheSpecRegistry.get_manager_class(spec).__name__ == "FullAttentionManager"
    # Native dataclass operations used by grouping/config transfer retain all
    # external layout fields; no local reimplementation of FullAttentionSpec.
    cloned = copy.deepcopy(spec)
    assert cloned == spec and cloned.layout == spec.layout
    assert ours.OscarFullAttentionSpec.merge([spec, cloned]) == spec


@pytest.mark.parametrize("native_groups", [True, False], indirect=True)
def test_native_kernel_spec_copy_preserves_physical_storage_and_rejects_resizing(native_groups):
    _, ours, _, _, _, groups = native_groups
    physical = groups[0].kv_cache_spec
    original = copy.deepcopy(physical)
    view = physical.copy_with_new_block_size(128)
    assert physical == original and not physical.metadata_block_view
    assert view.block_size == 128 and view.metadata_block_view
    assert view.storage_block_size == physical.block_size
    assert view.layout == physical.layout
    assert view.page_size_bytes == physical.page_size_bytes
    assert view.real_page_size_bytes == physical.real_page_size_bytes
    assert view.native_mamba_cache_mode == physical.native_mamba_cache_mode
    assert copy.deepcopy(view) == view
    assert view.copy_with_new_block_size(128) == view
    assert view.copy_with_new_block_size(physical.block_size) == physical
    # Retain the original allocation guard: a plain dataclass resize is not
    # the explicit metadata-copy seam, and unknown kernel sizes stay errors.
    with pytest.raises(ValueError, match="differs from physical layout"):
        replace(physical, block_size=128)
    with pytest.raises(AssertionError, match="incompatible geometry"):
        ours.OscarFullAttentionSpec.merge([physical, view])
    for size in (0, -128, 256, physical.block_size + 128, 128.0, True):
        with pytest.raises(ValueError, match="unsupported OSCAR metadata block size"):
            physical.copy_with_new_block_size(size)


@pytest.mark.parametrize("native_groups", [True, False], indirect=True)
@pytest.mark.parametrize("kernel_sizes", [[128], None])
def test_real_native_mtp_initialization_creates_metadata_without_resizing_pool(
        native_groups, monkeypatch, kernel_sizes):
    interface, ours, _, _, _, groups = native_groups
    physical = groups[0].kv_cache_spec
    original_groups = copy.deepcopy(groups)
    base = definitions(
        VLLM + "v1/attention/backend.py", "vllm.v1.attention.backend",
        {"AttentionType", "MultipleOf", "AttentionBackend", "AttentionCGSupport", "AttentionMetadataBuilder"},
        {"ABC": ABC, "abstractmethod": abstractmethod, "Enum": Enum, "Generic": Generic,
         "ClassVar": ClassVar, "M": TypeVar("M"), "torch": torch}, monkeypatch)
    backend = load_our_module("oscar_ascend.integration.backend", monkeypatch)
    monkeypatch.setattr(backend, "require_runtime", lambda: SimpleNamespace(config={}))
    utility = definitions(VLLM + "v1/worker/utils.py", "native_attention_group_contract",
                          {"AttentionGroup"}, {"dataclass": dataclass, "field": field,
                          "MLAAttentionSpec": interface.MLAAttentionSpec}, monkeypatch)
    draft_name = groups[0].layer_names[-1]
    layers = {draft_name: SimpleNamespace(get_attn_backend=lambda: backend.OscarAttentionBackend)}
    native = definitions(
        VLLM + "v1/spec_decode/llm_base_proposer.py", "native_mtp_initialize_contract",
        set(), {"AttentionGroup": utility.AttentionGroup,
                "UniformTypeKVCacheSpecs": interface.UniformTypeKVCacheSpecs,
                "AttentionLayerBase": object, "get_layers_from_vllm_config": lambda *_args: layers,
                "logger": logging.getLogger("native-mtp-init-test")}, monkeypatch,
        methods=[("SpecDecodeBaseProposer", "validate_same_kv_cache_group"),
                 ("SpecDecodeBaseProposer", "initialize_attn_backend")])
    config = SimpleNamespace(kv_cache_groups=groups)
    proposer = SimpleNamespace(vllm_config=object(), device="cpu", _draft_attn_layer_names={draft_name})
    proposer.validate_same_kv_cache_group = MethodType(native.validate_same_kv_cache_group, proposer)
    native.initialize_attn_backend(proposer, config, kernel_sizes)
    group = proposer.draft_attn_groups[0]
    builder = group.get_metadata_builder()
    expected_block_size = 128 if kernel_sizes is not None else physical.block_size
    assert proposer.block_size == builder.kv_cache_spec.block_size == expected_block_size
    assert isinstance(builder, backend.OscarMetadataBuilder)
    assert group.kv_cache_spec is physical  # allocation/group identity is preserved
    assert builder.kv_cache_spec.layout == physical.layout
    assert builder.kv_cache_spec.storage_block_size == physical.block_size
    assert groups == original_groups and not physical.metadata_block_view
    # Real AttentionGroup also supports multiple independent builder buffers.
    group.create_metadata_builders(proposer.vllm_config, "cpu", kernel_block_size=128,
                                   num_metadata_builders=2)
    assert len(group.metadata_builders) == 2
    assert group.metadata_builders[0].bindings is not group.metadata_builders[1].bindings
    assert group.kv_cache_spec is physical
    common = SimpleNamespace(query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([physical.block_size + 1], dtype=torch.int32),
        block_table_tensor=torch.arange(44, dtype=torch.int32).reshape(1, 44),
        slot_mapping=torch.tensor([physical.block_size], dtype=torch.int64),
        num_reqs=1, num_actual_tokens=1, num_input_tokens=1, max_query_len=1,
        max_seq_len=0, causal=True)
    metadata = group.get_metadata_builder().build_for_drafting(common, 1)
    assert metadata.draft_index == 1
    assert metadata.block_tables is common.block_table_tensor
    assert metadata.slot_mapping is common.slot_mapping


@pytest.fixture
def native_groups(native_specs, monkeypatch, request):
    interface, ours, registry = native_specs
    prefix = getattr(request, "param", True)
    mode = "align" if prefix else "none"
    page_size = 801792 if prefix else 817152
    functions = {
        "resolve_kv_cache_block_sizes", "get_kv_cache_groups", "is_kv_cache_type_attention_free",
        "is_kv_cache_spec_uniform", "_get_kv_cache_groups_uniform_spec", "_get_kv_cache_groups_uniform_type",
        "resolve_dcp_kv_block_size", "get_uniform_page_size", "_get_per_layer_spec", "_get_kv_cache_bytes_per_block",
        "unify_kv_cache_spec_page_size", "_get_kv_cache_groups_uniform_page_size", "create_kv_cache_group_specs",
        "_pool_bytes_per_block", "_get_packed_kv_cache_groups", "validate_kv_cache_layout", "get_kv_cache_config_from_groups", "may_override_num_blocks",
        "KVCacheBlock", "FreeKVCacheBlockQueue", "BlockHashListWithBlockSize"}
    utils = definitions(
        VLLM + "v1/core/kv_cache_utils.py", "native_grouping_contract", functions,
        {**interface.__dict__, "__name__": "native_grouping_contract", "math": math,
         "defaultdict": defaultdict, "Sequence": Sequence,
         "get_hisparse_kv_cache_groups": lambda *_: None,
         "_get_kv_cache_groups_glm5_next": lambda *_: None,
         "_glm5_next_tensor_layout": lambda *_: None,
         "_annotate_eagle_groups": lambda *_: None,
         "_warn_if_unannotated_eagle_mamba": lambda *_: None, "BlockHash": bytes, "overload": overload,
         "cdiv": lambda x, y: (x + y - 1) // y, "logger": logging.getLogger("native-group-test")}, monkeypatch)
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        cache_config=SimpleNamespace(block_size=768, enable_prefix_caching=prefix, prefix_match_unit=None,
                                     prefix_cache_retention_interval=None,
                                     get_resolved_kv_cache_layout=lambda: SimpleNamespace(
                                         stride_order=(0, 1, 3, 2, 4), is_block_outermost=False),
                                     num_gpu_blocks_override=None, mamba_cache_mode=mode),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None), kv_transfer_config=None)
    full = interface.FullAttentionSpec(block_size=768, num_kv_heads=1, head_size=256,
                                       dtype=torch.bfloat16, page_size_padded=page_size)
    gdn = interface.MambaSpec(block_size=768 if prefix else 262144,
                              shapes=((3 if prefix else 6, 2560), (12, 128, 128)),
                              dtypes=(torch.bfloat16, torch.bfloat16), page_size_padded=page_size,
                              num_speculative_blocks=3, mamba_cache_mode=mode)
    # Match the actual runner's FULL-before-Mamba insertion order. This is
    # essential: uniform detection dispatches merge() on the first spec.
    specs = {f"full.{i}": full for i in range(17)} | {f"gdn.{i}": gdn for i in range(48)}
    converted = ours.transform_native_specs(specs)
    groups = utils.get_kv_cache_groups(config, converted)
    return interface, ours, registry, utils, config, groups


def test_actual_native_grouping_lcm_hashing_and_shared_pool(native_groups):
    interface, ours, registry, utils, config, groups = native_groups
    assert sorted(len(group.layer_names) for group in groups) == [16, 16, 16, 17]
    assert [group.kv_cache_spec.block_size for group in groups] == [2304, 768, 768, 768]
    memory = 17 * 801792 * 100 + 17
    pool_config = utils.get_kv_cache_config_from_groups(config, groups, memory)
    assert pool_config.num_blocks == 100 and len(pool_config.kv_cache_tensors) == len(groups)
    assert utils._pool_bytes_per_block(groups) == 17 * 801792
    # v0.30 describes each group as an alias of the same backing allocation.
    assert [t.layers for t in pool_config.kv_cache_tensors] == [g.layer_names for g in groups]
    assert {(t.offset, t.size) for t in pool_config.kv_cache_tensors} == {(0, 17 * 801792 * 100)}
    assert utils.resolve_kv_cache_block_sizes(pool_config, config) == (2304, 768)
    hashes = utils.BlockHashListWithBlockSize([bytes([i]) for i in range(9)], 768, 2304)
    assert list(hashes) == [bytes([2]), bytes([5]), bytes([8])]  # v0.30 uses the last chained hash in each page


def _native_coordinator(native_groups, monkeypatch):
    interface, ours, registry, utils, config, groups = native_groups
    managers = sys.modules["vllm.v1.core.single_type_kv_cache_manager"]
    pool_types = definitions(
        VLLM + "v1/core/block_pool.py", "native_block_pool_contract",
        {"BlockHashToBlockMap", "BlockPool"},
        {"MEDIUM_GPU": "GPU", "KVCacheBlock": utils.KVCacheBlock, "FreeKVCacheBlockQueue": utils.FreeKVCacheBlockQueue}, monkeypatch)
    ascend_interface = definitions(
        ASCEND + "core/kv_cache_interface.py", "native_ascend_cache_interface",
        {"is_prefix_cacheable"}, {"UniformTypeKVCacheSpecs": interface.UniformTypeKVCacheSpecs}, monkeypatch)
    inherited = definitions(
        VLLM + "v1/core/kv_cache_coordinator.py", "native_coordinator_lifecycle_contract",
        {"SpecGroup"}, {"NamedTuple": NamedTuple, "round_down": lambda n, b: n // b * b},
        monkeypatch, methods=[("HybridKVCacheCoordinator", "cache_blocks"),
                              ("HybridKVCacheCoordinator", "_align_cacheable"),
                              ("KVCacheCoordinator", "get_replay_boundaries"),
                              ("KVCacheCoordinator", "free")])
    hybrid_base = type("NativeHybridLifecycle", (), {
        "cache_blocks": inherited.cache_blocks, "free": inherited.free,
        "get_replay_boundaries": inherited.get_replay_boundaries, "_align_cacheable": inherited._align_cacheable})
    coordinator = definitions(
        ASCEND + "patch/platform/patch_kv_cache_coordinator.py", "native_coordinator_contract",
        {"AscendHybridKVCacheCoordinator", "_manager_spec", "_skips_eagle_block_drop", "_select_kv_token_budget"},
        {**interface.__dict__, "__name__": "native_coordinator_contract", "lcm": math.lcm,
         "HybridKVCacheCoordinator": hybrid_base, "BlockPool": pool_types.BlockPool,
         "get_manager_for_kv_cache_spec": managers.get_manager_for_kv_cache_spec,
         "SpecGroup": inherited.SpecGroup, "is_prefix_cacheable": ascend_interface.is_prefix_cacheable,
         "MambaManager": managers.MambaManager,
         "SlidingWindowManager": managers.SlidingWindowManager, "envs_vllm": SimpleNamespace(),
         "vllm_kv_cache_coordinator": SimpleNamespace()}, monkeypatch)
    page_size = groups[0].kv_cache_spec.page_size_bytes
    pool_config = utils.get_kv_cache_config_from_groups(config, groups, 17 * page_size * 400)
    scheduler_block_size, hash_block_size = utils.resolve_kv_cache_block_sizes(pool_config, config)
    instance = coordinator.AscendHybridKVCacheCoordinator(
        pool_config, max_model_len=262144, use_eagle=True, enable_caching=config.cache_config.enable_prefix_caching,
        enable_kv_cache_events=False, dcp_world_size=1, pcp_world_size=1,
        hash_block_size=hash_block_size, max_in_flight_tokens=16384, scheduler_block_size=scheduler_block_size)
    return instance


def test_actual_ascend_coordinator_initializes_native_managers_for_different_block_sizes(native_groups, monkeypatch):
    managers = sys.modules["vllm.v1.core.single_type_kv_cache_manager"]
    instance = _native_coordinator(native_groups, monkeypatch)
    assert instance.lcm_block_size == 2304 and instance.hash_block_size == 768
    assert [manager.block_size for manager in instance.single_type_managers] == [2304, 768, 768, 768]
    full_manager, *gdn_managers = instance.single_type_managers
    assert type(full_manager) is managers.FullAttentionManager
    assert all(type(manager).__name__ == "AscendMambaManager" for manager in gdn_managers)
    assert all(manager.scheduler_block_size == 2304 for manager in instance.single_type_managers)
    assert all(manager.block_pool is instance.block_pool for manager in instance.single_type_managers)
    allocations = [manager.allocate_new_blocks("request", 4611, 4608) for manager in instance.single_type_managers]
    ids = [[block.block_id for block in blocks] for blocks in allocations]
    assert len(ids[0]) == 3  # ceil((4608 + 3 lookahead)/2304)
    # Actual MambaManager.allocate_new_blocks:1165-1198 inserts null metadata
    # placeholders for historical positions and allocates only the current
    # state plus three speculative states. Null IDs do not own physical bytes.
    active = [[block_id for block_id in group if block_id != 0] for group in ids]
    assert list(map(len, active)) == [3, 4, 4, 4]
    assert len(set(itertools.chain.from_iterable(active))) == sum(map(len, active))
    assert instance.block_pool.null_block.is_null


@pytest.mark.parametrize("native_groups", [False], indirect=True)
def test_uncached_native_groups_allocate_grow_and_release_without_changing_gdn(native_groups, monkeypatch):
    interface, ours, registry, utils, config, groups = native_groups
    instance = _native_coordinator(native_groups, monkeypatch)
    assert not config.cache_config.enable_prefix_caching
    assert config.cache_config.block_size == 768 and config.cache_config.mamba_cache_mode == "none"
    assert [g.kv_cache_spec.block_size for g in groups] == [2816, 262144, 262144, 262144]
    assert instance.lcm_block_size == instance.scheduler_block_size == 2883584
    assert instance.hash_block_size == 2883584  # native resolver, no active prefix hashing
    assert len(instance.kv_cache_config.kv_cache_tensors) == len(groups)
    assert {t.size for t in instance.kv_cache_config.kv_cache_tensors} == {17 * 817152 * 400}
    managers = instance.single_type_managers
    assert all(m.kv_cache_spec is group.kv_cache_spec for m, group in zip(managers, groups))
    assert all(isinstance(m.kv_cache_spec, interface.MambaSpec) and m.mamba_cache_mode == "none"
               for m in managers[1:])
    free_before = instance.block_pool.get_num_free_blocks()
    for main_tokens in (16384, 50000, 262140):
        for manager in managers:
            needed = manager.get_num_blocks_to_allocate("request", main_tokens + 3, [],
                                                        0, 0, main_tokens)
            allocated = manager.allocate_new_blocks("request", main_tokens + 3, main_tokens)
            assert len(allocated) == needed
        ids = [[b.block_id for b in manager.req_to_blocks["request"]] for manager in managers]
        assert len(ids[0]) == math.ceil((main_tokens + 3) / 2816)
        assert list(map(len, ids[1:])) == [4, 4, 4]  # one running state plus three MTP states
        assert 0 not in set(itertools.chain.from_iterable(ids))
        assert len(set(itertools.chain.from_iterable(ids))) == sum(map(len, ids))
    for manager in managers:
        manager.free("request")
    assert instance.block_pool.get_num_free_blocks() == free_before


def test_mamba_cache_mode_survives_spec_copy_and_rejects_mixed_geometry(native_specs):
    interface, ours, _ = native_specs
    gdn = interface.MambaSpec(block_size=262144, shapes=((6, 2560), (12, 128, 128)),
                              dtypes=(torch.bfloat16, torch.bfloat16), page_size_padded=817152,
                              num_speculative_blocks=3, mamba_cache_mode="none")
    full = interface.FullAttentionSpec(block_size=768, num_kv_heads=1, head_size=256,
                                       dtype=torch.bfloat16, page_size_padded=817152)
    converted = ours.transform_native_specs({"full": full, "gdn": gdn})
    assert converted["gdn"] is gdn
    copied = copy.deepcopy(converted["full"])
    assert copied.native_mamba_block_size == 262144 and copied.native_mamba_cache_mode == "none"
    assert copied.layout.block_size == copied.block_size == 2816
    assert ours.OscarFullAttentionSpec.merge([copied, converted["full"]]) == copied
    with pytest.raises(ValueError, match="uniform GDN page geometry"):
        ours.transform_native_specs({"full": full, "gdn": gdn, "mixed": replace(gdn, mamba_cache_mode="align")})


@pytest.mark.parametrize("native_groups", [False], indirect=True)
def test_uncached_native_input_batch_keeps_mamba_slots_and_splits_full_pages(native_groups, monkeypatch):
    interface, ours, registry, utils, config, groups = native_groups
    native = definitions(
        ASCEND + "worker/model_runner_v1.py", "native_batch_reinit_contract",
        set(), {**interface.__dict__, "__name__": "native_batch_reinit_contract",
                "NPUInputBatch": lambda **kwargs: SimpleNamespace(**kwargs)}, monkeypatch,
        methods=[("NPUModelRunner", "may_reinitialize_input_batch")])
    runner = SimpleNamespace(
        pcp_size=1, max_model_len=262144, max_encoder_len=0, max_num_reqs=128,
        max_num_tokens=16384, device="cpu", pin_memory=False, is_pooling_model=False,
        cache_config=config.cache_config, input_batch=SimpleNamespace(logitsprocs=[]),
        model_config=SimpleNamespace(get_vocab_size=lambda: 152064),
        offload_config=SimpleNamespace(uva=SimpleNamespace(cpu_offload_gb=0)),
        parallel_config=SimpleNamespace(cp_kv_cache_interleave_size=1),
        vllm_config=SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3),
                                   parallel_config=config.parallel_config, cache_config=config.cache_config))
    native.may_reinitialize_input_batch(runner, SimpleNamespace(kv_cache_groups=groups), [128, 262144, 262144, 262144])
    assert runner.input_batch.block_sizes == [2816, 262144, 262144, 262144]
    assert runner.input_batch.kernel_block_sizes == [128, 262144, 262144, 262144]
    assert runner.input_batch.max_num_blocks_per_req == [94, 4, 4, 4]


def test_driver_core_discovery_executes_native_property_functions(monkeypatch):
    queried = []
    driver = SimpleNamespace(get_device_properties=lambda index: queried.append(index) or
                             {"num_aicore": 20, "num_vectorcore": 40})
    native = definitions(
        ASCEND + "ops/triton/triton_utils.py",
        "vllm_ascend.ops.triton.triton_utils",
        {"init_device_properties_triton", "get_aicore_num", "get_vectorcore_num"},
        {"torch": torch, "HAS_TRITON": True, "_NUM_AICORE": -1, "_NUM_VECTORCORE": -1,
         "_UB_SIZE_PROPERTY_KEYS": ("ub_size",), "_UB_SIZE_BYTES": -1, "DEFAULT_UB_SIZE_BYTES": 196608,
         "envs": SimpleNamespace(VLLM_ASCEND_ROPE_UB_SIZE_KB=0),
         "triton": SimpleNamespace(runtime=SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(utils=driver))))},
        monkeypatch)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(torch, "device", lambda _device: SimpleNamespace(type="npu", index=0))
    provider = AscendRuntimeProvider({})
    assert provider._device_cube_cores("npu:0") == 20
    assert provider._device_cube_cores("npu:0") == 20
    assert queried == [0]
    assert native.get_aicore_num() == 20
    with pytest.raises(OscarReadinessError, match="exceeds measured"):
        AscendRuntimeProvider({"cube_cores": 24})._device_cube_cores("npu:0")


def test_real_native_metadata_base_builds_capture_then_replay(monkeypatch):
    base = definitions(
        VLLM + "v1/attention/backend.py", "vllm.v1.attention.backend",
        {"AttentionType", "MultipleOf", "AttentionBackend", "AttentionCGSupport", "AttentionMetadataBuilder"},
        {"ABC": ABC, "abstractmethod": abstractmethod, "Enum": Enum, "Generic": Generic,
         "ClassVar": ClassVar, "M": TypeVar("M"), "torch": torch}, monkeypatch)
    backend = load_our_module("oscar_ascend.integration.backend", monkeypatch)
    monkeypatch.setattr(backend, "require_runtime", lambda: SimpleNamespace(config={}))
    builder = backend.OscarMetadataBuilder(object(), ["layer"], object(), torch.device("cpu"))
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        seq_lens=torch.tensor([4, 4], dtype=torch.int32),
        slot_mapping=torch.zeros(8, dtype=torch.int64),
        block_table_tensor=torch.zeros((2, 2052), dtype=torch.int32),
        num_reqs=2, num_actual_tokens=8, num_input_tokens=8, max_query_len=4,
        max_seq_len=262144, causal=True)
    capture = builder.build_for_cudagraph_capture(common)
    assert capture.capture_origin and bool(torch.all(capture.slot_mapping == -1))
    common.slot_mapping.copy_(torch.arange(8))
    common.seq_lens.copy_(torch.tensor([2308, 4612], dtype=torch.int32))
    live = builder.build(0, common)
    assert not live.capture_origin and bool(torch.equal(live.slot_mapping, torch.arange(8)))
    assert builder.get_cudagraph_support(None, None) is base.AttentionCGSupport.UNIFORM_BATCH
    assert builder.kv_cache_spec is not None and builder.layer_names == ["layer"]
    # The first native draft build passes the model as argument three; later
    # draft steps call the native base build_for_drafting method. Both retain
    # device tensors and work with eager draft metadata whose max_seq_len=0.
    draft = copy.copy(common)
    draft.max_seq_len = 0
    draft.slot_mapping = torch.arange(12, dtype=torch.int32)
    draft.seq_lens = common.seq_lens.clone()
    draft.query_start_loc = common.query_start_loc.clone()
    draft.block_table_tensor = common.block_table_tensor.clone()
    draft_builder = backend.OscarMetadataBuilder(object(), ["mtp.layers.0.self_attn.attn"], object(), "cpu")
    first = draft_builder.build(0, draft, object())
    later = draft_builder.build_for_drafting(draft, 1)
    assert first.max_seq_len == later.max_seq_len == 0
    assert first.is_draft and later.is_draft  # First draft has index 0 (#140).
    assert first.draft_index == 0 and later.draft_index == 1
    assert first.slot_mapping.dtype == later.slot_mapping.dtype == torch.int32
    assert backend.OscarAttentionBackend.supports_dtype(torch.bfloat16)
    assert not backend.OscarAttentionBackend.supports_dtype(torch.float16)


def test_native_profile_selects_metadata_none_before_kv_cache_initialization(monkeypatch):
    modes = SimpleNamespace(NONE=object(), FULL=SimpleNamespace(name="FULL"))
    native = definitions(
        ASCEND + "worker/model_runner_v1.py", "native_profile_contract",
        set(), {"CUDAGraphMode": modes, "nullcontext": nullcontext,
                "torch": SimpleNamespace(accelerator=SimpleNamespace(synchronize=lambda: None),
                                         profiler=SimpleNamespace(record_function=lambda _: nullcontext()))}, monkeypatch,
        methods=[("NPUModelRunner", "_should_build_dummy_attn_metadata")])
    predicate = native._should_build_dummy_attn_metadata
    assert not predicate(object(), force_attention=False, is_profile=True, cudagraph_runtime_mode=modes.NONE)
    assert predicate(object(), force_attention=False, is_profile=False, cudagraph_runtime_mode=modes.FULL)


def test_native_mtp_graph_warmup_does_not_enter_real_current_slot_guard(monkeypatch):
    # #142: execute the pinned orchestration unchanged. Its eager warmup
    # precedes capture and has no is_graph_capturing flag, yet Ascend MTP
    # labels both calls ChunkedPrefill and supplies all-negative dummy slots.
    from oscar_ascend import plugin
    from oscar_ascend.integration.current_attention import use_native_current
    from oscar_ascend.integration.dummy_context import is_native_dummy_run
    from oscar_ascend.integration.metadata import from_common

    class AscendAttentionState(Enum):
        ChunkedPrefill = 3

    modes = SimpleNamespace(NONE=object(), FULL=SimpleNamespace(name="FULL"))
    native = definitions(
        VLLM + "v1/worker/gpu_model_runner.py", "native_graph_warmup_contract",
        set(), {"CUDAGraphMode": modes, "nullcontext": nullcontext,
                "torch": SimpleNamespace(accelerator=SimpleNamespace(synchronize=lambda: None),
                                         profiler=SimpleNamespace(record_function=lambda _: nullcontext()))}, monkeypatch,
        methods=[("GPUModelRunner", "_warmup_and_capture")])
    calls = []

    class DummyCommon:
        causal = True
        attn_state = AscendAttentionState.ChunkedPrefill
        query_start_loc = torch.arange(0, 513, 4, dtype=torch.int32)
        seq_lens = torch.full((128,), 4, dtype=torch.int32)
        block_table_tensor = torch.zeros((128, 8), dtype=torch.int32)
        slot_mapping = torch.full((512,), -1, dtype=torch.int64)
        num_reqs, num_actual_tokens, num_input_tokens = 128, 512, 512
        max_query_len, max_seq_len = 4, 4

        @property
        def query_start_loc_cpu(self):
            raise AssertionError("dummy warmup must not prepare native-current CPU lengths")

    class Runner:
        compilation_config = SimpleNamespace(cudagraph_num_of_warmups=1)

        def get_kv_cache_spec(self):
            raise AssertionError("unrelated seam called")

        _allocate_kv_cache_tensors = _reshape_kv_cache_tensors = get_kv_cache_spec

        def _dummy_run(self, num_tokens, **kwargs):
            assert num_tokens == 512 and is_native_dummy_run()
            capture = kwargs.get("is_graph_capturing", False)
            metadata = from_common(DummyCommon(), capture_origin=capture)
            assert metadata.dummy_origin and metadata.current_cumulative is None
            assert not use_native_current(metadata)
            calls.append((capture, kwargs["cudagraph_runtime_mode"]))

    try:
        plugin._patch_runner(SimpleNamespace(NPUModelRunner=Runner))
        native._warmup_and_capture(Runner(),
            SimpleNamespace(num_tokens=512, uniform=True, num_active_loras=0), modes.FULL)
        assert calls == [(False, modes.NONE), (True, modes.FULL)]
        assert not is_native_dummy_run()
    finally:
        plugin.unregister()

    # A real request immediately afterwards must retain native current FIA.
    real = SimpleNamespace(**{name: getattr(DummyCommon, name) for name in (
        "causal", "attn_state", "query_start_loc", "seq_lens", "block_table_tensor",
        "num_reqs", "num_actual_tokens", "num_input_tokens", "max_query_len", "max_seq_len")},
        query_start_loc_cpu=DummyCommon.query_start_loc, slot_mapping=torch.arange(512))
    assert use_native_current(from_common(real))


def test_native_extra_fia_dummy_does_not_require_a_new_physical_request_row():
    from oscar_ascend.integration.metadata import from_common, OscarMetadataError
    common = SimpleNamespace(
        query_start_loc=torch.tensor([0, 4, 7, 8], dtype=torch.int32),
        seq_lens=torch.tensor([100, 200], dtype=torch.int32),
        slot_mapping=torch.tensor([128, 129, 130, 131, 256, 257, 258, -1], dtype=torch.int64),
        block_table_tensor=torch.tensor([[1, 3, 0], [2, 4, 0]], dtype=torch.int32),
        num_reqs=3, num_actual_tokens=7, num_input_tokens=8, max_query_len=4,
        max_seq_len=200, causal=True)
    metadata = from_common(common)
    assert metadata.query_start_loc.data_ptr() == common.query_start_loc.data_ptr()
    assert metadata.query_start_loc.shape == (3,)
    assert torch.equal(metadata.query_start_loc, torch.tensor([0, 4, 7], dtype=torch.int32))
    assert metadata.seq_lens is common.seq_lens and metadata.block_tables is common.block_table_tensor
    assert metadata.slot_mapping is common.slot_mapping and metadata.num_reqs == 2
    common.num_reqs = 4
    with pytest.raises(OscarMetadataError, match="capacity exceeded"):
        from_common(common)


@pytest.mark.parametrize("prefix", [False, True])
def test_aligned_metadata_width_survives_native_spec_copy_and_keeps_gdn(native_specs, prefix):
    interface, ours, registry = native_specs
    mode = "align" if prefix else "none"
    native_block = 768 if prefix else 262144
    page_bytes = 801792 if prefix else 817152
    conv_shape = (3, 2560) if prefix else (6, 2560)
    full = interface.FullAttentionSpec(block_size=128, num_kv_heads=1, head_size=256,
        dtype=torch.bfloat16, page_size_padded=page_bytes)
    gdn = interface.MambaSpec(block_size=native_block, shapes=(conv_shape,(12,128,128)),
        dtypes=(torch.bfloat16,torch.bfloat16),page_size_padded=page_bytes,
        num_speculative_blocks=3,mamba_cache_mode=mode)
    converted=ours.transform_native_specs({"full":full,"gdn":gdn},metadata_bytes=4)
    assert converted["gdn"] is gdn
    physical=converted["full"]; virtual=physical.copy_with_new_block_size(128)
    assert physical.metadata_bytes==virtual.metadata_bytes==4
    assert physical.layout.slot_layout.slot_bytes==144
    assert physical.block_size==(2304 if prefix else 2688)
    assert virtual.layout==physical.layout and virtual.storage_block_size==physical.block_size
    assert physical.page_size_bytes==gdn.page_size_bytes
    assert ours.OscarFullAttentionSpec.merge([physical,copy.deepcopy(physical)])==physical
    with pytest.raises(AssertionError):
        ours.OscarFullAttentionSpec.merge([physical,ours.transform_native_specs({"full":full,"gdn":gdn})["full"]])
