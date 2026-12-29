"""Verify v0.30 Ascend owns warm-prefill classification and MTP dispatch."""
from dataclasses import dataclass
from enum import Enum
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from reference_paths import ASCEND
from oscar_ascend import plugin
from oscar_ascend.integration.runtime_api import clear_runtime, install_runtime
from test_plugin import Provider, runner_module
from test_runtime_native import definitions


class Mode(Enum):
    NONE = 0
    FULL = 1


@dataclass
class Descriptor:
    num_tokens: int
    num_reqs: int | None = None


@pytest.fixture(autouse=True)
def clean_plugin():
    plugin.unregister()
    clear_runtime()
    yield
    plugin.unregister()
    clear_runtime()


def _native_modules(monkeypatch):
    runner_native = definitions(
        ASCEND + "worker/model_runner_v1.py",
        "native_prefill_dispatch_contract", set(),
        {"np": SimpleNamespace(all=lambda values: bool(values.all())),
         "is_pd_decode_recompute_scheduler_enabled": lambda config: False,
         "CUDAGraphMode": Mode, "BatchDescriptor": Descriptor,
         "enable_sp": lambda config: False}, monkeypatch,
        methods=[("NPUModelRunner", "_determine_batch_execution_and_padding"),
                 ("NPUModelRunner", "_reshape_kv_cache_tensors")])
    runner_mod = runner_module()
    runner_mod.NPUModelRunner._determine_batch_execution_and_padding = (
        runner_native._determine_batch_execution_and_padding)
    runner_mod.NPUModelRunner._reshape_kv_cache_tensors = runner_native._reshape_kv_cache_tensors
    builder_mod = definitions(
        ASCEND + "ops/gdn_attn_builder.py", "vllm_ascend.ops.gdn_attn_builder",
        {"_stable_argsort_for_npu"}, {"torch": torch}, monkeypatch,
        methods=[("AscendGDNAttentionMetadataBuilder", "build")])
    builder_mod.AscendGDNAttentionMetadataBuilder = type(
        "AscendGDNAttentionMetadataBuilder", (), {"build": builder_mod.build})
    for module in (runner_mod, builder_mod):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return runner_mod, builder_mod


def _runner(cls, *, prefix=False, mode="none", computed=(32764, 32768)):
    runner = cls()
    cache = SimpleNamespace(enable_prefix_caching=prefix, mamba_cache_mode=mode)
    parallel = SimpleNamespace(data_parallel_size=1, tensor_parallel_size=4)
    spec = SimpleNamespace(method="mtp", num_speculative_tokens=3)
    runner.cache_config = cache
    runner.speculative_config = spec
    runner.vllm_config = SimpleNamespace(
        cache_config=cache, speculative_config=spec, parallel_config=parallel,
        observability_config=SimpleNamespace(cudagraph_metrics=False))
    runner.model_config = SimpleNamespace(is_encoder_decoder=False, is_hybrid=True)
    runner.use_dcp = False
    runner.vllm_config.kv_transfer_config = None
    runner.uniform_decode_query_len = 4
    runner._pad_for_sequence_parallelism = lambda tokens: tokens
    runner.input_batch = SimpleNamespace(
        num_computed_tokens_cpu=torch.tensor(computed),
        num_prompt_tokens=torch.tensor([32768, 32768]),
        num_prompt_tokens_cpu=torch.tensor([32768, 32768]),
        req_ids=["prefill", "decode"], lora_id_to_lora_request={})
    runner.requests = {name: SimpleNamespace(num_prompt_tokens=32768)
                       for name in runner.input_batch.req_ids}
    calls = []

    def dispatch(**kwargs):
        calls.append(kwargs)
        return (Mode.FULL if kwargs["uniform_decode"] else Mode.NONE,
                Descriptor(kwargs["num_tokens"]))

    runner.cudagraph_dispatcher = SimpleNamespace(dispatch=dispatch)
    return runner, calls


def _invoke(runner, *, positional=False, **extra):
    fn = runner._determine_batch_execution_and_padding
    if positional:
        return fn(8, 2, torch.tensor([4, 4]), 4, False, False, False, **extra)
    return fn(num_tokens=8, num_reqs=2, num_scheduled_tokens_np=torch.tensor([4, 4]),
              max_num_scheduled_tokens=4, use_cascade_attn=False, **extra)


def _register(monkeypatch):
    provider = Provider()
    provider.config = {"enable_prefix_caching": False}
    install_runtime(provider)
    monkeypatch.setenv("OSCAR_ENABLED", "1")
    plugin.register()


@pytest.mark.parametrize("positional", [False, True])
@pytest.mark.parametrize("prefix,cache_mode", [(False, "none"), (True, "align"), (True, "none")])
def test_native_dispatch_preserves_prompt_then_decode(monkeypatch, positional, prefix, cache_mode):
    runner_mod, _ = _native_modules(monkeypatch)
    runner, calls = _runner(runner_mod.NPUModelRunner, prefix=prefix, mode=cache_mode)
    assert _invoke(runner, positional=positional)[0] is Mode.NONE
    _register(monkeypatch)
    assert _invoke(runner, positional=positional)[0] is Mode.NONE
    assert [call["uniform_decode"] for call in calls] == [False, False]
    assert _invoke(runner, force_uniform_decode=True)[0] is Mode.FULL
    runner.input_batch.num_computed_tokens_cpu[0] = 32768
    assert _invoke(runner, positional=positional)[0] is Mode.FULL
    assert calls[-1]["uniform_decode"] is True
    assert runner.speculative_config.num_speculative_tokens == 3


def test_registration_leaves_native_prefill_and_gdn_classification_unchanged(monkeypatch):
    runner_mod, builder_mod = _native_modules(monkeypatch)

    def descriptors():
        return (runner_mod.NPUModelRunner._determine_batch_execution_and_padding,
                builder_mod.AscendGDNAttentionMetadataBuilder.build,
                builder_mod._stable_argsort_for_npu)

    original = descriptors()
    _register(monkeypatch)
    assert descriptors() == original
    plugin.register()
    assert descriptors() == original
    plugin.unregister()
    assert descriptors() == original


def test_new_deferred_hooks_keep_registration_lightweight():
    script = """
import os, sys, json
os.environ['OSCAR_ENABLED'] = '1'
before = set(sys.modules)
from oscar_ascend.plugin import register, unregister
register()
print(json.dumps(sorted(x for x in set(sys.modules) - before
    if x.split('.')[0] in {'torch', 'torch_npu', 'vllm', 'vllm_ascend'})))
unregister()
"""
    assert json.loads(subprocess.check_output([sys.executable, "-c", script], text=True)) == []
