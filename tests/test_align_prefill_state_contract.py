"""Check warm prompt tails through v0.30's native scheduler and graph dispatcher.

Ascend classifies these through native prompt lengths. Mixed GDN state index
selection is covered by test_v030_runtime_hooks using the release builder.
"""
from types import SimpleNamespace as NS

import pytest
import torch

from oscar_ascend import plugin
from oscar_ascend.integration.prefix_checkpoint import split_prefix_checkpoint
from oscar_ascend.integration.runtime_api import clear_runtime
from test_prefix_checkpoint_retention import _setup, _advance
from test_prefill_state_contract_hooks import _native_modules, _register, _runner, Mode


@pytest.fixture(autouse=True)
def plugin_cleanup():
    plugin.unregister()
    clear_runtime()
    yield
    plugin.unregister()
    clear_runtime()


def tail_schedule(scheduler, native_split, prompt, *, hit=0):
    request = NS(request_id="tail", num_prompt_tokens=prompt, num_tokens=prompt,
                 num_computed_tokens=hit, has_encoder_inputs=False, shared_prefix_boundary=0)
    trace = []
    while request.num_computed_tokens < prompt:
        proposed = min(16384, prompt - request.num_computed_tokens)
        planned = split_prefix_checkpoint(scheduler, request, proposed)
        count = native_split(scheduler, request, proposed if planned is None else planned)
        assert 0 < count <= proposed
        trace.append(count)
        request.num_computed_tokens += count
    return trace


@pytest.mark.parametrize("prompt", [772, 4612, 19972, 32260, 65284])
def test_align_native_scheduler_can_leave_warm_four_token_prompt_tail(monkeypatch, prompt):
    _, scheduler, native_split, _, _ = _setup(monkeypatch, 200, "control")
    trace = tail_schedule(scheduler, native_split, prompt)
    assert trace[-1] == 4
    assert sum(trace[:-1]) == prompt - 4


def test_actual_prefix_hit_can_also_reach_warm_four_tail(monkeypatch):
    cache, scheduler, native_split, _, _ = _setup(monkeypatch, 200, "lease")
    prompt = 4612
    req = NS(request_id="cached", num_prompt_tokens=prompt, num_tokens=prompt,
             num_computed_tokens=0, shared_prefix_boundary=0,
             block_hashes=[i.to_bytes(8, "big") for i in range(prompt // cache.hash_block_size)])
    for count in tail_schedule(scheduler, native_split, prompt):
        cache.new_step_starts()
        _advance(cache, req, count, count)
    cache.new_step_starts()
    blocks, hit, uncached = cache.find_longest_cache_hit(req.block_hashes, prompt - 1)
    assert (hit, uncached) == (4608, 0)
    cache.allocate_new_computed_blocks("repeat", blocks, hit, 0)
    assert tail_schedule(scheduler, native_split, prompt, hit=hit) == [4]
    assert cache.single_type_managers[0].req_to_blocks["repeat"][0] is blocks[0][0]
    cache.free("repeat")
    cache.free("cached")
    assert cache.block_pool.get_num_free_blocks() == 199


@pytest.mark.parametrize("other_length", [4, 512, 8192])
def test_align_warm_prefill_preserves_mixed_dispatch_and_resumes_decode(monkeypatch, other_length):
    runner_mod, _ = _native_modules(monkeypatch)
    runner, calls = _runner(runner_mod.NPUModelRunner, prefix=True, mode="align",
                            computed=(4608, 6000))
    runner.input_batch.num_prompt_tokens[:] = torch.tensor(
        [4612, 6000 + (other_length if other_length > 4 else 0)])
    runner.input_batch.num_prompt_tokens_cpu[:] = runner.input_batch.num_prompt_tokens
    scheduled = torch.tensor([4, other_length])

    def execute():
        return runner._determine_batch_execution_and_padding(
            num_tokens=4 + other_length, num_reqs=2, num_scheduled_tokens_np=scheduled,
            max_num_scheduled_tokens=other_length, use_cascade_attn=False)

    assert execute()[0] is Mode.NONE
    _register(monkeypatch)
    assert execute()[0] is Mode.NONE
    assert [call["uniform_decode"] for call in calls] == [False, False]
    if other_length == 4:
        runner.input_batch.num_computed_tokens_cpu[0] = 4612
        assert execute()[0] is Mode.FULL
