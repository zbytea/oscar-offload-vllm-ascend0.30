"""Host-side GDN prefill decisions for live speculative decode batches."""
from types import SimpleNamespace

import pytest
import torch

from oscar_ascend.integration.prefill_state_contract import force_prefill_eager


def _owner(*, apc=False, mode="none", method="mtp"):
    cache = SimpleNamespace(enable_prefix_caching=apc, mamba_cache_mode=mode)
    speculative = SimpleNamespace(method=method, num_speculative_tokens=3)
    return SimpleNamespace(vllm_config=SimpleNamespace(cache_config=cache,
        speculative_config=speculative), cache_config=cache,
        speculative_config=speculative, num_spec_tokens=3, num_spec=3)


@pytest.mark.parametrize("computed,prompts,scheduled,max_tokens,uniform,expected", [
    ([32764, 32800], [32768, 32768], [4, 4], 4, None, True),
    ([0, 32800], [32768, 32768], [4, 4], 4, None, False),
    ([32768, 32800], [32768, 32768], [4, 4], 4, None, False),
    ([32764, 32800], [32768, 32768], [3, 4], 4, None, False),
    ([32764, 32800], [32768, 32768], [4, 16], 16, None, False),
    ([32764, 32800], [32768, 32768], [4, 4], 4, True, False),
])
@pytest.mark.parametrize("mode", ["none", "align"])
def test_only_live_prefill_four_token_step_requires_eager(
        computed, prompts, scheduled, max_tokens, uniform, expected, mode):
    runner = _owner(mode=mode)
    runner.input_batch = SimpleNamespace(num_reqs=2,
        num_computed_tokens_cpu=torch.tensor(computed),
        num_prompt_tokens=torch.tensor(prompts))
    assert force_prefill_eager(runner, 2, torch.tensor(scheduled), max_tokens, uniform) is expected
    runner.cache_config.enable_prefix_caching = True
    assert force_prefill_eager(runner, 2, torch.tensor(scheduled), max_tokens, uniform) is expected


@pytest.mark.parametrize("mode", ["none", "align"])
@pytest.mark.parametrize("drafts", [1, 2, 3, 7])
def test_prefill_contract_uses_speculation_protocol_width_not_input_length(mode, drafts):
    width = drafts + 1
    owner = _owner(apc=True, mode=mode)
    owner.num_spec = drafts
    owner.speculative_config.num_speculative_tokens = drafts
    owner.input_batch = SimpleNamespace(num_computed_tokens_cpu=torch.tensor([32768 - width, 32900]),
                                       num_prompt_tokens=torch.tensor([32768, 32768]))
    assert force_prefill_eager(owner, 2, torch.tensor([width, width]), width)
    owner.input_batch.num_computed_tokens_cpu[0] = 32768
    assert not force_prefill_eager(owner, 2, torch.tensor([width, width]), width)
