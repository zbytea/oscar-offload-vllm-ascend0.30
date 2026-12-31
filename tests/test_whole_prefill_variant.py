"""Serving preserves the selected token budget and native scheduler."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from tools.serving_variants import variant_config
from tools.target_cli import serve_argv


def configuration():
    target = Path(__file__).resolve().parents[1] / "configs/target.json"
    return json.loads(target.read_text())


@pytest.mark.parametrize("flag", ["experimental_whole_prefill", "experimental_bounded_whole_prefill"])
@pytest.mark.parametrize("variant", [None, "candidate", "baseline", "native"])
def test_retired_whole_prefill_flags_cannot_install_a_scheduler(flag, variant):
    original = configuration()
    original[flag] = True
    snapshot = deepcopy(original)
    selected = variant_config(original, variant)
    assert selected[flag] is False
    assert selected["max_num_batched_tokens"] == original["max_num_batched_tokens"]
    assert variant_config(selected, variant) == selected
    assert "scheduler_cls" not in selected
    assert "--scheduler-cls" not in serve_argv(selected)
    assert original == snapshot


def test_explicit_other_scheduler_not_overwritten():
    config = configuration()
    config["scheduler_cls"] = "user.CustomScheduler"
    with pytest.raises(ValueError, match="conflicts"):
        variant_config(config, "candidate")
