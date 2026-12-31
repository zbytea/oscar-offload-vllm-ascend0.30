"""The direct and observed launchers must agree on the deployed preset."""
import json
from pathlib import Path
import pytest
from tools import install_serve, observe_serve
from tools.target_cli import serve_argv

ROOT = Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('entry', [install_serve.main, observe_serve.main])
def test_candidate_one_key_has_explicit_stable_policy(entry, capsys):
    assert entry(['--variant', 'candidate', '--plan']) == 0
    plan = json.loads(capsys.readouterr().out)
    argv = plan['vllm_argv']
    assert '--enable-prefix-caching' in argv
    assert '--no-enable-prefix-caching' not in argv
    transfer = json.loads(argv[argv.index('--kv-transfer-config') + 1])
    assert transfer['kv_role'] == 'kv_both'
    assert argv[argv.index('--max-num-batched-tokens') + 1] == '16384'
    assert '--scheduler-cls' not in argv
    assert '--enforce-eager' not in argv
    selected = plan['runtime_selection']
    assert selected['token_budget_source'] == 'explicit'
    assert selected['max_num_batched_tokens'] == 16384
    assert selected['prefix_caching'] is True
    assert selected['kv_offload'] == transfer['kv_connector_extra_config']
    assert selected['kv_offload']['enabled'] is True
    assert selected['optimizations']['mdl_decode'] is True
    assert selected['optimizations']['c4_member_pipeline'] is True


def test_explicit_native_override_and_rear_cards(capsys):
    assert install_serve.main(['--variant', 'candidate', '--rear-cards', '--native-token-budget', '--plan']) == 0
    plan = json.loads(capsys.readouterr().out)
    assert '--max-num-batched-tokens' not in plan['vllm_argv']
    assert plan['target_devices'] == [4, 5, 6, 7]
    assert plan['port'] == 7878
    assert '--enable-prefix-caching' in plan['vllm_argv']
    assert '--kv-transfer-config' in plan['vllm_argv']


@pytest.mark.parametrize('entry', [install_serve.main, observe_serve.main])
def test_explicit_prefix_and_offload_opt_out_keeps_token_budget(entry, capsys):
    assert entry(['--variant', 'candidate', '--no-enable-prefix-caching',
                  '--no-kv-offload', '--plan']) == 0
    plan = json.loads(capsys.readouterr().out)
    argv = plan['vllm_argv']
    assert '--no-enable-prefix-caching' in argv
    assert '--enable-prefix-caching' not in argv
    assert '--kv-transfer-config' not in argv
    assert argv[argv.index('--max-num-batched-tokens') + 1] == '16384'
    assert plan['runtime_selection']['prefix_caching'] is False
    assert plan['runtime_selection']['kv_offload'] is None


@pytest.mark.parametrize('budget', [0, -1, True, '16384', None])
def test_invalid_explicit_budget_is_rejected(budget):
    config = json.loads((ROOT / 'configs/target.json').read_text())
    config['max_num_batched_tokens'] = budget
    with pytest.raises(ValueError):
        serve_argv(config)
