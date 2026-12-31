"""Compare serving prefill kernels to the in-tree V4 control on one real NPU.

Both paths consume the same prepared tasks. Event intervals cover CV only,
excluding fixture creation, host copies, validation, preparation and the merge.
"""
import argparse
import json
import math
import statistics

from oscar_ascend.ops.cv_dispatch import CLUSTER_PERF_CV_MAP, cluster_optimization_mask
from . import probe_history_reuse as reuse
from . import probe_official_attention as official
from .serving_variants import variant_config


def plan():
    config = variant_config({}, 'candidate')
    selected = official.operators_for_config(config)
    return [
        dict(family=family, query=query, history=16384,
             control=CLUSTER_PERF_CV_MAP[official.OPERATORS[family]],
             serving=selected[family], mask=cluster_optimization_mask(config),
             lazy=config['experimental_cluster_lazy_acc_init'])
        for family, query in [('c4', 513), ('c16', 8192), ('c16', 16384)]
    ]


def check_stats(row, cores, stats):
    members = 4 if row['family'] == 'c4' else 16
    clusters = row['query'] // (21 * members)
    expected = clusters
    if members == 16 and clusters >= cores:
        tail = clusters % cores
        if 4 * tail <= cores:
            expected += 3 * tail
        elif 2 * tail <= cores:
            expected += tail
    actual, covered = stats
    if actual != expected or covered != clusters * members:
        raise RuntimeError(f'Unexpected schedule {stats}, expected {(expected, clusters * members)}. '
                           'Check the installed AscendC build and restart the process.')


def run_case(torch, ops, device, cores, case, repeats):
    from .official_fixture import make_fixture
    spec = reuse.Shape('explore_' + str(case['query']), (case['query'],), (case['history'],),
                       256, 1, 1, True, recent_tokens=256)
    fixture = make_fixture(torch, spec)
    tensors = {k: v.to(device) for k, v in fixture['cpu'].items()}
    buffers = official.allocate(torch, fixture, device, cores, case['family'])
    task_info = official.prepare(torch, ops, tensors, fixture, buffers)
    reference = None
    roles = ('control', 'serving')
    elapsed = {name: [] for name in roles}
    stream = torch.npu.current_stream()
    stats = {}
    for i in range(repeats + 1):
        for role in (roles if i % 2 == 0 else roles[::-1]):
            reuse._poison(torch, buffers)
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record(stream)
            official.launch(ops, case['family'], tensors, fixture, buffers, cores,
                            dequant_mode=0, merge=False, operator=case[role],
                            optimization_mask=case['mask'], lazy_acc_init=case['lazy'])
            end.record(stream)
            end.synchronize()
            if i:
                ms = float(begin.elapsed_time(end))
                if not math.isfinite(ms) or ms <= 0:
                    raise RuntimeError('Invalid device event duration')
                elapsed[role].append(ms)
            reuse._check_status(torch, buffers, invalid=False)
            if reference is None:
                reference = reuse._snapshot(buffers)
            else:
                reuse._assert_same_bits(torch, reference, buffers, role)
            stats[role] = buffers['cluster_stats'].cpu().sum(dim=0)[:2].tolist()
            if role == 'serving':
                check_stats(case, cores, stats[role])
    return dict(**case, cores=cores, **task_info, partial_lse_status_bitwise=True,
                clusters_and_members=stats, cv_event_ms=elapsed,
                median_ms={name: statistics.median(samples) for name, samples in elapsed.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true', help='Show operators and cases without device access')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('at least one measured repeat required')
    cases = plan()
    if args.plan:
        print(json.dumps(cases, indent=2))
        return
    torch = official.require_real_npu()
    torch.npu.set_device(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    from oscar_ascend.ops.loader import require_capabilities
    require_capabilities({official.PREPARE, 'status_guard_final'} |
                         {row[key] for row in cases for key in ('control', 'serving')})
    cores = reuse._core_count(torch, {})
    for case in cases:
        result = run_case(torch, torch.ops.oscar_ascend_ops, torch.device('npu:0'), cores, case, args.repeats)
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
