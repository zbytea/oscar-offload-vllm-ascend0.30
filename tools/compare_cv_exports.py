"""Attribute normalized kernel time differences in two existing single-rank exports.

The first input dimension is a size proxy. It does not identify decode.
Missing shapes stay separate. All device times are summed, not critical path.
"""
import argparse
from collections import defaultdict
import csv
import gzip
import math
from pathlib import Path
import re
import sys


COMM = re.compile(r'hccl|hcom|all[_ ]?(?:reduce|gather|toall)|reduce[_ ]?scatter|broadcast', re.I)
SCALE = {'durationus': 1e6, 'durationns': 1e9, 'durationms': 1e3, 'durations': 1., 'taskdurationus': 1e6}


def bucket(shape):
    match = re.match(r"""^[\s\[("']*(\d+)(?=[\s,"';)\]x]|$)""", shape or '')
    if not match or int(match[1]) == 0:
        return 'unknown'
    m = int(match[1])
    return 'small' if m < 1024 else ('medium' if m < 16384 else 'large')


def read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    stats = defaultdict(lambda: [0, 0.])
    devices = set()
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as f:
        header = f.readline()
        f.seek(0)
        reader = csv.DictReader(f, delimiter='\t' if header.count('\t') > header.count(',') else ',')
        columns = {re.sub('[^a-z0-9]', '', k.lower().replace('μ', 'u').replace('µ', 'u')): k
                   for k in reader.fieldnames or []}

        def pick(*names):
            return next((columns[key] for key in names if key in columns), None)

        kernel = pick('name', 'kernelname', 'opname', 'taskname')
        shapes = pick('inputshapes', 'inputshape')
        dev, task = pick('deviceid'), pick('tasktype', 'type')
        dur = next((key for key in SCALE if key in columns), None)
        if not (dur and shapes and kernel):
            raise ValueError(f'{path} requires Name, Duration and Input Shapes')
        for row in reader:
            raw = (row.get(columns[dur]) or '').strip()
            try:
                dt = float(raw.replace(',', '')) / SCALE[dur]
                if not (math.isfinite(dt) and dt >= 0):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f'{path} line {reader.line_num} invalid duration {raw!r}') from exc
            if dev and row.get(dev):
                devices.add(row[dev].strip())
                if len(devices) > 1:
                    raise ValueError(f'{path} contains multiple devices, provide a single rank per file')
            name = (row.get(kernel) or '').strip() or '(missing)'
            typ = (row.get(task) or '') if task else ''
            group = 'comm_candidate' if COMM.search(typ + ' ' + name) else bucket(row.get(shapes))
            record = stats[group, name]
            record[0] += 1
            record[1] += dt
    return stats


def compare(candidate, control, ratio):
    keys = set(candidate) | set(control)
    for group in ('small', 'medium', 'large', 'unknown', 'comm_candidate'):
        rows = []
        for key in keys:
            if key[0] != group:
                continue
            n, t = candidate.get(key, (0, 0.))
            m, u = control.get(key, (0, 0.))
            delta = t - u * ratio
            # Use reference mean cost to price volume, then residual cost on
            # candidate volume. Do not infer a reference mean for new kernels.
            volume = (n - m * ratio) * u / m if n and m else None
            rows.append((group, key[1], n, m, t, u, delta, volume,
                         delta - volume if volume is not None else None))
        yield from sorted(rows, key=lambda r: (-r[6], r[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('control', type=Path)
    parser.add_argument('--requests', type=int, nargs=2, required=True, metavar=('CANDIDATE', 'CONTROL'))
    args = parser.parse_args(argv)
    if min(args.requests) < 1:
        parser.error('positive request counts required')
    ratio = args.requests[0] / args.requests[1]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(('bucket', 'kernel', 'candidate_calls', 'control_calls', 'candidate_s',
                     'control_s', 'delta_s', 'volume_delta_s', 'mean_cost_delta_s'))
    writer.writerows(compare(read(args.candidate), read(args.control), ratio))


if __name__ == '__main__':
    main()
