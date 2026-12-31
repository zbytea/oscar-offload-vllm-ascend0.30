import csv
import gzip

import pytest

from tools import compare_cv_exports as exports


def test_export_delta_by_shape_and_name(tmp_path, capsys):
    new, old = tmp_path / 'a.csv.gz', tmp_path / 'b.csv'
    for path, opener in ((new, gzip.open), (old, open)):
        with opener(path, 'wt', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Name', 'Input Shapes', 'Duration (μs)', 'Device_ID'])
            writer.writerow(['decode_33', '32,1;2', 300 if path == new else 80, 1])
            writer.writerow(['prefill', '[16384,22]', 20, 1])
            writer.writerow(['HcomAllGather', '64,1', 30, 1])
            writer.writerow(['other', '[];[128,1]', 30, 1])
            if path == new:
                writer.writerow(['decode', '128,1', 14, 1])
    exports.main([str(new), str(old), '--requests', '60', '30'])
    rows = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [r['bucket'] for r in rows] == ['small', 'small', 'large', 'unknown', 'comm_candidate']
    assert rows[0]['kernel'] == 'decode_33'
    assert float(rows[0]['delta_s']) == pytest.approx(140e-6)
    assert float(rows[0]['volume_delta_s']) == pytest.approx(-80e-6)
    assert float(rows[0]['mean_cost_delta_s']) == pytest.approx(220e-6)
    assert rows[1]['mean_cost_delta_s'] == ''
    assert exports.bucket('1024,3') == 'medium'
    assert exports.bucket('-1,32') == 'unknown'


def test_reject_merged_devices(tmp_path):
    path = tmp_path / 'details.csv'
    path.write_text('Name,Input Shapes,Duration(ns),Device ID\na,3,1,0\nb,4,3,1\n')
    with pytest.raises(ValueError, match='multiple devices'):
        exports.read(path)
