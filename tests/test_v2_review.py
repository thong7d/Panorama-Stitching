"""Regression nghiệm thu V2; không thay thế CUDA execution/sanitizer.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: Python unittest/tempfile; NumPy/Pillow APIs.
AI assistance: OpenAI Codex hỗ trợ review và tạo fixture fail-closed.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_cpu_gpu as validator
from scripts import benchmark_final as benchmark
from tests.test_scripts import _valid_metrics, _write_rgba


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        for version, parent in [('V0', 'None'), ('V1', 'V0'), ('V2', 'V1')]:
            folder = self.root/version
            folder.mkdir()
            data = _valid_metrics(version, parent)
            (folder/'site2_outdoor-small.json').write_text(json.dumps(data))
            _write_rgba(folder/'site2_outdoor-small.png', data['panorama_width'], data['panorama_height'])

    def tearDown(self):
        self.directory.cleanup()

    def test_success_fixture(self):
        result = validator.compare_dirs(self.root/'V0', self.root/'V2', gt_path=None)
        self.assertEqual(result['overall'], 'PASS')

    def test_both_failure_is_not_correctness_pass(self):
        for version, parent in [('V0', 'None'), ('V2', 'V1')]:
            path = self.root/version/'site2_outdoor-small.json'
            path.write_text(json.dumps(_valid_metrics(version, parent, status='FAILURE')))
        result = validator.compare_dirs(self.root/'V0', self.root/'V2', gt_path=None)
        self.assertEqual(result['overall'], 'NOT_RUN')

    def test_missing_synthetic_gt_is_fail(self):
        for version in ('V0', 'V2'):
            for suffix in ('json', 'png'):
                old = self.root/version/f'site2_outdoor-small.{suffix}'
                old.rename(old.with_name(f'synthetic-small.{suffix}'))
        result = validator.compare_dirs(self.root/'V0', self.root/'V2', gt_path=None)
        self.assertEqual(result['overall'], 'FAIL')

    def test_requested_parent_must_exist(self):
        (self.root/'V1/site2_outdoor-small.json').unlink()
        result = validator.compare_dirs(self.root/'V0', self.root/'V2', reference_dir=self.root/'V1', gt_path=None)
        self.assertEqual(result['overall'], 'FAIL')

    def test_parent_disagreement_is_fail(self):
        path = self.root/'V1/site2_outdoor-small.json'
        data = json.loads(path.read_text())
        data['homography_a_to_b'][2] += 100
        path.write_text(json.dumps(data))
        result = validator.compare_dirs(self.root/'V0', self.root/'V2', reference_dir=self.root/'V1', gt_path=None)
        self.assertEqual(result['overall'], 'FAIL')

    def test_malformed_metrics_do_not_crash_aggregate(self):
        rows = benchmark.aggregate({('x', 'small', 2): {
            'data': {'version': 'V2'}, 'rec': {'verdict': 'FAIL'}, 'per_runs': []}}, {})
        self.assertEqual(rows[0]['exec_verdict'], 'FAIL')
        self.assertIsNone(rows[0]['speedup_vs_v0'])

    def test_singular_h_rejected(self):
        with self.assertRaises(ValueError):
            validator.homography_from_json({'homography_a_to_b': [1, 0, 0, 0, 0, 0, 0, 0, 1]})

    def test_rgb_cannot_fake_validity_mask(self):
        from PIL import Image
        image = self.root/'rgb.png'
        Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(image)
        with self.assertRaises(ValueError):
            validator.load_rgba(image)

    def _run_config_with_stdout(self, stdout):
        dataset = self.root/'dataset/site2_outdoor'
        dataset.mkdir(parents=True, exist_ok=True)
        for side in ('left', 'right'):
            (dataset/f'{side}_small.jpg').touch()
        def run(cmd, **kwargs):
            data = _valid_metrics('V2', 'V1', runs=2)
            Path(cmd[-1]).write_text(json.dumps(data))
            _write_rgba(Path(cmd[3]), data['panorama_width'], data['panorama_height'])
            return SimpleNamespace(stdout=stdout, stderr='', returncode=0)
        with patch.object(benchmark.subprocess, 'run', side_effect=run):
            rec, _, _ = benchmark.run_config(self.root/'fake.exe', self.root/'dataset', self.root/'output',
                                              'site2_outdoor', 'small', 2, 2, 10, {})
        return rec

    def test_duplicate_run_indices_rejected(self):
        record = self._run_config_with_stdout('[V2 Run 1/2] S1: 1 | SUCCESS\n[V2 Run 1/2] S1: 1 | SUCCESS')
        self.assertEqual(record['verdict'], 'FAIL')
        self.assertTrue(any('indices' in x for x in record['checks']))

    def test_wrong_raw_version_rejected(self):
        record = self._run_config_with_stdout('[V1 Run 1/2] S1: 1 | SUCCESS\n[V1 Run 2/2] S1: 1 | SUCCESS')
        self.assertEqual(record['verdict'], 'FAIL')
        self.assertTrue(any('version/runs_declared' in x for x in record['checks']))


if __name__ == '__main__':
    unittest.main()
