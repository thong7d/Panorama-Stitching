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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import validate_cpu_gpu as validator
from scripts import benchmark_final as benchmark
from test_scripts import _valid_metrics, _write_rgba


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

    def _structured_run(self, index=1):
        return {'version':'V2', 'run_index':index, 'runs':2, 'warmup':False,
                'timing_ms':{key:1.0 for key in benchmark.TIMING_KEYS if key!='setup'},
                'status':'SUCCESS', 'keypoints_a':100, 'keypoints_b':100,
                'matches':50, 'inliers':40, 'transform_model':'homography',
                'homography_a_to_b':[1,0,0,0,1,0,0,0,1],
                'transfer_bytes':{'h2d':100,'control':20,'d2h':100}, 'cuda_errors':0}

    def test_structured_runs_preferred_without_double_counting(self):
        stdout='[V2 Run 1/2] S1: 1 | SUCCESS\n'
        stdout+='\n'.join('[RAW_RUN] '+json.dumps(self._structured_run(i)) for i in (1,2))
        parsed=benchmark.parse_run_lines(stdout)
        self.assertEqual(len(parsed),2)
        self.assertEqual(parsed[0]['diagnostics']['inliers'],40)
        self.assertEqual(parsed[0]['transfer_bytes']['control'],20)
        self.assertEqual(parsed[0]['fields_ms']['end_to_end'],1)

    def test_malformed_structured_run_is_fail_not_crash(self):
        for payload in ('{bad json', json.dumps({'version':'V2'})):
            rec=self._run_config_with_stdout('[RAW_RUN] '+payload)
            self.assertEqual(rec['verdict'],'FAIL')
            self.assertTrue(any('Malformed structured' in x for x in rec['checks']))

    def test_missing_timing_nan_and_warmup_rejected(self):
        for mutation in ('missing','nan','warmup'):
            raw=self._structured_run()
            if mutation=='missing': del raw['timing_ms']['end_to_end']
            elif mutation=='nan': raw['timing_ms']['end_to_end']=float('nan')
            else: raw['warmup']=True
            with self.assertRaises(ValueError):
                benchmark.parse_run_lines('[RAW_RUN] '+json.dumps(raw))


if __name__ == '__main__':
    unittest.main()
