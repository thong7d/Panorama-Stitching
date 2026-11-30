#!/usr/bin/env python3
"""Kiểm toán evidence V2 đã nộp; không nhận đây là lần chạy GPU mới.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: Python json/pathlib/hashlib APIs; project_plan.md §25.
AI assistance: OpenAI Codex hỗ trợ review và viết kiểm toán.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import benchmark_final as bench


def audit():
    base = ROOT/'evidence/optimizations/v2p2-20261130-b'
    session = json.loads((base/'session.json').read_text(encoding='utf8'))
    aggregate = json.loads((base/'aggregate.json').read_text(encoding='utf8'))
    rows = aggregate['rows']
    index = {(r['case'], r['size'], r['version']): r for r in rows}
    expected = {(c, s, f'V{v}') for c in bench.DEFAULT_CASES for s in bench.DEFAULT_SIZES for v in (0, 1, 2)}
    source_hash = bench.sha256_tree(bench.source_files())
    inputs = [ROOT/'dataset'/c/f'{side}_{s}.jpg' for c in bench.DEFAULT_CASES for s in bench.DEFAULT_SIZES for side in ('left', 'right')]
    errors = []
    for key, row in index.items():
        baseline = index.get((key[0], key[1], 'V0'))
        if baseline:
            ratio = baseline['timing_ms']['end_to_end']['avg']/row['timing_ms']['end_to_end']['avg']
            if abs(row['speedup_vs_v0']-ratio) > 1e-9:
                errors.append(list(key))
        parent = index.get((key[0], key[1], row['parent_version']))
        if parent:
            ratio = parent['timing_ms']['end_to_end']['avg']/row['timing_ms']['end_to_end']['avg']
            if abs(row['speedup_vs_parent']-ratio) > 1e-9:
                errors.append(list(key))
    cv = [(r['case'], r['size'], r['version']) for r in rows if r.get('cv_over_threshold')]
    redo = json.loads((ROOT/'evidence/optimizations/v2p2-20261130-b-cv10/session.json').read_text())
    cfg = redo['config']
    redo_keys = {(c, s, f'V{v}') for c in cfg['cases'] for s in cfg['sizes'] for v in cfg['versions']}
    outstanding_cv = [list(k) for k in cv if k not in redo_keys or cfg['runs'] < 10]
    reports = {}
    for version in ('V1', 'V2'):
        data = json.loads((base/'correctness'/f'{version}_vs_V0.json').read_text())
        reports[version] = dict(status=data['overall'], configurations=len(data['rows']),
                                minimum_ssim=min(r['ssim'] for r in data['rows']),
                                minimum_iou=min(r['coverage_iou'] for r in data['rows']),
                                maximum_grid_rmse=max(r['grid_rmse_vs_v0'] for r in data['rows']))
    logs = {}
    for path in sorted((ROOT/'evidence/profiles/v2p2-20261130-b/sanitizer').glob('*.log')):
        text = path.read_text(encoding='utf8')
        logs[path.name] = [line for line in text.splitlines() if 'SUMMARY:' in line]
    raw = [json.loads(line) for line in (base/'raw_runs.jsonl').read_text().splitlines()]
    return dict(
        verdict='G2_NOT_CLOSED', evidence_type='AUDIT_OF_SUBMITTED_T4_LOGS_NOT_GPU_RERUN',
        kernel_source_hash=source_hash, kernel_matches_t4=source_hash == session['source_hash'],
        data_matches_t4=bench.sha256_tree(inputs) == session['data_hash'],
        matrix_complete=set(index) == expected and len(rows) == len(expected),
        speedup_formula_errors=errors, correctness_reports=reports, sanitizer_log_summaries=logs,
        outstanding_cv=outstanding_cv, raw_rows=len(raw),
        unavailable_v0_runs=sum(r.get('per_run_available') is False for r in raw),
        raw_cuda_fields=sorted(raw[-1].get('timing_ms', {})),
        remaining=['Rerun challenging/small V0,V1,V2 with 10 runs on same T4 session',
                   'Complete per-run V0/E2E/H2D/control/diagnostics timing contract',
                   'Rerun tightened correctness validator on original lossless PNGs',
                   'Human cross-review signatures; LMS provided confirmation'],
        local_cuda_execution='NOT_RUN: no local NVCC/GPU; chat MCP exposes bootstrap only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-out', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    # Audit hoàn thành khác với Gate G2 đã đóng.
    sys.exit(0 if result['kernel_matches_t4'] and result['data_matches_t4'] and result['matrix_complete'] and not result['speedup_formula_errors'] else 1)
