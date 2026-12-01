#!/usr/bin/env python3
"""Notebook G2: telemetry đầy đủ, ma trận mới, CV đúng ca; không sửa evidence cũ.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: nbformat/zipfile/hashlib APIs; project_plan.md §20,25.
AI assistance: OpenAI Codex; reviewer delegated theo yêu cầu chủ repository.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]


def build():
    destination = ROOT/'output/g2_closure'
    destination.mkdir(parents=True, exist_ok=True)
    paths = [ROOT/p for p in ('Makefile', 'project_plan.md', 'version_manifest.json', 'requirements.txt', 'THIRD_PARTY_NOTICES.md', 'dataset/manifest.json', 'dataset/synthetic/ground_truth.json', 'notebooks/Group19_Midterm.ipynb')]
    for directory in ('src', 'scripts', 'tests'):
        paths.extend(p for p in (ROOT/directory).iterdir() if p.is_file() and p.suffix in ('.py', '.cu', '.cuh', '.cpp', '.h'))
    paths.extend(ROOT/'dataset'/case/f'{side}_{size}.jpg'
                 for case in ('synthetic', 'site1_indoor', 'site2_outdoor', 'site3_custom', 'challenging')
                 for size in ('small', 'medium', 'large') for side in ('left', 'right'))
    manifest = {'source_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'dirty': subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True),
                'files': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    bundle = destination/'Group19_G2_closure_source.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in paths: z.write(path, path.relative_to(ROOT).as_posix())
        z.writestr('snapshot.json', json.dumps(manifest, ensure_ascii=False, indent=2))
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    cells = []
    def md(text): cells.append(nbf.v4.new_markdown_cell(text))
    def code(text): cells.append(nbf.v4.new_code_cell(text))
    md('''# Group 19 — Đóng phần kỹ thuật G2/V2

Tài khoản Colab: **thongpham796@gmail.com** (chỉ định mới của chủ repository).
Giữ runtime T4, không reset. Không mount hoặc xin quyền Drive khác.
Nhóm tác giả: Phạm Minh Thông, Nguyễn Lê Tấn Tiến, Đào Quốc Tuấn.
AI usage: Codex hỗ trợ instrumentation/harness/review; không tự ký người khác.

Snapshot mới chỉ bổ sung telemetry/control/error checks, không đổi kernel toán học.
Phải đo lại cùng phiên cả V0/V1/V2; không trộn timing mới với phiên lịch sử.
Không bỏ outlier hoặc lặp đo đến khi có speedup đẹp. Provided/LMS là external follow-up.
Notebook không tự chốt review con người hoặc V3.''')
    code(f'''# 1. Xác nhận tài khoản trong avatar trước khi chạy.
ACCOUNT_CONFIRMED = False
assert ACCOUNT_CONFIRMED, 'Kiểm tra avatar thongpham796@gmail.com rồi đổi thành True'
EXPECTED_SHA256 = {digest!r}
''')
    code('''# 2. Upload snapshot đi kèm; không pull main và không ghi đè repo đang có.
from google.colab import files
from pathlib import Path
from datetime import datetime, timezone
import hashlib, io, json, os, subprocess, sys, uuid, zipfile, shutil
upload = files.upload()
payload = upload['Group19_G2_closure_source.zip']
assert hashlib.sha256(payload).hexdigest() == EXPECTED_SHA256
ROOT = Path('/content')/('group19_g2_'+uuid.uuid4().hex[:8])
ROOT.mkdir(exist_ok=False)
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    assert all((ROOT/x.filename).resolve().is_relative_to(ROOT.resolve()) for x in z.infolist())
    z.extractall(ROOT)
manifest = json.loads((ROOT/'snapshot.json').read_text())
def verify_snapshot():
    for name, sha in manifest['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha, name
verify_snapshot()
os.chdir(ROOT)
SESSION = 'g2closure-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
EVIDENCE = ROOT/'evidence/closure'/SESSION
EVIDENCE.mkdir(parents=True)
print(ROOT, SESSION, manifest['source_sha'], manifest['dirty'])
del upload, payload
''')
    code('''# 3. Công cụ/môi trường thật; mọi lệnh có exit/log, không tự retry.
COMMANDS=[]
def run(args, label, timeout=7200):
    log=EVIDENCE/(label+'.log')
    with log.open('w') as stream:
        p=subprocess.Popen([str(x) for x in args],stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
        try: rc=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait(); rc=None
    item={'command':list(map(str,args)),'exit_code':rc,'log':str(log.relative_to(ROOT)),'sha256':hashlib.sha256(log.read_bytes()).hexdigest()}
    COMMANDS.append(item)
    (EVIDENCE/'commands.json').write_text(json.dumps(COMMANDS,indent=2))
    print(label,'exit',rc); print(log.read_text(errors='replace')[-3000:])
    return rc
assert run(['nvidia-smi'],'gpu')==0
assert 'T4' in (EVIDENCE/'gpu.log').read_text()
assert run(['nvcc','--version'],'nvcc')==0
assert run([sys.executable,'-m','pip','install','numpy','pillow','opencv-python-headless','nbformat'],'pip')==0
run([sys.executable,'-m','pip','freeze'],'packages')
''')
    code('''# 4. Build và regression; lưu GPU suite đầy đủ.
for args,label in [(['make','cpu'],'build_cpu'),(['make','test'],'test_cpu'),
                   (['make','cuda'],'build_cuda'),(['make','test_cuda'],'build_test_cuda'),
                   ([sys.executable,'tests/test_scripts.py'],'python_tests'),
                   ([sys.executable,'tests/test_v2_review.py'],'review_regression'),
                   (['./test_cuda'],'cuda_tests')]:
    assert run(args,label)==0, label
assert '[SKIP]' not in (EVIDENCE/'cuda_tests.log').read_text()
verify_snapshot()
''')
    code('''# 5. Ma trận mới: 45 cấu hình × 5 timed runs, correctness strict trên PNG thật.
assert run([sys.executable,'scripts/benchmark_final.py','--versions','0','1','2',
            '--runs','5','--session-id',SESSION,'--output-root','output/final'],'matrix')==0
''')
    code('''# 6. ĐÚNG challenging/small, cả V0/V1/V2 × 10 runs. Không bỏ bất kỳ run nào.
CV_SESSION=SESSION+'-small-cv10'
assert run([sys.executable,'scripts/benchmark_final.py','--versions','0','1','2',
            '--cases','challenging','--sizes','small','--runs','10',
            '--session-id',CV_SESSION,'--output-root','output/final'],'small_cv10')==0
''')
    md('''## Sanitizer riêng — không dùng timing này để tính speedup
7 checks bắt buộc: suite mem/race/sync; V2 Small mem/race/sync; V2 4K memcheck.
Nếu công cụ thiếu, không tự cài toolkit khác, ghi NOT_RUN và giữ gate mở.''')
    code('''# 7. Sanitizer giữ nguyên binary, phiên đo tách biệt.
SANITIZER=[]
if shutil.which('compute-sanitizer'):
    targets=[('suite','./test_cuda',[]),
             ('small','./stitch',['dataset/synthetic/left_small.jpg','dataset/synthetic/right_small.jpg',str(EVIDENCE/'small.png'),'--version','2','--runs','1']),
             ('large','./stitch',['dataset/synthetic/left_large.jpg','dataset/synthetic/right_large.jpg',str(EVIDENCE/'large.png'),'--version','2','--runs','1'])]
    for name,binary,args in targets:
        for tool in (('memcheck',) if name=='large' else ('memcheck','racecheck','synccheck')):
            label=name+'-'+tool
            extra=['--leak-check','full'] if tool=='memcheck' else []
            rc=run(['compute-sanitizer','--tool',tool,'--error-exitcode','99',*extra,binary,*args],label)
            text=(EVIDENCE/(label+'.log')).read_text()
            marker='RACECHECK SUMMARY: 0 hazards' if tool=='racecheck' else 'ERROR SUMMARY: 0 errors'
            SANITIZER.append({'label':label,'pass':rc==0 and marker in text})
else:
    print('NOT_RUN: compute-sanitizer unavailable')
''')
    code('''# 8. Tổng hợp không tự nhận PASS khi thiếu evidence hoặc còn CV >10%.
sys.path.insert(0,str(ROOT))
from scripts import benchmark_final as bf
matrix=json.loads((ROOT/'output/final'/SESSION/'aggregate.json').read_text())
redo=json.loads((ROOT/'output/final'/CV_SESSION/'aggregate.json').read_text())
raw=[json.loads(x) for x in (ROOT/'output/final'/SESSION/'raw_runs.jsonl').read_text().splitlines()]
required=set(bf.TIMING_KEYS)-{'setup'}
required.add('residual_host_overhead')
raw_redo=[json.loads(x) for x in (ROOT/'output/final'/CV_SESSION/'raw_runs.jsonl').read_text().splitlines()]
complete=len(raw)==225 and len(raw_redo)==30 and all(
    required <= set(r.get('timing_ms',{})) and r.get('diagnostics') and
    isinstance(r.get('transfer_bytes'),dict) and
    (r['version']=='V0' or r.get('cuda_errors')==0) for r in raw+raw_redo)
stable=True
for version in ['V0','V1','V2']:
    for case in bf.DEFAULT_CASES:
        for size in bf.DEFAULT_SIZES:
            runs=[r for r in raw if (r['version'],r['case'],r['size'])==(version,case,size)]
            stable &= len(runs)==5 and len({json.dumps(r.get('diagnostics'),sort_keys=True) for r in runs})==1
for version in ['V0','V1','V2']:
    runs=[r for r in raw_redo if (r['version'],r['case'],r['size'])==(version,'challenging','small')]
    stable &= len(runs)==10 and len({json.dumps(r.get('diagnostics'),sort_keys=True) for r in runs})==1
unresolved=[]
for row in matrix['rows']:
    if row['cv_over_threshold']:
        replacement=next((x for x in redo['rows'] if (x['case'],x['size'],x['version'])==(row['case'],row['size'],row['version'])),None)
        if replacement is None or replacement['cv_over_threshold']: unresolved.append([row['case'],row['size'],row['version']])
checks={'matrix_45':len(matrix['rows'])==45 and matrix['overall']=='PASS',
        'cv10_3':len(redo['rows'])==3 and redo['overall']=='PASS' and not any(r['cv_over_threshold'] for r in redo['rows']),
        'raw_255_complete':complete,'determinism':bool(stable),'cv_resolved':not unresolved,
        'sanitizer_7':len(SANITIZER)==7 and all(x['pass'] for x in SANITIZER)}
report={'checks':checks,'unresolved_cv':unresolved,'technical_status':'PASS' if all(checks.values()) else 'NOT_ACCEPTED',
        'reviewer_signatures':'PENDING_USER_CONFIRMATION','provided_LMS':'EXTERNAL_FOLLOW_UP',
        'note':'Không trộn timing mới/cũ. CV còn cao phải phân tích, không chọn run nhanh nhất.'}
verify_snapshot()
(EVIDENCE/'closure.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
''')
    code('''# 9. Xuất evidence, PNG lossless và raw runs để review độc lập.
archive=ROOT.parent/(SESSION+'-evidence.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for directory in [EVIDENCE, ROOT/'output/final'/SESSION, ROOT/'output/final'/CV_SESSION]:
        for p in directory.rglob('*'):
            if p.is_file(): z.write(p,p.relative_to(ROOT).as_posix())
    z.write(ROOT/'snapshot.json','snapshot.json')
print('Archive SHA256',hashlib.sha256(archive.read_bytes()).hexdigest())
files.download(str(archive))
''')
    notebook=nbf.v4.new_notebook(cells=cells, metadata={'accelerator':'GPU','colab':{'gpuType':'T4','provenance':[]},'kernelspec':{'name':'python3','display_name':'Python 3'},'language_info':{'name':'python'}})
    nbf.validate(notebook)
    target=ROOT/'notebooks/Group19_V2_G2_Closure.ipynb'
    nbf.write(notebook,target)
    print(target,bundle,digest)


if __name__=='__main__': build()
