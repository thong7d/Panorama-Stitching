"""Build and verify the Group 19 source/report package with recoverable backups.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: Python pathlib/shutil/zipfile/hashlib APIs. AI assistance: Codex.
Datasets are distributed through the dataset Drive link; no remote upload is done.
"""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=ROOT/'output/submission_review';out.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='release-',dir=out))/'19'
    stage.mkdir()
    review_path=ROOT/'evidence/reviews/final_colab_20261209.json'
    review=json.loads(review_path.read_text(encoding='utf8')) if review_path.exists() else {}
    colab_status=review.get('status','HANDED_OFF_TO_OWNER_NOT_RUN')
    submission_review_path=ROOT/'evidence/reviews/final_submission_20261215.json'
    submission_review=json.loads(submission_review_path.read_text(encoding='utf8')) if submission_review_path.exists() else {}
    readiness=submission_review.get('status','NOT_REVIEWED')
    video_review=submission_review.get('video',{})
    ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo','.DS_Store','Thumbs.db')
    for folder in ('src','scripts','tests','evidence','notebooks','presentation'):
        shutil.copytree(ROOT/folder,stage/folder,ignore=ignore)
    for name in ('Makefile','README.md','THIRD_PARTY_NOTICES.md','requirements.txt','version_manifest.json','19.txt'):
        shutil.copy2(ROOT/name,stage/name)
    # Small dataset contracts are included; bulk photos stay at the documented Drive.
    for relative in ('dataset/manifest.json','dataset/synthetic/ground_truth.json'):
        target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/relative,target)
    payload={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob('*') if p.is_file()}
    manifest={'schema_version':1,'built_at_utc':stamp,'files':payload,
              'provided':'WAIVED_BY_TEAM_CONFIRMATION_2026-12-06',
              'sites':'THREE_DISTINCT_REGISTERED_SITES_CONFIRMED_BY_TEAM_2026-12-06',
              'fresh_colab_smoke':colab_status,
              'submission_readiness':readiness,
              'submission_review':'evidence/reviews/final_submission_20261215.json',
              'video':{'url':video_review.get('youtube_url'),
                       'local_duration_seconds':video_review.get('duration_seconds'),
                       'review_status':video_review.get('review_status','NOT_REVIEWED'),
                       'youtube_visibility':video_review.get('youtube_visibility','NOT_VERIFIED'),
                       'mp4_included':False},
              'dataset':'Photos intentionally external; dataset and submission Drive folders have different roles in README.'}
    (stage/'submission_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    staged_zip=stage.parent/'19.zip'
    with zipfile.ZipFile(staged_zip,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(stage.rglob('*')):
            if path.is_file():archive.write(path,'19/'+path.relative_to(stage).as_posix())
    with zipfile.ZipFile(staged_zip) as archive:
        assert archive.testzip() is None
        assert not any('__pycache__' in n or n.endswith(('.pyc','.pyo')) for n in archive.namelist())
        assert all(hashlib.sha256(archive.read('19/'+name)).hexdigest()==digest for name,digest in payload.items())
    # Verify exact, bounded targets before moving the previous material package.
    target=(ROOT/'19').resolve();zip_target=(ROOT/'19.zip').resolve()
    assert target.parent==ROOT.resolve() and target.name=='19'
    assert zip_target.parent==ROOT.resolve() and zip_target.name=='19.zip'
    backup=out/('backup-'+stamp);backup.mkdir(exist_ok=False)
    assert backup.resolve().is_relative_to(out.resolve())
    if target.exists():shutil.move(str(target),str(backup/'19'))
    if zip_target.exists():shutil.move(str(zip_target),str(backup/'19.zip'))
    shutil.move(str(stage),str(target))
    shutil.move(str(staged_zip),str(zip_target))
    assert all(sha(target/name)==digest for name,digest in payload.items())
    package_status='PACKAGE_VERIFIED_FRESH_COLAB_PASS' if colab_status=='PASS_FRESH_COLAB_T4_REPORT_REPLAY' else 'LOCAL_PACKAGE_VERIFIED_COLAB_HANDOFF'
    if readiness=='REVIEW_FINDINGS_OPEN':package_status='PACKAGE_INTEGRITY_PASS_REVIEW_FINDINGS_OPEN'
    report={'status':package_status,'files':len(payload)+1,
            'zip_sha256':sha(zip_target),'zip_bytes':zip_target.stat().st_size,
            'old_package_backup':str(backup),'fresh_colab_smoke':colab_status,
            'submission_readiness':readiness,'video_url':video_review.get('youtube_url')}
    (out/'package_check.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
