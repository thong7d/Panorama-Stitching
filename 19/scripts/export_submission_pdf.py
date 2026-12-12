"""Export the saved notebook, without executing cells, through nbconvert + Chrome.
Authors: Pham Minh Thong, Nguyen Le Tan Tien, Dao Quoc Tuan.
External sources: nbconvert HTMLExporter, Chrome headless printing, Python stdlib.
AI assistance: Codex. Requires nbconvert/nbformat and a Chrome/Chromium binary.
"""
import argparse
from datetime import datetime,timezone
from pathlib import Path
import shutil
import subprocess
import tempfile
import os
import nbformat
from nbconvert import HTMLExporter

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chrome',default=os.environ.get('CHROME_BIN','C:/Program Files/Google/Chrome/Application/chrome.exe'))
    args=parser.parse_args()
    notebook=ROOT/'notebooks/Group19_Final.ipynb'
    nb=nbformat.read(notebook,4);nbformat.validate(nb)
    nb.metadata['title']='CSC14120 — Group 19 Final Project Report'
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    out=ROOT/'output/submission_review';out.mkdir(parents=True,exist_ok=True)
    css=(ROOT/'scratch/submission_pdf.css').read_text(encoding='utf8') if (ROOT/'scratch/submission_pdf.css').exists() else '@page{size:A4;margin:15mm}pre{white-space:pre-wrap;overflow-wrap:anywhere}img{max-width:100%}'
    html,_=HTMLExporter(template_name='lab').from_notebook_node(nb)
    html=html.replace('</head>','<style>'+css+'</style></head>')
    page=out/'Group19_Final.html';page.write_text(html,encoding='utf8')
    target=ROOT/'notebooks/Group19_Final.pdf'
    if target.exists():
        backup=out/('Group19_Final.before_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.pdf')
        shutil.copy2(target,backup)
    profile=tempfile.mkdtemp(prefix='group19-pdf-')
    subprocess.run([args.chrome,'--headless','--disable-gpu','--no-sandbox','--no-pdf-header-footer',
                    '--user-data-dir='+profile,'--print-to-pdf='+str(target),page.as_uri()],check=True,
                   capture_output=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    assert target.is_file() and target.stat().st_size>10000
    print('Saved',target,'from saved outputs; no cells executed')

if __name__=='__main__':main()
