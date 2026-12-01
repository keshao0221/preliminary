"""One bounded eight-card public first-frame generation job."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import signal
import stat
import subprocess
import sys
import tempfile
import time
import traceback
import uuid
import zipfile

BUNDLE_NAME='minimax_h3_public_mha_v1.zip'
BUNDLE_SHA256='4a1cd5ec335fef9496ff94bc26cd832f3139301aa283a5c7efa92be80045389f'
MODE='candidate'
ENTRY_ID='H3_PUBLIC_MHA_V1_CANDIDATE'

def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def unpack(bundle,root):
    if sha(bundle)!=BUNDLE_SHA256:raise RuntimeError('Wrong public-case ZIP; verify upload')
    with zipfile.ZipFile(bundle) as z:
        m=json.loads(z.read('integration_manifest.json'));names=z.namelist();files=m['files']
        if len(names)!=len(set(names)) or len(files)!=len({v['path'] for v in files}) or set(names)!={'integration_manifest.json'}|{v['path'] for v in files} or sum(i.file_size for i in z.infolist())>8*1024**2:
            raise RuntimeError('Unexpected public-case archive members/size')
        for item in files:
            name=item['path'];p=PurePosixPath(name)
            if p.is_absolute() or '..' in p.parts or ':' in name or '\\' in name or stat.S_ISLNK(z.getinfo(name).external_attr>>16):raise RuntimeError('Unsafe ZIP path')
            raw=z.read(name)
            if len(raw)!=item['bytes'] or hashlib.sha256(raw).hexdigest()!=item['sha256']:raise RuntimeError('Changed payload: '+name)
            target=root.joinpath(*p.parts);target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        (root/'integration_manifest.json').write_bytes(z.read('integration_manifest.json'))
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--env-root',type=Path);p.add_argument('--bundle',type=Path);p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    if sys.platform!='linux' or sys.version_info[:2]!=(3,11):raise RuntimeError('Use platform Linux/Python3.11')
    if os.environ.get('MINIMAX_PUBLIC_DTK_READY')!='1':
        env=os.environ.copy();env['MINIMAX_PUBLIC_DTK_READY']='1'
        os.execve('/bin/bash',['bash','-c','set -e; . /opt/dtk/env.sh >/dev/null; exec "$@"','minimax-public',sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    afs=os.environ.get('IFAB_AFS_HOME')
    if a.env_root is None and not afs:raise RuntimeError('Missing IFAB_AFS_HOME')
    env_root=(a.env_root or Path(afs)/'minimax_h3_env').resolve()
    prefix='h3mha_'
    directory=env_root/'toolchain_offline_runs'/(datetime.now(timezone.utc).strftime(prefix+'%Y%m%dT%H%M%SZ_')+uuid.uuid4().hex[:8]);directory.mkdir(parents=True)
    print('H3_PUBLIC_ENTRY_ID',ENTRY_ID,flush=True);print('H3_PUBLIC_EVIDENCE_DIRECTORY',directory,flush=True)
    report=dict(status='NOT_STARTED',entry_id=ENTRY_ID,bundle_sha256=BUNDLE_SHA256,public_mode=MODE,actual_model_executed=False,actual_h3_calls=0,training_executed=False,preliminary_admission_passed=False)
    try:
        with tempfile.TemporaryDirectory(prefix='minimax_public_entry_') as temporary:
            payload=Path(temporary);m=unpack(a.bundle or env_root/BUNDLE_NAME,payload);write(directory/'integration_manifest.json',m)
            spec=importlib.util.spec_from_file_location('public_progress',payload/'progress.py');progress=importlib.util.module_from_spec(spec);spec.loader.exec_module(progress)
            env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
            env['LD_LIBRARY_PATH']=str(payload)+':/usr/local/lib/python3.11/site-packages/torch/lib:'+env.get('LD_LIBRARY_PATH','')
            command=[sys.executable,str(payload/'supervisor.py'),'--env-root',str(env_root),'--output',str(directory),'--mode',MODE]
            if a.verify_only:command+=['--verify-only']
            with (directory/'runtime.log').open('wb') as log:
                child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+1100;reader=progress.ProgressEvents()
                with (directory/'runtime.log').open('r',encoding='utf-8',errors='replace') as events:
                    while True:
                        remaining=deadline-time.monotonic()
                        if remaining<=0:os.killpg(child.pid,signal.SIGKILL);child.wait();raise RuntimeError('Public case exceeded 1100 seconds')
                        try:code=child.wait(timeout=min(2.,remaining))
                        except subprocess.TimeoutExpired:code=None
                        for event in reader.feed(events.read(),final=code is not None):print(event,flush=True)
                        if code is not None:break
            report.update(json.loads((directory/'public_fl2va_report.json').read_text()))
            if code:raise RuntimeError('Public case failed; return evidence ZIP for diagnosis')
    except Exception:
        report.update(status='FAILED_PUBLIC_ENTRY',traceback=traceback.format_exc());print(report['traceback'],flush=True)
    write(directory/'entry_report.json',report)
    evidence=directory.with_suffix('.zip')
    with zipfile.ZipFile(evidence,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(directory.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(directory).as_posix())
    print('H3_PUBLIC_STATUS',report['status'],flush=True);print('H3_PUBLIC_EVIDENCE_ZIP',evidence,flush=True)
    return 2 if report['status'] in ('FAILED_PUBLIC_ENTRY','NOT_STARTED','FAILED_PUBLIC_FL2VA') else 0

if __name__=='__main__':raise SystemExit(main())
