"""Offline source build for Linux/Python3.11/DTK gfx936. No GPU/model execution."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):p.write_text(json.dumps(value,indent=2)+'\n')
def extract(path,target,prefix=None):
    with zipfile.ZipFile(path) as z:
        for item in z.infolist():
            name=PurePosixPath(item.filename)
            if name.is_absolute() or '..' in name.parts or ':' in item.filename or '\\' in item.filename:raise RuntimeError('Unsafe source member')
            if prefix:
                if not name.parts or name.parts[0]!=prefix:continue
                name=PurePosixPath(*name.parts[1:])
            if not name.parts or item.is_dir():continue
            p=target.joinpath(*name.parts);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(item))
            mode=(item.external_attr>>16)&0o777
            if mode:p.chmod(mode)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workdir',type=Path,required=True);p.add_argument('--stage',choices=('prepare','native','operators','v56','all'),default='all');p.add_argument('--jobs',type=int,default=2);a=p.parse_args()
    if sys.platform!='linux' or sys.version_info[:2]!=(3,11):raise RuntimeError('Build requires Linux Python3.11 in the documented DTK environment')
    if os.environ.get('MINIMAX_PRELIM_BUILD_DTK_READY')!='1':
        env=os.environ.copy();env['MINIMAX_PRELIM_BUILD_DTK_READY']='1'
        os.execve('/bin/bash',['bash','-c','set -e; . /opt/dtk/env.sh >/dev/null; exec "$@"','prelim-build',sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],env)
    if not 1<=a.jobs<=8:raise RuntimeError('Use 1–8 compile jobs')
    work=a.workdir.resolve();statepath=work/'build_report.json';config=json.loads((ROOT/'config/build_inputs.json').read_text(encoding='utf-8'))
    if work.exists() and any(work.iterdir()) and not statepath.exists():raise RuntimeError('Use an empty workdir; existing files are preserved')
    work.mkdir(parents=True,exist_ok=True);(work/'logs').mkdir(exist_ok=True)
    state=json.loads(statepath.read_text(encoding='utf-8')) if statepath.exists() else dict(status='STARTED',commands=[],local_gpu_executed=False,model_executed=False,native_complete=False,operators_complete=False,v56_complete=False,core_patched=False)
    state['source_snapshot_sha256']=config['native_sources_sha256'];write(statepath,state)
    def run(command,name,env=None,cwd=None,timeout=1200):
        print('PRELIM_BUILD_BEGIN',name,flush=True);started=time.monotonic()
        logfile=work/'logs'/(name+'_'+str(len(state['commands'])).zfill(3)+'.log')
        try:
            with logfile.open('w') as log:r=subprocess.run([str(v) for v in command],cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
        except subprocess.TimeoutExpired:
            state['commands'].append(dict(name=name,command=list(map(str,command)),returncode=None,timed_out=True,seconds=time.monotonic()-started,log='logs/'+logfile.name));write(statepath,state);raise
        state['commands'].append(dict(name=name,command=list(map(str,command)),returncode=r.returncode,timed_out=False,seconds=time.monotonic()-started,log='logs/'+logfile.name));write(statepath,state)
        if r.returncode:
            print(logfile.read_text(encoding='utf-8',errors='replace')[-9000:]);raise RuntimeError('Build failed: '+name)
        print('PRELIM_BUILD_COMPLETED',name,flush=True)
    try:
        for item in config['inputs'].values():
            if digest(ROOT/item['path'])!=item['sha256']:raise RuntimeError('Changed offline input '+item['path'])
        if digest(ROOT/'source/native_sources.zip')!=config['native_sources_sha256']:raise RuntimeError('Changed native source snapshot')
        if not state.get('prepared'):
            extract(ROOT/'source/native_sources.zip',work/'src')
            extract(ROOT/'dependencies/build/build_tools.zip',work/'build_tools','payload')
            extract(ROOT/'dependencies/build/python_cp311.zip',work/'python_offline')
            extract(ROOT/'dependencies/build/ninetoothed_toolchain.zip',work/'nine_wheels')
            (work/'build_tools/tools/bin/xmake').chmod(0o755)
            rc=work/'build_tools/offline/xmake-extra.lua'
            rc.write_text(rc.read_text(encoding='utf-8')+'\n'+(ROOT/'dependencies/build/openmp_recipe.lua').read_text(encoding='utf-8')+'\npackage_end()\n')
            run([sys.executable,'-m','venv','--system-site-packages',work/'venv'],'create_venv')
        spec=importlib.util.spec_from_file_location('offline_build_environment',ROOT/'tools/build_environment.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        helper.BASE=work;env=helper.build_environment();python=work/'venv/bin/python';xmake=work/'build_tools/tools/bin/xmake';core=work/'src/InfiniCore';lm=work/'src/InfiniLM'
        if not state.get('prepared'):
            run([python,'-m','pip','install','--no-index','--no-deps','--ignore-installed','--no-cache-dir','--require-hashes','--find-links',work/'python_offline/wheelhouse','-r',work/'python_offline/requirements-linux-cp311.lock.txt'],'python_dependencies',env)
            wheels=sorted((work/'nine_wheels/wheels').glob('*.whl'))
            run([python,'-m','pip','install','--no-index','--no-deps','--target',work/'toolchain_site',*wheels],'nine_compiler_dependencies',env)
            state['prepared']=True;write(statepath,state)
        if not state.get('private_xmake_configured'):
            private_env=env.copy();private_env.pop('XMAKE_RCFILES',None)
            run([xmake,'g','-y','--network=private','--theme=plain'],'configure_private_xmake',private_env,work)
            state['private_xmake_configured']=True;write(statepath,state)
        if not state.get('core_patched'):
            run(['patch','-p1','-i',str(ROOT/'source/patches/InfiniCore_query64_k64.patch')],'patch_core_c64k64',env,core)
            state['core_patched']=True;write(statepath,state)
        if a.stage in ('native','all') and not state['native_complete']:
            run([xmake,'f','-y','-m','release','--hygon-dcu=y','--hygon-arch=gfx936','--cuda=/opt/dtk/cuda/cuda','--ccl=y','--aten=y','--cpu=y','--omp=y'],'configure_core',env,core)
            run([xmake,'build','-y','-j',a.jobs],'build_core',env,core)
            run([xmake,'install','-y'],'install_core',env,core)
            run([xmake,'build','-y','-j',a.jobs,'_infinicore'],'build_core_python',env,core)
            run([xmake,'install','-y','_infinicore'],'install_core_python',env,core)
            run([xmake,'f','-y','-m','release','--cxx11-abi=1'],'configure_lm',env,lm)
            run([xmake,'build','-y','-j',a.jobs,'_infinilm'],'build_lm_python',env,lm)
            run([xmake,'install','-y','_infinilm'],'install_lm_python',env,lm)
            state['native_complete']=True;write(statepath,state)
        if a.stage in ('operators','all') and not state['operators_complete']:
            if not state['native_complete']:raise RuntimeError('Run --stage native before --stage operators')
            env['PYTHONPATH']=str(work/'toolchain_site')+':'+env['PYTHONPATH'];assets=work/'rebuilt_assets';assets.mkdir(exist_ok=True)
            tasks=[('cast','--rank',v,'rank'+str(v)) for v in (1,8)]+[('rotary',None,None,''),('mrope',None,None,'')]+[(r,'--rank',v,'rank'+str(v)) for r in ('silu','swiglu') for v in (1,8)]+[('rms','--tile',v,'tile'+str(v)) for v in (128,1024,8192)]+[('mha','--head-tile',v,'tile'+str(v)) for v in (64,128)]
            for role,flag,value,subdir in tasks:
                command=[python,ROOT/'source/operators'/role/'build_kernels.py','--output',assets/role/subdir]
                if flag:command.extend((flag,value))
                run(command,'nine_'+role+'_'+(subdir or 'all'),env,timeout=600)
            dirs=dict(cast='cast',rotary='h3_rotary_cache',mrope='mrope',silu='silu',swiglu='swiglu',rms='rms_norm',mha='multi_head_attention')
            for role,opdir in dirs.items():
                source=ROOT/'source/operators'/role;target=assets/role;target.mkdir(exist_ok=True);stem='rms_norm' if role=='rms' else role
                command=['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC','-pthread','-D__HIP_PLATFORM_AMD__','-I/opt/dtk/include',source/'host_runtime.cpp','-L/opt/dtk/lib','-lamdhip64','-Wl,-rpath,/opt/dtk/lib','-o',target/('libminimax_nine_'+stem+'_runtime.so')]
                run(command,'host_'+role,env)
                command=['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC','-I'+str(source),'-I'+str(core/'include'),'-I'+str(core/'src/infinicore/ops'/opdir/'ninetoothed'),'-I'+str(core/'src/infinicore/ops'/opdir/'hygon'),source/'test_bridge.cpp','-L'+str(work/'infini/lib'),'-linfinicore_cpp_api','-Wl,-rpath,$ORIGIN','-o',target/('libminimax_nine_'+stem+'_test.so')]
                run(command,'bridge_'+role,env)
            for name in ('libinfinicore_cpp_api.so','libinfiniop.so','libinfinirt.so','libinfiniccl.so'):shutil.copyfile(work/'infini/lib'/name,assets/'rms'/name)
            libraries=[dict(path=p.relative_to(work).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(assets.rglob('*.so'))]
            kernels=[dict(path=p.relative_to(work).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(assets.rglob('*.hsaco'))]
            if len(kernels)!=81:raise RuntimeError('Expected 81 Nine-generated objects; got '+str(len(kernels)))
            state.update(operators_complete=True,libraries=libraries,kernels=kernels);write(statepath,state)
        if a.stage in ('v56','all') and not state.get('v56_complete'):
            v56out=work/'rebuilt_assets'/'adaln_v56_native';v56out.mkdir(parents=True,exist_ok=True)
            v56env=env.copy();v56env['HIP_VISIBLE_DEVICES']=''
            run([python,ROOT/'source/v56/sources/build_native.py',v56out,'v56_'+str(len(state['commands'])).zfill(3)],'build_v56_native',v56env)
            state['v56_complete']=True;write(statepath,state)
        state['status']='OFFLINE_SOURCE_BUILD_COMPLETED' if state['native_complete'] and state['operators_complete'] and state.get('v56_complete') else 'REQUESTED_SOURCE_BUILD_STAGE_COMPLETED'
        state.pop('error',None)
    except subprocess.TimeoutExpired as error:
        state['status']='SOURCE_BUILD_CHECKPOINT_SAVED';state['checkpoint_reason']=str(error);write(statepath,state)
        print('PRELIM_BUILD_CHECKPOINT_SAVED repeat the same command to continue',flush=True);return 75
    except BaseException as error:
        state['status']='FAILED_SOURCE_BUILD';state['error']=str(error);write(statepath,state);raise
    write(statepath,state);print('PRELIM_BUILD_STATUS',state['status'],flush=True)

if __name__=='__main__':raise SystemExit(main() or 0)
