"""Platform validation of actual NineToothed-backed InfiniCore SiLU."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
from math import prod
import os
from pathlib import Path
import subprocess
import sys
import traceback
import torch
from fixtures import fixtures,allocate,patterns
from native import Native

NAMES=('float32','float16','bfloat16')
VARIABLE='INFINICORE_NINETOOTHED_SILU_ROOT'

def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2)+'\n')

def compare(output,expected,source):
    dtype=source.dtype; tolerance=3e-5 if dtype==torch.float32 else 2e-3 if dtype==torch.float16 else 2e-2
    actual=output.float().cpu(); wanted=expected.float().cpu(); original=source.cpu()
    torch.testing.assert_close(actual,wanted,rtol=tolerance,atol=tolerance,equal_nan=True)
    zeros=original==0
    if not bool((actual[zeros]==0).all()) or not torch.equal(torch.signbit(actual[zeros]),torch.signbit(original[zeros])): raise RuntimeError('Input signed zero not preserved')
    finite=torch.isfinite(wanted); errors=(actual[finite]-wanted[finite]).abs()
    allowance=tolerance+tolerance*wanted[finite].abs()
    return dict(max_finite_absolute_error=float(errors.max()) if errors.numel() else 0.,tolerance=tolerance,
        max_tolerance_ratio=float((errors/allowance).max()) if errors.numel() else 0.,
        unexpected_nonfinite_count=int((~torch.isfinite(actual)&finite).sum()),expected_nonfinite_count=int((~finite).sum()),
        input_signed_zeros_preserved=True)

def check_guards(backing,mask):
    if not bool((backing.cpu()[mask]==-57.5).all()): raise RuntimeError('Output protection region modified')

@contextmanager
def legacy_reference():
    value=os.environ.pop(VARIABLE,None)
    try: yield
    finally:
        if value is not None: os.environ[VARIABLE]=value

def gpu_worker(root,name):
    torch.set_num_threads(2); torch.cuda.set_device(0)
    arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','')
    if arch.split(':')[0]!='gfx936': raise RuntimeError('Expected gfx936')
    native=Native(root); dtype=getattr(torch,name)
    mapped=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if line.split()[-1].endswith('/libinfinicore_cpp_api.so')})
    if mapped!=[str(root/'libinfinicore_cpp_api.so')]: raise RuntimeError('Wrong core loaded')
    result=dict(status='RUNNING',dtype=name,arch=arch,mapped_core_paths=mapped,cases=[],replays=[],inplace=[],rejections=[])
    for layout,shape,inputs,outputs in fixtures():
        _,source,backing,output,mask,expected=allocate(shape,inputs,outputs,dtype,dtype)
        metadata=native.layout(shape,inputs,outputs); torch.cuda.synchronize(0)
        before=native.statistics(); native.call(source,output); after=native.statistics(); launches=int(prod(shape)>0)
        if after['launches']-before['launches']!=launches: raise RuntimeError('Expected SiLU dispatch missing')
        if launches and (after['last_device']!=0 or not after['last_stream'] or after['last_grid']!=metadata['grid']): raise RuntimeError('Device/stream/grid differs')
        if after['rank'+str(metadata['rank'])+'_launches']-before['rank'+str(metadata['rank'])+'_launches']!=launches: raise RuntimeError('Wrong layout route')
        metrics=compare(output,expected,source); check_guards(backing,mask)
        legacy=None
        if shape and prod(shape):
            _,_,other_base,other,other_mask,_=allocate(shape,inputs,outputs,dtype,dtype)
            torch.cuda.synchronize(0)
            with legacy_reference(): native.call(source,other)
            if native.statistics()['launches']!=after['launches']: raise RuntimeError('Reference used candidate')
            legacy=compare(output,other,source); check_guards(other_base,other_mask)
        result['cases'].append(dict(status='PASSED',layout=layout,shape=list(shape),input_strides=list(inputs),output_strides=list(outputs),
            normalized_rank=metadata['rank'],launch_delta=launches,cpu_reference=metrics,legacy_reference=legacy,
            legacy_reference_skipped_reason=None if legacy is not None else 'Scalar or empty input checked against CPU without submitting old reference',output_guards_preserved=True))
    for layout,shape,inputs,outputs in (fixtures()[2],fixtures()[5]):
        base,source,backing,output,mask,_=allocate(shape,inputs,outputs,dtype,dtype)
        torch.cuda.synchronize(0); native.call(source,output,mode=1)
        try:
            phases=[]
            for phase in (1,2):
                cpu=patterns(base.numel(),dtype,phase); base.copy_(cpu); backing.fill_(-57.5)
                expected=torch.nn.functional.silu(cpu.as_strided(shape,inputs,1).float()).to(dtype)
                torch.cuda.synchronize(0); before=native.statistics(); native.replay(); after=native.statistics()
                if after['launches']-before['launches']!=1 or after['module_loads']!=before['module_loads']: raise RuntimeError('Replay/cache differs')
                check_guards(backing,mask); phases.append(dict(phase=phase,launch_delta=1,module_load_delta=0,**compare(output,expected,source)))
            result['replays'].append(dict(status='PASSED',layout=layout,phases=phases))
        finally: native.replay(release=True)
    for layout,shape,inputs,_ in (fixtures()[2],fixtures()[5]):
        base,source,_,_,_,_=allocate(shape,inputs,inputs,dtype,dtype)
        original=base.cpu().clone(); expected=torch.nn.functional.silu(source.cpu().float()).to(dtype)
        # Keep only the guard positions; NaN payloads there must remain unchanged.
        mask=torch.ones(base.numel(),dtype=torch.bool); mask.as_strided(shape,inputs,1).fill_(False)
        before_values=source.cpu().clone(); torch.cuda.synchronize(0); before=native.statistics(); native.call(source,source); after=native.statistics()
        if after['launches']-before['launches']!=1: raise RuntimeError('In-place SiLU incorrectly treated as a no-op')
        metrics=compare(source,expected,before_values)
        if not torch.equal(base.cpu()[mask].contiguous().view(torch.uint8),original[mask].contiguous().view(torch.uint8)): raise RuntimeError('In-place SiLU changed guards')
        result['inplace'].append(dict(status='PASSED',layout=layout,launch_delta=1,guards_preserved=True,cpu_reference=metrics))
    for reason in ('overlapping_output','partial_alias','unsupported_input_float64','unsupported_output_float64','dtype_mismatch','rank9'):
        source=torch.zeros((3,5),dtype=dtype,device='cuda:0'); target=torch.empty_like(source)
        if reason=='overlapping_output': target=torch.empty(20,dtype=dtype,device='cuda:0').as_strided((3,5),(1,1))
        elif reason=='partial_alias':
            shared=torch.zeros(20,dtype=dtype,device='cuda:0'); source,target=shared[:17],shared[1:18]
        elif reason=='unsupported_input_float64': source=source.double()
        elif reason=='unsupported_output_float64': target=target.double()
        elif reason=='dtype_mismatch': target=target.half() if dtype!=torch.float16 else target.float()
        else: source=torch.zeros((1,)*9,dtype=dtype,device='cuda:0'); target=torch.empty_like(source)
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(source,target)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected rejection: '+reason)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected call launched a kernel')
        result['rejections'].append(dict(status='PASSED',reason=reason,message=message,no_device_launch=True))
    stats=native.statistics(); device=native.device_statistics()
    short={'float32':'f32','float16':'f16','bfloat16':'bf16'}[name]
    if stats['launches']!=20 or stats['module_loads']!=2 or device['types']!={t:20*int(t==short) for t in ('f32','f16','bf16')} or device['launches']!=device['rank1_launches']+device['rank8_launches']:
        raise RuntimeError('SiLU dispatch/cache/type matrix differs')
    result.update(status='PASSED',statistics=stats,device_statistics=device,device_graph_capture_verified=False)
    return result

def run(command,log,timeout):
    with log.open('wb') as stream:
        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try: return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired: child.kill(); child.wait(); raise RuntimeError('Timed out: '+log.name)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--cpu-only',action='store_true'); parser.add_argument('--worker',choices=NAMES)
    args=parser.parse_args(); root=Path(__file__).resolve().parent
    if args.worker:
        try: report=gpu_worker(root,args.worker)
        except Exception: report=dict(status='FAILED',dtype=args.worker,traceback=traceback.format_exc())
        write_json(args.output,report); print(json.dumps(report),flush=True); return 0 if report['status']=='PASSED' else 2
    report=dict(status='RUNNING',schema_version=1,workers=[],actual_model_executed=False,h3_model_integration_verified=False,
        gpu_numerical_validation_passed=False,silu_backend_verified=False,performance_speedup_verified=False,platform_compilation_required=False)
    try:
        if os.environ.get(VARIABLE)!=str(root): raise RuntimeError('Explicit SiLU root missing or incorrect')
        report['enable_environment_variable']=VARIABLE
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI)); report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline mismatch')
        code=run([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',90)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code: raise RuntimeError('SiLU CPU checks failed')
        if args.cpu_only: report['status']='SILU_CPU_PASSED_GPU_PENDING'
        else:
            for dtype in NAMES:
                path=args.output/(dtype+'.json'); code=run([sys.executable,str(Path(__file__).resolve()),'--worker',dtype,'--output',str(path)],args.output/(dtype+'.log'),180)
                worker=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT'); report['workers'].append(worker)
                if code or worker['status']!='PASSED': raise RuntimeError('SiLU GPU worker failed: '+dtype)
            report.update(status='SILU_48_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,silu_backend_verified=True,
                numerical_cases_passed=48,replay_cases_passed=6,replay_executions_passed=12,inplace_cases_passed=6,rejection_cases_passed=18)
    except Exception: report.update(status='FAILED_SILU_RUNTIME',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'silu_report.json',report)
    return 0 if report['status'] in ('SILU_CPU_PASSED_GPU_PENDING','SILU_48_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
