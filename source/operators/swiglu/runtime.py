"""Platform-only numerical and replay validation of real NineToothed SwiGLU."""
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
from fixtures import fixtures,allocate,patterns,reference
from native import Native

NAMES=('float32','float16','bfloat16')
VARIABLE='INFINICORE_NINETOOTHED_SWIGLU_ROOT'

def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2)+'\n')

def compare(output,expected):
    tolerance=3e-5 if output.dtype==torch.float32 else 2e-3 if output.dtype==torch.float16 else 2e-2
    actual=output.float().cpu(); wanted=expected.float().cpu()
    torch.testing.assert_close(actual,wanted,rtol=tolerance,atol=tolerance,equal_nan=True)
    zeros=(wanted==0)&(actual==0)
    if not torch.equal(torch.signbit(actual[zeros]),torch.signbit(wanted[zeros])): raise RuntimeError('Output signed zero differs')
    finite=torch.isfinite(wanted); errors=(actual[finite]-wanted[finite]).abs(); allowance=tolerance+tolerance*wanted[finite].abs()
    return dict(max_finite_absolute_error=float(errors.max()) if errors.numel() else 0.,tolerance=tolerance,
        max_tolerance_ratio=float((errors/allowance).max()) if errors.numel() else 0.,
        unexpected_nonfinite_count=int((~torch.isfinite(actual)&finite).sum()),expected_nonfinite_count=int((~finite).sum()),
        output_signed_zeros_preserved=True)

def byte_equal(a,b): return torch.equal(a.cpu().contiguous().view(torch.uint8),b.cpu().contiguous().view(torch.uint8))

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
    for layout,shape,us,gs,os_ in fixtures():
        ub,up,gb,gate,backing,output,mask,expected=allocate(shape,us,gs,os_,dtype)
        before_up=ub.cpu().clone(); before_gate=gb.cpu().clone()
        metadata=native.layout(shape,us,gs,os_); torch.cuda.synchronize(0)
        before=native.statistics(); native.call(up,gate,output); after=native.statistics(); launches=int(prod(shape)>0)
        if after['launches']-before['launches']!=launches: raise RuntimeError('SwiGLU dispatch missing')
        if launches and (after['last_device']!=0 or not after['last_stream'] or after['last_grid']!=metadata['grid']): raise RuntimeError('Device/stream/grid differs')
        if after['rank'+str(metadata['rank'])+'_launches']-before['rank'+str(metadata['rank'])+'_launches']!=launches: raise RuntimeError('Wrong layout route')
        metrics=compare(output,expected); check_guards(backing,mask)
        if not byte_equal(ub,before_up) or not byte_equal(gb,before_gate): raise RuntimeError('Read-only input modified')
        legacy=None
        # The original HYGON descriptor explicitly indexes rank 2/3 only.
        if len(shape) in (2,3) and prod(shape):
            _,_,_,_,other_base,other,other_mask,_=allocate(shape,us,gs,os_,dtype)
            torch.cuda.synchronize(0)
            with legacy_reference(): native.call(up,gate,other)
            if native.statistics()['launches']!=after['launches']: raise RuntimeError('Reference used candidate')
            legacy=compare(output,other); check_guards(other_base,other_mask)
        result['cases'].append(dict(status='PASSED',layout=layout,shape=list(shape),up_strides=list(us),gate_strides=list(gs),output_strides=list(os_),
            normalized_rank=metadata['rank'],launch_delta=launches,cpu_reference=metrics,legacy_reference=legacy,
            legacy_reference_skipped_reason=None if legacy is not None else 'Legacy HYGON only checked for nonempty rank 2/3',
            output_guards_preserved=True,inputs_byte_identical=True))
    for layout,shape,us,gs,os_ in (fixtures()[2],fixtures()[16]):
        ub,up,gb,gate,backing,output,mask,_=allocate(shape,us,gs,os_,dtype)
        torch.cuda.synchronize(0); before_record=native.statistics(); native.call(up,gate,output,mode=1)
        if native.statistics()['launches']!=before_record['launches']: raise RuntimeError('Recording executed a numerical kernel')
        try:
            phases=[]
            for phase in (1,2):
                uc=patterns(ub.numel(),dtype,phase); gc=patterns(gb.numel(),dtype,phase,gate=True)
                ub.copy_(uc); gb.copy_(gc); backing.fill_(-57.5)
                expected=reference(uc.as_strided(shape,us,1),gc.as_strided(shape,gs,1))
                torch.cuda.synchronize(0); before=native.statistics(); native.replay(); after=native.statistics()
                if after['launches']-before['launches']!=1 or after['module_loads']!=before['module_loads']: raise RuntimeError('Replay/cache differs')
                check_guards(backing,mask)
                if not byte_equal(ub,uc) or not byte_equal(gb,gc): raise RuntimeError('Replay modified read-only inputs')
                phases.append(dict(phase=phase,launch_delta=1,module_load_delta=0,**compare(output,expected)))
            result['replays'].append(dict(status='PASSED',layout=layout,phases=phases))
        finally: native.replay(release=True)
    for layout,shape,us,gs,_ in (fixtures()[2],fixtures()[16]):
        for alias in ('up','gate','both'):
            ub,up,gb,gate,_,_,_,_=allocate(shape,us,gs,us,dtype)
            if alias=='both': gate=up; gb=ub
            output=gate if alias=='gate' else up; backing=gb if alias=='gate' else ub
            original=backing.cpu().clone(); expected=reference(up.cpu(),gate.cpu())
            other=up if alias=='gate' else gate; other_original=other.cpu().clone()
            mask=torch.ones(backing.numel(),dtype=torch.bool); mask.as_strided(shape,output.stride(),1).fill_(False)
            torch.cuda.synchronize(0); before=native.statistics(); native.call(up,gate,output); after=native.statistics()
            if after['launches']-before['launches']!=1: raise RuntimeError('In-place SwiGLU treated as no-op')
            metrics=compare(output,expected)
            if not byte_equal(backing.cpu()[mask],original[mask]): raise RuntimeError('In-place guards modified')
            if alias!='both' and not byte_equal(other,other_original): raise RuntimeError('Other input modified')
            result['inplace'].append(dict(status='PASSED',layout=layout,alias=alias,launch_delta=1,guards_preserved=True,cpu_reference=metrics))
    reasons=('overlapping_output','partial_alias_up','partial_alias_gate','unsupported_up_float64','unsupported_gate_float64','unsupported_output_float64','gate_dtype_mismatch','output_dtype_mismatch','rank9')
    for reason in reasons:
        up=torch.zeros((3,5),dtype=dtype,device='cuda:0'); gate=torch.ones_like(up); output=torch.empty_like(up)
        if reason=='overlapping_output': output=torch.empty(20,dtype=dtype,device='cuda:0').as_strided((3,5),(1,1))
        elif reason.startswith('partial_alias'):
            shared=torch.zeros(20,dtype=dtype,device='cuda:0')
            if reason.endswith('up'): up=shared[:15].reshape(3,5)
            else: gate=shared[:15].reshape(3,5)
            output=shared[1:16].reshape(3,5)
        elif reason=='unsupported_up_float64': up=up.double()
        elif reason=='unsupported_gate_float64': gate=gate.double()
        elif reason=='unsupported_output_float64': output=output.double()
        elif reason=='gate_dtype_mismatch': gate=gate.half() if dtype!=torch.float16 else gate.float()
        elif reason=='output_dtype_mismatch': output=output.half() if dtype!=torch.float16 else output.float()
        else: up=torch.zeros((1,)*9,dtype=dtype,device='cuda:0'); gate=torch.ones_like(up); output=torch.empty_like(up)
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(up,gate,output)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected rejection: '+reason)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected call launched')
        result['rejections'].append(dict(status='PASSED',reason=reason,message=message,no_device_launch=True))
    stats=native.statistics(); device=native.device_statistics(); short={'float32':'f32','float16':'f16','bfloat16':'bf16'}[name]
    if stats['launches']!=28 or stats['module_loads']!=2 or device['types']!={t:28*int(t==short) for t in ('f32','f16','bf16')} or device['launches']!=device['rank1_launches']+device['rank8_launches']:
        raise RuntimeError('SwiGLU dispatch/cache/type matrix differs')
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
        gpu_numerical_validation_passed=False,swiglu_backend_verified=False,performance_speedup_verified=False,platform_compilation_required=False)
    try:
        if os.environ.get(VARIABLE)!=str(root): raise RuntimeError('Explicit SwiGLU root missing')
        report['enable_environment_variable']=VARIABLE
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI)); report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline differs')
        code=run([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',90)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code: raise RuntimeError('SwiGLU CPU checks failed')
        if args.cpu_only: report['status']='SWIGLU_CPU_PASSED_GPU_PENDING'
        else:
            for dtype in NAMES:
                path=args.output/(dtype+'.json'); code=run([sys.executable,str(Path(__file__).resolve()),'--worker',dtype,'--output',str(path)],args.output/(dtype+'.log'),180)
                worker=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT'); report['workers'].append(worker)
                if code or worker['status']!='PASSED': raise RuntimeError('SwiGLU GPU worker failed: '+dtype)
            report.update(status='SWIGLU_60_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,swiglu_backend_verified=True,
                numerical_cases_passed=60,replay_cases_passed=6,replay_executions_passed=12,inplace_cases_passed=18,rejection_cases_passed=27)
    except Exception: report.update(status='FAILED_SWIGLU_RUNTIME',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'swiglu_report.json',report)
    return 0 if report['status'] in ('SWIGLU_CPU_PASSED_GPU_PENDING','SWIGLU_60_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
