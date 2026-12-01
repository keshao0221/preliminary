"""Platform-only numerical validation of the real NineToothed RMSNorm backend."""
import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import torch
from fixtures import PAIRS,fixtures,allocate,patterns,reference
from native import Native,PAIRS as SHORT_PAIRS
from ordered_validation import validate as validate_ordered

NAMES=tuple(a+'_'+w for a,w in PAIRS)
VARIABLE='INFINICORE_NINETOOTHED_RMS_NORM_ROOT'
WORKER_PROGRESS={}
WORKER_NATIVE=None

def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2)+'\n')

def compare(output,expected,reference_kind='cpu'):
    if reference_kind not in ('cpu','legacy'): raise ValueError('Unknown reference kind')
    tolerance=5e-5 if output.dtype==torch.float32 else 2e-3 if output.dtype==torch.float16 else 2e-2
    actual=output.float().cpu(); wanted=expected.float().cpu()
    torch.testing.assert_close(actual,wanted,rtol=tolerance,atol=tolerance,equal_nan=True)
    zeros=(actual==0)&(wanted==0)
    mismatch=zeros&(torch.signbit(actual)!=torch.signbit(wanted))
    mismatch_count=int(mismatch.sum())
    legacy_zero_exception=reference_kind=='legacy' and output.dtype==torch.float16 and (
        not mismatch_count or bool(torch.signbit(actual[mismatch]).all()) and bool((~torch.signbit(wanted[mismatch])).all()))
    details=None
    if mismatch_count:
        mismatch=zeros&(torch.signbit(actual)!=torch.signbit(wanted))
        flat=mismatch.flatten().nonzero().flatten()[:8]
        original=output.detach().cpu().contiguous().flatten()
        reference_bits=expected.detach().cpu().contiguous().flatten()
        bits_dtype=torch.int32 if output.dtype==torch.float32 else torch.int16
        bit_mask=0xffffffff if output.dtype==torch.float32 else 0xffff
        details=dict(shape=list(output.shape),dtype=str(output.dtype),count=int(mismatch.sum()),flat_indices=flat.tolist(),
            actual_bits=[hex(int(v)&bit_mask) for v in original.view(bits_dtype)[flat]],
            expected_bits=[hex(int(v)&bit_mask) for v in reference_bits.view(bits_dtype)[flat]])
        if not legacy_zero_exception: raise RuntimeError('Common zero signs differ: '+json.dumps(details))
    finite=torch.isfinite(wanted); errors=(actual[finite]-wanted[finite]).abs(); allowance=tolerance+tolerance*wanted[finite].abs()
    return dict(max_finite_absolute_error=float(errors.max()) if errors.numel() else 0.,tolerance=tolerance,
        max_tolerance_ratio=float((errors/allowance).max()) if errors.numel() else 0.,
        unexpected_nonfinite_count=int((~torch.isfinite(actual)&finite).sum()),expected_nonfinite_count=int((~finite).sum()),
        reference_kind=reference_kind,common_signed_zeros_match=mismatch_count==0,common_zero_sign_mismatch_count=mismatch_count,
        legacy_fp16_zero_sign_difference_recorded=bool(mismatch_count and legacy_zero_exception),zero_sign_difference_details=details)

def byte_equal(a,b): return torch.equal(a.cpu().contiguous().view(torch.uint8),b.cpu().contiguous().view(torch.uint8))

def check_guards(base,mask):
    if not bool((base.cpu()[mask]==-57.5).all()): raise RuntimeError('Output guard modified')

@contextmanager
def legacy_reference():
    previous=os.environ.pop(VARIABLE,None)
    try: yield
    finally:
        if previous is not None: os.environ[VARIABLE]=previous

def gpu_worker(root,name):
    global WORKER_NATIVE
    WORKER_PROGRESS.clear(); WORKER_PROGRESS.update(status='RUNNING',pair=name,cases=[],replays=[],inplace=[],rejections=[],active_check=dict(stage='initialization'))
    launch=validate_ordered(root)
    torch.set_num_threads(2); torch.cuda.set_device(0)
    arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','')
    if arch.split(':')[0]!='gfx936': raise RuntimeError('Expected gfx936')
    index=NAMES.index(name); data_name,weight_name=PAIRS[index]; data_dtype=getattr(torch,data_name); weight_dtype=getattr(torch,weight_name)
    native=Native(root); WORKER_NATIVE=native
    mapped=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if line.split()[-1].endswith('/libinfinicore_cpp_api.so')})
    if mapped!=[str(root/'libinfinicore_cpp_api.so')]: raise RuntimeError('Wrong core loaded')
    result=WORKER_PROGRESS; result.update(arch=arch,mapped_core_paths=mapped,ordered_backend=launch)
    for case in fixtures():
        layout,shape,is_,os_=case
        result['active_check']=dict(stage='numerical',layout=layout,shape=list(shape),reference='cpu')
        base,input,wb,weight,backing,output,mask,expected=allocate(case,data_dtype,weight_dtype)
        old_input=base.cpu().clone(); old_weight=wb.cpu().clone(); metadata=native.layout(shape,is_,os_)
        torch.cuda.synchronize(0); before=native.statistics(); native.call(input,weight,output); after=native.statistics(); launches=int(metadata['rows']>0)
        if after['launches']-before['launches']!=launches: raise RuntimeError('RMSNorm dispatch missing')
        if launches and (after['last_device']!=0 or not after['last_stream'] or after['last_grid']!=metadata['rows'] or after['last_width']!=shape[-1] or after['last_tile']!=metadata['tile']): raise RuntimeError('RMSNorm device/stream/geometry differs')
        metrics=compare(output,expected); check_guards(backing,mask)
        if not byte_equal(base,old_input) or not byte_equal(wb,old_weight): raise RuntimeError('Read-only input/weight changed')
        legacy=None
        if launches:
            result['active_check']['reference']='legacy'
            _,_,_,_,other_base,other,other_mask,_=allocate(case,data_dtype,weight_dtype)
            torch.cuda.synchronize(0)
            with legacy_reference(): native.call(input,weight,other)
            if native.statistics()['launches']!=after['launches']: raise RuntimeError('Legacy used candidate')
            legacy=compare(output,other,reference_kind='legacy'); check_guards(other_base,other_mask)
        result['cases'].append(dict(status='PASSED',layout=layout,shape=list(shape),input_strides=list(is_),output_strides=list(os_),tile=metadata['tile'],shared_bytes=launch['shared_bytes'],host_threads=launch['threads'],legacy_layout_shared_bytes=metadata['shared'],
            launch_delta=launches,cpu_reference=metrics,legacy_reference=legacy,output_guards_preserved=True,inputs_byte_identical=True))
    for case in (fixtures()[3],fixtures()[7]):
        result['active_check']=dict(stage='record_and_replay',layout=case[0],shape=list(case[1]))
        base,input,wb,weight,backing,output,mask,_=allocate(case,data_dtype,weight_dtype)
        torch.cuda.synchronize(0); before=native.statistics(); native.call(input,weight,output,mode=1)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Recording executed a kernel')
        try:
            phases=[]
            for phase in (1,2):
                result['active_check']['phase']=phase
                cpu=patterns(base.numel(),data_dtype,phase); wc=patterns(wb.numel(),weight_dtype,phase+100)
                base.copy_(cpu); wb.copy_(wc); backing.fill_(-57.5)
                expected=reference(cpu.as_strided(case[1],case[2],1),wc[1:1+case[1][-1]])
                torch.cuda.synchronize(0); before=native.statistics(); native.replay(); after=native.statistics()
                if after['launches']-before['launches']!=1 or after['module_loads']!=before['module_loads']: raise RuntimeError('Replay/cache differs')
                check_guards(backing,mask)
                if not byte_equal(base,cpu) or not byte_equal(wb,wc): raise RuntimeError('Replay mutated read-only data')
                phases.append(dict(phase=phase,launch_delta=1,module_load_delta=0,**compare(output,expected)))
            result['replays'].append(dict(status='PASSED',layout=case[0],phases=phases))
        finally: native.replay(release=True)
    for case in (fixtures()[3],fixtures()[7]):
        result['active_check']=dict(stage='inplace',layout=case[0],shape=list(case[1]))
        base,input,wb,weight,_,_,_,_=allocate(case,data_dtype,weight_dtype)
        original=base.cpu().clone(); old_weight=wb.cpu().clone(); expected=reference(input.cpu(),weight.cpu())
        mask=torch.ones(base.numel(),dtype=torch.bool); mask.as_strided(case[1],case[2],1).fill_(False)
        torch.cuda.synchronize(0); before=native.statistics(); native.call(input,weight,input); after=native.statistics()
        if after['launches']-before['launches']!=1: raise RuntimeError('In-place RMSNorm not executed')
        metrics=compare(input,expected)
        if not byte_equal(base.cpu()[mask],original[mask]) or not byte_equal(wb,old_weight): raise RuntimeError('In-place guard/weight changed')
        result['inplace'].append(dict(status='PASSED',layout=case[0],launch_delta=1,guards_preserved=True,cpu_reference=metrics))
    reasons=('overlapping_output','partial_alias','weight_output_alias','input_float64','weight_float64','output_float64','unsupported_pair',
             'output_dtype_mismatch','rank4','width0','width8193','input_last_stride','weight_stride','weight_length','epsilon_negative','epsilon_nan')
    for reason in reasons:
        result['active_check']=dict(stage='rejection',reason=reason)
        input=torch.zeros((3,17),dtype=data_dtype,device='cuda:0'); weight=torch.ones(17,dtype=weight_dtype,device='cuda:0'); output=torch.empty_like(input); epsilon=1e-5
        if reason=='overlapping_output': output=torch.empty(25,dtype=data_dtype,device='cuda:0').as_strided((3,17),(1,1))
        elif reason=='partial_alias':
            shared=torch.zeros(80,dtype=data_dtype,device='cuda:0'); input=shared[:51].reshape(3,17); output=shared[1:52].reshape(3,17)
        elif reason=='weight_output_alias':
            shared=torch.zeros(80,dtype=data_dtype,device='cuda:0'); weight=shared[1:18]; output=shared[1:52].reshape(3,17)
        elif reason=='input_float64': input=input.double()
        elif reason=='weight_float64': weight=weight.double()
        elif reason=='output_float64': output=output.double()
        elif reason=='unsupported_pair': input=input.float(); output=output.float(); weight=weight.half()
        elif reason=='output_dtype_mismatch': output=output.half() if data_dtype!=torch.float16 else output.float()
        elif reason=='rank4': input=input.reshape(1,1,3,17); output=output.reshape(1,1,3,17)
        elif reason in ('width0','width8193'):
            width=0 if reason=='width0' else 8193; input=torch.zeros((3,width),dtype=data_dtype,device='cuda:0'); output=torch.empty_like(input); weight=torch.ones(width,dtype=weight_dtype,device='cuda:0')
        elif reason=='input_last_stride': input=torch.zeros((3,34),dtype=data_dtype,device='cuda:0')[:,::2]
        elif reason=='weight_stride': weight=torch.ones(34,dtype=weight_dtype,device='cuda:0')[::2]
        elif reason=='weight_length': weight=weight[:-1]
        elif reason=='epsilon_negative': epsilon=-1e-5
        elif reason=='epsilon_nan': epsilon=float('nan')
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(input,weight,output,epsilon=epsilon)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected rejection: '+reason)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected call launched')
        result['rejections'].append(dict(status='PASSED',reason=reason,message=message,no_device_launch=True))
    stats=native.statistics(); device=native.device_statistics()
    if stats['launches']!=21 or stats['module_loads']!=3 or device['pairs']!={p:21*int(p==SHORT_PAIRS[index]) for p in SHORT_PAIRS} or sum(device['tiles'].values())!=21 or min(device['tiles'].values())<=0:
        raise RuntimeError('RMSNorm dispatch/cache/type/tile matrix differs')
    result.update(status='PASSED',statistics=stats,device_statistics=device,device_graph_capture_verified=False,active_check=None)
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
        except Exception:
            report=dict(WORKER_PROGRESS); report.update(status='FAILED',pair=args.worker,traceback=traceback.format_exc())
            if WORKER_NATIVE is not None:
                report.update(statistics_on_failure=WORKER_NATIVE.statistics(),device_statistics_on_failure=WORKER_NATIVE.device_statistics())
        write_json(args.output,report); print(json.dumps(report),flush=True); return 0 if report['status']=='PASSED' else 2
    report=dict(status='RUNNING',schema_version=1,workers=[],actual_model_executed=False,h3_model_integration_verified=False,
                gpu_numerical_validation_passed=False,rms_norm_backend_verified=False,performance_speedup_verified=False,platform_compilation_required=False,
                reference_contract_version=3,cpu_common_zero_signs_strict=True,legacy_fp16_common_zero_sign_differences='record_known_legacy_defect',
                numerical_and_nonfinite_checks_unchanged=True)
    try:
        report['ordered_backend']=validate_ordered(root)
        if os.environ.get(VARIABLE)!=str(root): raise RuntimeError('Explicit RMSNorm root missing')
        report['enable_environment_variable']=VARIABLE
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI)); report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline differs')
        code=run([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',60)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code: raise RuntimeError('RMSNorm CPU checks failed')
        if args.cpu_only: report['status']='RMS_NORM_CPU_PASSED_GPU_PENDING'
        else:
            failures=[]
            for pair in NAMES:
                path=args.output/(pair+'.json')
                try:
                    code=run([sys.executable,str(Path(__file__).resolve()),'--worker',pair,'--output',str(path)],args.output/(pair+'.log'),40)
                    worker=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT',pair=pair)
                except Exception:
                    code=2; worker=dict(status='FAILED_OR_TIMED_OUT',pair=pair,traceback=traceback.format_exc())
                report['workers'].append(worker)
                if code or worker['status']!='PASSED': failures.append(pair)
            if failures: raise RuntimeError('RMSNorm GPU workers failed: '+', '.join(failures))
            report.update(status='RMS_NORM_112_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,rms_norm_backend_verified=True,
                numerical_cases_passed=112,replay_cases_passed=14,replay_executions_passed=28,inplace_cases_passed=14,rejection_cases_passed=112)
    except Exception: report.update(status='FAILED_RMS_NORM_RUNTIME',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'rms_norm_report.json',report)
    return 0 if report['status'] in ('RMS_NORM_CPU_PASSED_GPU_PENDING','RMS_NORM_112_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
