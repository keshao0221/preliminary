"""Numerical validation of NineToothed-backed real InfiniCore H3 rotary cache."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from contextlib import contextmanager
import torch
from native import Native

INPUTS=('int32','int64','float16','bfloat16','float32','float64')
OUTPUTS=('float16','bfloat16','float32')
ROOT_VARIABLE='INFINICORE_NINETOOTHED_H3_ROTARY_ROOT'

def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2)+'\n')

def reference(positions,dim,theta,dtype):
    theta=float(torch.tensor(theta,dtype=torch.float32))
    frequency=1./(theta**(torch.arange(dim,dtype=torch.float32)/dim))
    angles=(positions.float().unsqueeze(-1)*frequency).flatten(1)
    return torch.cat((angles.cos(),angles.sin()),dim=-1).to(dtype)

def cases():
    return [(0,16,10000.,'contiguous'),(1,16,10000.,'contiguous'),(7,16,10000.,'holes'),(17,7,37.,'transposed'),
        (33,16,10000.,'contiguous'),(129,16,10000.,'holes'),(19,32,2.,'contiguous'),(17,1,10000.,'rounding'),
        (31,64,.5,'broadcast'),(3,16,10000.,'edge_values')]

def fixture(rows,dim,input_dtype,output_dtype,layout,phase=0,device='cuda:0'):
    stride=(8,2) if layout=='holes' else (1,rows+2) if layout=='transposed' else (0,1) if layout=='broadcast' else (3,1)
    span=0 if not rows else 1+(rows-1)*stride[0]+2*stride[1]
    values=(((torch.arange(span+2,dtype=torch.float64)*7+phase*11)%251)-125)/4
    if not input_dtype.is_floating_point: values=values.round()
    if layout=='rounding':
        special=[2**24+1,2**24+3,-(2**24+1),123.456,.125,-.25]
        for i in range(len(values)): values[i]=special[i%len(special)]
    if layout=='edge_values' and input_dtype.is_floating_point:
        values[:min(len(values),5)]=torch.tensor([0.,-0.,float('inf'),-float('inf'),float('nan')])[:min(len(values),5)]
    cpu=values.to(input_dtype); base=cpu.to(device); positions=base.as_strided((rows,3),stride,1)
    backing=torch.full((rows*6*dim+2,),-57.5,dtype=output_dtype,device=device)
    output=backing[1:-1].view(rows,6*dim)
    cpu_positions=cpu.as_strided((rows,3),stride,1)
    return base,positions,backing,output,cpu_positions

def compare(actual,expected,dtype):
    tolerance=2e-2 if dtype==torch.bfloat16 else 2e-3 if dtype==torch.float16 else 3e-5
    actual=actual.float().cpu(); expected=expected.float().cpu()
    torch.testing.assert_close(actual,expected,rtol=tolerance,atol=tolerance,equal_nan=True)
    finite=torch.isfinite(expected)
    if not torch.equal(torch.signbit(actual[expected==0]),torch.signbit(expected[expected==0])): raise RuntimeError('Signed zero differs')
    error=(actual[finite]-expected[finite]).abs()
    return dict(max_finite_absolute_error=float(error.max()) if error.numel() else 0.,tolerance=tolerance,
        expected_nonfinite_count=int((~finite).sum()),unexpected_nonfinite_count=int((~torch.isfinite(actual)&finite).sum()),signed_zero_verified=True)

@contextmanager
def legacy_reference():
    value=os.environ.pop(ROOT_VARIABLE,None)
    try: yield
    finally:
        if value is not None: os.environ[ROOT_VARIABLE]=value

def gpu_worker(root,input_name):
    torch.cuda.set_device(0); arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','')
    if arch.split(':')[0]!='gfx936': raise RuntimeError('Expected gfx936')
    native=Native(root); result=dict(status='RUNNING',input_dtype=input_name,arch=arch,cases=[],replays=[],rejections=[])
    for output_name in OUTPUTS:
        dtype=getattr(torch,output_name)
        for rows,dim,theta,layout in cases():
            base,positions,backing,output,cpu_positions=fixture(rows,dim,getattr(torch,input_name),dtype,layout)
            expected=reference(cpu_positions,dim,theta,dtype)
            torch.cuda.synchronize(0); before=native.statistics(); native.call(positions,output,theta); after=native.statistics()
            if after['launches']-before['launches']!=int(rows>0): raise RuntimeError('Real rotary API did not dispatch the expected NineToothed kernel')
            if rows and (after['last_stream']==0 or after['last_device']!=0): raise RuntimeError('Stream/device evidence missing')
            metrics=compare(output,expected,dtype)
            if not bool((backing[[0,-1]].cpu()==-57.5).all()): raise RuntimeError('Output guard modified')
            # Old HIP code is used only as a separate test reference. The
            # candidate remains required to show its own host launch increment.
            other=torch.empty_like(output)
            with legacy_reference(): native.call(positions,other,theta)
            if native.statistics()['launches']!=after['launches']: raise RuntimeError('Legacy reference unexpectedly used the candidate')
            legacy=compare(output,other,dtype)
            result['cases'].append(dict(status='PASSED',rows=rows,frequency_dim=dim,theta=theta,layout=layout,output_dtype=output_name,
                position_strides=list(positions.stride()),launch_delta=after['launches']-before['launches'],module_load_delta=after['module_loads']-before['module_loads'],
                cpu_reference=metrics,legacy_reference=legacy,output_guards_preserved=True))
        base,positions,backing,output,cpu_positions=fixture(17,16,getattr(torch,input_name),dtype,'holes')
        torch.cuda.synchronize(0); native.call(positions,output,10000.,mode=1)
        try:
            phases=[]
            for phase in (1,2):
                cpu=(((torch.arange(base.numel(),dtype=torch.float64)*7+phase*13)%251)-125)/4
                if not positions.dtype.is_floating_point: cpu=cpu.round()
                cpu=cpu.to(positions.dtype); base.copy_(cpu); backing.fill_(-57.5); torch.cuda.synchronize(0)
                before=native.statistics(); native.replay(); after=native.statistics()
                if after['launches']-before['launches']!=1 or after['module_loads']!=before['module_loads']: raise RuntimeError('Recorded rotary replay/cache failed')
                metrics=compare(output,reference(cpu.as_strided((17,3),(8,2),1),16,10000.,dtype),dtype)
                if not bool((backing[[0,-1]].cpu()==-57.5).all()): raise RuntimeError('Replay changed guard')
                phases.append(dict(phase=phase,**metrics))
            result['replays'].append(dict(status='PASSED',output_dtype=output_name,phases=phases))
        finally: native.replay(release=True)
    _,positions,_,output,_=fixture(3,16,getattr(torch,input_name),torch.float32,'contiguous')
    for name in ('theta_zero','theta_nan','theta_inf','bad_width','mismatched_rows','noncontiguous_output','unsupported_output','unsupported_positions','alias'):
        source,target,theta=positions,output,10000.
        if name.startswith('theta_'): theta={'theta_zero':0.,'theta_nan':float('nan'),'theta_inf':float('inf')}[name]
        elif name=='bad_width': target=torch.empty((3,95),device='cuda:0')
        elif name=='mismatched_rows': target=torch.empty((4,96),device='cuda:0')
        elif name=='noncontiguous_output': target=torch.empty((3,192),device='cuda:0')[:,::2]
        elif name=='unsupported_output': target=output.double()
        elif name=='unsupported_positions': source=positions.to(torch.int8)
        else:
            storage=torch.zeros((3,96),device='cuda:0'); source=storage[:,:3]; target=storage
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(source,target,theta)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected explicit rejection: '+name)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected rotary call launched a kernel')
        result['rejections'].append(dict(name=name,status='PASSED',message=message,no_device_launch=True))
    stats=native.statistics()
    if stats['module_loads']!=3: raise RuntimeError('Expected three cached output-type modules per input worker')
    result.update(status='PASSED',statistics=stats,device_graph_capture_verified=False)
    return result

def run(command,log,timeout):
    with log.open('wb') as stream:
        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try: return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired: child.kill(); child.wait(); raise RuntimeError('Worker timed out: '+log.name)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--cpu-only',action='store_true'); parser.add_argument('--worker',choices=INPUTS)
    args=parser.parse_args(); root=Path(__file__).resolve().parent
    if args.worker:
        try: report=gpu_worker(root,args.worker)
        except Exception: report=dict(status='FAILED',input_dtype=args.worker,traceback=traceback.format_exc())
        write_json(args.output,report); print(json.dumps(report),flush=True); return 0 if report['status']=='PASSED' else 2
    report=dict(status='RUNNING',schema_version=1,workers=[],gpu_numerical_validation_passed=False,rotary_backend_verified=False,h3_model_integration_verified=False,
        performance_speedup_verified=False,platform_compilation_required=False)
    try:
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI)); report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline mismatch')
        code=run([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',60)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code: raise RuntimeError('CPU metadata/ABI validation failed')
        if args.cpu_only: report['status']='ROTARY_CPU_PASSED_GPU_PENDING'
        else:
            for name in INPUTS:
                path=args.output/(name+'.json'); code=run([sys.executable,str(Path(__file__).resolve()),'--worker',name,'--output',str(path)],args.output/(name+'.log'),120)
                worker=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT'); report['workers'].append(worker)
                if code or worker['status']!='PASSED': raise RuntimeError('Rotary GPU worker failed: '+name)
            report.update(status='ROTARY_180_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,rotary_backend_verified=True,
                numerical_cases_passed=sum(len(w['cases']) for w in report['workers']),replay_cases_passed=sum(len(w['replays']) for w in report['workers']),rejection_cases_passed=sum(len(w['rejections']) for w in report['workers']))
    except Exception: report.update(status='FAILED_ROTARY_RUNTIME',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'rotary_report.json',report)
    return 0 if report['status'] in ('ROTARY_CPU_PASSED_GPU_PENDING','ROTARY_180_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
