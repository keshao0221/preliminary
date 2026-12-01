"""Target numerical tests of the real NineToothed-backed InfiniCore cast_."""
import argparse
import importlib.metadata
import json
from math import prod
import os
from pathlib import Path
import signal
import subprocess
import sys
import traceback

import torch
from native import Native

NAMES=('float32','float16','bfloat16')

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def patterns(count,dtype,phase=0):
    generator=torch.Generator().manual_seed(20261031+phase)
    values=torch.randn(count,generator=generator)*3.25
    edges=torch.tensor([0.,-0.,float('inf'),-float('inf'),float('nan'),65504.,-65504.,1.00048828125,1.00390625,
        2**-24,2**-25,2**-126,2**-133,-2**-133,3.4028234663852886e38,-3.4028234663852886e38])
    if count: values[:min(count,len(edges))]=edges[:min(count,len(edges))]
    return values.to(dtype)

def fixtures():
    return [
        ('scalar',(),(),()),('tail17',(17,),(1,),(1,)),
        ('matrix',(33,65),(65,1),(65,1)),('rank3_tail',(2,3,257),(771,257,1),(771,257,1)),
        ('offset_holes',(33,65),(132,2),(197,3)),
        ('transpose_input',(5,7),(1,5),(7,1)),('transpose_output',(5,7),(7,1),(1,5)),
        ('broadcast_outer',(2,3,7),(0,7,1),(21,7,1)),
        ('permuted_rank3',(2,3,5),(3,1,6),(1,10,2)),
        ('rank8',(2,)*8,(128,64,32,16,8,4,2,1),(1,2,4,8,16,32,64,128)),
        ('channels_last',(2,3,5,7),(105,1,21,3),(105,35,7,1)),
        ('empty_rank2',(0,3),(3,1),(3,1)),('empty_rank3',(3,0,5),(5,5,1),(5,5,1)),
        ('large_tail',(2,4097),(4097,1),(4097,1)),
        ('row_gaps',(3,5,7),(120,21,2),(200,25,3)),
        ('broadcast_inner',(3,257),(1,0),(257,1))]

def allocate(shape,inputs,outputs,input_dtype,output_dtype,device='cuda:0'):
    empty=prod(shape)==0
    input_span=0 if empty else 1+sum((s-1)*d for s,d in zip(shape,inputs))
    output_span=0 if empty else 1+sum((s-1)*d for s,d in zip(shape,outputs))
    cpu_base=patterns(input_span+2,input_dtype)
    input_base=cpu_base.to(device)
    source=input_base.as_strided(shape,inputs,storage_offset=1)
    output_base=torch.full((output_span+2,),-57.5,dtype=output_dtype,device=device)
    output=output_base.as_strided(shape,outputs,storage_offset=1)
    mask=torch.ones(output_span+2,dtype=torch.bool)
    mask.as_strided(shape,outputs,storage_offset=1).fill_(False)
    expected=cpu_base.as_strided(shape,inputs,storage_offset=1).to(output_dtype)
    return input_base,source,output_base,output,mask,expected

def compare(output,backing,mask,expected):
    actual=output.cpu()
    torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
    if not torch.equal(torch.signbit(actual[expected==0]),torch.signbit(expected[expected==0])):
        raise RuntimeError('Signed zero differs')
    if not bool((backing.cpu()[mask]==-57.5).all()): raise RuntimeError('Output guard modified')
    finite=torch.isfinite(expected)
    errors=(actual[finite].float()-expected[finite].float()).abs()
    return dict(max_finite_absolute_error=float(errors.max()) if errors.numel() else 0.,
        expected_nonfinite_count=int((~finite).sum()),unexpected_nonfinite_count=int((~torch.isfinite(actual)&finite).sum()),
        signed_zero_verified=True,output_guards_preserved=True)

def gpu_worker(root,input_name):
    torch.cuda.set_device(0)
    arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','')
    if arch.split(':')[0]!='gfx936': raise RuntimeError('Expected gfx936, got '+arch)
    native=Native(root)
    cases=[]; graphs=[]; rejections=[]
    for output_name in NAMES:
        for name,shape,inputs,outputs in fixtures():
            input_base,source,backing,output,mask,expected=allocate(shape,inputs,outputs,getattr(torch,input_name),getattr(torch,output_name))
            layout=native.layout(shape,inputs,outputs)
            torch.cuda.synchronize(0)
            before=native.statistics(); native.call(source,output); after=native.statistics()
            expected_launches=1 if prod(shape) else 0
            if after['launches']-before['launches']!=expected_launches: raise RuntimeError('Real cast_ did not dispatch the expected NineToothed kernel')
            if expected_launches and (not after['last_stream'] or after['last_device']!=0 or after['last_grid']!=layout['grid']): raise RuntimeError('Stream/device/grid evidence mismatch')
            route='rank'+str(layout['rank'])+'_launches'
            if after[route]-before[route]!=expected_launches: raise RuntimeError('Wrong normalized-layout kernel route')
            cases.append(dict(name=name,input_dtype=input_name,output_dtype=output_name,shape=list(shape),input_strides=list(inputs),output_strides=list(outputs),
                normalized_rank=layout['rank'],status='PASSED',launch_delta=after['launches']-before['launches'],module_load_delta=after['module_loads']-before['module_loads'],
                stream=after['last_stream'] if expected_launches else None,**compare(output,backing,mask,expected)))
        # Framework recorded-operator replay, with stable buffers and changed
        # contents on each replay. This does not claim HIP device-graph capture.
        for name,shape,inputs,outputs in (fixtures()[2],fixtures()[5]):
            input_base,source,backing,output,mask,expected=allocate(shape,inputs,outputs,getattr(torch,input_name),getattr(torch,output_name))
            torch.cuda.synchronize(0)
            native.call(source,output,mode=1)
            try:
                replay=[]
                for phase in (1,2):
                    cpu=patterns(input_base.numel(),source.dtype,phase)
                    input_base.copy_(cpu); backing.fill_(-57.5)
                    expected=cpu.as_strided(shape,inputs,storage_offset=1).to(output.dtype)
                    torch.cuda.synchronize(0)
                    before=native.statistics(); native.replay(); after=native.statistics()
                    if after['launches']-before['launches']!=1 or after['module_loads']!=before['module_loads']:
                        raise RuntimeError('Replay launch or module cache reuse failed')
                    replay.append(dict(phase=phase,**compare(output,backing,mask,expected)))
                graphs.append(dict(input_dtype=input_name,output_dtype=output_name,layout=name,status='PASSED',replays=replay))
            finally: native.replay(release=True)
    dtype=getattr(torch,input_name)
    # An identical self view is a valid no-op, and must not launch a copy kernel.
    same=torch.arange(17,dtype=torch.float32).to(dtype).to('cuda:0')
    torch.cuda.synchronize(0); before=native.statistics(); native.call(same,same)
    if native.statistics()['launches']!=before['launches']: raise RuntimeError('Identical view should be a no-op')
    for name in ('overlapping_output','aliased_spans','unsupported_float64','rank9'):
        if name=='overlapping_output':
            source=torch.zeros((3,5),dtype=dtype,device='cuda:0')
            output=torch.zeros(20,dtype=dtype,device='cuda:0').as_strided((3,5),(1,1))
        elif name=='aliased_spans':
            shared=torch.zeros(20,dtype=dtype,device='cuda:0'); source,output=shared[:17],shared[1:18]
        elif name=='unsupported_float64':
            source=torch.zeros(17,dtype=torch.float64,device='cuda:0'); output=torch.zeros(17,dtype=dtype,device='cuda:0')
        else:
            source=torch.zeros((1,)*9,dtype=dtype,device='cuda:0'); output=torch.zeros_like(source)
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(source,output)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected explicit rejection: '+name)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected call launched a kernel')
        rejections.append(dict(name=name,status='PASSED',message=message,no_device_launch=True))
    stats=native.statistics()
    if stats['module_loads']!=6: raise RuntimeError('Expected one retained module per type pair and layout rank')
    return dict(status='PASSED',input_dtype=input_name,arch=arch,cases=cases,recorded_operator_replay=graphs,
        rejections=rejections,identical_view_noop_verified=True,statistics=stats,device_graph_capture_tested=False)

def run_process(command,log_path,timeout):
    with log_path.open('wb') as log:
        # Workers do not spawn child processes. Keep them in the entry's group
        # so its overall timeout can terminate the complete verification tree.
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        try: return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill(); process.wait(); raise RuntimeError('Worker timeout: '+str(log_path.name))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cpu-only',action='store_true')
    parser.add_argument('--worker',choices=NAMES)
    args=parser.parse_args(); root=Path(__file__).resolve().parent
    if args.worker:
        try: result=gpu_worker(root,args.worker)
        except Exception: result=dict(status='FAILED',traceback=traceback.format_exc())
        write_json(args.output,result); print(json.dumps(result),flush=True)
        return 0 if result['status']=='PASSED' else 2
    report=dict(schema_version=1,status='NOT_STARTED',cases=[],gpu_numerical_validation_passed=False,infinicore_cast_backend_verified=False,h3_generation_verified=False,
        performance_speedup_verified=False,platform_compilation_required=False)
    try:
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI))
        report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline mismatch')
        code=run_process([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',60)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code or report['cpu']['status']!='CPU_LAYOUT_ABI_AND_EXISTING_BACKEND_PASSED': raise RuntimeError('CPU integration checks failed')
        if args.cpu_only: report['status']='NINETOOTHED_CAST_CPU_PASSED_GPU_PENDING'
        else:
            for dtype in NAMES:
                path=args.output/(dtype+'.json')
                code=run_process([sys.executable,str(Path(__file__).resolve()),'--worker',dtype,'--output',str(path)],args.output/(dtype+'.log'),180)
                result=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT')
                report['cases'].append(result)
                if code or result['status']!='PASSED': raise RuntimeError('GPU Cast worker failed: '+dtype)
            report.update(status='NINETOOTHED_CAST_144_CASES_AND_REPLAY_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,infinicore_cast_backend_verified=True,
                numerical_cases_passed=sum(len(r['cases']) for r in report['cases']),
                recorded_operator_replay_cases_passed=sum(len(r['recorded_operator_replay']) for r in report['cases']),
                rejection_cases_passed=sum(len(r['rejections']) for r in report['cases']))
    except Exception:
        report.update(status='FAILED_NINETOOTHED_CAST',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'cast_report.json',report)
    return 0 if report['status'] in ('NINETOOTHED_CAST_CPU_PASSED_GPU_PENDING','NINETOOTHED_CAST_144_CASES_AND_REPLAY_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
