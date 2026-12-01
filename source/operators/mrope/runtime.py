"""Platform component validation; actual model inference is a later stage."""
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
from native import Native
from fixtures import cases,fixture,reference,compare,guards_preserved,tail_identical

DATA=('float16','bfloat16','float32')
POSITIONS=('int32','int64')
ROOT_VARIABLE='INFINICORE_NINETOOTHED_MROPE_ROOT'

def write_json(path,value): Path(path).write_text(json.dumps(value,indent=2)+'\n')

@contextmanager
def legacy_reference():
    value=os.environ.pop(ROOT_VARIABLE,None)
    try: yield
    finally:
        if value is not None: os.environ[ROOT_VARIABLE]=value

def verify_output(tensors,params,backings):
    metrics=[]
    for i in range(2):
        expected=reference(tensors[i+2],tensors[4],tensors[5],tensors[6],params)
        metrics.append(compare(tensors[i],expected))
        if not guards_preserved(backings[i],tensors[i]): raise RuntimeError('Output guard modified')
        if not tail_identical(tensors[i],tensors[i+2],params): raise RuntimeError('Unrotated tail changed')
    return metrics

def gpu_worker(root,data_name):
    torch.set_num_threads(2)
    torch.cuda.set_device(0); arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','')
    if arch.split(':')[0]!='gfx936': raise RuntimeError('Expected gfx936')
    native=Native(root); result=dict(status='RUNNING',data_dtype=data_name,arch=arch,cases=[],replays=[],rejections=[])
    paths=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if line.split()[-1].endswith('/libinfinicore_cpp_api.so')})
    if paths!=[str(root/'libinfinicore_cpp_api.so')]: raise RuntimeError('Unexpected loaded InfiniCore library: '+str(paths))
    result['mapped_core_paths']=paths
    dtype=getattr(torch,data_name)
    for pos_name in POSITIONS:
        for case in cases():
            tensors,params,backings=fixture(case,dtype,getattr(torch,pos_name))
            torch.cuda.synchronize(0); before=native.statistics(); native.call(tensors,params); after=native.statistics()
            if after['launches']-before['launches']!=2*int(case[0]>0): raise RuntimeError('Real MRoPE API dispatch count differs')
            if case[0] and (after['last_stream']==0 or after['last_device']!=0): raise RuntimeError('Stream/device evidence missing')
            metrics=verify_output(tensors,params,backings)
            if case[0]:
                other=[torch.empty_like(tensors[0]),torch.empty_like(tensors[1]),*tensors[2:]]
                with legacy_reference(): native.call(other,params)
                if native.statistics()['launches']!=after['launches']: raise RuntimeError('Legacy reference used candidate')
                legacy=[compare(tensors[i],other[i]) for i in range(2)]
            else:
                legacy=[]  # Old MRoPE launches grid.x=0; do not submit an invalid reference launch.
            result['cases'].append(dict(status='PASSED',case=list(case),position_dtype=pos_name,
                input_shapes=[list(t.shape) for t in tensors],input_strides=[list(t.stride()) for t in tensors],
                launch_delta=after['launches']-before['launches'],cpu_reference=metrics,legacy_reference=legacy,
                output_guards_preserved=True,unrotated_tail_byte_identical=True))
        tensors,params,backings=fixture(cases()[5],dtype,getattr(torch,pos_name))
        torch.cuda.synchronize(0); native.call(tensors,params,mode=1)
        try:
            phases=[]
            for phase in (1,2):
                changed,_,_=fixture(cases()[5],dtype,getattr(torch,pos_name),phase=phase)
                for index in (2,3,6): tensors[index].copy_(changed[index])
                for i in (0,1): backings[i].fill_(-57.5)
                torch.cuda.synchronize(0); before=native.statistics(); native.replay(); after=native.statistics()
                if after['launches']-before['launches']!=2 or after['module_loads']!=before['module_loads']: raise RuntimeError('Recorded replay/module cache differs')
                phases.append(dict(phase=phase,cpu_reference=verify_output(tensors,params,backings)))
            result['replays'].append(dict(status='PASSED',position_dtype=pos_name,phases=phases))
        finally: native.replay(release=True)
    for name in ('odd_rotary','large_rotary','bad_sections','zero_head','bad_output_shape','bad_cache_width','bad_position_shape',
                 'output_column_stride','overlapping_output_rows','output_input_alias','output_output_alias','unsupported_data','unsupported_positions','mismatched_dtype'):
        tensors,params,_=fixture(cases()[2],dtype,torch.int64)
        if name=='odd_rotary': params[1]=95
        elif name=='large_rotary': params[1]=192
        elif name=='bad_sections': params[2]=15
        elif name=='zero_head': params[0]=0
        elif name=='bad_output_shape': tensors[0]=tensors[0][:,:-1]
        elif name=='bad_cache_width': tensors[4]=tensors[4][:,:-1]
        elif name=='bad_position_shape': tensors[6]=torch.zeros((7,3),dtype=torch.int64,device='cuda:0')
        elif name=='output_column_stride': tensors[0]=torch.empty((7,768),dtype=dtype,device='cuda:0')[:,::2]
        elif name=='overlapping_output_rows': tensors[0]=tensors[0].as_strided(tensors[0].shape,(1,1))
        elif name=='output_input_alias': tensors[0]=tensors[2]
        elif name=='output_output_alias': tensors[1]=tensors[0][:,:128]
        elif name=='unsupported_data': tensors=[t.double() if i<6 else t for i,t in enumerate(tensors)]
        elif name=='unsupported_positions': tensors[6]=tensors[6].float()
        elif name=='mismatched_dtype': tensors[4]=tensors[4].float() if dtype!=torch.float32 else tensors[4].half()
        torch.cuda.synchronize(0); before=native.statistics()
        try: native.call(tensors,params)
        except RuntimeError as error: message=str(error)
        else: raise RuntimeError('Expected rejection: '+name)
        if native.statistics()['launches']!=before['launches']: raise RuntimeError('Rejected call launched a kernel')
        result['rejections'].append(dict(name=name,status='PASSED',message=message,no_device_launch=True))
    stats=native.statistics()
    if stats['module_loads']!=2: raise RuntimeError('Expected two position-type modules per worker')
    device_stats=native.device_statistics()
    short={'float16':'f16','bfloat16':'bf16','float32':'f32'}[data_name]
    expected={data+'_'+pos:26*int(data==short) for data in ('f16','bf16','f32') for pos in ('i32','i64')}
    if stats['launches']!=52 or device_stats['pairs']!=expected or device_stats['launches']!=sum(expected.values()): raise RuntimeError('Per-device dtype matrix differs')
    result.update(status='PASSED',statistics=stats,device_statistics=device_stats,device_graph_capture_verified=False)
    return result

def run(command,log,timeout):
    with log.open('wb') as stream:
        child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try: return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired: child.kill(); child.wait(); raise RuntimeError('Worker timed out: '+log.name)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); parser.add_argument('--cpu-only',action='store_true'); parser.add_argument('--worker',choices=DATA)
    args=parser.parse_args(); root=Path(__file__).resolve().parent
    if args.worker:
        try: report=gpu_worker(root,args.worker)
        except Exception: report=dict(status='FAILED',data_dtype=args.worker,traceback=traceback.format_exc())
        write_json(args.output,report); print(json.dumps(report),flush=True); return 0 if report['status']=='PASSED' else 2
    report=dict(status='RUNNING',schema_version=1,workers=[],gpu_numerical_validation_passed=False,mrope_backend_verified=False,
        actual_model_executed=False,h3_model_integration_verified=False,performance_speedup_verified=False,platform_compilation_required=False)
    try:
        if os.environ.get(ROOT_VARIABLE)!=str(root): raise RuntimeError('Explicit NineToothed MRoPE root is missing or differs from payload')
        report['enable_environment_variable']=ROOT_VARIABLE
        baseline=dict(torch=str(torch.__version__),distribution=importlib.metadata.version('torch'),hip=torch.version.hip,cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI)); report['baseline']=baseline
        if baseline!=dict(torch='2.9.0',distribution='2.9.0+das.opt1.dtk2604',hip='6.3.26093',cxx11_abi=True): raise RuntimeError('Vendor baseline mismatch')
        code=run([sys.executable,str(root/'test_cpu.py'),'--root',str(root),'--report',str(args.output/'cpu.json')],args.output/'cpu.log',90)
        report['cpu']=json.loads((args.output/'cpu.json').read_text())
        if code: raise RuntimeError('CPU metadata/ABI validation failed')
        if args.cpu_only: report['status']='MROPE_CPU_PASSED_GPU_PENDING'
        else:
            for name in DATA:
                path=args.output/(name+'.json'); code=run([sys.executable,str(Path(__file__).resolve()),'--worker',name,'--output',str(path)],args.output/(name+'.log'),180)
                worker=json.loads(path.read_text()) if path.is_file() else dict(status='NO_REPORT'); report['workers'].append(worker)
                if code or worker['status']!='PASSED': raise RuntimeError('MRoPE GPU worker failed: '+name)
            report.update(status='MROPE_72_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING',gpu_numerical_validation_passed=True,mrope_backend_verified=True,
                numerical_cases_passed=sum(len(w['cases']) for w in report['workers']),replay_cases_passed=sum(len(w['replays']) for w in report['workers']),
                rejection_cases_passed=sum(len(w['rejections']) for w in report['workers']))
    except Exception: report.update(status='FAILED_MROPE_RUNTIME',traceback=traceback.format_exc()); print(report['traceback'],flush=True)
    write_json(args.output/'mrope_report.json',report)
    return 0 if report['status'] in ('MROPE_CPU_PASSED_GPU_PENDING','MROPE_72_NUMERICAL_AND_REPLAY_CASES_PASSED_H3_PENDING') else 2

if __name__=='__main__': raise SystemExit(main())
