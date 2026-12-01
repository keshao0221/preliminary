"""CPU execution of Nine DSL AST plus actual generated ABI/layout checks."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import struct
import numpy as np
import torch
from native import Native

HERE=Path(__file__).resolve().parent

class TensorView:
    def __init__(self,array,dtype):self.array,self.dtype=array,dtype
    def __getitem__(self,index):
        coordinates=np.broadcast_arrays(*index);valid=np.ones(coordinates[0].shape,dtype=bool);safe=[]
        for n,coordinate in zip(self.array.shape,coordinates):
            valid &= (coordinate>=0)&(coordinate<n);safe.append(np.clip(coordinate,0,max(0,n-1)))
        return np.where(valid,self.array[tuple(safe)],0)

class Output:
    def __init__(self,b,h,row,m,d):self.values=(np.array([b]),np.array([h]),np.arange(row,row+m),np.arange(d))
    def offsets(self,axis):return self.values[axis]

class Language:
    float32=np.float32
    @staticmethod
    def cast(value,dtype):
        if dtype=='bfloat16':return torch.from_numpy(np.asarray(value,dtype=np.float32)).to(torch.bfloat16).float().numpy()
        return np.asarray(value,dtype=dtype)
    @staticmethod
    def dot(a,b,input_precision=None):return np.matmul(np.asarray(a,np.float32),np.asarray(b,np.float32))
    @staticmethod
    def sum(x,axis,keep_dims=False):return np.sum(x,axis=axis,keepdims=keep_dims)
    expand_dims=staticmethod(np.expand_dims);full=staticmethod(np.full)
    arange=staticmethod(np.arange);trans=staticmethod(np.transpose);where=staticmethod(np.where)
    exp=staticmethod(np.exp);maximum=staticmethod(np.maximum)
    @staticmethod
    def max(x,axis,keep_dims):return np.max(x,axis=axis,keepdims=keep_dims)

def dsl_function(tile):
    tree=ast.parse((HERE/'mha_definition.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='application')
    # Only the CPU fixture gains a return statement, never the device source.
    fn=copy.deepcopy(fn);fn.body.append(ast.Return(value=ast.Name(id='output',ctx=ast.Load())))
    namespace=dict(nl=Language,BLOCK_M=16,BLOCK_N=64,BLOCK_D=tile)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'explicit_cpu_mha_dsl_fixture','exec'),namespace)
    return namespace['application']

def dense_reference(q,k,v,causal,scale):
    # Independent CPU FP64 mathematical reference. All-masked rows are zero.
    hq,hk=q.shape[1],k.shape[1];groups=hq//hk
    k=np.repeat(k,groups,axis=1);v=np.repeat(v,groups,axis=1)
    scores=np.matmul(q.astype(np.float64),np.swapaxes(k.astype(np.float64),-1,-2))*scale
    if causal:
        allowed=np.arange(k.shape[2])[None,:]<=np.arange(q.shape[2])[:,None]+k.shape[2]-q.shape[2]
        scores=np.where(allowed[None,None,:,:],scores,-np.inf)
    maximum=np.max(scores,axis=-1,keepdims=True);maximum=np.where(np.isfinite(maximum),maximum,0)
    weights=np.exp(scores-maximum);den=np.sum(weights,axis=-1,keepdims=True)
    weights=weights/np.where(den>0,den,1)
    return np.matmul(weights,v.astype(np.float64))

def check_math():
    rng=np.random.default_rng(936);checks=[]
    cases=[(1,37,53,4,2,64,False),(2,7,23,4,2,33,True),(1,23,7,4,2,128,True),(1,1,1,1,1,128,False),(1,17,129,2,1,96,False)]
    for dtype in (np.float32,np.float16,'bfloat16'):
        for b,nq,nk,hq,hk,d,causal in cases:
            arrays=[Language.cast(rng.normal(0,.7,shape).astype(np.float32),dtype) for shape in ((b,hq,nq,d),(b,hk,nk,d),(b,hk,nk,d))]
            q,k,v=arrays;scale=np.float32(d**-.5);tile=64 if d<=64 else 128;fn=dsl_function(tile)
            actual=np.zeros((b,hq,nq,d),np.float32)
            for batch in range(b):
                for head in range(hq):
                    for start in range(0,nq,16):
                        block=fn(Output(batch,head,start,16,tile),*(TensorView(x,dtype) for x in arrays),scale,nk,nq,hq//hk,int(causal))[0,0]
                        actual[batch,head,start:min(start+16,nq),:]=block[:min(16,nq-start),:d]
            expected=dense_reference(q,k,v,causal,scale)
            tolerance=3e-5 if dtype==np.float32 else 3e-3 if dtype==np.float16 else 2e-2
            np.testing.assert_allclose(actual,expected,rtol=tolerance,atol=tolerance)
            if causal and nq>nk:assert np.count_nonzero(actual[:,:,:nq-nk])==0
            checks.append(dict(dtype=str(dtype),shape=[b,nq,nk,hq,hk,d],causal=causal,max_absolute_error=float(np.max(np.abs(actual-expected)))))
    return checks

def check_abi(native,root):
    count=0
    for tile in (64,128):
        report=json.loads((root/('tile'+str(tile))/'generation_report.json').read_text())
        for fixture in report['fixtures']:
            shapes=[[s[0],s[2],s[1],s[3]] for s in fixture['shapes']]
            strides=[[s[0],s[2],s[1],s[3]] for s in fixture['strides']]
            meta=native.layout(shapes,strides)
            assert meta['shapes']==[list(s) for s in fixture['shapes']] and meta['strides']==[list(s) for s in fixture['strides']]
            assert meta['grid']==fixture['grid'][0]
            scale=fixture['arguments'][0]['value'];arguments=native.arguments(shapes,strides,scale)
            pointers={'output':0x10000,'query':0x20000,'key':0x30000,'value':0x40000}
            expected=[pointers[a['role']] if 'role' in a else struct.unpack('<I',struct.pack('<f',a['value']))[0] if a['name']=='e_scale' else a['value'] for a in fixture['arguments']]+[0,0]
            assert arguments==expected,'C++ launch ABI differs from real Nine launcher'
            count+=1
    rng=random.Random(936)
    for _ in range(180):
        b,nq,nk,hk,group,d=[rng.randint(1,n) for n in (3,200,200,5,3,128)];hq=hk*group
        shapes=[[b,nq,hq,d],[b,nq,hq,d],[b,nk,hk,d],[b,nk,hk,d]];strides=[]
        for _,n,h,dim in shapes:
            sd=rng.choice((1,2,3));sh=dim*sd+rng.randint(0,4);sn=h*sh+rng.randint(0,4);sb=n*sn+rng.randint(0,4)
            strides.append([sb,sn,sh,sd])
        meta=native.layout(shapes,strides)
        assert meta['grid']==b*hq*((nq+15)//16) and meta['tile']==(64 if d<=64 else 128)
        assert meta['spans']==[1+sum((n-1)*s for n,s in zip(shape,stride)) for shape,stride in zip(shapes,strides)]
        count+=1
    return count

def check_rejections(native):
    s=[[1,17,4,64] for _ in range(4)];t=[[4352,256,64,1] for _ in range(4)];count=0
    variants=[]
    for tag,tensor,axis,value in (('width',1,3,129),('groups',2,2,3),('negative',1,1,-1),('key_batch',2,0,2)):
        q=copy.deepcopy(s);q[tensor][axis]=value;variants.append((q,t))
    q=copy.deepcopy(t);q[0]=[4352,1,1,1];variants.append((s,q))
    q=copy.deepcopy(t);q[1][0]=2**63-1;q[1][1]=2**63-1;variants.append((s,q))
    q=copy.deepcopy(s);q[0][0]=q[1][0]=q[2][0]=q[3][0]=2**31;variants.append((q,t))
    for shape,stride in variants:
        try:native.layout(shape,stride)
        except RuntimeError:count+=1
        else:raise AssertionError('Invalid MHA metadata accepted')
    for pointers in ([0x10000]*4,[0x10000,0x10002,0x30000,0x40000],[2**64-2,0x20000,0x30000,0x40000]):
        try:native.alias(s,t,pointers)
        except RuntimeError:count+=1
        else:raise AssertionError('Aliased or overflowing MHA addresses accepted')
    try:native.arguments(s,t,float('nan'))
    except RuntimeError:count+=1
    else:raise AssertionError('Nonfinite scale accepted')
    return count

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);a=p.parse_args()
    native=Native(a.root);before=[native.statistics(d) for d in range(8)]
    math=check_math();abi=check_abi(native,a.root);rejections=check_rejections(native)
    assert before==[native.statistics(d) for d in range(8)]
    from backend_compat import normalize_gep_flags
    sample='  %1 = getelementptr inbounds nuw i8, ptr %p, i64 %n\n  %2 = fadd float %a, %b\n'
    assert normalize_gep_flags(sample)==sample.replace('getelementptr inbounds nuw','getelementptr inbounds')
    assert normalize_gep_flags('x = add nuw i64 1, 2')=='x = add nuw i64 1, 2'
    report=dict(status='NINE_MHA_DSL_MATH_AND_GENERATED_ABI_CPU_VERIFIED',math_cases=math,actual_generated_abi_and_layout_cases=abi,
                rejection_cases=rejections,backend_syntax_cases=2,nine_counters_unchanged=True,gpu_executed=False,
                actual_model_executed=False,cpu_dsl_fixture_is_not_gpu_validation=True)
    a.report.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='math_cases'}))

if __name__=='__main__':main()
