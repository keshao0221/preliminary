"""CPU checks of generated indexing/masks and native ABI; no GPU execution."""
import argparse
import ast
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from native import Native,encode
from fixtures import cases,fixture,reference,compare

ROOT=None
NATIVE=None

class View:
    def __init__(self,pointer,shape,strides): self.pointer,self.shape,self.strides=pointer,shape,strides
    def size(self,i): return self.shape[i]
    def stride(self,i): return self.strides[i]

class Capture:
    def __getitem__(self,grid): self.grid=tuple(grid({})); return self.call
    def call(self,*values,**options): self.values=values

def capture_launch(tensors,params,which,pointers=None):
    source=ROOT/'ninetoothed_generated.py'; tree=ast.parse(source.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='launch_minimax_nine_mrope')
    capture=Capture(); namespace={'minimax_nine_mrope':capture}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    pointers=pointers or [0x10000+i*0x100000 for i in range(7)]
    views=[]
    for i in (which,which+2,4,5,6):
        tensor=tensors[i]; shape=list(tensor.shape); strides=list(tensor.stride())
        if i<4: shape=[shape[0],shape[1]//params[0],params[0]]; strides=[strides[0],params[0],1]
        if i==6 and len(shape)==1: shape=[3,shape[0]]; strides=[0,strides[0]]
        views.append(View(pointers[i],shape,strides))
    namespace['launch_minimax_nine_mrope'](*views,params[1]//2,*params[2:],tensors[4].shape[0])
    return capture

class Pointer:
    def __init__(self,array,offset=0,writes=None): self.array,self.offset,self.writes=array,offset,writes
    def __add__(self,offset): return Pointer(self.array,self.offset+offset,self.writes)

class CPULanguage:
    float32=np.float32
    def __init__(self): self.pid=0
    def program_id(self,axis): return self.pid
    @staticmethod
    def arange(start,end): return np.arange(start,end,dtype=np.int64)
    @staticmethod
    def where(condition,a,b): return np.where(condition,a,b)
    @staticmethod
    def cast(value,dtype): return np.asarray(value).astype(dtype)
    @staticmethod
    def expand_dims(value,axis): return np.expand_dims(value,axis)
    @staticmethod
    def load(pointer,mask=True,other=0):
        offsets,valid=np.broadcast_arrays(np.asarray(pointer.offset,dtype=np.int64),np.asarray(mask,dtype=bool))
        selected=offsets[valid]
        if selected.size and (selected.min()<0 or selected.max()>=len(pointer.array)): raise RuntimeError('Generated masked load is out of storage')
        result=np.full(offsets.shape,other,dtype=pointer.array.dtype); result[valid]=pointer.array[selected]
        return result
    @staticmethod
    def store(pointer,values,mask=True):
        offsets,values,valid=np.broadcast_arrays(np.asarray(pointer.offset,dtype=np.int64),values,np.asarray(mask,dtype=bool))
        selected=offsets[valid]
        if selected.size and (selected.min()<0 or selected.max()>=len(pointer.array)): raise RuntimeError('Generated masked store is out of storage')
        pointer.array[selected]=values[valid]
        np.add.at(pointer.writes,selected,1)

def emulate_generated(tensors,params,which):
    # Execute the saved generated AST with CPU array primitives. This checks
    # indexing, masking and formula lowering, not compiled GPU numerical behavior.
    node=copy.deepcopy(next(n for n in ast.parse((ROOT/'ninetoothed_generated.py').read_text()).body
                            if isinstance(n,ast.FunctionDef) and n.name=='minimax_nine_mrope'))
    node.decorator_list=[]
    for arg in node.args.args: arg.annotation=None
    language=CPULanguage(); namespace={'triton':SimpleNamespace(language=language)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),'saved_ninetoothed_generated','exec'),namespace)
    pointers=[]
    for i,tensor in enumerate(tensors):
        flat=tensor.as_strided((tensor.untyped_storage().nbytes()//tensor.element_size(),),(1,),0)
        array=flat.long().numpy().copy() if i==6 else flat.float().numpy().copy()
        pointers.append(Pointer(array,tensor.storage_offset(),np.zeros(array.size,dtype=np.int64)))
    capture=capture_launch(tensors,params,which,pointers)
    values=[v.pointer if isinstance(v,View) else v for v in capture.values]
    with np.errstate(invalid='ignore'):
        for pid in range(capture.grid[0]):
            language.pid=pid; namespace['minimax_nine_mrope'](*values)
    out=tensors[which]; ptr=pointers[which]
    indices=out.storage_offset()+np.arange(out.shape[0])[:,None]*out.stride(0)+np.arange(out.shape[1])[None,:]
    mask=np.zeros(ptr.array.size,dtype=bool); mask[indices.flatten()]=True
    if not np.all(ptr.writes[mask]==1) or np.any(ptr.writes[~mask]): raise RuntimeError('Generated output coverage/guards differ')
    if not np.all(ptr.array[~mask]==np.float32(-57.5)): raise RuntimeError('Generated store changed guards')
    return torch.from_numpy(ptr.array[indices]).to(out.dtype)

class Tests(unittest.TestCase):
    def test_generated_launcher_matches_actual_native_abi(self):
        rng=random.Random(20261031)
        values=list(cases())
        for _ in range(40):
            head=rng.choice((6,64,100,128,129,256,384)); half=rng.randrange(3,head//2+1)
            first=rng.randrange(1,half-1); second=rng.randrange(1,half-first)
            values.append((rng.randrange(0,35),rng.randrange(1,4),rng.randrange(1,4),head,half*2,(first,second,half-first-second),bool(rng.randrange(2)),rng.choice(('axes','holes','sequential'))))
        for case in values:
            tensors,params,_=fixture(case,torch.float32,torch.int64,device='cpu')
            for which in (0,1):
                native=NATIVE.layout(encode(tensors),params,which); captured=capture_launch(tensors,params,which)
                expected=[v.pointer if isinstance(v,View) else int(v) for v in captured.values]+[0,0]
                self.assertEqual(native['arguments'],expected); self.assertEqual(captured.grid,(native['grids'][which],))

    def test_saved_generated_indexing_and_math_on_cpu(self):
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for posdtype in (torch.int32,torch.int64):
                for case in cases():
                    if case[0]>100: continue
                    tensors,params,_=fixture(case,dtype,posdtype,device='cpu')
                    for which in (0,1):
                        with self.subTest(dtype=dtype,posdtype=posdtype,case=case,which=which):
                            expected=reference(tensors[which+2],*tensors[4:],params)
                            compare(emulate_generated(tensors,params,which),expected)

    def test_reject_invalid_or_overflowing_metadata(self):
        tensors,params,_=fixture(cases()[2],torch.float32,torch.int64,device='cpu')
        original=encode(tensors); bad=[]
        for value,index in [(-1,15),(0,16),(1,3),(0,6*4+1),(47,6*4+2),(2**62,15)]:
            raw=original.copy(); raw[index]=value; bad.append((raw,params))
        for index,value in [(0,0),(1,95),(1,192),(2,15),(5,2)]:
            p=params.copy(); p[index]=value; bad.append((original,p))
        raw=original.copy()
        for i in range(4): raw[6*i+1]=2**31
        raw[6*6+1]=2**31; bad.append((raw,params))
        for raw,p in bad:
            with self.subTest(metadata=raw,params=p),self.assertRaises(RuntimeError): NATIVE.layout(raw,p)

    def test_all_platform_fixtures_and_reference_shapes(self):
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for posdtype in (torch.int32,torch.int64):
                for case in cases():
                    tensors,params,_=fixture(case,dtype,posdtype,device='cpu')
                    NATIVE.layout(encode(tensors),params)
                    for which in (0,1):
                        self.assertEqual(reference(tensors[which+2],*tensors[4:],params).shape,tensors[which].shape)
        self.assertEqual(NATIVE.statistics()['launches'],0)

def main():
    global ROOT,NATIVE
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--report',type=Path,required=True); args=parser.parse_args()
    ROOT=args.root.resolve(); NATIVE=Native(ROOT); torch.set_num_threads(2)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='MROPE_CPU_ABI_GENERATED_INDEXING_AND_FIXTURES_PASSED' if result.wasSuccessful() else 'FAILED',test_groups=result.testsRun,
        generated_launcher_abi_cases=104,cpu_generated_source_cases=132,platform_fixture_preparation_cases=72,
        generated_source_emulation_is_not_gpu_execution=True,gpu_executed=False,actual_model_executed=False,statistics=NATIVE.statistics(),
        failures=[str(error) for _,error in result.failures+result.errors])
    args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
    return 0 if result.wasSuccessful() else 2

if __name__=='__main__': raise SystemExit(main())
