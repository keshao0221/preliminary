"""CPU metadata/real generated ABI checks; no candidate GPU execution."""
import argparse
import ast
import json
from math import prod
from pathlib import Path
import random
import types
import unittest
from native import Native

NATIVE=None
ROOT=None

def offset(linear,shape,strides):
    value=0
    for size,stride in zip(reversed(shape),reversed(strides)):
        linear,index=divmod(linear,size); value+=index*stride
    return value

def strides_for(shape,order,gap):
    result=[0]*len(shape); value=gap
    for axis in order: result[axis]=value; value*=max(shape[axis],1)
    return result

def cpu_definition(up,gate):
    # Evaluate the actual DSL application's AST with CPU tensor primitives.
    # This checks formula/rounding semantics, not compiled GPU execution.
    import torch
    path=Path(__file__).with_name('swiglu_definition.py')
    tree=ast.parse(path.read_text()); function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='application')
    function.body.append(ast.Return(value=ast.Name(id='output',ctx=ast.Load())))
    tree=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    nl=types.SimpleNamespace(float32=torch.float32,float16=torch.float16,bfloat16=torch.bfloat16,
                            cast=lambda x,dtype:x.to(dtype),div_rn=lambda a,b:a/b)
    namespace=dict(nl=nl,libdevice=types.SimpleNamespace(fast_expf=torch.exp))
    exec(compile(tree,str(path),'exec'),namespace)
    return namespace['application'](up,gate,None).to(up.dtype)

class Tests(unittest.TestCase):
    def verify_view(self,shape,us,gs,os_):
        layout=NATIVE.layout(shape,us,gs,os_); count=prod(shape)
        self.assertEqual(layout['elements'],count)
        if not count: self.assertEqual(layout['grid'],0); return
        self.assertEqual(prod(layout['shape']),count)
        for original,key in ((us,'up'),(gs,'gate'),(os_,'output')):
            for index in (range(count) if count<=40 else [0,1,count//2,count-1]):
                self.assertEqual(offset(index,shape,original),offset(index,layout['shape'],layout[key+'_strides']))
            self.assertEqual(layout[key+'_span'],1+sum((s-1)*d for s,d in zip(shape,original)))
        rank=layout['rank']; source=ROOT/('rank'+str(rank))/'ninetoothed_generated.py'
        launch=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='launch_minimax_nine_swiglu')
        class View:
            def __init__(self,role,strides): self.role,self.strides=role,strides
            def size(self,i): return layout['shape'][8-rank+i]
            def stride(self,i): return self.strides[8-rank+i]
        class Capture:
            def __getitem__(self,grid): self.grid=tuple(grid({})); return self.call
            def call(self,*values,**options): self.values=values
        capture=Capture(); namespace={'minimax_nine_swiglu':capture}
        exec(compile(ast.Module(body=[launch],type_ignores=[]),str(source),'exec'),namespace)
        namespace['launch_minimax_nine_swiglu'](*(View(role,layout[key+'_strides']) for role,key in ((0x10000,'up'),(0x20000,'gate'),(0x30000,'output'))))
        self.assertEqual(capture.grid,(layout['grid'],))
        self.assertEqual(NATIVE.arguments(shape,us,gs,os_),[v.role if isinstance(v,View) else int(v) for v in capture.values]+[0,0])

    def test_layout_and_actual_generated_abi(self):
        from fixtures import fixtures
        for name,shape,us,gs,os_ in fixtures():
            with self.subTest(name=name): self.verify_view(shape,us,gs,os_)

    def test_random_view_invariants(self):
        rng=random.Random(20261101)
        for _ in range(150):
            rank=rng.randrange(1,9); shape=[rng.randrange(1,5) for _ in range(rank)]; strides=[]
            for t in range(3):
                order=list(range(rank)); rng.shuffle(order); values=strides_for(shape,order,rng.randrange(1,4))
                if t<2 and rng.randrange(3)==0: values[rng.randrange(rank)]=0
                strides.append(values)
            self.verify_view(shape,*strides)

    def test_joint_flattening_and_int64(self):
        self.assertEqual(NATIVE.layout((2,3,7),(42,14,2),(63,21,3),(84,28,4))['rank'],1)
        # A gate transpose must inhibit flattening even if up/output are flat.
        self.assertEqual(NATIVE.layout((33,65),(65,1),(1,33),(65,1))['rank'],8)
        self.verify_view((2**31+257,),(1,),(2,),(3,))
        self.assertEqual(NATIVE.layout((2**31+257,),(1,),(2,),(3,))['rank'],8)
        self.verify_view((2145,),(2**31+257,),(1,),(2,))
        # Evaluate the actual generated index preamble with typed CPU scalars.
        # This exposes pid*tile overflow that a launcher-only ABI check misses.
        import numpy as np
        layout=NATIVE.layout((2**31+257,),(1,),(2,),(3,))
        tree=ast.parse((ROOT/'rank8/ninetoothed_generated.py').read_text())
        kernel=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='minimax_nine_swiglu')
        values=NATIVE.arguments((2**31+257,),(1,),(2,),(3,))[:-2]
        namespace={arg.arg:np.int64(value) for arg,value in zip(kernel.args.args,values)}
        namespace['triton']=types.SimpleNamespace(language=types.SimpleNamespace(program_id=lambda axis:np.int32(layout['grid']-1)))
        preamble=[]
        for node in kernel.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='u' for t in node.targets): break
            preamble.append(node)
        exec(compile(ast.Module(body=preamble,type_ignores=[]),'generated_index_preamble','exec'),namespace)
        last=namespace['a_up_index_7']*np.int32(256)+np.int32(255)
        self.assertIsInstance(last,np.int64)
        self.assertEqual(int(last),layout['grid']*256-1)
        self.assertGreater(int(last),2**31)

    def test_reject_invalid_metadata(self):
        cases=[((2,)*9,(1,)*9,(1,)*9,(1,)*9),((3,5),(-5,1),(5,1),(5,1)),
               ((3,5),(5,1),(-5,1),(5,1)),((3,5),(5,1),(5,1),(0,1)),((3,5),(5,1),(5,1),(1,1)),
               ((2**63,),(1,),(1,),(1,)),((2**62,3),(3,1),(3,1),(3,1)),((2**31*256+1,),(1,),(1,),(1,))]
        for case in cases:
            with self.subTest(case=case),self.assertRaises(RuntimeError): NATIVE.layout(*case)

    def test_existing_cpu_swiglu(self):
        import torch
        from fixtures import reference
        for name in ('float32','float16','bfloat16'):
            dtype=getattr(torch,name); up=torch.linspace(-2,3,65).reshape(5,13).to(dtype); gate=torch.linspace(4,-3,65).reshape(5,13).to(dtype); output=torch.empty_like(up)
            NATIVE.call(up,gate,output,device=-1)
            torch.testing.assert_close(output.float(),reference(up,gate).float(),rtol=3e-5 if name=='float32' else .02,atol=3e-5 if name=='float32' else .002)
        self.assertEqual(NATIVE.statistics()['launches'],0)

    def test_numerical_fixture_preparation(self):
        import torch
        from fixtures import fixtures,allocate
        from runtime import compare
        for name in ('float32','float16','bfloat16'):
            for _,shape,us,gs,os_ in fixtures():
                _,_,_,_,backing,output,mask,expected=allocate(shape,us,gs,os_,getattr(torch,name),device='cpu')
                output.copy_(expected); compare(output,expected)
                self.assertTrue(bool((backing[mask]==-57.5).all()))

    def test_actual_dsl_cpu_semantics(self):
        import torch
        from fixtures import fixtures,allocate
        from runtime import compare
        for name in ('float32','float16','bfloat16'):
            for _,shape,us,gs,os_ in fixtures():
                _,up,_,gate,_,_,_,expected=allocate(shape,us,gs,os_,getattr(torch,name),device='cpu')
                compare(cpu_definition(up,gate),expected)
        up=torch.tensor([[1.,2.,3.]],dtype=torch.bfloat16); gate=torch.tensor([[.75,1.25,-2.]],dtype=torch.bfloat16)
        sig=torch.sigmoid(gate.float()).bfloat16().float()
        self.assertTrue(torch.equal(cpu_definition(up,gate),((gate.float()*sig)*up.float()).bfloat16()))

def main():
    global NATIVE,ROOT
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(); ROOT=args.root.resolve(); NATIVE=Native(ROOT)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='SWIGLU_CPU_LAYOUT_ABI_AND_FIXTURES_PASSED' if result.wasSuccessful() else 'FAILED',test_groups=result.testsRun,
        native_layout_fixture_cases=20,deterministic_random_view_cases=150,large_int64_abi_cases=2,generated_large_index_preamble_cases=1,invalid_metadata_cases=8,existing_cpu_swiglu_cases=3,
        numerical_fixture_preparation_cases=60,actual_dsl_cpu_semantics_cases=61,gpu_executed=False,statistics=NATIVE.statistics(),failures=[str(e) for _,e in result.failures+result.errors])
    args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
    return 0 if result.wasSuccessful() else 2

if __name__=='__main__': raise SystemExit(main())
