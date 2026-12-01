"""Check native layout/ABI invariants and preservation of the existing CPU path."""
import argparse
import ast
import json
from math import prod
from pathlib import Path
import random
import unittest

from native import Native

NATIVE=None
ROOT=None

def offset(linear,shape,strides):
    result=0
    for size,stride in zip(reversed(shape),reversed(strides)):
        linear,index=divmod(linear,size); result+=index*stride
    return result

def strides_for(shape,order,gap):
    result=[0]*len(shape); value=gap
    for axis in order:
        result[axis]=value; value*=max(shape[axis],1)
    return result

class Tests(unittest.TestCase):
    def verify_view(self,shape,inputs,outputs):
        layout=NATIVE.layout(shape,inputs,outputs)
        count=prod(shape)
        self.assertEqual(layout['elements'],count)
        if not count:
            self.assertEqual(layout['grid'],0); return
        self.assertEqual(prod(layout['shape']),count)
        indices=range(count) if count<=40 else [0,1,count//2,count-1]
        for index in indices:
            self.assertEqual(offset(index,shape,inputs),offset(index,layout['shape'],layout['input_strides']))
            self.assertEqual(offset(index,shape,outputs),offset(index,layout['shape'],layout['output_strides']))
        self.assertEqual(layout['input_span'],1+sum((s-1)*d for s,d in zip(shape,inputs)))
        self.assertEqual(layout['output_span'],1+sum((s-1)*d for s,d in zip(shape,outputs)))
        # Evaluate only the real generated launch function on CPU descriptors.
        rank=layout['rank']
        source=ROOT/('rank'+str(rank))/'ninetoothed_generated.py'
        launch=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='launch_minimax_nine_silu')
        class View:
            def __init__(self,role,strides): self.role,self.strides=role,strides
            def size(self,i): return layout['shape'][8-rank+i]
            def stride(self,i): return self.strides[8-rank+i]
        class Capture:
            def __getitem__(self,grid): self.grid=tuple(grid({})); return self.call
            def call(self,*values,**options): self.values=values
        capture=Capture(); namespace={'minimax_nine_silu':capture}
        exec(compile(ast.Module(body=[launch],type_ignores=[]),str(source),'exec'),namespace)
        namespace['launch_minimax_nine_silu'](View(0x10000,layout['input_strides']),View(0x20000,layout['output_strides']))
        self.assertEqual(capture.grid,(layout['grid'],))
        expected=[v.role if isinstance(v,View) else int(v) for v in capture.values]+[0,0]
        self.assertEqual(NATIVE.arguments(shape,inputs,outputs),expected)

    def test_layout_and_actual_generated_abi(self):
        cases=[((),(),()),((17,),(1,),(1,)),((33,65),(65,1),(65,1)),((33,65),(132,2),(197,3)),((3,5),(1,3),(5,1)),((2,3,7),(0,7,1),(21,7,1)),((2,)*8,(128,64,32,16,8,4,2,1),(1,2,4,8,16,32,64,128)),((0,3),(3,1),(3,1)),((1,1,1),(77,9,3),(20,2,1))]
        for shape,inputs,outputs in cases:
            with self.subTest(shape=shape): self.verify_view(shape,inputs,outputs)

    def test_random_view_invariants(self):
        rng=random.Random(20261031)
        for _ in range(150):
            rank=rng.randrange(1,9); shape=[rng.randrange(1,5) for _ in range(rank)]
            in_order=list(range(rank)); out_order=list(range(rank)); rng.shuffle(in_order); rng.shuffle(out_order)
            inputs=strides_for(shape,in_order,rng.randrange(1,4)); outputs=strides_for(shape,out_order,rng.randrange(1,4))
            if rng.randrange(3)==0: inputs[rng.randrange(rank)]=0
            self.verify_view(shape,inputs,outputs)

    def test_flattening_and_int64_metadata(self):
        self.assertEqual(NATIVE.layout((2,3,7),(21,7,1),(21,7,1))['rank'],1)
        self.assertEqual(NATIVE.layout((33,65),(65,1),(1,33))['rank'],8)
        self.verify_view((2**31+257,),(1,),(1,))

    def test_reject_ambiguous_or_overflowing_metadata(self):
        cases=[((2,)*9,(1,)*9,(1,)*9),((3,5),(-5,1),(5,1)),((3,5),(5,1),(0,1)),((3,5),(5,1),(1,1)),((2**63,),(1,),(1,)),((2**62,3),(3,1),(3,1)),((2**31*256+1,),(1,),(1,))]
        for shape,inputs,outputs in cases:
            with self.subTest(shape=shape),self.assertRaises(RuntimeError): NATIVE.layout(shape,inputs,outputs)

    def test_existing_cpu_silu_path(self):
        import torch
        for name in ('float32','float16','bfloat16'):
            source=torch.linspace(-3,4,65).to(getattr(torch,name)); output=torch.empty_like(source)
            NATIVE.call(source,output,device=-1)
            torch.testing.assert_close(output.float(),torch.nn.functional.silu(source.float()).to(source.dtype).float(),rtol=3e-5 if name=='float32' else .02,atol=3e-5 if name=='float32' else .002)
        self.assertEqual(NATIVE.statistics()['launches'],0)

    def test_platform_numerical_fixture_preparation(self):
        import torch
        from fixtures import fixtures,allocate
        from runtime import compare
        for name in ('float32','float16','bfloat16'):
            dtype=getattr(torch,name)
            for _,shape,inputs,outputs in fixtures():
                _,source,backing,output,mask,expected=allocate(shape,inputs,outputs,dtype,dtype,device='cpu')
                output.copy_(expected)
                compare(output,expected,source)
                self.assertTrue(bool((backing[mask]==-57.5).all()))


def main():
    global NATIVE,ROOT
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args(); ROOT=args.root.resolve(); NATIVE=Native(ROOT)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='SILU_CPU_LAYOUT_ABI_AND_FIXTURES_PASSED' if result.wasSuccessful() else 'FAILED',test_groups=result.testsRun,
        native_layout_fixture_cases=9,deterministic_random_view_cases=150,large_int64_abi_cases=1,invalid_metadata_cases=7,existing_cpu_silu_cases=3,numerical_fixture_preparation_cases=48,
        gpu_executed=False,statistics=NATIVE.statistics(),failures=[str(e) for _,e in result.failures+result.errors])
    args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report)); return 0 if result.wasSuccessful() else 2

if __name__=='__main__': raise SystemExit(main())
