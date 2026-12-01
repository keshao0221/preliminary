"""Actual native metadata/generated ABI and CPU-only reduction checks."""
import argparse
import ast
import json
from math import prod
from pathlib import Path
import random
import struct
import types
import unittest
from native import Native

NATIVE=None
ROOT=None

def offset(index,shape,strides):
    result=0
    for size,stride in zip(reversed(shape),reversed(strides)):
        index,coordinate=divmod(index,size); result+=coordinate*stride
    return result

def cpu_definition(input,weight,epsilon=1e-5,simulate_zero_erasure=False):
    import torch
    path=Path(__file__).with_name('rms_norm_definition.py'); tree=ast.parse(path.read_text())
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='application')
    function.body.append(ast.Return(value=ast.Name(id='output',ctx=ast.Load())))
    def cast(value,dtype,bitcast=False):
        tensor=torch.as_tensor(value)
        if bitcast: return tensor.view(dtype)
        result=tensor.to(dtype)
        if simulate_zero_erasure and dtype in (torch.float16,torch.bfloat16):
            result=torch.where(result==0,torch.zeros_like(result),result)
        return result
    # Signed CPU integer views have the same sign-bit representation and avoid
    # requiring uint16/uint32 arithmetic support in the CPU Torch build.
    width=input.shape[-1];tile=128 if width<=128 else 1024 if width<=1024 else 8192
    namespace=dict(TILE=tile,libdevice=types.SimpleNamespace(rsqrt=torch.rsqrt),nl=types.SimpleNamespace(float32=torch.float32,uint32=torch.int32,uint16=torch.int16,cast=cast,where=torch.where,
        sum=lambda v,axis,keep_dims:v.sum(axis,keepdim=keep_dims),div_rn=lambda a,b:a/b,rsqrt=torch.rsqrt,reshape=torch.reshape,
        cumsum=lambda v,axis:torch.cumsum(v,dim=axis),arange=torch.arange,static_range=range,full=lambda shape,value,dtype:torch.full(shape,value,dtype=dtype)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[])),str(path),'exec'),namespace)
    # Each GPU program receives one padded (1,1,tile) row; execute that actual
    # DSL shape on CPU. This mathematical binding does not emulate GPU rounding.
    result=torch.empty_like(input);flat=result.reshape(-1,width);rows=input.reshape(-1,width)
    padded_weight=torch.zeros((1,1,tile),dtype=weight.dtype);padded_weight[...,:width]=weight
    for index,row in enumerate(rows):
        padded=torch.zeros((1,1,tile),dtype=input.dtype);padded[...,:width]=row
        flat[index].copy_(namespace['application'](padded,padded_weight,None,float(torch.tensor(epsilon)),width).reshape(-1)[:width].to(input.dtype))
    return flat.reshape(input.shape)

class Tests(unittest.TestCase):
    def verify(self,shape,is_,os_):
        layout=NATIVE.layout(shape,is_,os_); self.assertEqual(layout['elements'],prod(shape))
        self.assertEqual(layout['rows'],prod(shape[:-1])); self.assertEqual(prod(layout['shape']),prod(shape))
        self.assertEqual(layout['tile'],128 if shape[-1]<=128 else 1024 if shape[-1]<=1024 else 8192)
        if not prod(shape): return
        for strides,key in ((is_,'input'),(os_,'output')):
            for index in (0,prod(shape)//2,prod(shape)-1): self.assertEqual(offset(index,shape,strides),offset(index,layout['shape'],layout[key+'_strides']))
            self.assertEqual(layout[key+'_span'],1+sum((s-1)*d for s,d in zip(shape,strides)))
        path=ROOT/('tile'+str(layout['tile']))/'ninetoothed_generated.py'
        launch=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='launch_minimax_nine_rms_norm')
        class View:
            def __init__(self,role,strides): self.role,self.strides=role,strides
            def size(self,d): return layout['shape'][d]
            def stride(self,d): return self.strides[d]
        class Capture:
            def __getitem__(self,grid): self.grid=tuple(grid({})); return self.call
            def call(self,*values,**options): self.values=values
        capture=Capture(); namespace={'minimax_nine_rms_norm':capture}
        exec(compile(ast.Module(body=[launch],type_ignores=[]),str(path),'exec'),namespace)
        epsilon=struct.unpack('<f',struct.pack('<f',1e-5))[0]
        namespace['launch_minimax_nine_rms_norm'](View(0x10000,layout['input_strides']),View(0x20000,(0,0,1)),View(0x30000,layout['output_strides']),epsilon,shape[-1])
        self.assertEqual(capture.grid,(layout['rows'],))
        self.assertEqual(NATIVE.arguments(shape,is_,os_),[v.role if isinstance(v,View) else v for v in capture.values]+[0,0])

    def test_actual_generated_abi(self):
        from fixtures import fixtures
        for name,shape,is_,os_ in fixtures():
            with self.subTest(name=name): self.verify(shape,is_,os_)
        self.verify((3,7,128),(2**33,128,1),(896,128,1))

    def test_random_row_layouts(self):
        rng=random.Random(20261101)
        for _ in range(100):
            b,h,d=rng.randrange(1,8),rng.randrange(1,8),rng.choice((1,17,128,129,257,5376,8192))
            is_=(h*(d+3),d+3,1); os_=(h*(d+7),d+7,1)
            if rng.randrange(3)==0: is_=(0,is_[1],1)
            self.verify((b,h,d),is_,os_)

    def test_invalid_metadata(self):
        cases=[((17,),(1,),(1,),17,1),((1,2,3,17),(102,51,17,1),(102,51,17,1),17,1),((3,0),(0,1),(0,1),0,1),
               ((3,8193),(8193,1),(8193,1),8193,1),((3,17),(-17,1),(17,1),17,1),((3,17),(34,2),(17,1),17,1),
               ((3,17),(17,1),(1,1),17,1),((3,17),(17,1),(17,1),16,1),((3,17),(17,1),(17,1),17,2),
               ((2**31,17),(17,1),(17,1),17,1),((2**62,3,128),(384,128,1),(384,128,1),128,1)]
        for shape,is_,os_,weights,ws in cases:
            with self.subTest(shape=shape),self.assertRaises(RuntimeError): NATIVE.layout(shape,is_,os_,weights,ws)

    def test_cpu_backend_preserved(self):
        import torch
        from fixtures import PAIRS,reference
        for data,weight in PAIRS:
            input=torch.linspace(-3,4,85).reshape(5,17).to(getattr(torch,data)); w=torch.linspace(.5,1.5,17).to(getattr(torch,weight)); output=torch.empty_like(input)
            NATIVE.call(input,w,output,device=-1)
            torch.testing.assert_close(output.float(),reference(input,w).float(),rtol=5e-5 if data=='float32' else .02,atol=5e-5 if data=='float32' else .002)
        self.assertEqual(NATIVE.statistics()['launches'],0)

    def test_platform_fixture_preparation(self):
        import torch
        from fixtures import PAIRS,fixtures,allocate
        from runtime import compare
        for data,weight in PAIRS:
            for case in fixtures():
                _,_,_,_,backing,output,mask,expected=allocate(case,getattr(torch,data),getattr(torch,weight),device='cpu')
                output.copy_(expected); compare(output,expected); self.assertTrue(bool((backing[mask]==-57.5).all()))

    def test_actual_dsl_cpu_semantics(self):
        import torch
        from fixtures import PAIRS,fixtures,allocate
        from runtime import compare
        for data,weight in PAIRS:
            for case in fixtures():
                _,input,_,w,_,_,_,expected=allocate(case,getattr(torch,data),getattr(torch,weight),device='cpu')
                compare(cpu_definition(input,w),expected)

    def test_padding_and_epsilon(self):
        import torch
        from fixtures import reference
        for width in (1,17,128,129,5376):
            x=torch.linspace(-2,3,width).reshape(1,width); w=torch.linspace(.5,1.5,width)
            for epsilon in (0.,1e-12,1e-3,.5):
                expected=reference(x,w,epsilon); actual=cpu_definition(x,w,epsilon)
                torch.testing.assert_close(actual,expected,atol=5e-5,rtol=5e-5)
        # Explicitly padded zeros contribute zero to sum and the divisor remains D.
        x=torch.tensor([[1.,2.,3.]]); padded=torch.nn.functional.pad(x,(0,125))
        self.assertEqual(float((x*x).sum()),float((padded*padded).sum()))

    def test_low_precision_signed_zero_regression(self):
        import torch
        from fixtures import PAIRS,reference
        for data,weight in PAIRS:
            if data=='float32': continue
            x=torch.tensor([[1.,-1.,0.,-0.,1.,-1.,0.,-0.]],dtype=getattr(torch,data))
            w=torch.tensor([0.,0.,-1.,-1.,-0.,-0.,1.,1.],dtype=getattr(torch,weight))
            expected=reference(x,w)
            # Reproduce the signed-zero loss of multiply-plus-positive-zero.
            product=x.float()*w.float()
            erased=(product*torch.ones_like(product)+torch.zeros_like(product)).to(x.dtype)
            self.assertTrue(bool((torch.signbit(erased)!=torch.signbit(expected)).any()))
            actual=cpu_definition(x,w,simulate_zero_erasure=True)
            self.assertTrue(torch.equal(actual.view(torch.int16),expected.view(torch.int16)))

    def test_reference_zero_sign_contract(self):
        import torch
        from runtime import compare
        correct=torch.tensor([-0.,0.],dtype=torch.float16)
        legacy=torch.tensor([0.,0.],dtype=torch.float16)
        self.assertTrue(compare(correct,correct)['common_signed_zeros_match'])
        with self.assertRaisesRegex(RuntimeError,'Common zero signs differ'): compare(legacy,correct)
        value=compare(correct,legacy,reference_kind='legacy')
        self.assertEqual(value['common_zero_sign_mismatch_count'],1)
        self.assertTrue(value['legacy_fp16_zero_sign_difference_recorded'])
        with self.assertRaisesRegex(RuntimeError,'Common zero signs differ'): compare(legacy,correct,reference_kind='legacy')
        with self.assertRaises(AssertionError): compare(torch.tensor([1.],dtype=torch.float16),torch.tensor([2.],dtype=torch.float16),reference_kind='legacy')
        with self.assertRaises(AssertionError): compare(torch.tensor([float('nan')],dtype=torch.float16),torch.tensor([0.],dtype=torch.float16),reference_kind='legacy')
        for dtype in (torch.float32,torch.bfloat16):
            with self.assertRaisesRegex(RuntimeError,'Common zero signs differ'): compare(correct.to(dtype),legacy.to(dtype),reference_kind='legacy')

def main():
    global NATIVE,ROOT
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args(); ROOT=args.root.resolve(); NATIVE=Native(ROOT)
    import torch
    torch.set_num_threads(2)
    result=unittest.TextTestRunner(verbosity=2,failfast=True).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='RMS_NORM_CPU_LAYOUT_ABI_AND_FIXTURES_PASSED' if result.wasSuccessful() else 'FAILED',test_groups=result.testsRun,
        fixed_layout_cases=16,random_layout_cases=100,large_stride_abi_cases=1,invalid_metadata_cases=11,existing_cpu_cases=7,
        numerical_fixture_cases=112,actual_dsl_cpu_semantics_cases=112,epsilon_cases=20,signed_zero_regression_cases=6,
        simulated_backend_zero_erasure=True,reference_contract_regression_cases=8,gpu_executed=False,statistics=NATIVE.statistics(),failures=[str(e) for _,e in result.failures+result.errors])
    args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
    return 0 if result.wasSuccessful() else 2

if __name__=='__main__': raise SystemExit(main())
