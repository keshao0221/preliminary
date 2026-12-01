"""CPU-only host ABI/layout tests and numerical fixture preparation checks."""
import argparse
import ast
import json
from pathlib import Path
import random
import struct
import unittest
from native import Native

NATIVE=None
ROOT=None

class Tests(unittest.TestCase):
    def verify(self,rows,dim,s0,s1,theta):
        data=NATIVE.layout(rows,dim,s0,s1,theta)
        self.assertEqual(data['output_span'],rows*6*dim)
        self.assertEqual(data['input_span'],1+(rows-1)*s0+2*s1 if rows else 0)
        source=ROOT/'ninetoothed_generated.py'
        launch=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='launch_minimax_nine_h3_rotary')
        class View:
            def __init__(self,pointer,strides): self.pointer,self.strides=pointer,strides
            def size(self,i): return (rows,3,dim)[i]
            def stride(self,i): return self.strides[i]
        class Capture:
            def __getitem__(self,grid): self.grid=tuple(grid({})); return self.call
            def call(self,*values,**options): self.values=values
        capture=Capture(); namespace={'minimax_nine_h3_rotary':capture}
        exec(compile(ast.Module(body=[launch],type_ignores=[]),str(source),'exec'),namespace)
        namespace['launch_minimax_nine_h3_rotary'](View(0x20000,(6*dim,dim,1)),View(0x20000+3*dim*4,(6*dim,dim,1)),View(0x10000,(s0,s1,0)),float(theta),float(dim))
        expected=[v.pointer if isinstance(v,View) else struct.unpack('<I',struct.pack('<f',v))[0] if isinstance(v,float) else int(v) for v in capture.values]+[0,0]
        self.assertEqual(capture.grid,(data['grid'],)); self.assertEqual(data['arguments'],expected)

    def test_actual_generated_launcher_abi(self):
        for values in [(0,16,3,1,10000.),(1,16,3,1,10000.),(129,16,8,2,10000.),(17,7,1,19,37.),(2**31+1,1,0,0,2.)]:
            with self.subTest(values=values): self.verify(*values)

    def test_random_layout_abi(self):
        rng=random.Random(20261031)
        for _ in range(100):
            rows=rng.randrange(0,200); dim=rng.choice((1,3,7,16,17,32,64))
            self.verify(rows,dim,rng.randrange(0,19),rng.randrange(0,7),rng.choice((2.,37.,10000.,.5)))

    def test_grid_pair_coverage(self):
        for rows,dim in [(1,1),(17,7),(33,16),(19,32),(3,17)]:
            grid=NATIVE.layout(rows,dim,3,1,10000.)['grid']; visited={}
            tiles=(dim+15)//16
            for pid in range(grid):
                row_tile=pid//(3*tiles); axis=(pid//tiles)%3; frequency_tile=pid%tiles
                for r in range(16):
                    for f in range(16):
                        row=row_tile*16+r; freq=frequency_tile*16+f
                        if row<rows and freq<dim:
                            key=(row,axis,freq); visited[key]=visited.get(key,0)+1
            self.assertEqual(len(visited),rows*3*dim); self.assertTrue(all(v==1 for v in visited.values()))

    def test_reject_invalid_or_overflowing_metadata(self):
        cases=[(1,0,3,1,1.),(1,16,-1,1,1.),(1,16,3,-1,1.),(1,16,3,1,0.),(1,16,3,1,float('nan')),(1,16,3,1,float('inf')),
            (2**63,1,3,1,1.),(2**62,16,3,1,1.),(1,2**62,3,1,1.),(2**36,16,3,1,1.)]
        for values in cases:
            with self.subTest(values=values),self.assertRaises(RuntimeError): NATIVE.layout(*values)

    def test_platform_fixture_preparation_and_fp32_rounding(self):
        import torch
        from runtime import cases,fixture,reference,INPUTS,OUTPUTS
        for input_name in INPUTS:
            for output_name in OUTPUTS:
                for rows,dim,theta,layout in cases():
                    _,source,backing,output,positions=fixture(rows,dim,getattr(torch,input_name),getattr(torch,output_name),layout,device='cpu')
                    self.assertTrue(torch.equal(source,positions) or torch.allclose(source,positions,rtol=0,atol=0,equal_nan=True))
                    expected=reference(positions,dim,theta,output.dtype)
                    self.assertEqual(tuple(expected.shape),(rows,6*dim)); self.assertTrue(bool((backing[[0,-1]]==-57.5).all()))
        positions=torch.tensor([[2**24+.25,123.456,-.25]],dtype=torch.float64)
        value=reference(positions,1,10000.,torch.float32)
        torch.testing.assert_close(value,torch.cat((positions.float().cos(),positions.float().sin()),dim=1),rtol=0,atol=0)
        self.assertEqual(NATIVE.statistics()['launches'],0)

def main():
    global ROOT,NATIVE
    parser=argparse.ArgumentParser(); parser.add_argument('--root',type=Path,required=True); parser.add_argument('--report',type=Path,required=True); args=parser.parse_args()
    ROOT=args.root.resolve(); NATIVE=Native(ROOT)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='ROTARY_CPU_ABI_LAYOUT_AND_FIXTURES_PASSED' if result.wasSuccessful() else 'FAILED',test_groups=result.testsRun,
        generated_abi_fixtures=5,random_layout_abi_cases=100,grid_coverage_fixtures=5,invalid_metadata_cases=10,numerical_fixture_preparation_cases=180,
        gpu_executed=False,statistics=NATIVE.statistics(),failures=[str(error) for _,error in result.failures+result.errors])
    args.report.parent.mkdir(parents=True,exist_ok=True); args.report.write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report))
    return 0 if result.wasSuccessful() else 2

if __name__=='__main__': raise SystemExit(main())
