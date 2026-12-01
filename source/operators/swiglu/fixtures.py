"""Independent CPU formula and layouts with independently strided inputs."""
from math import prod
import torch

def patterns(count,dtype,phase=0,gate=False):
    rng=torch.Generator().manual_seed(20261101+phase+int(gate)*100)
    values=torch.randn(count,generator=rng)*2.5
    edges=([17.,0.,-0.,float('inf'),-float('inf'),float('nan'),65504.,-65504.,1.00048828125,1.00390625,
            2**-24,2**-25,2**-126,2**-133,-2**-133,3.4028234663852886e38,-3.4028234663852886e38]
           if gate else [1.,-1.,1.,2.,-2.,1.,.5,.5,-1.,2.,-3.,4.,1.,1.,1.,.5,.5])
    if count: values[:min(count,len(edges))]=torch.tensor(edges[:min(count,len(edges))])
    # Exercise exceptional up values with ordinary positive gates.
    if count>21:
        values[18:22]=torch.tensor([1.,2.,3.,4.] if gate else [float('inf'),-float('inf'),float('nan'),-0.])
    return values.to(dtype)

def reference(up,gate):
    return (torch.nn.functional.silu(gate.float())*up.float()).to(up.dtype)

def fixtures():
    return [
        ('scalar',(),(),(),()),('tail17',(17,),(1,),(1,),(1,)),
        ('matrix',(33,65),(65,1),(65,1),(65,1)),
        ('rank3_tail',(2,3,257),(771,257,1),(771,257,1),(771,257,1)),
        ('offset_holes',(33,65),(132,2),(199,3),(263,4)),
        ('transpose_up',(5,7),(1,5),(7,1),(7,1)),
        ('transpose_output',(5,7),(7,1),(7,1),(1,5)),
        ('broadcast_up',(2,3,7),(0,7,1),(21,7,1),(21,7,1)),
        ('permuted_rank3',(2,3,5),(3,1,6),(15,5,1),(1,10,2)),
        ('rank8',(2,)*8,(128,64,32,16,8,4,2,1),(2,4,8,16,32,64,128,1),(1,2,4,8,16,32,64,128)),
        ('channels_last',(2,3,5,7),(105,1,21,3),(105,35,7,1),(105,35,7,1)),
        ('empty_rank2',(0,3),(3,1),(3,1),(3,1)),
        ('empty_rank3',(3,0,5),(5,5,1),(5,5,1),(5,5,1)),
        ('large_tail',(2,4097),(4097,1),(4097,1),(4097,1)),
        ('row_gaps',(3,5,7),(120,21,2),(150,25,3),(200,30,4)),
        ('broadcast_inner_up',(3,257),(1,0),(257,1),(257,1)),
        ('transpose_gate',(5,7),(7,1),(1,5),(7,1)),
        ('broadcast_gate',(3,257),(257,1),(1,0),(257,1)),
        ('both_broadcast',(3,7),(0,1),(1,0),(7,1)),
        ('joint_collapse',(2,3,7),(42,14,2),(63,21,3),(84,28,4))]

def allocate(shape,us,gs,os,dtype,device='cuda:0'):
    empty=prod(shape)==0
    spans=[0 if empty else 1+sum((s-1)*d for s,d in zip(shape,strides)) for strides in (us,gs,os)]
    uc=patterns(spans[0]+2,dtype); gc=patterns(spans[1]+2,dtype,gate=True)
    ub=uc.to(device); gb=gc.to(device)
    up=ub.as_strided(shape,us,1); gate=gb.as_strided(shape,gs,1)
    backing=torch.full((spans[2]+2,),-57.5,dtype=dtype,device=device); output=backing.as_strided(shape,os,1)
    mask=torch.ones(spans[2]+2,dtype=torch.bool); mask.as_strided(shape,os,1).fill_(False)
    expected=reference(uc.as_strided(shape,us,1),gc.as_strided(shape,gs,1))
    return ub,up,gb,gate,backing,output,mask,expected
