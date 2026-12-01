"""CPU reference and layout fixtures; never substitutes for candidate GPU math."""
from math import prod
import torch

def patterns(count,dtype,phase=0):
    generator=torch.Generator().manual_seed(20261031+phase)
    values=torch.randn(count,generator=generator)*3.25
    edges=torch.tensor([17.,0.,-0.,float('inf'),-float('inf'),float('nan'),65504.,-65504.,1.00048828125,1.00390625,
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
    expected=torch.nn.functional.silu(cpu_base.as_strided(shape,inputs,storage_offset=1).float()).to(output_dtype)
    return input_base,source,output_base,output,mask,expected

