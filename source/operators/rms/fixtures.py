"""CPU FP32 RMSNorm reference and layouts valid for the original API."""
from math import prod
import torch

PAIRS=(('float32','float32'),('float16','float16'),('float16','bfloat16'),('float16','float32'),('bfloat16','bfloat16'),('bfloat16','float16'),('bfloat16','float32'))

def reference(input,weight,epsilon=1e-5):
    value=input.float(); epsilon=float(torch.tensor(epsilon,dtype=torch.float32))
    return ((value*weight.float())*torch.rsqrt((value*value).sum(-1,keepdim=True)/input.shape[-1]+epsilon)).to(input.dtype)

def patterns(count,dtype,phase=0):
    return (torch.randn(count,generator=torch.Generator().manual_seed(20261101+phase))*2.5).to(dtype)

def fixtures():
    return [
        ('width1',(5,1),(1,1),(1,1)),('tail17',(3,17),(17,1),(17,1)),
        ('tail127',(3,127),(127,1),(127,1)),('h3_qk128',(5,7,128),(896,128,1),(896,128,1)),
        ('tail129',(3,129),(129,1),(129,1)),('width1024',(2,3,1024),(3072,1024,1),(3072,1024,1)),
        ('tail1025',(3,1025),(1025,1),(1025,1)),('h3_hidden5376',(2,5376),(5376,1),(5376,1)),
        ('width8192',(2,8192),(8192,1),(8192,1)),('qkv_row_gaps',(3,7,128),(5000,256,1),(6000,384,1)),
        ('transpose_outer',(3,5,128),(128,384,1),(640,128,1)),('broadcast_input',(3,7,128),(0,128,1),(896,128,1)),
        ('singleton_head',(3,1,257),(300,0,1),(257,0,1)),('special_rows',(6,17),(17,1),(17,1)),
        ('empty',(0,7,128),(896,128,1),(896,128,1)),('offset_hidden5376',(2,3,5376),(35000,6000,1),(40000,7000,1))]

def allocate(case,data_dtype,weight_dtype,device='cuda:0',phase=0):
    name,shape,is_,os_=case; empty=prod(shape)==0
    spans=[0 if empty else 1+sum((s-1)*d for s,d in zip(shape,strides)) for strides in (is_,os_)]
    cpu=patterns(spans[0]+2,data_dtype,phase); wc=(patterns(shape[-1]+2,weight_dtype,phase+100)*.5).to(weight_dtype)
    wc[1]=0.;
    if shape[-1]>1: wc[2]=-0.
    if name=='special_rows':
        rows=cpu.as_strided(shape,is_,1); rows[0].zero_(); rows[1].fill_(2**-120); rows[3,0]=float('inf'); rows[4,0]=float('nan'); rows[5].fill_(-0.)
    base=cpu.to(device); weight_base=wc.to(device); input=base.as_strided(shape,is_,1); weight=weight_base[1:1+shape[-1]]
    backing=torch.full((spans[1]+2,),-57.5,dtype=data_dtype,device=device); output=backing.as_strided(shape,os_,1)
    mask=torch.ones(spans[1]+2,dtype=torch.bool); mask.as_strided(shape,os_,1).fill_(False)
    expected=reference(cpu.as_strided(shape,is_,1),wc[1:1+shape[-1]])
    return base,input,weight_base,weight,backing,output,mask,expected
