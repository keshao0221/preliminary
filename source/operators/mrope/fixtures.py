"""Independent CPU reference and explicit component fixtures; no model weights."""
import torch

def cases():
    # rows, Q heads, K heads, head_dim, rotary_dim, sections, interleaved, layout
    return [(0,1,1,128,96,(16,16,16),False,'sequential'),
        (1,1,1,128,96,(16,16,16),False,'sequential'),
        (7,3,1,128,96,(16,16,16),False,'holes'),
        (17,2,3,100,42,(5,7,9),False,'axes'),
        (33,1,2,256,192,(32,32,32),True,'axes'),
        (19,3,1,129,96,(16,16,16),True,'holes_axes'),
        (31,2,1,384,300,(35,50,65),False,'axes'),
        (3,1,1,6,6,(1,1,1),False,'sequential'),
        (29,1,2,64,36,(5,6,7),True,'axes'),
        (2791,4,4,128,96,(16,16,16),False,'h3_shape'),
        (17,2,1,128,96,(16,16,16),False,'broadcast'),
        (3,1,2,128,96,(16,16,16),False,'edge_values')]

def matrix(rows,width,stride,dtype,phase=0,output=False,device='cpu'):
    count=2+(rows-1)*stride+width if rows else 2
    backing=torch.full((count,),-57.5,dtype=dtype)
    view=backing.as_strided((rows,width),(stride,1),1)
    if not output and rows:
        values=(((torch.arange(count,dtype=torch.float32)*13+phase*17)%257)-128)/37
        backing.copy_(values.to(dtype))
    gpu=backing.to(device)
    return gpu,gpu.as_strided((rows,width),(stride,1),1)

def fixture(case,dtype,posdtype,phase=0,device='cuda:0'):
    rows,qheads,kheads,dim,rotary,sections,interleaved,layout=case
    holes=layout in ('holes','holes_axes','axes','broadcast')
    data=[]; backings=[]
    for heads,output in ((qheads,True),(kheads,True),(qheads,False),(kheads,False)):
        stride=heads*dim+(7 if holes else 0)
        if layout=='broadcast' and not output: stride=0
        base,value=matrix(rows,heads*dim,stride,dtype,phase+len(data),output,device)
        backings.append(base); data.append(value)
    count=max(3,rows); half=rotary//2
    cache_base,cache=matrix(count,2*half,2*half+(5 if holes else 0),dtype,device='cpu')
    angles=(torch.arange(count*half,dtype=torch.float32).view(count,half)%211)*.017
    cache[:,:half]=angles.cos().to(dtype); cache[:,half:]=angles.sin().to(dtype)
    cached=cache_base.to(device); cache=cached.as_strided(cache.shape,cache.stride(),cache.storage_offset())
    cosine,sine=cache[:,:half],cache[:,half:]
    axes='axes' in layout
    posstride=2 if holes else 1
    if layout=='broadcast': posstride=0
    if axes:
        axisstride=max(1,rows*posstride+3)
        posbase=torch.zeros(2+(rows-1)*posstride+2*axisstride if rows else 2,dtype=posdtype)
        positions=posbase.as_strided((3,rows),(axisstride,posstride),1)
        if rows:
            for axis in range(3): positions[axis]=((torch.arange(rows)+axis*5+phase)%count).to(posdtype)
            positions[:,0]=-1
            if rows>1: positions[:,1]=count+3
            if rows>2: positions[:,2]=2**40 if posdtype==torch.int64 else 2**30
    else:
        posbase=torch.zeros(2+(rows-1)*posstride if rows else 2,dtype=posdtype)
        positions=posbase.as_strided((rows,),(posstride,),1)
        if rows and posstride: positions.copy_(((torch.arange(rows)+phase)%count).to(posdtype))
    stored=posbase.to(device); positions=stored.as_strided(positions.shape,positions.stride(),positions.storage_offset())
    if layout=='edge_values':
        for source in data[2:]:
            source[0,:5]=torch.tensor([0.,-0.,float('inf'),-float('inf'),float('nan')],dtype=dtype,device=device)
            source[-1,rotary:]=torch.tensor(-0.,dtype=dtype,device=device)
    return [*data,cosine,sine,positions],[dim,rotary,*sections,int(interleaved)],backings

def reference(source,cosine,sine,positions,params):
    head,rotary,t,h,w,interleaved=params; rows,width=source.shape; half=rotary//2
    x=source.cpu().float().reshape(rows,width//head,head); cosine=cosine.cpu().float(); sine=sine.cpu().float(); positions=positions.cpu().long()
    frequencies=torch.arange(half)
    if interleaved:
        axis=torch.where((frequencies%3==1)&(frequencies<h*3),1,torch.where((frequencies%3==2)&(frequencies<w*3),2,0))
    else: axis=torch.where(frequencies<t,0,torch.where(frequencies<t+h,1,2))
    if positions.ndim==1: positions=positions.unsqueeze(0).expand(3,-1)
    selected=positions[axis[:,None],torch.arange(rows)[None,:]].T
    selected=torch.where((selected>=0)&(selected<cosine.shape[0]),selected,0)
    c=cosine[selected,frequencies[None,:]].unsqueeze(1); s=sine[selected,frequencies[None,:]].unsqueeze(1)
    y=x.clone(); first=x[:,:,:half]; second=x[:,:,half:rotary]
    y[:,:,:half]=first*c-second*s; y[:,:,half:rotary]=second*c+first*s
    return y.reshape(rows,width).to(source.dtype)

def guards_preserved(backing,view):
    mask=torch.zeros(backing.numel(),dtype=torch.bool)
    if view.numel():
        indices=view.storage_offset()+torch.arange(view.shape[0])[:,None]*view.stride(0)+torch.arange(view.shape[1])[None,:]
        mask[indices.flatten()]=True
    return bool((backing.cpu()[~mask]==-57.5).all())

def compare(actual,expected):
    dtype=expected.dtype; tolerance=2e-2 if dtype==torch.bfloat16 else 2e-3 if dtype==torch.float16 else 3e-5
    a=actual.float().cpu(); b=expected.float().cpu()
    torch.testing.assert_close(a,b,atol=tolerance,rtol=tolerance,equal_nan=True)
    zero=b==0
    if not torch.equal(torch.signbit(a[zero]),torch.signbit(b[zero])): raise RuntimeError('Signed zero differs')
    finite=torch.isfinite(b); errors=(a[finite]-b[finite]).abs()
    return dict(max_finite_absolute_error=float(errors.max()) if errors.numel() else 0.,tolerance=tolerance,
        unexpected_nonfinite_count=int((~torch.isfinite(a)&finite).sum()),expected_nonfinite_count=int((~finite).sum()),signed_zero_verified=True)

def tail_identical(output,source,params):
    head,rotary=params[:2]; rows,width=source.shape
    a=output.cpu().reshape(rows,width//head,head)[:,:,rotary:].contiguous()
    b=source.cpu().reshape(rows,width//head,head)[:,:,rotary:].contiguous()
    return torch.equal(a.view(torch.uint8),b.view(torch.uint8))
