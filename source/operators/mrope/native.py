"""Metadata-only ctypes access to real InfiniCore MRoPE."""
import ctypes
from pathlib import Path
DTYPES=('float16','bfloat16','float32','float64','int32','int64','int8')
STATS=('launches','module_loads','last_stream','last_device','last_grid')

def encode(tensors):
    raw=[]
    for tensor in tensors:
        shape=list(tensor.shape); strides=list(tensor.stride()); rank=len(shape)
        if rank not in (1,2): raise ValueError('Test bridge expects ranks 1 or 2')
        raw.extend([rank,shape[0],shape[1] if rank==2 else 0,strides[0],strides[1] if rank==2 else 0,DTYPES.index(str(tensor.dtype).split('.')[-1])])
    return raw

class Native:
    def __init__(self,root):
        self.library=ctypes.CDLL(str(Path(root)/'libminimax_nine_mrope_test.so'))
        self.library.minimax_mrope_test_error.restype=ctypes.c_char_p
        i64=ctypes.POINTER(ctypes.c_int64); u64=ctypes.POINTER(ctypes.c_uint64)
        self.library.minimax_mrope_test_layout.argtypes=[i64,i64,ctypes.c_int,u64,u64]
        self.library.minimax_mrope_test_layout.restype=ctypes.c_int
        self.library.minimax_mrope_test_call.argtypes=[ctypes.c_int,ctypes.c_int,i64,i64,ctypes.POINTER(ctypes.c_void_p)]
        self.library.minimax_mrope_test_call.restype=ctypes.c_int
        self.host=ctypes.CDLL(str(Path(root)/'libminimax_nine_mrope_runtime.so'))
        self.host.minimax_nine_mrope_statistics.argtypes=[u64]; self.host.minimax_nine_mrope_statistics.restype=None
        self.host.minimax_nine_mrope_device_statistics.argtypes=[ctypes.c_int,u64]; self.host.minimax_nine_mrope_device_statistics.restype=None
    def checked(self,code):
        if code: raise RuntimeError(self.library.minimax_mrope_test_error().decode(errors='replace'))
    def layout(self,metadata,params,which=0):
        summary=(ctypes.c_uint64*9)(); arguments=(ctypes.c_uint64*37)()
        self.checked(self.library.minimax_mrope_test_layout((ctypes.c_int64*42)(*metadata),(ctypes.c_int64*6)(*params),which,summary,arguments))
        return dict(grids=list(summary[:2]),spans=list(summary[2:]),arguments=list(arguments))
    def call(self,tensors,params,device=0,mode=0):
        pointers=(ctypes.c_void_p*7)(*(t.data_ptr() for t in tensors))
        self.checked(self.library.minimax_mrope_test_call(device,mode,(ctypes.c_int64*42)(*encode(tensors)),(ctypes.c_int64*6)(*params),pointers))
    def replay(self,device=0,release=False):
        self.checked(self.library.minimax_mrope_test_call(device,3 if release else 2,None,None,None))
    def statistics(self):
        values=(ctypes.c_uint64*5)(); self.host.minimax_nine_mrope_statistics(values)
        return dict(zip(STATS,map(int,values)))
    def device_statistics(self,device=0):
        values=(ctypes.c_uint64*11)(); self.host.minimax_nine_mrope_device_statistics(device,values)
        pairs=tuple(data+'_'+pos for data in ('f16','bf16','f32') for pos in ('i32','i64'))
        return dict(zip(STATS,map(int,values[:5])),pairs=dict(zip(pairs,map(int,values[5:]))))
