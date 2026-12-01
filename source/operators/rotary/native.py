"""Metadata-only ctypes bridge to the new real framework API."""
import ctypes
from pathlib import Path
DTYPES=('int32','int64','float16','bfloat16','float32','float64','int8')
STATS=('launches','module_loads','last_stream','last_device','last_grid')

class Native:
    def __init__(self,root):
        self.library=ctypes.CDLL(str(Path(root)/'libminimax_nine_rotary_test.so'))
        self.library.minimax_rotary_test_error.restype=ctypes.c_char_p
        self.library.minimax_rotary_test_layout.argtypes=[ctypes.c_uint64]*2+[ctypes.c_int64]*2+[ctypes.c_float,ctypes.POINTER(ctypes.c_int64),ctypes.POINTER(ctypes.c_uint64)]
        self.library.minimax_rotary_test_layout.restype=ctypes.c_int
        self.library.minimax_rotary_test_call.argtypes=[ctypes.c_int]*4+[ctypes.POINTER(ctypes.c_uint64)]*2+[ctypes.POINTER(ctypes.c_int64)]*2+[ctypes.c_float,ctypes.c_void_p,ctypes.c_void_p]
        self.library.minimax_rotary_test_call.restype=ctypes.c_int
        self.host=ctypes.CDLL(str(Path(root)/'libminimax_nine_rotary_runtime.so'))
        self.host.minimax_nine_rotary_statistics.argtypes=[ctypes.POINTER(ctypes.c_uint64)]; self.host.minimax_nine_rotary_statistics.restype=None
    def checked(self,code):
        if code: raise RuntimeError(self.library.minimax_rotary_test_error().decode(errors='replace'))
    def layout(self,rows,dim,s0,s1,theta):
        result=(ctypes.c_int64*3)(); args=(ctypes.c_uint64*25)()
        self.checked(self.library.minimax_rotary_test_layout(rows,dim,s0,s1,theta,result,args))
        return dict(grid=int(result[0]),input_span=int(result[1]),output_span=int(result[2]),arguments=list(args))
    def call(self,positions,output,theta=10000.,device=0,mode=0):
        ishape=(ctypes.c_uint64*2)(*positions.shape); oshape=(ctypes.c_uint64*2)(*output.shape)
        istride=(ctypes.c_int64*2)(*positions.stride()); ostride=(ctypes.c_int64*2)(*output.stride())
        self.checked(self.library.minimax_rotary_test_call(device,mode,DTYPES.index(str(positions.dtype).split('.')[-1]),DTYPES.index(str(output.dtype).split('.')[-1]),ishape,oshape,istride,ostride,theta,positions.data_ptr(),output.data_ptr()))
    def replay(self,device=0,release=False):
        self.checked(self.library.minimax_rotary_test_call(device,3 if release else 2,0,0,None,None,None,None,1.,None,None))
    def statistics(self):
        values=(ctypes.c_uint64*5)(); self.host.minimax_nine_rotary_statistics(values); return dict(zip(STATS,map(int,values)))
