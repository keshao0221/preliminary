"""Test interface to the rebuilt framework; contains no conversion math."""
import ctypes
from pathlib import Path

DTYPES=('float32','float16','bfloat16','float64')
STAT_FIELDS=('launches','module_loads','last_stream','last_device','rank1_launches','rank8_launches','last_grid')

class Native:
    def __init__(self,root):
        self.root=Path(root)
        self.library=ctypes.CDLL(str(self.root/'libminimax_nine_silu_test.so'))
        self.library.minimax_silu_test_error.restype=ctypes.c_char_p
        u64=ctypes.POINTER(ctypes.c_uint64); i64=ctypes.POINTER(ctypes.c_int64)
        self.library.minimax_silu_test_layout.argtypes=[ctypes.c_int,u64,i64,i64,i64]
        self.library.minimax_silu_test_layout.restype=ctypes.c_int
        self.library.minimax_silu_test_arguments.argtypes=[ctypes.c_int,u64,i64,i64,ctypes.c_void_p,ctypes.c_void_p,u64]
        self.library.minimax_silu_test_arguments.restype=ctypes.c_int
        self.library.minimax_silu_test_call.argtypes=[ctypes.c_int]*5+[u64,i64,i64,ctypes.c_void_p,ctypes.c_void_p]
        self.library.minimax_silu_test_call.restype=ctypes.c_int
        self.host=ctypes.CDLL(str(self.root/'libminimax_nine_silu_runtime.so'))
        self.host.minimax_nine_silu_statistics.argtypes=[u64]
        self.host.minimax_nine_silu_statistics.restype=None
        self.host.minimax_nine_silu_device_statistics.argtypes=[ctypes.c_int,u64]
        self.host.minimax_nine_silu_device_statistics.restype=None

    def checked(self,code):
        if code: raise RuntimeError(self.library.minimax_silu_test_error().decode(errors='replace'))

    @staticmethod
    def arrays(shape,input_strides,output_strides):
        return ((ctypes.c_uint64*len(shape))(*shape),(ctypes.c_int64*len(shape))(*input_strides),(ctypes.c_int64*len(shape))(*output_strides))

    def layout(self,shape,input_strides,output_strides):
        values=(ctypes.c_int64*29)()
        self.checked(self.library.minimax_silu_test_layout(len(shape),*self.arrays(shape,input_strides,output_strides),values))
        return dict(rank=int(values[0]),grid=int(values[1]),elements=int(values[2]),input_span=int(values[3]),output_span=int(values[4]),shape=list(values[5:13]),input_strides=list(values[13:21]),output_strides=list(values[21:29]))

    def arguments(self,shape,input_strides,output_strides):
        values=(ctypes.c_uint64*36)()
        self.checked(self.library.minimax_silu_test_arguments(len(shape),*self.arrays(shape,input_strides,output_strides),ctypes.c_void_p(0x10000),ctypes.c_void_p(0x20000),values))
        rank=self.layout(shape,input_strides,output_strides)['rank']
        return list(values[:4+4*rank])

    def call(self,input,output,device=0,mode=0):
        if input.shape!=output.shape: raise RuntimeError('Test bridge requires matching tensor shapes')
        self.checked(self.library.minimax_silu_test_call(device,mode,DTYPES.index(str(input.dtype).split('.')[-1]),DTYPES.index(str(output.dtype).split('.')[-1]),input.ndim,*self.arrays(input.shape,input.stride(),output.stride()),input.data_ptr(),output.data_ptr()))

    def replay(self,device=0,release=False):
        empty=(ctypes.c_uint64*0)(); strides=(ctypes.c_int64*0)()
        self.checked(self.library.minimax_silu_test_call(device,3 if release else 2,0,0,0,empty,strides,strides,None,None))

    def statistics(self):
        values=(ctypes.c_uint64*7)(); self.host.minimax_nine_silu_statistics(values)
        return dict(zip(STAT_FIELDS,map(int,values)))
    def device_statistics(self,device=0):
        values=(ctypes.c_uint64*10)(); self.host.minimax_nine_silu_device_statistics(device,values)
        return dict(zip(STAT_FIELDS,map(int,values[:7])),types=dict(zip(('f32','f16','bf16'),map(int,values[7:]))))
