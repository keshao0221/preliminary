"""Host metadata and real registered InfiniCore MHA test ABI."""
import ctypes as C
from pathlib import Path

DTYPES=('float32','float16','bfloat16','float64')
FIELDS=('launches','module_loads','last_stream','last_device','last_grid','last_shared','last_tile',
        'batch','query_length','key_length','query_heads','kv_heads','head_dim','causal',
        'query_sequence_stride','key_sequence_stride','value_sequence_stride','output_sequence_stride','f32','f16','bf16')

class Native:
    def __init__(self,root):
        self.root=Path(root);self.lib=C.CDLL(str(self.root/'libminimax_nine_mha_test.so'))
        i64=C.POINTER(C.c_int64);u64=C.POINTER(C.c_uint64)
        self.lib.minimax_mha_test_error.restype=C.c_char_p
        self.lib.minimax_mha_test_layout.argtypes=[i64,i64,u64]
        self.lib.minimax_mha_test_arguments.argtypes=[i64,i64,C.c_float,C.c_int,u64]
        self.lib.minimax_mha_test_alias.argtypes=[i64,i64,u64,C.c_int]
        self.lib.minimax_mha_test_call.argtypes=[C.c_int,C.c_int,C.c_int,i64,i64,C.c_float,C.c_int]+[C.c_void_p]*4
        for name in ('layout','arguments','alias','call'):getattr(self.lib,'minimax_mha_test_'+name).restype=C.c_int
        self.host=C.CDLL(str(self.root/'libminimax_nine_mha_runtime.so'))
        self.host.minimax_nine_mha_device_statistics.argtypes=[C.c_int,u64];self.host.minimax_nine_mha_device_statistics.restype=None
    def check(self,code):
        if code:raise RuntimeError(self.lib.minimax_mha_test_error().decode(errors='replace'))
    @staticmethod
    def arrays(shapes,strides):
        return (C.c_int64*16)(*(int(x) for s in shapes for x in s)),(C.c_int64*16)(*(int(x) for s in strides for x in s))
    def layout(self,shapes,strides):
        values=(C.c_uint64*38)();self.check(self.lib.minimax_mha_test_layout(*self.arrays(shapes,strides),values))
        return dict(grid=int(values[0]),tile=int(values[1]),spans=list(values[2:6]),
                    shapes=[list(values[6+8*t:10+8*t]) for t in range(4)],strides=[list(values[10+8*t:14+8*t]) for t in range(4)])
    def arguments(self,shapes,strides,scale,causal=False):
        values=(C.c_uint64*43)();self.check(self.lib.minimax_mha_test_arguments(*self.arrays(shapes,strides),scale,int(causal),values));return list(values)
    def alias(self,shapes,strides,pointers,bytes=2):
        self.check(self.lib.minimax_mha_test_alias(*self.arrays(shapes,strides),(C.c_uint64*4)(*pointers),bytes))
    def call(self,q,k,v,out,scale,causal=False,device=0,mode=0):
        tensors=(out,q,k,v);shapes=[list(t.shape) for t in tensors];strides=[list(t.stride()) for t in tensors]
        self.check(self.lib.minimax_mha_test_call(device,mode,DTYPES.index(str(q.dtype).split('.')[-1]),*self.arrays(shapes,strides),scale,int(causal),*(t.data_ptr() for t in tensors)))
    def replay(self,device=0,release=False):
        self.check(self.lib.minimax_mha_test_call(device,3 if release else 2,0,None,None,0,0,None,None,None,None))
    def statistics(self,device):
        values=(C.c_uint64*21)();self.host.minimax_nine_mha_device_statistics(device,values);return dict(zip(FIELDS,map(int,values)))
