"""ctypes adapter; numerical computation is in the actual InfiniCore op."""
import ctypes as C
from pathlib import Path

DTYPES=('float32','float16','bfloat16','float64')
STAT_FIELDS=('launches','module_loads','last_stream','last_device','rank1_launches','rank8_launches','last_grid')

class Native:
    def __init__(self,root):
        self.root=Path(root); self.library=C.CDLL(str(self.root/'libminimax_nine_swiglu_test.so'))
        u64=C.POINTER(C.c_uint64); i64=C.POINTER(C.c_int64)
        self.library.minimax_swiglu_test_error.restype=C.c_char_p
        self.library.minimax_swiglu_test_layout.argtypes=[C.c_int,u64,i64,i64,i64,i64]
        self.library.minimax_swiglu_test_arguments.argtypes=[C.c_int,u64,i64,i64,i64]+[C.c_void_p]*3+[u64]
        self.library.minimax_swiglu_test_call.argtypes=[C.c_int]*6+[u64,i64,i64,i64]+[C.c_void_p]*3
        for name in ('layout','arguments','call'): getattr(self.library,'minimax_swiglu_test_'+name).restype=C.c_int
        self.host=C.CDLL(str(self.root/'libminimax_nine_swiglu_runtime.so'))
        self.host.minimax_nine_swiglu_statistics.argtypes=[u64]; self.host.minimax_nine_swiglu_statistics.restype=None
        self.host.minimax_nine_swiglu_device_statistics.argtypes=[C.c_int,u64]; self.host.minimax_nine_swiglu_device_statistics.restype=None

    def checked(self,code):
        if code: raise RuntimeError(self.library.minimax_swiglu_test_error().decode(errors='replace'))

    @staticmethod
    def arrays(shape,up,gate,output):
        return ((C.c_uint64*len(shape))(*shape),*((C.c_int64*len(shape))(*strides) for strides in (up,gate,output)))

    def layout(self,shape,up,gate,output):
        values=(C.c_int64*38)()
        self.checked(self.library.minimax_swiglu_test_layout(len(shape),*self.arrays(shape,up,gate,output),values))
        return dict(rank=int(values[0]),grid=int(values[1]),elements=int(values[2]),up_span=int(values[3]),gate_span=int(values[4]),output_span=int(values[5]),
                    shape=list(values[6:14]),up_strides=list(values[14:22]),gate_strides=list(values[22:30]),output_strides=list(values[30:38]))

    def arguments(self,shape,up,gate,output):
        values=(C.c_uint64*53)()
        self.checked(self.library.minimax_swiglu_test_arguments(len(shape),*self.arrays(shape,up,gate,output),0x10000,0x20000,0x30000,values))
        return list(values[:5+6*self.layout(shape,up,gate,output)['rank']])

    def call(self,up,gate,output,device=0,mode=0):
        if up.shape!=gate.shape or up.shape!=output.shape: raise RuntimeError('Test bridge requires equal shapes')
        codes=[DTYPES.index(str(t.dtype).split('.')[-1]) for t in (up,gate,output)]
        self.checked(self.library.minimax_swiglu_test_call(device,mode,*codes,up.ndim,*self.arrays(up.shape,up.stride(),gate.stride(),output.stride()),up.data_ptr(),gate.data_ptr(),output.data_ptr()))

    def replay(self,device=0,release=False):
        empty=(C.c_uint64*0)(); strides=(C.c_int64*0)()
        self.checked(self.library.minimax_swiglu_test_call(device,3 if release else 2,0,0,0,0,empty,strides,strides,strides,None,None,None))

    def statistics(self):
        values=(C.c_uint64*7)(); self.host.minimax_nine_swiglu_statistics(values)
        return dict(zip(STAT_FIELDS,map(int,values)))

    def device_statistics(self,device=0):
        values=(C.c_uint64*10)(); self.host.minimax_nine_swiglu_device_statistics(device,values)
        return dict(zip(STAT_FIELDS,map(int,values[:7])),types=dict(zip(('f32','f16','bf16'),map(int,values[7:]))))
