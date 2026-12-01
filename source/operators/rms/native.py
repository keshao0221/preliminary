"""ctypes metadata and real InfiniCore RMSNorm test adapter."""
import ctypes as C
import struct
from pathlib import Path

DTYPES=('float32','float16','bfloat16','float64')
PAIRS=('f32_f32','f16_f16','f16_bf16','f16_f32','bf16_bf16','bf16_f16','bf16_f32')
FIELDS=('launches','module_loads','last_stream','last_device','last_grid','last_width','last_tile')

class Native:
    def __init__(self,root):
        self.root=Path(root); self.library=C.CDLL(str(self.root/'libminimax_nine_rms_norm_test.so'))
        u64=C.POINTER(C.c_uint64); i64=C.POINTER(C.c_int64)
        self.library.minimax_rms_norm_test_error.restype=C.c_char_p
        self.library.minimax_rms_norm_test_layout.argtypes=[C.c_int,u64,i64,i64,C.c_uint64,C.c_int64,i64]
        self.library.minimax_rms_norm_test_arguments.argtypes=[C.c_int,u64,i64,i64,C.c_float,u64]
        self.library.minimax_rms_norm_test_call.argtypes=[C.c_int]*6+[u64,i64,i64,C.c_uint64,C.c_int64,C.c_float]+[C.c_void_p]*3
        for name in ('layout','arguments','call'): getattr(self.library,'minimax_rms_norm_test_'+name).restype=C.c_int
        self.host=C.CDLL(str(self.root/'libminimax_nine_rms_norm_runtime.so'))
        self.host.minimax_nine_rms_norm_statistics.argtypes=[u64]; self.host.minimax_nine_rms_norm_statistics.restype=None
        self.host.minimax_nine_rms_norm_device_statistics.argtypes=[C.c_int,u64]; self.host.minimax_nine_rms_norm_device_statistics.restype=None
    def checked(self,code):
        if code: raise RuntimeError(self.library.minimax_rms_norm_test_error().decode(errors='replace'))
    @staticmethod
    def arrays(shape,input,output):
        return ((C.c_uint64*len(shape))(*shape),(C.c_int64*len(shape))(*input),(C.c_int64*len(shape))(*output))
    def layout(self,shape,input,output,weights=None,weight_stride=1):
        values=(C.c_int64*15)()
        self.checked(self.library.minimax_rms_norm_test_layout(len(shape),*self.arrays(shape,input,output),shape[-1] if weights is None else weights,weight_stride,values))
        return dict(zip(('rows','elements','input_span','output_span','tile','shared'),map(int,values[:6])),shape=list(values[6:9]),input_strides=list(values[9:12]),output_strides=list(values[12:15]))
    def arguments(self,shape,input,output,epsilon=1e-5):
        values=(C.c_uint64*25)(); self.checked(self.library.minimax_rms_norm_test_arguments(len(shape),*self.arrays(shape,input,output),epsilon,values))
        return [struct.unpack('<f',struct.pack('<I',values[0]))[0]]+list(values[1:])
    def call(self,input,weight,output,epsilon=1e-5,device=0,mode=0):
        if input.shape!=output.shape or weight.ndim!=1: raise RuntimeError('Bridge requires matching input/output and 1D weight')
        codes=[DTYPES.index(str(t.dtype).split('.')[-1]) for t in (input,weight,output)]
        self.checked(self.library.minimax_rms_norm_test_call(device,mode,*codes,input.ndim,*self.arrays(input.shape,input.stride(),output.stride()),weight.numel(),weight.stride(0),epsilon,input.data_ptr(),weight.data_ptr(),output.data_ptr()))
    def replay(self,device=0,release=False):
        empty=(C.c_uint64*0)(); strides=(C.c_int64*0)()
        self.checked(self.library.minimax_rms_norm_test_call(device,3 if release else 2,0,0,0,0,empty,strides,strides,0,1,0,None,None,None))
    def statistics(self):
        values=(C.c_uint64*7)(); self.host.minimax_nine_rms_norm_statistics(values); return dict(zip(FIELDS,map(int,values)))
    def device_statistics(self,device=0):
        values=(C.c_uint64*17)(); self.host.minimax_nine_rms_norm_device_statistics(device,values)
        return dict(zip(FIELDS,map(int,values[:7])),pairs=dict(zip(PAIRS,map(int,values[7:14]))),tiles=dict(zip(('128','1024','8192'),map(int,values[14:]))))
