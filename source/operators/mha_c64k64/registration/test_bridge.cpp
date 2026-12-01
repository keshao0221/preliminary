// C ABI test adapter to real InfiniCore. No device numerical implementation.
#include <infinicore/ops/mha.hpp>
#include <infinicore/context/context.hpp>
#include <infinicore/graph/graph.hpp>
#include "mha_layout.hpp"
#include <cstring>
#include <memory>
#include <string>
namespace {
thread_local std::string error;thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
template<class F>int checked(F fn){error.clear();try{fn();return 0;}catch(const std::exception &e){error=e.what();}catch(...){error="Unknown MHA test exception";}return 1;}
minimax_nine_mha::Matrix matrix(const int64_t *p){minimax_nine_mha::Matrix m{};for(int t=0;t<4;++t)for(int d=0;d<4;++d)m[t][d]=p[4*t+d];return m;}
}
extern "C" const char *minimax_mha_test_error(){return error.c_str();}
extern "C" int minimax_mha_test_layout(const int64_t *shape,const int64_t *stride,uint64_t *out){return checked([&]{auto p=minimax_nine_mha::layout(matrix(shape),matrix(stride));out[0]=p.grid;out[1]=p.tile;for(int i=0;i<4;++i)out[2+i]=p.spans[i];for(int t=0;t<4;++t)for(int d=0;d<4;++d){out[6+8*t+d]=p.shapes[t][d];out[10+8*t+d]=p.strides[t][d];}});}
extern "C" int minimax_mha_test_arguments(const int64_t *shape,const int64_t *stride,float scale,int causal,uint64_t *out){return checked([&]{auto p=minimax_nine_mha::layout(matrix(shape),matrix(stride));std::array<void *,4> data{reinterpret_cast<void *>(0x10000),reinterpret_cast<void *>(0x20000),reinterpret_cast<void *>(0x30000),reinterpret_cast<void *>(0x40000)};minimax_nine_mha::Arguments args(p,data,scale,causal);uint32_t bits=0;std::memcpy(&bits,args.values[0],4);out[0]=bits;for(int i=1;i<43;++i)std::memcpy(out+i,args.values[i],8);});}
extern "C" int minimax_mha_test_alias(const int64_t *shape,const int64_t *stride,const uint64_t *ptrs,int bytes){return checked([&]{auto p=minimax_nine_mha::layout(matrix(shape),matrix(stride));std::array<void *,4> data{};for(int i=0;i<4;++i)data[i]=reinterpret_cast<void *>(ptrs[i]);minimax_nine_mha::reject_alias(p,data,bytes);});}
// 0=eager, 1=record only, 2=replay, 3=release recorded operators.
extern "C" int minimax_mha_test_call(int device,int mode,int dtype,const int64_t *shape,const int64_t *stride,float scale,int causal,void *output,void *q,void *k,void *v){return checked([&]{
    using namespace infinicore;
    if(mode==3){recorded.reset();return;}
    if(device<0)throw std::invalid_argument("MHA GPU test requires explicit nonnegative device");
    context::setDevice(Device(Device::Type::HYGON,device));
    if(mode==2){if(!recorded)throw std::runtime_error("Missing recorded MHA");recorded->run();context::syncStream();return;}
    if(mode!=0&&mode!=1)throw std::invalid_argument("Invalid MHA test mode");
    auto shapes=matrix(shape),strides=matrix(stride);minimax_nine_mha::layout(shapes,strides);
    DataType type=dtype==0?DataType::F32:dtype==1?DataType::F16:dtype==2?DataType::BF16:DataType::F64;
    auto device_spec=Device(Device::Type::HYGON,device);void *ptrs[4]={output,q,k,v};std::array<Tensor,4> tensors;
    for(int t=0;t<4;++t){Shape s(shapes[t].begin(),shapes[t].end());Strides st(strides[t].begin(),strides[t].end());bool empty=false;for(auto n:s){empty|=!n;}tensors[t]=empty?Tensor::empty(s,type,device_spec):Tensor::strided_from_blob(ptrs[t],s,st,type,device_spec);}
    if(mode==1){if(recorded)throw std::runtime_error("Release previous graph first");context::startGraphRecording();try{op::mha_(tensors[0],tensors[1],tensors[2],tensors[3],std::nullopt,scale,bool(causal));recorded=context::stopGraphRecording();}catch(...){context::cancelGraphRecording();throw;}}
    else{op::mha_(tensors[0],tensors[1],tensors[2],tensors[3],std::nullopt,scale,bool(causal));context::syncStream();}
});}

#include "query_tile_metadata.hpp"
extern "C" int minimax_mha_query64_choice(const int64_t *shape,const int64_t *stride,int dtype,uint64_t *out){return checked([&]{auto p=minimax_nine_mha::layout(matrix(shape),matrix(stride));auto k=minimax_nine_mha::choose_kernel(p,dtype);out[0]=k.grid;out[1]=k.query_block;out[2]=k.shared;});}
