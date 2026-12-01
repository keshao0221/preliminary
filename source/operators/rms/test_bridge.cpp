// Test C ABI to the real InfiniCore RMSNorm; no numerical substitute.
#include <infinicore/ops/rms_norm.hpp>
#include <infinicore/context/context.hpp>
#include <infinicore/graph/graph.hpp>
#include "rms_norm_layout.hpp"
#include <cstring>
#include <memory>
#include <string>
namespace {
thread_local std::string error;
thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
infinicore::DataType dtype(int c) {
    switch(c) { case 0:return infinicore::DataType::F32; case 1:return infinicore::DataType::F16;
    case 2:return infinicore::DataType::BF16; case 3:return infinicore::DataType::F64; default:throw std::invalid_argument("Invalid test dtype"); }
}
template<typename F> int checked(F function) {
    error.clear(); try { function(); return 0; } catch(const std::exception &e) { error=e.what(); } catch(...) { error="Unknown native exception"; } return 1;
}
}
extern "C" const char *minimax_rms_norm_test_error() { return error.c_str(); }
extern "C" int minimax_rms_norm_test_layout(int ndim,const uint64_t *shape,const int64_t *input,const int64_t *output,uint64_t weights,int64_t ws,int64_t *result) {
    return checked([&] {
        if(ndim<0 || ndim>4) throw std::invalid_argument("Invalid rank");
        const auto layout=infinicore::op::rms_norm_impl::ninetoothed::normalize_layout({shape,shape+ndim},{input,input+ndim},{output,output+ndim},weights,ws);
        result[0]=layout.rows; result[1]=layout.elements; result[2]=layout.input_span; result[3]=layout.output_span; result[4]=layout.tile; result[5]=layout.shared;
        for(int d=0;d<3;++d) { result[6+d]=layout.shape[d]; result[9+d]=layout.input[d]; result[12+d]=layout.output[d]; }
    });
}
extern "C" int minimax_rms_norm_test_arguments(int ndim,const uint64_t *shape,const int64_t *input,const int64_t *output,float epsilon,uint64_t *values) {
    return checked([&] {
        if(ndim<2 || ndim>3) throw std::invalid_argument("Invalid rank");
        using namespace infinicore::op::rms_norm_impl::ninetoothed;
        auto layout=normalize_layout({shape,shape+ndim},{input,input+ndim},{output,output+ndim},shape[ndim-1],1);
        LaunchArguments launch(layout,reinterpret_cast<void *>(0x10000),reinterpret_cast<void *>(0x20000),reinterpret_cast<void *>(0x30000),epsilon);
        uint32_t bits=0; std::memcpy(&bits,&launch.epsilon,sizeof(bits)); values[0]=bits;
        for(int i=1;i<25;++i) {
            if(i==2 || i==9 || i==16 || i>=23) values[i]=reinterpret_cast<uintptr_t>(*static_cast<void **>(launch.arguments[i]));
            else values[i]=*static_cast<int64_t *>(launch.arguments[i]);
        }
    });
}
extern "C" int minimax_rms_norm_test_call(int device,int mode,int input_dtype,int weight_dtype,int output_dtype,int ndim,
    const uint64_t *shape,const int64_t *is,const int64_t *os,uint64_t weights,int64_t ws,float epsilon,void *input,void *weight,void *output) {
    return checked([&] {
        using namespace infinicore;
        if(mode==3) { recorded.reset(); return; }
        const Device target(device<0?Device::Type::CPU:Device::Type::HYGON,device<0?0:device); context::setDevice(target);
        if(mode==2) { if(!recorded) throw std::runtime_error("No recorded graph"); recorded->run(); context::syncStream(); return; }
        if((mode!=0 && mode!=1) || ndim<0 || ndim>4) throw std::invalid_argument("Invalid test mode/rank");
        Shape sizes(shape,shape+ndim); bool empty=false; for(auto size:sizes) empty=empty || size==0;
        auto x=empty?Tensor::empty(sizes,dtype(input_dtype),target):Tensor::strided_from_blob(input,sizes,{is,is+ndim},dtype(input_dtype),target);
        auto w=weights?Tensor::strided_from_blob(weight,{weights},{ws},dtype(weight_dtype),target):Tensor::empty({weights},dtype(weight_dtype),target);
        auto y=empty?Tensor::empty(sizes,dtype(output_dtype),target):Tensor::strided_from_blob(output,sizes,{os,os+ndim},dtype(output_dtype),target);
        if(mode==1) {
            if(recorded) throw std::runtime_error("Release previous recorded graph");
            context::startGraphRecording();
            try { op::rms_norm_(y,x,w,epsilon); recorded=context::stopGraphRecording(); } catch(...) { context::cancelGraphRecording(); throw; }
        } else op::rms_norm_(y,x,w,epsilon);
        context::syncStream();
    });
}
