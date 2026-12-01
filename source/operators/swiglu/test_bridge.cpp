// Test-only adapter to the actual rebuilt InfiniCore swiglu_ entry.
#include <infinicore/ops/swiglu.hpp>
#include <infinicore/context/context.hpp>
#include <infinicore/graph/graph.hpp>
#include "swiglu_layout.hpp"
#include <memory>
#include <string>
namespace {
thread_local std::string error;
thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
infinicore::DataType dtype(int code) {
    switch(code) {
    case 0:return infinicore::DataType::F32; case 1:return infinicore::DataType::F16;
    case 2:return infinicore::DataType::BF16; case 3:return infinicore::DataType::F64;
    default:throw std::invalid_argument("Invalid test dtype");
    }
}
template<typename F> int checked(F function) {
    error.clear();
    try { function(); return 0; } catch(const std::exception &e) { error=e.what(); }
    catch(...) { error="Unknown native exception"; } return 1;
}
}
extern "C" const char *minimax_swiglu_test_error() { return error.c_str(); }
extern "C" int minimax_swiglu_test_layout(int ndim,const uint64_t *shape,const int64_t *up,const int64_t *gate,const int64_t *output,int64_t *result) {
    return checked([&] {
        if(ndim<0 || ndim>9) throw std::invalid_argument("Invalid rank");
        using namespace infinicore::op::swiglu_impl::ninetoothed;
        const auto layout=normalize_layout({shape,shape+ndim},{up,up+ndim},{gate,gate+ndim},{output,output+ndim});
        result[0]=layout.rank; result[1]=layout.grid; result[2]=layout.elements;
        result[3]=layout.up_span; result[4]=layout.gate_span; result[5]=layout.output_span;
        for(int i=0;i<8;++i) {
            result[6+i]=layout.shape[i]; result[14+i]=layout.up_strides[i];
            result[22+i]=layout.gate_strides[i]; result[30+i]=layout.output_strides[i];
        }
    });
}
extern "C" int minimax_swiglu_test_arguments(int ndim,const uint64_t *shape,const int64_t *up,const int64_t *gate,const int64_t *output,
    void *u,void *g,void *o,uint64_t *values) {
    return checked([&] {
        if(ndim<0 || ndim>8) throw std::invalid_argument("Invalid rank");
        using namespace infinicore::op::swiglu_impl::ninetoothed;
        const auto layout=normalize_layout({shape,shape+ndim},{up,up+ndim},{gate,gate+ndim},{output,output+ndim});
        LaunchArguments launch(layout,u,g,o); const int rank=layout.rank;
        for(int i=0;i<5+6*rank;++i) {
            if(i%(1+2*rank)==0 || i>=3+6*rank) values[i]=reinterpret_cast<uintptr_t>(*static_cast<void **>(launch.arguments[i]));
            else values[i]=static_cast<uint64_t>(*static_cast<int64_t *>(launch.arguments[i]));
        }
    });
}
// 0=eager, 1=record, 2=replay, 3=release. CPU is for the existing backend only.
extern "C" int minimax_swiglu_test_call(int device,int mode,int up_dtype,int gate_dtype,int output_dtype,int ndim,
    const uint64_t *shape,const int64_t *us,const int64_t *gs,const int64_t *os,void *up,void *gate,void *output) {
    return checked([&] {
        using namespace infinicore;
        if(mode==3) { recorded.reset(); return; }
        const Device target(device<0?Device::Type::CPU:Device::Type::HYGON,device<0?0:device); context::setDevice(target);
        if(mode==2) {
            if(!recorded) throw std::runtime_error("No recorded graph");
            recorded->run(); context::syncStream(); return;
        }
        if((mode!=0 && mode!=1) || ndim<0 || ndim>9) throw std::invalid_argument("Invalid test mode/rank");
        Shape sizes(shape,shape+ndim); bool empty=false; for(auto size:sizes) empty=empty || size==0;
        auto a=empty?Tensor::empty(sizes,dtype(up_dtype),target):Tensor::strided_from_blob(up,sizes,{us,us+ndim},dtype(up_dtype),target);
        auto b=empty?Tensor::empty(sizes,dtype(gate_dtype),target):Tensor::strided_from_blob(gate,sizes,{gs,gs+ndim},dtype(gate_dtype),target);
        auto c=empty?Tensor::empty(sizes,dtype(output_dtype),target):Tensor::strided_from_blob(output,sizes,{os,os+ndim},dtype(output_dtype),target);
        if(mode==1) {
            if(recorded) throw std::runtime_error("Release previous recorded graph");
            context::startGraphRecording();
            try { op::swiglu_(c,a,b); recorded=context::stopGraphRecording(); }
            catch(...) { context::cancelGraphRecording(); throw; }
        } else op::swiglu_(c,a,b);
        context::syncStream();
    });
}
