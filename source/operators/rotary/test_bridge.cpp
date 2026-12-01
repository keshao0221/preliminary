// Test-only C ABI for the real InfiniCore H3 rotary cache and host ABI.
#include <infinicore/ops/h3_rotary_cache.hpp>
#include <infinicore/context/context.hpp>
#include "rotary_layout.hpp"
#include <cstring>
#include <memory>
#include <string>
namespace {
thread_local std::string error;
thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
template<typename F> int checked(F function) {
    error.clear(); try { function(); return 0; }
    catch(const std::exception &value) { error=value.what(); }
    catch(...) { error="Unknown bridge exception"; }
    return 1;
}
infinicore::DataType dtype(int code) {
    using infinicore::DataType;
    switch(code) {
    case 0:return DataType::I32; case 1:return DataType::I64;
    case 2:return DataType::F16; case 3:return DataType::BF16;
    case 4:return DataType::F32; case 5:return DataType::F64; case 6:return DataType::I8;
    default:throw std::invalid_argument("Invalid test dtype");
    }
}
}
extern "C" const char *minimax_rotary_test_error() { return error.c_str(); }
extern "C" int minimax_rotary_test_layout(uint64_t rows,uint64_t dim,int64_t s0,int64_t s1,float theta,int64_t *result,uint64_t *arguments) {
    return checked([&] {
        using namespace infinicore::op::h3_rotary_cache_impl::ninetoothed;
        const auto layout=prepare_layout(rows,dim,s0,s1,theta);
        result[0]=layout.grid; result[1]=layout.input_span; result[2]=layout.output_span;
        // Placeholder addresses only; no memory access and no GPU needed.
        LaunchArguments launch(layout,reinterpret_cast<void *>(0x10000),reinterpret_cast<void *>(0x20000),4,theta);
        for(int i=0;i<25;++i) {
            if(i==0 || i==7 || i==14 || i>=23) arguments[i]=reinterpret_cast<uintptr_t>(*static_cast<void **>(launch.arguments[i]));
            else if(i==21 || i==22) { uint32_t bits=0; std::memcpy(&bits,launch.arguments[i],sizeof(bits)); arguments[i]=bits; }
            else arguments[i]=*static_cast<int64_t *>(launch.arguments[i]);
        }
    });
}
// mode 0=eager,1=record,2=replay,3=release.
extern "C" int minimax_rotary_test_call(int device,int mode,int input_type,int output_type,
    const uint64_t *input_shape,const uint64_t *output_shape,const int64_t *input_stride,const int64_t *output_stride,
    float theta,void *input,void *output) {
    return checked([&] {
        using namespace infinicore;
        if(mode==3) { recorded.reset(); return; }
        context::setDevice(Device(Device::Type::HYGON,device));
        if(mode==2) {
            if(!recorded) throw std::runtime_error("No recorded rotary graph");
            recorded->run(); context::syncStream(); return;
        }
        if(mode!=0 && mode!=1) throw std::invalid_argument("Invalid test mode");
        const Shape ishape(input_shape,input_shape+2),oshape(output_shape,output_shape+2);
        const Strides istride(input_stride,input_stride+2),ostride(output_stride,output_stride+2);
        const Device target(Device::Type::HYGON,device);
        auto a=Tensor::strided_from_blob(input,ishape,istride,dtype(input_type),target);
        auto b=Tensor::strided_from_blob(output,oshape,ostride,dtype(output_type),target);
        if(mode==1) {
            if(recorded) throw std::runtime_error("Release previous rotary graph");
            context::startGraphRecording();
            try { op::h3_rotary_cache_(b,a,theta); recorded=context::stopGraphRecording(); }
            catch(...) { context::cancelGraphRecording(); throw; }
        } else op::h3_rotary_cache_(b,a,theta);
        context::syncStream();
    });
}
