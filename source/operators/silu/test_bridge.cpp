// Test-only C ABI adapter calling the real rebuilt InfiniCore silu_ entry.
#include <infinicore/ops/silu.hpp>
#include <infinicore/context/context.hpp>
#include <infinicore/graph/graph.hpp>
#include "silu_layout.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string last_error;
thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
infinicore::DataType dtype(int code) {
    switch (code) {
    case 0:return infinicore::DataType::F32;
    case 1:return infinicore::DataType::F16;
    case 2:return infinicore::DataType::BF16;
    case 3:return infinicore::DataType::F64;
    default:throw std::invalid_argument("Invalid test dtype");
    }
}
template<typename F> int checked(F function) {
    last_error.clear();
    try { function(); return 0; }
    catch (const std::exception &e) { last_error=e.what(); }
    catch (...) { last_error="Unknown native exception"; }
    return 1;
}
}
extern "C" const char *minimax_silu_test_error() { return last_error.c_str(); }
extern "C" int minimax_silu_test_layout(int ndim,const uint64_t *shape,const int64_t *in,const int64_t *out,int64_t *result) {
    return checked([&] {
        if (ndim<0 || ndim>9) throw std::invalid_argument("Invalid rank");
        std::vector<size_t> sizes(shape,shape+ndim);
        std::vector<ptrdiff_t> input(in,in+ndim),output(out,out+ndim);
        const auto layout=infinicore::op::silu_impl::ninetoothed::normalize_layout(sizes,input,output);
        result[0]=layout.rank; result[1]=layout.grid; result[2]=layout.elements;
        result[3]=layout.input_span; result[4]=layout.output_span;
        for (int i=0;i<8;++i) {
            result[5+i]=layout.shape[i]; result[13+i]=layout.input_strides[i]; result[21+i]=layout.output_strides[i];
        }
    });
}
extern "C" int minimax_silu_test_arguments(int ndim,const uint64_t *shape,const int64_t *in,const int64_t *out,
    void *input,void *output,uint64_t *values) {
    return checked([&] {
        if (ndim<0 || ndim>8) throw std::invalid_argument("Invalid rank");
        using namespace infinicore::op::silu_impl::ninetoothed;
        const auto layout=normalize_layout({shape,shape+ndim},{in,in+ndim},{out,out+ndim});
        LaunchArguments launch(layout,input,output);
        const int rank=layout.rank;
        for (int i=0;i<4+4*rank;++i) {
            if (i==0 || i==1+2*rank || i>=2+4*rank) values[i]=reinterpret_cast<uintptr_t>(*static_cast<void **>(launch.arguments[i]));
            else values[i]=static_cast<uint64_t>(*static_cast<int64_t *>(launch.arguments[i]));
        }
    });
}
// mode 0=eager, 1=record (instantiate only), 2=replay recorded graph, 3=release.
// CPU (-1) is used solely to verify that the ordinary CPU backend still works.
extern "C" int minimax_silu_test_call(int device,int mode,int input_dtype,int output_dtype,int ndim,
    const uint64_t *shape,const int64_t *input_strides,const int64_t *output_strides,void *input,void *output) {
    return checked([&] {
        using namespace infinicore;
        if (mode==3) { recorded.reset(); return; }
        const Device target(device<0 ? Device::Type::CPU : Device::Type::HYGON,device<0 ? 0 : device);
        context::setDevice(target);
        if (mode==2) {
            if (!recorded) throw std::runtime_error("No recorded graph");
            recorded->run(); context::syncStream(); return;
        }
        if ((mode!=0 && mode!=1) || ndim<0 || ndim>9) throw std::invalid_argument("Invalid test mode or rank");
        Shape sizes(shape,shape+ndim);
        Strides is(input_strides,input_strides+ndim),os(output_strides,output_strides+ndim);
        bool empty=false; for (auto size:sizes) empty=empty || size==0;
        auto a=empty ? Tensor::empty(sizes,dtype(input_dtype),target) : Tensor::strided_from_blob(input,sizes,is,dtype(input_dtype),target);
        auto b=empty ? Tensor::empty(sizes,dtype(output_dtype),target) : Tensor::strided_from_blob(output,sizes,os,dtype(output_dtype),target);
        if (mode==1) {
            if (recorded) throw std::runtime_error("Release the previous recorded graph first");
            context::startGraphRecording();
            try { op::silu_(b,a); recorded=context::stopGraphRecording(); }
            catch (...) { context::cancelGraphRecording(); throw; }
        } else op::silu_(b,a);
        context::syncStream();
    });
}
