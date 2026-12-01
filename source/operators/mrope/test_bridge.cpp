// Test-only C ABI calling the actual InfiniCore API, not a numerical substitute.
#include <infinicore/ops/mrope.hpp>
#include <infinicore/context/context.hpp>
#include "mrope_layout.hpp"
#include <memory>
#include <string>
namespace {
thread_local std::string error;
thread_local std::shared_ptr<infinicore::graph::Graph> recorded;
template<typename F> int checked(F f) {
    error.clear(); try { f(); return 0; }
    catch(const std::exception &e) { error=e.what(); }
    catch(...) { error="Unknown MRoPE test exception"; }
    return 1;
}
infinicore::DataType dtype(int64_t code) {
    using infinicore::DataType;
    switch(code) {
    case 0:return DataType::F16; case 1:return DataType::BF16; case 2:return DataType::F32;
    case 3:return DataType::F64; case 4:return DataType::I32; case 5:return DataType::I64; case 6:return DataType::I8;
    default:throw std::invalid_argument("Invalid test dtype");
    }
}
std::array<infinicore::op::mrope_impl::ninetoothed::Meta,7> metadata(const int64_t *raw) {
    std::array<infinicore::op::mrope_impl::ninetoothed::Meta,7> result;
    for(size_t i=0;i<7;++i) {
        const auto rank=raw[6*i];
        if(rank<1 || rank>2) throw std::invalid_argument("Invalid test rank");
        result[i].shape.assign(raw+6*i+1,raw+6*i+1+rank);
        result[i].strides.assign(raw+6*i+3,raw+6*i+3+rank);
    }
    return result;
}
}
extern "C" const char *minimax_mrope_test_error() { return error.c_str(); }
extern "C" int minimax_mrope_test_layout(const int64_t *raw,const int64_t *params,int which,uint64_t *summary,uint64_t *arguments) {
    return checked([&] {
        using namespace infinicore::op::mrope_impl::ninetoothed;
        const auto layout=prepare_layout(metadata(raw),std::array<int64_t,6>{params[0],params[1],params[2],params[3],params[4],params[5]});
        for(size_t i=0;i<2;++i) summary[i]=layout.grids[i];
        for(size_t i=0;i<7;++i) summary[i+2]=layout.spans[i];
        std::array<void *,7> pointers;
        for(size_t i=0;i<7;++i) pointers[i]=reinterpret_cast<void *>(0x10000+i*0x100000);
        LaunchArguments launch(layout,pointers,which);
        for(int i=0;i<37;++i) {
            if(i==6 || i==13 || i==20 || i==25 || i==30 || i>=35)
                arguments[i]=reinterpret_cast<uintptr_t>(*static_cast<void **>(launch.arguments[i]));
            else arguments[i]=static_cast<uint64_t>(*static_cast<int64_t *>(launch.arguments[i]));
        }
    });
}
extern "C" int minimax_mrope_test_call(int device,int mode,const int64_t *raw,const int64_t *params,void **pointers) {
    return checked([&] {
        using namespace infinicore;
        if(mode==3) { recorded.reset(); return; }
        context::setDevice(Device(Device::Type::HYGON,device));
        if(mode==2) {
            if(!recorded) throw std::runtime_error("No recorded MRoPE graph");
            recorded->run(); context::syncStream(); return;
        }
        if(mode!=0 && mode!=1) throw std::invalid_argument("Invalid test mode");
        const auto meta=metadata(raw); std::array<Tensor,7> tensors;
        for(size_t i=0;i<7;++i) {
            Shape shape; Strides strides;
            for(auto d:meta[i].shape) { if(d<0) throw std::invalid_argument("Negative test shape"); shape.push_back(d); }
            for(auto s:meta[i].strides) strides.push_back(s);
            tensors[i]=Tensor::strided_from_blob(pointers[i],shape,strides,dtype(raw[6*i+5]),Device(Device::Type::HYGON,device));
        }
        const auto invoke=[&] { op::mrope_(tensors[0],tensors[1],tensors[2],tensors[3],tensors[4],tensors[5],tensors[6],
            params[0],params[1],params[2],params[3],params[4],params[5]!=0); };
        if(mode==1) {
            if(recorded) throw std::runtime_error("Release previous MRoPE graph");
            context::startGraphRecording();
            try { invoke(); recorded=context::stopGraphRecording(); }
            catch(...) { context::cancelGraphRecording(); throw; }
        } else invoke();
        context::syncStream();
    });
}
