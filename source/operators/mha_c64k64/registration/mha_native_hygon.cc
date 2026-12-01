#ifdef ENABLE_HYGON_API
// Registered real InfiniCore MHA. No legacy numerical fallback.
#include <infinicore/ops/mha.hpp>
#include <infinicore/context/context.hpp>
#include "mha_layout.hpp"
#include "kernel_metadata.hpp"
#include "query_tile_metadata.hpp"
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <string>
#include <unordered_map>

namespace infinicore::op::mha_impl::hygon {
namespace {
using Launch=int(*)(const char *,unsigned,unsigned,unsigned,int,const int64_t *,void *,void **);
using Error=const char *(*)();
struct Runtime {void *handle;Launch launch;Error error;};
Runtime &runtime(const std::string &root) {
    static std::mutex mutex;static std::unordered_map<std::string,Runtime> cache;
    std::lock_guard<std::mutex> guard(mutex);auto it=cache.find(root);if(it!=cache.end())return it->second;
    auto lib=dlopen((root+"/libminimax_nine_mha_runtime.so").c_str(),RTLD_NOW|RTLD_LOCAL);
    if(!lib)throw std::runtime_error(std::string("Nine MHA host load failed: ")+dlerror());
    auto fn=reinterpret_cast<Launch>(dlsym(lib,"minimax_nine_mha_launch"));auto error=reinterpret_cast<Error>(dlsym(lib,"minimax_nine_mha_error"));
    if(!fn||!error){dlclose(lib);throw std::runtime_error("Nine MHA host ABI mismatch");}
    return cache.emplace(root,Runtime{lib,fn,error}).first->second;
}
struct Planned {
    graph::GraphTensor out,q,k,v;
    minimax_nine_mha::Layout layout;
    float scale;bool causal;int dtype;std::string root;
};
void *plan(Tensor out,const Tensor &q,const Tensor &k,const Tensor &v,std::optional<Tensor> alibi,float scale,bool causal) {
    if(alibi.has_value())throw std::invalid_argument("Nine MHA does not support ALiBi; no fallback");
    minimax_nine_mha::Matrix shapes{},strides{};std::array<Tensor,4> tensors{out,q,k,v};
    for(int t=0;t<4;++t) {
        auto a=tensors[t];
        if(!a||a->ndim()!=4||a->device()!=out->device()||a->dtype()!=out->dtype())throw std::invalid_argument("Nine MHA requires equal types/devices and rank four");
        for(int d=0;d<4;++d){shapes[t][d]=a->size(d);strides[t][d]=a->stride(d);}
    }
    int dtype=-1;
    switch(q->dtype()){case DataType::F32:dtype=0;break;case DataType::F16:dtype=1;break;case DataType::BF16:dtype=2;break;default:throw std::invalid_argument("Nine MHA requires F32/F16/BF16");}
    if(!std::isfinite(scale))throw std::invalid_argument("Nine MHA scale must be finite");
    const char *root=std::getenv("INFINICORE_NINETOOTHED_MHA_ROOT");
    if(!root||!root[0])throw std::runtime_error("Nine MHA root required; handwritten legacy MHA disabled");
    auto selected_layout=minimax_nine_mha::layout(shapes,strides);
    selected_layout.grid=minimax_nine_mha::choose_kernel(selected_layout,dtype).grid;
    return new Planned{graph::GraphTensor(out),graph::GraphTensor(q),graph::GraphTensor(k),graph::GraphTensor(v),selected_layout,scale,causal,dtype,root};
}
void run(void *opaque) {
    auto &p=*static_cast<Planned *>(opaque);if(!p.layout.grid)return;
    std::array<void *,4> data{p.out->data(),p.q->data(),p.k->data(),p.v->data()};
    minimax_nine_mha::reject_alias(p.layout,data,p.dtype==0?4:2);
    if(context::getDevice()!=p.out->device())context::setDevice(p.out->device());
    minimax_nine_mha::Arguments args(p.layout,data,p.scale,p.causal);
    const auto choice=minimax_nine_mha::choose_kernel(p.layout,p.dtype);
    auto binary=p.root+"/"+choice.relative_binary;
    int64_t meta[11]={p.layout.batch,p.layout.nq,p.layout.nk,p.layout.hq,p.layout.hk,p.layout.dim,int64_t(p.causal),p.layout.strides[1][2],p.layout.strides[2][2],p.layout.strides[3][2],p.layout.strides[0][2]};
    auto &host=runtime(p.root);const auto shared=choice.shared;
    if(host.launch(binary.c_str(),p.layout.grid,shared,p.layout.tile,p.dtype,meta,context::getStream(),args.values.data()))throw std::runtime_error(std::string("Nine MHA launch failed: ")+host.error());
}
void cleanup(void **p){delete static_cast<Planned *>(*p);*p=nullptr;}
const bool registered=[](){MultiheadAttention::plan_dispatcher().registerDevice(Device::Type::HYGON,&plan);MultiheadAttention::run_dispatcher().registerDevice(Device::Type::HYGON,&run);MultiheadAttention::cleanup_dispatcher().registerDevice(Device::Type::HYGON,&cleanup);return true;}();
class NineOperator final:public graph::GraphOperator {
    void *planned_;
public:
    NineOperator(Tensor out,const Tensor &q,const Tensor &k,const Tensor &v,std::optional<Tensor> alibi,float scale,bool causal)
        :planned_(plan(out,q,k,v,alibi,scale,causal)){}
    ~NineOperator() override{cleanup(&planned_);}
    bool is_device_graph_capture_safe()const override{return false;}
    void run()const override{hygon::run(planned_);}
};
} // namespace
void execute_ninetoothed(Tensor out,const Tensor &q,const Tensor &k,const Tensor &v,std::optional<Tensor> alibi,float scale,bool causal){
    auto op=std::make_shared<NineOperator>(out,q,k,v,alibi,scale,causal);
    if(context::isGraphRecording())context::addGraphOperator(op);else op->run();
}
} // namespace infinicore::op::mha_impl::hygon
#endif
