#pragma once
// Host dispatch metadata only. Both numerical paths are Nine-generated.
#include "mha_layout.hpp"
#include "kernel_metadata.hpp"
#include <string>

namespace minimax_nine_mha {
struct KernelChoice { unsigned query_block,grid,shared;std::string relative_binary; };
inline KernelChoice choose_kernel(const Layout &p,int dtype) {
    if(dtype<0||dtype>2)throw std::invalid_argument("MHA dtype metadata");
    const bool candidate=dtype==2&&p.dim==128;
    const unsigned query_block=candidate?64:16;
    const auto grid=mul(mul(p.batch,p.hq),(p.nq+query_block-1)/query_block);
    if(grid>UINT32_MAX/256)throw std::invalid_argument("MHA selected grid overflow");
    const char *names[3]={"f32","f16","bf16"};
    std::string binary=candidate?"query64_key64_d128/kernels/bf16/kernel.hsaco":
        "tile"+std::to_string(p.tile)+"/kernels/"+names[dtype]+"/kernel.hsaco";
    return {query_block,static_cast<unsigned>(grid),candidate?16384:shared_bytes(p.tile,dtype),binary};
}
}
