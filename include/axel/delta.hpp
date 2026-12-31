#pragma once
#include "train.hpp"

namespace axel {
// A sequence is a contiguous run of rows. Keys and queries can be shared
// by multiple consecutive value heads. All heads have the same feature width.
struct DeltaLayout {
    int tokens,sequence,heads,values,width;
    void validate() const;
    int columns() const {return (2*heads+values)*width;}
};
struct DeltaBlock {
    Device* owner;
    DeltaLayout layout;
    BF16 *q,*k,*v,*inverse,*w,*history,*adjusted,*scores,*adjoint_scores;
    BF16* scaled_keys=nullptr;
    float *iq,*ik,*prefix;
    // The tape retains QKV until the value adjoint has been computed.
    // Standalone callers can omit the pointer to keep a private value copy.
    const BF16* saved_qkv;
    explicit DeltaBlock(Device& device,DeltaLayout dimensions,const BF16* retained=nullptr);
    DeltaBlock(const DeltaBlock&)=delete;
    DeltaBlock& operator=(const DeltaBlock&)=delete;
    ~DeltaBlock();
    void backward(Graph& graph,const BF16* beta,const BF16* dy,BF16* dqkv,BF16* dbeta,float* dgate);
    void forward(Graph& graph,const BF16* qkv,const BF16* beta,const float* log_gate,BF16* output);
};
} // namespace axel
