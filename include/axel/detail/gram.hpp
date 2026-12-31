#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace axel::detail {
// Each 32 x width result tile owns its transpose. On a diagonal square
// both halves are computed directly. The kernel masks padded subgroups.
struct GramLayout {
    int side,span,width;
    bool packed,column_first;
    int subgroups() const {return (span/32)*(span/width);}
    int entries_per_group() const {return packed?subgroups():1;}
    std::vector<uint32_t> coordinates() const {
        if(side<=0 || side>=32768 || (span!=64 && span!=128 && span!=256)
           || side%span || (width!=32 && width!=64) || span%width
           || span/width<2 || subgroups()>32)
            throw std::invalid_argument("Invalid Gram geometry");
        std::vector<uint32_t> result;
        auto put=[&](int row,int col){result.push_back((uint32_t(row)<<16)|uint32_t(col));};
        auto block=[&](int i,int j) {
            if(!packed){put(i,j);return;}
            for(int r=i;r<i+span;r+=32)
                for(int c=j;c<j+span && c<=r;c+=width)put(r,c);
        };
        if(column_first) {
            for(int j=0;j<side;j+=span)
                for(int i=j;i<side;i+=span)block(i,j);
        } else {
            // Put the partially occupied diagonal blocks together.
            for(int i=0;i<side;i+=span)
                for(int j=0;j<i+(packed?0:span);j+=span)block(i,j);
            if(packed)for(int i=0;i<side;i+=span)block(i,i);
        }
        while(result.size()%entries_per_group())result.push_back(UINT32_MAX);
        return result;
    }
};

inline GramLayout gram_layout(int side,int inner,int batch,bool transpose) {
    // Narrow products need independent workgroups. Wider tiles are useful
    // when the batch supplies enough groups to cover the Xe cores.
    bool pack=side>=512 && side%128==0 && inner>=512 && inner<=2*side;
    int span=transpose && side%256==0?256:side%128==0?128:64;
    if(pack) {
        int blocks=side/64;
        int groups=(blocks*(blocks+1)+31)/32;
        int64_t work=int64_t(groups)*batch;
        span=side%256==0 && work>=32?256:128;
        // A partially occupied last wave of 32 wide groups can cost
        // more than computing the full diagonal of smaller squares.
        if(!transpose && inner==side && side>=1024 && span==256 &&
           work*8 < ((work+31)/32)*32*7)
            return {side,128,32,false,false};
    }
    return {side,span,span==256?64:32,pack,pack && transpose};
}

inline std::array<int,15> matrix_step_config(int r,int c) {
    int dim=r<c?r:c;
    int wm=r%128?2:4,wn=c%128?2:4;
    if(wm==2 && c%256==0)wn=8;
    if(wn==2 && r%256==0)wm=8;
    std::array<int,15> cfg={r,dim,c,32,32,wm,wn,dim<192?2:3,2,0,256,dim<512?534:566,0,2,0};
    // Keep the last product's BF16 rounding point. On deep
    // reductions only the instruction order across independent
    // accumulators and the master read issue time can change.
    if(dim>=1024) {
        cfg[7]=4;
        if(wm==2) {
            cfg[8]=3;cfg[13]=3;cfg[14]=(4<<5)|12;
        } else {
            cfg[11]|=2<<28;
            cfg[14]=wn==2?(4<<5)|2:(5<<5)|2;
            if(wn==2)cfg[7]=3;
        }
    }
    return cfg;
}
} // namespace axel::detail
