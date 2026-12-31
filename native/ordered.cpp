// Xe2 ordered FP32 batched GEMM. Dense tiles share no partial sums.
// Each SIMD16 thread owns a rectangular tile. K never crosses subgroups.
#include <fstream>
#include <string>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
using std::string;
struct Ordered final:ELFCodeGenerator<HW::Xe2> {
    int M,K,N,R,S,wm,wn,mode,stages,rev,grfs,flags;
    int stride,base;
    static int shift(int x){
        if(x<=0 || (x&(x-1))) throw std::runtime_error("invalid power of two");
        int n=0;while((1<<n)<x)n++;
        return n;
    }
    // The head dimension can be traversed inside the row group dimension.
    // No two workgroups share a result or any part of a reduction.
    auto head_id(){return (flags&64)?r0.ud(rev?1:6):r0.ud(7);}
    void head(GRF h,const char* name,int rows,int cols,int width,int height){
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mul(1,h.ud(2),head_id(),uint16_t(rows));
        mul(1,h.ud(2),h.ud(2),uint16_t(4*cols));
        add(1,h.uq(0),h.uq(0),h.ud(2));
        mov(1,h.ud(2),4*cols-1);
        mov(1,h.ud(3),rows-1);
        mov(1,h.ud(4),4*cols-1);
        mov(1,h.ud(7),width-1+((height-1)<<8));
    }
    GRF av(int p,int i,int k){
        if(flags&16)return GRF(20+(p/2)*2*stride+(p%2)*8+k);
        return GRF(20+p*stride+i*8+k);}
    GRF bv(int p,int j,int k){
        if(flags&16)return GRF(20+(p/2)*2*stride+16+((flags&4)?1:0)+(p%2)*8+k);
        return GRF(20+p*stride+R/2+((flags&4)?1:0)+j*8+k);}
    GRF cv(int i,int j){return GRF(base+j*R+i);}
    void read(int p){
        auto hint=(flags&1)?L1UC_L3C:L1C_L3C;
        for(int i=0;i<R/16;i++){
            GRF h(8+i);
            if(mode==2)load(1,av(p,i,0),block_2d(D32,16,8)|hint,A64,h);
            else load(1,av(p,i,0),block_2d(D32,8,16)|transpose|hint,A64,h);
        }
        for(int j=0;j<S/16;j++){
            GRF h(12+j);
            if(mode==1)load(1,bv(p,j,0),block_2d(D32,8,16)|transpose|hint,A64,h);
            else load(1,bv(p,j,0),block_2d(D32,16,8)|hint,A64,h);
        }
        for(int i=0;i<R/16;i++){auto off=GRF(8+i).ud(mode==2?6:5);add(1,off,off,8);}
        for(int j=0;j<S/16;j++){auto off=GRF(12+j).ud(mode==1?5:6);add(1,off,off,8);}
    }
    // Load two adjacent slices in one message per operand. The old
    // arithmetic loop still consumes the slices in strictly increasing K.
    void read_pair(int p){
        auto hint=(flags&1)?L1UC_L3C:L1C_L3C;
        if(mode==2){
            load(1,av(p,0,0),block_2d(D32,16,16)|hint,A64,r8);
            add(1,r8.ud(6),r8.ud(6),16);
        }else{
            for(int q=0;q<2;q++){
                load(1,av(p+q,0,0),block_2d(D32,8,16)|transpose|hint,A64,r8);
                add(1,r8.ud(5),r8.ud(5),8);
            }
        }
        load(1,bv(p,0,0),block_2d(D32,16,16)|hint,A64,r12);
        add(1,r12.ud(6),r12.ud(6),16);
    }
    void calc(int p){
        for(int k=0;k<8;k++){
            for(int j=0;j<S/16;j++){
                auto b=bv(p,j,k);
                for(int i=0;i<R;i++){
                    auto a=av(p,i/16,k);
                    auto c=cv(i,j);
                    if(flags&2)mad(16,c.f(),c.f(),a.f(i%16),b.f());
                    else mad(16,c.f(),c.f(),b.f(),a.f(i%16));
                }
            }
        }
    }
    void emit(){
        if(mode<0 || mode>2 || M<16 || K<32 || N<16 || M>8192 || N>8192 || K>8192 ||
           R%16 || R<16 || R>32 || S%16 || S<16 || S>64 || wm<=0 || wn<=0 || wm*wn>32 ||
           M%(wm*R) || N%(wn*S) || K%32 || (grfs!=128 && grfs!=256) ||
           (stages!=2 && stages!=4))throw std::runtime_error("bad tile");
        if((flags&256) && (R!=16 || M%32 || (mode!=0 && !(mode==1 && (flags&8)))))
            throw std::runtime_error("invalid row bound sharing");
        // Stagger the two source register ranges and keep stage parity fixed.
        stride=(R+S)/2+((flags&4)?2:0);
        if((flags&16) && (R!=16 || S!=16 || stages!=4 || mode==1))
            throw std::runtime_error("invalid paired load shape");
        base=20+stages*stride;
        if(base+R*S/16>grfs)throw std::runtime_error("GRF budget");
        externalName("arc_ordered_mm");
        requireSIMD(16);requireStatelessWrites();requireGRF(grfs);
        requireLocalID(1);requireWorkgroup(16*wm*wn);
        for(auto name:{"a","b","c"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto m=r7.ud(1),n=r7.ud(2),count=r7.d(3);
        mov(1,m,(flags&64)?r0.ud(7):r0.ud(rev?1:6));mov(1,n,r0.ud(rev?6:1));
        if(flags&32)add(1,m,-m,uint32_t(M/(wm*R)-1));
        shr(1,r7.ud(0),getLocalID(0).uw(0),4);
        shl(1,m,m,shift(wm));shl(1,n,n,shift(wn));
        shr(1,r7.ud(4),r7.ud(0),shift(wn));
        and_(1,r7.ud(5),r7.ud(0),wn-1);
        add(1,m,m,r7.ud(4));add(1,n,n,r7.ud(5));
        // Causal products are only selected for masks owned by the graph.
        if(flags&512) {
            // Tiles from the causal indexer have an exact triangular bound.
            // A transposed reduction skips its all-zero prefix, while a
            // forward product skips only a suffix beyond the last query.
            mul(1,r6.ud(0),m,uint16_t(R));
            if(mode!=2)add(1,r6.ud(0),r6.ud(0),R);
        } else mov(1,r6.ud(0),mode==2?0:K);
        mul(1,m,m,uint16_t(R));mul(1,n,n,uint16_t(S));
        // A private score tile may be left unwritten only when its
        // consumer uses the exact same row boundary. No observer sees it.
        Label retire;
        if(flags&8){
            if(mode!=1 || S!=16)throw std::runtime_error("sparse score output");
            cmp(1|ge|f0[0],n,r6.ud(0));jmpi(1|f0[0],retire);
        }
        head(r16,"c",M,N,16,8);
        for(int j=0;j<S/16;j++)for(int i=0;i<R;i++)mov(16,cv(i,j).f(),0.f);
        Label done,loop,restart,tail;
        if(mode==1){
            if(!(flags&136)){
                cmp(1|ge|f0[0],n,r6.ud(0));jmpi(1|f0[0],done);
            }
            mov(1,count,K);
        }else if(mode==2){
            add(1,count,-r6.d(0),K);
            cmp(1|le|f0[0],count,0);jmpi(1|f0[0],done);
        }else{
            mov(1,count,r6.d(0));
            cmp(1|le|f0[0],count,0);jmpi(1|f0[0],done);
        }
        if(mode==2)head(r8,"a",K,M,16,(flags&16)?16:8);
        else head(r8,"a",M,K,8,16);
        if(mode==1)head(r12,"b",N,K,8,16);
        else head(r12,"b",K,N,16,(flags&16)?16:8);
        if(mode==2){
            mov(1,r8.ud(6),r6.ud(0));mov(1,r12.ud(6),r6.ud(0));
        }
        for(int i=0;i<R/16;i++){
            GRF h(8+i);
            if(i)mov(16,h.ud(),r8.ud());
            add(1,h.ud(mode==2?5:6),m,16*i);
        }
        for(int j=0;j<S/16;j++){
            GRF h(12+j);
            if(j)mov(16,h.ud(),r12.ud());
            add(1,h.ud(mode==1?6:5),n,16*j);
        }
        mark(restart);
        if(flags&16)read_pair(0);
        else for(int p=0;p<stages-1;p++)read(p);
        mark(loop);
        for(int p=0;p<stages;p++){
            if(flags&16){
                if(p%2==0)read_pair((p+2)%4);
            }else read((p+stages-1)%stages);
            calc(p);
            // Runtime attention bounds may be multiples of 16, although
            // four stages contain 32 terms. Retire the two-stage tail exactly.
            if(p==1 && stages==4 && mode!=1){
                cmp(1|eq|f0[0],count,int32_t(16));
                jmpi(1|f0[0],tail);
            }
        }
        add(1|gt|f0[0],count,count,-8*stages);
        jmpi(1|f0[0],loop);
        if(stages==4 && mode!=1)mark(tail);
        if(mode==0){
            // The omitted suffix multiplies signed zeros by finite values.
            // It can only affect accumulators whose exact word is -0.
            // In that rare case continue the full FMA chain without clearing it.
            cmp(1|ge|f0[0],r6.ud(0),uint32_t(K));
            jmpi(1|f0[0],done);
            mov(16,r17.ud(),0u);
            for(int j=0;j<S/16;j++)for(int i=0;i<R;i++){
                cmp(16|eq|f0[0],cv(i,j).ud(),0x80000000u);
                mov(16|f0[0],r17.ud(),1u);
            }
            cmp(16|nz|f0[0],r17.ud(),0u);
            mov(1,r18.uw(0),f0[0]);
            cmp(1|eq|f0[0],r18.uw(0),uint16_t(0));
            jmpi(1|f0[0],done);
            for(int i=0;i<R/16;i++)mov(1,GRF(8+i).ud(5),r6.ud(0));
            for(int j=0;j<S/16;j++)mov(1,GRF(12+j).ud(6),r6.ud(0));
            add(1,count,-r6.d(0),K);
            mov(1,r6.ud(0),uint32_t(K));
            jmpi(1,restart);
        }
        mark(done);
        for(int j=0;j<S/16;j++){
            add(1,r16.ud(5),n,16*j);
            for(int i=0;i<R;i+=8){
                add(1,r16.ud(6),m,i);
                store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r16,cv(i,j));
            }
        }
        if(flags&8)mark(retire);
        epilogue();
    }
    Ordered(int* v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        M=v[0];K=v[1];N=v[2];R=v[3];S=v[4];wm=v[5];wn=v[6];mode=v[7];
        stages=v[8];rev=v[9];grfs=v[10];flags=v[11];emit();
    }
};
std::vector<uint8_t> generate_ordered(int* config) { return Ordered(config).getBinary(); }

// Xe2 ordered norm. One SIMD16 subgroup owns a whole logical output.
// No atomics, no SLM, no cross-subgroup reductions.
struct RowNorm final : ELFCodeGenerator<HW::Xe2> {
    int raw,workers,policy;
    // Form 16 groups of 8 consecutive BF16 values. Keep the same
    // odd-square, even-square FMA and adjacent pairs as the TN epilogue.
    #include "norm_leaf.hpp"
    void reduce(int src){
        // For 256 FP32 partials the order of the distances is
        // 128,16,8,4,2,1,32,64. Preserve the input order of each add.
        for(int j=0;j<8;j+=2)
            add(32,GRF(32+j).f(),GRF(src+j).f(),GRF(src+8+j).f());
        for(int i=0;i<4;i++)
            add(16,GRF(40+i).f(),GRF(32+2*i).f(),GRF(33+2*i).f());
        for(int k=8;k;k>>=1){
            for(int i=0;i<4;i++)
                mov(k,GRF(44+i).ud(),GRF(40+i).ud(k)(1));
            for(int i=0;i<4;i++)
                add(k,GRF(40+i).f(),GRF(40+i).f(),GRF(44+i).f());
        }
        add(1,r40.f(0),r40.f(0),r41.f(0));
        add(1,r42.f(0),r42.f(0),r43.f(0));
        add(1,r40.f(0),r40.f(0),r42.f(0));
        store(1,D32|L1WB_L3WB,A64,r8,r40);
    }
    RowNorm(int x,int y,int z,bool grouped=false):ELFCodeGenerator(Product{ProductFamily::BMG,0}),raw(x),workers(y),policy(z){
        if(raw<0 || raw>1 || workers<1 || workers>16 || (workers&(workers-1)) ||
            policy<0 || policy>7)throw std::runtime_error("invalid reduction");
        externalName(grouped?"arc_group_norm":"arc_ordered_norm");
        requireSIMD(16);requireStatelessWrites();requireGRF(128);
        requireLocalID(1);requireWorkgroup(workers*16);
        if(grouped)newArgument("plan",ExternalArgumentType::GlobalPtr);
        else for(auto p:{"x","y"})newArgument(p,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        shr(1,r7.ud(0),getLocalID(0).uw(0),4);
        if(grouped) {
            // One pair of pointers per workgroup. Each SIMD still reduces
            // a full 2048-element block in the original order.
            shl(1,r7.ud(1),r0.ud(1),4);
            add(1,r10.uq(0),getArgument("plan"),r7.ud(1));
            load(1,r11,D32|V4T|L1C_L3C,A64,r10);
            shl(1,r7.ud(1),r7.ud(0),2);
            shl(1,r7.ud(2),r7.ud(0),12);
            add(1,r8.uq(0),r11.uq(1),r7.ud(1));
            add(1,r9.uq(0),r11.uq(0),r7.ud(2));
        } else {
            mul(1,r7.ud(1),r0.ud(1),uint16_t(workers));
            add(1,r7.ud(0),r7.ud(0),r7.ud(1));
            shl(1,r7.ud(1),r7.ud(0),2);
            add(1,r8.uq(0),getArgument("y"),r7.ud(1));
            shl(1,r7.ud(2),r7.ud(0),raw?12:10);
            add(1,r9.uq(0),getArgument("x"),r7.ud(2));
        }
        const int count=raw?16:4;
        const int distance=policy&4?count:policy&2?4:8;
        const auto hint=policy&1?L1UC_L3C:L1C_L3C;
        for(int i=1;i<count;i++)
            add(1,GRF(9+i).uq(0),r9.uq(0),uint32_t(i*256));
        for(int i=0;i<count+distance;i++){
            if(i<count)
                load(1,GRF(32+4*i),D32|V64T|hint,A64,GRF(9+i));
            if(raw && i>=distance)leaf(32+4*(i-distance),96+i-distance);
        }
        reduce(raw?96:32);
        epilogue();
    }
};
std::vector<uint8_t> generate_group_norm() {
    return RowNorm(1,8,2,true).getBinary();
}
std::vector<uint8_t> generate_row_norm(int raw,int workers) {
    return RowNorm(raw,workers,raw?2:0).getBinary();
}

#include "residual.hpp"
#include "momentum.hpp"
#include "adam.hpp"
