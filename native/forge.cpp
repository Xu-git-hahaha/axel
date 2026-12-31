// Native Xe2 BF16 x BF16 -> FP32 accumulate -> BF16. No GEMM library call.
// All sizes in elements, matrix A[M,K], B[K,N], C[M,N]. Exact, full tiles only.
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
struct AxelGemm final:ELFCodeGenerator<HW::Xe2> {
    int M,K,N,R,S,wm,wn,unroll,stages,reverse,grfs,cache;
    // Low two bits pad each A bank before B. The next two move the
    // accumulator origin independently. Bit 4 submits B before A.
    int placement=0;
    bool update,early_master;
    #include "last_product.hpp"
    int rgC,inc,cluster,order,panel;
    bool nt,swif,batched,paired; int parts;
    static int shift(int val) {
        int b=0;while((1<<b)<val)b++;
        if(val!=(1<<b))throw std::runtime_error("power of two required");
        return b;
    }
    GRF aa(int p){return GRF(24+p*inc);}
    GRF bb(int p,int col){return GRF(24+p*inc+R/2+8*col+(placement&3));}
    GRF cc(int i,int j){return GRF(rgC+i*8+j*R);}
    void head(GRF q,const char* key,int rows,int cols,int width,int height) {
        mov(16,q.ud(),0u);
        mov(1,q.uq(0),getArgument(key));
        if(batched){
            // A complete GEMM per z slice. Rebase the prefetch headers too.
            // The host checks each complete operand fits in 32-bit byte offsets.
            mul(1,q.ud(2),r0.ud(7),uint16_t(rows));
            mul(1,q.ud(2),q.ud(2),uint16_t(2*cols));
            add(1,q.uq(0),q.uq(0),q.ud(2));
        }
        mov(1,q.ud(2),2*cols-1);
        mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),2*cols-1);
        mov(1,q.ud(7),width-1+((height-1)<<8));
    }
    void load_next(int p){
        auto hint=cache&1?L1UC_L3C:L1C_L3C;
        auto aa_step=[&](){add(1,r8.ud(5),r8.ud(5),16);if(swif)add(1,r18.ud(5),r18.ud(5),16);};
        bool later=placement&16;
        if(swif){
            load(1,aa(p),block_2d(D16,16,R/2)|hint,A64,r8);
            load(1,GRF(aa(p).getBase()+R/4),block_2d(D16,16,R/2)|hint,A64,r18);
        }else if(!later)load(1,aa(p),block_2d(D16,16,R)|hint,A64,r8);
        if(order==0&&!later)aa_step();
        for(int j=0;j<S/16;j+=cluster){
            auto hdr=GRF(9+j);
            int count=std::min(cluster,S/16-j);
            if(nt) load(1,bb(p,j),block_2d(D32,8,16)|transpose|hint,A64,hdr);
            else load(1,bb(p,j),block_2d(D16,16,16,count)|vnni|hint,A64,hdr);
            if(order==0)add(1,hdr.ud(nt?5:6),hdr.ud(nt?5:6),nt?8:16);
        }
        if(later){
            load(1,aa(p),block_2d(D16,16,R)|hint,A64,r8);
            if(order==0)aa_step();
        }
        if(order==1){
            aa_step();
            for(int j=0;j<S/16;j+=cluster) add(1,GRF(9+j).ud(nt?5:6),GRF(9+j).ud(nt?5:6),nt?8:16);
        }
    }
    #include "dpas_packets.hpp"
    void calc(int p) {
        for(int j=0;j<S/16;j++)
          for(int i=0;i<R/8;i++){
            auto d=cc(i,j);
            // The four independent output groups use the same B registers.
            // nGEN places their consumption waits before the chain and
            // tracks completion with its final instruction. K order is fixed.
            InstructionModifier mod=16;
            if((cache&512) && i+1<R/8)mod|=Atomic;
            dpas(mod,8,8,d.f(),d.f(),bb(p,j).bf(),GRF(aa(p).getBase()+4*i).bf());
          }
    }
    void setup_pf(){
        int hA=(swif?R/2:R)/wn;
        head(r14,"a",M,K,32,hA);
        mul(1,r6.ud(0),r7.ud(5),uint16_t(hA));
        add(1,r14.ud(6),m0(),r6.ud(0));
        if(swif){mov(16,r19.ud(),r14.ud());add(1,r19.ud(6),r14.ud(6),M/2);}
        if(paired){
            int hB=S/2/wm;
            head(r15,"b",N,K,32,hB);
            head(r16,"u",N,K,32,hB);
            mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
            add(1,r15.ud(6),n0(),r6.ud(1));
            mov(1,r16.ud(6),r15.ud(6));
        }else if(nt){
            int hB=S/wm;
            head(r15,"b",N,K,32,hB);
            mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
            add(1,r15.ud(6),n0(),r6.ud(1));
        }else{
            int hB=32/wm;
            mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
            for(int j=0;j<S;j+=32) {
                GRF hdr(15+j/32);
                head(hdr,"b",K,N,std::min(S-j,32),hB);
                mov(1,hdr.ud(6),r6.ud(1));
                add(1,hdr.ud(5),n0(),j);
            }
        }
    }
    Subregister m0(){return r7.ud(1);}
    Subregister n0(){return r7.ud(2);}
    void prefetch(){
        auto policy=(cache&256)?L1UC_L3C:L1C_L3C;
        if(swif){
            load(1,null,block_2d(D16,32,R/2/wn)|policy,A64,r14);
            load(1,null,block_2d(D16,32,R/2/wn)|policy,A64,r19);
            add(1,r19.ud(5),r19.ud(5),32);
        }else load(1,null,block_2d(D16,32,R/wn)|policy,A64,r14);
        if(paired){
            for(auto q:{r15,r16})load(1,null,block_2d(D16,32,S/2/wm)|policy,A64,q);
            add(1,r16.ud(5),r16.ud(5),32);
        }else if(nt)load(1,null,block_2d(D16,32,S/wm)|policy,A64,r15);
        else for(int j=0;j<S;j+=32)
            load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,GRF(15+j/32));
        add(1,r14.ud(5),r14.ud(5),32);
        add(1,r15.ud(nt?5:6),r15.ud(nt?5:6),32);
        if(!nt && S>32)add(1,r16.ud(6),r16.ud(6),32);
    }
    #include "norm_epilogue.hpp"
    // Two distinct right operands share each A block. Keep both rounded
    // projections for backward and feed the BF16 gate bits to the SiLU table.
    void product_grad(){
        auto m=m0(),n=n0();
        if(rgC<104)throw std::runtime_error("activation gradient scratch");
        for(int j=0;j<S/16;j++){
            for(auto q:{r13,r17,r18,r19})add(1,q.ud(5),n,j*16);
            for(int i=0;i<R/8;i+=2){
                int src=cc(i,j).getBase();
                for(auto q:{r13,r17,r18,r19})add(1,q.ud(6),m,i*8);
                const int A=rgC+R*S/16+j*R/2+i*4;
                const int U=A+R*S/32;
                for(int x=0;x<16;x++)mov(16,GRF(src+x).bf(0)(1),GRF(src+x).f());
                for(int x=0;x<16;x++){
                    auto reg=GRF(40+2*(x%8));
                    auto idx=reg.ud(0)(2);
                    mov(16,idx,GRF(A+x/2).uw((x%2)*16)(1));
                    shl(16,idx,idx,3);
                    add(16,reg.uq(),r20.uq(0),idx);
                    load(16,GRF(56+x*2),D32|V2|L1C_L3C,A64,reg);
                }
                for(int x=0;x<16;x++)mov(16,GRF(src+x).f(),GRF(src+x).bf(0)(1));
                for(int x=0;x<16;x++)mov(16,GRF(40+x).f(),GRF(U+x/2).bf((x%2)*16)(1));
                for(int x=0;x<16;x+=2)mul(32,GRF(40+x).f(),GRF(40+x).f(),GRF(src+x).f());
                for(int x=0;x<16;x++)mov(16,GRF(40+x).bf(0)(1),GRF(40+x).f());
                for(int x=0;x<16;x++)mov(16,GRF(40+x).f(),GRF(40+x).bf(0)(1));
                for(int x=0;x<16;x++)mov(16,GRF(24+x).f(),GRF(A+x/2).bf((x%2)*16)(1));
                for(int x=0;x<16;x++)add(16,GRF(88+x).f(),-GRF(56+x*2).f(),1.f);
                for(int x=0;x<16;x++)mul(16,GRF(src+x).f(),GRF(src+x).f(),GRF(57+x*2).f());
                for(int x=0;x<16;x+=2)mul(32,GRF(88+x).f(),GRF(88+x).f(),GRF(24+x).f());
                for(int x=0;x<16;x++)mul(16,GRF(40+x).f(),GRF(40+x).f(),GRF(56+x*2).f());
                for(int x=0;x<16;x+=2)add(32,GRF(88+x).f(),GRF(88+x).f(),1.f);
                for(int x=0;x<16;x++)mov(16,GRF(32+x/2).bf((x%2)*16)(1),GRF(src+x).f());
                store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r19,r32);
                for(int x=0;x<16;x++)mul(16,GRF(40+x).f(),GRF(40+x).f(),GRF(88+x).f());
                for(int x=0;x<16;x++)mov(16,GRF(24+x/2).bf((x%2)*16)(1),GRF(40+x).f());
                store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r13,r24);
            }
        }
    }
    // DPAS is done. The old FP32 accumulator rows become the destinations
    // for their own rounded SiLU loads and for the rounded second projection.
    void paired_pipeline(){
        auto m=m0(),n=n0();
        if(rgC<64)throw std::runtime_error("paired pipeline scratch");
        int count=R/8*(S/32);
        constexpr int lag=1;
        auto issue=[&](int tile){
            int i=tile%(R/8),j=tile/(R/8);
            int g=cc(i,j).getBase(),u=cc(i,j+S/32).getBase();
            for(auto q:{r13,r17}){
                add(1,q.ud(5),n,j*16);
                add(1,q.ud(6),m,i*8);
            }
            for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf((x%2)*16)(1),GRF(g+x).f());
            for(int x=0;x<8;x++){
                auto idx=GRF(32+2*x).ud(0)(2);
                mov(16,idx,GRF(24+x/2).uw((x%2)*16)(1));
                shl(16,idx,idx,2);
                add(16,GRF(48+2*x).uq(),r19.uq(0),idx);
                load(16,GRF(g+x),D32|L1C_L3C,A64,GRF(48+2*x));
            }
            store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r24);
            for(int x=0;x<8;x++)mov(16,GRF(28+x/2).bf((x%2)*16)(1),GRF(u+x).f());
            store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r17,r28);
            for(int x=0;x<8;x++)mov(16,GRF(u+x).f(),GRF(28+x/2).bf((x%2)*16)(1));
        };
        auto retire=[&](int tile){
            int i=tile%(R/8),j=tile/(R/8);
            int g=cc(i,j).getBase(),u=cc(i,j+S/32).getBase();
            add(1,r18.ud(5),n,j*16);
            add(1,r18.ud(6),m,i*8);
            for(int x=0;x<8;x+=2)mul(32,GRF(u+x).f(),GRF(g+x).f(),GRF(u+x).f());
            for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf((x%2)*16)(1),GRF(u+x).f());
            store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r18,r24);
        };
        for(int i=0;i<count+lag;i++){
            if(i<count)issue(i);
            if(i>=lag)retire(i-lag);
        }
    }
    void paired_fwd(){
        if(cache&0x10000000){paired_pipeline();return;}
        auto m=m0(),n=n0();
        if(rgC<80)throw std::runtime_error("paired output scratch");
        for (int j=0;j<S/32;j++){
            for (auto q:{r13,r17,r18})add(1,q.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                int g=cc(i,j).getBase(),u=cc(i,j+S/32).getBase();
                for(auto q:{r13,r17,r18})add(1,q.ud(6),m,i*8);
                for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf((x%2)*16)(1),GRF(g+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r24);
                for(int x=0;x<8;x++){
                    // One zero-extended dword per 64-bit address lane.
                    mov(16,GRF(32+2*x).ud(0)(2),GRF(24+x/2).uw((x%2)*16)(1));
                    shl(16,GRF(32+2*x).ud(0)(2),GRF(32+2*x).ud(0)(2),2);
                    add(16,GRF(48+2*x).uq(),r19.uq(0),GRF(32+2*x).ud(0)(2));
                    load(16,GRF(64+x),D32|L1C_L3C,A64,GRF(48+2*x));
                }
                for(int x=0;x<8;x++)mov(16,GRF(28+x/2).bf((x%2)*16)(1),GRF(u+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r17,r28);
                for(int x=0;x<8;x++)mov(16,GRF(72+x).f(),GRF(28+x/2).bf((x%2)*16)(1));
                for(int x=0;x<8;x+=2)mul(32,GRF(72+x).f(),GRF(64+x).f(),GRF(72+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf((x%2)*16)(1),GRF(72+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r18,r24);
            }
        }
    }
    void swiglu_fwd(){
        auto m=m0(),n=n0();
        if(rgC<64)throw std::runtime_error("scratch budget");
        for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            add(1,r17.ud(5),n,j*16);
            for(int i=0;i<R/16;i++){
                int a=cc(i,j).getBase(),b=cc(i+R/16,j).getBase();
                add(1,r13.ud(6),m,i*8);
                add(1,r17.ud(6),m,i*8);
                for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf(x%2*16)(1),GRF(a+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r24);
                for(int x=0;x<8;x++)mov(16,GRF(32+x).f(),GRF(24+x/2).bf(x%2*16)(1));
                for(int x=0;x<8;x+=2)mul(32,GRF(40+x).f(),GRF(32+x).f(),-1.4426950408889634f);
                for(int x=0;x<8;x++)exp(16,GRF(40+x).f(),GRF(40+x).f());
                add(1,r13.ud(6),m,M/2+i*8);
                for(int x=0;x<8;x++)mov(16,GRF(28+x/2).bf(x%2*16)(1),GRF(b+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r28);
                for(int x=0;x<8;x+=2)add(32,GRF(40+x).f(),GRF(40+x).f(),1.0f);
                for(int x=0;x<8;x++)inv(16,GRF(40+x).f(),GRF(40+x).f());
                for(int x=0;x<8;x+=2)mul(32,GRF(48+x).f(),GRF(32+x).f(),GRF(40+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(56+x).f(),GRF(28+x/2).bf(x%2*16)(1));
                for(int x=0;x<8;x++)mov(16,GRF(48+x).bf(0)(1),GRF(48+x).f());
                for(int x=0;x<8;x++)mul(16,GRF(56+x).f(),GRF(48+x).bf(0)(1),GRF(56+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf(x%2*16)(1),GRF(56+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r17,r24);
            }
        }
    }
    void swiglu_grad(){
        auto m=m0(),n=n0();
        if(rgC<72)throw std::runtime_error("scratch budget");
        mov(16,r19.f(),1.0f);
        for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            add(1,r17.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                int src=cc(i,j).getBase();
                add(1,r17.ud(6),m,i*8);
                load(1,r24,block_2d(D16,16,8)|L1C_L3C,A64,r17);
                add(1,r17.ud(6),m,M+i*8);
                load(1,r28,block_2d(D16,16,8)|L1C_L3C,A64,r17);
                for(int x=0;x<8;x++)mov(16,GRF(src+x).bf(0)(1),GRF(src+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(src+x).f(),GRF(src+x).bf(0)(1));
                for(int x=0;x<8;x++)mov(16,GRF(32+x).f(),GRF(24+x/2).bf(x%2*16)(1));
                for(int x=0;x<8;x+=2)mul(32,GRF(40+x).f(),GRF(32+x).f(),-1.4426950408889634f);
                for(int x=0;x<8;x++)exp(16,GRF(40+x).f(),GRF(40+x).f());
                for(int x=0;x<8;x++)mul(16,GRF(64+x).f(),GRF(28+x/2).bf(x%2*16)(1),GRF(src+x).f());
                for(int x=0;x<8;x+=2)add(32,GRF(40+x).f(),GRF(40+x).f(),1.0f);
                for(int x=0;x<8;x++)inv(16,GRF(40+x).f(),GRF(40+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(64+x).bf(0)(1),GRF(64+x).f());
                for(int x=0;x<8;x+=2)mul(32,GRF(48+x).f(),GRF(32+x).f(),GRF(40+x).f());
                for(int x=0;x<8;x+=2)add(32,GRF(56+x).f(),-GRF(40+x).f(),1.0f);
                for(int x=0;x<8;x++)mul(16,GRF(64+x).f(),GRF(64+x).bf(0)(1),GRF(40+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(48+x).bf(0)(1),GRF(48+x).f());
                for(int x=0;x<8;x++)mad(16,GRF(56+x).f(),r19.f(),GRF(56+x).f(),GRF(32+x).f());
                for(int x=0;x<8;x++)mul(16,GRF(src+x).f(),GRF(48+x).bf(0)(1),GRF(src+x).f());
                for(int x=0;x<8;x+=2)mul(32,GRF(56+x).f(),GRF(56+x).f(),GRF(64+x).f());
                add(1,r13.ud(6),m,M+i*8);
                for(int x=0;x<8;x++)mov(16,GRF(28+x/2).bf(x%2*16)(1),GRF(src+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r28);
                add(1,r13.ud(6),m,i*8);
                for(int x=0;x<8;x++)mov(16,GRF(24+x/2).bf(x%2*16)(1),GRF(56+x).f());
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,r24);
            }
        }
    }
    // Main dX and the side projection are rounded independently before addition.
    void side_path(){
        auto m=r7.ud(1),n=r7.ud(2);
        const int tiles=R*S/16;
        int width=K==4608?24:320;
        head(r8,"side",M,width,16,R);
        mov(1,r8.ud(6),m);
        for(int j=0;j<S/16;j+=cluster){
            head(GRF(9+j),"weight",width,N,16,16);
            add(1,GRF(9+j).ud(5),n,j*16);
            if(cluster==2 && j+1<S/16)mov(1,GRF(9+j).ud(7),0x10f0fu);
        }
        // Pack 96 GRFs from the long dot before reusing the accumulators.
        for(int i=0;i<tiles;i++)mov(16,GRF(104+i/2).bf((i%2)*16)(1),GRF(rgC+i).f());
        rgC=152;
        for(int i=0;i<tiles;i+=2)mov(32,GRF(rgC+i).ud(),0u);
        const int nk=(width+15)/16;
        load_next(0);
        for(int p=0;p<nk;p++){
            if(p+1<nk)load_next(1-(p%2));
            calc(p%2);
        }
        for(int i=0;i<tiles;i++)mov(16,GRF(rgC+i).bf(0)(1),GRF(rgC+i).f());
        for(int i=0;i<tiles;i++)
            add(16,GRF(rgC+i).f(),GRF(rgC+i).bf(0)(1),GRF(104+i/2).bf((i%2)*16)(1));
    }
    // At most two distinct split-K points can intersect a 16..64-column
    // SIMD tile when the probed regions are at least 64 columns wide.
    void stream_headers(){
        head(r20,"cuts",M/R,(N/S)*16,8,1);
        shl(1,r20.ud(5),r7.ud(10),3);
        shr(1,r20.ud(6),m0(),shift(R));
        load(1,r18,block_2d(D32,8,1)|L1C_L3C,A64,r20);
        head(r19,"plane",M,2*N,16,8);
    }

    void save_partial(Subregister mask){
        auto m=m0(),n=n0();
        for(int j=0;j<S/16;j++){
            Label skip;
            and_(1|eq|f0[0],r7.ud(11),mask,uint32_t(1<<j));
            jmpi(1|f0[0],skip);
            add(1,r19.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                add(1,r19.ud(6),m,i*8);
                store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r19,cc(i,j));
            }
            for(int i=0;i<R;i+=2)mov(32,GRF(cc(0,j).getBase()+i).ud(),0u);
            mark(skip);
        }
    }

    // Both streams advance by 32 elements per pair of DPAS slices.
    // Phase 1 sends A first, phase 2 sends B first. Phase 3 splits the
    // B prefetch into two 2D messages interleaved with DPAS.
    void stream_prefetch(int p){
        const int phase=(cache>>28)&3;
        if(phase==0){
            if(p%2==0)prefetch();
            return;
        }
        auto policy=(cache&256)?L1UC_L3C:L1C_L3C;
        const bool odd=bool(p&1);
        if(odd==(phase==2)){
            load(1,null,block_2d(D16,32,R/wn)|policy,A64,r14);
            add(1,r14.ud(5),r14.ud(5),32);
        }
        if(nt){
            if(odd!=(phase==2)){
                load(1,null,block_2d(D16,32,S/wm)|policy,A64,r15);
                add(1,r15.ud(5),r15.ud(5),32);
            }
            return;
        }
        for(int j=0;j<S;j+=32){
            if(odd!=(phase==3 ? j==0 : phase==1))continue;
            GRF hdr(15+j/32);
            load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,hdr);
            add(1,hdr.ud(6),hdr.ud(6),32);
        }
    }

    void stream_loop(int ahead){
        Label again,drain;
        // Four DPAS slices per issue loop. With the paced flag the otherwise
        // fixed unroll field selects the number of loops between barriers.
        const int pace=(cache&65536)?1<<(unroll-2):0;
        if(pace)mov(1,r7.ud(12),pace);
        mov(1,r7.d(3),r18.d(0));
        mark(again);
        for(int p=0;p<4;p++){
            if(ahead)stream_prefetch(p);
            load_next((p+stages-1)%stages);
            calc(p%stages);
        }
        if(pace){
            // Equal total number of 64-wide iterations for all subgroups.
            // The counter advances across both per-column cut markers.
            Label skip;
            add(1|nz|f0[0],r7.d(12),r7.d(12),-1);
            jmpi(1|f0[0],skip);
            barrier(r23);
            mov(1,r7.ud(12),pace);
            mark(skip);
        }
        add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
        jmpi(1|f0[0],again);
        cmp(1|eq|f0[0],r18.ud(1),uint32_t(0));
        jmpi(1|f0[0],drain);
        save_partial(r18.ud(1));
        mov(1,r7.d(3),r18.d(2));
        mov(8,r22.ud(),r18.ud());
        for(int i=0;i<4;i++)mov(1,r18.ud(i),r22.ud(i+2));
        cmp(1|nz|f0[0],r7.d(3),0);
        jmpi(1|f0[0],again);
        mark(drain);
        for(int p=0;p<4;p++){
            if(p+stages-1<4)load_next((p+stages-1)%stages);
            calc(p%stages);
        }
        // A probe boundary may also coincide with the end of a stripe.
        Label done;
        cmp(1|eq|f0[0],r18.ud(6),uint32_t(0));
        jmpi(1|f0[0],done);
        save_partial(r18.ud(6));
        mark(done);
    }

    void emit(){
        if(update && (R!=32 || S!=32 || grfs!=256 || (cache&~(0x30000000|1023)) || (cache&8) ||
            K<128 || M%64 || N%64 || K!=std::min(M,N) ||
            stages<2 || stages>3 || std::max(M,N)>=32768))
            throw std::runtime_error("invalid matrix step");
        const bool dgate=cache&67108864;
        if(dgate && (batched || panel || (cache&~(67108864|1023)) || (cache&8) ||
          R!=32 || S!=32 || stages!=3 || grfs!=256 || K%32 || K<320 || M%64 || N%64))
            throw std::runtime_error("paired gradient");
        paired=cache&33554432;
        // An extended placement combines a DPAS issue policy and GRF layout.
        const int way=placement>>5;
        if(way){
            if(way<3 || way>6 || (cache&~(0x30000000|1023)) || panel ||
               grfs!=256 || R!=32 || (S!=32 && S!=48 && S!=64) ||
               stages<2 || K<512 || K%32)
                throw std::runtime_error("bad DPAS packet schedule");
            placement&=31;
        }
        if(placement){
            bool dense=(cache&~(0x30000000|1023))==0;
            if(placement<0||placement>31||(!paired&&!dense)||panel||grfs!=256||
               R!=32||S<32||stages<2||K%32||S>64)
                throw std::runtime_error("unsupported operand placement");
        }
        if(paired && (batched || panel || !(cache&8) || (cache&~(33554432|0x10000000|1023)) ||
            (S!=32 && S!=64) || wm<2 || wn<2 || (S/2)%wm || N%(S/2*wn) ||
            grfs!=256 || K%32 || stages<2 || M%32 || N%32 || K<320))
            throw std::runtime_error("paired projections");
        const bool streamK=cache&2097152;
        const int window=streamK?panel:0;
        if(streamK && (window%64 || window<256 || K%window))throw std::runtime_error("bad stripe span");
        if(streamK)panel=0;
        const bool plainPair=(cache&0x30000000) && !(cache&~(0x30000000|1023)) && !panel
            && (cache&240) && (stages*unroll)%2==0 && wm>=2 && wn>=2 && K%32==0;
        if(!paired && !plainPair && (cache>>28) && ((!streamK && !(cache&134217728)) || (cache>>28)>3))throw std::runtime_error("bad prefetch phase");
        const bool paced=streamK && (cache&65536);
        if(streamK && ((cache&~(0x30000000|2097152|65536|1023)) || (cache&8) || batched ||
            stages!=2 || S%16 || K%64 || K<1024 || M%64 || N%64 ||
            (!paced && (R!=32 || unroll!=2 || grfs!=256)) ||
            (paced && ((R!=16 && R!=32) || unroll<3 || unroll>12 || wm<2 || wn<2 || S<32))))
            throw std::runtime_error("incompatible segmented reduction");
        if(batched && (panel || (!plainPair && (cache&~1023)) || std::max({M,K,N})>=32768))throw std::runtime_error("bad batched GEMM");
        if(panel && (panel<1 || panel>65535 || N%panel || (cache&~1023)))throw std::runtime_error("bad N panel");
        const bool residual=cache&1048576;
        const int sideTime=(cache>>22)&3;
        const bool pairs=cache&16777216;
        const bool twin=cache&134217728;
        if(twin && (!residual || sideTime || (cache&~(134217728|16777216|1048576|0x30000000|1023))
            || R!=32 || grfs!=256 || (S!=32 && S!=48) || !((cache>>4)&15)))
            throw std::runtime_error("twin geometry");
        if((sideTime||pairs) && !residual)throw std::runtime_error("residual schedule");
        if(residual && (batched || panel || (cache&8) || (cache&0xffc00) || stages<2))
            throw std::runtime_error("bad residual GEMM");
        bool side=cache&262144;
        swif=cache&524288;
        if(swif && (M!=7296||N!=1024||K!=1536||!(cache&8)||(cache&0x7fc00)||R/2<wn))throw std::runtime_error("SwiGLU forward geometry");
        if(side && ((K!=4608&&K!=3584)||M!=1024||N!=1536||
            R!=32||S!=48||grfs!=256||stages!=3||(cache&8)||(cache&0x3fc00)))
            throw std::runtime_error("unsupported side projection");
        const bool grad=cache&32768,swib=cache&16384;
        if((cache&131072)&&(!grad||S!=64))throw std::runtime_error("geometry");
        parts=(cache>>10)&15;
        if((grad||swib) && (parts||grad==swib))throw std::runtime_error("invalid epilogue");
        if(grad && (K!=1024||N!=1536||(M!=7296&&M!=3648)||S<32||(cache&8)))
            throw std::runtime_error("weight gradient shape");
        if(swib && (K!=1536||N!=1024||M!=3648||!(cache&8)))throw std::runtime_error("SwiGLU shape");
        if (wm<=0 || wn<=0 || wm>32 || wn>32 || unroll>16 || S<=0 || M>1048576 || K>1048576 || N>1048576)
            throw std::runtime_error("invalid geometry");
        if(!(R==16||R==32||(swif&&R==48)||(grad&&(cache&131072)&&R==24))||S%16||S<16||S>64||M<=0||K<=0||N<=0||
           M%(R*wm)||K%16||wm*wn>32||stages<1||stages>5||unroll<1||
           (grfs!=256&&grfs!=128))throw std::runtime_error("bad tile");
        // Only standard dense surfaces can use a partial final N workgroup.
        // Whole extra subgroups are clipped by the logical 2D load/store bounds.
        if(!parts && !paired && N%(S*wn) && (batched || panel || (!plainPair && (cache&~1023)) || N%64 || S!=64 || R!=32))
            throw std::runtime_error("unsupported column fringe");
        nt=bool(cache&8);cluster=(!nt && (cache&2))?2:1;order=(cache&4)?1:0;
        inc=(R+S)/2+(placement&3);
        rgC=24+stages*inc+((placement>>2)&3);
        if(rgC+R*S/16>grfs-4) throw std::runtime_error("GRF budget exceeded");
        if(parts){
        if(parts<2 || M>=65536 || N%4 || K%(32*parts) || K/(parts*32)>=65536 ||
           K/parts<320 || int64_t(parts)*M*N>=int64_t(1)<<31)
            throw std::runtime_error("invalid partial reduction");
        externalName(nt?"arc_hc":"arc_dlow");
        }else externalName(update?"arc_matrix_step":twin?"arc_twin":dgate?"arc_product_grad":paired?"arc_paired":streamK?"arc_stream_k":residual?"arc_plus":swif?"arc_fff":side?"arc_branch_mm":cache&131072?"arc_dwstrip":swib?"arc_ffb":grad?"arc_dwpart":nt?"arc_nt":"arc_nn");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(grfs);
        if(wm*wn>1) requireLocalID(1);
        requireWorkgroup(16*wm*wn);
        if(paced)requireBarrier();
        for (auto name:{"a","b","c"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(update)newArgument("coef",ExternalArgumentType::GlobalPtr);
        if(dgate)for(auto name:{"gate","up","du","lut"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(paired)for(auto name:{"u","up","y","lut"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(streamK){
            newArgument("cuts",ExternalArgumentType::GlobalPtr);
            newArgument("plane",ExternalArgumentType::GlobalPtr);
        }
        if(twin)for(auto name:{"a1","b1"})newArgument(name,ExternalArgumentType::GlobalPtr);
        else if(residual)newArgument("residual",ExternalArgumentType::GlobalPtr);
        if(side)newArgument("side",ExternalArgumentType::GlobalPtr);
        if(side)newArgument("weight",ExternalArgumentType::GlobalPtr);
        if(swif)newArgument("h",ExternalArgumentType::GlobalPtr);
        if(grad||swib)newArgument(grad?"sums":"z",ExternalArgumentType::GlobalPtr);
        if(cache&131072)newArgument("tags",ExternalArgumentType::GlobalPtr);
        for (auto name:{"scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        if(update)load_state();
        // Keep the reference Xe floating-point environment on plain and split
        // DPAS products too. Tiny FP32 partials can affect normal BF16 results.
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        head(r8,"a",M,K,16,swif?R/2:R);
        if(paired){
            head(r17,"up",M,N,16,8);
            head(r18,"y",M,N,16,8);
            mov(1,r19.uq(0),getArgument("lut"));
        }
        if(dgate){
            head(r17,"gate",M,N,16,32);
            head(r18,"up",M,N,16,32);
            head(r19,"du",M,N,16,16);
            mov(1,r20.uq(0),getArgument("lut"));
        }
        if(swif)head(r17,"h",M/2,N,16,8);
        if(swib)head(r17,"z",M*2,N,16,8);
        if(grad)head((cache&131072)?r18:r17,"sums",M,N/4,S/8,8);
        if(nt)head(r9,"b",N,K,8,16);else head(r9,"b",K,N,16,16);
        if(parts||window)head(r13,"c",M*(window?1:parts),2*N,16,8);
        else head(r13,"c",swib?M*2:M,N,16,dgate?16:8);
        auto m=r7.ud(1),n=r7.ud(2);
        mov(1,m,r0.ud(reverse?1:6));
        mov(1,n,r0.ud(reverse?6:1));
        if(wm*wn>1){
            shr(1,r7.ud(0),getLocalID(0).uw(0),4);
            shl(1,m,m,shift(wm));shl(1,n,n,shift(wn));
            shr(1,r7.ud(4),r7.ud(0),shift(wn));
            and_(1,r7.ud(5),r7.ud(0),wn-1);
            add(1,m,m,r7.ud(4));add(1,n,n,r7.ud(5));
        }
        if(swif)mul(1,m,m,uint16_t(R/2));else if(R==24)mul(1,m,m,uint16_t(24));else shl(1,m,m,shift(R));
        if(streamK)mov(1,r7.ud(10),n);
        mul(1,n,n,uint16_t(paired?S/2:S));
        if(streamK)stream_headers();
        if(window){
            mov(1,r8.ud(2),2*window-1);
            mov(1,r9.ud(3),window-1);
        }
        // Group adjacent N tiles into a working set before advancing the panel.
        // z indexes disjoint output columns. No split of the reduction dimension.
        if(panel){
            if(panel%(S*wn))throw std::runtime_error("unaligned N panel");
            mul(1,r7.ud(8),r0.ud(7),uint16_t(panel));
            add(1,n,n,r7.ud(8));
        }
        if(parts){
            mul(1,r7.ud(8),r0.ud(7),uint16_t(K/(32*parts)));
            shl(1,r7.ud(8),r7.ud(8),5);
            mov(1,r8.ud(5),r7.ud(8));
            if(nt)shr(1,r9.ud(5),r7.ud(8),1);
            else mov(1,r9.ud(6),r7.ud(8));
        }
        mov(1,r8.ud(6),m);
        if(swif){mov(16,r18.ud(),r8.ud());add(1,r18.ud(6),m,M/2);}
        mov(1,r9.ud(nt?6:5),n);
        for(int j=1;j<S/16;j++){
            mov(16,GRF(9+j).ud(),r9.ud());
            if(paired && j>=S/32)mov(1,GRF(9+j).uq(0),getArgument("u"));
            add(1,GRF(9+j).ud(nt?6:5),n,(paired?(j%(S/32)):j)*16);
        }
        for(int j=0;j<S/16;j+=cluster)if(cluster==2 && j+1<S/16)mov(1,GRF(9+j).ud(7),0x10f0fu);
        int ahead=(cache>>4)&15;
        if(ahead){
            if(wm<2 || wn<2 || (unroll*stages)%2 || S%wm || R%wn || K%32)throw std::runtime_error("invalid prefetch tile");
            setup_pf();
            if(window){
                mov(1,r14.ud(2),2*window-1);
                for(int j=0;j<S;j+=32)mov(1,GRF(15+j/32).ud(3),window-1);
            }
            if(parts){
            mov(1,r14.ud(5),r7.ud(8));
                if(nt)mov(1,r15.ud(5),r7.ud(8));
                else for(int j=0;j<S;j+=32)add(1,GRF(15+j/32).ud(6),GRF(15+j/32).ud(6),r7.ud(8));
        }
            for(int p=0;p<ahead;p++)prefetch();
        }
        // A side plane above the accumulator bank can overlap its reads
        // with XMX instructions. The legacy path reuses dead operand slots.
        int sideBase=(sideTime||twin)?rgC+R*S/16:24;
        if((sideTime||twin) && sideBase+R*S/32>grfs-4)throw std::runtime_error("side GRFs");
        auto readSide=[&](){
            head(r17,"residual",M,N,16,R);
            mov(1,r17.ud(6),m);
            for(int j=0;j<S/16;j++){
                add(1,r17.ud(5),n,j*16);
                load(1,GRF(sideBase+j*R/2),block_2d(D16,16,R)|L1UC_L3C,A64,r17);
            }
        };
        if(sideTime==2)readSide();
        // For a fork, the same subgroup computes both independent dots. The
        // second dot must start at +0. Rounding the first sum to BF16 here
        // reproduces the original intermediate store, without a memory trip.
        for(int branch=0;branch<(twin?2:1);branch++){
        if(branch){
            mov(1,r8.uq(0),getArgument("a1"));
            mov(1,r8.ud(5),0u);
            for(int j=0;j<S/16;j+=cluster){
                mov(1,GRF(9+j).uq(0),getArgument("b1"));
                mov(1,GRF(9+j).ud(6),0u);
            }
        }
        for(int p=0;p<stages-1;p++)load_next(p);
        if(way)packetStart(way);
        // A complete reduction starts at +0 without materializing a zero plane.
        if(window && !(paced && window==K)){
            for(int j=0;j<S/16;j++){
                add(1,r13.ud(5),n,j*16);
                for(int i=0;i<R/8;i++){
                    add(1,r13.ud(6),m,i*8);
                    load(1,cc(i,j),block_2d(D32,16,8)|L1C_L3C,A64,r13);
                }
            }
        }else for(int r=0;r<R*S/16;r+=2)mov(32,GRF(rgC+r).ud(),0u);
        if(streamK){
            stream_loop(ahead);
        }else {
        int total=K/std::max(parts,1)/16,period=stages*unroll;
        int loops=(total-std::max(stages-1+int(way>=4),2*ahead))/period;
        if(loops<=0)throw std::runtime_error("K too short");
        if(sideTime==3 && (loops!=1 || period<3))
            throw std::runtime_error("early residual needs one complete pipeline period");
        mov(1,r7.d(3),loops);
        Label l;
        mark(l);
        for(int p=0;p<period;p++){
            if((twin && (cache>>28)) || plainPair)stream_prefetch(p);
            else if(ahead&&p%2==0)prefetch();
            if(way)packetStep(p,stages+1,way);
            else{
                load_next((p+stages-1)%stages);
                calc(p%stages);
            }
            // Open the first two DPAS issue groups before reading the
            // independent residual. The slab is read only once.
            if(sideTime==3 && p==1)readSide();
        }
        add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
        jmpi(1|f0[0],l);
        if(sideTime==1)readSide();
        if(twin && branch==0){
            // The first prefetch stream is drained. Prefetch branch two
            // during the remaining DPAS work on branch one.
            mov(1,r14.uq(0),getArgument("a1"));
            mov(1,r14.ud(5),0u);
            for(int j=0;j<S;j+=32){
                mov(1,GRF(15+j/32).uq(0),getArgument("b1"));
                mov(1,GRF(15+j/32).ud(6),r6.ud(1));
            }
            for(int p=0;p<ahead;p++)prefetch();
        }
        if(dgate){
            int start=rgC+R*S/16;
            if(start+R*S/16>grfs-4)throw std::runtime_error("paired gradient register budget");
            for(auto q:{r17,r18})mov(1,q.ud(6),m);
            for(int j=0;j<S/16;j++){
                add(1,r17.ud(5),n,j*16);
                load(1,GRF(start+j*R/2),block_2d(D16,16,32)|L1UC_L3C,A64,r17);
                add(1,r18.ud(5),n,j*16);
                load(1,GRF(start+R*S/32+j*R/2),block_2d(D16,16,32)|L1UC_L3C,A64,r18);
            }
        }
        if(early_master)read_master();
        int tail=total-loops*period;
        for(int p=0;p<tail;p++){
            if(way){packetStep(p,tail-p,way);continue;}
            if(p+stages-1<tail) load_next((p+stages-1)%stages);
            calc(p%stages);
        }
        }
        if(twin && !branch)
            for(int x=0;x<R*S/16;x++)
                mov(16,GRF(sideBase+x/2).bf((x%2)*16)(1),GRF(rgC+x).f());
        }
        if(parts){
            mul(1,r7.ud(9),r0.ud(7),uint16_t(M));
            add(1,m,m,r7.ud(9));
        }
        if(residual&&!sideTime&&!twin){
            if(24+R*S/32>rgC)throw std::runtime_error("overlapping residual plane");
            readSide();
        }
        if(side)side_path();
        if(update)apply_product();else if(dgate)product_grad();else if(paired)paired_fwd();else if(swif)swiglu_fwd();else if(swib)swiglu_grad();else if(grad)partial(false);else for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                add(1,r13.ud(6),m,i*8);
                int src=cc(i,j).getBase();
                if(residual){
                    int base=sideBase+j*R/2+i*4;
                    if(pairs){
                        // Preserve both BF16 roundings. SIMD32 adds two
                        // adjacent rows together, using four scratch registers.
                        for(int x=0;x<8;x++)
                            mov(16,GRF(20+x/2).bf((x%2)*16)(1),GRF(src+x).f());
                        for(int x=0;x<4;x++)
                            add(32,GRF(src+2*x).f(),GRF(20+x).bf(0)(1),GRF(base+x).bf(0)(1));
                        for(int x=0;x<8;x++)
                            mov(16,GRF(base+x/2).bf((x%2)*16)(1),GRF(src+x).f());
                    }else{
                    // Each dot rounds to BF16 before the BF16 adjoints meet.
                    for(int x=0;x<8;x++)mov(16,GRF(src+x).bf(0)(1),GRF(src+x).f());
                    for(int x=0;x<8;x++)
                        add(16,GRF(src+x).f(),GRF(src+x).bf(0)(1),GRF(base+x/2).bf((x%2)*16)(1));
                    for(int x=0;x<8;x++)
                        mov(16,GRF(base+x/2).bf((x%2)*16)(1),GRF(src+x).f());
                    }
                    store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(base));
                }else if(parts||window)store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r13,GRF(src));
                else {
                    for(int x=0;x<8;x++)mov(16,GRF(src+x).bf(0)(2),GRF(src+x).f());
                    int dest=24+4*(i%4);
                    for(int x=0;x<4;x++)mov(32,GRF(dest+x).uw(),GRF(src+2*x).uw(0)(2));
                    store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(dest));
                }
            }
        }
        epilogue();
    }
    AxelGemm(int *v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        M=v[0];K=v[1];N=v[2];R=v[3];S=v[4];wm=v[5];wn=v[6];unroll=v[7];stages=v[8];reverse=v[9];grfs=v[10];cache=v[11];panel=v[12];batched=v[13]!=0;early_master=v[13]==3;update=v[13]==2 || early_master;placement=v[14];
        emit();
    }
};

std::vector<uint8_t> generate_forge(int *config) {
    return AxelGemm(config).getBinary();
}
