// Native Xe2 BF16 x BF16 -> FP32 accumulate -> BF16. No GEMM library call.
// Physical layouts are A[K,M], B[K,N], C[M,N]. Compute A.T @ B.
// For M=196 the A pitch is 208 BF16 elements. The surface width limits
// transposed reads and the output height clips stores to the logical shape.
#include <fstream>
#include <string>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <cmath>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
using std::string;
struct AxelTranspose final:ELFCodeGenerator<HW::Xe2> {
    int planes=0;
    bool grouped=false;
    int M,K,N,R,S,wm,wn,unroll,stages,reverse,grfs,cache;
    int scratch,T,rgC,inc,cluster,order;
    bool nt;
    static int shift(int val) {
        int b=0;while((1<<b)<val)b++;
        if(val!=(1<<b))throw std::runtime_error("power of two required");
        return b;
    }
    // Bit 11 rotates the transpose destination through an extra A slot.
    // The packed B operands retain their original pipeline depth.
    GRF aa(int p){
        if(cache&2048)return GRF(20+(p+1)%(stages+1)*R/2);
        return GRF(20+p%stages*inc);
    }
    GRF bb(int p,int col){
        if(cache&2048)return GRF(20+(stages+1)*R/2+p%stages*S/2+8*col);
        return GRF(20+p%stages*inc+R/2+8*col);
    }
    GRF cc(int i,int j){return GRF(rgC+i*8+j*R);}
    void head(GRF q,const char* key,int rows,int cols,int width,int height) {
        mov(16,q.ud(),0u);
        if(grouped) {
            // The same surface dimensions apply to loads and prefetches.
            int index=key[0]-'a';
            mov(1,q.uq(0),r117.uq(index));
            mov(1,q.ud(2),r117.ud(index==0?6:7));
            if(index==2)mov(1,q.ud(3),r117.ud(8));
            else mov(1,q.ud(3),K-1);
            mov(1,q.ud(4),r117.ud(index==0?6:7));
        } else {
            mov(1,q.uq(0),getArgument(key));
            mov(1,q.ud(2),2*cols-1);
            mov(1,q.ud(3),rows-1);
            mov(1,q.ud(4),2*cols-1);
        }
        mov(1,q.ud(7),width-1+((height-1)<<8));
    }
    void load_next(int p){
        auto hint=cache&1?L1UC_L3C:L1C_L3C;
        auto aa_step=[&](){
            add(1,r8.ud(6),r8.ud(6),16);
            if(R>16)add(1,r17.ud(6),r17.ud(6),16);
        };
        load(1,aa(p),block_2d(D32,8,16)|transpose|hint,A64,r8);
        // R=24 uses 8+4 transposed dwords. Keep the next B register intact.
        if(R>16)load(1,GRF(aa(p).getBase()+8),block_2d(D32,R/2-8,16)|transpose|hint,A64,r17);
        if(order==0)aa_step();
        for(int j=0;j<S/16;j+=cluster){
            auto hdr=GRF(9+j);
            int count=std::min(cluster,S/16-j);
            if(nt) load(1,bb(p,j),block_2d(D32,8,16)|transpose|hint,A64,hdr);
            else load(1,bb(p,j),block_2d(D16,16,16,count)|vnni|hint,A64,hdr);
            if(order==0)add(1,hdr.ud(nt?5:6),hdr.ud(nt?5:6),nt?8:16);
        }
        if(order==1){
            aa_step();
            for(int j=0;j<S/16;j+=cluster) add(1,GRF(9+j).ud(nt?5:6),GRF(9+j).ud(nt?5:6),nt?8:16);
        }
    }
    void calc(int p){
        // The dword transpose packs two adjacent M elements of K together.
        // SIMD32 deinterleaves pairs. Remap 0,2,1,3 into canonical order at store.
        bool pair=cache&1024;
        int T=(cache&2048)?20+p%(stages+1)*R/2:this->T;
        for(int i=0;i<R/2;i+=pair?2:1){
            int src=aa(p).getBase()+i;
            int slot=i<scratch?T+i:aa(p).getBase()+i-scratch;
            mov(pair?32:16,GRF(slot).uw(0)(1),GRF(src).uw(0)(2));
            mov(pair?32:16,GRF(slot+(pair?1:0)).uw(pair?0:16)(1),GRF(src).uw(1)(2));
        }
        for(int j=0;j<S/16;j++)
          for(int i=0;i<R/8;i++){
            auto d=cc(i,j);
            InstructionModifier mod=16;
            if((cache&512)&&i+1<R/8)mod|=Atomic;
            dpas(mod,8,8,d.f(),d.f(),bb(p,j).bf(),GRF((i*4<scratch)?T+4*i:aa(p).getBase()+i*4-scratch).bf());
            if((cache&0x10800000)==0x10800000 && j==0 && i+1==R/8)weave(p);
          }
    }
    int prefetch_rows(){
        // Cover a 32-row panel even when the column group does not
        // divide it. Redundant prefetches never change a DPAS operand.
        return (cache&0x400000) && 32%wn ? 8 : 32/wn;
    }
    void setup_pf(){
        int hA=prefetch_rows();
        head(r14,"a",K,M,(cache&0x01000000)?R/2:R,hA);
        if(M==196)mov(1,r14.ud(4),415);
        if((cache&0x400000) && 32%wn){
            and_(1,r6.ud(0),r7.ud(5),uint32_t(3));
            shl(1,r6.ud(0),r6.ud(0),3);
        }else mul(1,r6.ud(0),r7.ud(5),uint16_t(hA));
        mov(1,r14.ud(6),r6.ud(0));
        mov(1,r14.ud(5),m0());
        if(nt){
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
    #include "fetch_pair.hpp"
    void prefetch(){
        auto policy=(cache&256)?L1UC_L3C:L1C_L3C;
        if(cache&0x01000000){
            load(1,null,block_2d(D16,R/2,32/wn)|policy,A64,r19);
            add(1,r19.ud(6),r19.ud(6),32);
        }
        load(1,null,block_2d(D16,(cache&0x01000000)?R/2:R,prefetch_rows())|policy,A64,r14);
        if(nt)load(1,null,block_2d(D16,32,S/wm)|policy,A64,r15);
        else for(int j=0;j<S;j+=32)
            load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,GRF(15+j/32));
        add(1,r14.ud(6),r14.ud(6),32);
        add(1,r15.ud(nt?5:6),r15.ud(nt?5:6),32);
        if(!nt && S>32)add(1,r16.ud(6),r16.ud(6),32);
    }
    #include "norm_epilogue.hpp"
    // A workgroup owns 4*R rows and one quarter of the columns. A lane writes four
    // even or four odd partial sums. Each subgroup then reads four quarter
    // norm tiles. The final leaf order is [0,2,4,6,1,3,5,7].
    void local_norm(){
        for(int t=0;t<16;t++)
            mov(1,r56.ud(t),uint32_t((t/2)*(N/8)+(t%2)*16));
        mul(1,r6.ud(4),r7.ud(4),uint16_t(wn*32));
        add(1,r6.ud(4),r6.ud(4),r7.ud(5));
        shl(1,r6.ud(4),r6.ud(4),5);
        add(16,r56.ud(),r56.ud(),r6.ud(4));
        for(int i=0;i<4;i++){
            add(1,r13.ud(6),m0(),8*i);
            for(int j=0;j<4;j++){
                add(1,r13.ud(5),n0(),j*16);
                int src=cc(i,j).getBase(),dest=20+4*j;
                for(int x=0;x<8;x++){
                    int col=(x&4)+2*(x&1)+((x&2)>>1);
                    mov(16,GRF(dest+x/2).bf((x%2)*16)(1),GRF(src+col).f());
                }
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(dest));
                sqfour(dest,48+j);
            }
            store(16,D32|V4,SLM,r56,r48);
            if(i<3)add(16,r56.ud(),r56.ud(),uint32_t(N));
        }
        shl(1,r60.ud(0),r7.ud(0),10);
        for(int q=1;q<4;q++)add(1,GRF(60+q).ud(0),r60.ud(0),uint32_t(q*256));
        slmfence(r88);
        fencewait();
        barrier(r89);
        for(int q=0;q<4;q++)load(1,GRF(68+4*q),D32|V64T,SLM,GRF(60+q));
        mul(1,r6.ud(4),r0.ud(6),uint16_t(wm*wn));
        add(1,r6.ud(4),r6.ud(4),r7.ud(0));
        shl(1,r6.ud(4),r6.ud(4),8);
        for(int level=0;level<2;level++){
            and_(1|nz|f0[0],r6.ud(6),r0.ud(1),uint32_t(1<<level));
            add(1|f0[0],r6.ud(4),r6.ud(4),uint32_t((int64_t(M)*N/32)<<level));
        }
        add(1,r90.uq(0),getArgument("sums"),r6.ud(4));
        // Four workgroups select bits 3 and 5 of the 256 partials.
        // Partial-index strides 128 and 16 are now 32 and 8.
        for(int q=0;q<4;q++)
            add(32,GRF(92+2*q).f(),GRF(68+4*q).f(),GRF(70+4*q).f());
        for(int q=0;q<4;q++)for(int v=0;v<2;v++){
            auto gr=GRF(92+2*q+v);
            mov(8,r64.ud(),gr.ud(8)(1));
            add(8,r65.f(),gr.f(),r64.f());
            mov(8,GRF(100+q).ud(v*8)(1),r65.ud());
        }
        store(1,D32|V64T|L1WB_L3WB,A64,r90,r100);
    }
    void fused(){
        if(cache&65536)strip_headers();
        if(wm>4||wn!=8||S!=64||R!=32||N!=1536||!(cache&1024))
            throw std::runtime_error("Unsupported norm");
        shl(1,r14.ud(0),r7.ud(0),10);
        for(int i=0;i<4;i++){
            add(1,r13.ud(6),m0(),i*8);
            for(int j=0;j<4;j++){
                if(!(cache&65536))add(1,r13.ud(5),n0(),j*16);
                int src=cc(i,j).getBase(),dest=20+4*j;
                for(int x=0;x<8;x++){
                    int col=(x&4)+((x&1)<<1)+((x&2)>>1);
                    mov(16,GRF(dest+x/2).bf((x%2)*16)(1),GRF(src+col).f());
                }
                if(!(cache&65536))store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(dest));
                sqfour(dest,48+j);
            }
            if(cache&65536)strip_store(i);
            for(int q=0;q<2;q++)for(int j=0;j<4;j++)
                mov(8,GRF(52+q*2+j/2).ud(j%2*8)(1),GRF(48+j).ud(q*8)(1));
            store(1,D32|V64T,SLM,r14,r52);
            if(i!=3)add(1,r14.ud(0),r14.ud(0),256);
        }
        shl(1,r60.ud(0),r7.ud(4),13);
        shl(1,r60.ud(1),r7.ud(5),7);
        add(1,r60.ud(0),r60.ud(0),r60.ud(1));
        for(int q=1;q<8;q++)add(1,GRF(60+q).ud(0),r60.ud(0),q*1024);
        slmfence(r88);
        fencewait();
        barrier(r89);
        for(int q=0;q<8;q++)load(1,GRF(70+q*2),D32|V32T,SLM,GRF(60+q));
        shl(1,r6.ud(1),r7.ud(5),2);
        add(1,r6.ud(2),m0(),r6.ud(1));
        mul(1,r6.ud(2),r6.ud(2),uint16_t(12));
        shr(1,r6.ud(3),n0(),9);
        shl(1,r6.ud(3),r6.ud(3),2);
        add(1,r6.ud(2),r6.ud(2),r6.ud(3));
        add(1,r90.uq(0),getArgument("sq"),r6.ud(2));
        for(int q=1;q<4;q++)add(1,r90.uq(q),r90.uq(0),uint32_t(12*q));
        for(int t=4;t;t>>=1)for(int q=0;q<t;q++)
            add(32,GRF(70+2*q).f(),GRF(70+2*q).f(),GRF(70+2*q+2*t).f());
        add(16,r72.f(),r70.f(),r71.f());
        mov(8,r73.ud(),r72.ud(8)(1));
        add(8,r74.f(),r72.f(),r73.f());
        mov(4,r75.ud(),r74.ud(0)(2));
        mov(4,r76.ud(),r74.ud(1)(2));
        add(4,r77.f(),r75.f(),r76.f());
        store(4,D32|L1WB_L3WB,A64,r90,r77);
    }
    // Bit 28 interleaves an independent pointwise backward with dW = A.T @ B.
    // A subgroup owns R*S dW elements. Its share of the K*N pointwise
    // outputs is K*R*S/M, covered by one 128-element tile each span DPAS
    // steps. A DPAS step covers 16 on K. The streams never exchange sums.
    // r0..199 are owned by the TN pipeline, r200..249 by the vector work.
    int span;
    void weave_init(){
        // Map the full subgroup grid to a bijection of 128-element tiles.
        // Bit 29 chooses which dimension runs fastest. Bit 30 assigns
        // consecutive tiles to one subgroup instead of consecutive subgroups.
        int work=K/16/span;
        mov(1,r7.uq(5),getArgument("lut"));
        shl(1,r7.ud(8),r7.ud(8),2);
        if(cache&0x40000000)mul(1,r7.ud(8),r7.ud(8),uint16_t(work));
        int h=200;
        for(auto name:{"gate","up","dh","dg","du"}){
            head(GRF(h),name,K*N/32,32,32,4);
            mov(1,GRF(h).ud(6),r7.ud(8));
            h++;
        }
    }
    void weave(int p){
        int phase=(p%span)*8/span;
        if(p%span && ((p%span)-1)*8/span==phase)return;
        auto read=[&](int x){
            int opt=(cache>>20)&1;
            auto policy=opt ? L1S_L3C : L1UC_L3C;
            load(1,GRF(206+4*x),block_2d(D16,32,4)|policy,A64,GRF(200+x));
        };
        auto lookup=[&](int x){
            auto reg=GRF(218+2*(x%4));
            auto idx=reg.ud(0)(2);
            mov(16,idx,GRF(206+x/2).uw((x%2)*16)(1));
            shl(16,idx,idx,3);
            add(16,reg.uq(),r7.uq(5),idx);
            load(16,GRF(226+2*x),D32|V2|L1C_L3C,A64,reg);
        };
        // Keep the original BF16 boundaries for dh*up, SiLU and both
        // output gradients. The LUT contains the exact XPU sigmoid and
        // rounded SiLU for all 65536 BF16 encodings.
        switch(phase){
            case 0:
                read(0);read(1);read(2);
                break;
            case 1:
                for(int x=0;x<4;x++)lookup(x);
                break;
            case 2:
                for(int x=4;x<8;x++)lookup(x);
                break;
            case 3:
                for(int x=0;x<8;x++)mov(16,GRF(242+x).f(),GRF(214+x/2).bf((x%2)*16)(1));
                for(int x=0;x<8;x++)mul(16,GRF(218+x).f(),GRF(210+x/2).bf((x%2)*16)(1),GRF(242+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(218+x).bf(0)(1),GRF(218+x).f());
                break;
            case 4:
                for(int x=0;x<8;x++)mul(16,GRF(242+x).f(),GRF(242+x).f(),GRF(227+2*x).f());
                for(int x=0;x<8;x++)mul(16,GRF(218+x).f(),GRF(218+x).bf(0)(1),GRF(226+2*x).f());
                for(int x=0;x<8;x++)mov(16,GRF(210+x/2).bf((x%2)*16)(1),GRF(242+x).f());
                break;
            case 5:
                store(1,block_2d(D16,32,4)|L1WB_L3WB,A64,r204,r210);
                for(int x=0;x<8;x++)add(16,GRF(242+x).f(),-GRF(226+2*x).f(),1.f);
                for(int x=0;x<8;x++)mul(16,GRF(242+x).f(),GRF(206+x/2).bf((x%2)*16)(1),GRF(242+x).f());
                break;
            case 6:
                for(int x=0;x<8;x+=2)add(32,GRF(242+x).f(),GRF(242+x).f(),1.f);
                for(int x=0;x<8;x+=2)mul(32,GRF(218+x).f(),GRF(218+x).f(),GRF(242+x).f());
                for(int x=0;x<8;x++)mov(16,GRF(206+x/2).bf((x%2)*16)(1),GRF(218+x).f());
                break;
            case 7:
                store(1,block_2d(D16,32,4)|L1WB_L3WB,A64,r203,r206);
                for(int i=0;i<5;i++)add(1,GRF(200+i).ud(6),GRF(200+i).ud(6),cache&0x40000000?4:4*(M/R)*(N/S));
                break;
        }
    }
    void emit(){
        const int phase=(cache>>18)&3;
        const int core=cache&~(3<<18);
        if(phase && ((core&~0x40bfff) || !(core&0xF0) || !(core&1024) ||
                    (phase==3 && S<=32)))throw std::runtime_error("unsupported staggered prefetch");
        const bool local=cache&0x400000;
        if (local && (R!=32 || S!=64 || grfs!=256 || wm!=4 ||
            wn<2 || wn>8 || N!=256*wn || M<128 || M%128 || N%512 ||
            (core!=0x40a626 && core!=0x40a616) || K%32 || K<384 ||
            stages!=2 || reverse || unroll!=3 || M>1048576 || K>65536 ||
            int64_t(M)*K>=(1LL<<30) || int64_t(M)*N>=(1LL<<30)))
            throw std::runtime_error("unsupported SLM reduction");
        bool weaveOn=cache&0x10000000;
        // Bits 24-27 are separate from the coissue controls. The subgroup
        // either splits the rows 16+16 or selects one complete output tile.
        bool duo=cache&0x02000000;
        bool across=cache&0x01000000;
        const int layout=(cache>>26)&3;
        if(weaveOn && (R!=32 || (S!=32 && S!=48) || M<R*S || M%(R*S/4) ||
              K<=0 || K%16 || N<=0 || N%64 ||
              stages!=2 || grfs!=256 || wm<2 || wn<2 || wm>16 || wn>16 || M%(32*wm) || N%(S*wn) ||
              M>16384 || K>16384 || N>65536 || int64_t(K)*N>(1LL<<28) || (K/16)%(8*M/(R*S)) ||
              unroll!=4*M/(R*S) || unroll>16 || !(cache&4096) || (cache&~0x709017ff) ))
            throw std::runtime_error("unsupported coissue");
        span=weaveOn?8*M/(R*S):1;
        if(wm<1||wn<1||wm>32||wn>32||(cache&8))throw std::runtime_error("TN workgroup or layout");
        if(!(R==16||R==24||R==32)||S%16||S<16||S>64||M<=0||K<=0||N<=0||
           K%16||wm*wn>32||stages<1||stages>5||unroll<1||
           (grfs!=256&&grfs!=128))throw std::runtime_error("bad tile");
        if(across && (!duo || R!=32 || layout || (cache&32768)))throw std::runtime_error("unsupported lane mapping");
        if(duo && (weaveOn || M>65536 || N>65536 || K>65536 || grfs!=256 ||
            ((cache&32768) && (S!=64 || int64_t(M)*N%2048)) ||
            (int64_t(M)*K>=(1LL<<30) || int64_t(N)*K>=(1LL<<30) || int64_t(M)*N>=(1LL<<30)) ||
            stages<2 || stages>3 || unroll>8 ||
            (cache&~0x0f00bfff) || !(cache&1024) || (cache&2048) ||
            (R!=24 && R!=32) || (S!=48 && S!=64) || !((cache>>4)&15) ||
            M%R || M%64 || K%32 || K<384 || N%64 || (2*M)%(R*wm) || N%(S*wn) ||
            (layout && ((M/R)%(1<<(layout-1)))) || wm<2 || wn<2 || (wm&(wm-1)) || (wn&(wn-1))))
            throw std::runtime_error("unsafe dual TN tile");
        // Whole subgroups may overhang only on the surface-addressed path.
        // The logical M,N stay in every load, prefetch, C and sums descriptor.
        // No partial DPAS tile, flat store, SLM or tag write at the fringe.
        if (!duo && ((M!=196 && M%(R*wm)) || N%(S*wn))) {
            if (M%64 || N%64 || R!=32 || S!=64 || (cache&(16384|65536|131072)))
                throw std::runtime_error("unsafe TN fringe");
        }
        if(R==24 && (M==196 || !(cache&1024) || !(cache&(4096|8192)) ||
            (S!=48 && S!=64) || (cache&(2048|16384|65536|131072)) || (!duo && (cache&32768))))
            throw std::runtime_error("unsupported reduced row tile");
        nt=bool(cache&8);cluster=(!nt && (cache&2))?2:1;order=(cache&4)?1:0;
        inc=(R+S)/2;
        scratch=(cache&8192)?8:(cache&4096)?4:R/2;
        if((cache&2048)&&scratch!=R/2)throw std::runtime_error("bad register arrangement");
        T=20+stages*inc; rgC=T+scratch;
        if(rgC+R*S/16>grfs-4) throw std::runtime_error("GRF budget exceeded");
        // Emit one FP32 partial per eight adjacent BF16 results. Only complete
        // 2048-element reductions with full tile surfaces are supported.
        if((cache&32768) && ((cache&16384)||M==196||S<32||!(cache&1024)||N%64||((int64_t)M*N)%2048))
            throw std::runtime_error("unsupported TN gradient");
        if((cache&65536)&&(!(cache&16384)||(cache&32768)||K!=1024||M!=248320||N!=1536))
            throw std::runtime_error("strip mode only supported for tied dW");
        if((cache&131072)&&(!(cache&32768)||S!=64))throw std::runtime_error("geometry");
        if(grouped && (planes || R!=16 || S!=16 || cache!=1074 || grfs!=256 ||
            reverse || rgC+R*S/16>116 || K%32 || K<1024))
            throw std::runtime_error("invalid grouped transpose");
        externalName(grouped?"arc_group_tn":duo?((cache&32768)?"arc_dual_sq":"arc_dual_tn"):weaveOn?"arc_weave":cache&131072?"arc_tnstrip":cache&65536?"arc_vocab_strip":cache&32768?"arc_tnpart":cache&16384?"arc_vocab_sq":"arc_tn");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(grfs);
        if(wm*wn>1) requireLocalID(1);
        requireWorkgroup(16*wm*wn);
        if(local){requireSLM(wm*wn*1024);requireBarrier();}
        if (cache&16384){requireSLM(wm*8192);requireBarrier();}
        if(grouped)newArgument("tiles",ExternalArgumentType::GlobalPtr);
        else for (auto name:{"a","b","c"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(duo)for(auto name:{"a1","c1"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(weaveOn)for(auto name:{"gate","up","dh","dg","du","lut"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if (cache&49152)newArgument((cache&32768)?"sums":"sq",ExternalArgumentType::GlobalPtr);
        if(duo && (cache&32768))newArgument("sums1",ExternalArgumentType::GlobalPtr);
        if(cache&(65536|131072))newArgument("tags",ExternalArgumentType::GlobalPtr);
        for (auto name:{"scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        if(grouped) {
            mov(1,r116.uq(0),getArgument("tiles"));
            shl(1,r7.ud(10),r0.ud(1),6);
            add(1,r116.uq(0),r116.uq(0),r7.ud(10));
            load(1,r117,D32|V16T|L1C_L3C,A64,r116);
        }
        head(r8,"a",K*std::max(planes,1),M,8,16);if(M==196)mov(1,r8.ud(4),415);
        if(nt)head(r9,"b",N,K,8,16);else head(r9,"b",K*std::max(planes,1),N,16,16);
        if(planes){
            if((cache&~6) || N%32 || M%(R*wm) || N%(S*wn) || planes>32 ||
               K>=65536 || M>=65536)throw std::runtime_error("Invalid TN partial surface");
            head(r13,"c",M*planes,2*N,16,8);
            mul(1,r8.ud(6),r0.ud(7),uint16_t(K));
            mov(1,r9.ud(6),r8.ud(6));
        }else head(r13,"c",M,N,16,8);
        if(cache&32768)head(r18,"sums",M,N/4,S/8,8);
        auto m=r7.ud(1),n=r7.ud(2);
        if(grouped) {
            mov(1,m,r117.ud(9));
            mov(1,n,r117.ud(10));
        } else {
            mov(1,m,r0.ud(reverse?1:6));
            mov(1,n,r0.ud(reverse?6:1));
        }
        if(local){
            shr(1,r7.ud(0),getLocalID(0).uw(0),4);
            mov(1,r7.ud(4),0u);mov(1,r7.ud(5),r7.ud(0));
            for(int j=1;j<wm;j++){
                cmp(1|ge|f0[0],r7.ud(0),uint32_t(j*wn));
                mov(1|f0[0],r7.ud(4),uint32_t(j));
                add(1|f0[0],r7.ud(5),r7.ud(0),-j*wn);
            }
            shl(1,m,m,2);
            add(1,m,m,r7.ud(4));
            // Pair 64-column blocks 128 columns apart. Grid x supplies
            // bits 0 and 2, local column supplies bit 1 and bits >=3.
            and_(1,r6.ud(4),r7.ud(5),uint32_t(1));
            shl(1,r6.ud(4),r6.ud(4),1);
            shr(1,r6.ud(5),r7.ud(5),1);
            shl(1,r6.ud(5),r6.ud(5),3);
            and_(1,r6.ud(6),n,uint32_t(2));
            shl(1,r6.ud(6),r6.ud(6),1);
            and_(1,n,n,uint32_t(1));
            add(1,n,n,r6.ud(6));
            add(1,n,n,r6.ud(4));
            add(1,n,n,r6.ud(5));
        }else if(wm*wn>1){
            shr(1,r7.ud(0),getLocalID(0).uw(0),4);
            shl(1,m,m,shift(wm));shl(1,n,n,shift(wn));
            shr(1,r7.ud(4),r7.ud(0),shift(wn));
            and_(1,r7.ud(5),r7.ud(0),wn-1);
            add(1,m,m,r7.ud(4));add(1,n,n,r7.ud(5));
        }
        if(duo && !across){
            // A single virtual row grid. One subgroup owns one entire
            // matrix tile. Only its two surface bases depend on the branch.
            Label baseChosen;
            if(!layout){
                cmp(1|lt|f0[0],m,uint32_t(M/R));
                jmpi(1|f0[0],baseChosen);
                add(1,m,m,-(M/R));
            }else{
                int q=layout-1;
                and_(1,r6.ud(2),m,uint32_t(1<<q));
                if(q){
                    and_(1,r6.ud(3),m,uint32_t((1<<q)-1));
                    shr(1,m,m,q+1);
                    shl(1,m,m,q);
                    add(1,m,m,r6.ud(3));
                }else shr(1,m,m,1);
                cmp(1|eq|f0[0],r6.ud(2),uint32_t(0));
                jmpi(1|f0[0],baseChosen);
            }
            mov(1,r8.uq(0),getArgument("a1"));
            mov(1,r13.uq(0),getArgument("c1"));
            if(cache&32768)mov(1,r18.uq(0),getArgument("sums1"));
            mark(baseChosen);
        }
        if(weaveOn){
            if(cache&0x20000000){
                mul(1,r7.ud(8),n,uint16_t(M/R));
                add(1,r7.ud(8),r7.ud(8),m);
            }else{
                mul(1,r7.ud(8),m,uint16_t(N/S));
                add(1,r7.ud(8),r7.ud(8),n);
            }
            weave_init();
        }
        if(R==24)mul(1,m,m,uint16_t(R));
        else shl(1,m,m,shift(across?R/2:R));
        mul(1,n,n,uint16_t(S));
        shr(1,r8.ud(5),m,1);
        if(R>16){
            mov(16,r17.ud(),r8.ud());
            if(across)mov(1,r17.uq(0),getArgument("a1"));
            else add(1,r17.ud(5),r17.ud(5),8);
            if(R==24)mov(1,r17.ud(7),0x0f03u);
        }
        mov(1,r9.ud(nt?6:5),n);
        for(int j=1;j<S/16;j++){
            mov(16,GRF(9+j).ud(),r9.ud());
            add(1,GRF(9+j).ud(nt?6:5),n,j*16);
        }
        for(int j=0;j<S/16;j+=cluster)if(cluster==2 && j+1<S/16)mov(1,GRF(9+j).ud(7),0x10f0fu);
        int ahead=(cache>>4)&15;
        if(ahead){
            if(wm<2 || wn<2 || (unroll*stages)%2 || S%wm || (!local && R%wn) || K%32)throw std::runtime_error("invalid prefetch tile");
            setup_pf();
            if(duo)mov(1,r14.uq(0),r8.uq(0));
            if(across){mov(16,r19.ud(),r14.ud());mov(1,r19.uq(0),r17.uq(0));}
            for(int p=0;p<ahead;p++)prefetch();
        }
        for(int p=0;p<stages-1;p++)load_next(p);
        for(int r=0;r<R*S/16;r+=2)mov(32,GRF(rgC+r).ud(),0u);
        int total=K/16,period=stages*unroll;
        if(weaveOn && (period%span || total%span || rgC+R*S/16>200))throw std::runtime_error("vector cadence");
        if((cache&2048)&&period%(stages+1))throw std::runtime_error("period");
        int loops=(total-std::max(stages-1,2*ahead))/period;
        if(loops<=0)throw std::runtime_error("K too short");
        mov(1,r7.d(3),loops);
        Label l;
        mark(l);
        for(int p=0;p<period;p++){
            if(ahead&&phase)spaced_fetch(phase,p);
            else if(ahead&&p%2==0)prefetch();
            load_next(p+stages-1);
            calc(p);
            if(weaveOn && !(cache&0x800000))weave(p);
        }
        add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
        jmpi(1|f0[0],l);
        int tail=total-loops*period;
        for(int p=0;p<tail;p++){
            if(p+stages-1<tail) load_next(p+stages-1);
            calc(p);
            if(weaveOn && !(cache&0x800000))weave(p);
        }
        if(planes){
            mul(1,r7.ud(8),r0.ud(7),uint16_t(M));
            add(1,m,m,r7.ud(8));
        }
        if(across)head(r18,"c1",M,N,16,8);
        if(local)local_norm();else if(cache&16384)fused();else if(cache&32768)partial(true);else for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            if(across)add(1,r18.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                GRF dst(across&&i>=2?18:13);
                add(1,dst.ud(6),m,(across?i%2:i)*8);
                int src=cc(i,j).getBase();
                if(planes){
                    store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,dst,GRF(src));
                    continue;
                }
                int dest=20+4*(i%4);
                for(int x=0;x<8;x++){
                    int col=(cache&1024)?((x&4)+((x&1)<<1)+((x&2)>>1)):x;
                    mov(16,GRF(dest+x/2).bf((x%2)*16)(1),GRF(src+col).f());
                }
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,dst,GRF(dest));
            }
        }
        epilogue();
    }
    AxelTranspose(int *v,int split=0,bool group=false):ELFCodeGenerator(Product{ProductFamily::BMG,0}),planes(split),grouped(group){
        M=v[0];K=v[1];N=v[2];R=v[3];S=v[4];wm=v[5];wn=v[6];unroll=v[7];stages=v[8];reverse=v[9];grfs=v[10];cache=v[11];
        emit();
    }
};

std::vector<uint8_t> generate_tn(int *config) {
    return AxelTranspose(config).getBinary();
}

std::vector<uint8_t> generate_group_tn(int k,int wm) {
    // Each workgroup descriptor supplies the actual M, N and tile origin.
    int cfg[]={16*wm,k,32,16,16,wm,2,2,4,0,256,1074};
    return AxelTranspose(cfg,0,true).getBinary();
}

std::vector<uint8_t> generate_tn_split(int *config,int parts) {
    return AxelTranspose(config,parts).getBinary();
}
