// Two independent transpose-left products on Xe2, with one read of X.
// A[K,M], V[K,W], X[K,N] -> A.T @ X, V.T @ X. Never concatenate the
// operands: their FP32 reduction boundaries may differ. ND range is exact.
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <cmath>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
using std::string;

struct ForkTN final:ELFCodeGenerator<HW::Xe2>{
    int M,K,N,W,S,wm,wn,unroll,parts,flags;
    static constexpr int R=32,stages=2;
    int inc,T,rgC,rgV,rgD;
    bool direct,branch;
    static int shift(int val) {
        int b=0;while((1<<b)<val)b++;
        if(val!=(1<<b))throw std::runtime_error("power of two required");
        return b;
    }

    GRF aa(int p){return GRF(20+(p%stages)*inc);}
    GRF bb(int p,int j){return GRF(aa(p).getBase()+16+8*j);}
    GRF vv(int p){return GRF(aa(p).getBase()+16+S/2);}
    GRF cc(int i,int j){return GRF(rgC+i*8+j*R);}
    void head(GRF q,const char* key,int rows,int cols,int width,int height) {
        mov(16,q.ud(),0u);
        mov(1,q.uq(0),getArgument(key));
        mov(1,q.ud(2),2*cols-1);
        mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),2*cols-1);
        mov(1,q.ud(7),width-1+((height-1)<<8));
    }

    void load_next(int p,bool side){
        auto hint=flags&1?L1UC_L3C:L1C_L3C;
        load(1,aa(p),block_2d(D32,8,16)|transpose|hint,A64,r8);
        load(1,GRF(aa(p).getBase()+8),block_2d(D32,8,16)|transpose|hint,A64,r17);
        for(int j=0;j<S/16;j+=2){
            auto hdr=GRF(9+j);
            load(1,bb(p,j),block_2d(D16,16,16,std::min(2,S/16-j))|vnni|hint,A64,hdr);
        }
        if(side){
            load(1,vv(p),block_2d(D16,16,W)|L1C_L3C,A64,r18);
            add(1,r18.ud(direct?6:5),r18.ud(direct?6:5),direct?4:16);
        }
        add(1,r8.ud(6),r8.ud(6),16);
        add(1,r17.ud(6),r17.ud(6),16);
        for(int j=0;j<S/16;j+=2)add(1,GRF(9+j).ud(6),GRF(9+j).ud(6),16);
    }
    void calc(int p,bool side,int split){
        for(int i=0;i<16;i+=2){
            GRF src(aa(p).getBase()+i);
            mov(32,GRF(T+i).uw(0)(1),src.uw(0)(2));
            mov(32,GRF(T+i+1).uw(0)(1),src.uw(1)(2));
        }
        GRF v=vv(p);
        if(side&&direct){
            // Four interleaved BF16 columns, no transpose kernel.
            for(int i=0;i<2;i++)mov(16,GRF(5+i).ud(),v.ud(i)(2));
            for(int i=0;i<4;i++)
                mov(16,GRF(T+16+i/2).uw(16*(i%2))(1),GRF(5+i/2).uw(i%2)(2));
            v=GRF(T+16);
        }
        for(int j=0;j<S/16;j++){
            for(int i=0;i<4;i++){
                auto d=cc(i,j);
                InstructionModifier mod=16;
                if((flags&512)&&(i<3||(side&&(flags&4))))mod|=Atomic;
                dpas(mod,8,8,d.f(),d.f(),bb(p,j).bf(),GRF(T+4*i).bf());
            }
            if(side){
                GRF d(rgV+split*W*(S/16)+j*W);
                dpas(16,8,W,d.f(),d.f(),bb(p,j).bf(),v.bf());
            }
        }
    }
    Subregister m0(){return r7.ud(1);}
    Subregister n0(){return r7.ud(2);}
    void setup_pf(){
        int hA=32/wn, hB=32/wm;
        head(r14,"a",K,M,R,hA);
        mul(1,r14.ud(6),r7.ud(5),uint16_t(hA));
        mov(1,r14.ud(5),m0());
        mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
        for(int j=0;j<S;j+=32){
            GRF hdr(15+j/32);
            head(hdr,"x",K,N,std::min(S-j,32),hB);
            mov(1,hdr.ud(6),r6.ud(1));
            add(1,hdr.ud(5),n0(),j);
        }
    }
    void prefetch(){
        auto policy=flags&256?L1UC_L3C:L1C_L3C;
        load(1,null,block_2d(D16,32,32/wn)|policy,A64,r14);
        for(int j=0;j<S;j+=32)
            load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,GRF(15+j/32));
        add(1,r14.ud(6),r14.ud(6),32);
        add(1,r15.ud(6),r15.ud(6),32);
        if(S>32)add(1,r16.ud(6),r16.ud(6),32);
    }
    void product(bool side){
        int halves=side?parts:1;
        int total=K/(16*halves),period=2*unroll;
        int ahead=(flags>>4)&15;
        int loops=(total-std::max(1,2*ahead))/period;
        if(loops<1)throw std::runtime_error("K too short");
        int tail=total-loops*period;
        for(int h=0;h<halves;h++){
            for(int i=0;i<ahead;i++)prefetch();
            load_next(0,side);
            Label body;
            mov(1,r7.d(3),loops);
            mark(body);
            for(int q=0;q<period;q++){
                if(ahead&&q%2==0)prefetch();
                load_next(q+1,side);
                calc(q,side,h);
            }
            add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
            jmpi(1|f0[0],body);
            for(int q=0;q<tail;q++){
                if(q+1<tail)load_next(q+1,side);
                calc(q,side,h);
            }
            if(ahead && h+1<halves)for(int i=ahead;i<tail/2;i++)prefetch();
        }
    }
    void emit(){
        if(M<=0||K<=0||N<=0||std::max({M,K,N})>32768||wm<2||wn<2||wm*wn>32||
           (S!=32&&S!=48)||(W!=4&&W!=8)||(parts!=1&&parts!=2&&parts!=4)||
           M%(R*wm)||N%(S*wn)||K%(32*parts)||unroll<1||unroll>4||
           flags<0||flags>=4096)throw std::runtime_error("bad fork layout");
        direct=flags&1024;
        branch=flags&2048;
        if(direct&&W!=4)throw std::runtime_error("unsupported narrow pitch");
        inc=(R+S+W)/2;
        T=20+stages*inc;
        rgC=T+16+(direct?2:0);
        rgV=rgC+R*S/16;
        rgD=rgV+W*parts*(S/16);
        if(rgD>252)throw std::runtime_error("GRF budget");
        externalName("arc_fork_tn");
        requireSIMD(16);requireDPAS();requireGRF(256);requireStatelessWrites();
        requireLocalID(1);requireWorkgroup(16*wm*wn);
        for(auto name:{"a","v","x","c","d","scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto m=m0(),n=n0();
        bool rev=flags&2;
        shr(1,r7.ud(0),getLocalID(0).uw(0),4);
        shr(1,r7.ud(4),r7.ud(0),shift(wn));
        and_(1,r7.ud(5),r7.ud(0),wn-1);
        shl(1,m,r0.ud(rev?1:6),shift(wm));
        shl(1,n,r0.ud(rev?6:1),shift(wn));
        add(1,m,m,r7.ud(4));add(1,n,n,r7.ud(5));
        shl(1,m,m,5);mul(1,n,n,uint16_t(S));
        head(r8,"a",K,M,8,16);
        shr(1,r8.ud(5),m,1);
        mov(16,r17.ud(),r8.ud());add(1,r17.ud(5),r17.ud(5),8);
        head(r9,"x",K,N,16,16);
        for(int j=0;j<S/16;j+=2){
            GRF hdr(9+j);
            if(j)mov(16,hdr.ud(),r9.ud());
            add(1,hdr.ud(5),n,j*16);
            if(j+1<S/16)mov(1,hdr.ud(7),0x10f0fu);
            else mov(1,hdr.ud(7),0xf0fu);
        }
        head(r13,"c",M,N,16,8);
        head(r18,"v",direct?K/4:W,direct?16:K,16,W);
        head(r19,"d",W,N,16,W);
        if((flags>>4)&15)setup_pf();
        for(int r=rgC;r<rgD;r+=2)mov(32,GRF(r).ud(),0u);
        Label joint,store_main;
        if(branch){
            cmp(1|eq|f0[0],null,m,0);
            jmpi(1|f0[0],joint);
            product(false);
            jmpi(1,store_main);
            mark(joint);
        }
        product(true);
        // Exactly one subgroup owns each narrow output stripe.
        if(!branch){
            cmp(1|ne|f0[0],null,m,0);
            jmpi(1|f0[0],store_main);
        }
        for(int j=0;j<S/16;j++){
            add(1,r19.ud(5),n,j*16);
            for(int i=0;i<W;i++){
                auto d=GRF(rgV+j*W+i);
                for(int p=1;p<parts;p++)add(16,d.f(),d.f(),GRF(d.getBase()+p*W*(S/16)).f());
                mov(16,GRF(20+i/2).bf((i%2)*16)(1),d.f());
            }
            store(1,block_2d(D16,16,W)|L1WB_L3WB,A64,r19,r20);
        }
        mark(store_main);
        for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            for(int i=0;i<4;i++){
                add(1,r13.ud(6),m,i*8);
                for(int x=0;x<8;x++){
                    int row=(x&4)|((x&1)<<1)|((x&2)>>1);
                    mov(16,GRF(24+4*i+x/2).bf((x%2)*16)(1),GRF(cc(i,j).getBase()+row).f());
                }
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(24+4*i));
            }
        }
        epilogue();
    }
    ForkTN(int *v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        M=v[0];K=v[1];N=v[2];W=v[3];S=v[4];wm=v[5];wn=v[6];unroll=v[7];parts=v[8];flags=v[9];
        emit();
    }
};
std::vector<uint8_t> generate_fork_tn(int* cfg) {
    return ForkTN(cfg).getBinary();
}
