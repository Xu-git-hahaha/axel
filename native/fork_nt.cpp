// Xe2 independent split-K projections A @ W.T and A @ V.T.
// A wide K interval contains one or two narrower K intervals. Subgroup j
// consumes the common A registers during interval j and owns its partial.
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>
#include <algorithm>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
struct DualNT final : ELFCodeGenerator<HW::Xe2> {
    int M,K,N,D,P,Q,R,S,wm,wn,u,st,policy,grf;
    int stride,base,rgSide;
    static int shift(int x){
        if(x<1 || (x&(x-1)))throw std::runtime_error("non-dyadic grid");
        int n=0;while((1<<n)<x)n++;
        return n;
    }
    void head(GRF q,const char *arg,int rows,int pitch,int w,int h){
        mov(16,q.ud(),0u);
        mov(1,q.uq(0),getArgument(arg));
        mov(1,q.ud(2),pitch-1);
        mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),pitch-1);
        mov(1,q.ud(7),w-1+((h-1)<<8));
    }
    GRF a(int p){return GRF(16+p*stride);}
    GRF b(int p,int j){return GRF(16+p*stride+R/2+j*8);}
    GRF c(int i,int j){return GRF(base+j*R+i*8);}
    void fetch(){
        load(1,null,block_2d(D16,32,R/wn)|L1C_L3C,A64,r14);
        load(1,null,block_2d(D16,32,S/wm)|L1C_L3C,A64,r15);
        add(1,r14.ud(5),r14.ud(5),32);
        add(1,r15.ud(5),r15.ud(5),32);
    }
    void read(int p,bool joint){
        auto hint=policy&1?L1UC_L3C:L1C_L3C;
        load(1,a(p),block_2d(D16,16,R)|hint,A64,r8);
        for(int j=0;j<S/16+joint;j++){
            // The narrow operand has D valid rows. The 2D surface supplies
            // zeros for the rest of its last SIMD16 block.
            load(1,b(p,j),block_2d(D32,8,16)|transpose|hint,A64,GRF(9+j));
        }
        add(1,r8.ud(5),r8.ud(5),16);
        for(int j=0;j<S/16+joint;j++){
            auto v=GRF(9+j).ud(5);
            add(1,v,v,8);
        }
    }
    void calc(int p,bool joint){
        for(int j=0;j<S/16+joint;j++){
            for(int i=0;i<R/8;i++){
                auto dest=c(i,j);
                InstructionModifier mod=16;
                if(policy&4 && i+1<R/8)mod|=Atomic;
                dpas(mod,8,8,dest.f(),dest.f(),b(p,j).bf(),GRF(a(p).getBase()+4*i).bf());
            }
        }
    }
    void interval(int length,bool joint){
        int period=st*u;
        int passes=(length-(st-1))/period;
        if(passes<1 || period%2)throw std::runtime_error("short fragment");
        if(joint){
            mov(1,GRF(9+S/16).ud(5),r9.ud(5));
        }
        for(int p=0;p<st-1;p++)read(p,joint);
        mov(1,r7.d(3),passes);
        Label again;
        mark(again);
        for(int p=0;p<period;p++){
            if((policy>>4) && p%2==0)fetch();
            read((p+st-1)%st,joint);
            calc(p%st,joint);
        }
        add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
        jmpi(1|f0[0],again);
        int tail=length-passes*period;
        for(int p=0;p<tail;p++){
            if((policy>>4) && p%2==0)fetch();
            if(p+st-1<tail)read((p+st-1)%st,joint);
            calc(p%st,joint);
        }
    }
    void emit(){
        if(M<64 || M>=65536 || N<64 || N>=65536 || K<512 || K>=32768 ||
           !(D==4||D==8||D==16) || P<1 || P>8 || (Q!=P && Q!=2*P) ||
           K%(32*Q) || !(S==16 || S==32 || S==48) || (R!=16 && R!=32) ||
           wm<1 || wm>8 || wn<1 || wn>8 || wm*wn>32 || S%wm || R%wn ||
           M%(R*wm) || N%(S*wn) || N/S<Q/P || u<1 || u>5 || st<2 || st>4 ||
           (grf!=128 && grf!=256) || policy<0 || policy>127 ||
           int64_t(M)*N*P>=(int64_t(1)<<29))
            throw std::runtime_error("invalid split projection");
        stride=(R+S+16)/2;
        base=16+st*stride;rgSide=base+R*S/16;
        if(rgSide+R>grf)throw std::runtime_error("register budget");
        externalName("arc_fork_nt");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(grf);
        requireLocalID(1);requireWorkgroup(16*wm*wn);
        for(auto name:{"x","w","v","y","z","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        auto m=r7.ud(1),n=r7.ud(2),lane=r7.ud(0),part=r7.ud(8),tile=r7.ud(10);
        bool reverse=policy&2;
        mov(1,m,r0.ud(reverse?1:6));
        mov(1,n,r0.ud(reverse?6:1));
        shl(1,m,m,shift(wm));shl(1,n,n,shift(wn));
        shr(1,lane,getLocalID(0).uw(0),4);
        shr(1,r7.ud(4),lane,shift(wn));
        and_(1,r7.ud(5),lane,wn-1);
        add(1,m,m,r7.ud(4));add(1,tile,n,r7.ud(5));
        mul(1,m,m,uint16_t(R));mul(1,n,tile,uint16_t(S));
        mul(1,part,r0.ud(7),uint16_t(K/P));
        head(r8,"x",M,2*K,16,R);
        mov(1,r8.ud(5),part);mov(1,r8.ud(6),m);
        head(r9,"w",N,2*K,8,16);
        shr(1,r9.ud(5),part,1);
        for(int j=0;j<S/16;j++){
            auto h=GRF(9+j);
            if(j)mov(16,h.ud(),r9.ud());
            add(1,h.ud(6),n,16*j);
        }
        head(GRF(9+S/16),"v",D,2*K,8,16);
        head(r13,"y",M*P,4*N,16,8);
        if(policy>>4){
            head(r14,"x",M,2*K,32,R/wn);
            head(r15,"w",N,2*K,32,S/wm);
            mov(1,r14.ud(5),part);mov(1,r15.ud(5),part);
            mul(1,r6.ud(0),r7.ud(5),uint16_t(R/wn));
            add(1,r14.ud(6),m,r6.ud(0));
            mul(1,r6.ud(1),r7.ud(4),uint16_t(S/wm));
            add(1,r15.ud(6),n,r6.ud(1));
            for(int j=0;j<(policy>>4);j++)fetch();
        }
        for(int i=base;i<rgSide+R;i++)mov(16,GRF(i).f(),0.f);
        int ratio=Q/P, fragment=K/Q/16;
        for(int segment=0;segment<ratio;segment++){
            Label plain,done;
            cmp(1|ne|f0[0],tile,uint32_t(segment));jmpi(1|f0[0],plain);
            interval(fragment,true);
            jmpi(1,done);
            mark(plain);
            interval(fragment,false);
            mark(done);
        }
        mul(1,r7.ud(6),r0.ud(7),uint16_t(M));
        add(1,r7.ud(6),m,r7.ud(6));
        for(int j=0;j<S/16;j++){
            add(1,r13.ud(5),n,j*16);
            for(int i=0;i<R/8;i++){
                add(1,r13.ud(6),r7.ud(6),i*8);
                store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r13,c(i,j));
            }
        }
        Label end;
        cmp(1|ge|f0[0],tile,uint32_t(ratio));jmpi(1|f0[0],end);
        head(r8,"z",M*Q,64,16,8);
        mul(1,r7.ud(6),r0.ud(7),uint16_t(ratio));
        add(1,r7.ud(6),r7.ud(6),tile);
        mul(1,r7.ud(6),r7.ud(6),uint16_t(M));
        add(1,r7.ud(6),m,r7.ud(6));
        for(int i=0;i<R/8;i++){
            add(1,r8.ud(6),r7.ud(6),i*8);
            store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r8,c(i,S/16));
        }
        mark(end);epilogue();
    }
    DualNT(int* v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        M=v[0];K=v[1];N=v[2];D=v[3];P=v[4];Q=v[5];
        R=v[6];S=v[7];wm=v[8];wn=v[9];u=v[10];st=v[11];policy=v[12];grf=v[13];
        emit();
    }
};
std::vector<uint8_t> generate_fork_nt(int* config){
    return DualNT(config).getBinary();
}
