// Xe2 BF16 projected gate. Full groups are consumed in feature order.
#include <algorithm>
#include <vector>
#include <iostream>
#include <stdexcept>
#include <string>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
struct Gate final : ELFCodeGenerator<HW::Xe2>{
    int R,S,wm,wn,stage,bwd,flags,keep,grf;
    int X,T,C,A,B,H;
    int rows,k,width,groups,side;
    bool general;
    int lg(int x){int n=0;while((1<<n)<x)n++;if((1<<n)!=x)throw std::runtime_error("geometry");return n;}
    void head(int id,const char* arg,int rows,int cols,int width,int height){
        GRF v(id);
        mov(16,v.ud(),0u);
        mov(1,v.uq(0),getArgument(arg));
        mov(1,v.ud(2),2*cols-1);
        mov(1,v.ud(3),rows-1);
        mov(1,v.ud(4),2*cols-1);
        mov(1,v.ud(7),(width-1)+((height-1)<<8));
    }
    void setup(){
        auto m=r7.ud(1),n=r7.ud(2),v=r7.ud(3);
        bool swap=flags&1;
        mov(1,m,r0.ud(swap?1:6));mov(1,n,r0.ud(swap?6:1));
        if(bwd&&(flags&4096))mov(1,n,r0.ud(7));
        if(wm*wn>1){
            shr(1,r7.ud(0),getLocalID(0).uw(0),4);
            shl(1,m,m,lg(wm));
            shl(1,n,n,lg(wn));
            shr(1,r7.ud(4),r7.ud(0),lg(wn));
            and_(1,r7.ud(5),r7.ud(0),wn-1);
            add(1,m,m,r7.ud(4));add(1,n,n,r7.ud(5));
        }
        shl(1,m,m,lg(R));
        mul(1,n,n,uint16_t(S));
        if(bwd){mul(1,v,r0.ud((flags&4096)?(swap?6:1):7),uint16_t(width));add(1,v,v,n);}
        else mov(1,v,n);
        head(8,"a",rows,k,16,R);
        mov(1,r8.ud(6),m);
        for(int j=0;j<S/16;j++){
            head(9+j,"w",groups*width,k,8,16);
            add(1,GRF(9+j).ud(6),v,j*16);
            head(13+j,"x",rows,groups*width,16,R);
            add(1,GRF(13+j).ud(5),v,j*16);
            mov(1,GRF(13+j).ud(6),m);
            head(17+j,"y",rows,width,16,R);
            add(1,GRF(17+j).ud(5),n,j*16);
            mov(1,GRF(17+j).ud(6),m);
            if(bwd)for(auto g:{21,25}){
                head(g+j,g==21?"dx":"dz",rows,groups*width,16,R);
                add(1,GRF(g+j).ud(5),v,j*16);mov(1,GRF(g+j).ud(6),m);
            }
        }
    }
    int aa(int p){return A+(keep?p:p%stage)*R/2;}
    int bb(int p,int j){return B+p%stage*S/2+j*8;}
    void readA(int p){
        if(flags & 1048576){
            // Delay the double read until both old A tiles are retired.
            if((p&1)!=0){
                mov(1,r8.ud(7),0x10f0fu);
                load(1,GRF(aa(p-1)),block_2d(D16,16,16,2)|((flags&256)?L1UC_L3C:L1C_L3C),A64,r8);
                add(1,r8.ud(5),r8.ud(5),32);
            }
            return;
        }
        load(1,GRF(aa(p)),block_2d(D16,16,R)|((flags&256)?L1UC_L3C:L1C_L3C),A64,r8);
        add(1,r8.ud(5),r8.ud(5),16);
    }
    void read(int p){
        if(!keep)readA(p);
        for(int j=0;j<S/16;j++){
            load(1,GRF(bb(p,j)),block_2d(D32,8,16)|transpose|((flags&128)?L1UC_L3C:L1C_L3C),A64,GRF(9+j));
            add(1,GRF(9+j).ud(5),GRF(9+j).ud(5),8);
        }
    }
    void product(int p){
        for(int j=0;j<S/16;j++)for(int i=0;i<R;i+=8){
            InstructionModifier mod=16;
            if((flags&2) && i+8<R)mod|=Atomic;
            GRF c(C+j*R+i);
            dpas(mod,8,8,c.f(),c.f(),GRF(bb(p,j)).bf(),GRF(aa(p)+i/2).bf());
        }
    }
    auto target(){
        switch((flags>>5)&3){
        case 1:return L1UC_L3WB;
        case 2:return L1S_L3WB;
        case 3:return L1WT_L3WB;
        default:return L1WB_L3WB;
        }
    }
    void getX(){
        if(flags & 2097152){
            mov(1,r13.ud(7),0x10f0fu);
            load(1,GRF(X),block_2d(D16,16,16,2)|((flags&4)?L1UC_L3C:L1C_L3C),A64,r13);
            return;
        }
        for(int j=0;j<S/16;j++)
            load(1,GRF(X+j*R/2),block_2d(D16,16,R)|((flags&4)?L1UC_L3C:L1C_L3C),A64,GRF(13+j));
    }
    void gemm(){
        if(!(flags&8))getX();
        for(int p=0;p<stage-1;p++)read(p);
        for(int j=0;j<H;j+=2)mov(32,GRF(C+j).ud(),0u);
        for(int p=0;p<k/16;p++){
            if(p+stage-1<k/16)read(p+stage-1);
            product(p);
            if((flags&8)&&p==k/32-1)getX();
        }
    }
    // Private X inputs are dead as soon as the packet is consumed.
    // Reuse their GRFs for BF16(X * BF16(dY / groups)). The same packed
    // dY remains available when the second adjoint is materialized.
    // r244..251 lie above both V layouts, including 8-column V in r240..243.
    void gatePacket(int start){
        auto t=[](int j){return GRF(244+j);};
        auto y=[&](int j){return GRF(T+H/2+(start+j)/2);};
        auto x=[&](int j){return GRF(X+(start+j)/2);};
        for(int j=0;j<8;j++)mul(16,t(j).f(),y(j).bf(j%2*16)(1),1.f/groups);
        for(int j=0;j<8;j++)mov(16,y(j).bf(j%2*16)(1),t(j).f());
        // Dividing a NaN must yield the same 0xffc1 as the tensor path.
        // Compare packed magnitudes. Equality with infinity is not a NaN.
        for(int j=0;j<8;j+=2){
            shl(32,r31.uw(),y(j).uw(),uint16_t(1));
            cmp(32|gt|f0[0],r31.uw(),uint16_t(0xff00));
            mov(32|f0[0],y(j).uw(),uint16_t(0xffc1));
        }
        for(int j=0;j<8;j++){
            mov(16,t(j).f(),y(j).bf(j%2*16)(1));
            mul(16,t(j).f(),x(j).bf(j%2*16)(1),t(j).f());
        }
        for(int j=0;j<8;j++)mov(16,x(j).bf(j%2*16)(1),t(j).f());
    }
    void interleave(){
        // One paired message returns the two successive 16-column blocks.
        mov(1,r17.ud(7),0x10f0fu);
        mov(1,r13.ud(7),0x10f0fu);
        load(1,GRF(T+H/2),block_2d(D16,16,16,2)|L1C_L3C,A64,r17);
        for(int p=0;p<stage-1;p++)read(p);
        for(int j=0;j<H;j+=2)mov(32,GRF(C+j).ud(),0u);
        const int length=k/16;
        int ready=0;
        for(int p=0;p<length;p++){
            if(p+stage-1<length)read(p+stage-1);
            if(p==length/8)
                load(1,GRF(X),block_2d(D16,16,16,2)|L1C_L3C,A64,r13);
            product(p);
            if(p>=length/4 && ready<H){
                gatePacket(ready);
                ready+=8;
            }
        }
        // A four-panel dot has one packet left after the last DPAS.
        while(ready<H){gatePacket(ready);ready+=8;}
    }
    void sigmoid(){
        int chunk=flags&16?8:H;
        for(int i=0;i<H;i+=chunk){
            for(int p=i;p<i+chunk;p++)mov(16,GRF(C+p).bf(0)(1),GRF(C+p).f());
            for(int p=i;p<i+chunk;p++)mul(16,GRF(C+p).f(),GRF(C+p).bf(0)(1),-1.4426950408889634f);
            for(int p=i;p<i+chunk;p++)exp(16,GRF(C+p).f(),GRF(C+p).f());
            for(int p=i;p<i+chunk;p+=2)add(32,GRF(C+p).f(),GRF(C+p).f(),1.0f);
            for(int p=i;p<i+chunk;p++)inv(16,GRF(C+p).f(),GRF(C+p).f());
            for(int p=i;p<i+chunk;p++)mov(16,GRF(C+p).bf(0)(1),GRF(C+p).f());
        }
    }
    // Finish group g-1 while starting the DPAS chain for g. C, T, X
    // occupy r24..103. With four stages A and B use r104..199. The
    // alternate C/X banks use r200..247, leaving two four-GRF scratch sets.
    void activation(int op,int z,int x){
        auto tmp=[](int i){return GRF(i%8<4?20+i%4:248+i%4);};
        for(int i=0;i<H;i++){
            auto c=GRF(z+i);
            switch(op){
                case 0:mov(16,c.bf(0)(1),c.f());break;
                case 1:mul(16,c.f(),c.bf(0)(1),-1.4426950408889634f);break;
                case 2:exp(16,c.f(),c.f());break;
                case 3:if(!(i&1))add(32,c.f(),c.f(),1.0f);break;
                case 4:inv(16,c.f(),c.f());break;
                case 5:mov(16,c.bf(0)(1),c.f());break;
                case 6:
                    if(i%8==0){
                        for(int t=i;t<i+8;t++)mov(16,tmp(t).f(),GRF(x+t/2).bf(t%2*16)(1));
                        for(int t=i;t<i+8;t++)mul(16,GRF(z+t).f(),GRF(z+t).bf(0)(1),tmp(t).f());
                    }
                    break;
                case 7:mov(16,c.bf(0)(1),c.f());break;
                case 8:add(16,GRF(T+i).f(),GRF(T+i).f(),c.bf(0)(1));break;
            }
        }
    }
    void overlapped(){
        const int first=C, firstX=X, alt=B+stage*S/2, altX=alt+H;
        if(altX+H/2>248)throw std::runtime_error("activation registers");
        for(int i=0;i<H;i+=2)mov(32,GRF(T+i).ud(),0u);
        for(int g=0;g<groups;g++){
            const int prev=(g&1)?first:alt, prevX=(g&1)?firstX:altX;
            C=(g&1)?alt:first;
            X=(g&1)?altX:firstX;
            for(int p=0;p<stage-1;p++)read(p);
            for(int j=0;j<H;j+=2)mov(32,GRF(C+j).ud(),0u);
            int done=0;
            for(int p=0;p<k/16;p++){
                if(p+stage-1<k/16)read(p+stage-1);
                product(p);
                if(p==k/32-1)getX();
                if(g)while(done<9 && done<(p+1)*10/(k/16))activation(done++,prev,prevX);
            }
            if(g+1<groups)advance();
        }
        for(int op=0;op<9;op++)activation(op,C,X);
        writeMean();
    }
    void fwd(){
        if(keep)for(int i=0;i<k/16;i++)readA(i);
        for(int i=0;i<H;i+=2)mov(32,GRF(T+i).ud(),0u);
        mov(1,r7.d(6),groups);
        Label l;mark(l);
        gemm();
        advance();
        sigmoid();
        for(int i=0;i<H;i++)mov(16,GRF((keep?B:A)+i).f(),GRF(X+i/2).bf(i%2*16)(1));
        for(int i=0;i<H;i++)mul(16,GRF(C+i).f(),GRF(C+i).bf(0)(1),GRF((keep?B:A)+i).f());
        for(int i=0;i<H;i++)mov(16,GRF(C+i).bf(0)(1),GRF(C+i).f());
        for(int i=0;i<H;i++)add(16,GRF(T+i).f(),GRF(T+i).f(),GRF(C+i).bf(0)(1));
        add(1|nz|f0[0],r7.d(6),r7.d(6),-1);
        jmpi(1|f0[0],l);
        writeMean();
    }
    void advance(){
        if(!keep)mov(1,r8.ud(5),0);
        for(int j=0;j<S/16;j++){
            auto x=GRF(13+j),w=GRF(9+j);
            add(1,x.ud(5),x.ud(5),width);
            add(1,w.ud(6),w.ud(6),width);
            mov(1,w.ud(5),0);
        }
    }
    void writeMean(){
        for(int i=0;i<H;i+=2)mul(32,GRF(T+i).f(),GRF(T+i).f(),1.0f/groups);
        for(int j=0;j<S/16;j++){
            for(int i=0;i<R;i++)mov(16,GRF(C+(j*R+i)/2).bf(i%2*16)(1),GRF(T+j*R+i).f());
            if(R==32){
                // The whole 32-row read is retired by two 16-row stores.
                mov(1,GRF(17+j).ud(7),0xf0fu);
                store(1,block_2d(D16,16,16)|target(),A64,GRF(17+j),GRF(C+j*R/2));
                add(1,GRF(17+j).ud(6),GRF(17+j).ud(6),16);
                store(1,block_2d(D16,16,16)|target(),A64,GRF(17+j),GRF(C+j*R/2+8));
            }else store(1,block_2d(D16,16,R)|target(),A64,GRF(17+j),GRF(C+j*R/2));
        }
    }
    // Keep the rounded BF16 word. A nonzero upstream gradient commonly
    // differs from it by 256..510 in the unsigned 16-bit representation.
    // With either signed zero use a bias of zero. Overflow stores the
    // original 16x16 words in the reserved second region and marks the tile.
    void delta(int j) {
        if(R!=16||S!=32)throw std::runtime_error("requires gate 16x32");
        head(29,"dx",1024,3072,4,16);
        shr(1,r29.ud(5),GRF(21+j).ud(5),2);
        mov(1,r29.ud(6),r7.ud(1));
        for(int q=0;q<8;q++)
            add(32,GRF(192+q).uw(),GRF(176+j*8+q).uw(),-GRF(X+j*8+q).uw());
        for(int q=0;q<8;q++){
            shl(32|nz|f0,r221.uw(),GRF(176+j*8+q).uw(),uint16_t(1));
            add(32|f0,GRF(192+q).uw(),GRF(192+q).uw(),uint16_t(0xff00));
        }
        for(int q=0;q<4;q++)max_(32,GRF(200+q).uw(),GRF(192+q).uw(),GRF(196+q).uw());
        for(int q=0;q<2;q++)max_(32,GRF(204+q).uw(),GRF(200+q).uw(),GRF(202+q).uw());
        max_(32,r206.uw(),r204.uw(),r205.uw());
        for(int q=0;q<4;q+=2)shl(32,GRF(208+q).ud(),GRF(196+q).ud(),8);
        max_(16,r207.uw(),r206.uw(0)(1),r206.uw(16)(1));
        for(int q=0;q<4;q+=2)or_(32,GRF(208+q).ud(),GRF(208+q).ud(),GRF(192+q).ud());
        cmp(16|ge|f0[0],r207.uw(0)(1),uint16_t(255));
        mov(1,r212.uw(0),f0[0]);
        and_(1|ze|f0[0],r213.uw(0),r212.uw(0),uint16_t(65535));
        Label ok;
        jmpi(1|f0[0],ok);
        mov(1,r208.ud(0),0xffffffffu);
        add(1,GRF(21+j).uq(0),GRF(21+j).uq(0),uint32_t(1024*6144));
        store(1,block_2d(D16,16,16)|target(),A64,GRF(21+j),GRF(X+j*8));
        mark(ok);
        store(1,block_2d(D32,4,16)|target(),A64,r29,r208);
    }
    void inputs(){
        if(!side)return;
        // The extra projection has 1..16 inputs. Zero padding completes
        // its single DPAS step. Prefetched inputs stay above all pipeline slots.
        if(flags&16384){
            head(29,"v",rows*side/16,16,16,side);
            shr(1,r29.ud(6),r7.ud(1),lg(16/side));
            load(1,r240,block_2d(D16,16,side)|L1C_L3C,A64,r29);
        }else{
            head(29,"v",rows,16,16,R);
            mov(1,r29.ud(6),r7.ud(1));
            load(1,r216,block_2d(D16,16,16)|L1C_L3C,A64,r29);
        }
        head(30,"u",side,groups*width,32,16);
        mov(1,r30.ud(5),r7.ud(3));
        mov(1,r30.ud(7),0x10f0fu);
        load(1,r224,block_2d(D16,16,16,2)|vnni|L1C_L3C,A64,r30);
    }
    void branches(){
        if(!side)return;
        if(!(flags&2048))inputs();
        if(flags&16384){
            for(int i=0;i<8;i+=2)mov(32,GRF(216+i).ud(),0u);
            for(int i=0;i<16;i++)mov(side,GRF(216+i/2).uw(i%2*16)(1),
                                       GRF(240+i*side/32).uw(i*side%32)(1));
        }
        for(int i=0;i<32;i+=2)mov(32,GRF(160+i).ud(),0u);
        for(int j=0;j<2;j++)for(int i=0;i<16;i+=8){
            auto d=GRF(160+16*j+i);
            dpas(16,8,8,d.f(),d.f(),GRF(224+8*j).bf(),GRF(216+i/2).bf());
        }
    }
    void adjoints(){
        // T is dY divided by the group count, already rounded to BF16.
        // A holds BF16(dY*X), C holds the rounded sigmoid in FP32.
        for(int i=0;i<H;i++){
            if(!(flags&32768))mul(16,GRF(T+i).f(),GRF(T+i).f(),GRF(C+i).f());
            add(16,GRF(192+i).f(),-GRF(C+i).f(),1.f);
        }
        for(int i=0;i<H;i++)mov(16,GRF(192+i).bf(0)(1),GRF(192+i).f());
        for(int i=0;i<H;i++)mov(16,GRF(192+i).f(),GRF(192+i).bf(0)(1));
        if(flags&65536){
            for(int i=0;i<H;i++)mul(16,GRF(A+i).f(),GRF(X+i/2).bf(i%2*16)(1),GRF(192+i).f());
        }else for(int i=0;i<H;i++)mul(16,GRF(A+i).f(),GRF(A+i).bf(0)(1),GRF(192+i).f());
        for(int i=0;i<H;i++)mov(16,GRF(A+i).bf(0)(1),GRF(A+i).f());
        for(int i=0;i<H;i++)mul(16,GRF(A+i).f(),GRF(A+i).bf(0)(1),GRF(C+i).f());
        if(side){
            for(int i=0;i<H;i++)mov(16,GRF(160+i).bf(0)(1),GRF(160+i).f());
            for(int i=0;i<H;i++)mov(16,GRF(T+i).bf(0)(1),GRF(T+i).f());
            for(int i=0;i<H;i++)mov(16,GRF(T+i).f(),GRF(T+i).bf(0)(1));
            for(int i=0;i<H;i++)add(16,GRF(T+i).f(),GRF(T+i).f(),GRF(160+i).bf(0)(1));
        }
    }
    void back(){
        if(general&&(flags&2048))inputs();
        if(flags&65536){
            interleave();
            branches();
            if(!(flags&32768))for(int i=0;i<H;i++)
                mov(16,GRF(T+i).f(),GRF(T+H/2+i/2).bf(i%2*16)(1));
        }else{
            for(int j=0;j<S/16;j++)
                load(1,GRF(T+H/2+j*R/2),block_2d(D16,16,R)|L1C_L3C,A64,GRF(17+j));
            gemm();
            if(general)branches();
            if(flags&1024)for(int i=0;i<16;i+=2)mov(32,GRF(176+i).ud(),GRF(T+H/2+i).ud());
            for(int i=0;i<H;i++)
                mul(16,GRF(T+i).f(),GRF(T+H/2+i/2).bf(i%2*16)(1),general?((flags&8192)?1.f/groups:1.f):.25f);
            if(general&&(flags&8192)){
                // Match the explicit tensor division, including BF16 subnormals.
                for(int i=0;i<H;i++)mov(16,GRF(T+i).bf(0)(1),GRF(T+i).f());
                // XPU tensor division maps every NaN payload to 0xffc1.
                for(int i=0;i<H;i++){
                    auto t=GRF(T+i);
                    mov(16,t.f(),t.bf(0)(1));
                    shl(16,r239.ud(),t.ud(),1);
                    cmp(16|gt|f0[0],r239.ud(),uint32_t(0xff000000));
                    mov(16|f0[0],t.ud(),uint32_t(0xffc10000));
                }
            }
        }
        sigmoid();
        if(!(flags&65536)){
            for(int i=0;i<H;i++)mul(16,GRF(A+i).f(),GRF(X+i/2).bf(i%2*16)(1),GRF(T+i).f());
            for(int i=0;i<H;i++)mov(16,GRF(A+i).bf(0)(1),GRF(A+i).f());
        }
        for(int i=0;i<H;i++)mov(16,GRF(C+i).f(),GRF(C+i).bf(0)(1));
        if(general)adjoints();
        else {
        for(int i=0;i<H;i++){
            mul(16,GRF(A+i).f(),GRF(A+i).bf(0)(1),GRF(C+i).f());
            mul(16,GRF(T+i).f(),GRF(T+i).f(),GRF(C+i).f());
            add(16,GRF(C+i).f(),-GRF(C+i).f(),1.0f);
        }
        for(int i=0;i<H;i+=2)mul(32,GRF(A+i).f(),GRF(A+i).f(),GRF(C+i).f());
        }
        for(int j=0;j<S/16;j++){
            for(int i=j*R;i<(j+1)*R;i++){
                if(!(flags&32768))mov(16,GRF(X+i/2).bf(i%2*16)(1),GRF(T+i).f());
                mov(16,GRF(A+H+i/2).bf(i%2*16)(1),GRF(A+i).f());
            }
            if(flags&1024)delta(j);
            else if(!(flags&32768))store(1,block_2d(D16,16,R)|target(),A64,GRF(21+j),GRF(X+j*R/2));
            store(1,block_2d(D16,16,R)|target(),A64,GRF(25+j),GRF(A+H+j*R/2));
        }
    }
    Gate(int *v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        R=v[0];S=v[1];wm=v[2];wn=v[3];stage=v[4];bwd=v[5];flags=v[6];keep=v[7];grf=v[8];
        general=true;
        if((flags&65536)&&(!general||!bwd||!(flags&8192)))
            throw std::runtime_error("interleaved backward requires unscaled dY");
        if((flags&(3145728|131072))&&(!general||bwd||keep||stage!=4||R!=16||S!=32||!(flags&8)))
            throw std::runtime_error("invalid grouped load");
        if(general){
            rows=v[9];k=v[10];width=v[11];groups=v[12];side=v[13];
            if((flags&32768) && (!bwd||side))throw std::runtime_error("gate output contracted");
            if(rows<=0||rows>1048576||k<64||k>512||k%32||width<32||width>=65536||
                (groups!=2&&groups!=4)||side<0||side>16||(!bwd&&side)||
                ((flags&16384)&&side!=4&&side!=8)||
                (!(R==16&&S==32)&&!(!bwd&&R==32&&S==16&&stage==4))||grf!=256||keep||(flags&1024))
                throw std::runtime_error("bad gate geometry");
        }
        if((R!=8&&R!=16&&!(general&&R==32))||S<16||S>64||S%16||wm<1||wn<1||wm>32||wn>32||wm*wn>32||
           width%(S*wn)||rows%(R*wm)||stage<1||stage>4||(keep&&bwd)||(grf!=128&&grf!=256))
            throw std::runtime_error("geometry");
        H=R*S/16; C=((flags&131072)||R==32)?24:32;T=C+H;X=T+H;A=X+H/2;B=A+(keep?k/16:stage)*R/2;
        if((keep?B:A)+H>grf-4||B+stage*S/2>grf-4||(bwd&&A+H+H/2>grf-4))throw std::runtime_error("registers");
        if((flags&1024)&&(!bwd||R!=16||S!=32||grf!=256))
            throw std::runtime_error("unsupported delta configuration");
        externalName(general?(bwd?"arc_project_b":"arc_project_f"):(flags&1024)?"arc_gate_delta":bwd?"arc_gate_b":"arc_gate_f");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(grf);
        if(wm*wn>1)requireLocalID(1);
        requireWorkgroup(16*wm*wn);
        for(auto k:{"a","w","x","y","dx","dz"})
            newArgument(k,ExternalArgumentType::GlobalPtr);
        if(side)for(auto k:{"v","u"})newArgument(k,ExternalArgumentType::GlobalPtr);
        for(auto k:{"scratch","prof"})
            newArgument(k,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        // Match the reference Xe2 compiler's floating-point control (including subnormals).
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        setup();if(flags&131072)overlapped();else if(bwd)back();else fwd();epilogue();
    }
};
std::vector<uint8_t> generate_gate(int* cfg) {
    return Gate(cfg).getBinary();
}

// Xe2 two-tile short-K projection and ordered RMS gradients.
// A subgroup applies each 16x16 BF16 weight tile to two independent 8-row
// DPAS accumulators. 32 residue classes keep the scalar gradient order.
// Each group owns its entire RMS width. Each row retains its K order.
struct PairFold final:ELFCodeGenerator<HW::Xe2>{
    // r8..15 are 2D block headers in the projection. The two sets of
    // 12 column accumulators span r24..119 and r120..215. Registers
    // r216..227 accumulate dw in row order. The panel loaders alternate
    // two A blocks (r228..243). r16..23, r244..251 hold extra B operands.
    int K,H,G,Q,M,mode,cache;
    // issue 0 is the original schedule. 1 streams ordinary K-major weights.
    // 2/4 pack 64 columns per panel, 3/5 pack 128. 4/5 normalize NaNs
    // on the rounded BF16 words, 1/2/3 use pairs of FP32 registers.
    int issue,flow,stage,lookahead;
    bool joined;
    int branch;
    GRF bank(int pass,int q,int i=0){return GRF(24+96*pass+8*q+i);}
    GRF side(int pass,int q,int i=0){return bank(pass,q,4+i/2);}
    GRF xx(int pass,int q,int i=0){return side(1-pass,q,i);}
    GRF gain(int q){return GRF(9+q);}
    GRF accum(int q){return GRF(216+q);}
    Subregister slot(){return r7.ud(0);}
    Subregister group(){return r7.ud(1);}
    Subregister local(){return r7.ud(2);}
    Subregister col(){return r7.ud(3);}
    Subregister wide(){return r7.ud(4);}
    void head(GRF h,const char* name,int size,int rows,int cols,int height){
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mov(1,h.ud(2),size-1);
        mov(1,h.ud(3),rows-1);
        mov(1,h.ud(4),size-1);
        mov(1,h.ud(7),cols-1+((height-1)<<8));
    }
    void setup(){
        const int sw=(mode>>7)&7;

        add(1,r7.ud(6),r0.ud(1),0);
        shl(1,r7.ud(7),r0.ud(6),5);
        add(1,r7.ud(6),r7.ud(6),r7.ud(7));
        shr(1,group(),r7.ud(6),sw);
        and_(1,group(),group(),uint32_t(H/G-1));
        shr(1,slot(),r7.ud(6),H/G==4?2:1);
        if(sw){
            and_(1,slot(),slot(),uint32_t(0xffffffffu<<sw));
            and_(1,r7.ud(7),r7.ud(6),uint32_t((1<<sw)-1));
            add(1,slot(),slot(),r7.ud(7));
        }
        shr(1,local(),getLocalID(0).uw(0),4);
        mul(1,col(),group(),uint16_t(G));
        shl(1,r7.ud(6),local(),4);
        add(1,col(),col(),r7.ud(6));
        mul(1,wide(),slot(),uint16_t(H));
        add(1,wide(),wide(),col());
    }
    void base(GRF r,const char* name,int width,int height){
        head(r,name,2*width*32,M/32,16,height);
        mov(1,r.ud(6),r7.ud(10));
    }
    void panel(int off,int cols,bool tail){
        base(r8,"d",K,16);
        mul(1,r8.ud(5),slot(),uint16_t(K));
        // A packed row holds a pair of K elements for each column.
        const bool compact=this->issue>=2;
        const int logP=(this->issue&1)?3:2;
        const int lanes=16<<logP;
        if(compact)head(r9,"weight",lanes*4,(H/lanes)*(K/2),16,8);
        else head(r9,"weight",2*H,K,16,16);
        const int length=K/16*cols;
        // Freed GRFs hold streamed VNNI tiles.
        // On the first panel, both accumulator banks only use [0,cols).
        // The extra weight tiles fit in bank one above that interval. The
        // second panel needs those GRFs as destinations and keeps its ring.
        const int banks=tail?off:12-cols+lookahead;
        const int ring=banks+2;
        const int lead=(mode>>2)&1;
        const int depth=ring-lead;
        auto wt=[&](int j){
            if(j%ring>=banks){
                int n=j%ring-banks;
                return GRF(n==0?16:244);
            }
            if(!tail && cols+j%ring>=12)
                return bank(1,cols+(cols+j%ring-12));
            return tail?bank(1,j%ring):bank(0,cols+j%ring);
        };
        for(int q=0;q<cols;q++){
            auto h=GRF(9+q);
            if(q)mov(16,h.ud(),r9.ud());
            if(compact){
                shr(1,h.ud(6),col(),4+logP);
                and_(1,h.ud(5),col(),uint32_t(lanes-1));
                mul(1,h.ud(6),h.ud(6),uint16_t(K/2));
                add(1,h.ud(6),h.ud(6),(4*K*(off+q))>>logP);
            }else add(1,h.ud(5),col(),128*(off+q));
        }
        auto issue=[&](int j){
            int q=j%cols;
            auto h=GRF(9+q);
            if(compact){
                load(1,wt(j),block_2d(D32,16,8)|L1C_L3C,A64,h);
                add(1,h.ud(6),h.ud(6),8);
            }else{
                load(1,wt(j),block_2d(D16,16,16)|vnni|((cache&16)?L1UC_L3C:L1C_L3C),A64,h);
                add(1,h.ud(6),h.ud(6),16);
            }
        };
        constexpr int parts=2;
        auto a=[&](int j,int p=0){return GRF(228+8*(j%parts)+4*p);};
        auto fetch=[&](int j){
            if(j)add(1,r8.ud(5),r8.ud(5),16);
            load(1,a(j),block_2d(D16,16,16)|L1C_L3C,A64,r8);
        };
        fetch(0);
        for(int j=0;j<depth;j++)issue(j);
        for(int p=0;p<2;p++)for(int i=0;i<8*cols;i+=2)mov(32,bank(p,off,i).ud(),0u);
        for(int j=0;j<length;j++){
            int q=j%cols,t=j/cols;
            if(q==((flow&32)?0:cols/2) && t+1<K/16)fetch(t+1);
            for(int p=0;p<2;p++){
                GRF reg=bank(p,off+q);
                dpas(16,8,8,reg.f(),reg.f(),wt(j).bf(),a(t,p).bf());
            }
            if(j+depth<length)issue(j+depth);
            if(tail && (mode&3) && t==K/16-2*(mode&3)){
                for(int z=q;z<Q;z+=cols){
                    add(1,r15.ud(5),wide(),128*z);
                    load(1,null,block_2d(D16,16,8)|(stage?L1C_L3C:L1UC_L3C),A64,r15);
                }
            }
        }
        // This is the original BF16 rounding before the residual add.
        // After the first half, pack both rounded tiles in bank zero.
        // This frees bank one for the second panel's VNNI load ring.
        for(int q=off;q<off+cols;q++)for(int p=0;p<2;p++){
            for(int i=0;i<8;i++){
                GRF dest=(tail && !joined)?bank(p,q,i/2):bank(0,q,p*4+i/2);
                mov(16,dest.bf(i%2*16)(1),bank(p,q,i).f());
            }
        }
    }
    void both(){
        base(r15,"x",H,8);
        int split=Q/2;
        if(split>=Q || split>6 || split<3 || Q-split>6)throw std::runtime_error("bad split");
        panel(0,split,false);
        panel(split,Q-split,true);
        if(joined)return;
        for(int q=0;q<split;q++)for(int i=0;i<4;i+=2)
            mov(32,bank(1,q,i).ud(),bank(0,q,4+i).ud());
    }
    // Once the first panel has consumed X and emitted its output, its
    // two upper half-banks can already receive the next eight rows.
    bool nextSide(int p){return p && (mode&8);}
    bool nextX(int p){return p && (mode&16);}
    int overlap(){return (mode>>5&3)*2;}
    CacheSettingsLSC payload(int flag){
        if(!(mode&flag))return L1UC_L3C;
        switch(cache&3){
            case 1:return L1C_L3C;
            case 2:return L1S_L3UC;
            default:return L1S_L3C;
        }
    }
    CacheSettingsLSC outputHint(){
        switch(cache>>2&3){
            case 1:return L1UC_L3WB;
            case 2:return L1S_L3WB;
            case 3:return L1WT_L3WB;
            default:return L1WB_L3WB;
        }
    }
    void merge(int p){
        head(r8,"inv",4*32*(H/G),M/32,1,8);
        mul(1,r8.ud(5),slot(),uint16_t(H/G));
        add(1,r8.ud(5),r8.ud(5),group());
        mov(1,r8.ud(6),r7.ud(10));
        load(1,r21,block_2d(D32,1,8)|L1C_L3C,A64,r8);
        // After packing, each 8-GRF slot contains the rounded projection
        // in its low four GRFs. Place side and x in the unused upper halves
        // of the two banks. Skip can then overwrite a consumed projection.
        base(r8,"side",H,8);
        base(r23,"x",H,8);
        for(int q=0;q<Q;q++){
            add(1,r8.ud(5),wide(),128*q);
            if(!nextSide(p))load(1,side(p,q),block_2d(D16,16,8)|payload(2048),A64,r8);
            add(1,r23.ud(5),wide(),128*q);
            if(!nextX(p))load(1,xx(p,q),block_2d(D16,16,8)|payload(4096),A64,r23);
        }
        if(!p){
            head(r8,"w",4*H,1,16,1);
            for(int q=0;q<Q;q++){
                add(1,r8.ud(5),col(),128*q);
                load(1,gain(q),block_2d(D32,16,1)|L1C_L3C,A64,r8);
                add(16,gain(q).f(),gain(q).f(),1.f);
            }
        }
        for(int i=0;i<8;i+=2)mov(32,GRF(228+i).ud(),0u);
        base(r8,"skip",H,8);
        for(int q=0;q<Q;q++){
            for(int i=0;i<8;i++)add(16,GRF(236+i).f(),bank(p,q,i/2).bf(i%2*16)(1),side(p,q,i).bf(i%2*16)(1));
            add(1,r8.ud(5),wide(),128*q);
            load(1,bank(p,q),block_2d(D16,16,8)|payload(8192),A64,r8);
            for(int i=0;i<8;i++)mov(16,side(p,q,i).bf(i%2*16)(1),GRF(236+i).f());
            for(int i=0;i<8;i++)mul(16,GRF(236+i).f(),side(p,q,i).bf(i%2*16)(1),gain(q).f());
            for(int i=0;i<8;i++)mul(16,GRF(244+i).f(),xx(p,q,i).bf(i%2*16)(1),GRF(236+i).f());
            for(int i=0;i<8;i+=2)add(32,GRF(228+i).f(),GRF(228+i).f(),GRF(244+i).f());
        }
    }
    // Do only work independent of the SLM result before barrierwait.
    // The scale gradient is still accumulated in increasing row order.
    void scale(int p,int q){
        for(int i=0;i<8;i++)mul(16,GRF(228+i).f(),xx(p,q,i).bf(i%2*16)(1),r21.f(i));
        for(int i=0;i<8;i++)mul(16,GRF(228+i).f(),side(p,q,i).bf(i%2*16)(1),GRF(228+i).f());
        for(int i=0;i<8;i++)add(16,accum(q).f(),accum(q).f(),GRF(228+i).f());
    }
    void localTree(){
        for(int q=0;q<4;q++){
            mov(16,GRF(236+q).ud(),GRF(228+2*q).ud(0)(2));
            mov(16,GRF(240+q).ud(),GRF(228+2*q).ud(1)(2));
        }
        for(int q=0;q<2;q++){
            mov(16,GRF(228+q).ud(),GRF(236+2*q).ud(0)(2));
            mov(16,GRF(230+q).ud(),GRF(240+2*q).ud(0)(2));
            mov(16,GRF(232+q).ud(),GRF(236+2*q).ud(1)(2));
            mov(16,GRF(234+q).ud(),GRF(240+2*q).ud(1)(2));
        }
        add(32,r236.f(),r228.f(),r230.f());
        add(32,r236.f(),r236.f(),r232.f());
        add(32,r236.f(),r236.f(),r234.f());
        mov(16,r238.ud(),r236.ud(0)(2));
        mov(16,r239.ud(),r236.ud(1)(2));
        add(16,r240.f(),r238.f(),r239.f());
        mov(16,r241.ud(),r240.ud());
        mov(16,r242.ud(),r240.ud(0)(2));
        mov(16,r243.ud(),r240.ud(1)(2));
        add(16,r244.f(),r242.f(),r243.f());
    }
    void groupTree(){
        shl(1,r23.ud(0),r7.ud(10),6);
        add(1,r8.ud(0),r23.ud(0),256);
        load(1,r228,D32|V64T,SLM,r23);
        load(1,r232,D32|V64T,SLM,r8);
        for(int i=0;i<4;i++)add(16,GRF(236+i).f(),GRF(228+2*i).f(),GRF(229+2*i).f());
        add(16,r240.f(),r236.f(),r237.f());
        add(16,r241.f(),r238.f(),r239.f());
        add(16,r242.f(),r240.f(),r241.f());
        mul(16,r243.f(),r21.f(),r21.f());
        mul(16,r243.f(),r243.f(),r21.f());
        mul(16,r242.f(),r242.f(),-0.5f);
        mul(16,r242.f(),r242.f(),r243.f());
        mul(16,r22.f(),r242.f(),1.f/G);
    }
    void rowSum(int p){
        localTree();
        // A private 512-byte SLM stripe per 8-row pass avoids an extra
        // barrier. The lane tree is unchanged for every projection width.
        add(1,r23.ud(0),local(),r7.ud(10));
        shl(1,r23.ud(0),r23.ud(0),6);
        store(1,D32|V16T,SLM,r23,r244);
        slmfence(r248);fencewait();barriersignal(r249);
        for(int q=0;q<overlap();q++)scale(p,q);
        barrierwait();
        groupTree();
    }
    // Both 8-row DPAS results are already rounded in bank zero. Keep
    // all sixteen rows resident. The second bank starts as the side
    // input, then holds the rounded projection plus that input.
    // Regenerate the input gradient of the gated projection from the
    // compact operands. No contribution is reassociated across a rounding.
    void gateBlock(int off,int cols){
        base(r8,"gate_a",K,16);
        mul(1,r8.ud(5),slot(),uint16_t(K));
        head(r9,"gate_w",2*K,H,8,16);
        for(int q=0;q<cols;q++){
            GRF h(9+q);
            if(q)mov(16,h.ud(),r9.ud());
            add(1,h.ud(6),col(),128*(off+q));
        }
        auto c=[](int q,int i=0){return GRF(120+16*q+i);};
        // Three output columns leave r168..215 and r16..23 available
        // for seven independent B loads. The original four use r184..215.
        const int ring=issue?7:4;
        auto b=[=](int j){
            int i=j%ring;
            return GRF(i==6?16:(issue?168:184)+8*i);
        };
        auto a=[](int t,int p=0){return GRF(228+8*(t%2)+4*p);};
        auto fetchB=[&](int j){
            GRF h(9+j%cols);
            load(1,b(j),block_2d(D32,8,16)|transpose|L1C_L3C,A64,h);
            add(1,h.ud(5),h.ud(5),8);
        };
        auto fetchA=[&](int t){
            load(1,a(t),block_2d(D16,16,16)|L1C_L3C,A64,r8);
            add(1,r8.ud(5),r8.ud(5),16);
        };
        fetchA(0);
        for(int j=0;j<ring;j++)fetchB(j);
        for(int i=0;i<16*cols;i+=2)mov(32,c(0,i).ud(),0u);
        int length=K/16*cols;
        for(int j=0;j<length;j++){
            int t=j/cols, q=j%cols;
            if(q==0 && t+1<K/16)fetchA(t+1);
            for(int p=0;p<2;p++){
                GRF dest=c(q,8*p);
                InstructionModifier step=16;
                if((flow&2)&&!p)step|=Atomic;
                dpas(step,8,8,dest.f(),dest.f(),b(j).bf(),a(t,p).bf());
            }
            if(j+ring<length)fetchB(j+ring);
            if(issue && t==K/32){
                add(1,r15.ud(5),wide(),128*(off+q));
                load(1,null,block_2d(D16,16,16)|(stage?L1C_L3C:L1UC_L3C),A64,r15);
            }
        }
        // r184..199 holds the narrow V @ U tile. Its left input has
        // explicit zero padding. The 2D B read zero-fills missing rows.
        head(r8,"gate_u",2*H,branch,16,16);
        base(r9,"side",G,16);
        mul(1,r10.ud(0),slot(),uint16_t(G));
        shl(1,r10.ud(1),local(),4);
        add(1,r10.ud(0),r10.ud(0),r10.ud(1));
        // The main dot ring has retired. The narrower branch can load
        // weights ahead, alternating between r200..207 and r16..23.
        const bool pairU=stage || (flow&16);
        auto uBase=[&](int q){return pairU&&(q&1)?16:200;};
        auto uLoad=[&](int q){
            add(1,r8.ud(5),col(),128*(off+q));
            load(1,GRF(uBase(q)),block_2d(D16,16,16)|vnni|L1C_L3C,A64,r8);
        };
        auto start=[&](int q){
            for(int i=0;i<16;i++)mov(16,c(q,i).bf(0)(1),c(q,i).f());
            for(int i=0;i<16;i++)mul(16,c(q,i).f(),c(q,i).bf(0)(1),-1.4426950408889634f);
            for(int i=0;i<16;i++)exp(16,c(q,i).f(),c(q,i).f());
        };
        auto complete=[&](int q){
            for(int i=0;i<16;i+=2)add(32,c(q,i).f(),c(q,i).f(),1.0f);
            for(int i=0;i<16;i++)inv(16,c(q,i).f(),c(q,i).f());
            for(int i=0;i<16;i++)mov(16,c(q,i).bf(0)(1),c(q,i).f());
            for(int i=0;i<16;i++)mov(16,c(q,i).f(),c(q,i).bf(0)(1));
        };
        // For the staged path the previous 7-entry DPAS ring has retired.
        // Use r228..235, r168..175 and r176..183 for three independent
        // input tiles. r184..199 hold the narrow DPAS result, r200..207
        // and r16..23 alternate as its sources. No private spills.
        auto source=[&](int q){return stage && q ? 168+8*(q-1):228;};
        auto readSide=[&](int q){
            add(1,r9.ud(5),r10.ud(0),128*(off+q));
            load(1,GRF(source(q)),block_2d(D16,16,16)|L1C_L3C,A64,r9);
        };
        if(stage)for(int q=0;q<cols;q++)readSide(q);
        if(pairU)for(int q=0;q<std::min(2,cols);q++)uLoad(q);
        // Move independent columns ahead of exp and reciprocal consumers.
        // Keep the FP32 conversions on both sides of every BF16 boundary.
        if(stage)for(int q=0;q<cols;q++)start(q);
        if(stage)for(int q=0;q<cols;q++)complete(q);
        for(int q=0;q<cols;q++){
            int tile=off+q;
            if(!stage)readSide(q);
            if(!pairU)uLoad(q);
            if(!stage)start(q);
            for(int i=0;i<16;i+=2)mov(32,GRF(184+i).ud(),0u);
            for(int i=0;i<16;i+=8){
                GRF dest(184+i);
                InstructionModifier step=16;
                if((flow&4)&&!i)step|=Atomic;
                dpas(step,8,8,dest.f(),dest.f(),GRF(uBase(q)).bf(),GRF(244+i/2).bf());
            }
            if(pairU&&q+2<cols)uLoad(q+2);
            if(!stage)complete(q);
            for(int i=0;i<16;i++)mov(16,GRF(184+i).bf(0)(1),GRF(184+i).f());
            if(mode&1024){
                // Descending order preserves the unread BF16 input when
                // source(0) aliases the expanded FP32 destination.
                for(int i=15;i>=0;i--)
                    mul(16,GRF(228+i).f(),GRF(source(q)+i/2).bf(i%2*16)(1),1.f/(H/G));
                if(issue>=4){
                    // Drop the sign before the unsigned comparison. Infinity
                    // is exactly 0xff00 after the shift and remains unchanged.
                    for(int i=0;i<16;i++)
                        mov(16,GRF(228+i/2).bf(i%2*16)(1),GRF(228+i).f());
                    for(int i=0;i<8;i++){
                        GRF t(228+i);
                        shl(32,r208.uw(),t.uw(),uint16_t(1));
                        cmp(32|gt|f0[0],r208.uw(),uint16_t(0xff00));
                        mov(32|f0[0],t.uw(),uint16_t(0xffc1));
                    }
                    for(int i=0;i<16;i++)mul(16,c(q,i).f(),GRF(228+i/2).bf(i%2*16)(1),c(q,i).f());
                }else{
                    for(int i=0;i<16;i++)mov(16,GRF(228+i).bf(0)(1),GRF(228+i).f());
                    int span=issue?2:1;
                    for(int i=0;i<16;i+=span){
                        GRF t(228+i);
                        for(int j=0;j<span;j++)mov(16,GRF(228+i+j).f(),GRF(228+i+j).bf(0)(1));
                        int simd=16*span;
                        shl(simd,r208.ud(),t.ud(),1);
                        cmp(simd|gt|f0[0],r208.ud(),uint32_t(0xff000000));
                        mov(simd|f0[0],t.ud(),uint32_t(0xffc10000));
                    }
                    for(int i=0;i<16;i++)mul(16,c(q,i).f(),GRF(228+i).f(),c(q,i).f());
                }
            }else{
                for(int i=0;i<16;i++)mul(16,c(q,i).f(),GRF(228+i/2).bf(i%2*16)(1),c(q,i).f());
            }
            for(int i=0;i<16;i++)mov(16,c(q,i).bf(0)(1),c(q,i).f());
            if(issue){
                for(int i=0;i<16;i++)add(16,c(q,i).f(),c(q,i).bf(0)(1),GRF(184+i).bf(0)(1));
            }else{
                for(int i=0;i<16;i++)mov(16,c(q,i).f(),c(q,i).bf(0)(1));
                for(int i=0;i<16;i++)add(16,c(q,i).f(),c(q,i).f(),GRF(184+i).bf(0)(1));
            }
            for(int i=0;i<16;i++)mov(16,c(q,i).bf(0)(1),c(q,i).f());
            for(int i=0;i<16;i++)add(16,c(q,i).f(),bank(0,tile,i/2).bf(i%2*16)(1),c(q,i).bf(0)(1));
            for(int i=0;i<16;i++)mov(16,bank(0,tile,i/2).bf(i%2*16)(1),c(q,i).f());
        }
    }
    void replayGate(){
        mov(1,r7.ud(12),cr0.ud(0));
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        if(mode&16){
            if(branch!=4 && branch!=8)throw std::runtime_error("compact gate");
            head(r8,"gate_v",2*branch*32,M/32,branch,16);
            mov(1,r8.ud(6),r7.ud(10));
            mul(1,r8.ud(5),slot(),uint16_t(branch));
            load(1,r228,block_2d(D16,branch,16)|L1C_L3C,A64,r8);
            for(int i=0;i<8;i+=2)mov(32,GRF(244+i).ud(),0u);
            for(int i=0;i<16;i++)mov(branch,GRF(244+i/2).uw(i%2*16)(1),
                GRF(228+i*branch/32).uw(i*branch%32)(1));
        }else{
            base(r8,"gate_v",16,16);
            shl(1,r8.ud(5),slot(),4);
            load(1,r244,block_2d(D16,16,16)|L1C_L3C,A64,r8);
        }
        if(issue)base(r15,"x",H,16);
        int width=issue?3:4;
        for(int q=0;q<Q;q+=width){
            gateBlock(q,std::min(width,Q-q));
        }
        mov(1,cr0.ud(0),r7.ud(12));
    }
    void merge16(){
        if(branch)replayGate();
        head(r8,"inv",4*32*(H/G),M/32,1,16);
        mul(1,r8.ud(5),slot(),uint16_t(H/G));
        add(1,r8.ud(5),r8.ud(5),group());
        mov(1,r8.ud(6),r7.ud(10));
        load(1,r21,block_2d(D32,1,16)|L1C_L3C,A64,r8);
        if(!branch)base(r8,"side",H,16);
        if(!branch)for(int q=0;q<Q;q++){
            add(1,r8.ud(5),wide(),128*q);
            load(1,bank(1,q),block_2d(D16,16,16)|payload(2048),A64,r8);
        }
        head(r8,"w",4*H,1,16,1);
        for(int q=0;q<Q;q++){
            add(1,r8.ud(5),col(),128*q);
            load(1,gain(q),block_2d(D32,16,1)|L1C_L3C,A64,r8);
            add(16,gain(q).f(),gain(q).f(),1.f);
        }
        base(r8,"x",H,16);
        if(mode&8)base(r23,"skip",H,16);
        for(int q=0;q<Q;q++){
            if(!branch)for(int i=0;i<16;i++)
                add(16,GRF(228+i).f(),bank(0,q,i/2).bf(i%2*16)(1),bank(1,q,i/2).bf(i%2*16)(1));
            // No further projection reads for this q. Refill with X.
            add(1,r8.ud(5),wide(),128*q);
            load(1,bank(branch?1:0,q),block_2d(D16,16,16)|payload(4096),A64,r8);
            if(!branch)for(int i=0;i<16;i++)
                mov(16,bank(1,q,i/2).bf(i%2*16)(1),GRF(228+i).f());
            if(mode&8){
                add(1,r23.ud(5),wide(),128*q);
                load(1,null,block_2d(D16,16,16)|L1UC_L3C,A64,r23);
            }
        }
    }
    void dot16(){
        // Same ordered lane sums as two rowSum calls. Only change the
        // layout of independent rows sent to shared local memory.
        for(int p=0;p<2;p++){
            for(int i=0;i<8;i+=2)mov(32,GRF(228+i).ud(),0u);
            for(int q=0;q<Q;q++){
                for(int i=0;i<8;i++)mul(16,GRF(236+i).f(),bank(branch?0:1,q,4*p+i/2).bf(i%2*16)(1),gain(q).f());
                for(int i=0;i<8;i++)mul(16,GRF(244+i).f(),bank(branch?1:0,q,4*p+i/2).bf(i%2*16)(1),GRF(236+i).f());
                for(int i=0;i<8;i+=2)add(32,GRF(228+i).f(),GRF(228+i).f(),GRF(244+i).f());
            }
            localTree();
            // The final stage of localTree duplicates its eight answers.
            mov(8,r252.ud(8*p)(1),r244.ud(0)(1));
        }
        add(1,r23.ud(0),local(),r7.ud(10));
        shl(1,r23.ud(0),r23.ud(0),6);
        store(1,D32|V16T,SLM,r23,r252);
        slmfence(r253);fencewait();barriersignal(r254);
        // The first skip tile and the scale partials are independent of
        // the workgroup reduction. r244..251 survive the SLM loads.
        base(r255,"skip",H,16);
        add(1,r255.ud(5),wide(),0);
        load(1,pending(0),block_2d(D16,16,16)|payload(8192),A64,r255);
        for(int q=0;q<overlap();q++){
            for(int i=0;i<16;i++)mul(16,GRF(228+i).f(),bank(branch?1:0,q,i/2).bf(i%2*16)(1),r21.f(i));
            for(int i=0;i<16;i++)mul(16,GRF(228+i).f(),bank(branch?0:1,q,i/2).bf(i%2*16)(1),GRF(228+i).f());
            for(int i=0;i<16;i++)add(16,accum(q).f(),accum(q).f(),GRF(228+i).f());
        }
        barrierwait();
        groupTree();
        base(r23,"skip",H,16);
    }
    GRF pending(int q,int i=0){return GRF((q%2?228:244)+i/2);}
    void fetchSkip(int q){
        add(1,r23.ud(5),wide(),128*q);
        load(1,pending(q),block_2d(D16,16,16)|payload(8192),A64,r23);
    }
    void finish16(){
        base(r8,"out",H,16);
        fetchSkip(1);
        for(int q=0;q<Q;q++){
            for(int j=0;j<16;j+=4){
                for(int i=0;i<4;i++){
                    auto x=bank(branch?1:0,q,(i+j)/2).bf(i%2*16)(1);
                    auto s=bank(branch?0:1,q,(i+j)/2).bf(i%2*16)(1);
                    if(q>=overlap())mul(16,GRF(252+i).f(),x,r21.f(j+i));
                    mul(16,GRF(236+i).f(),x,2.0f);
                    mul(16,GRF(240+i).f(),s,gain(q).f());
                }
                for(int i=0;i<4;i++){
                    if(q>=overlap())mul(16,GRF(252+i).f(),bank(branch?0:1,q,(i+j)/2).bf(i%2*16)(1),GRF(252+i).f());
                    mul(16,GRF(236+i).f(),GRF(236+i).f(),r22.f(j+i));
                    mul(16,GRF(240+i).f(),GRF(240+i).f(),r21.f(j+i));
                }
                for(int i=0;i<4;i++){
                    if(q>=overlap())add(16,accum(q).f(),accum(q).f(),GRF(252+i).f());
                    add(16,GRF(240+i).f(),GRF(240+i).f(),GRF(236+i).f());
                }
                for(int i=0;i<4;i++)mov(16,GRF(240+i).bf(0)(1),GRF(240+i).f());
                for(int i=0;i<4;i++)add(16,GRF(240+i).f(),GRF(240+i).bf(0)(1),pending(q,j+i).bf(i%2*16)(1));
                for(int i=0;i<4;i++)mov(16,bank(branch?0:1,q,(j+i)/2).bf(i%2*16)(1),GRF(240+i).f());
            }
            if(q+2<Q)fetchSkip(q+2);
            add(1,r8.ud(5),wide(),128*q);
            store(1,block_2d(D16,16,16)|outputHint(),A64,r8,bank(branch?0:1,q));
        }
    }
    void finish(int p){
        base(r8,"out",H,8);
        if(!p && nextSide(1)){
            base(r23,"side",H,8);
            add(1,r23.ud(6),r23.ud(6),8);
        }
        if(!p && nextX(1)){
            base(r252,"x",H,8);
            add(1,r252.ud(6),r252.ud(6),8);
        }
        for(int q=0;q<Q;q++){
            for(int i=0;i<8;i++){
                if(q>=overlap())mul(16,GRF(244+i).f(),xx(p,q,i).bf(i%2*16)(1),r21.f(i));
                mul(16,GRF(236+i).f(),xx(p,q,i).bf(i%2*16)(1),2.0f);
                mul(16,GRF(228+i).f(),side(p,q,i).bf(i%2*16)(1),gain(q).f());
            }
            if(!p && nextSide(1)){
                add(1,r23.ud(5),wide(),128*q);
                load(1,side(1,q),block_2d(D16,16,8)|payload(2048),A64,r23);
            }
            for(int i=0;i<8;i++){
                if(q>=overlap())mul(16,GRF(244+i).f(),side(p,q,i).bf(i%2*16)(1),GRF(244+i).f());
                mul(16,GRF(236+i).f(),GRF(236+i).f(),r22.f(i));
                mul(16,GRF(228+i).f(),GRF(228+i).f(),r21.f(i));
            }
            for(int i=0;i<8;i++){
                if(q>=overlap())add(16,accum(q).f(),accum(q).f(),GRF(244+i).f());
                add(16,GRF(228+i).f(),GRF(228+i).f(),GRF(236+i).f());
            }
            for(int i=0;i<8;i++)mov(16,GRF(228+i).bf(0)(1),GRF(228+i).f());
            for(int i=0;i<8;i++)add(16,GRF(228+i).f(),GRF(228+i).bf(0)(1),bank(p,q,i/2).bf(i%2*16)(1));
            for(int i=0;i<8;i++)mov(16,side(p,q,i).bf(i%2*16)(1),GRF(228+i).f());
            add(1,r8.ud(5),wide(),128*q);
            store(1,block_2d(D16,16,8)|outputHint(),A64,r8,side(p,q));
            if(!p && nextX(1)){
                add(1,r252.ud(5),wide(),128*q);
                load(1,xx(1,q),block_2d(D16,16,8)|payload(4096),A64,r252);
            }
        }
    }
    PairFold(int k,int h,int g,int p,int rows,int strategy=0):ELFCodeGenerator(Product{ProductFamily::BMG,0}),K(k),H(h),G(g),Q(g/128),M(rows),mode(p&32767),cache((p>>18)&31),issue(strategy&7),flow((strategy>>3)&63),stage((strategy>>9)&1),lookahead(strategy>>10),joined(((p>>15)&7)==6),branch((p>>23)&31){
        // Bits 1 and 2 chain DPAS instructions, bit 4 alternates U loads,
        // bit 5 starts the next A load in the first column.
        if(lookahead && (lookahead!=2 || !issue || Q/2+lookahead>12))
            throw std::runtime_error("weight prefetch distance");
        if(stage<0 || stage>1 || (stage && !issue))throw std::runtime_error("gate stage");
        if(flow && ((flow!=16 && flow!=32 && flow!=48 && flow!=52 && flow!=54) || issue<1))throw std::runtime_error("fold stream");
        if(issue<0 || issue>5 || (issue && (!joined || !branch || !(mode&1024) || !(mode&16))))
            throw std::runtime_error("incompatible gate schedule");
        if(p>>28)throw std::runtime_error("invalid gate mode");
        if(branch && (!joined||branch>16))throw std::runtime_error("bad gate width");
        if(M<512 || M>1024 || M%512 || K%32 || K<160 || K>256 || G%128 || G<768 || G>1536 || H%G || H>16384 || (H/G!=4 && H/G!=2))
            throw std::runtime_error("bad shape");
        if(p<0 || ((p>>15==3)?(mode&~((7<<11)|128|7)):((((p>>15)&7)!=5 && !joined) || ((mode>>7)&7)>5 || cache>31)) || (mode&2)==0)throw std::runtime_error("bad schedule");
        externalName("arc_fold_pair");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(256);
        requireLocalID(1);requireWorkgroup(128);
        requireSLM(512*(M/256));requireBarrier();
        for(auto key:{"d","weight","x","w","inv","side","skip","out","dw"})
            newArgument(key,ExternalArgumentType::GlobalPtr);
        if(branch)for(auto key:{"gate_a","gate_w","gate_v","gate_u"})
            newArgument(key,ExternalArgumentType::GlobalPtr);
        for(auto key:{"scratch","prof"})newArgument(key,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        for(int q=0;q<Q;q++)mov(16,accum(q).ud(),0u);
        mov(1,r7.ud(10),0u);
        setup();
        Label loop;
        mark(loop);
        both();
        if(joined){
            merge16();dot16();finish16();
            add(1,r7.ud(10),r7.ud(10),16);
        }else for(int i=0;i<2;i++){
            merge(i);rowSum(i);finish(i);
            add(1,r7.ud(10),r7.ud(10),8);
        }
        if(M>512){
            cmp(1|ne|f0[0],r7.ud(10),uint32_t(M/32));
            jmpi(1|f0[0],loop);
        }
        head(r8,"dw",4*H,32,16,1);
        mov(1,r8.ud(6),slot());
        for(int q=0;q<Q;q++){
            add(1,r8.ud(5),col(),128*q);
            store(1,block_2d(D32,16,1)|L1WB_L3WB,A64,r8,accum(q));
        }
        epilogue();
    }
};

std::vector<uint8_t> generate_fold(int k,int h,int g,int rows,int side) {
    // Retain only the intermediate gate adjoint when both projections
    // are private to the same norm. Read its companion from 128-wide panels.
    if(side==4) {
        int policy=(side<<23)|(1<<18)|(6<<15)|0x3c12;
        return PairFold(k,h,g,policy,rows,3|(1<<9)|(2<<10)).getBinary();
    }
    return PairFold(k,h,g,(3<<15)|0x3886,rows).getBinary();
}
