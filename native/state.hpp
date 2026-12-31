// Register-resident 64-token recurrence. The first XMX contraction emits
// eight value features for sixteen time steps. The second one updates the
// same eight columns of the FP32 state. No inter-subgroup reduction.
#pragma once
#include <cmath>

struct RecurrentState final : ELFCodeGenerator<HW::Xe2> {
    bool rev;
    int T,L,H,V,D;
    int sign() const {return rev?-1:1;}
    void surface(GRF h,const char* name,int bytes,int rows,int w,int height) {
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mov(1,h.ud(2),uint32_t(bytes-1));
        mov(1,h.ud(3),uint32_t(rows-1));
        mov(1,h.ud(4),uint32_t(bytes-1));
        mov(1,h.ud(7),uint32_t(w-1+((height-1)<<8)));
    }
    void setup() {
        // X = value band, Y = value head, Z = independent sequence.
        auto chunk=r7.ud(0),z=r7.ud(1),col=r7.ud(2),key=r7.ud(3);
        mul(1,chunk,r0.ud(7),uint16_t(L/64));
        if(rev)add(1,chunk,chunk,L/64-1);
        mul(1,z,chunk,uint16_t(V));
        add(1,z,z,r0.ud(6));
        shl(1,col,r0.ud(1),3);
        int shift=0;
        while((1<<shift)<V/H)shift++;
        shr(1,key,r0.ud(6),uint16_t(shift));
        mul(1,key,key,uint16_t(D));
        // K is time-major. W has one contiguous surface per head and chunk.
        surface(r8,"k",2*H*D,T,rev?8:16,16);
        surface(r9,"w",2*D,T*V,rev?16:8,16);
        surface(r10,"v",2*V*D,T,4,16);
        if(rev)surface(r12,"src",4*D,T*V/64*D,8,16);
        shl(1,r8.ud(6),chunk,6);
        shl(1,r9.ud(6),z,6);
        mov(1,r10.ud(6),r8.ud(6));
        if(rev) {
            mov(1,r12.ud(5),col);
            mul(1,r12.ud(6),z,uint16_t(D));
        }
        mul(1,r7.ud(4),r0.ud(6),uint16_t(D));
        add(1,r7.ud(4),r7.ud(4),col);
        shr(1,r10.ud(5),r7.ud(4),1);
        shl(1,r7.ud(5),z,8);
        add(1,r11.uq(0),getArgument("g"),r7.ud(5));
        // Two independent scatter addresses for history and output.
        mul(1,r7.ud(5),z,uint16_t(D*D*2));
        shl(1,r7.ud(6),col,1);
        add(1,r7.ud(5),r7.ud(5),r7.ud(6));
        add(1,r13.uq(0),getArgument("history"),r7.ud(5));
        mul(1,r7.ud(5),r8.ud(6),uint32_t(V*D*2));
        shl(1,r7.ud(6),r7.ud(4),1);
        add(1,r7.ud(5),r7.ud(5),r7.ud(6));
        add(1,r14.uq(0),getArgument("out"),r7.ud(5));
        mov(8,r15.uw(0)(1),Immediate::uv(0,1,2,3,4,5,6,7));
        mov(8,r15.uw(8)(1),Immediate::uv(8,9,10,11,12,13,14,15));
        mul(16,r16.ud(0)(2),r15.uw(0)(1),uint16_t(2*D));
        mul(16,r18.ud(0)(2),r15.uw(0)(1),uint16_t(2*V*D));
        mov(1,r7.d(7),L/64);
        if(rev)mov(1,r7.f(8),float(1./std::sqrt(double(D))));
        for(int i=0;i<D/2;i+=2)mov(32,GRF(32+i).f(),0.f);
    }
    void scatter(GRF dst,int base) {
        for(int i=0;i<8;i++)
            mov(16,GRF(240+i/2).uw(i%2)(2),GRF(base+i/2).uw((i%2)*16)(1));
        store(16,D32|V4|L1WB_L3WB,A64,dst,r240);
    }
    void first(int i) {
        GRF h=rev?r8:r9;
        if(rev) {
            shr(1,h.ud(5),r7.ud(3),1);
            if(i)add(1,h.ud(5),h.ud(5),8*i);
        } else mov(1,h.ud(5),8*i);
        for(int j=0;j<4;j++){
            load(1,GRF(160+32*(i%2)+j*8),block_2d(D32,8,16)|transpose|L1C_L3C,A64,h);
            if(j!=3)add(1,h.ud(6),h.ud(6),16);
        }
        add(1,h.ud(6),h.ud(6),-48);
    }
    void second(int i) {
        GRF h=rev?r9:r8;
        if(rev)mov(1,h.ud(5),16*i);
        else add(1,h.ud(5),r7.ud(3),16*i);
        for(int j=0;j<4;j++){
            load(1,GRF(160+32*(i%2)+j*8),block_2d(D16,16,16)|vnni|L1C_L3C,A64,h);
            if(j!=3)add(1,h.ud(6),h.ud(6),16);
        }
        add(1,h.ud(6),h.ud(6),-48);
    }
    void emit() {
        setup();
        Label again,done;
        auto inputs=[&] {
            load(1,r248,D32|V64T|L1C_L3C,A64,r11);
            for(int i=0;i<4;i++){
                load(1,GRF(224+4*i),block_2d(D32,4,16)|transpose|L1C_L3C,A64,r10);
                add(1,r10.ud(6),r10.ud(6),16);
            }
            if(rev)add(1,r10.ud(6),r10.ud(6),-128);
        };
        inputs();
        first(0);
        mark(again);
        add(16,r20.uq(),r13.uq(0),r16.ud(0)(2));
        add(16,r22.uq(),r14.uq(0),r18.ud(0)(2));
        exp(16,r252.f(),r251.f(15));
        for(int j=0;j<4;j++){
            add(16,GRF(24+j).f(),r251.f(15),-GRF(248+j).f());
            exp(16,GRF(24+j).f(),GRF(24+j).f());
        }
        for(int i=0;i<D/16;i++){
            int a=128+4*i;
            // The last panel always occupies the odd register bank.
            if(i+1<D/16)first(i+1);
            else second(0);
            for(int j=0;j<8;j++)mov(16,GRF(a+j/2).bf(j%2*16)(1),GRF(32+i*8+j).f());
            for(int j=0;j<4;j++){
                GRF c(96+8*j);
                dpas(16,8,8,c.f(),i?c.f():null.f(),GRF(160+32*(i%2)+j*8).bf(),GRF(a).bf());
            }
            scatter(r20,a);
            if(i+1<D/16)add(16,r20.uq(),r20.uq(),16*D*2);
        }
        for(int i=0;i<4;i++){
            for(int j=0;j<8;j++) {
                GRF p(96+i*8+j),temp(128+j);
                if(j%2)and_(16,temp.ud(),GRF(224+4*i+j/2).ud(),0xffff0000u);
                else shl(16,temp.ud(),GRF(224+4*i+j/2).ud(),16);
                if(rev)mad(16,p.f(),temp.f(),p.f(),GRF(24+i).f());
                else add(16,p.f(),temp.f(),-p.f());
                mov(16,GRF(240+j/2).bf(j%2)(2),p.f());
            }
            store(16,D32|V4|L1WB_L3WB,A64,r22,r240);
            if(i<3)add(16,r22.uq(),r22.uq(),16*V*D*2);
        }
        add(1|ze|f0[0],r7.d(7),r7.d(7),-1);
        jmpi(1|f0[0],done);
        // The value and gate registers are now dead. Fetch the next
        // chunk only after checking the sequence boundary.
        add(1,r11.uq(0),r11.uq(0),sign()*V*256);
        inputs();
        if(rev)add(1,r8.ud(6),r8.ud(6),sign()*64);
        else add(1,r9.ud(6),r9.ud(6),sign()*64*V);
        // Reuse retired dot-product registers as a four-entry source queue.
        auto source_tile=[&](int i) {
            load(1,GRF(96+(i%4)*8),block_2d(D32,8,16)|transpose|L1C_L3C,A64,r12);
            add(1,r12.ud(6),r12.ud(6),16);
        };
        for(int i=0;i<4;i++){
            for(int j=0;j<8;j++){
                GRF p(96+i*8+j);
                if(!rev)mul(16,p.f(),p.f(),GRF(24+i).f());
                mov(16,GRF(128+4*i+j/2).bf(j%2*16)(1),rev?-p.f():p.f());
            }
            if(rev)source_tile(i);
        }
        for(int i=0;i<D/16;i++){
            GRF c(32+i*8);
            if(i+1<D/16)second(i+1);
            else first(0);
            for(int j=0;j<8;j++){
                GRF x(32+i*8+j);
                mul(16,x.f(),x.f(),r252.f());
            }
            for(int j=0;j<4;j++)
                dpas(16,8,8,c.f(),c.f(),GRF(160+32*(i%2)+8*j).bf(),GRF(128+4*j).bf());
            if(rev)for(int j=0;j<8;j++){
                GRF x(32+i*8+j);
                mad(16,x.f(),x.f(),r7.f(8),GRF(96+(i%4)*8+j).f());
            }
            if(rev && i+4<D/16)source_tile(i+4);
        }
        if(rev)add(1,r12.ud(6),r12.ud(6),-(V+1)*D);
        if(rev)add(1,r9.ud(6),r9.ud(6),sign()*64*V);
        else add(1,r8.ud(6),r8.ud(6),sign()*64);
        add(1,r13.uq(0),r13.uq(0),sign()*V*D*D*2);
        add(1,r14.uq(0),r14.uq(0),sign()*V*64*D*2);
        jmpi(1,again);
        mark(done);
    }
    RecurrentState(bool rev,int t,int l,int h,int v,int d)
        :ELFCodeGenerator(Product{ProductFamily::BMG,0}),rev(rev),T(t),L(l),H(h),V(v),D(d) {
        externalName("arc_state");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"k","w","v","g","history","out","src","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        emit();
        epilogue();
    }
};
std::vector<uint8_t> generate_state(bool rev,int t,int l,int h,int v,int d) {
    return RecurrentState(rev,t,l,h,v,d).getBinary();
}
