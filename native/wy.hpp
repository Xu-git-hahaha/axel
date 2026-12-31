// One subgroup reuses the scaled K/V vectors across all 64 output rows.
// Keep both BF16 rounding boundaries before feeding the paired DPAS chains.
struct BlockWY final : ELFCodeGenerator<HW::Xe2> {
    int T,H,V,D;
    void surface(GRF h,const char* name,int pitch,int height,int w,int rows) {
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mov(1,h.ud(2),uint32_t(pitch-1));
        mov(1,h.ud(3),uint32_t(height-1));
        mov(1,h.ud(4),uint32_t(pitch-1));
        mov(1,h.ud(7),uint32_t((rows-1)*256+w-1));
    }
    BlockWY(int t,int h,int v,int d,bool packed)
        : ELFCodeGenerator(Product{ProductFamily::BMG,0}),T(t),H(h),V(v),D(d) {
        externalName("arc_wy");requireSIMD(16);requireDPAS();
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"a","k","v","beta","prefix","w","u","scaled","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto time=r7.ud(0),chunk=r0.ud(6),z=r7.ud(2),col=r7.ud(3),x=r7.ud(4);
        auto key=r7.ud(5),head=r0.ud(7);
        shl(1,time,chunk,6);
        int shift=0;while((1<<shift)<V/H)shift++;
        mul(1,z,chunk,uint16_t(V));
        add(1,z,z,head);
        shl(1,col,r0.ud(1),4);
        mul(1,x,head,uint16_t(D));
        shr(1,key,head,uint16_t(shift));
        mul(1,key,key,uint16_t(D));
        add(1,key,key,col);
        add(1,x,x,col);
        shl(1,r7.ud(8),z,8);
        add(1,r23.uq(0),getArgument("prefix"),r7.ud(8));
        load(1,r24,D32|V64T|L1C_L3C,A64,r23);
        mul(1,r7.ud(8),time,uint16_t(V));
        add(1,r7.ud(8),r7.ud(8),head);
        shl(1,r7.ud(8),r7.ud(8),1);
        add(1,r23.uq(0),getArgument("beta"),r7.ud(8));
        mov(8,r15.uw(0)(1),Immediate::uv(0,1,2,3,4,5,6,7));
        mov(8,r15.uw(8)(1),Immediate::uv(8,9,10,11,12,13,14,15));
        mul(16,r16.ud(0)(2),r15.uw(0)(1),uint16_t(2*V));
        for(int j=0;j<4;j++){
            add(16,r18.uq(),r23.uq(0),r16.ud(0)(2));
            load(16,GRF(28+j),D16U32|L1C_L3C,A64,r18);
            add(1,r23.uq(0),r23.uq(0),32*V);
        }
        surface(r8,"a",V*128,T,16,16);
        shl(1,r8.ud(5),head,6);
        surface(r9,"k",2*H*D,T,16,16);
        mov(1,r9.ud(5),key);
        mov(1,r9.ud(6),time);
        surface(r10,"v",2*V*D,T,16,16);
        mov(1,r10.ud(5),x);
        mov(1,r10.ud(6),time);
        mov(16,r11.ud(),r10.ud());
        mov(1,r11.uq(0),getArgument("u"));
        if(packed) {
            // Keep the output tight. Read values at the end of each QKV row.
            surface(r10,"v",2*(2*H+V)*D,T,16,16);
            add(1,r10.ud(5),x,2*H*D);
            mov(1,r10.ud(6),time);
        }
        for(int j=0;j<4;j++){
            load(1,GRF(32+16*j),block_2d(D16,16,16)|L1C_L3C,A64,r9);
            load(1,GRF(40+16*j),block_2d(D16,16,16)|L1C_L3C,A64,r10);
            add(1,r9.ud(6),r9.ud(6),16);
            add(1,r10.ud(6),r10.ud(6),16);
        }
        surface(r12,"w",D*2,T*V,16,16);
        mov(1,r12.ud(5),col);
        shl(1,r12.ud(6),z,6);
        surface(r13,"scaled",64,T*V*D/32,16,8);
        mul(1,r13.ud(6),z,uint16_t(2*D));
        shr(1,r7.ud(9),col,1);
        add(1,r13.ud(6),r13.ud(6),r7.ud(9));
        for(int j=0;j<4;j++) {
            exp(16,GRF(24+j).f(),GRF(24+j).f());
            shl(16,GRF(28+j).ud(),GRF(28+j).ud(),16);
        }
        for(int j=0;j<4;j++) {
            mov(1,r8.ud(6),time);
            int in=32+16*j;
            for(int a=0;a<4;a++){
                load(1,GRF(224+8*a),block_2d(D16,16,16)|L1C_L3C,A64,r8);
                add(1,r8.ud(6),r8.ud(6),16);
            }
            add(1,r8.ud(5),r8.ud(5),16);
            for(int i=0;i<16;i+=2){
                for(int u=0;u<2;u++)for(int p=0;p<2;p++)
                    mul(16,GRF(14+2*u+p).f(),GRF(in+8*u+i/2).bf(16*p)(1),GRF(28+j).f(i+p));
                for(int u=0;u<4;u++)mov(16,GRF(18+u).bf(0)(1),GRF(14+u).f());
                for(int u=0;u<2;u++)for(int p=0;p<2;p++)
                    mov(16,GRF(in+8*u+i/2).uw(p)(2),GRF(18+2*u+p).uw(0)(1));
            }
            store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r13,GRF(in));
            add(1,r13.ud(6),r13.ud(6),D/2);
            for(int i=0;i<16;i+=2) {
                for(int p=0;p<2;p++)mov(16,GRF(14+p).uw(0)(1),GRF(in+i/2).uw(p)(2));
                for(int p=0;p<2;p++)mul(16,GRF(16+p).f(),GRF(14+p).bf(0)(1),GRF(24+j).f(i+p));
                for(int p=0;p<2;p++)mov(16,GRF(18+p).bf(0)(1),GRF(16+p).f());
                for(int p=0;p<2;p++)mov(16,GRF(in+i/2).uw(p)(2),GRF(18+p).uw(0)(1));
            }
            for(int a=0;a<8;a++)for(int u=0;u<2;u++){
                GRF acc(96+64*u+a*8);
                dpas(16,8,8,acc.f(),j?acc.f():null.f(),GRF(in+8*u).bf(),GRF(224+4*a).bf());
            }
        }
        for(int a=0;a<4;a++)for(int u=0;u<2;u++) {
            int out=32+16*a+8*u;
            for(int i=0;i<16;i++)mov(16,GRF(out+i/2).bf(i%2*16)(1),GRF(96+64*u+a*16+i).f());
            GRF header(12-u);
            store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,header,GRF(out));
            add(1,header.ud(6),header.ud(6),16);
        }
        epilogue();
    }
};
std::vector<uint8_t> generate_wy(int t,int h,int v,int d,bool packed) {
    return BlockWY(t,h,v,d,packed).getBinary();
}
