// Emit a token-major output tile directly from the stored state and
// the intra-block values. The scale stays between the two DPAS chains.
struct BlockOutput final:ELFCodeGenerator<HW::Xe2>{
    int T,H,V,D;
    void surface(GRF h,const char* name,int pitch,int height,int w,int rows) {
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mov(1,h.ud(2),uint32_t(pitch-1));
        mov(1,h.ud(3),uint32_t(height-1));
        mov(1,h.ud(4),uint32_t(pitch-1));
        mov(1,h.ud(7),uint32_t((rows-1)*256+w-1));
    }
    BlockOutput(int t,int h,int v,int d)
        :ELFCodeGenerator(Product{ProductFamily::BMG,0}),T(t),H(h),V(v),D(d){
        externalName("arc_output");requireSIMD(16);requireDPAS();
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"q","h","prefix","scores","values","out","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto time=r7.ud(0),col=r7.ud(1),z=r7.ud(2),base=r7.ud(3),head=r0.ud(7);
        int shift=0;while((1<<shift)<V/H)shift++;
        shl(1,time,r0.ud(6),4);
        and_(1,base,time,~63u);
        shr(1,z,time,6);
        mul(1,z,z,uint16_t(V));add(1,z,z,head);
        shl(1,col,r0.ud(1),5);
        shl(1,r7.ud(4),z,8);
        and_(1,r7.ud(5),time,63u);
        shl(1,r7.ud(5),r7.ud(5),2);
        add(1,r7.ud(4),r7.ud(4),r7.ud(5));
        add(1,r13.uq(0),getArgument("prefix"),r7.ud(4));
        load(1,r14,D32|V16T|L1C_L3C,A64,r13);
        surface(r8,"q",H*D*2,T,16,16);
        shr(1,r8.ud(5),head,uint16_t(shift));
        mul(1,r8.ud(5),r8.ud(5),uint16_t(D));
        mov(1,r8.ud(6),time);
        surface(r9,"h",D*2,T*V/64*D,16,16);
        mov(1,r9.ud(5),col);
        mul(1,r9.ud(6),z,uint16_t(D));
        mov(1,r9.ud(7),0x10f0fu);
        surface(r10,"scores",V*128,T,16,16);
        shl(1,r10.ud(5),head,6);
        mov(1,r10.ud(6),time);
        surface(r11,"values",V*D*2,T,16,16);
        mul(1,r11.ud(5),head,uint16_t(D));add(1,r11.ud(5),r11.ud(5),col);
        mov(1,r11.ud(6),base);
        mov(16,r12.ud(),r11.ud());mov(1,r12.uq(0),getArgument("out"));
        mov(1,r12.ud(6),time);mov(1,r11.ud(7),0x10f0fu);
        const int steps=D/16;
        auto fetch=[&](int i) {
            bool late=i>=steps;
            int slot=32+(i%6)*24;
            GRF a(late?10:8),b(late?11:9);
            load(1,GRF(slot),block_2d(D16,16,16)|L1C_L3C,A64,a);
            load(1,GRF(slot+8),block_2d(D16,16,16,2)|vnni|L1C_L3C,A64,b);
            add(1,a.ud(5),a.ud(5),16);add(1,b.ud(6),b.ud(6),16);
        };
        for(int i=0;i<6;i++)fetch(i);
        exp(16,r14.f(),r14.f());
        for(int i=0;i<steps+4;i++){
            if(i==steps){
                for(int j=0;j<32;j++)mul(16,GRF(176+j).f(),GRF(176+j).f(),r14.f(j%16));
                for(int j=0;j<32;j+=2)mul(32,GRF(176+j).f(),GRF(176+j).f(),float(1./std::sqrt(double(D))));
            }
            int slot=32+(i%6)*24;
            for(int c=0;c<2;c++)for(int p=0;p<2;p++){
                GRF acc(176+c*16+p*8);
                dpas(16,8,8,acc.f(),i?acc.f():null.f(),GRF(slot+8+c*8).bf(),GRF(slot+p*4).bf());
            }
            if(i+6<steps+4)fetch(i+6);
        }
        for(int c=0;c<2;c++){
            for(int j=0;j<16;j++)mov(16,GRF(16+8*c+j/2).bf(j%2*16)(1),GRF(176+c*16+j).f());
            store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r12,GRF(16+8*c));
            if(!c)add(1,r12.ud(5),r12.ud(5),16);
        }
        epilogue();
    }
};
std::vector<uint8_t> generate_output(int t,int h,int v,int d) {
    return BlockOutput(t,h,v,d).getBinary();
}
