// Contract the scaled queries with the upstream values in 16 x 32 tiles.
// The source has the same TF32 conversion and ordered eight-term DPAS
// sequence as the fallback. Each upstream BF16 is exactly representable.
struct StateSource final : ELFCodeGenerator<HW::Xe2> {
    void surface(GRF r,const char* key,int pitch,int height,int w,int rows,int count=1) {
        mov(16,r.ud(),0u);
        mov(1,r.uq(0),getArgument(key));
        mov(1,r.ud(2),uint32_t(pitch-1));
        mov(1,r.ud(3),uint32_t(height-1));
        mov(1,r.ud(4),uint32_t(pitch-1));
        mov(1,r.ud(7),uint32_t(w-1+256*(rows-1)+65536*(count-1)));
    }
    StateSource(int t,int h,int v,int d):ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        externalName("arc_source");requireSIMD(16);requireDPAS();
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"q","g","dy","out","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto chunk=r7.ud(0),z=r7.ud(1),row=r7.ud(2),col=r7.ud(3),head=r0.ud(7);
        int shift=0;while((1<<shift)<v/h)shift++;
        shr(1,chunk,r0.ud(6),uint16_t(d==128?3:2));
        mul(1,z,chunk,uint16_t(v));add(1,z,z,head);
        shl(1,r7.ud(4),z,8);
        add(1,r11.uq(0),getArgument("g"),r7.ud(4));
        load(1,r12,D32|V64T|L1C_L3C,A64,r11);
        and_(1,row,r0.ud(6),uint32_t(d/16-1));shl(1,row,row,4);
        shl(1,col,r0.ud(1),5);
        surface(r8,"q",2*h*d,t,8,16);
        shr(1,r8.ud(5),head,uint16_t(shift));
        mul(1,r8.ud(5),r8.ud(5),uint16_t(d));
        add(1,r8.ud(5),r8.ud(5),row);
        shr(1,r8.ud(5),r8.ud(5),1);
        shl(1,r8.ud(6),chunk,6);
        surface(r9,"dy",2*v*d,t,16,16,2);
        mul(1,r9.ud(5),head,uint16_t(d));
        add(1,r9.ud(5),r9.ud(5),col);
        mov(1,r9.ud(6),r8.ud(6));
        for(int i=0;i<4;i++) {
            load(1,GRF(32+24*i),block_2d(D32,8,16)|transpose|L1C_L3C,A64,r8);
            load(1,GRF(40+24*i),block_2d(D16,16,16,2)|L1C_L3C,A64,r9);
            add(1,r8.ud(6),r8.ud(6),16);add(1,r9.ud(6),r9.ud(6),16);
        }
        surface(r10,"out",4*d,t*v/64*d,16,8);
        mul(1,r10.ud(6),z,uint16_t(d));
        add(1,r10.ud(6),r10.ud(6),row);
        mov(1,r10.ud(5),col);
        for(int i=0;i<4;i++)exp(16,GRF(12+i).f(),GRF(12+i).f());
        for(int i=0;i<8;i++){
            mov(8,GRF(16+i).ud(0)(1),GRF(12+i/2).ud(i%2*8)(1));
            mov(8,GRF(16+i).ud(8)(1),GRF(12+i/2).ud(i%2*8)(1));
        }
        for(int i=0;i<8;i++){
            int base=32+24*(i/2),a=160+24*(i%2),b=a+8;
            for(int j=0;j<8;j++){
                auto src=GRF(base+j);
                if(!(i%2)) {
                    mov(16,GRF(224+j).uw(0)(1),src.uw(0)(2));
                    mov(16,GRF(224+j).uw(16)(1),src.uw(1)(2));
                }
                mov(4,GRF(208+j).ud(0)(1),GRF(224+j).ud((i%2)*4)(1));
                mov(4,GRF(208+j).ud(4)(1),GRF(224+j).ud((i%2)*4+8)(1));
            }
            for(int j=0;j<8;j++)mul(16,GRF(a+j).f(),GRF(208+j).bf(0)(1),GRF(16+i).f());
            for(int j=0;j<16;j++)
                mov(16,GRF(b+j).f(),GRF(base+8+j/8*8+(i%2)*4+j%8/2).bf(j%2*16)(1));
            for(int j=0;j<8;j++)mov(16,GRF(216+j).tf32(),GRF(a+j).f());
            for(int j=0;j<2;j++)for(int k=0;k<2;k++) {
                GRF c(128+16*j+8*k);
                dpas(16,8,8,c.f(),i?c.f():null.f(),GRF(b+8*j).tf32(),GRF(216+4*k).tf32());
            }
        }
        for(int j=0;j<2;j++){
            store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r10,GRF(128+16*j));
            add(1,r10.ud(6),r10.ud(6),8);
            store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r10,GRF(136+16*j));
            add(1,r10.ud(6),r10.ud(6),-8);
            add(1,r10.ud(5),r10.ud(5),16);
        }
        epilogue();
    }
};
std::vector<uint8_t> generate_source(int t,int h,int v,int d) {
    return StateSource(t,h,v,d).getBinary();
}
