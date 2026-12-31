// Lossless AdamW state. The 16 lanes own a contiguous block of 128
// parameters. A negative tag denotes two complete BF16 moment arrays.
struct AdamTile final : ELFCodeGenerator<HW::Xe2> {
    void decode() {
        Label raw,ready;
        cmp(1|lt|f0[0],r15.d(0),0);
        jmpi(1|f0[0],raw);
        shr(1,r7.ud(2),r15.ud(0),8);
        and_(1,r7.ud(3),r15.ud(0),255u);
        for(int j=0;j<8;j++) {
            GRF m(48+j),v(56+j),code(80+j),a(88+j),b(96+j),c(104+j);
            mov(16,m.ud(),GRF(36+j/2).uw(j%2*16)(1));
            mov(16,code.ud(),GRF(40+j/4).ub(j%4*16)(1));
            and_(16,v.ud(),m.ud(),0x807fu);
            and_(16,a.ud(),code.ud(),15u);
            shr(16,b.ud(),code.ud(),4);
            add(16,a.ud(),a.ud(),r7.ud(3));
            add(16,b.ud(),b.ud(),r7.ud(2));
            shl(16,a.ud(),a.ud(),7);
            shl(16,b.ud(),b.ud(),7);
            or_(16,v.ud(),v.ud(),a.ud());
            shr(16,c.ud(),m.ud(),8);
            shl(16,m.ud(),m.ud(),8);
            or_(16,m.ud(),m.ud(),c.ud());
            and_(16,m.ud(),m.ud(),0x807fu);
            or_(16,m.ud(),m.ud(),b.ud());
        }
        jmpi(1,ready);
        mark(raw);
        load(1,r42,D32|V32T|L1C_L3C,A64,r20);
        for(int j=0;j<8;j++){
            mov(16,GRF(48+j).ud(),GRF(36+j/2).uw(j%2*16)(1));
            mov(16,GRF(56+j).ud(),GRF(40+j/2).uw(j%2*16)(1));
        }
        mark(ready);
        for(int j=0;j<8;j++){
            GRF m(48+j),v(56+j),p(64+j),c(88+j),lo(96+j);
            mov(16,p.f(),GRF(32+j/2).bf(j%2*16)(1));
            mov(16,lo.ud(),GRF(28+j/2).uw(j%2*16)(1));
            shl(16,m.ud(),m.ud(),16);
            shr(16,c.ud(),v.ud(),15);
            shl(16,c.ud(),c.ud(),16);
            and_(16,v.ud(),v.ud(),32767u);
            shl(16,v.ud(),v.ud(),16);
            add(16,p.ud(),p.ud(),-c.ud());
            or_(16,p.ud(),p.ud(),lo.ud());
        }
    }
    void update() {
        for(int j=0;j<8;j++){
            GRF m(48+j),v(56+j),g(72+j),a(80+j),b(88+j);
            add(16,a.f(),g.f(),-m.f());
            mul(16,b.f(),g.f(),.05f);
            mul(16,v.f(),v.f(),.95f);
            mad(16,m.f(),m.f(),r7.f(4),a.f());
            mad(16,v.f(),v.f(),b.f(),g.f());
        }
        for(int j=0;j<8;j++)sqt(16,GRF(80+j).f(),GRF(56+j).f());
        for(int j=0;j<8;j++){
            GRF m(48+j),v(56+j),p(64+j),a(80+j),b(88+j);
            mul(16,p.f(),p.f(),r16.f(0));
            mul(16,b.f(),m.f(),r16.f(1));
            mad(16,a.f(),r17.f(),r16.f(2),a.f());
            mov(16,GRF(36+j/2).bf(j%2*16)(1),m.f());
            mov(16,GRF(40+j/2).bf(j%2*16)(1),v.f());
        }
        for(int j=0;j<8;j++)inv(16,GRF(80+j).f(),GRF(80+j).f());
        for(int j=0;j<8;j++){
            GRF p(64+j),a(80+j),b(88+j);
            mul(16,b.f(),b.f(),a.f());
            add(16,p.f(),p.f(),-b.f());
            mov(16,GRF(28+j/2).uw(j%2*16)(1),p.uw(0)(2));
            mov(16,GRF(32+j/2).bf(j%2*16)(1),p.f());
        }
        store(1,D32|V64T|L1WB_L3WB,A64,r9,r28);
        store(1,D32|V64T|L1WB_L3WB,A64,r10,r32);
    }
    void range(int src,int dest) {
        GRF low(dest),high(dest+1);
        for(int j=0;j<8;j++){
            shr(16,GRF(src+j).ud(),GRF(src+j).ud(),7);
            and_(16,GRF(src+j).ud(),GRF(src+j).ud(),255u);
        }
        min_(16,low.ud(),GRF(src).ud(),GRF(src+1).ud());
        max_(16,high.ud(),GRF(src).ud(),GRF(src+1).ud());
        for(int j=2;j<8;j++){
            min_(16,low.ud(),low.ud(),GRF(src+j).ud());
            max_(16,high.ud(),high.ud(),GRF(src+j).ud());
        }
        for(int j=8;j;j/=2) {
            mov(j,r124.ud(),low.ud(j)(1));
            mov(j,r125.ud(),high.ud(j)(1));
            min_(j,low.ud(),low.ud(),r124.ud());
            max_(j,high.ud(),high.ud(),r125.ud());
        }
        add(1,high.d(0),high.d(0),-low.d(0));
    }
    void encode() {
        for(int j=0;j<8;j++){
            GRF m(48+j),v(56+j),p(64+j),a(80+j),b(88+j),c(96+j);
            mov(16,m.ud(),GRF(36+j/2).uw(j%2*16)(1));
            mov(16,v.ud(),GRF(40+j/2).uw(j%2*16)(1));
            mov(16,c.ud(),GRF(32+j/2).uw(j%2*16)(1));
            shr(16,p.ud(),p.ud(),16);
            xor_(16,c.ud(),c.ud(),p.ud());
            and_(16,c.ud(),c.ud(),1u);
            shl(16,c.ud(),c.ud(),15);
            or_(16,v.ud(),v.ud(),c.ud());
            mov(16,a.ud(),m.ud());
            mov(16,b.ud(),v.ud());
        }
        range(80,112);range(88,114);
        or_(1,r7.ud(5),r113.ud(0),r115.ud(0));
        Label fallback,exit;
        cmp(1|ge|f0[0],r7.ud(5),16u);
        jmpi(1|f0[0],fallback);
        shl(1,r15.ud(0),r112.ud(0),8);
        or_(1,r15.ud(0),r15.ud(0),r114.ud(0));
        for(int j=0;j<8;j++){
            GRF m(48+j),v(56+j),a(80+j),b(88+j),c(96+j);
            add(16,a.d(),a.d(),-r112.d(0));
            add(16,b.d(),b.d(),-r114.d(0));
            shl(16,a.ud(),a.ud(),4);
            or_(16,a.ud(),a.ud(),b.ud());
            mov(16,GRF(40+j/4).ub(j%4*16)(1),a.ub(0)(4));
            shr(16,c.ud(),m.ud(),8);
            shl(16,m.ud(),m.ud(),8);
            or_(16,m.ud(),m.ud(),c.ud());
            and_(16,m.ud(),m.ud(),0x7f80u);
            and_(16,v.ud(),v.ud(),0x807fu);
            or_(16,m.ud(),m.ud(),v.ud());
            mov(16,GRF(36+j/2).uw(j%2*16)(1),m.uw(0)(2));
        }
        store(1,D32|V32T|L1WB_L3WB,A64,r12,r40);
        jmpi(1,exit);
        mark(fallback);
        mov(1,r15.d(0),-1);
        for(int j=0;j<8;j++)mov(16,GRF(40+j/2).uw(j%2*16)(1),GRF(56+j).uw(0)(2));
        store(1,D32|V32T|L1WB_L3WB,A64,r12,r40);
        store(1,D32|V32T|L1WB_L3WB,A64,r20,r42);
        mark(exit);
        store(1,D32|V64T|L1WB_L3WB,A64,r11,r36);
        store(1,D32|L1WB_L3WB,A64,r13,r15);
    }
    AdamTile():ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        externalName("arc_adam");requireSIMD(16);requireStatelessWrites();requireGRF(128);requireWorkgroup(16);
        for(auto name:{"lo","w","grad","m","v","norm","h","tags","high","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        shl(1,r7.ud(0),r0.ud(1),8);
        shl(1,r7.ud(1),r0.ud(1),2);
        add(1,r13.uq(0),getArgument("tags"),r7.ud(1));
        load(1,r15,D32|L1C_L3C,A64,r13);
        mov(1,r18.uq(0),getArgument("norm"));
        mov(1,r19.uq(0),getArgument("h"));
        load(1,r14,D32|L1C_L3C,A64,r18);
        load(1,r16,D32|V4T|L1C_L3C,A64,r19);
        add(1,r8.uq(0),getArgument("grad"),r7.ud(0));
        add(1,r9.uq(0),getArgument("lo"),r7.ud(0));
        add(1,r10.uq(0),getArgument("w"),r7.ud(0));
        add(1,r11.uq(0),getArgument("m"),r7.ud(0));
        // All one-byte codes occupy the first half. A raw tile also
        // owns the corresponding 128 bytes of the second half.
        shr(1,r7.ud(6),r7.ud(0),1);
        add(1,r12.uq(0),getArgument("v"),r7.ud(6));
        add(1,r20.uq(0),getArgument("high"),r7.ud(6));
        load(1,r24,D32|V64T|L1C_L3C,A64,r8);
        load(1,r28,D32|V64T|L1C_L3C,A64,r9);
        load(1,r32,D32|V64T|L1C_L3C,A64,r10);
        load(1,r36,D32|V64T|L1C_L3C,A64,r11);
        load(1,r40,D32|V32T|L1C_L3C,A64,r12);
        mov(1,r7.f(4),.1f);
        mov(16,r17.f(),1.e-8f);
        add(16,r14.f(),r14.f(0),1.e-6f);
        inv(16,r14.f(),r14.f());
        min_(16,r14.f(),r14.f(),1.f);
        for(int j=0;j<8;j++)mul(16,GRF(72+j).f(),GRF(24+j/2).bf(j%2*16)(1),r14.f());
        decode();update();encode();epilogue();
    }
};
std::vector<uint8_t> generate_adam(){return AdamTile().getBinary();}
