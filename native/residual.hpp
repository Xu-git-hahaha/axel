// A subgroup covers a full residual stream. Keep the rounded words live
// until both the residual store and the following RMSNorm have used them.
struct ResidualRow final : ELFCodeGenerator<HW::Xe2> {
    ResidualRow(int width,int streams) : ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        if(width<128 || width%128 || width>2048 || streams<1 || streams>16 || (streams&(streams-1)))
            throw std::invalid_argument("Unsupported fused RMS geometry");
        int shift=0;
        while((1<<shift)<streams)shift++;
        externalName("arc_residual_rms");requireSIMD(16);
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"res","x","gate","skip","weight","out","inv","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto r=r0.ud(1);
        shl(1,r7.ud(0),r,1);
        add(1,r8.uq(0),getArgument("gate"),r7.ud(0));
        load(1,r15,D16U32|L1C_L3C,A64,r8);
        shl(1,r7.ud(0),r,2);
        add(1,r14.uq(0),getArgument("inv"),r7.ud(0));
        mul(1,r7.ud(0),r,uint16_t(2*width));
        add(1,r9.uq(0),getArgument("res"),r7.ud(0));
        add(1,r10.uq(0),getArgument("skip"),r7.ud(0));
        add(1,r11.uq(0),getArgument("out"),r7.ud(0));
        shr(1,r7.ud(0),r,uint16_t(shift));
        mul(1,r7.ud(0),r7.ud(0),uint16_t(2*width));
        add(1,r12.uq(0),getArgument("x"),r7.ud(0));
        and_(1,r7.ud(0),r,uint32_t(streams-1));
        mul(1,r7.ud(0),r7.ud(0),uint16_t(4*width));
        add(1,r13.uq(0),getArgument("weight"),r7.ud(0));
        auto fetch=[&](int i){
            int a=16+(i%6)*8;
            load(1,GRF(a),D32|V64T|L1C_L3C,A64,r9);
            load(1,GRF(a+4),D32|V64T|L1C_L3C,A64,r12);
            add(1,r9.uq(0),r9.uq(0),256);
            add(1,r12.uq(0),r12.uq(0),256);
        };
        const int count=width/128;
        for(int i=0;i<std::min(count,6);i++)fetch(i);
        shl(1,r15.ud(0),r15.ud(0),16);
        for(int j=0;j<8;j+=2)mov(32,GRF(64+j).f(),0.f);
        for(int i=0;i<count;i++) {
            int a=16+(i%6)*8,b=80+i*4;
            for(int j=0;j<8;j++)mul(16,GRF(144+j).f(),GRF(a+4+j/2).bf((j%2)*16)(1),r15.f(0));
            for(int j=0;j<8;j++)mov(16,GRF(144+j).bf(0)(1),GRF(144+j).f());
            for(int j=0;j<8;j++)add(16,GRF(144+j).f(),GRF(a+j/2).bf((j%2)*16)(1),GRF(144+j).bf(0)(1));
            if(i+6<count)fetch(i+6);
            for(int j=0;j<8;j++)mov(16,GRF(b+j/2).bf((j%2)*16)(1),GRF(144+j).f());
            store(1,D32|V64T|L1WB_L3WB,A64,r10,GRF(b));
            add(1,r10.uq(0),r10.uq(0),256);
            for(int j=0;j<8;j++)mov(16,GRF(144+j).f(),GRF(b+j/2).bf((j%2)*16)(1));
            for(int j=0;j<8;j+=2)mul(32,GRF(144+j).f(),GRF(144+j).f(),GRF(144+j).f());
            for(int j=0;j<8;j+=2)add(32,GRF(64+j).f(),GRF(64+j).f(),GRF(144+j).f());
        }
        // Each group of four accumulates left-to-right, then the 32
        // lane totals form an adjacent-pair binary tree.
        for(int i=0;i<4;i++)for(int j=0;j<8;j++)
            mov(4,GRF(72+2*i+j/4).ud(4*(j%4))(1),GRF(64+j).ud(i)(4));
        for(int i=1;i<4;i++)add(32,r72.f(),r72.f(),GRF(72+2*i).f());
        for(int i=16;i;i/=2) {
            mov(i,r74.ud(),r72.ud(0)(2));
            mov(i,r75.ud(),r72.ud(1)(2));
            add(i,r72.f(),r74.f(),r75.f());
        }
        mul(1,r72.f(0),r72.f(0),1.f/width);
        add(1,r72.f(0),r72.f(0),1.e-6f);
        rsqt(16,r72.f(),r72.f());
        store(1,D32|L1WB_L3WB,A64,r14,r72);
        auto weight=[&](int i) {
            for(int j=0;j<2;j++) {
                load(1,GRF(16+(i%6)*8+j*4),D32|V64T|L1C_L3C,A64,r13);
                add(1,r13.uq(0),r13.uq(0),256);
            }
        };
        for(int i=0;i<std::min(count,6);i++)weight(i);
        for(int i=0;i<count;i++) {
            int a=16+(i%6)*8,b=80+i*4;
            for(int j=0;j<8;j++)mul(16,GRF(144+j).f(),GRF(b+j/2).bf((j%2)*16)(1),r72.f(0));
            for(int j=0;j<8;j+=2)add(32,GRF(a+j).f(),GRF(a+j).f(),1.f);
            for(int j=0;j<8;j+=2)mul(32,GRF(144+j).f(),GRF(144+j).f(),GRF(a+j).f());
            if(i+6<count)weight(i+6);
            for(int j=0;j<8;j++)mov(16,GRF(b+j/2).bf((j%2)*16)(1),GRF(144+j).f());
            store(1,D32|V64T|L1WB_L3WB,A64,r11,GRF(b));
            add(1,r11.uq(0),r11.uq(0),256);
        }
        epilogue();
    }
};
std::vector<uint8_t> generate_residual(int width,int streams){
    return ResidualRow(width,streams).getBinary();
}

// The value gradient and four gate contractions share the upstream tensor.
// One subgroup keeps 256 FP32 partials per stream until the final row fold.
struct ResidualAdjoint final : ELFCodeGenerator<HW::Xe2> {
    int width;
    void fetch(int i) {
        int bank=96+(i%2)*40;
        for(int j=0;j<5;j++) {
            GRF addr(10+j);
            for(int k=0;k<2;k++) {
                load(1,GRF(bank+8*j+4*k),D32|V64T|L1C_L3C,A64,addr);
                add(1,addr.uq(0),addr.uq(0),256);
            }
        }
    }
    void column(int i,int j) {
        int d=96+(i%2)*40+8*(j+1);
        int total=32+16*j;
        for(int k=0;k<16;k++) {
            auto a=GRF(d+k/2).bf(k%2*16)(1);
            mul(16,GRF(176+k).f(),a,r16.f(j));
            mul(16,GRF(192+k).f(),a,GRF(232+k).f());
        }
        for(int k=0;k<16;k++){
            mov(16,GRF(176+k).bf(0)(1),GRF(176+k).f());
            mov(16,GRF(192+k).bf(0)(1),GRF(192+k).f());
        }
        for(int k=0;k<16;k++){
            GRF c(208+k),t(total+k);
            if(j==0)mov(16,c.f(),GRF(176+k).bf(0)(1));
            else add(16,c.f(),c.f(),GRF(176+k).bf(0)(1));
            if(!i)mov(16,t.f(),GRF(192+k).bf(0)(1));
            else add(16,t.f(),t.f(),GRF(192+k).bf(0)(1));
        }
    }
    void fold(int j) {
        for(int i=0;i<8;i++)for(int k=0;k<8;k++)
            mov(4,GRF(96+i*2+k/4).ud((k%4)*4)(1),GRF(32+j*16+2*k).ud(i)(8,1,0));
        for(int i=1;i<8;i++)add(32,r96.f(),r96.f(),GRF(96+2*i).f());
        for(int k=16;k;k/=2) {
            mov(k,r98.ud(),r96.ud(0)(2));
            mov(k,r99.ud(),r96.ud(1)(2));
            add(k,r96.f(),r98.f(),r99.f());
        }
        mov(1,r17.f(j),r96.f(0));
    }
    explicit ResidualAdjoint(int width)
        : ELFCodeGenerator(Product{ProductFamily::BMG,0}),width(width) {
        if(width<512 || width>2048 || width%256)
            throw std::invalid_argument("Unsupported residual gradient width");
        externalName("arc_residual_grad");requireSIMD(16);
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"dy","x","gate","dx","dz","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        shl(1,r7.ud(0),r0.ud(1),3);
        add(1,r8.uq(0),getArgument("gate"),r7.ud(0));
        add(1,r9.uq(0),getArgument("dz"),r7.ud(0));
        load(1,r18,D32|V2T|L1C_L3C,A64,r8);
        mul(1,r7.ud(0),r0.ud(1),uint16_t(2*width));
        add(1,r10.uq(0),getArgument("x"),r7.ud(0));
        add(1,r15.uq(0),getArgument("dx"),r7.ud(0));
        shl(1,r7.ud(1),r7.ud(0),2);
        add(1,r11.uq(0),getArgument("dy"),r7.ud(1));
        for(int j=1;j<4;j++)add(1,GRF(11+j).uq(0),r11.uq(0),2*j*width);
        fetch(0);
        mov(16,r16.f(),r18.bf(0)(1));
        for(int i=0;i<width/256;i++){
            if(i+1<width/256)fetch(i+1);
            // Widen one input into single-precision GRFs. A packed BF16
            // pair is not a valid mixed-mode source pair on this path.
            for(int k=0;k<16;k++)
                mov(16,GRF(232+k).f(),GRF(96+40*(i%2)+k/2).bf(k%2*16)(1));
            for(int j=0;j<4;j++)column(i,j);
            for(int k=0;k<16;k++)mov(16,GRF(224+k/2).bf(k%2*16)(1),GRF(208+k).f());
            for(int k=0;k<2;k++){
                store(1,D32|V64T|L1WB_L3WB,A64,r15,GRF(224+4*k));
                add(1,r15.uq(0),r15.uq(0),256);
            }
        }
        for(int j=0;j<4;j++)fold(j);
        // Preserve the BF16 boundaries in the sigmoid adjoint.
        auto rounded=[&](GRF x) {
            mov(16,x.bf(0)(1),x.f());
            mov(16,x.f(),x.bf(0)(1));
        };
        mul(16,r16.f(),r16.f(),.5f);
        add(16,r18.f(),-r16.f(),1.f);
        rounded(r18);
        rounded(r17);
        mul(16,r17.f(),r17.f(),2.f);
        rounded(r17);
        mul(16,r17.f(),r17.f(),r18.f());
        rounded(r17);
        mul(16,r17.f(),r17.f(),r16.f());
        rounded(r17);
        mul(16,r17.f(),r17.f(),.25f);
        mov(16,r18.bf(0)(1),r17.f());
        store(1,D32|V2T|L1WB_L3WB,A64,r9,r18);
        epilogue();
    }
};
std::vector<uint8_t> generate_residual_grad(int width) {
    return ResidualAdjoint(width).getBinary();
}
