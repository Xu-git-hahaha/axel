// A pair of score adjoints uses the same transposed value panel. The
// triangular bounds differ by the diagonal, which belongs to dS alone.
struct ScoreGrad final : ELFCodeGenerator<HW::Xe2> {
    void surface(GRF r,const char* key,int pitch,int t,int w,int h) {
        mov(16,r.ud(),0u);
        mov(1,r.uq(0),getArgument(key));
        mov(1,r.ud(2),pitch-1);
        mov(1,r.ud(3),t-1);
        mov(1,r.ud(4),pitch-1);
        mov(1,r.ud(7),w-1+((h-1)<<8));
    }
    ScoreGrad(int t,int v,int d):ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        if(t<64 || t%64 || v<1 || (d!=64 && d!=128) || 2*v*d>65535 || int64_t(v)*t>(1<<20))
            throw std::invalid_argument("Unsupported score adjoint tile");
        externalName("arc_score_grad");
        requireSIMD(16);requireDPAS();requireStatelessWrites();
        requireGRF(256);requireWorkgroup(16);
        for(auto key:{"dy","raw","adjusted","g","ds","da","scratch","prof"})
            newArgument(key,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto row=r7.ud(0),col=r7.ud(1),time=r7.ud(2),head=r0.ud(7);
        auto start=r7.ud(3),z=r7.ud(4),tmp=r7.ud(5);
        shl(1,time,r0.ud(6),4);
        shl(1,col,r0.ud(1),4);
        and_(1,row,time,63u);
        and_(1,start,time,~63u);
        surface(r11,"ds",128*v,t,16,8);
        shl(1,r11.ud(5),head,6);
        add(1,r11.ud(5),r11.ud(5),col);
        mov(1,r11.ud(6),time);
        mov(16,r12.ud(),r11.ud());
        mov(1,r12.uq(0),getArgument("da"));
        Label active,write;
        cmp(1|le|f0[0],col,row);jmpi(1|f0[0],active);
        for(int i=0;i<16;i+=2)mov(32,GRF(32+i).ud(),0u);
        jmpi(1,write);
        mark(active);
        // The packed gate prefix stores one contiguous 64-float row
        // for every (chunk, value head).
        mul(1,z,start,uint16_t(v));
        shl(1,tmp,head,6);
        add(1,z,z,tmp);
        for(int i=0;i<2;i++) {
            add(1,tmp,z,i?col:row);
            shl(1,tmp,tmp,2);
            add(1,r13.uq(0),getArgument("g"),tmp);
            load(1,GRF(16+i),D32|V16T|L1C_L3C,A64,r13);
        }
        surface(r8,"dy",2*v*d,t,16,16);
        mul(1,r8.ud(5),head,uint16_t(d));
        mov(1,r8.ud(6),time);
        mov(16,r9.ud(),r8.ud());
        mov(1,r9.uq(0),getArgument("raw"));
        surface(r10,"adjusted",2*v*d,t,8,16);
        mul(1,r10.ud(5),head,uint16_t(d/2));
        add(1,r10.ud(6),start,col);
        auto read=[&](int p) {
            int bank=64+24*(p%4);
            for(int i=0;i<2;i++) {
                load(1,GRF(bank+8*i),block_2d(D16,16,16)|L1C_L3C,A64,GRF(8+i));
                add(1,GRF(8+i).ud(5),GRF(8+i).ud(5),16);
            }
            load(1,GRF(bank+16),block_2d(D32,8,16)|transpose|L1C_L3C,A64,r10);
            add(1,r10.ud(5),r10.ud(5),8);
        };
        for(int p=0;p<3;++p)read(p);
        for(int p=0;p<d/16;++p) {
            if(p+3<d/16)read(p+3);
            if(p<4)for(int i=4*p;i<4*p+4;i++){
                add(16,GRF(160+i).f(),r16.f(i),-r17.f());
                exp(16,GRF(160+i).f(),GRF(160+i).f());
            }
            int bank=64+24*(p%4);
            for(int i=0;i<4;++i) {
                GRF c(176+8*i);
                InstructionModifier mod=16;
                if(i<3)mod|=Atomic;
                dpas(mod,8,8,c.f(),p?c.f():null.f(),GRF(bank+16).bf(),GRF(bank+4*i).bf());
            }
        }
        for(int i=0;i<16;i++){
            mul(16,GRF(176+i).f(),GRF(176+i).f(),GRF(160+i).f());
            mul(16,GRF(192+i).f(),-GRF(192+i).f(),GRF(160+i).f());
        }
        for(int i=0;i<16;i++)mul(16,GRF(176+i).f(),GRF(176+i).f(),float(1./std::sqrt(double(d))));
        Label pack;
        cmp(1|lt|f0[0],col,row);jmpi(1|f0[0],pack);
        mov(8,r18.uw(0)(1),Immediate::uv(0,1,2,3,4,5,6,7));
        mov(8,r18.uw(8)(1),Immediate::uv(8,9,10,11,12,13,14,15));
        for(int i=0;i<16;i++) {
            cmp(16|ge|f0[0],r18.uw(),uint16_t(i));
            mov(16|f0[0],GRF(192+i).f(),0.f);
            if(i)mov(16|f0[0],GRF(176+i-1).f(),0.f);
        }
        mark(pack);
        for(int i=0;i<32;i++)
            mov(16,GRF(32+i/2).bf((i&1)*16)(1),GRF(176+i).f());
        mark(write);
        for(int j=0;j<2;j++) {
            store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r11,GRF(32+4*j));
            store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r12,GRF(40+4*j));
            if(!j)for(auto r:{r11,r12})add(1,r.ud(6),r.ud(6),8);
        }
        epilogue();
    }
};
std::vector<uint8_t> generate_score_grad(int t,int v,int d) {
    return ScoreGrad(t,v,d).getBinary();
}
