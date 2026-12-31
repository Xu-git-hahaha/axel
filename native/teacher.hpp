// Detached grouped-query scores. X selects a query within a key group
// and a column tile, Y the key group and a row tile. Only the causal
// triangle is consumed. A subgroup retains four 16x16 blocks in GRFs.
struct TeacherScore final : ELFCodeGenerator<HW::Xe2> {
    void surface(GRF r,const char* key,int pitch,int rows,int width,int height) {
        mov(16,r.ud(),0u);
        mov(1,r.uq(0),getArgument(key));
        mov(1,r.ud(2),pitch-1);
        mov(1,r.ud(3),rows-1);
        mov(1,r.ud(4),pitch-1);
        mov(1,r.ud(7),width-1+((height-1)<<8));
    }
    TeacherScore(int t,int h,int kv,int d,int batch)
      :ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        if(t<256 || t>2048 || (t&(t-1)) || kv<1 || h%kv || h<kv ||
           d<32 || d%32 || d>256 || h*d>16384 || batch<1 ||
           int64_t(batch)*h*t*t>INT32_MAX/2)
            throw std::invalid_argument("Unsupported teacher score tile");
        externalName("arc_teacher");
        requireSIMD(16);requireDPAS();requireStatelessWrites();
        requireGRF(256);requireWorkgroup(16);
        for(auto key:{"q","k","out","scratch","prof"})
            newArgument(key,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto row=r7.ud(0),col=r7.ud(1),head=r7.ud(2),key=r7.ud(3),tmp=r7.ud(4);
        int shift=0;
        while(32<<shift<t)++shift;
        Label done;
        and_(1,row,r0.ud(6),uint32_t(t/32-1));
        and_(1,col,r0.ud(1),uint32_t(t/32-1));
        cmp(1|gt|f0[0],col,row);jmpi(1|f0[0],done);
        shl(1,row,row,5);shl(1,col,col,5);
        shr(1,key,r0.ud(6),shift);
        shr(1,head,r0.ud(1),shift);
        mul(1,tmp,key,uint16_t(h/kv));
        add(1,head,head,tmp);
        surface(r8,"q",2*h*d,batch*t,16,32);
        surface(r9,"k",2*kv*d,batch*t,8,16);
        surface(r11,"out",2*t,batch*h*t,16,8);
        mul(1,r8.ud(5),head,uint16_t(d));
        mul(1,r9.ud(5),key,uint16_t(d/2));
        mul(1,tmp,r0.ud(7),uint16_t(t));
        add(1,r8.ud(6),tmp,row);add(1,r9.ud(6),tmp,col);
        mov(16,r10.ud(),r9.ud());add(1,r10.ud(6),r9.ud(6),16);
        mul(1,tmp,r0.ud(7),uint16_t(h));add(1,tmp,tmp,head);
        mul(1,tmp,tmp,uint16_t(t));add(1,row,row,tmp);
        auto read=[&](int i) {
            int bank=16+32*(i&1);
            load(1,GRF(bank),block_2d(D16,16,32)|L1C_L3C,A64,r8);
            for(int j=0;j<2;++j) {
                load(1,GRF(bank+16+8*j),block_2d(D32,8,16)|transpose|L1C_L3C,A64,GRF(9+j));
                add(1,GRF(9+j).ud(5),GRF(9+j).ud(5),8);
            }
            add(1,r8.ud(5),r8.ud(5),16);
        };
        read(0);
        for(int k=0;k<d/16;++k) {
            if(k+1<d/16)read(k+1);
            int bank=16+32*(k&1);
            for(int j=0;j<2;++j)for(int i=0;i<4;++i) {
                GRF dst(96+32*j+8*i);
                InstructionModifier mod=16;
                if(i<3)mod|=Atomic;
                dpas(mod,8,8,dst.f(),k?dst.f():null.f(),GRF(bank+16+8*j).bf(),GRF(bank+4*i).bf());
            }
        }
        for(int j=0;j<2;++j) {
            add(1,r11.ud(5),col,16*j);
            for(int i=0;i<4;++i) {
                int base=96+32*j+8*i;
                for(int p=0;p<8;++p)
                    mov(16,GRF(base+p/2).bf((p&1)*16)(1),GRF(base+p).f());
                add(1,r11.ud(6),row,8*i);
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r11,GRF(base));
            }
        }
        mark(done);epilogue();
    }
};
std::vector<uint8_t> generate_teacher(int t,int h,int kv,int d,int batch) {
    return TeacherScore(t,h,kv,d,batch).getBinary();
}
