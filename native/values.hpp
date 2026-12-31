// Transpose-left contraction of a 64-token block. For the value adjoint,
// also evaluate the unrounded dot product for beta before narrowing.
struct BlockValues final : ELFCodeGenerator<HW::Xe2> {
    int T,V,D;
    void surface(GRF r,const char* key,int pitch,int w,int rows) {
        mov(16,r.ud(),0u);
        mov(1,r.uq(0),getArgument(key));
        mov(1,r.ud(2),uint32_t(pitch-1));
        mov(1,r.ud(3),uint32_t(T-1));
        mov(1,r.ud(4),uint32_t(pitch-1));
        mov(1,r.ud(7),uint32_t(w-1+256*(rows-1)));
    }
    BlockValues(bool adjoint,int t,int v,int d,int offset_heads)
        : ELFCodeGenerator(Product{ProductFamily::BMG,0}),T(t),V(v),D(d) {
        externalName("arc_values");requireSIMD(16);requireDPAS();
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"a","b","c"})newArgument(name,ExternalArgumentType::GlobalPtr);
        if(adjoint)for(auto name:{"beta","value","result","db"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        for(auto name:{"scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        auto time=r7.ud(0),base=r7.ud(1),col=r7.ud(2),head=r0.ud(7);
        shl(1,time,r0.ud(6),4);
        and_(1,base,time,~63u);
        shl(1,col,r0.ud(1),5);
        surface(r8,"a",V*128,8,16);
        shl(1,r8.ud(5),head,5);
        and_(1,r7.ud(3),time,63u);
        shr(1,r7.ud(3),r7.ud(3),1);
        add(1,r8.ud(5),r8.ud(5),r7.ud(3));
        mov(1,r8.ud(6),base);
        surface(r9,"b",V*D*2,16,16);
        mul(1,r9.ud(5),head,uint16_t(D));
        add(1,r9.ud(5),r9.ud(5),col);
        mov(1,r9.ud(6),base);
        mov(1,r9.ud(7),0x10f0fu);
        mov(16,r10.ud(),r9.ud());
        mov(1,r10.uq(0),getArgument("c"));
        mov(1,r10.ud(6),time);
        mov(1,r10.ud(7),0xf0fu);
        for(int i=0;i<4;i++){
            load(1,GRF(32+24*i),block_2d(D32,8,16)|transpose|L1C_L3C,A64,r8);
            load(1,GRF(40+24*i),block_2d(D16,16,16,2)|vnni|L1C_L3C,A64,r9);
            add(1,r8.ud(6),r8.ud(6),16);
            add(1,r9.ud(6),r9.ud(6),16);
        }
        if(adjoint) {
            mov(16,r11.ud(),r10.ud());
            mov(1,r11.uq(0),getArgument("value"));
            if(offset_heads) {
                mov(1,r11.ud(2),uint32_t(2*(V+offset_heads)*D-1));
                mov(1,r11.ud(4),uint32_t(2*(V+offset_heads)*D-1));
                add(1,r11.ud(5),r11.ud(5),offset_heads*D);
            }
            mov(1,r11.ud(7),0x10f0fu);
            load(1,r128,block_2d(D16,16,16,2)|L1C_L3C,A64,r11);
            mov(8,r15.uw(0)(1),Immediate::uv(0,1,2,3,4,5,6,7));
            mov(8,r15.uw(8)(1),Immediate::uv(8,9,10,11,12,13,14,15));
            mul(16,r16.ud(0)(2),r15.uw(0)(1),uint16_t(V));
            mul(1,r7.ud(4),time,uint16_t(V));
            add(1,r7.ud(4),r7.ud(4),head);
            add(16,r16.ud(0)(2),r16.ud(0)(2),r7.ud(4));
            shl(16,r18.ud(0)(2),r16.ud(0)(2),1);
            add(16,r18.uq(),getArgument("beta"),r18.ud(0)(2));
            load(16,r21,D16U32|L1C_L3C,A64,r18);
            shl(16,r16.ud(0)(2),r16.ud(0)(2),uint16_t(D==128?5:4));
            shr(1,r7.ud(5),col,2);
            add(16,r16.ud(0)(2),r16.ud(0)(2),r7.ud(5));
            add(16,r16.uq(),getArgument("db"),r16.ud(0)(2));
            mov(16,r12.ud(),r11.ud());
            mov(1,r12.ud(7),0xf0fu);
            mov(1,r12.uq(0),getArgument("result"));
        }
        for(int i=0;i<4;i++){
            int a=32+24*i;
            for(int j=0;j<8;j++){
                mov(16,GRF(176+j).uw(0)(1),GRF(a+j).uw(0)(2));
                mov(16,GRF(176+j).uw(16)(1),GRF(a+j).uw(1)(2));
            }
            for(int j=0;j<2;j++)for(int p=0;p<2;p++){
                GRF c(144+16*j+8*p);
                dpas(16,8,8,c.f(),i?c.f():null.f(),GRF(a+8+8*j).bf(),GRF(176+4*p).bf());
            }
        }
        if(adjoint)shl(16,r21.ud(),r21.ud(),16);
        for(int j=0;j<2;j++){
            for(int i=0;i<16;i++)mov(16,GRF(176+i/2).bf(i%2*16)(1),GRF(144+16*j+i).f());
            store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r10,r176);
            if(!j)add(1,r10.ud(5),r10.ud(5),16);
            if(!adjoint)continue;
            for(int i=0;i<16;i++){
                GRF total(144+16*j+i);
                mul(16,GRF(32+i).f(),GRF(128+8*j+i/2).bf(i%2*16)(1),total.f());
                mul(16,total.f(),total.f(),r21.f(i));
            }
            for(int i=0;i<16;i++)mov(16,GRF(184+i/2).bf(i%2*16)(1),GRF(144+16*j+i).f());
            store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r12,r184);
            if(!j)add(1,r12.ud(5),r12.ud(5),16);
            for(int k=8;k;k/=2){
                for(int i=0;i<16;i++)mov(k,GRF(48+i).ud(),GRF(32+i).ud(k)(1));
                for(int i=0;i<16;i++)add(k,GRF(32+i).f(),GRF(32+i).f(),GRF(48+i).f());
            }
            for(int i=0;i<16;i++)mov(1,GRF(22+j).ud(i),GRF(32+i).ud(0));
        }
        if(adjoint)store(16,D32|V2|L1WB_L3WB,A64,r16,r22);
        epilogue();
    }
};
std::vector<uint8_t> generate_values(bool adjoint,int t,int v,int d,int offset_heads) {
    return BlockValues(adjoint,t,v,d,offset_heads).getBinary();
}
