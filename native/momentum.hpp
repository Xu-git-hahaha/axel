// Form 1024 clipped directions per subgroup and emit their exact norm tile.
struct Direction final : ELFCodeGenerator<HW::Xe2> {
    #include "norm_leaf.hpp"

    Direction() : ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        externalName("arc_direction");requireSIMD(16);
        requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"grad","moment","norm","out","partial","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        mov(1,r8.uq(0),getArgument("norm"));
        load(1,r14,D32|L1C_L3C,A64,r8);
        shl(1,r7.ud(0),r0.ud(1),11);
        add(1,r9.uq(0),getArgument("grad"),r7.ud(0));
        add(1,r10.uq(0),getArgument("moment"),r7.ud(0));
        add(1,r11.uq(0),getArgument("out"),r7.ud(0));
        mov(1,r12.uq(0),r10.uq(0));
        shl(1,r7.ud(0),r0.ud(1),2);
        add(1,r13.uq(0),getArgument("partial"),r7.ud(0));
        for(int i=0;i<8;i++){
            load(1,GRF(32+8*i),D32|V64T|L1C_L3C,A64,r9);
            load(1,GRF(36+8*i),D32|V64T|L1C_L3C,A64,r10);
            add(1,r9.uq(0),r9.uq(0),256);
            add(1,r10.uq(0),r10.uq(0),256);
        }
        add(16,r14.f(),r14.f(0),1.e-6f);
        inv(16,r14.f(),r14.f());
        min_(16,r14.f(),r14.f(),1.f);
        mov(1,r7.f(1),.05f);
        mov(1,r7.f(2),.95f);
        for(int i=0;i<8;i++) {
            int a=32+8*i;
            for(int j=0;j<8;j++){
                mul(16,GRF(128+j).f(),GRF(a+j/2).bf(j%2*16)(1),r14.f());
                mov(16,GRF(136+j).f(),GRF(a+4+j/2).bf(j%2*16)(1));
            }
            for(int j=0;j<8;j++)mov(16,GRF(128+j).bf(0)(1),GRF(128+j).f());
            for(int j=0;j<8;j++)mov(16,GRF(128+j).f(),GRF(128+j).bf(0)(1));
            for(int j=0;j<8;j+=2)add(32,GRF(144+j).f(),GRF(128+j).f(),-GRF(136+j).f());
            for(int j=0;j<8;j++)mad(16,GRF(136+j).f(),GRF(136+j).f(),r7.f(1),GRF(144+j).f());
            for(int j=0;j<8;j++)mov(16,GRF(152+j/2).bf(j%2*16)(1),GRF(136+j).f());
            store(1,D32|V64T|L1WB_L3WB,A64,r12,r152);
            add(1,r12.uq(0),r12.uq(0),256);
            for(int j=0;j<8;j++)add(16,GRF(144+j).f(),GRF(152+j/2).bf(j%2*16)(1),-GRF(128+j).f());
            for(int j=0;j<8;j++)mad(16,GRF(128+j).f(),GRF(128+j).f(),r7.f(2),GRF(144+j).f());
            for(int j=0;j<8;j++)mov(16,GRF(160+j/2).bf(j%2*16)(1),GRF(128+j).f());
            store(1,D32|V64T|L1WB_L3WB,A64,r11,r160);
            add(1,r11.uq(0),r11.uq(0),256);
            leaf(160,104+i);
        }
        for(int i=0;i<4;i++)add(16,GRF(32+i).f(),GRF(104+2*i).f(),GRF(105+2*i).f());
        for(int k=8;k;k/=2) {
            for(int i=0;i<4;i++)mov(k,GRF(36+i).ud(),GRF(32+i).ud(k)(1));
            for(int i=0;i<4;i++)add(k,GRF(32+i).f(),GRF(32+i).f(),GRF(36+i).f());
        }
        add(1,r32.f(0),r32.f(0),r33.f(0));
        add(1,r34.f(0),r34.f(0),r35.f(0));
        add(1,r32.f(0),r32.f(0),r34.f(0));
        store(1,D32|L1WB_L3WB,A64,r13,r32);
        epilogue();
    }
};
std::vector<uint8_t> generate_direction(){return Direction().getBinary();}
