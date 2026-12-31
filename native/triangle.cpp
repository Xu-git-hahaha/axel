// Xe2 triangular solve, fixed 16 by 16 diagonal blocks. All scalar
// products and tree nodes round to FP32 separately before the row add.
#include <stdexcept>
#include <cmath>
#include <vector>
#include <iostream>
#include <string>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
struct Tri final: ELFCodeGenerator<HW::Xe2> {
    void header(GRF r,const char* name,int pitch,int height,int rows) {
        mov(16,r.ud(),0u);
        mov(1,r.uq(0),getArgument(name));
        mov(1,r.ud(2),pitch-1);
        mov(1,r.ud(3),height-1);
        mov(1,r.ud(4),pitch-1);
        mov(1,r.ud(7),15+((rows-1)<<8));
    }
    void emit(bool bf,int rows,int heads,int order) {
        header(r8,"a",heads*64*4,rows,16);
        shl(1,r7.ud(0),r0.ud(1),4);
        shl(1,r7.ud(1),r0.ud(6),6);
        shl(1,r7.ud(2),r0.ud(7),6);
        add(1,r8.ud(5),r7.ud(1),r7.ud(0));
        add(1,r8.ud(6),r7.ud(2),r7.ud(0));
        load(1,r24,block_2d(D32,16,16)|L1C_L3C,A64,r8);
        header(r9,"save",64,heads*rows,8);
        mul(1,r7.ud(3),r0.ud(7),uint16_t(heads*64));
        add(1,r7.ud(3),r7.ud(3),r7.ud(1));
        add(1,r9.ud(6),r7.ud(3),r7.ud(0));
        header(r10,"out",heads*64*(bf?2:4),rows,bf?16:8);
        mov(2,r10.ud(5)(1),r8.ud(5)(1));
        auto v=[](int i){return GRF(24+i);};
        auto tmp=[](int i){return GRF(48+i);};
        // Negative strict lower triangle, initialized with explicit signed zero.
        for(int j=0;j<16;j++) {
            mov(1,f0[0],uint16_t((1u<<j)-1));
            mov(16|~f0[0],v(j).f(),0.0f);
            mov(16,v(j).f(),-v(j).f());
        }
        for(int i=2;i<16;i++) {
            for(int j=0;j<16;j++)
                mul(16,tmp(j).f(),v(j).f(),v(i).f(j));
            int used=0;
            for(int level=0;level<4;level++){
                int delta=(order>>(4*level))&15;
                if(!(delta==1||delta==2||delta==4||delta==8)||(used&delta))
                    throw std::runtime_error("invalid FP32 reduction permutation");
                used|=delta;
                for(int j=0;j<16;j++)if(!(j&used))
                    add(16,tmp(j).f(),tmp(j).f(),tmp(j+delta).f());
            }
            add(16,v(i).f(),v(i).f(),tmp(0).f());
        }
        for(int j=0;j<16;j++){
            add(16,v(j).f(),v(j).f(),0.0f);
            mov(1,v(j).f(j),1.0f);
        }
        for(int i=0;i<2;i++){
            if(i)add(1,r9.ud(6),r9.ud(6),8);
            store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r9,v(i*8));
        }
        if(bf) {
            for(int j=0;j<16;j++)mov(16,GRF(64+j/2).bf((j%2)*16)(1),v(j).f());
            store(1,block_2d(D16,16,16)|L1WB_L3WB,A64,r10,r64);
        }else{
            for(int i=0;i<2;i++){
                if(i)add(1,r10.ud(6),r10.ud(6),8);
                store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r10,v(i*8));
            }
        }
    }
    Tri(int bf,int rows,int heads,int order):ELFCodeGenerator(Product{ProductFamily::BMG,0}) {
        externalName("arc_triangle");requireSIMD(16);requireStatelessWrites();
        requireGRF(128);requireWorkgroup(16);
        for(auto name:{"a","out","save","scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();prologue();or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);emit(bf!=0,rows,heads,order);epilogue();
    }
};
std::vector<uint8_t> generate_triangle(int rows,int heads,int order) {
    return Tri(1,rows,heads,order).getBinary();
}

#include "state.hpp"
#include "keys.hpp"
#include "values.hpp"
#include "source.hpp"
#include "wy.hpp"
#include "output.hpp"
#include "teacher.hpp"
#include "score_grad.hpp"
