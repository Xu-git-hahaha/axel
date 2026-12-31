// Xe2 BF16 symmetric Gram and reciprocal TN. One owner per unordered
// pair of square tiles. DPAS visits K in order. No workspace or atomics.
#include <fstream>
#include <string>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <cmath>
#define NGEN_SAFE
#include "ngen_elf.hpp"
using namespace ngen;
using std::string;
struct AxelGram final:ELFCodeGenerator<HW::Xe2> {

    int M,K,N,S,wm,wn,unroll,stages,mode,cache;
    static constexpr int R=32;
    int scratch,T,rgC,inc,cluster,order;
    bool nt,swapped;
    static int shift(int val) {
        int b=0;while((1<<b)<val)b++;
        if(val!=(1<<b))throw std::runtime_error("power of two required");
        return b;
    }

    GRF aa(int p){return GRF(20+p%stages*inc);}
    GRF bb(int p,int j){return GRF(aa(p).getBase()+16+8*j);}
    GRF cc(int i,int j){return GRF(rgC+i*8+j*R);}
    void head(GRF q,const char* key,int rows,int cols,int width,int height) {
        mov(16,q.ud(),0u);
        mov(1,q.uq(0),getArgument(key));
        if(!swapped){
            // A complete GEMM per z slice. Rebase the prefetch headers too.
            // The host checks each complete operand fits in 32-bit byte offsets.
            mul(1,q.ud(2),r0.ud(7),uint16_t(rows));
            mul(1,q.ud(2),q.ud(2),uint16_t(2*cols));
            add(1,q.uq(0),q.uq(0),q.ud(2));
        }
        mov(1,q.ud(2),2*cols-1);
        mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),2*cols-1);
        mov(1,q.ud(7),width-1+((height-1)<<8));
    }

    void load_next(int p){
        auto hint=cache&1?L1UC_L3C:L1C_L3C;
        auto aa_step=[&](){
            add(1,r8.ud(nt?5:6),r8.ud(nt?5:6),16);
            if(!nt)add(1,r17.ud(6),r17.ud(6),16);
        };
        if(nt)load(1,aa(p),block_2d(D16,16,R)|hint,A64,r8);
        else{
            load(1,aa(p),block_2d(D32,8,16)|transpose|hint,A64,r8);
            load(1,GRF(aa(p).getBase()+8),block_2d(D32,8,16)|transpose|hint,A64,r17);
        }
        if(order==0)aa_step();
        for(int j=0;j<S/16;j+=cluster){
            auto hdr=GRF(9+j);
            int count=std::min(cluster,S/16-j);
            if(nt) load(1,bb(p,j),block_2d(D32,8,16)|transpose|hint,A64,hdr);
            else load(1,bb(p,j),block_2d(D16,16,16,count)|vnni|hint,A64,hdr);
            if(order==0)add(1,hdr.ud(nt?5:6),hdr.ud(nt?5:6),nt?8:16);
        }
        if(order==1){
            aa_step();
            for(int j=0;j<S/16;j+=cluster) add(1,GRF(9+j).ud(nt?5:6),GRF(9+j).ud(nt?5:6),nt?8:16);
        }
    }

    #include "dpas_packets.hpp"
    void calc(int p){
        int a=aa(p).getBase();
        if(!nt){
            // Deinterleave dword transpose. SIMD32 swaps rows 1 and 2 of each quartet.
            bool pair=cache&1024;
            for(int i=0;i<16;i+=pair?2:1){
                int slot=i<scratch?T+i:a+i-scratch;
                mov(pair?32:16,GRF(slot).uw(0)(1),GRF(a+i).uw(0)(2));
                mov(pair?32:16,GRF(slot+(pair?1:0)).uw(pair?0:16)(1),GRF(a+i).uw(1)(2));
            }

        }
        for(int j=0;j<S/16;j++)for(int i=0;i<4;i++){
            GRF d=cc(i,j);
            InstructionModifier mod=16;
            if((cache&512)&&i<3)mod|=Atomic;
            dpas(mod,8,8,d.f(),d.f(),bb(p,j).bf(),GRF(4*i<scratch?T+4*i:a+4*i-scratch).bf());
        }
    }
    void setup_pf(){
        int hA=32/wn;
        head(r14,"a",nt?M:K,nt?K:M,32,hA);
        mul(1,r6.ud(0),r7.ud(5),uint16_t(hA));
        if(nt)add(1,r14.ud(6),m0(),r6.ud(0));
        else{mov(1,r14.ud(6),r6.ud(0));mov(1,r14.ud(5),m0());}
        if(nt){
            int hB=S/wm;
            head(r15,"b",N,K,32,hB);
            mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
            add(1,r15.ud(6),n0(),r6.ud(1));
        }else{
            int hB=32/wm;
            mul(1,r6.ud(1),r7.ud(4),uint16_t(hB));
            for(int j=0;j<S;j+=32) {
                GRF hdr(15+j/32);
                head(hdr,"b",K,N,std::min(S-j,32),hB);
                mov(1,hdr.ud(6),r6.ud(1));
                add(1,hdr.ud(5),n0(),j);
            }
        }
    }
    Subregister m0(){return r7.ud(1);}
    Subregister n0(){return r7.ud(2);}
    int prefetch_rows(){return 32/wn;}
    #include "fetch_pair.hpp"
    void prefetch(){
        auto policy=(cache&256)?L1UC_L3C:L1C_L3C;
        load(1,null,block_2d(D16,R,32/wn)|policy,A64,r14);
        if(nt)load(1,null,block_2d(D16,32,S/wm)|policy,A64,r15);
        else for(int j=0;j<S;j+=32)
            load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,GRF(15+j/32));
        add(1,r14.ud(nt?5:6),r14.ud(nt?5:6),32);
        add(1,r15.ud(nt?5:6),r15.ud(nt?5:6),32);
        if(!nt && S>32)add(1,r16.ud(6),r16.ud(6),32);
    }

    // For an already mirrored matrix G, G G^T is G^2. Round it to
    // BF16 first, exactly as in the externally visible square. Two
    // separately rounded FP32 multiplies are required before addition.
    void polynomial(){
        int tmp=20+S;
        if(tmp+16>rgC)throw std::runtime_error("insufficient polynomial scratch");
        auto m=m0(),n=n0();
        head(r8,"a",M,K,16,32);
        mov(1,r8.ud(6),m);
        for(int j=0;j<S/16;j++){
            add(1,r8.ud(5),n,16*j);
            load(1,GRF(20+16*j),block_2d(D16,16,32)|L1C_L3C,A64,r8);
        }
        mov(1,r17.f(0),2.0315f);
        mov(1,r17.f(1),-4.775f);
        for(int j=0;j<S/16;j++){
            int a=20+16*j,d=rgC+32*j;
            for(int off:{0,16}){
                for(int i=0;i<16;i++)
                    mov(16,GRF(d+off+i).bf(0)(1),GRF(d+off+i).f());
                for(int i=0;i<16;i++)
                    mul(16,GRF(tmp+i).f(),GRF(a+(off+i)/2).bf((i%2)*16)(1),r17.f(1));
                for(int i=0;i<16;i++)
                    mul(16,GRF(d+off+i).f(),GRF(d+off+i).bf(0)(1),r17.f(0));
                for(int i=0;i<16;i+=2)
                    add(32,GRF(d+off+i).f(),GRF(d+off+i).f(),GRF(tmp+i).f());
                // Adding zero also canonicalizes a negative zero result on
                // off-diagonal lanes. On the diagonal, +0 leaves the final
                // finite nonzero sum unchanged.
                for(int i=0;i<16;i+=2)
                    add(32,GRF(d+off+i).f(),GRF(d+off+i).f(),0.0f);
                Label skip;
                add(1,r6.d(0),m,-n);
                cmp(1|ne|f0[0],r6.d(0),16*j-off);
                jmpi(1|f0[0],skip);
                for(int i=0;i<16;i++)
                    add(1,GRF(d+off+i).f(i),GRF(d+off+i).f(i),3.4445f);
                mark(skip);
            }
        }
    }
    void writeback(){
        // The normal surface and its mirror both consume a single BF16 rounding.
        auto m=m0(),n=n0();
        add(16,r56.ud(),r18.ud(),n);
        mul(16,r56.ud(),r56.ud(),uint16_t(M));
        add(16,r56.ud(),r56.ud(),m);
        shl(16,r56.ud(),r56.ud(),1);
        for(int j=0;j<S/16;++j){
            for(int x=0;x<32;x++){
                int row=(!nt&&(cache&1024))?((x&~3)|((x&1)<<1)|((x&2)>>1)):x;
                if(swapped)mov(16,GRF(36+x/2).bf(x%2)(2),GRF(rgC+j*R+row).f());
                else mov(16,GRF(20+x/2).bf((x%2)*16)(1),GRF(rgC+j*R+row).f());
            }
            Label next;
            if(!swapped){
                add(1,r13.ud(5),n,j*16);
                for(int i=0;i<4;i++){
                    add(1,r13.ud(6),m,i*8);
                    store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(20+i*4));
                }
                // A diagonal workgroup already covers both triangles.
                cmp(1|eq|f0[0],null,r7.d(9),0);
                jmpi(1|f0[0],next);
            }
            if(!swapped)for(int x=0;x<32;x++)
                mov(16,GRF(36+x/2).uw(x%2)(2),GRF(20+x/2).uw((x%2)*16)(1));
            for(int i=0;i<2;i++){
                add(16,r57.ud(),r56.ud(),j*16*M*2+i*32);
                mov(16,r58.ud(0)(2),r57.ud(0)(1));
                add(16,r58.uq(),r13.uq(0),r58.ud(0)(2));
                store(16,D32|V8|L1WB_L3WB,A64,r58,GRF(36+i*8));
            }
            if(!swapped)mark(next);
        }
    }
    void emit(){
        nt=mode==0;swapped=mode==2;
        const int way=cache>>15;
        if(way && (way<3 || way>6 || !nt || K<512))
            throw std::runtime_error("invalid DPAS packet schedule");
        cache&=32767;
        if(mode<0||mode>2||M<1||K<32||N<1||std::max({M,N,K})>=32768||
           wm<2||wn<2||wm>16||wn>16||wm*wn>32||S<32||S>64||S%16||
           M%(R*wm)||N%(S*wn)||K%32||(!swapped&&(N!=M||wm*R!=wn*S))||
           unroll<1||unroll>8||stages<2||stages>3||cache<0||cache>=32768||
           ((cache&16384) && (mode!=0 || M!=K || S==48))||
           ((cache&2048)&&(swapped||S==48||((wm*wn)&(wm*wn-1)))))
            throw std::runtime_error("unsupported geometry");
        cluster=(!nt && (cache&2))?2:1;order=(cache&4)?1:0;
        inc=(R+S)/2;
        scratch=nt?0:S==64?8:16;
        T=20+stages*inc;rgC=T+scratch;
        if(rgC+R*S/16>252)throw std::runtime_error("GRF budget");
        externalName("arc_rank");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(256);
        requireLocalID(1);requireWorkgroup(16*wm*wn);
        for(auto name:{"a","b","c","tiles","scratch","prof"})newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();
        setDefaultAutoSWSB();setDefaultNoMask();
        prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        Label finish;
        // An optional coordinate per SIMD16 subgroup allows a packed
        // lower triangle, including workgroups crossing diagonal tiles.
        bool packed=cache&2048;
        if(!swapped){
            if(packed){
                shl(1,r7.ud(6),r0.ud(1),shift(wm*wn));
                shr(1,r7.ud(0),getLocalID(0).uw(0),4);
                add(1,r7.ud(6),r7.ud(6),r7.ud(0));
                shl(1,r7.ud(6),r7.ud(6),2);
            }else shl(1,r7.ud(6),r0.ud(1),2);
            add(1,r5.uq(0),getArgument("tiles"),r7.ud(6));
            load(1,r6,D32|L1C_L3C,A64,r5);
            if(packed){
                // Only the final workgroup may contain padding. No barrier
                // is used and the sentinel never becomes a surface offset.
                cmp(1|lt|f0[0],null,r6.d(0),0);
                jmpi(1|f0[0],finish);
            }
        }
        and_(16,r18.ud(),getLocalID(0).uw(0)(1),uint16_t(15));
        shr(1,r7.ud(0),getLocalID(0).uw(0),4);
        shr(1,r7.ud(4),r7.ud(0),shift(wn));
        and_(1,r7.ud(5),r7.ud(0),wn-1);
        if(nt){
            head(r8,"a",M,K,16,32);
            head(r9,"b",N,K,8,16);
        }else{
            head(r8,"a",K,M,8,16);
            head(r9,"b",K,N,16,16);
        }
        head(r13,"c",swapped?N:M,swapped?M:N,16,8);
        auto m=m0(),n=n0();
        if(swapped){
            mul(1,m,r0.ud(1),uint16_t(wm*R));
            mul(1,n,r0.ud(6),uint16_t(wn*S));
        }else{
            shr(1,m,r6.ud(0),16);and_(1,n,r6.ud(0),65535u);
            add(1,r7.d(9),m,-n);
        }
        if(packed){
            // A diagonal S x S square is covered by S/32 subgroups.
            and_(1,r7.ud(9),m,~unsigned(S-1));
            add(1,r7.d(9),r7.d(9),-n);
        }else{
            shl(1,r7.ud(7),r7.ud(4),5);
            mul(1,r7.ud(8),r7.ud(5),uint16_t(S));
            add(1,m,m,r7.ud(7));add(1,n,n,r7.ud(8));
        }
        if(nt)mov(1,r8.ud(6),m);
        else{
            shr(1,r8.ud(5),m,1);
            mov(16,r17.ud(),r8.ud());add(1,r17.ud(5),r17.ud(5),8);
        }
        mov(1,r9.ud(nt?6:5),n);
        for(int j=1;j<S/16;j++){
            mov(16,GRF(9+j).ud(),r9.ud());
            add(1,GRF(9+j).ud(nt?6:5),n,j*16);
        }
        for(int j=0;j<S/16;j+=cluster)if(cluster==2 && j+1<S/16)mov(1,GRF(9+j).ud(7),0x10f0fu);
        int ahead=(cache>>4)&15;
        const int phase=(cache>>12)&3;
        if(phase && (!ahead || swapped || (phase==3 && (nt||S<=32))))
            throw std::runtime_error("invalid symmetric prefetch");
        if(ahead){
            if(wm<2 || wn<2 || (unroll*stages)%2 || (nt&&S%wm) || R%wn || K%32)throw std::runtime_error("invalid prefetch tile");
            setup_pf();
            for(int p=0;p<ahead;p++)prefetch();
        }
        for(int p=0;p<stages-1;p++)load_next(p);
        if(way)packetStart(way);
        for(int r=0;r<R*S/16;r+=2)mov(32,GRF(rgC+r).ud(),0u);
        int total=K/16,period=stages*unroll;

        int loops=(total-std::max(stages-1+int(way>=4),2*ahead))/period;
        if(loops<=0)throw std::runtime_error("K too short");
        mov(1,r7.d(3),loops);
        Label l;
        mark(l);
        for(int p=0;p<period;p++){
            if(ahead&&phase)spaced_fetch(phase,p);
            else if(ahead&&p%2==0)prefetch();
            if(way)packetStep(p,stages+1,way);
            else{load_next(p+stages-1);calc(p);}
        }
        add(1|nz|f0[0],r7.d(3),r7.d(3),-1);
        jmpi(1|f0[0],l);
        int tail=total-loops*period;
        for(int p=0;p<tail;p++){
            if(way){packetStep(p,tail-p,way);continue;}
            if(p+stages-1<tail) load_next(p+stages-1);
            calc(p);
        }

        if(cache&16384)polynomial();
        writeback();
        if(packed)mark(finish);
        epilogue();
    }
    AxelGram(int *v):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        M=v[0];K=v[1];N=v[2];S=v[3];wm=v[4];wn=v[5];unroll=v[6];stages=v[7];mode=v[8];cache=v[9];
        emit();
    }
};

std::vector<uint8_t> generate_rank(int *config) {
    return AxelGram(config).getBinary();
}

// Small row Gram matrices have only a handful of output elements. Parallelize
// the dot products along K, with two consecutive DPAS instructions per stripe.
struct StripedGram final:ELFCodeGenerator<HW::Xe2> {
    void header(GRF q,const char* name,int rows,int pitch,int width,int height){
        mov(16,q.ud(),0u);
        mov(1,q.uq(0),getArgument(name));
        mul(1,q.ud(2),r0.ud(7),uint16_t(rows));
        mul(1,q.ud(2),q.ud(2),uint16_t(pitch));
        add(1,q.uq(0),q.uq(0),q.ud(2));
        mov(1,q.ud(2),pitch-1);mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),pitch-1);mov(1,q.ud(7),width-1+((height-1)<<8));
    }
    StripedGram(int rows,int k):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        if((rows!=4 && rows!=8)||k%512 || k<512 || k>=32768)
            throw std::invalid_argument("Invalid striped reduction");
        externalName("arc_striped");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(128);
        requireWorkgroup(16);
        for(auto key:{"a","b","c","scratch","profile"})newArgument(key,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        header(r8,"a",rows,k*2,16,rows);
        header(r9,"b",rows,k*2,8,16);
        header(r10,"c",16*rows,64,16,rows);
        shl(1,r8.ud(5),r0.ud(1),5);
        shl(1,r9.ud(5),r0.ud(1),4);
        mul(1,r10.ud(6),r0.ud(1),uint16_t(rows));
        for(int i=0;i<rows;i++)mov(16,GRF(48+i).f(),0.f);
        mov(1,r7.d(0),k/512);
        Label loop;
        mark(loop);
        for(int p=0;p<2;p++){
            load(1,GRF(16+4*p),block_2d(D16,16,rows)|L1C_L3C,A64,r8);
            load(1,GRF(24+8*p),block_2d(D32,8,16)|transpose|L1C_L3C,A64,r9);
            add(1,r8.ud(5),r8.ud(5),p?496:16);
            add(1,r9.ud(5),r9.ud(5),p?248:8);
        }
        for(int p=0;p<2;p++)dpas(16,8,rows,r48.f(),r48.f(),GRF(24+8*p).bf(),GRF(16+4*p).bf());
        add(1|nz|f0[0],r7.d(0),r7.d(0),-1);
        jmpi(1|f0[0],loop);
        store(1,block_2d(D32,16,rows)|L1WB_L3WB,A64,r10,r48);
        epilogue();
    }
};
std::vector<uint8_t> generate_striped(int rows,int k) {
    return StripedGram(rows,k).getBinary();
}

// A short K still uses DPAS: serial FP32 FMAs can round differently when
// two BF16 products nearly cancel. Pack four rows without expanding B in memory.
struct ShortProduct final:ELFCodeGenerator<HW::Xe2> {
    void surface(GRF q,const char* name,int rows,int cols,int height){
        mov(16,q.ud(),0u);mov(1,q.uq(0),getArgument(name));
        mul(1,q.ud(2),r0.ud(7),uint16_t(rows));
        mul(1,q.ud(2),q.ud(2),uint16_t(2*cols));
        add(1,q.uq(0),q.uq(0),q.ud(2));
        mov(1,q.ud(2),2*cols-1);mov(1,q.ud(3),rows-1);
        mov(1,q.ud(4),2*cols-1);mov(1,q.ud(7),15+((height-1)<<8));
        shl(1,q.ud(5),r0.ud(1),5);
    }
    ShortProduct(int m,int n):ELFCodeGenerator(Product{ProductFamily::BMG,0}){
        if(m%4 || n%32 || m<4 || n<32 || m>=65536 || n>=32768)
            throw std::invalid_argument("Invalid short product");
        externalName("arc_short");
        requireSIMD(16);requireDPAS();requireStatelessWrites();requireGRF(128);
        requireWorkgroup(16);
        for(auto key:{"a","b","c","scratch","profile"})newArgument(key,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        mov(1,r8.uq(0),getArgument("a"));
        mul(1,r8.ud(2),r0.ud(7),uint16_t(m/4));
        add(1,r8.ud(2),r8.ud(2),r0.ud(6));
        shl(1,r8.ud(2),r8.ud(2),5);
        add(1,r8.uq(0),r8.uq(0),r8.ud(2));
        load(1,r16,D32|V8T|L1C_L3C,A64,r8);
        surface(r9,"b",4,n,16);
        mov(1,r9.ud(7),0x10f0fu);
        load(1,r24,block_2d(D16,16,16,2)|vnni|L1C_L3C,A64,r9);
        surface(r10,"c",m,n,4);
        shl(1,r10.ud(6),r0.ud(6),2);
        mov(32,r18.ud(),0u);
        for(int i=0;i<4;i++)mov(4,GRF(18+i/2).uw((i%2)*16)(1),r16.uw(i*4)(1));
        for(int i=0;i<8;i+=2)mov(32,GRF(48+i).ud(),0u);
        for(int i=0;i<2;i++){
            auto q=GRF(48+i*4);
            dpas(16,8,4,q.f(),q.f(),GRF(24+i*8).bf(),r18.bf());
        }
        for(int i=0;i<8;i++)mov(16,GRF(56+i/2).bf((i%2)*16)(1),GRF(48+i).f());
        store(1,block_2d(D16,16,4)|L1WB_L3WB,A64,r10,r56);
        add(1,r10.ud(5),r10.ud(5),16);
        store(1,block_2d(D16,16,4)|L1WB_L3WB,A64,r10,r58);
        epilogue();
    }
};
std::vector<uint8_t> generate_short(int m,int n){
    return ShortProduct(m,n).getBinary();
}
