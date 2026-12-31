// The key and query adjoints share three ordered state contractions. A
// subgroup owns eight consecutive tokens and sixteen feature channels.
struct KeyAdjoint final : ELFCodeGenerator<HW::Xe2> {
    int T,H,V,D;
    void surface(GRF h,const char* name,int pitch,int height,int w,int rows) {
        mov(16,h.ud(),0u);
        mov(1,h.uq(0),getArgument(name));
        mov(1,h.ud(2),uint32_t(pitch-1));
        mov(1,h.ud(3),uint32_t(height-1));
        mov(1,h.ud(4),uint32_t(pitch-1));
        mov(1,h.ud(7),uint32_t((rows-1)*256+w-1));
    }
    void setup() {
        auto time=r7.ud(0),chunk=r7.ud(1),z=r7.ud(2),col=r7.ud(3),x=r7.ud(4);
        auto key=r7.ud(5),local=r7.ud(6),start=r7.ud(7),head=r0.ud(7);
        int shift=0;while((1<<shift)<V/H)shift++;
        shl(1,time,r0.ud(6),3);
        shr(1,chunk,time,6);
        mul(1,z,chunk,uint16_t(V));
        add(1,z,z,head);
        shl(1,col,r0.ud(1),4);
        mul(1,x,head,uint16_t(D));
        shr(1,key,head,uint16_t(shift));
        mul(1,key,key,uint16_t(D));
        add(1,key,key,col);
        and_(1,local,time,63u);
        shl(1,start,chunk,6);
        // Prefix is contiguous per block, beta is time-major.
        shl(1,r7.ud(8),z,8);
        add(1,r23.uq(0),getArgument("prefix"),r7.ud(8));
        shl(1,r7.ud(9),local,2);
        add(1,r27.uq(0),r23.uq(0),r7.ud(9));
        load(1,r24,D32|V8T|L1C_L3C,A64,r27);
        add(1,r23.uq(0),r23.uq(0),252);
        load(1,r25,D32|L1C_L3C,A64,r23);
        mul(1,r7.ud(8),time,uint16_t(V));
        add(1,r7.ud(8),r7.ud(8),head);
        shl(1,r7.ud(8),r7.ud(8),1);
        add(1,r27.uq(0),getArgument("beta"),r7.ud(8));
        mov(8,r29.uw(0)(1),Immediate::uv(0,1,2,3,4,5,6,7));
        mul(8,r28.ud(0)(2),r29.uw(0)(1),uint16_t(2*V));
        add(8,r28.uq(),r27.uq(0),r28.ud(0)(2));
        load(8,r26,D16U32|L1C_L3C,A64,r28);
        surface(r8,"dy",2*V*D,T,16,8);
        for(int i=0;i<3;i++){
            GRF a(8+i);
            if(i){
                mov(16,a.ud(),r8.ud());
                mov(1,a.uq(0),getArgument(i==1?"adjusted":"raw"));
            }
            mov(1,a.ud(5),x);
            mov(1,a.ud(6),time);
        }
        surface(r11,"history",2*D,T*V/64*D,8,16);
        mul(1,r11.ud(6),z,uint16_t(D));
        add(1,r11.ud(6),r11.ud(6),col);
        mov(16,r12.ud(),r11.ud());
        mov(1,r12.uq(0),getArgument("dh"));
        surface(r13,"q",2*H*D,T,16,8);
        mov(1,r13.ud(5),key);mov(1,r13.ud(6),time);
        mov(16,r14.ud(),r13.ud());
        mov(1,r14.uq(0),getArgument("k"));
        load(1,r192,block_2d(D16,16,8)|L1C_L3C,A64,r13);
        load(1,r196,block_2d(D16,16,8)|L1C_L3C,A64,r14);
        for(auto h:{r13,r14}){
            mov(1,h.ud(7),15+15*256);
            mov(1,h.ud(6),start);
        }
        surface(r15,"ds",128*V,T,16,8);
        shl(1,r15.ud(5),head,6);mov(1,r15.ud(6),time);
        mov(16,r16.ud(),r15.ud());
        mov(1,r16.uq(0),getArgument("da"));
        mov(16,r17.ud(),r15.ud());
        mov(1,r17.ud(7),3+15*256);
        add(1,r17.ud(5),r17.ud(5),local);
        shr(1,r17.ud(5),r17.ud(5),1);
        mov(1,r17.ud(6),start);
        mov(16,r18.ud(),r17.ud());
        mov(1,r18.uq(0),getArgument("da"));
        surface(r19,"scaled",64,T*V*D/32,16,8);
        mul(1,r19.ud(6),z,uint16_t(2*D));
        shl(1,r7.ud(8),r0.ud(1),3);
        add(1,r19.ud(6),r19.ud(6),r7.ud(8));
        surface(r20,"terms",V*D,T,4,8);
        add(1,r20.ud(5),x,col);
        shr(1,r20.ud(5),r20.ud(5),2);
        mov(1,r20.ud(6),time);
        mov(16,r21.ud(),r8.ud());
        mov(1,r21.uq(0),getArgument("dq"));
        add(1,r21.ud(5),x,col);
        shl(1,r7.ud(8),z,3);
        and_(1,r7.ud(9),r0.ud(6),7u);
        add(1,r7.ud(8),r7.ud(8),r7.ud(9));
        mul(1,r7.ud(8),r7.ud(8),uint16_t(D));
        add(1,r7.ud(8),r7.ud(8),col);
        shl(1,r7.ud(8),r7.ud(8),2);
        add(1,r22.uq(0),getArgument("cross"),r7.ud(8));
        add(16,r25.f(),r25.f(0),-r24.f());
        exp(16,r24.f(),r24.f());
        exp(16,r25.f(),r25.f());
        shl(8,r26.ud(),r26.ud(),16);
        mov(1,r7.f(10),float(1./std::sqrt(double(D))));
    }
    void states(int i) {
        int slot=80+28*(i%3);
        for(int j=0;j<2;j++) {
            GRF h(11+j);
            load(1,GRF(slot+8*j),block_2d(D32,8,16)|transpose|L1C_L3C,A64,h);
            add(1,h.ud(5),h.ud(5),8);
        }
        for(int j=0;j<3;j++) {
            GRF h(8+j);
            load(1,GRF(slot+16+4*j),block_2d(D16,16,8)|L1C_L3C,A64,h);
            add(1,h.ud(5),h.ud(5),16);
        }
    }
    void scores(int i) {
        int slot=80+40*(i%2);
        for(int j=0;j<2;j++) {
            GRF h(13+j),a(15+j),b(17+j);
            load(1,GRF(slot+8*j),block_2d(D16,16,16)|vnni|L1C_L3C,A64,h);
            load(1,GRF(slot+16+4*j),block_2d(D16,16,8)|L1C_L3C,A64,a);
            load(1,GRF(slot+24+4*j),block_2d(D32,4,16)|transpose|L1C_L3C,A64,b);
            add(1,h.ud(6),h.ud(6),16);
            add(1,a.ud(5),a.ud(5),16);
            add(1,b.ud(6),b.ud(6),16);
        }
        load(1,GRF(160+8*i),block_2d(D32,16,8)|L1C_L3C,A64,r19);
        add(1,r19.ud(6),r19.ud(6),D/2);
    }
    void unpack(int src,int dst) {
        for(int i=0;i<4;i++){
            mov(16,GRF(dst+i).uw(0)(1),GRF(src+i).uw(0)(2));
            mov(16,GRF(dst+i).uw(16)(1),GRF(src+i).uw(1)(2));
        }
    }
    void solve() {
        // Three independent chains, all in ascending order along K.
        for(int i=0;i<3;i++)states(i);
        for(int i=0;i<D/16;i++){
            int slot=80+28*(i%3);
            dpas(16,8,8,r32.f(),i?r32.f():null.f(),GRF(slot).bf(),GRF(slot+16).bf());
            dpas(16,8,8,r40.f(),i?r40.f():null.f(),GRF(slot+8).bf(),GRF(slot+20).bf());
            dpas(16,8,8,r48.f(),i?r48.f():null.f(),GRF(slot).bf(),GRF(slot+24).bf());
            if(i+3<D/16)states(i+3);
        }
        scores(0);
        for(int i=0;i<8;i++){
            mul(16,GRF(32+i).f(),GRF(32+i).f(),r24.f(i));
            mul(16,GRF(40+i).f(),GRF(40+i).f(),r25.f(i));
        }
        for(int i=0;i<8;i++){
            mul(16,GRF(32+i).f(),GRF(32+i).f(),r7.f(10));
            mov(16,GRF(64+i).f(),GRF(40+i).f());
        }
        for(int i=0;i<4;i++){
            if(i<3)scores(i+1);
            int slot=80+40*(i%2);
            unpack(slot+24,slot+32);
            unpack(slot+28,200+4*i);
            dpas(16,8,8,r32.f(),r32.f(),GRF(slot+8).bf(),GRF(slot+16).bf());
            dpas(16,8,8,r40.f(),r40.f(),GRF(slot).bf(),GRF(slot+32).bf());
            dpas(16,8,8,r56.f(),i?r56.f():null.f(),GRF(slot+8).bf(),GRF(slot+20).bf());
        }
        for(int i=0;i<4;i++)dpas(16,8,8,r40.f(),r40.f(),GRF(160+i*8).bf(),GRF(200+i*4).bf());
    }
    void finish_keys() {
        for(int i=0;i<8;i++) {
            mov(16,GRF(80+i).f(),GRF(196+i/2).bf(i%2*16)(1));
            mul(16,GRF(48+i).f(),GRF(48+i).f(),r24.f(i));
            mov(16,GRF(88+i/2).bf(i%2*16)(1),GRF(32+i).f());
        }
        store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r21,r88);
        mov(1,r21.uq(0),getArgument("dk"));
        for(int i=0;i<4;i++)mul(16,GRF(92+i).f(),GRF(65+i*2).f(),GRF(81+2*i).f());
        for(int i=0;i<4;i++)mad(16,GRF(92+i).f(),GRF(92+i).f(),GRF(64+i*2).f(),GRF(80+2*i).f());
        add(16,r92.f(),r92.f(),r93.f());
        add(16,r94.f(),r94.f(),r95.f());
        add(16,r92.f(),r92.f(),r94.f());
        store(1,D32|V16T|L1WB_L3WB,A64,r22,r92);
        for(int i=0;i<8;i+=2)add(32,GRF(56+i).f(),GRF(56+i).f(),-GRF(48+i).f());
        for(int i=0;i<8;i++) {
            mul(16,GRF(96+i).f(),GRF(192+i/2).bf(i%2*16)(1),GRF(32+i).f());
            mul(16,GRF(104+i).f(),GRF(56+i).f(),GRF(80+i).f());
            mul(16,GRF(112+i).f(),GRF(40+i).f(),GRF(80+i).f());
            mad(16,GRF(48+i).f(),GRF(40+i).f(),r26.f(i),GRF(56+i).f());
        }
        for(int i=0;i<8;i++)mov(16,GRF(88+i/2).bf(i%2*16)(1),GRF(48+i).f());
        store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r21,r88);
        for(int j=8;j;j/=2) {
            for(int i=0;i<24;i++)mov(j,GRF(120+i).ud(),GRF(96+i).ud(j)(1));
            for(int i=0;i<24;i++)add(j,GRF(96+i).f(),GRF(96+i).f(),GRF(120+i).f());
        }
        mov(32,r144.ud(),0u);
        for(int i=0;i<8;i++)for(int j=0;j<3;j++)
            mov(1,GRF(144+i/4).ud(i%4*4+j),GRF(96+j*8+i).ud(0));
        store(1,block_2d(D32,4,8)|L1WB_L3WB,A64,r20,r144);
    }
    KeyAdjoint(int t,int h,int v,int d)
        : ELFCodeGenerator(Product{ProductFamily::BMG,0}),T(t),H(h),V(v),D(d) {
        externalName("arc_keys");requireSIMD(16);
        requireDPAS();requireStatelessWrites();requireGRF(256);requireWorkgroup(16);
        for(auto name:{"q","k","beta","prefix","history","dh","dy","adjusted","raw",
                       "ds","da","dq","dk","terms","cross","scaled","scratch","prof"})
            newArgument(name,ExternalArgumentType::GlobalPtr);
        finalizeInterface();setDefaultAutoSWSB();setDefaultNoMask();prologue();
        or_(1,cr0.ud(0),cr0.ud(0),0x400004C0u);
        setup();solve();finish_keys();
        epilogue();
    }
};
std::vector<uint8_t> generate_keys(int t,int h,int v,int d) {
    return KeyAdjoint(t,h,v,d).getBinary();
}
