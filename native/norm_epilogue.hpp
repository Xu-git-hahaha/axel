    void strip_headers() {
        if(rgC<104 || S!=64 || N!=1536) throw std::runtime_error("strip geometry");
        head(r15,"tags",M,48,1,8);
        head(r16,"c",M,N,8,8);
        shr(1,r15.ud(5),n0(),6);
        and_(1,r6.ud(0),n0(),511);
        shr(1,r6.ud(1),n0(),9);
        shl(1,r6.ud(1),r6.ud(1),8);
        shr(1,r13.ud(5),r6.ud(0),2);
        add(1,r13.ud(5),r13.ud(5),r6.ud(1));
        shr(1,r16.ud(5),r6.ud(0),3);
        add(1,r16.ud(5),r16.ud(5),r6.ud(1));
        add(1,r16.ud(5),r16.ud(5),128);
        mov(16,r17.ud(),r16.ud());
        add(1,r17.ud(5),r17.ud(5),64);
    }
    // Compress 8 rows of 64 BF16 elements independently. Each row shares
    // a four-bit exponent interval or stores all exponent bits on overflow.
    void strip_store(int i){
        for (int j:{13,15,16,17})add(1,GRF(j).ud(6),m0(),8*i);
        for(int q=0;q<16;q++)
            rol(32,GRF(68+q).uw(),GRF(20+q).uw(),uint16_t(1));
        for(int q=0;q<4;q++) {
            min_(32,GRF(84+q).uw(),GRF(68+q).uw(),GRF(72+q).uw());
            min_(32,GRF(88+q).uw(),GRF(76+q).uw(),GRF(80+q).uw());
            max_(32,GRF(92+q).uw(),GRF(68+q).uw(),GRF(72+q).uw());
            max_(32,GRF(96+q).uw(),GRF(76+q).uw(),GRF(80+q).uw());
        }
        for(int q=0;q<4;q++){
            min_(32,GRF(84+q).uw(),GRF(84+q).uw(),GRF(88+q).uw());
            max_(32,GRF(92+q).uw(),GRF(92+q).uw(),GRF(96+q).uw());
        }
        for (int q=0;q<4;q+=2) for(int h=0;h<2;h++){
            int base=68+8*h+q;
            and_(32,GRF(20+4*h+q).ud(),GRF(base).ud(),0x00ff00ffu);
            shl(32,GRF(28+4*h+q).ud(),GRF(base+4).ud(),8);
            and_(32,GRF(28+4*h+q).ud(),GRF(28+4*h+q).ud(),0xff00ff00u);
        }
        for(int q=0;q<8;q+=2)
            or_(32,GRF(20+q).ud(),GRF(20+q).ud(),GRF(28+q).ud());
        for(int x=0;x<8;x++) for(int h=0;h<2;h++)
            mov(8,GRF(56+x).ud(8*h)(1),GRF(20+h*4+x/2).ud((x%2)*8)(1));
        store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r13,r56);
        for(int n=64,d=0;n>=8;n/=2,d^=4) for(int q=0;q<n;q+=32){
            auto a=GRF(84+d+2*(q/32)),b=GRF(92+d+2*(q/32));
            min_(std::min(32,n),GRF(88-d+q/32).uw(),a.uw(0)(2),a.uw(1)(2));
            max_(std::min(32,n),GRF(96-d+q/32).uw(),b.uw(0)(2),b.uw(1)(2));
        }
        shr(8,r100.uw(),r84.uw(),uint16_t(8));
        shr(8,r101.uw(),r92.uw(),uint16_t(8));
        add(8,r102.w(),r101.w(),-r100.w());
        cmp(8|ge|f0[0],r102.w(),int16_t(16));
        mov(8|f0[0],r100.uw(),uint16_t(256));
        mov(1,GRF(rgC<112?102:104).uw(0),f0[0]);
        mov(8,r103.ud(),r100.uw());
        store(1,block_2d(D32,1,8)|L1WB_L3WB,A64,r15,r103);
        Label ready;
        for(int half=0;half<2;half++){
            if(half){
                and_(1|ze|f0[0],GRF(rgC<112?101:105).uw(0),GRF(rgC<112?102:104).uw(0),uint16_t(255));
                jmpi(1|f0[0],ready);
            }
            for(int q=0;q<4;q+=2) {
                const int h=half*4;
                shr(32,GRF(20+q).ud(),GRF(68+q).ud(),8+h);
                shr(32,GRF(24+q).ud(),GRF(72+q).ud(),4+h);
                if(!half)and_(32,GRF(28+q).ud(),GRF(76+q).ud(),0x0f000f00u);
                else shr(32,GRF(28+q).ud(),GRF(76+q).ud(),4);
                if(!half)shl(32,GRF(32+q).ud(),GRF(80+q).ud(),4);
                else and_(32,GRF(32+q).ud(),GRF(80+q).ud(),0xf000f000u);
                and_(32,GRF(20+q).ud(),GRF(20+q).ud(),0x000f000fu);
                and_(32,GRF(24+q).ud(),GRF(24+q).ud(),0x00f000f0u);
                if(half)and_(32,GRF(28+q).ud(),GRF(28+q).ud(),0x0f000f00u);
                else and_(32,GRF(32+q).ud(),GRF(32+q).ud(),0xf000f000u);
                or_(32,GRF(20+q).ud(),GRF(20+q).ud(),GRF(24+q).ud());
                or_(32,GRF(28+q).ud(),GRF(28+q).ud(),GRF(32+q).ud());
                or_(32,GRF(64+q).ud(),GRF(20+q).ud(),GRF(28+q).ud());
            }
            store(1,block_2d(D32,8,8)|L1WB_L3WB,A64,GRF(16+half),r64);
        }
        mark(ready);
    }
// Inside the nGEN emitter. Keep the same eight-input FP32 tree as _multi_norm.
// Each source has already been rounded to the BF16 value that will be written.
    void sqfour(int src,int dst){
        // Input is 8x16 BF16, already rounded exactly for the gradient.
        for(int j=0;j<4;j+=2){
            shl(32,GRF(36+j).ud(),GRF(src+j).ud(),16);
            and_(32,GRF(40+j).ud(),GRF(src+j).ud(),0xffff0000u);
        }
        for(int j=0;j<4;j+=2)mul(32,GRF(40+j).f(),GRF(40+j).f(),GRF(40+j).f());
        for(int j=0;j<4;j++)
            mad(16,GRF(40+j).f(),GRF(40+j).f(),GRF(36+j).f(),GRF(36+j).f());
        for(int j=0;j<2;j++){
            mov(16,GRF(44+j).ud(),GRF(40+2*j).ud(0)(2));
            mov(16,GRF(46+j).ud(),GRF(40+2*j).ud(1)(2));
        }
        add(32,r40.f(),r44.f(),r46.f());
        mov(16,r44.ud(),r40.ud(0)(2));
        mov(16,r45.ud(),r40.ud(1)(2));
        add(16,GRF(dst).f(),r44.f(),r45.f());
    }
    void partial(bool transpose_input){
        auto m=m0(),n=n0();
        const bool packed=(cache&131072)!=0;
        GRF sums(transpose_input||packed?18:17);
        if(packed)strip_headers();
        if(rgC<60)throw std::runtime_error("scratch");
        shr(1,sums.ud(5),n,3);
        for(int i=0;i<R/8;i++){
            add(1,r13.ud(6),m,i*8);
            add(1,sums.ud(6),m,i*8);
            for(int j=0;j<S/16;j++){
                if(!packed)add(1,r13.ud(5),n,j*16);
                int src=cc(i,j).getBase(),dest=20+4*j;
                for(int x=0;x<8;x++){
                    int col=transpose_input?((x&4)+2*(x&1)+((x&2)>>1)):x;
                    mov(16,GRF(dest+x/2).bf((x%2)*16)(1),GRF(src+col).f());
                }
                if(!packed)store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r13,GRF(dest));
                sqfour(dest,48+j);
            }
            if(packed)strip_store(i);
            int width=S==32?4:8;
            for(int j=0;j<S/16;j++){
                for(int p=0;p<8;p++)
                    mov(2,GRF(52+p*width/16).ud((p*width)%16+2*j)(1),GRF(48+j).ud(2*p)(1));
            }
            store(1,block_2d(D32,S/8,8)|L1WB_L3WB,A64,sums,r52);
        }
    }
