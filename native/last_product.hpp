    // The command list owns a table of pairs (BF16 working copy, FP32
    // master). Element 3 stores the FP32 per-matrix scale in its low bits.
    void load_state(){
        shl(1,r21.ud(2),r0.ud(7),5);
        add(1,r21.uq(0),getArgument("c"),r21.ud(2));
        mov(1,r22.uq(0),getArgument("coef"));
        load(1,r23,D32|V8T|L1C_L3C,A64,r21);
        load(1,r22,D32|V4T|L1C_L3C,A64,r22);
    }
    int master_tile() const { return early_master ? rgC+64 : 24; }

    void read_master(){
        auto m=r7.ud(1),n=r7.ud(2);
        if(early_master && master_tile()+64>grfs-4)
            throw std::runtime_error("Insufficient space for read-ahead");
        if(rgC<88)throw std::runtime_error("Insufficient space for the FP32 tile");
        mul(1,r22.f(3),r22.f(3),r23.f(6));
        mov(16,r18.ud(),r13.ud());
        mov(16,r19.ud(),r13.ud());
        mov(1,r18.uq(0),r23.uq(0));
        mov(1,r19.uq(0),r23.uq(1));
        mov(1,r19.ud(2),4*N-1);
        mov(1,r19.ud(4),4*N-1);
        mov(1,r18.ud(7),(7<<8)+15);
        mov(1,r19.ud(7),(7<<8)+15);
        // The master is disjoint from both live operand rings during read-ahead.
        for(int j=0;j<2;++j){
            add(1,r19.ud(5),n,j*16);
            for(int i=0;i<4;++i){
                add(1,r19.ud(6),m,i*8);
                load(1,GRF(master_tile()+32*j+8*i),block_2d(D32,16,8)|L1C_L3C,A64,r19);
            }
        }
    }
    void apply_product(){
        if(!early_master)read_master();
        auto m=r7.ud(1),n=r7.ud(2);
        for(int j=0;j<2;++j){
            add(1,r19.ud(5),n,j*16);
            add(1,r18.ud(5),n,j*16);
            for(int i=0;i<4;++i){
                const int src=cc(i,j).getBase(),p=master_tile()+32*j+8*i;
                for(int x=0;x<8;++x)
                    mov(16,GRF(src+x).bf(0)(1),GRF(src+x).f());
                for(int x=0;x<8;x+=2)
                    mul(32,GRF(p+x).f(),GRF(p+x).f(),r22.f(0));
                for(int x=0;x<8;++x)
                    mul(16,GRF(src+x).f(),GRF(src+x).bf(0)(1),r22.f(3));
                for(int x=0;x<8;x+=2)
                    add(32,GRF(p+x).f(),GRF(p+x).f(),-GRF(src+x).f());
                add(1,r19.ud(6),m,i*8);
                store(1,block_2d(D32,16,8)|L1WB_L3WB,A64,r19,GRF(p));
                for(int x=0;x<8;++x)
                    mov(16,GRF(src+x/2).bf(16*(x%2))(1),GRF(p+x).f());
                add(1,r18.ud(6),m,i*8);
                store(1,block_2d(D16,16,8)|L1WB_L3WB,A64,r18,GRF(src));
            }
        }
    }
