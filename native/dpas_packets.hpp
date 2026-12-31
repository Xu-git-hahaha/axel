    // nGEN packet scheduling for full BF16 row tiles. Steady state and
    // drain use the same stage indices. The next B packet can reuse the
    // slot just consumed by a complete chain of four DPAS instructions.
    void packetA(int p){
        auto hint=cache&1?L1UC_L3C:L1C_L3C;
        load(1,aa(p),block_2d(D16,16,32)|hint,A64,r8);
        add(1,r8.ud(5),r8.ud(5),16);
    }
    void packetB(int p,int j){
        auto hint=cache&1?L1UC_L3C:L1C_L3C;
        auto hdr=GRF(9+j);
        int count=std::min(cluster,S/16-j);
        if(nt)load(1,bb(p,j),block_2d(D32,8,16)|transpose|hint,A64,hdr);
        else load(1,bb(p,j),block_2d(D16,16,16,count)|vnni|hint,A64,hdr);
        add(1,hdr.ud(nt?5:6),hdr.ud(nt?5:6),nt?8:16);
    }
    void packetStart(int way){
        if(way==6)packetA(stages-1);
        if(way>=4)
            for(int j=0;j<S/16;j+=cluster)packetB(stages-1,j);
    }
    void packetStep(int p,int left,int way){
        int live=p%stages;
        int next=(p+stages-1)%stages;
        bool wantA=left>(way==6?stages:stages-1);
        bool wantB=left>(way>=4?stages:stages-1);
        if(wantA && (way==3 || way==4))packetA(next);
        for(int j=0;j<S/16;j+=cluster){
            if(wantB && way==3)packetB(next,j);
            for(int q=j;q<std::min(j+cluster,S/16);q++)
                for(int i=0;i<4;i++){
                    auto d=cc(i,q);
                    InstructionModifier mod=16;
                    if((cache&512) && i<3)mod|=Atomic;
                    dpas(mod,8,8,d.f(),d.f(),bb(live,q).bf(),GRF(aa(live).getBase()+4*i).bf());
                }
            if(j==0 && way==5 && wantA)packetA(next);
            if(wantB && way>=4)packetB(live,j);
        }
        if(wantA && way==6)packetA(live);
    }
