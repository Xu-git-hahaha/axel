    // Each prefetch header advances 32 reduction elements. Dispatch the
    // same requests over two consecutive K=16 packets without splitting
    // any accumulator. Prologue fetches and the unprefetched tail stay put.
    void spaced_fetch(int phase,int tick){
        auto policy=(cache&256)?L1UC_L3C:L1C_L3C;
        bool odd=tick&1;
        if(odd==(phase==2)){
            load(1,null,block_2d(D16,R,prefetch_rows())|policy,A64,r14);
            add(1,r14.ud(nt?5:6),r14.ud(nt?5:6),32);
        }
        if(nt){
            if(odd!=(phase==2)){
                load(1,null,block_2d(D16,32,S/wm)|policy,A64,r15);
                add(1,r15.ud(5),r15.ud(5),32);
            }
        }else for(int j=0;j<S;j+=32){
            bool later=phase==3?j!=0:phase==1;
            if(odd==later){
                auto h=GRF(15+j/32);
                load(1,null,block_2d(D16,std::min(S-j,32),32/wm)|policy,A64,h);
                add(1,h.ud(6),h.ud(6),32);
            }
        }
    }
