    // Sixteen independent groups of eight BF16 inputs. The reduce phase
    // starts from these rounded partials, so preserve every tree edge.
    void leaf(int src,int dst){
        for(int j=0;j<4;j+=2){
            shl(32,GRF(112+j).ud(),GRF(src+j).ud(),16);
            and_(32,GRF(116+j).ud(),GRF(src+j).ud(),0xffff0000u);
        }
        for(int j=0;j<4;j+=2)mul(32,GRF(116+j).f(),GRF(116+j).f(),GRF(116+j).f());
        for(int j=0;j<4;j++)
            mad(16,GRF(116+j).f(),GRF(116+j).f(),GRF(112+j).f(),GRF(112+j).f());
        for(int j=0;j<2;j++){
            mov(16,GRF(120+j).ud(),GRF(116+2*j).ud(0)(2));
            mov(16,GRF(122+j).ud(),GRF(116+2*j).ud(1)(2));
        }
        add(32,r116.f(),r120.f(),r122.f());
        mov(16,r120.ud(),r116.ud(0)(2));
        mov(16,r121.ud(),r116.ud(1)(2));
        add(16,GRF(dst).f(),r120.f(),r121.f());
    }
