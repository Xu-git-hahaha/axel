#include <axel/detail/gram.hpp>
#include <algorithm>
#include <cstdio>

using axel::detail::GramLayout;

static void check_layout(GramLayout tile) {
    auto table=tile.coordinates();
    int tiles=tile.side/32;
    std::vector<unsigned char> written(tiles*tiles,0);
    auto mark=[&](int row,int col) {
        if(row<0 || row>=tile.side || col<0 || col>=tile.side ||
           row%32 || col%32 || written[row/32*tiles+col/32]++)
            throw std::runtime_error("Invalid or repeated Gram output");
    };
    int groups=tile.entries_per_group();
    if(table.empty() || table.size()%groups)
        throw std::runtime_error("Partial workgroup");
    bool padding=false;
    for(auto value:table) {
        if(value==UINT32_MAX) {
            if(!tile.packed)throw std::runtime_error("Unexpected padding");
            padding=true;
            continue;
        }
        if(padding)throw std::runtime_error("Nonterminal padding");
        int i=value>>16,j=value&65535;
        if(j>i || j%tile.width)throw std::runtime_error("Invalid lower triangle");
        // Decode the same offsets as the SIMD16 workgroup. Treat each
        // 32 x 32 block as a distinct output, including mirrored stores.
        for(int lane=0;lane<(tile.packed?1:tile.subgroups());lane++) {
            int wn=tile.span/tile.width;
            int r=i+32*(lane/wn),c=j+tile.width*(lane%wn);
            bool reflect=tile.packed ? r/tile.width*tile.width!=c : i!=j;
            for(int q=0;q<tile.width;q+=32) {
                mark(r,c+q);
                if(reflect)mark(c+q,r);
            }
        }
    }
    if(std::find(written.begin(),written.end(),0)!=written.end())
        throw std::runtime_error("Missing Gram output");
}
int main() try {
    for(int side=192;side<=3072;side+=64)
        for(int batch:{1,2,4,5,10,12,30})
            for(int inner:{side,2*side,2*side+32})
                for(bool transpose:{false,true})
                    check_layout(axel::detail::gram_layout(side,inner,batch,transpose));
    for(int side:{4096,8192,16384,32512})
        for(bool transpose:{false,true})
            check_layout(axel::detail::gram_layout(side,side,2,transpose));
    std::puts("Gram coordinate coverage passed");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
