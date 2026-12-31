#include <axel/runtime.hpp>
#include <sstream>
#include <algorithm>

std::vector<uint8_t> generate_forge(int*);
std::vector<uint8_t> generate_tn(int*);
std::vector<uint8_t> generate_group_tn(int,int);
namespace axel {
void Graph::flush_tn() {
    if(deferred.empty())return;
    std::map<int,std::vector<DeferredTN>> groups;
    for(auto& p:deferred)groups[p.k].push_back(p);
    deferred.clear();
    // A workgroup owns a complete tile for the full reduction. Only
    // independent products share a dispatch, never partial sums.
    struct Tile {
        uint64_t a,b,c;
        uint32_t pitch_a,pitch_b,last_row,y,x,reserved[5];
    };
    static_assert(sizeof(Tile)==64);
    for(auto& [k,jobs]:groups) {
        if(jobs.size()==1) {
            auto& p=jobs.front();
            xmx(dev,Op::TN,p.m,k,p.n).append(*this,p.a,p.b,p.dst);
            continue;
        }
        int wm=std::all_of(jobs.begin(),jobs.end(),[](auto& p){return p.m%64==0;})?4:2;
        std::vector<Tile> tiles;
        for(auto& p:jobs)
            for(int i=0;i<p.m/(16*wm);i++)
                for(int j=0;j<p.n/32;j++)
                    tiles.push_back({uintptr_t(p.a),uintptr_t(p.b),uintptr_t(p.dst),
                        2u*p.m-1,2u*p.n-1,uint32_t(p.m-1),uint32_t(i),uint32_t(j),{}});
        auto table=dev.array<Tile>(tiles.size());
        dev.transfer(table,tiles.data(),tiles.size()*sizeof(Tile));
        std::string id="group_tn_"+std::to_string(k)+"_"+std::to_string(wm);
        if(!dev.loaded(id))dev.load(id,generate_group_tn(k,wm));
        auto kernel=dev.kernel(id,"arc_group_tn",32*wm);
        for(size_t i=0;i<tiles.size();i+=65535)
            emit(kernel,{uint32_t(std::min<size_t>(65535,tiles.size()-i))},table+i);
    }
}
Product xmx(Device& dev,Op op,int m,int k,int n,int batches) {
    const bool tn=op==Op::TN, nt=op==Op::NT;
    if(std::min({m,n})<32 || m%32 || n%32 || k%32 || k<32 || batches<1 || (tn && batches!=1)
       || std::max({m,n,k})>(1<<20) ||
       std::max({int64_t(m)*k,int64_t(n)*k,int64_t(n)*m})>INT32_MAX/batches)
        throw std::invalid_argument("Unsupported XMX layout");
    int wm=m%128==0?4:m%64==0?2:1;
    int c=tn?(n%64==0?64:32):((n%192==0)?48:32);
    int wn=n%(4*c)==0?4:n%(2*c)==0?2:1;
    int stages=tn?2:3, unroll=tn?3:4, reverse=0;
    int placement=0;
    int policy=tn?9766:((nt?60:54)|512);
    // Trade extra B reuse against the number of active workgroups. An
    // overhanging TN group is safe only for the clipped D16 surface path.
    if(k>=512 && m>=512 && n>=512 && m%64==0 && n%64==0) {
        if(tn && n>=2*m && m%256==0) {
            wm=8;wn=2;reverse=1;
        } else if(tn && m>=2*n && n%512==0) {
            wm=4;wn=8;policy=9762;
        } else if(!tn && n>=2*m && m%256==0) {
            wm=8;stages=2;unroll=3;policy=nt?556:550;
            if(!nt && m>=1280 && n%192==0) {c=48;wn=4;}
            else {c=32;wn=2;}
        } else if(!tn && !nt && m%128 && n%256==0) {
            c=32;wm=2;wn=8;stages=2;unroll=3;policy=550;
        }
    }
    // On a complete transposed tile, split the 2D prefetch into
    // alternating sends. Keep the clipped path for partial workgroups.
    if(tn && k>=512 && m%64==0) {
        if(m>=1024 && n<=512 && n%96==0 && m%128==0) {
            c=48;wm=4;wn=2;stages=2;unroll=3;reverse=0;
            policy=0x1612|(1<<18);
        } else if(m>=1024 && n>=1024 && m%256==0 && n%192==0) {
            c=48;wm=8;wn=4;stages=2;unroll=3;reverse=0;
            policy=0x1612|(3<<18);
        } else if(m<=512 && n>=1024 && n%256==0) {
            c=32;wm=2;wn=8;stages=2;unroll=3;reverse=1;
            policy=0x642|(1<<18);
        }
    }
    // For long reductions, retire an operand packet after its last DPAS.
    // The low bits adjust register placement. The high bits select the
    // order of sends, without changing any accumulator's K traversal.
    if(!tn && k>=1024 && m>=1024 && n>=1024 && m%64==0) {
        constexpr int pipeline=3<<5, early_b=4<<5, refill=6<<5;
        if(nt && n>=65536 && n%256==0 && m%256==0) {
            c=64;wm=8;wn=4;unroll=4;stages=2;reverse=1;
            policy=556;placement=pipeline|8;
        } else if(nt && m%128==0 && n%192==0) {
            bool wide=n>=2*m && m%256==0;
            c=48;wm=wide?8:4;wn=4;unroll=wide?4:3;stages=2;
            policy=540;reverse=0;
            if(wide)placement=pipeline|2;
            else if(k>=2*n)placement=8;
            else {policy|=2<<28;placement=2;}
        } else if(!nt && batches>1 && m%128==0 && n%192==0) {
            c=48;wm=4;wn=4;unroll=3;stages=2;reverse=m<n;
            policy=534;placement=pipeline|6;
        } else if(!nt && batches>1 && m%128 && n%256==0) {
            c=32;wm=2;wn=8;unroll=3;stages=2;reverse=0;
            policy=566|(1<<28);placement=early_b|6;
        } else if(!nt && batches==1 && n>=2*m && m%256==0 && n%64==0) {
            c=32;wm=8;wn=2;unroll=3;stages=2;reverse=1;
            policy=534;placement=refill|1;
        } else if(!nt && batches==1 && m%128==0 && n%192==0) {
            c=48;wm=4;wn=2;unroll=3;stages=2;reverse=0;
            policy=534;placement=8;
        }
    }
    // Short reductions need a smaller prologue than the throughput schedule.
    // Reducing pipeline depth keeps the original sequence of DPAS instructions.
    if(k<320 || wm==1 || wn==1) {
        stages=k==32?1:2;
        unroll=k>=128?3:1;
        policy=tn?(1024|8192|6):(nt?12:6);
    }
    // Keep the contraction intact when the output grid is too small
    // to fill Xe2. The two operand panels are prefetched cooperatively.
    int r=32;
    if(tn && k>=1024 && int64_t(m)*n<=196608) {
        r=c=16;
        wm=m%64==0 && m*n>=32768?4:2;
        wn=2;unroll=2;stages=4;reverse=0;
        policy=1024|(3<<4)|2;
    }
    // A shallower pipeline suffices for short gradients, which benefit
    // from wider B loads without reducing workgroup count along M.
    if(tn && k>=128 && k<1024 && m%64==0 && n%128==0 && int64_t(m)*n<=(1<<22)) {
        r=16;c=k<256?32:64;
        wm=4;wn=2;unroll=k<256?1:2;stages=2;reverse=0;
        policy=1024|(2<<4)|2;
    }
    // Short output planes otherwise launch only a handful of workgroups.
    // Fetch more columns per NN subgroup so adjacent B blocks can share
    // a VNNI load. With NT, keep the transposed operand narrower.
    if(!tn && k>=512 && int64_t(m)*n<=262144) {
        int area=m*n;
        r=(m%64 || area<=65536 || (!nt && area<=131072))?16:32;
        c=(n%64 || area<=65536 || (nt && area<=131072))?16:32;
        wm=m%(r*4)==0?4:2;
        wn=2;
        unroll=2;stages=4;reverse=0;placement=0;
        policy=(nt?12:6)|(4<<4)|512;
    }
    int cfg[15]={m,k,n,r,c,wm,wn,unroll,stages,reverse,256,policy,0,batches>1,placement};
    const char* name=tn?"arc_tn":(nt?"arc_nt":"arc_nn");
    std::string key=name;
    for(int v:cfg)key+="_"+std::to_string(v);
    if(!dev.loaded(key))dev.load(key,tn?generate_tn(cfg):generate_forge(cfg));
    Grid grid{uint32_t((n+wn*c-1)/(wn*c)),uint32_t((m+r*wm-1)/(r*wm)),uint32_t(batches)};
    if(reverse)std::swap(grid.x,grid.y);
    return {dev.kernel(key,name,16*wm*wn),grid};
}
} // namespace axel
