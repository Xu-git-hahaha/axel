#include <axel/runtime.hpp>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cstdlib>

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
        adopt(table);
        dev.transfer(table,tiles.data(),tiles.size()*sizeof(Tile));
        std::string id="group_tn_"+std::to_string(k)+"_"+std::to_string(wm);
        if(!dev.loaded(id))dev.load(id,generate_group_tn(k,wm));
        auto kernel=dev.kernel(id,"arc_group_tn",32*wm);
        for(size_t i=0;i<tiles.size();i+=65535)
            emit(kernel,{uint32_t(std::min<size_t>(65535,tiles.size()-i))},table+i);
    }
}
namespace {
Product build_xmx_product(Device& dev,bool tn,bool nt,const std::array<int,15>& cfg,int batches) {
    int m=cfg[0],n=cfg[2],r=cfg[3],c=cfg[4],wm=cfg[5],wn=cfg[6],reverse=cfg[9];
    if(batches<1)batches=1;
    std::array<int,15> gen_cfg=cfg;
    gen_cfg[13]=batches>1?1:0;
    const char* name=tn?"arc_tn":(nt?"arc_nt":"arc_nn");
    std::string key=name;
    for(int v:gen_cfg)key+="_"+std::to_string(v);
    if(!dev.loaded(key)) {
        int raw[15];
        std::copy(gen_cfg.begin(),gen_cfg.end(),raw);
        dev.load(key,tn?generate_tn(raw):generate_forge(raw));
    }
    Grid grid{uint32_t((n+wn*c-1)/(wn*c)),uint32_t((m+r*wm-1)/(r*wm)),uint32_t(batches)};
    if(reverse)std::swap(grid.x,grid.y);
    return {dev.kernel(key,name,16*wm*wn),grid};
}

std::array<int,15> autotune_xmx_cfg(Device& dev,Op op,const std::array<int,15>& base,int batches) {
    const bool tn=op==Op::TN, nt=op==Op::NT;
    std::array<int,5> cache_key{int(op),base[0],base[1],base[2],batches};
    auto found=dev.xmx_cache.find(cache_key);
    if(found!=dev.xmx_cache.end())return found->second;

    int m=base[0],k=base[1],n=base[2];
    std::vector<std::array<int,15>> candidates;
    candidates.push_back(base);

    // Enumerate hardware-aware tile geometries across Xe2 core occupancy regimes.
    const uint32_t cores=dev.xe_cores();
    for(int r:{16,32}) {
        if(tn && r==16 && k<128)continue;
        for(int c:{32,48,64}) {
            if(tn && c==48 && k<512)continue;
            if(!tn && c==64 && (!nt || n<256))continue;
            if(r==16 && c==48)continue;
            for(int wm:{2,4,8}) {
                for(int wn:{2,4,8}) {
                    if(wm*wn>16 || wm*wn<4)continue;
                    if(m%(r*wm)!=0 || n%(c*wn)!=0)continue;
                    uint32_t groups=uint32_t(m/(r*wm))*uint32_t(n/(c*wn))*uint32_t(batches);
                    if(groups<cores/2 && m*n>=262144)continue;
                    for(int rev:{0,1}) {
                        std::array<int,15> cand=base;
                        cand[3]=r;cand[4]=c;cand[5]=wm;cand[6]=wn;cand[9]=rev;
                        if(r==16) {
                            cand[7]=2;cand[8]=k>=512?4:2;
                            cand[11]=tn?(1024|(cand[8]<<4)|2):((nt?12:6)|(4<<4)|512);
                            cand[14]=0;
                        } else {
                            cand[7]=tn?3:(k>=512?3:2);
                            cand[8]=2;
                            cand[11]=tn?9766:((nt?540:534));
                            cand[14]=0;
                        }
                        if(std::find(candidates.begin(),candidates.end(),cand)==candidates.end())
                            candidates.push_back(cand);
                        if(candidates.size()>=8)break;
                    }
                    if(candidates.size()>=8)break;
                }
                if(candidates.size()>=8)break;
            }
        }
    }
    if(candidates.size()<=1) {
        dev.xmx_cache.emplace(cache_key,base);
        return base;
    }

    size_t sa=size_t(m)*k*batches,sb=size_t(k)*n*batches,sc=size_t(m)*n*batches;
    auto* a=dev.array<uint16_t>(sa);
    auto* b=dev.array<uint16_t>(sb);
    auto* c=dev.array<uint16_t>(sc);
    dev.zero(a,sa*2);dev.zero(b,sb*2);

    std::array<int,15> best=base;
    double best_us=1e30;
    for(const auto& cand:candidates) {
        try {
            Product prod=build_xmx_product(dev,tn,nt,cand,batches);
            Graph warm(dev);
            prod.append(warm,a,b,c);
            warm.run();

            Graph timed(dev);
            for(int rep=0;rep<3;++rep)prod.append(timed,a,b,c);
            auto t0=std::chrono::steady_clock::now();
            timed.run();
            double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count();
            if(us<best_us){best_us=us;best=cand;}
        } catch(...) {
            // Skip tile candidate rejected by generator register/geometry guards.
        }
    }
    dev.free(a);dev.free(b);dev.free(c);
    dev.xmx_cache.emplace(cache_key,best);
    return best;
}
} // namespace

Product xmx(Device& dev,Op op,int m,int k,int n,int batches,bool autotune) {
    const bool tn=op==Op::TN, nt=op==Op::NT;
    if(std::min({m,k,n,batches})<1 || std::max({m,k,n})>(1<<20) ||
       std::max({int64_t(m)*k,int64_t(n)*k,int64_t(n)*m})>INT32_MAX/batches)
        throw std::invalid_argument("Unsupported XMX layout");
    if(std::min({m,n,k})<32 || m%32 || n%32 || k%32 || ((tn || std::max({m,k,n})>=32768) && batches!=1)) {
        if(!dev.loaded("core")) {
            const char* dir=std::getenv("AXEL_MODULE_DIR");
            std::string path=dir?std::string(dir)+"/core.bin":"build/core.bin";
            dev.load_file("core",path);
        }
        Grid grid{uint32_t((n+31)/32),uint32_t((m+31)/32),uint32_t(batches)};
        return {dev.kernel("core","xmx_tail",128),grid,m,k,n,int(op),true};
    }
    int wm=m%128==0?4:m%64==0?2:1;
    int c=tn?(n%64==0?64:32):((n%192==0)?48:32);
    int wn=n%(4*c)==0?4:n%(2*c)==0?2:1;
    int stages=tn?2:3, unroll=tn?3:4, reverse=0;
    int placement=0;
    int policy=tn?9766:((nt?60:54)|512);
    const int cores=int(dev.xe_cores());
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
    if(tn && k>=1024 && int64_t(m)*n<=int64_t(cores)*6144) {
        r=c=16;
        wm=m%64==0 && m*n>=cores*1024?4:2;
        wn=2;unroll=2;stages=4;reverse=0;
        policy=1024|(3<<4)|2;
    }
    // A shallower pipeline suffices for short gradients, which benefit
    // from wider B loads without reducing workgroup count along M.
    if(tn && k>=128 && k<1024 && m%64==0 && n%128==0 && int64_t(m)*n<=(int64_t(cores)<<17)) {
        r=16;c=k<256?32:64;
        wm=4;wn=2;unroll=k<256?1:2;stages=2;reverse=0;
        policy=1024|(2<<4)|2;
    }
    // Short output planes otherwise launch only a handful of workgroups.
    // Fetch more columns per NN subgroup so adjacent B blocks can share
    // a VNNI load. With NT, keep the transposed operand narrower.
    if(!tn && k>=512 && int64_t(m)*n*batches<=int64_t(cores)*8192) {
        int area=m*n;
        r=(m%64 || area<=cores*2048 || (!nt && area<=cores*4096))?16:32;
        c=(n%64 || area<=cores*2048 || (nt && area<=cores*4096))?16:32;
        wm=m%(r*4)==0?4:2;
        wn=2;
        unroll=2;stages=4;reverse=0;placement=0;
        policy=(nt?12:6)|(4<<4)|512;
    }
    std::array<int,15> cfg={m,k,n,r,c,wm,wn,unroll,stages,reverse,256,policy,0,batches>1?batches:0,placement};
    bool env_tune=false;
    if(const char* env=std::getenv("AXEL_AUTOTUNE"))env_tune=std::string(env)=="1";
    if(autotune || env_tune)cfg=autotune_xmx_cfg(dev,op,cfg,batches);
    // build_xmx_product needs actual batch count in grid.z while generator expects v[13] = batches>1
    std::array<int,15> gen_cfg=cfg;
    gen_cfg[13]=batches>1?1:0;
    const char* name=tn?"arc_tn":(nt?"arc_nt":"arc_nn");
    std::string key=name;
    for(int v:gen_cfg)key+="_"+std::to_string(v);
    if(!dev.loaded(key)) {
        int raw[15];
        std::copy(gen_cfg.begin(),gen_cfg.end(),raw);
        dev.load(key,tn?generate_tn(raw):generate_forge(raw));
    }
    Grid grid{uint32_t((n+cfg[6]*cfg[4]-1)/(cfg[6]*cfg[4])),
              uint32_t((m+cfg[3]*cfg[5]-1)/(cfg[3]*cfg[5])),uint32_t(batches)};
    if(cfg[9])std::swap(grid.x,grid.y);
    return {dev.kernel(key,name,16*cfg[5]*cfg[6]),grid};
}
} // namespace axel
