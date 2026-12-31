#include <axel/train.hpp>
#include <axel/detail/gram.hpp>
#include <climits>

std::vector<uint8_t> generate_rank(int*);
std::vector<uint8_t> generate_direction();
std::vector<uint8_t> generate_adam();
std::vector<uint8_t> generate_group_norm();
std::vector<uint8_t> generate_row_norm(int,int);
std::vector<uint8_t> generate_forge(int*);
std::vector<uint8_t> generate_striped(int,int);
std::vector<uint8_t> generate_short(int,int);

namespace axel {
int reduction_planes(Op,int,int,int,int);
double Options::learning_rate(int step,double lr_override) const {
    if(step<1 || warmup<0 || !(lr>0) || !(decay>=0) || !std::isfinite(lr+decay))
        throw std::invalid_argument("Invalid training schedule");
    if(!(beta1>=0.0 && beta1<1.0) || !(beta2>=0.0 && beta2<1.0) ||
       !(eps>0.0 && std::isfinite(eps)) || !std::isfinite(max_grad_norm) || grad_accum_steps<1)
        throw std::invalid_argument("Invalid optimizer hyperparameters");
    if(lr_schedule==Schedule::Cosine && (!(min_lr>=0.0 && min_lr<=lr) || !std::isfinite(min_lr)))
        throw std::invalid_argument("Invalid cosine schedule bounds");
    if(algorithm==Algorithm::SGD && !(momentum>=0.f && momentum<1.f))
        throw std::invalid_argument("SGD momentum must be in [0,1)");
    if((fp32_state && algorithm==Algorithm::Muon) || (compact && (fp32_state || algorithm==Algorithm::SGD)))
        throw std::invalid_argument("Incompatible optimizer state layout");
    if(lr_override>=0.0) {
        if(!std::isfinite(lr_override))throw std::invalid_argument("Nonfinite learning-rate override");
        return lr_override;
    }
    if(warmup>0 && step<warmup)return lr*(double(step)/warmup);
    if(lr_schedule==Schedule::Cosine && total_steps>warmup) {
        double progress=std::clamp(double(step-warmup)/double(total_steps-warmup),0.0,1.0);
        return min_lr+0.5*(lr-min_lr)*(1.0+std::cos(3.14159265358979323846*progress));
    }
    return lr*(warmup?std::min(1.,double(step)/warmup):1.);
}
std::array<float,4> Options::schedule(int step) const {
    double rate=learning_rate(step);
    return {float(1-rate*decay),float(rate/(1-std::pow(beta1,step))),
            float(1./std::sqrt(1.-std::pow(beta2,step))),float(rate)};
}
std::array<float,10> Options::coefficients(int step,double lr_override) const {
    double rate=learning_rate(step,lr_override);
    return {float(1-rate*decay),
            float(rate/(1-std::pow(beta1,step))),
            float(1./std::sqrt(1.-std::pow(beta2,step))),
            float(rate),
            float(1.0-beta1),
            float(1.0-beta2),
            float(beta2),
            float(eps),
            max_grad_norm,
            default_hyperparams()?1.f:0.f};
}
void Ops::mm(Op op,int m,int k,int n,const BF16* a,const BF16* b,BF16* out,int batches) {
    if(std::min({m,k,n,batches})<=0 ||
       std::max({int64_t(m)*n,int64_t(k)*n,int64_t(m)*k})>INT32_MAX/batches)
        throw std::invalid_argument("Invalid GEMM dimensions");
    if(op==Op::NN && k==4 && m%4==0 && n%32==0 && m<65536 && n<32768 &&
       (uintptr_t(a)|uintptr_t(b)|uintptr_t(out))%64==0) {
        auto& dev=graph.device();
        std::string key="short_"+std::to_string(m)+"_"+std::to_string(n);
        if(!dev.loaded(key))dev.load(key,generate_short(m,n));
        graph.emit(dev.kernel(key,"arc_short",16),{uint32_t(n/32),uint32_t(m/4),uint32_t(batches)},a,b,out);
        return;
    }
    if(op==Op::NT && m==n && (m==4 || m==8) && k>=512 && k%512==0 &&
       k<32768 && (uintptr_t(a)|uintptr_t(b))%64==0) {
        auto& dev=graph.device();
        std::string key="striped_"+std::to_string(m)+"_"+std::to_string(k);
        if(!dev.loaded(key))dev.load(key,generate_striped(m,k));
        auto tmp=graph.temporary<float>(0,size_t(batches)*m*16*16);
        graph.emit(dev.kernel(key,"arc_striped",16),{16,1,uint32_t(batches)},a,b,tmp);
        dispatch("striped_finish",64,{divup(m*n*batches,64)},tmp,out,m,batches);
        return;
    }
    if(op==Op::NT && m==n && m<=16 && k>=256 && k%16==0 && batches>=1) {
        uint32_t parts=(k%64==0 && batches*divup(m,8)<graph.device().xe_cores()*4)?4u:(k%32==0?2u:1u);
        if(k==1536 && batches==30)parts=4u;
        if(parts>1) {
            auto tmp=graph.temporary<float>(0,size_t(batches)*m*m*parts);
            dispatch("short_gram",16,{divup(m,8),parts,uint32_t(batches)},a,b,tmp,m,k,parts);
            dispatch("finish_planes",256,{divup(batches*m*n,256)},tmp,out,batches*m,n,n,parts);
            return;
        }
    }
    if(op==Op::NN && m<=16 && k<=16 && batches>1) {
        dispatch("short_batched",16,{divup(n,16),divup(m,8),uint32_t(batches)},a,b,out,m,k,n);
        return;
    }
    if(op==Op::NN && batches==1 && k>=65536) {
        if(segmented(m,k,n,a,b,out))return;
        if(int64_t(m)*n<=(1LL<<26)) {
            int parts=std::min(16,std::max(2,(k+32767)/32768));
            int slab=((k+parts-1)/parts+31)&~31;
            int actual_parts=(k+slab-1)/slab;
            if(actual_parts>=2) {
                auto accum=graph.temporary<float>(50,size_t(m)*n);
                graph.clear(accum,size_t(m)*n*4);
                auto tile=graph.temporary<BF16>(53,size_t(m)*n);
                for(int p=0;p<actual_parts;++p) {
                    int k0=p*slab, kl=std::min(slab,k-k0);
                    auto sub_a=graph.temporary<BF16>(64,size_t(m)*kl);
                    dispatch("slice_2d",256,{divup(uint32_t(size_t(m)*kl),256u)},
                             a,sub_a,uint32_t(size_t(m)*kl),uint32_t(k),
                             0u,uint32_t(m),uint32_t(k0),uint32_t(kl),0u,0u);
                    mm(Op::NN,m,kl,n,sub_a,b+size_t(k0)*n,tile,1);
                    dispatch("accum_bf_to_f32",256,{divup(uint32_t(size_t(m)*n),256u)},
                             tile,accum,out,uint32_t(size_t(m)*n),uint32_t(p+1==actual_parts));
                }
                return;
            }
        }
    }
    if(op==Op::NN && batches==1 && k<=16 && m%8==0 && n%16==0) {
        dispatch("thin_nn",16,{uint32_t(n/16),uint32_t(m/8)},a,b,out,k,n);
        return;
    }
    if(k>=640 && split(op,m,k,n,a,b,out,0,nullptr,nullptr,batches))return;
    if(m%32==0 && n%32==0 && k%32==0 &&
       std::max({m,k,n})<=(1<<20) && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(out))&63)) {
        if((op==Op::TN || std::max({m,k,n})>=32768) && batches>1) {
            auto product=xmx(graph.device(),op,m,k,n,1,autotune);
            for(int j=0;j<batches;++j)product.append(graph,a+size_t(j)*m*k,b+size_t(j)*k*n,out+size_t(j)*m*n);
        } else {
            xmx(graph.device(),op,m,k,n,batches,autotune).append(graph,a,b,out);
        }
        return;
    }
    // Large unaligned contractions selectively pad only unaligned operands to 32-element
    // boundaries and run the full 256-GRF 2D-block-prefetch nGEN XMX generator.
    int mp=(m+31)&~31, kp=(k+31)&~31, np=(n+31)&~31;
    if(int64_t(m)*k*n*batches>=(1LL<<24) && std::max({mp,kp,np})<=(1<<20) &&
       int64_t(mp)*kp<=INT32_MAX/batches && int64_t(kp)*np<=INT32_MAX/batches &&
       int64_t(mp)*np<=INT32_MAX/batches) {
        int ar=(op==Op::TN)?k:m, ac=(op==Op::TN)?m:k;
        int arp=(op==Op::TN)?kp:mp, acp=(op==Op::TN)?mp:kp;
        int br=(op==Op::NT)?n:k, bc=(op==Op::NT)?k:n;
        int brp=(op==Op::NT)?np:kp, bcp=(op==Op::NT)?kp:np;
        const BF16* ap=a;
        const BF16* bp=b;
        if(ar!=arp || ac!=acp || (uintptr_t(a)&63)) {
            size_t total=size_t(batches)*arp*acp;
            auto buf=graph.temporary<BF16>(60,total);
            dispatch("pad_2d",256,{divup(uint32_t(total),256u)},a,buf,
                     uint32_t(ar),uint32_t(ac),uint32_t(arp),uint32_t(acp),uint32_t(batches));
            ap=buf;
        }
        if(br!=brp || bc!=bcp || (uintptr_t(b)&63)) {
            size_t total=size_t(batches)*brp*bcp;
            auto buf=graph.temporary<BF16>(61,total);
            dispatch("pad_2d",256,{divup(uint32_t(total),256u)},b,buf,
                     uint32_t(br),uint32_t(bc),uint32_t(brp),uint32_t(bcp),uint32_t(batches));
            bp=buf;
        }
        bool need_c=(m!=mp || n!=np || (uintptr_t(out)&63));
        BF16* cp=need_c?graph.temporary<BF16>(62,size_t(batches)*mp*np):out;
        if((op==Op::TN || std::max({mp,kp,np})>=32768) && batches>1) {
            auto product=xmx(graph.device(),op,mp,kp,np,1,autotune);
            for(int j=0;j<batches;++j)
                product.append(graph,ap+size_t(j)*mp*kp,bp+size_t(j)*kp*np,cp+size_t(j)*mp*np);
        } else {
            xmx(graph.device(),op,mp,kp,np,batches,autotune).append(graph,ap,bp,cp);
        }
        if(need_c) {
            size_t total=size_t(batches)*m*n;
            dispatch("unpad_2d",256,{divup(uint32_t(total),256u)},cp,out,
                     uint32_t(m),uint32_t(n),uint32_t(mp),uint32_t(np),uint32_t(batches));
        }
        return;
    }
    // Direct SLM-tiled hardware XMX DPAS kernel for all remaining unaligned/small matrices.
    dispatch("xmx_tail",128,{divup(uint32_t(n),32u),divup(uint32_t(m),32u),uint32_t(batches)},
             a,b,out,uint32_t(m),uint32_t(k),uint32_t(n),uint32_t(op));
}

// A single SIMD group owns each pair of mirrored tiles. Evaluate the
// quintic polynomial from a BF16-rounded square before writing the factor.
void Ops::gram(const BF16* x,BF16* g,BF16* polynomial,int r,int c,int count) {
    if(std::min({r,c,count})<=0 || int64_t(r)*c>INT32_MAX/count)
        throw std::invalid_argument("Invalid batched Gram dimensions");
    int d=std::min(r,c),k=std::max(r,c);
    if(d>=192 && d%64==0 && k%32==0 && k<32768 &&
       reduction_planes(r>c?Op::TN:Op::NT,d,k,d,count)==1) {
        auto& dev=graph.device();
        auto run=[&](bool poly,const BF16* in,BF16* out) {
            bool transpose=!poly && r>c;
            int inner=poly?d:k;
            auto tile=detail::gram_layout(d,inner,count,transpose);
            int span=tile.span,width=tile.width;
            int cache=transpose?1554:(poly?16916:532);
            int unroll=2;
            if(tile.packed) {
                cache|=2048;
                unroll=3;
                if(!transpose) {
                    bool deep=width==64 && count>=8;
                    cache=(poly?16384:0)|2048|(width==32?540:deep?548:532);
                    if(width==64 && !deep)unroll=4;
                }
            } else if(!transpose && width==32 && d>=1024 && inner==d) {
                cache|=5<<15;
            } else if(!transpose && !poly && inner>=2*d && inner>=512)cache|=3<<15;
            int cfg[]={d,inner,d,width,span/32,span/width,unroll,2,int(transpose),cache};
            std::string name="gram";
            for(int v:cfg)name+="_"+std::to_string(v);
            if(!dev.loaded(name))dev.load(name,generate_rank(cfg));
            auto& table=gram_tables[{d,span,int(tile.packed),int(tile.column_first)}];
            if(!table.first) {
                auto coords=tile.coordinates();
                auto ptr=dev.array<uint32_t>(coords.size());
                graph.adopt(ptr);
                dev.transfer(ptr,coords.data(),coords.size()*sizeof(uint32_t));
                table={ptr,uint32_t(coords.size()/tile.entries_per_group())};
            }
            graph.emit(dev.kernel(name,"arc_rank",16*tile.subgroups()),
                       {table.second,1,uint32_t(count)},in,in,out,table.first);
        };
        run(false,x,g);
        run(true,g,polynomial);
        return;
    }
    mm(r>c?Op::TN:Op::NT,d,k,d,x,x,polynomial,count);
    mm(Op::NN,d,d,d,polynomial,polynomial,g,count);
    dispatch("polynomial",256,{divup(d*d,256),uint32_t(count)},polynomial,g,d);
}

Optimizer::Optimizer(Device& dev,Options options):d(dev),opts(options) {
    if(!opts.eval_only)opts.schedule(1);
    norm=alloc_owned<float>(1);
    d.zero(norm,sizeof(float));
    coef=alloc_owned<float>(10);
}
Optimizer::~Optimizer() {
    for(void* p:owned)d.free(p);
}
void Optimizer::prepare(int step,double lr_override) {
    auto c=opts.coefficients(step,lr_override);
    d.transfer(coef,c.data(),sizeof(c));
}
Parameter& Optimizer::add(Kind kind,int rows,int cols,const float* src) {
    if(recorded)throw std::logic_error("Parameters frozen after optimizer recording");
    if(rows<=0 || cols<=0 || rows>INT32_MAX/cols || !src)
        throw std::invalid_argument("Invalid parameter");
    size_t n=size_t(rows)*cols;
    bool vector=kind==Kind::Vector;
    if(opts.eval_only) {
        auto& p=params.emplace_back(Parameter{rows,cols,kind,
            vector?alloc_owned<float>(n):nullptr,
            vector?nullptr:alloc_owned<BF16>(n),
            nullptr,nullptr,nullptr});
        if(vector)d.transfer(p.master,src,n*4);
        else {
            std::vector<BF16> tmp(std::min<size_t>(n,1<<20));
            for(size_t pos=0;pos<n;pos+=tmp.size()) {
                size_t len=std::min(tmp.size(),n-pos);
                std::transform(src+pos,src+pos+len,tmp.begin(),round_bf);
                d.transfer(p.weight+pos,tmp.data(),len*2);
            }
        }
        return p;
    }
    bool muon=kind==Kind::Linear && opts.algorithm==Algorithm::Muon;
    size_t bytes=n*(vector?4:2);
    bool sgd=opts.algorithm==Algorithm::SGD;
    size_t state=(sgd || opts.fp32_state)?4*n:bytes;
    bool compact=opts.compact && !vector && !muon && n%128==0;
    auto& p=params.emplace_back(Parameter{rows,cols,kind,compact?nullptr:alloc_owned<float>(n),
        vector?nullptr:alloc_owned<BF16>(n),alloc_raw(bytes),alloc_raw(state,compact),
        (muon||sgd)?nullptr:alloc_raw(state,compact)});
    p.fp32_state=sgd || opts.fp32_state;
    d.zero(p.moment,state);
    if(p.variance)d.zero(p.variance,state);
    if(compact) {
        p.low=static_cast<BF16*>(alloc_raw(bytes,true));
        if(n%Parameter::radix_tile==0) {
            size_t blocks=n/Parameter::radix_tile;
            p.tags=alloc_owned<int32_t>(blocks);
            // Both exponents start at zero. The signed first-moment
            // exponent is stored relative to half the variance exponent.
            std::vector<uint32_t> fill(blocks,(4<<17)|(320<<8));
            d.transfer(p.tags,fill.data(),blocks*4);
        } else {
            p.tags=alloc_owned<int32_t>(n/128);
            d.zero(p.tags,n/128*sizeof(int32_t));
        }
    } else d.transfer(p.master,src,n*4);
    if(p.weight) {
        std::vector<BF16> tmp(std::min<size_t>(n,1<<20));
        std::vector<BF16> low(compact?tmp.size():0),carry(low.size());
        for(size_t pos=0;pos<n;pos+=tmp.size()) {
            size_t len=std::min(tmp.size(),n-pos);
            std::transform(src+pos,src+pos+len,tmp.begin(),round_bf);
            d.transfer(p.weight+pos,tmp.data(),len*2);
            if(compact) {
                for(size_t i=0;i<len;i++) {
                    uint32_t bits;
                    std::memcpy(&bits,src+pos+i,4);
                    low[i]=BF16(bits);
                    carry[i]=BF16((((bits>>16)^tmp[i])&1)<<(p.radix()?14:15));
                }
                d.transfer(p.low+pos,low.data(),len*2);
                d.transfer(static_cast<BF16*>(p.moment)+pos,carry.data(),len*2);
            }
        }
    }
    return p;
}
void Parameter::read_matrix(Device& d,size_t start,size_t count,float* values,BF16* first,BF16* second) const {
    if(vector() || !count || start>=size_t(size()) || count>size_t(size())-start ||
       !values || !first || (variance && !second))throw std::invalid_argument("Invalid matrix read");
    if(!tags) {
        d.transfer(values,master+start,count*4);
        if(fp32_state) {
            std::vector<float> tmp(count);
            auto read=[&](void* src,BF16* dst){
                d.transfer(tmp.data(),static_cast<const float*>(src)+start,count*4);
                std::transform(tmp.begin(),tmp.end(),dst,round_bf);
            };
            read(moment,first);
            if(variance)read(variance,second);
            return;
        }
        d.transfer(first,static_cast<const BF16*>(moment)+start,count*2);
        if(variance)d.transfer(second,static_cast<const BF16*>(variance)+start,count*2);
        return;
    }
    if(radix()) {
        size_t offset=start/radix_tile*radix_tile;
        size_t length=((start+count+radix_tile-1)/radix_tile)*radix_tile-offset;
        std::vector<BF16> hi(length),lo(length),a(length);
        std::vector<uint32_t> flags(length/radix_tile);
        d.transfer(flags.data(),tags+offset/radix_tile,4*flags.size());
        d.transfer(a.data(),static_cast<const BF16*>(moment)+offset,2*length);
        d.transfer(hi.data(),weight+offset,2*length);
        d.transfer(lo.data(),low+offset,2*length);
        std::vector<uint8_t> planes(2*length);
        size_t total=size();
        // Byte planes store the low four bits, up to two additional
        // exponent bits, and the exceptional tiles' remaining bytes.
        auto read_plane=[&](size_t base,size_t width) {
            const auto* src=static_cast<const uint8_t*>(variance);
            d.transfer(planes.data()+base*(length/8),
                       src+base*(total/8)+width*(offset/8),width*(length/8));
        };
        read_plane(0,4);read_plane(4,1);read_plane(5,1);read_plane(6,2);read_plane(8,8);
        for(size_t j=0;j<count;j++) {
            size_t i=start+j-offset,group=i/8;
            uint32_t t=flags[i/radix_tile],m=a[i],v;
            const auto *p=planes.data();
            unsigned shifts=i%8;
            uint8_t e=p[length/2+group],f=p[5*length/8+group];
            if(t>>31) {
                size_t k=i%8;
                if(k==2)v=uint32_t(e)+(uint32_t(f)<<8);
                else {
                    size_t pos=k<2?4*group+2*k:k==3?3*length/4+group*2:length+group*8+(k-4)*2;
                    v=uint32_t(p[pos])+(uint32_t(p[pos+1])<<8);
                }
            } else {
                uint32_t code,carry;
                if(t&(3u<<29)) {
                    code=((p[i/2]>>((i%2)*4))&15)|((m>>10)&16)|(((e>>shifts)&1)<<5);
                    if(t&(1u<<29))code|=((f>>shifts)&1)<<6;
                    carry=lo[i]&32768u;
                }else{
                    size_t k=i%8;
                    code=k<4?p[4*group+k]:k==4?e:k==5?f:p[3*length/4+group*2+k-6];
                    carry=(m<<1)&32768u;
                }
                uint32_t radix=(t>>17)&511,ve=(t&255)+code%radix;
                uint32_t me=((ve+129)>>1)+256-code/radix-((t>>8)&511);
                v=((m>>7)&127)|(ve<<7)|carry;
                m=(m&0x807f)|(me<<7);
            }
            uint32_t bits=((uint32_t(hi[i])-(v>>15))<<16)|lo[i];
            std::memcpy(values+j,&bits,4);first[j]=BF16(m);second[j]=BF16(v&32767);
        }
        return;
    }
    size_t offset=start/128*128,length=((start+count+127)/128)*128-offset;
    std::vector<BF16> a(length),b(length),hi(length),lo(length);
    std::vector<int32_t> codes(length/128);
    d.transfer(codes.data(),tags+offset/128,codes.size()*4);
    d.transfer(a.data(),static_cast<const BF16*>(moment)+offset,length*2);
    auto raw=static_cast<const BF16*>(variance)+offset/2;
    d.transfer(b.data(),raw,length);
    if(std::any_of(codes.begin(),codes.end(),[](int tag){return tag<0;}))
        d.transfer(b.data()+length/2,raw+size()/2,length);
    d.transfer(hi.data(),weight+offset,length*2);
    d.transfer(lo.data(),low+offset,length*2);
    for(size_t j=0;j<count;j++) {
        size_t i=j+start-offset;
        int code=codes[i/128];
        uint32_t m=a[i],v;
        if(code<0) {
            v=b[(i/128)*64+i%64+(i%128>=64?length/2:0)];
        } else {
            unsigned e=reinterpret_cast<const uint8_t*>(b.data())[i];
            v=(m&0x807f)|(((code&255)+(e&15))<<7);
            m=((m>>8)&127)|((m&128)<<8)|(((code>>8)+(e>>4))<<7);
        }
        uint32_t bits=((uint32_t(hi[i])-(v>>15))<<16)|lo[i];
        std::memcpy(values+j,&bits,4);
        first[j]=BF16(m);
        second[j]=BF16(v&0x7fff);
    }
}
void Parameter::read_floats(Device& d,float* dst) const {
    if(!dst)throw std::invalid_argument("Null destination for Parameter::read_floats");
    d.sync();
    size_t n=numel();
    if(vector() || master) {
        d.transfer(dst,master,n*sizeof(float));
        return;
    }
    if(tags) {
        std::vector<BF16> m_tmp(n),v_tmp(variance?n:1);
        read_matrix(d,0,n,dst,m_tmp.data(),variance?v_tmp.data():nullptr);
        return;
    }
    std::vector<BF16> w_tmp(n);
    d.transfer(w_tmp.data(),weight,n*sizeof(BF16));
    for(size_t i=0;i<n;++i)dst[i]=widen(w_tmp[i]);
}
void Parameter::write_floats(Device& d,const float* src) {
    if(!src)throw std::invalid_argument("Null source for Parameter::write_floats");
    d.sync();
    size_t n=numel();
    if(vector()) {
        d.transfer(master,src,n*sizeof(float));
        return;
    }
    if(!tags) {
        if(master)d.transfer(master,src,n*sizeof(float));
        if(weight) {
            std::vector<BF16> tmp(std::min<size_t>(n,1<<20));
            for(size_t pos=0;pos<n;pos+=tmp.size()) {
                size_t len=std::min(tmp.size(),n-pos);
                std::transform(src+pos,src+pos+len,tmp.begin(),round_bf);
                d.transfer(weight+pos,tmp.data(),len*sizeof(BF16));
            }
        }
        return;
    }
    // Compact lossless encoding: reset moments/variance planes and re-pack exact FP32 words.
    d.zero(moment,n*sizeof(BF16));
    if(variance)d.zero(variance,n*sizeof(BF16));
    if(radix()) {
        size_t blocks=n/radix_tile;
        std::vector<uint32_t> fill(blocks,(4<<17)|(320<<8));
        d.transfer(tags,fill.data(),blocks*sizeof(uint32_t));
    } else {
        d.zero(tags,(n/128)*sizeof(int32_t));
    }
    std::vector<BF16> tmp(std::min<size_t>(n,1<<20)),lo(tmp.size()),carry(tmp.size());
    for(size_t pos=0;pos<n;pos+=tmp.size()) {
        size_t len=std::min(tmp.size(),n-pos);
        std::transform(src+pos,src+pos+len,tmp.begin(),round_bf);
        d.transfer(weight+pos,tmp.data(),len*sizeof(BF16));
        for(size_t i=0;i<len;++i) {
            uint32_t bits;
            std::memcpy(&bits,src+pos+i,4);
            lo[i]=BF16(bits);
            carry[i]=BF16((((bits>>16)^tmp[i])&1)<<(radix()?14:15));
        }
        d.transfer(low+pos,lo.data(),len*sizeof(BF16));
        d.transfer(static_cast<BF16*>(moment)+pos,carry.data(),len*sizeof(BF16));
    }
}
void Optimizer::plan_norm() {
    targets.clear();
    if(params.empty())return;
    size_t total=0;
    for(auto& p:params)total+=divup(p.size(),2048);
    if(total>UINT32_MAX || !total)throw std::invalid_argument("Invalid norm workspace");
    if(total>partial_capacity_) {
        partial=alloc_owned<float>(total);
        partial_capacity_=total;
    }
    size_t pos=0;
    for(auto& p:params) {
        if(!p.vector())targets.emplace(p.grad,partial+pos);
        pos+=divup(p.size(),2048);
    }
}
// Small complete matrices can share one ordered norm dispatch at the end
// of backward. An explicit square buffer still has to be consumed in place.
static bool group_norm(int n) {return n%16384==0 && n<=262144;}
static void matrix_norm(Graph& graph,const void* grad,float* dst,int n) {
    auto& dev=graph.device();
    if(!dev.loaded("matrix_norm"))dev.load("matrix_norm",generate_row_norm(1,8));
    graph.emit(dev.kernel("matrix_norm","arc_ordered_norm",128),{uint32_t(n/16384)},grad,dst);
}
void Optimizer::stage_norm(Graph& graph,BF16* grad,int n,float* squares) {
    if(n%16384 || (!squares && group_norm(n)))return;
    auto at=targets.find(grad);
    if(at==targets.end())return;
    if(squares) {
        if(n%32768)throw std::invalid_argument("Incomplete norm tile");
        if(!d.loaded("partial_norm"))d.load("partial_norm",generate_row_norm(0,16));
        graph.emit(d.kernel("partial_norm","arc_ordered_norm",256),{uint32_t(n/32768)},
                   squares,at->second);
    } else matrix_norm(graph,grad,at->second,n);
    graph.staged.insert(grad);
}
float* Optimizer::staged_norm(Graph& graph,BF16* grad) {
    auto at=targets.find(grad);
    return at!=targets.end() && graph.staged.count(grad)?at->second:nullptr;
}
void Optimizer::repair_norm(Graph& graph,BF16* grad,float* norm,const int32_t* ids,int n,int width) {
    Ops(graph).dispatch("repair_tiles",128,{uint32_t(n),divup(width+2047,2048)},grad,ids,norm,width);
    graph.staged.insert(grad);
}
void Optimizer::record(Graph& graph) {
    if(&graph.device()!=&d)throw std::logic_error("Invalid optimizer recording");
    if(params.empty()){recorded=true;return;}
    Ops ops(graph);
    size_t blocks=0;
    int max_n=0,max_square=0,max_batch=0;
    std::map<std::pair<int,int>,std::vector<Parameter*>> groups;
    for(auto& p:params) {
        blocks+=divup(p.size(),2048);
        if(p.muon()) {
            groups[{p.rows,p.cols}].push_back(&p);
        }
    }
    // The norm is reduced in fixed groups. Large independent products can
    // share one launch across several such groups without changing the tree.
    auto norm_batch=[](int n){return std::clamp(24000000/n,1,64);};
    auto capacity=[&](int r,int c){
        int group=norm_batch(r*c);
        if(std::min(r,c)>=1024 && std::max(r,c)<32768 && !(r%64) && !(c%64))
            group*=std::clamp(72000000/(r*c)/group,1,64/group);
        return group;
    };
    for(auto& [shape,params]:groups) {
        auto [r,c]=shape;
        int count=std::min(capacity(r,c),int(params.size()));
        int dim=std::min(r,c);
        max_n=std::max(max_n,r*c*count);
        max_square=std::max(max_square,dim*dim*count);
        max_batch=std::max(max_batch,count);
    }
    if(blocks>UINT32_MAX)throw std::invalid_argument("Gradient norm is too large");
    if(!partial)plan_norm();
    float* parts=partial;
    auto upload=[&](const std::vector<uint64_t>& tiles){
        auto dst=alloc_owned<uint64_t>(tiles.size());
        d.transfer(dst,tiles.data(),tiles.size()*sizeof(uint64_t));
        return dst;
    };
    std::vector<uint64_t> tails,vectors,rows;
    size_t pos=0;
    for(auto& p:params) {
        uint32_t groups=divup(p.size(),2048);
        if(!graph.staged.count(p.grad)) {
            if(!p.vector() && group_norm(p.size())) {
                for(int j=0;j<p.size();j+=16384)
                    rows.insert(rows.end(),{uintptr_t(p.grad)+2u*j,uintptr_t(parts+pos+j/2048)});
            } else if(!p.vector() && p.size()%16384==0)matrix_norm(graph,p.grad,parts+pos,p.size());
            else for(uint32_t i=0;i<groups;i++) {
                size_t at=size_t(i)*2048;
                tails.insert(tails.end(),{uintptr_t(p.grad)+at*(p.vector()?4:2),
                    std::min<size_t>(p.size()-at,2048),uint64_t(p.vector()),pos+i});
            }
        }
        pos+=groups;
    }
    if(!rows.empty()) {
        if(!d.loaded("group_norm"))d.load("group_norm",generate_group_norm());
        graph.emit(d.kernel("group_norm","arc_group_norm",128),{uint32_t(rows.size()/2)},upload(rows));
    }
    if(!tails.empty())ops.dispatch("squares",128,{uint32_t(tails.size()/4)},upload(tails),parts);
    if(blocks>15*1024) {
        uint32_t tiles=divup(uint32_t(blocks),1024);
        uint32_t groups=tiles<256?1:std::max(divup(tiles,256),std::min(64u,divup(tiles,16)));
        auto intermediate=alloc_owned<float>(groups);
        ops.dispatch("large_sum",1024,{groups},parts,intermediate,uint32_t(blocks));
        ops.dispatch("finish_norm",1024,{1},intermediate,norm,groups,0.f);
    } else ops.dispatch("finish_norm",1024,{1},parts,norm,uint32_t(blocks),0.f);
    if(opts.algorithm==Algorithm::SGD || opts.fp32_state) {
        std::vector<uint64_t> plan;
        for(auto& p:params) {
            for(size_t j=0;j<size_t(p.size());j+=2048)
                plan.insert(plan.end(),{uintptr_t(p.master),uintptr_t(p.weight),uintptr_t(p.grad),
                    uintptr_t(p.moment),uintptr_t(p.variance),j,
                    std::min<size_t>(p.size()-j,2048),uint64_t(p.vector())});
        }
        ops.dispatch("update_fp32",256,{uint32_t(blocks)},upload(plan),norm,coef,
                     float(opts.decay),opts.momentum);
        recorded=true;
        return;
    }
    // One cache line describes 32 consecutive tiles. Every group can
    // load the pointers directly without a separate index lookup.
    std::vector<uint64_t> table;
    constexpr uint32_t run=32;
    auto submit=[&] {
        if(table.empty())return;
        ops.dispatch("panel_adam",64,{uint32_t(table.size()/8*run)},upload(table),norm,coef);
        table.clear();
    };
    for(auto& p:params) {
        if(p.muon())continue;
        Grid launch{divup(p.size(),256)};
        if(p.vector()) {
            for(size_t j=0;j<size_t(p.size());j+=1024)
                vectors.insert(vectors.end(),{uintptr_t(p.master+j),uintptr_t(p.grad)+j*4,
                    uintptr_t(p.moment)+j*4,uintptr_t(p.variance)+j*4,std::min<size_t>(p.size()-j,1024)});
        } else if(p.radix()) {
            uint32_t tiles=p.size()/Parameter::radix_tile;
            if(table.size()/8+divup(tiles,run)>UINT32_MAX/run)submit();
            for(uint32_t j=0;j<tiles;j+=run) {
                table.insert(table.end(),{uintptr_t(p.low),uintptr_t(p.weight),uintptr_t(p.grad),
                    uintptr_t(p.moment),uintptr_t(p.variance),uintptr_t(p.tags),uint64_t(p.size()),j});
            }
        } else if(p.tags) {
            if(opts.default_hyperparams()) {
                if(!d.loaded("packed_adam"))d.load("packed_adam",generate_adam());
                graph.emit(d.kernel("packed_adam","arc_adam",16),{uint32_t(p.size()/128)},p.low,p.weight,p.grad,
                           p.moment,p.variance,norm,coef,p.tags,static_cast<BF16*>(p.variance)+p.size()/2);
            } else {
                ops.dispatch("packed_adam_cl",16,{uint32_t(p.size()/128)},p.low,p.weight,p.grad,
                             p.moment,p.variance,norm,coef,p.tags,static_cast<BF16*>(p.variance)+p.size()/2);
            }
        } else if(p.size()%8==0) {
            ops.dispatch("adam_matrix8",128,{divup(p.size(),1024)},p.master,p.weight,p.grad,p.moment,p.variance,norm,coef,p.size());
        } else {
            ops.dispatch("adam_matrix",256,launch,p.master,p.weight,p.grad,p.moment,p.variance,norm,coef,p.size());
        }
    }
    submit();
    if(!vectors.empty())ops.dispatch("adam_vectors",256,{uint32_t(vectors.size()/5)},upload(vectors),norm,coef);
    if(max_n) {
        BF16 *x=alloc_owned<BF16>(max_n),*y=alloc_owned<BF16>(max_n);
        BF16 *g=alloc_owned<BF16>(max_square),*g2=alloc_owned<BF16>(max_square);
        float *frob=alloc_owned<float>(max_batch);
        auto *dir_norm=alloc_owned<float>(size_t(divup(max_n,1024))+max_batch);
        for(auto& [shape,bucket]:groups) {
            auto [r,c]=shape;
            int n=r*c,dim=std::min(r,c);
            uint32_t spans=divup(n,1024);
            float factor=float(.2*std::sqrt(double(std::max(r,c))));
            for(int start=0;start<int(bucket.size());start+=capacity(r,c)) {
                int count=std::min(capacity(r,c),int(bucket.size())-start);
                for(int i=0;i<count;++i) {
                    auto& p=*bucket[start+i];
                    if(n%1024==0 && opts.default_hyperparams()) {
                        if(!d.loaded("direction"))d.load("direction",generate_direction());
                        graph.emit(d.kernel("direction","arc_direction",16),{spans},
                                   p.grad,p.moment,norm,x+n*i,dir_norm+i*spans);
                    } else ops.dispatch(n%8?"direction":"direction8",128,{spans},
                                        p.grad,p.moment,norm,x+n*i,dir_norm+i*spans,n,coef);
                }
                // The reduction divides the workgroup budget between rows.
                // Preserve this width even when replaying one row per group.
                for(int offset=0;offset<count;offset+=norm_batch(n)) {
                    int len=std::min(norm_batch(n),count-offset),width=1024;
                    for(int left=len;left>=2 && width>32;left/=2)width/=2;
                    ops.dispatch("finish_norm",width,{uint32_t(len)},dir_norm+offset*spans,frob+offset,spans,1.e-7f);
                }
                ops.dispatch(n%8?"normalize_direction":"normalize8",256,{divup(n,n%8?256:2048),uint32_t(count)},x,frob,n);
                bool fused=dim>=128 && std::max(r,c)<32768 && r%64==0 && c%64==0 &&
                           reduction_planes(Op::NN,r,dim,c,count)==1;
                for(int i=0;i<5;++i) {
                    ops.gram(x,g2,g,r,c,count);
                    if(i==4 && fused) {
                        auto cfg=detail::matrix_step_config(r,c);
                        int wm=cfg[5],wn=cfg[6];
                        std::string key="matrix_step";
                        for(int v:cfg)key+="_"+std::to_string(v);
                        if(!d.loaded(key))d.load(key,generate_forge(cfg.data()));
                        std::vector<uint64_t> addresses;
                        uint32_t bits;
                        std::memcpy(&bits,&factor,4);
                        for(int j=0;j<count;++j) {
                            auto& p=*bucket[start+j];
                            addresses.insert(addresses.end(),{uintptr_t(p.weight),uintptr_t(p.master),0,bits});
                        }
                        auto table=alloc_owned<uint64_t>(addresses.size());
                        d.transfer(table,addresses.data(),addresses.size()*8);
                        Grid grid{uint32_t(c/(32*wn)),uint32_t(r/(32*wm)),uint32_t(count)};
                        graph.emit(d.kernel(key,"arc_matrix_step",16*wm*wn),grid,
                                   r>c?x:g,r>c?g:x,table,coef);
                        break;
                    }
                    ops.mm(Op::NN,r,dim,c,r>c?x:g,r>c?g:x,y,count);
                    std::swap(x,y);
                }
                if(fused)continue;
                for(int i=0;i<count;++i) {
                    auto& p=*bucket[start+i];
                    ops.dispatch("apply_muon",256,{divup(n,256)},p.master,p.weight,x+i*n,coef,factor,n);
                }
            }
        }
    }
    recorded=true;
}
} // namespace axel
