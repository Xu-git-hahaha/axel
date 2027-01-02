#include <axel/tape.hpp>
#include <climits>
std::vector<uint8_t> generate_forge(int*);
std::vector<uint8_t> generate_fork_nt(int*);
std::vector<uint8_t> generate_fork_tn(int*);
std::vector<uint8_t> generate_gate(int*);
std::vector<uint8_t> generate_residual_grad(int);
std::vector<uint8_t> generate_tn_split(int*,int);
namespace axel {
// Calibration data for the Xe2 deterministic BF16 reduction order. These
// values describe the floating-point contract, independent of throughput
// tuning. Uncalibrated shapes use one ordered accumulator per output.
int reduction_planes(Op op,int m,int k,int n,int batch) {
    if(m==n && (op==Op::NT || op==Op::TN)) {
        bool t=op==Op::TN;
        if(m==192 && k==6144) {
            if(t)return batch<=5 || batch==10?4:batch==8?2:1;
            return batch==1 || batch==4 || batch==5?4:batch<=16?2:1;
        }
        if(m==256 && k==1536) {
            if(t)return batch<=4?4:batch<=8?2:1;
            return batch==1 || batch==3 || batch==4?4:
                   batch==2 || (batch>=9 && batch<=16)?2:1;
        }
        if(m==320 && k==1536) {
            if(t)return batch<3?4:batch==3 || batch==10 || batch==17?2:1;
            return batch==2?4:batch==1 || batch==4 || batch==5?2:1;
        }
        if(!t && m==128 && k==1536)return batch<=4?4:batch==5?2:1;
    }
    if(batch>1)return 1;
    if(op==Op::NT && m==1024 && (k==1536 || k==6144) && n<=16)return 8;
    if(op==Op::TN && m<=16 && k==1024 && (n==1536 || n==6144))return n==1536?4:2;
    if(op==Op::TN)return m==256 && k==1024 && n==1536?2:1;
    if(op==Op::NN) {
        if(m==256 && k==1536 && n==256)return 4;
        if(m==1024 && ((k==6144 && n==192)||(k==1536 && n==256)))return 2;
        return 1;
    }
    if(m==256 && k==1536 && (n==320 || n==512))return 2;
    if((k==1536 && n<=256) || (k==6144 && n==192)) {
        if(m==1024)return n==128?2:4;
        if(m==512)return 2;
    }
    return 1;
}
// Underfilled grids use disjoint K intervals and an ordered FP32 final sum.
// A narrow sibling projection may consume the same register loads of A.
bool Ops::split(Op op,int m,int k,int n,const BF16* a,const BF16* b,BF16* c,
                int side,const BF16* v,BF16* z,int batches) {
    int parts=reduction_planes(op,m,k,n,batches);
    const int cores=int(graph.device().xe_cores());
    const bool tn=op==Op::TN;
    if(parts==1 && batches==1 && k>=2560) {
        if(!side && ((op==Op::NT && n<=16 && m%8==0) || (op==Op::TN && m<=16 && n%16==0))) {
            int groups=op==Op::NT?m/8:n/8;
            if(groups<cores*2) {
                for(int p:{16,8,4,2}) {
                    if(k%(p*16)==0 && k/p>=256 && groups*(p/2)<=cores*2) {parts=p;break;}
                }
            }
        } else if(!side && m%64==0 && n%64==0 && m<65536) {
            int base_wgs=(m/64)*(n/64);
            int underfill_limit=tn && k>=16384?cores*2:cores;
            int max_total_wgs=tn && k>=65536?cores*12:(tn && k>=16384?cores*8:cores*2);
            if(base_wgs>0 && base_wgs<underfill_limit) {
                for(int p:{32,16,8,4,2}) {
                    if(!tn && (p>8 || k/(p*32)>=65536))continue;
                    if(tn && (k/p>=65536 || int64_t(m)*p>(1<<20)))continue;
                    int min_k_plane=(p>=16)?2048:512;
                    if(k%(p*32)==0 && k/p>=min_k_plane && int64_t(p)*m*n<(1LL<<31) &&
                       base_wgs*p<=max_total_wgs) {
                        parts=p;break;
                    }
                }
            }
        }
    }
    auto finish=[&](const float* src,BF16* dst) {
        if(m*n%4==0 && uintptr_t(dst)%8==0)
            dispatch("dense_planes",128,{divup(m*n,512)},src,dst,m*n/4,parts);
        else dispatch("finish_planes",256,{divup(m*n,256)},src,dst,m,n,n,parts);
    };
    if(!side && batches==1 && k%(parts*16)==0 &&
       ((op==Op::NT && n<=16 && m%8==0) || (op==Op::TN && m<=16 && n%16==0))) {
        auto tmp=graph.temporary<float>(0,size_t(parts)*m*n);
        uint32_t groups=op==Op::NT?m/8:n/8;
        dispatch(op==Op::NT?"thin_nt":"thin_tn",16,{groups,uint32_t(parts)},
                 a,b,tmp,m,k,n,parts);
        finish(tmp,c);
        return true;
    }
    if(parts==1 || m%64 || n%64 || k%(parts*32) || k/parts<320 ||
       (tn?(parts>32 || k/parts>=65536):(parts>15 || k/(parts*32)>=65536)) ||
       (uintptr_t(a)|uintptr_t(b)|uintptr_t(c))%64)return false;
    bool nt=op==Op::NT;
    if(side && (batches!=1 || !nt || !v || !z || (side!=4 && side!=8 && side!=16) ||
       m%128 || k%(parts*64) || k<2560 || (uintptr_t(v)|uintptr_t(z))%64))return false;
    auto& dev=graph.device();
    auto tmp=graph.temporary<float>(0,size_t(parts)*m*n);
    if(side) {
        int extra=parts*2,s=n%192==0?48:32,wn=n%(s*4)==0?4:2;
        int cfg[]={m,k,n,side,parts,extra,32,s,4,wn,3,2,54,256};
        std::string key="fork";
        for(auto x:cfg)key+="_"+std::to_string(x);
        if(!dev.loaded(key))dev.load(key,generate_fork_nt(cfg));
        float* scratch=graph.temporary<float>(1,size_t(extra)*m*16);
        graph.emit(dev.kernel(key,"arc_fork_nt",64*wn),{uint32_t(m/128),uint32_t(n/(s*wn)),uint32_t(parts)},
                   a,b,v,tmp,scratch);
        dispatch("finish_planes",128,{divup(m*side,128)},scratch,z,m,side,16,extra);
        finish(tmp,c);
        return true;
    }
    int r=nt||tn?32:16,s=nt && n%192==0?48:32;
    int wn=nt && n%(4*s)==0?4:2;
    int wm=m%(r*4)==0?4:2;
    int policy=tn?6:(nt?60:54)|(parts<<10);
    int cfg[]={m,tn?k/parts:k,n,r,s,wm,wn,3,2,int(nt),nt||tn?256:128,policy,0,0,0};
    std::string name=tn?"arc_tn":nt?"arc_hc":"arc_dlow";
    std::string key=name+"_planes_"+std::to_string(parts);
    for(auto x:cfg)key+="_"+std::to_string(x);
    if(!dev.loaded(key))dev.load(key,tn?generate_tn_split(cfg,parts):generate_forge(cfg));
    Grid grid{uint32_t(n/(s*wn)),uint32_t(m/(wm*r)),uint32_t(parts)};
    if(nt)std::swap(grid.x,grid.y);
    auto kernel=dev.kernel(key,name,16*wm*wn);
    for(int i=0;i<batches;++i) {
        graph.emit(kernel,grid,a+i*m*k,b+i*n*k,tmp);
        finish(tmp,c+i*m*n);
    }
    return true;
}
std::pair<Tensor&,Tensor&> Tape::project_pair(Tensor& x,Tensor& main,Tensor& side) {
    return project_pair(x,main,side,nullptr);
}
std::pair<Tensor&,Tensor&> Tape::project_pair(Tensor& x,Tensor& main,Tensor& side,
                                                std::shared_ptr<bool> folded) {
    check(x);check(main);check(side);
    if(x.cols!=main.cols || x.cols!=side.cols)
        throw std::invalid_argument("Projection dimensions do not agree");
    auto& a=output(x.rows,main.rows,x.requires_grad||main.requires_grad);
    auto& b=output(x.rows,side.rows,x.requires_grad||side.requires_grad);
    if(!ops.split(Op::NT,x.rows,x.cols,main.rows,x.data,main.data,a.data,side.rows,side.data,b.data)){
        ops.mm(Op::NT,x.rows,x.cols,main.rows,x.data,main.data,a.data);
        ops.mm(Op::NT,x.rows,x.cols,side.rows,x.data,side.data,b.data);
    }
    vjp.emplace_back([this,&x,&main,&side,&a,&b,folded]{
        bool active_a=written.count(a.grad),active_b=written.count(b.grad);
        int m=main.rows,k=x.rows,n=x.cols;
        if(active_a && active_b && main.requires_grad && side.requires_grad &&
           side.rows==4 && m%64==0 && m<=512 && k%64==0 && k>=384 && k<=4096 &&
           n%128==0 && n>=512 && n<=32768) {
            int s=n%192==0?48:32;
            int cfg[]={m,k,n,4,s,2,4,2,2,3620};
            std::string key="fork_tn";
            for(int val:cfg)key+="_"+std::to_string(val);
            if(!device.loaded(key))device.load(key,generate_fork_tn(cfg));
            auto da=destination(main),db=destination(side);
            graph.emit(device.kernel(key,"arc_fork_tn",128),{uint32_t(n/(4*s)),uint32_t(m/64)},
                       a.grad,b.grad,x.data,da,db);
            receive(main,da);receive(side,db);
        }else{
            if(active_a)gradient(main,Op::TN,k,a.grad,x.data);
            if(active_b)gradient(side,Op::TN,k,b.grad,x.data);
        }
        if(active_b && !(folded && *folded))gradient(x,Op::NN,side.rows,b.grad,side.data);
        if(active_a) {
            BF16* xg=x.requires_grad?ensure_grad(x):nullptr;
            auto at=xg?norm_inputs.find(xg):norm_inputs.end();
            if(at!=norm_inputs.end() && written.count(xg)) {
                at->second.dy=a.grad;
                at->second.weight=main.data;
                at->second.width=m;
            }
            else gradient(x,Op::NN,m,a.grad,main.data);
        }
    });
    return {a,b};
}

std::pair<Tensor&,Tensor*> Tape::normalized_gate(Tensor& x,Parameter& scale,Tensor& down,Tensor& up,
                                                 int streams,Tensor* side) {
    check(x);
    if(streams<1 || x.cols%streams)throw std::invalid_argument("Invalid stream count");
    int g=x.cols/streams,k=down.rows;
    auto& y=rms(x,scale,g);
    // The hidden RMS result has no other users. Its last projection
    // adjoint can be evaluated directly in the norm's reverse pass.
    if(!options.eval_only && x.requires_grad && y.requires_grad &&
       side && (streams==2 || streams==4) && (x.rows==512 || x.rows==1024) &&
       g%128==0 && g>=768 && g<=1536 && k%32==0 && k>=160 && k<=256)
        norm_inputs[ensure_grad(y)].skip=ensure_grad(x);
    return gated(y,down,up,streams,side);
}

// A projected sigmoid need not materialize the wide gate. Repeat its
// small GEMM in backward and use the register-resident, rounded sigmoid
// for both gradients. The narrow branch is a separate ordered DPAS sum.
std::pair<Tensor&,Tensor*> Tape::gated(Tensor& x,Tensor& down,Tensor& up,int streams,Tensor* side) {
    check(x);check(down);check(up);
    int rows=x.rows,k=down.rows;
    if(streams<=0 || x.cols%streams || down.cols!=x.cols || up.cols!=k || up.rows!=x.cols)
        throw std::invalid_argument("Invalid projected mixture");
    int width=x.cols/streams;
    Tensor *a,*b=nullptr;
    auto folded=std::make_shared<bool>(false);
    if(side){
        auto pair=project_pair(x,down,*side,folded);
        a=&pair.first;b=&pair.second;
    }else a=&linear(x,down);
    auto& low=silu(*a,float(streams));
    if((streams!=4 && streams!=2) || rows%128 || rows>1048576 || k%32 || k<64 || k>512 ||
        width%128 || width<128 || width>32768) {
        // Generalized SLM-tiled XMX fused projected-mixture path for arbitrary stream counts,
        // arbitrary row/column/rank dimensions, without materializing [rows, streams * width].
        if(streams>=2) {
            auto& y=output(rows,width,x.requires_grad||low.requires_grad||up.requires_grad);
            Grid fgrid{divup(uint32_t(width),32u),divup(uint32_t(rows),32u)};
            ops.dispatch("gated_mix_fwd",128,fgrid,low.data,up.data,x.data,y.data,
                         uint32_t(rows),uint32_t(k),uint32_t(width),uint32_t(streams));
            vjp.emplace_back([this,&low,&x,&up,&y,streams,width,rows,k,fgrid]{
                if(!written.count(y.grad))return;
                auto dx=destination(x);
                auto dz=graph.temporary<BF16>(2,x.size());
                ops.dispatch("gated_mix_bwd",128,fgrid,low.data,up.data,x.data,y.grad,dx,dz,
                             uint32_t(rows),uint32_t(k),uint32_t(width),uint32_t(streams));
                receive(x,dx);
                gradient(up,Op::TN,rows,dz,low.data);
                gradient(low,Op::NN,x.cols,dz,up.data);
            });
            return {y,b};
        }
        auto& wide=linear(low,up);
        return {mix(x,wide,streams),b};
    }
    auto& y=output(rows,width,x.requires_grad||low.requires_grad||up.requires_grad);
    auto load=[this,rows,width,k,streams](bool back,int branch,bool contracted=false) {
        int flags=back?(branch?96264:77832):3145736;
        if(contracted)flags|=32768;
        int cfg[]={16,32,back?2:8,back?4:2,4,int(back),flags,0,256,rows,k,width,streams,branch};
        std::string key="project";
        for(int val:cfg)key+="_"+std::to_string(val);
        if(!device.loaded(key))device.load(key,generate_gate(cfg));
        return device.kernel(key,back?"arc_project_b":"arc_project_f",back?128:256);
    };
    graph.emit(load(false,0),{uint32_t(width/64),uint32_t(rows/128)},low.data,up.data,
               x.data,y.data,y.data,y.data);
    vjp.emplace_back([this,&low,&x,&up,&y,side,b,folded,load,streams,width,rows]{
        if(!written.count(y.grad))return;
        auto dx=destination(x);
        auto dz=graph.temporary<BF16>(2,x.size());
        Grid grid{uint32_t(streams),uint32_t(rows/32),uint32_t(width/128)};
        if(side && b && written.count(b->grad) && (side->rows==4 || side->rows==8)) {
            auto it=norm_inputs.find(x.grad);
            if(it!=norm_inputs.end() && dx==x.grad && written.count(it->second.skip) &&
               streams==4 && width%256==0 && side->rows==streams) {
                // The private RMS output has exactly these two users. Retain
                // the compact operands until the projection and RMS adjoints.
                auto& p=it->second;
                p.low=low.data;p.up=up.data;p.delta=y.grad;
                p.branch=b->grad;p.side=side->data;p.streams=streams;
                graph.emit(load(true,0,true),grid,low.data,up.data,x.data,y.grad,dz,dz);
            } else graph.emit(load(true,side->rows),grid,low.data,up.data,x.data,y.grad,dx,dz,b->grad,side->data);
            *folded=true;
        }else graph.emit(load(true,0),grid,low.data,up.data,x.data,y.grad,dx,dz);
        receive(x,dx);
        gradient(up,Op::TN,rows,dz,low.data);
        gradient(low,Op::NN,x.cols,dz,up.data);
    });
    return {y,b};
}
BF16* Tape::destination(Tensor& x) {
    if(x.requires_grad && written.insert(ensure_grad(x)).second)return x.grad;
    if(ckpt_mode_!=CheckpointMode::None)return saved_array<BF16>(x.size());
    return acquire_grad_buf(x.numel()*sizeof(BF16));
}
void Tape::receive(Tensor& x,BF16* term){
    if(x.requires_grad)accumulate(x.grad,term,x.size());
    if(ckpt_mode_==CheckpointMode::None && (!x.requires_grad || term!=x.grad))
        release_grad_buf(term);
}
Tensor& Tape::silu(Tensor& x,float divisor) {
    check(x);
    if(!std::isfinite(divisor)||divisor==0)throw std::invalid_argument("Invalid SiLU divisor");
    auto& y=output(x.rows,x.cols,x.requires_grad);
    int n=x.size();
    ops.dispatch("silu_scaled",256,{divup(n,256)},x.data,y.data,n,divisor);
    vjp.emplace_back([this,&x,&y,n,divisor]{
        if(!written.count(y.grad))return;
        auto dx=destination(x);
        ops.dispatch("silu_scaled_grad",256,{divup(n,256)},x.data,y.grad,dx,n,divisor);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::repeat(Tensor& x,int copies) {
    check(x);
    if(copies<1 || x.size()>INT_MAX/copies)throw std::invalid_argument("Invalid repetition count");
    auto& y=output(x.rows,x.cols*copies,x.requires_grad);
    ops.dispatch("repeat_stream",256,{divup(y.size(),256)},x.data,y.data,y.size(),x.cols,copies);
    vjp.emplace_back([this,&x,&y,copies] {
        if(!written.count(y.grad))return;
        auto dx=destination(x);
        ops.dispatch("reduce_stream",256,{divup(x.size(),256)},y.grad,dx,x.size(),x.cols,copies);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::mix(Tensor& x,Tensor& logits,int streams) {
    check(x);check(logits);
    if(streams<1 || x.cols%streams || x.rows!=logits.rows || x.cols!=logits.cols)
        throw std::invalid_argument("Invalid gated mixture");
    auto& y=output(x.rows,x.cols/streams,x.requires_grad||logits.requires_grad);
    ops.dispatch("mix_stream",256,{divup(y.size(),256)},x.data,logits.data,y.data,y.size(),y.cols,streams);
    vjp.emplace_back([this,&x,&logits,&y,streams] {
        if(!written.count(y.grad))return;
        auto dx=destination(x),dz=destination(logits);
        ops.dispatch("mix_stream_grad",256,{divup(x.size(),256)},x.data,logits.data,y.grad,
                     dx,dz,x.size(),y.cols,streams);
        receive(x,dx);receive(logits,dz);
    });
    return y;
}
Tensor& Tape::inject(Tensor& residual,Tensor& values,Tensor& logits) {
    check(residual);check(values);check(logits);
    int s=logits.cols,h=values.cols;
    if(values.rows!=residual.rows || logits.rows!=residual.rows || int64_t(h)*s!=residual.cols)
        throw std::invalid_argument("Invalid residual injection");
    auto& y=output(values.rows,residual.cols,
                   residual.requires_grad||values.requires_grad||logits.requires_grad);
    auto weights=saved_array<BF16>(logits.size());
    ops.dispatch("injection_gate",128,{divup(logits.size(),128)},logits.data,weights,logits.size(),s);
    if(s==4 && h%8==0) {
        injection={residual.data,values.data,weights,y.data,h};
        graph.pending=[this,&residual,&values,weights,&y,h]{
            ops.dispatch("residual4",64,{divup(h,512),uint32_t(values.rows)},
                         residual.data,values.data,weights,y.data,h);
        };
    } else ops.dispatch("inject_stream",256,{divup(y.size(),256)},residual.data,values.data,weights,
                 y.data,y.size(),h,s);
    vjp.emplace_back([this,&residual,&values,&logits,&y,s,h,weights] {
        if(!written.count(y.grad))return;
        if(residual.requires_grad) {
            if(written.insert(ensure_grad(residual)).second){
                // Reverse topological order makes y.grad immutable from
                // here to the end of the step. Keep one pending edge.
                graph.materialize();
                graph.skip={residual.grad,y.grad,2ull*y.size()};
            } else accumulate(residual.grad,y.grad,y.size());
        }
        if(values.requires_grad && logits.requires_grad && s==4 && h%256==0 && h>=512 && h<=2048) {
            auto dx=destination(values),dz=destination(logits);
            auto name="inject_grad_"+std::to_string(h);
            if(!device.loaded(name))device.load(name,generate_residual_grad(h));
            graph.emit(device.kernel(name,"arc_residual_grad",16),{uint32_t(values.rows)},
                       y.grad,values.data,weights,dx,dz);
            receive(values,dx);receive(logits,dz);
            return;
        }
        if(values.requires_grad) {
            auto dx=destination(values);
            if(s==4 && h%8==0)
                ops.dispatch("residual4_grad",64,{divup(h,512),uint32_t(values.rows)},y.grad,weights,dx,h);
            else ops.dispatch("inject_values",256,{divup(values.size(),256)},y.grad,weights,dx,values.size(),h,s);
            receive(values,dx);
        }
        if(logits.requires_grad) {
            auto dz=destination(logits);
            ops.dispatch("inject_logits",128,{divup(logits.size(),4)},y.grad,values.data,weights,
                         dz,logits.size(),h,s);
            receive(logits,dz);
        }
    });
    return y;
}
} // namespace axel
