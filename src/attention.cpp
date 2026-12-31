#include <axel/tape.hpp>
#include <climits>

std::vector<uint8_t> generate_ordered(int*);
std::vector<uint8_t> generate_teacher(int,int,int,int,int);

namespace axel {
void Ops::ordered(Op op,int m,int k,int n,const float* a,const float* b,float* c,int batch,bool causal) {
    ordered_impl(op,m,k,n,a,b,c,batch,causal,false);
}
void Ops::ordered_impl(Op op,int m,int k,int n,const float* a,const float* b,float* c,
                       int batch,bool causal,bool private_scores) {
    if(causal && m!=(op==Op::NT?n:k))
        throw std::invalid_argument("Causal product requires matching time axes");
    if(m<32 || k<32 || n<32 || m%32 || k%32 || n%32 ||
       std::max({m,k,n})>8192 || batch<=0 ||
       int64_t(batch)*std::max({m*k,k*n,m*n})>INT32_MAX/2)
        throw std::invalid_argument("Ordered FP32 product requires aligned tiles");
    // Split the contraction on narrow output grids. Each partial is a
    // regular batched matrix, with no atomics or cross-batch reductions.
    int parts=1;
    if(op==Op::TN && k==4096 && m*n==64*256 && batch==1)parts=16;
    if(op==Op::TN && k==512 && m*n==64*512 && batch==8)parts=2;
    if(op==Op::NN && k==256 && m==256 && n==128 && batch==4)parts=2;
    if(parts>1 && !causal) {
        auto& d=graph.device();
        auto tmp=graph.temporary<float>(31,size_t(batch)*parts*m*n);
        if(op==Op::NN){
            auto src=graph.temporary<float>(32,size_t(batch)*m*k);
            graph.emit(d.kernel("attention","order_pack",128),{uint32_t(batch*m*k/128)},a,src,m,k,parts);
            a=src;
        }
        ordered(op,m,k/parts,n,a,b,tmp,batch*parts);
        graph.emit(d.kernel("attention","order_finish",128),{uint32_t(batch*m*n/128)},tmp,c,m*n,parts);
        return;
    }
    int mode=op==Op::NT?1:op==Op::TN?2:0;
    int wm=m%128==0?4:m%64==0?2:1,wn=mode==1?1:2;
    auto& dev=graph.device();
    bool tiled=mode==1 && n>=512 && n%64==0 && m%32==0 && batch<=8;
    if(causal && mode==1)wn=n%64==0?4:2;
    int r=32,stages=2,flags=causal?512:128;
    bool sweep=causal && mode!=1 && m%64==0 && m>=512 && n<=256;
    if(tiled){
        wm=2;wn=4;r=16;
        flags|=4|64;
    } else if(sweep) {
        // Consecutive workgroups visit independent heads at the same
        // query block. Schedule the long causal chains first.
        wm=4;wn=2;r=16;stages=4;
        flags|=4|64;
        if(mode==0)flags|=32;
    }
    if(private_scores && causal && mode==1)flags|=8;
    int cfg[]={m,k,n,r,16,wm,wn,mode,stages,0,128,flags};
    std::string name="ordered_"+std::to_string(mode)+"_"+std::to_string(m)
                     +"_"+std::to_string(k)+"_"+std::to_string(n)+(causal?"_causal":"")+(tiled?"_local":"");
    if(flags&8)name+="_partial";
    if(!dev.loaded(name))dev.load(name,generate_ordered(cfg));
    Grid grid{uint32_t(n/(16*wn)),uint32_t(m/(r*wm)),uint32_t(batch)};
    if(flags&64)std::swap(grid.y,grid.z);
    graph.emit(dev.kernel(name,"arc_ordered_mm",16*wm*wn),grid,a,b,c);
}
} // namespace axel

namespace axel {
Tensor& Tape::view(Tensor& x,int columns) {
    check(x);
    if(columns<=0 || x.size()%columns)throw std::invalid_argument("Incompatible view");
    return tensors.emplace_back(Tensor{x.size()/columns,columns,x.data,x.grad,x.requires_grad,this});
}

Tensor& Tape::attention(Tensor& q,Tensor& k,Tensor& v,const uint8_t* mask,int t,int d) {
    check(q);check(k);check(v);
    if(!mask || !device.loaded("attention") || t<256 || t>2048 || (t&(t-1)) ||
       d<32 || d>8192 || d%32 || q.cols%d || q.rows%t || k.rows!=q.rows ||
       v.rows!=q.rows || v.cols!=k.cols || k.cols%d || q.cols%k.cols ||
       int64_t(q.rows)*t*(q.cols/d)>INT32_MAX/2)
        throw std::invalid_argument("Invalid grouped attention geometry, mask or module");
    int h=q.cols/d,kv=k.cols/d,rep=h/kv,bh=q.rows/t*h,n=q.size();
    float scale=float(std::sqrt(1./std::sqrt(double(d))));
    auto& y=output(q.rows,q.cols,q.requires_grad||k.requires_grad||v.requires_grad);
    auto expand=[this,n,h,d,t](const BF16* src,float* dst,int count,float gain) {
        graph.emit(device.kernel("attention","expand_heads",128),{uint32_t(n/1024)},
                   src,dst,t,d,h,count,gain);
    };
    auto shrink=[this,n,h,d,t](const float *src,BF16* dst,int count,float gain,uint32_t transpose) {
        graph.emit(device.kernel("attention",transpose?"reduce_heads":"reduce_heads8",128),{uint32_t(n/count/(transpose?128:1024))},
                   src,dst,t,d,h/count,count,gain,transpose);
    };
    auto a=device.array<float>(n),b=device.array<float>(n),c=device.array<float>(n);
    auto p=device.array<float>(size_t(bh)*t*t);
    auto out=graph.temporary<float>(26,n);
    expand(q.data,a,1,scale);expand(k.data,b,rep,scale);expand(v.data,c,rep,1.f);
    auto it=causal_masks.find(mask);
    bool causal=it!=causal_masks.end() && it->second==std::make_pair(t,q.rows);
    // Keep each temporary score region small enough for local reuse.
    // A tile must not cross into a different batch's mask.
    int tile=std::max(1,(8<<20)/(4*t*t));
    int heads=std::min(h,2*tile);
    for(int base=0;base<bh;base+=h)for(int j=0;j<h;j+=heads) {
        int count=std::min(heads,h-j),offset=(base+j)*t*d;
        auto score=p+size_t(base+j)*t*t;
        ops.ordered_impl(Op::NT,t,d,t,a+offset,b+offset,score,count,causal,true);
        graph.emit(device.kernel("attention","softmax_masked",32),{uint32_t(count*t)},
                   score,mask+size_t(base/h)*t*t,t,count,uint32_t(causal));
    }
    ops.ordered(Op::NN,t,t,d,p,c,out,bh,causal);
    shrink(out,y.data,1,1.f,0);
    vjp.emplace_back([=,&q,&k,&v,&y] {
        if(!y.requires_grad || !written.count(y.grad))return;
        auto dy=graph.temporary<float>(26,n),tmp=graph.temporary<float>(27,n);
        expand(y.grad,dy,1,1.f);
        if(v.requires_grad) {
            auto dv=destination(v);
            ops.ordered(Op::TN,t,t,d,p,dy,tmp,bh,causal);
            shrink(tmp,dv,rep,1.f,0);
            receive(v,dv);
        }
        if(!q.requires_grad && !k.requires_grad)return;
        auto dp=graph.temporary<float>(28,size_t(bh)*t*t);
        for(int j=0;j<bh;j+=tile) {
            int count=std::min(tile,bh-j),offset=j*t*d;
            size_t start=size_t(j)*t*t;
            // Future keys have zero probability under our own causal mask.
            // Keep the dense product for externally supplied masks.
            ops.ordered_impl(Op::NT,t,d,t,dy+offset,c+offset,dp+start,count,causal,true);
            graph.emit(device.kernel("attention","softmax_grad",64),{uint32_t(count*t)},
                       dp+start,p+start,t,uint32_t(causal));
        }
        if(k.requires_grad) {
            auto dk=destination(k);
            ops.ordered(Op::TN,t,t,d,dp,a,tmp,bh,causal);
            shrink(tmp,dk,rep,scale,0);
            receive(k,dk);
        }
        if(q.requires_grad) {
            auto dq=destination(q);
            ops.ordered(Op::NN,t,t,d,dp,b,tmp,bh,causal);
            shrink(tmp,dq,1,scale,0);
            receive(q,dq);
        }
    });
    return y;
}
} // namespace axel

namespace axel {
std::pair<Tensor&,Tensor&> Tape::split(Tensor& x,int width,int left) {
    check(x);
    if(width<2 || left<1 || left>=width || x.cols%width)
        throw std::invalid_argument("Invalid grouped feature split");
    int cols=x.cols/width*left;
    auto& a=output(x.rows,cols,x.requires_grad);
    auto& b=output(x.rows,x.cols-cols,x.requires_grad);
    bool aligned=width%8==0 && left%8==0;
    auto kernel=device.kernel("attention",aligned?"split_features8":"split_features",128);
    Grid grid{divup(x.size(),aligned?1024:128)};
    graph.emit(kernel,grid,x.data,a.data,b.data,x.size(),width,left,0u);
    vjp.emplace_back([=,&a,&b,&x] {
        if(!x.requires_grad || (!written.count(a.grad)&&!written.count(b.grad)))return;
        if(!written.count(a.grad))graph.clear(a.grad,size_t(a.size())*2);
        if(!written.count(b.grad))graph.clear(b.grad,size_t(b.size())*2);
        auto dst=destination(x);
        graph.emit(kernel,grid,dst,a.grad,b.grad,x.size(),width,left,1u);
        receive(x,dst);
    });
    return {a,b};
}
Tensor& Tape::pool(Tensor& x,int factor) {
    check(x);
    if(factor<1 || x.rows%factor)throw std::invalid_argument("Incomplete pool");
    auto& y=output(x.rows/factor,x.cols,x.requires_grad);
    Grid grid{divup(y.size(),128)};
    auto kernel=device.kernel("attention","pool_tokens",128);
    graph.emit(kernel,grid,x.data,y.data,y.size(),x.cols,factor,0u);
    vjp.emplace_back([=,&x,&y] {
        if(!y.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x);
        graph.emit(kernel,grid,dx,y.grad,y.size(),x.cols,factor,1u);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::rotary(Tensor& x,int seq,int width,int r,float base,int stride) {
    check(x);
    if(width<=0 || x.cols%width || r<2 || r>width || r%2 || !(base>=1.f) ||
       !std::isfinite(base) || seq<=0 || x.rows%seq || stride<1 || seq>INT32_MAX/stride)
        throw std::invalid_argument("Invalid rotary geometry");
    auto table=device.array<BF16>(size_t(seq)*r);
    std::vector<BF16> phase(size_t(seq)*r);
    for(int j=0;j<r/2;j++) {
        float f=1.f/float(std::pow(double(base),double(2*j)/r));
        for(int t=0;t<seq;t++){
            float x=float(t*stride)*f;
            phase[t*r+j]=round_bf(std::cos(x));
            phase[t*r+j+r/2]=round_bf(std::sin(x));
        }
    }
    device.transfer(table,phase.data(),phase.size()*2);
    auto& y=output(x.rows,x.cols,x.requires_grad);
    bool pairs=width%32==0 && r%32==0 && width<=512;
    auto kernel=device.kernel("attention",pairs?"rotary_pairs":"rotary_bf",128);
    Grid grid{pairs?divup(x.size()/width,8):divup(x.size(),128)};
    graph.emit(kernel,grid,x.data,table,y.data,x.size(),x.cols,width,r,seq,0u);
    vjp.emplace_back([=,&x,&y] {
        if(!y.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x);
        graph.emit(kernel,grid,y.grad,table,dx,x.size(),x.cols,width,r,seq,1u);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::sigmoid_gate(Tensor& x,Tensor& gate) {
    check(x);check(gate);
    if(x.rows!=gate.rows || x.cols!=gate.cols)
        throw std::invalid_argument("Incompatible gate");
    auto& y=output(x.rows,x.cols,x.requires_grad||gate.requires_grad);
    Grid grid{divup(x.size(),128)};
    graph.emit(device.kernel("attention","sigmoid_mul",128),grid,x.data,gate.data,y.data,x.size());
    vjp.emplace_back([=,&x,&gate,&y] {
        if(!y.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x),dg=destination(gate);
        graph.emit(device.kernel("attention","sigmoid_mul_bwd",128),grid,x.data,gate.data,y.grad,dx,dg,x.size());
        receive(x,dx);receive(gate,dg);
    });
    return y;
}
} // namespace axel

namespace axel {
std::pair<const uint8_t*,const float*> Tape::index_mask(Tensor& q,Tensor& k,Tensor& iq,Tensor& ik,
                                                         int t,int d,int budget) {
    check(q);check(k);check(iq);check(ik);
    int w=ik.cols;
    if(t<256 || t>2048 || (t&(t-1)) || q.rows%t || d<32 || d%32 ||
       q.cols%d || k.cols%d || q.cols%k.cols || iq.cols%w || w%32 ||
       k.rows!=q.rows || iq.rows!=q.rows || iq.rows%ik.rows ||
       !device.loaded("attention"))throw std::invalid_argument("Invalid attention index geometry");
    int h=q.cols/d,kv=k.cols/d,ih=iq.cols/w,f=iq.rows/ik.rows;
    if((f!=2 && f!=4 && f!=8) || t/f>512 || budget<f || budget%f || ih>8192/t ||
       int64_t(h)*q.rows*t>INT32_MAX/2 ||
       int64_t(ih)*q.rows*(t/f)>INT32_MAX/2)
        throw std::invalid_argument("Invalid compression, budget or batch size");
    int g=t/f,batch=q.rows/t,rows=q.rows,groups=rows*g,valid=batch*(t-f+1);
    float scale=float(1./std::sqrt(double(w))),normal=float(1./std::sqrt(double(d)));
    auto dispatch=[this](const char *name,int threads,Grid grid,const auto&... a) {
        graph.emit(device.kernel("attention",name,threads),grid,a...);
    };
    auto products=[&](const Tensor& a,const Tensor& b,float* out,int cols,int heads,
                      int keys,int width,float factor) {
        Grid grid{uint32_t(cols/16),uint32_t(t/8),uint32_t(batch*heads)};
        dispatch("head_products",16,grid,a.data,b.data,out,t,cols,heads,keys,width,factor);
    };
    auto mask=device.array<uint8_t>(rows*t);
    auto target=device.array<float>(groups),logp=device.array<float>(groups);
    if(f==4) {
        auto scores=graph.temporary<BF16>(28,size_t(rows)*t*h);
        if(d<=256 && q.cols<=16384) {
            std::string key="teacher";
            for(int dim:{t,h,kv,d,batch})key+="_"+std::to_string(dim);
            if(!device.loaded(key))device.load(key,generate_teacher(t,h,kv,d,batch));
            graph.emit(device.kernel(key,"arc_teacher",16),
                       {uint32_t(t/32*(h/kv)),uint32_t(t/32*kv),uint32_t(batch)},
                       q.data,k.data,scores);
        } else dispatch("teacher_scores",16,{uint32_t(t/16),uint32_t(t/16),uint32_t(batch*h)},
                 q.data,k.data,scores,t,h,kv,d);
        std::string name="teacher_pool"+std::to_string(t);
        dispatch(name.c_str(),128,{uint32_t(rows)},scores,target,h,normal);
    } else {
        auto tmp=graph.temporary<float>(28,size_t(rows)*t*h);
        // The target is detached. Reuse the dense score workspace as soon
        // as the head reduction has finished, before recording sparse attention.
        products(q,k,tmp,t,h,kv,d,normal);
        dispatch("causal_blocks",128,{uint32_t(rows*t/128)},mask,t,f);
        dispatch("softmax_masked",32,{uint32_t(rows*h)},tmp,mask,t,h,0u);
        dispatch("index_pool",128,{uint32_t(groups/128)},tmp,target,t,h,f);
    }
    auto votes=graph.temporary<float>(29,size_t(groups)*ih);
    products(iq,ik,votes,g,ih,1,w,1.f);
    dispatch("choose_groups",g,{uint32_t(rows)},votes,mask,t,ih,f,budget/f);
    auto dots=device.array<float>(size_t(groups)*ih);
    auto a=device.array<float>(iq.size()),b=device.array<float>(ik.size());
    dispatch("index_widen",128,{uint32_t(iq.size()/128)},iq.data,a);
    dispatch("index_widen",128,{uint32_t(ik.size()/128)},ik.data,b);
    ops.ordered(Op::NT,t*ih,w,g,a,b,dots,batch);
    dispatch("index_logits",128,{uint32_t(groups/128)},dots,logp,t,ih,f,scale);
    dispatch("index_log_prob",32,{uint32_t(rows)},logp,g);
    auto loss_rows=graph.temporary<float>(30,valid);
    auto divergence=device.array<float>(1);
    dispatch("index_loss",32,{uint32_t(rows)},target,logp,loss_rows,t,f);
    ops.dispatch("mean_loss",1024,{1},loss_rows,divergence,valid,valid);
    auxiliary.push_back(divergence);
    vjp.emplace_back([=,&iq,&ik] {
        float coeff=(auxiliary_weight*(1.f/float(auxiliary.size())))*(1.f/float(valid));
        dispatch("index_grad",32,{uint32_t(rows)},target,logp,dots,t,ih,f,scale,coeff);
        auto temp=graph.temporary<float>(27,iq.size());
        if(ik.requires_grad) {
            auto dst=destination(ik);
            if(ih==4)
                dispatch("broadcast_keys4",512,{uint32_t(w/16),uint32_t(g/4),uint32_t(batch)},a,dots,dst,t,g,w);
            else dispatch("broadcast_keys_grad",128,{uint32_t(ik.size()/16)},a,dots,dst,t,g,ih,w);
            receive(ik,dst);
        }
        if(iq.requires_grad) {
            auto dst=destination(iq);
            ops.ordered(Op::NN,t*ih,g,w,dots,b,temp,batch);
            dispatch("index_narrow",128,{uint32_t(iq.size()/128)},temp,dst,t*ih,w,0u);
            receive(iq,dst);
        }
    });
    causal_masks.emplace(mask,std::make_pair(t,q.rows));
    return {mask,divergence};
}
} // namespace axel
