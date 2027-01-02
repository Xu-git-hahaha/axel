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
    else if(op==Op::TN && k==512 && m*n==64*512 && batch==8)parts=2;
    else if(op==Op::NN && k==256 && m==256 && n==128 && batch==4)parts=2;
    else if(!causal && k>=128) {
        int cores=int(graph.device().xe_cores());
        int groups=batch*(m/32)*(n/16);
        if(groups>0 && groups<cores && (op==Op::TN || (op==Op::NN && (batch*m*k)%128==0)) && (batch*m*n)%128==0) {
            for(int cand:{16,8,4,2}) {
                if(k%(cand*32)==0 && k/cand>=64 && groups*(cand/2)<=cores) {parts=cand;break;}
            }
        }
    }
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
    auto& alias=tensors.emplace_back(Tensor{x.size()/columns,columns,x.data,x.grad,x.requires_grad,this});
    alias.grad_owner=x.grad_owner?x.grad_owner:&x;
    alias.poolable_grad=false;
    return alias;
}

Tensor& Tape::flash_attention(Tensor& q,Tensor& k,Tensor& v,int t,int d,bool causal,
                              const uint8_t* mask,const int32_t* doc_ids) {
    check(q);check(k);check(v);
    if(!device.loaded("attention")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("attention",dir?std::string(dir)+"/attention.bin":"build/attention.bin");
    }
    if(t<1 || d<1 || q.cols%d || q.rows%t || k.rows!=q.rows || v.rows!=q.rows ||
       v.cols!=k.cols || k.cols%d || q.cols%k.cols)
        throw std::invalid_argument("Invalid flash attention geometry");
    int h=q.cols/d,kv=k.cols/d,rep=h/kv,batch=q.rows/t,bh=batch*h;
    float scale=float(1./std::sqrt(double(d)));
    bool need_grad=!options.eval_only && (q.requires_grad||k.requires_grad||v.requires_grad);
    auto& y=output(q.rows,q.cols,need_grad);
    auto lse=saved_array<float>(size_t(bh)*t);
    const uint8_t* mask_arg=mask?mask:reinterpret_cast<const uint8_t*>(q.data);
    const int32_t* doc_arg=doc_ids?doc_ids:reinterpret_cast<const int32_t*>(q.data);
    uint32_t has_mask=mask!=nullptr?1u:0u;
    uint32_t has_docs=doc_ids!=nullptr?1u:0u;
    uint32_t is_causal=causal?1u:0u;
    bool fast_xmx=(d<=256);
    const char* suffix=d<=64?"64":(d<=128?"128":"256");
    uint32_t wg_threads=(d<=128)?128u:64u;
    uint32_t tile_rows=(d<=128)?64u:32u;
    uint32_t n32=divup(uint32_t(t),32u);
    uint8_t* tile_map=fast_xmx?saved_array<uint8_t>(size_t(batch)*n32*n32):nullptr;
    if(fast_xmx) {
        graph.emit(device.kernel("attention","build_flash_tile_mask",256),
                   {n32,n32,uint32_t(batch)},
                   mask_arg,doc_arg,tile_map,uint32_t(t),n32,is_causal,has_mask,has_docs);
        std::string fname=std::string("flash_attn_fwd")+suffix;
        graph.emit(device.kernel("attention",fname,wg_threads),{divup(uint32_t(t),tile_rows),uint32_t(bh)},
                   q.data,k.data,v.data,mask_arg,doc_arg,tile_map,y.data,lse,
                   uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),n32,scale,is_causal,has_mask,has_docs);
    } else {
        graph.emit(device.kernel("attention","flash_attn_fwd_general",16),{uint32_t(t),uint32_t(bh)},
                   q.data,k.data,v.data,mask_arg,y.data,lse,
                   uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),scale,is_causal,has_mask);
    }
    if(need_grad) {
        vjp.emplace_back([=,&q,&k,&v,&y] {
            if(!y.requires_grad || !y.grad || !written.count(y.grad))return;
            auto dsum=graph.temporary<float>(55,size_t(bh)*t);
            graph.emit(device.kernel("attention","flash_bwd_prep",64),
                       {divup(uint32_t(q.rows*h*16),64u)},
                       y.data,y.grad,dsum,uint32_t(q.rows),uint32_t(t),uint32_t(h),uint32_t(d));
            if(q.requires_grad) {
                auto dq=destination(q);
                if(fast_xmx) {
                    std::string qname=std::string("flash_attn_bwd_dq")+suffix;
                    graph.emit(device.kernel("attention",qname,wg_threads),{divup(uint32_t(t),tile_rows),uint32_t(bh)},
                               q.data,k.data,v.data,y.grad,mask_arg,doc_arg,tile_map,lse,dsum,dq,
                               uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),n32,scale,is_causal,has_mask,has_docs);
                } else {
                    graph.emit(device.kernel("attention","flash_attn_bwd_dq_general",16),
                               {uint32_t(t),uint32_t(bh)},
                               q.data,k.data,v.data,y.grad,mask_arg,lse,dsum,dq,
                               uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),scale,is_causal,has_mask);
                }
                receive(q,dq);
            }
            if(k.requires_grad || v.requires_grad) {
                auto dk=k.requires_grad?destination(k):y.grad;
                auto dv=v.requires_grad?destination(v):y.grad;
                uint32_t wk=k.requires_grad?1u:0u, wv=v.requires_grad?1u:0u;
                if(fast_xmx) {
                    std::string kvname=std::string("flash_attn_bwd_dkv")+suffix;
                    size_t kv_elems=size_t(k.size());
                    bool par_gqa=(rep>1 && size_t(rep)*kv_elems<=(16ULL<<20));
                    if(par_gqa) {
                        float* dk_part=wk?graph.temporary<float>(56,size_t(rep)*kv_elems):dsum;
                        float* dv_part=wv?graph.temporary<float>(57,size_t(rep)*kv_elems):dsum;
                        graph.emit(device.kernel("attention",kvname,wg_threads),
                                   {divup(uint32_t(t),tile_rows),uint32_t(bh)},
                                   q.data,k.data,v.data,y.grad,mask_arg,doc_arg,tile_map,lse,dsum,dk_part,dv_part,
                                   uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),n32,scale,is_causal,has_mask,has_docs,
                                   wk,wv,1u,uint32_t(kv_elems));
                        auto reduce_gqa=[&](const float* src,BF16* dst) {
                            if(kv_elems%4==0 && uintptr_t(dst)%8==0)
                                ops.dispatch("dense_planes",128,{divup(uint32_t(kv_elems),512u)},
                                             src,dst,int(kv_elems/4),rep);
                            else
                                ops.dispatch("finish_planes",256,{divup(uint32_t(kv_elems),256u)},
                                             src,dst,int(kv_elems),1,1,rep);
                        };
                        if(wk)reduce_gqa(dk_part,dk);
                        if(wv)reduce_gqa(dv_part,dv);
                    } else {
                        graph.emit(device.kernel("attention",kvname,wg_threads),
                                   {divup(uint32_t(t),tile_rows),uint32_t(batch*kv)},
                                   q.data,k.data,v.data,y.grad,mask_arg,doc_arg,tile_map,lse,dsum,dk,dv,
                                   uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),n32,scale,is_causal,has_mask,has_docs,
                                   wk,wv,0u,uint32_t(kv_elems));
                    }
                } else {
                    graph.emit(device.kernel("attention","flash_attn_bwd_dkv_general",16),
                               {uint32_t(t),uint32_t(batch*kv)},
                               q.data,k.data,v.data,y.grad,mask_arg,lse,dsum,dk,dv,
                               uint32_t(t),uint32_t(d),uint32_t(h),uint32_t(kv),scale,is_causal,has_mask,wk,wv);
                }
                if(k.requires_grad)receive(k,dk);
                if(v.requires_grad)receive(v,dv);
            }
        });
    }
    return y;
}

Tensor& Tape::attention(Tensor& q,Tensor& k,Tensor& v,const uint8_t* mask,int t,int d) {
    check(q);check(k);check(v);
    if(t<1 || d<1 || q.cols%d || q.rows%t || k.rows!=q.rows ||
       v.rows!=q.rows || v.cols!=k.cols || k.cols%d || q.cols%k.cols)
        throw std::invalid_argument("Invalid grouped attention geometry");
    if(!device.loaded("attention")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("attention",dir?std::string(dir)+"/attention.bin":"build/attention.bin");
    }
    auto it=mask?causal_masks.find(mask):causal_masks.end();
    bool causal=it!=causal_masks.end() && it->second==std::make_pair(t,q.rows);
    int h=q.cols/d,kv=k.cols/d,rep=h/kv,bh=q.rows/t*h,n=q.size();
    // Automatically route maskless attention, 4k+ long sequences, non-power-of-two lengths,
    // or unaligned head widths through O(T)-memory BF16 XMX FlashAttention.
    if(!mask || t<256 || t>2048 || (t&(t-1)) || d<32 || d>8192 || d%32 ||
       n%1024 || (n/rep)%1024 || int64_t(q.rows)*t*h>INT32_MAX/2) {
        return flash_attention(q,k,v,t,d,!mask?true:causal,mask);
    }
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
    auto a=saved_array<float>(n),b=saved_array<float>(n),c=saved_array<float>(n);
    auto p=saved_array<float>(size_t(bh)*t*t);
    auto out=graph.temporary<float>(26,n);
    expand(q.data,a,1,scale);expand(k.data,b,rep,scale);expand(v.data,c,rep,1.f);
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
        if(!written.count(a.grad)){ensure_grad(a);graph.clear(a.grad,size_t(a.size())*2);}
        if(!written.count(b.grad)){ensure_grad(b);graph.clear(b.grad,size_t(b.size())*2);}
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
    auto table=owned_array<BF16>(size_t(seq)*r);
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
Tensor& Tape::rotary(Tensor& x,const int32_t* pos_ids,int width,int r,float base) {
    check(x);
    if(!pos_ids || width<=0 || x.cols%width || r<2 || r>width || r%2 || !(base>=1.f) || !std::isfinite(base))
        throw std::invalid_argument("Invalid dynamic position-ID rotary geometry");
    if(!device.loaded("attention")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("attention",dir?std::string(dir)+"/attention.bin":"build/attention.bin");
    }
    auto& y=output(x.rows,x.cols,x.requires_grad);
    Grid grid{divup(uint32_t(x.size()),256u)};
    auto kernel=device.kernel("attention","rotary_pos_ids",256);
    graph.emit(kernel,grid,x.data,pos_ids,y.data,uint32_t(x.size()),uint32_t(x.cols),uint32_t(width),uint32_t(r),base,0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!y.requires_grad || !written.count(y.grad))return;
            auto dx=destination(x);
            graph.emit(kernel,grid,y.grad,pos_ids,dx,uint32_t(x.size()),uint32_t(x.cols),uint32_t(width),uint32_t(r),base,1u);
            receive(x,dx);
        });
    }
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
    if(!device.loaded("attention")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("attention",dir?std::string(dir)+"/attention.bin":"build/attention.bin");
    }
    int w=ik.cols;
    if(t<1 || d<1 || w<1 || q.rows%t || q.cols%d || k.cols%d || q.cols%k.cols ||
       iq.cols%w || k.rows!=q.rows || iq.rows!=q.rows || iq.rows%ik.rows)
        throw std::invalid_argument("Invalid attention index geometry");
    int h=q.cols/d,kv=k.cols/d,ih=iq.cols/w,f=iq.rows/ik.rows;
    if(f<1 || t<f || t%f || budget<f || budget%f || budget>t)
        throw std::invalid_argument("Invalid compression, budget or sequence ratio");
    int g=t/f,batch=q.rows/t,rows=q.rows,groups=rows*g,valid=batch*(t-f+1);
    float scale=float(1./std::sqrt(double(w))),normal=float(1./std::sqrt(double(d)));
    auto dispatch=[this](const char *name,int threads,Grid grid,const auto&... a) {
        graph.emit(device.kernel("attention",name,threads),grid,a...);
    };

    bool fast_legacy=(t>=256 && t<=2048 && !(t&(t-1)) && d>=32 && d%32==0 && w%32==0 &&
                      (f==2 || f==4 || f==8) && g<=512 && ih<=8192/t &&
                      int64_t(h)*q.rows*t<=INT32_MAX/2 && int64_t(ih)*q.rows*g<=INT32_MAX/2);
    if(!fast_legacy) {
        auto mask=saved_array<uint8_t>(size_t(rows)*t);
        auto target=saved_array<float>(groups),logp=saved_array<float>(groups);
        auto dots=saved_array<float>(size_t(groups)*ih);
        // XMX DPAS 128-thread online-softmax teacher pooling for D <= 128, scalar fallback for D > 128.
        if(d<=128) {
            const char* tname=(d<=64)?"index_teacher_xmx64":"index_teacher_xmx128";
            bool split_h=(h>1 && size_t(h)*size_t(groups)<=(64ULL<<20));
            if(split_h) {
                float* t_planes=graph.temporary<float>(74,size_t(h)*size_t(groups));
                dispatch(tname,128,{divup(uint32_t(t),64u),uint32_t(batch*h)},
                         q.data,k.data,t_planes,uint32_t(t),uint32_t(h),uint32_t(kv),uint32_t(d),uint32_t(f),
                         normal,1u,uint32_t(groups));
                dispatch("reduce_f32_planes",256,{divup(uint32_t(groups),256u)},
                         t_planes,target,uint32_t(groups),uint32_t(h));
            } else {
                dispatch(tname,128,{divup(uint32_t(t),64u),uint32_t(batch)},
                         q.data,k.data,target,uint32_t(t),uint32_t(h),uint32_t(kv),uint32_t(d),uint32_t(f),
                         normal,0u,uint32_t(groups));
            }
        } else {
            dispatch("index_teacher_general",64,{uint32_t(rows)},
                     q.data,k.data,target,uint32_t(t),uint32_t(h),uint32_t(kv),uint32_t(d),uint32_t(f),normal);
        }
        uint32_t m_dots=uint32_t(t*ih);
        dispatch("index_dots_xmx",128,{divup(uint32_t(g),32u),divup(m_dots,32u),uint32_t(batch)},
                 iq.data,ik.data,dots,m_dots,uint32_t(w),uint32_t(g));
        dispatch("index_choose_general",256,{uint32_t(rows)},
                 dots,mask,uint32_t(t),uint32_t(ih),uint32_t(f),uint32_t(budget/f));
        dispatch("index_logprob_general",64,{uint32_t(rows)},
                 dots,logp,uint32_t(t),uint32_t(ih),uint32_t(f),scale);
        auto loss_rows=graph.temporary<float>(30,valid);
        auto divergence=owned_array<float>(1);
        dispatch("index_loss_general",64,{uint32_t(rows)},target,logp,loss_rows,uint32_t(t),uint32_t(f));
        ops.dispatch("mean_loss",1024,{1},loss_rows,divergence,valid,valid);
        auxiliary.push_back(divergence);
        if(!options.eval_only) {
            vjp.emplace_back([=,&iq,&ik] {
                float coeff=(auxiliary_weight*(1.f/float(auxiliary.size())))*(1.f/float(valid));
                dispatch("index_grad_general",64,{uint32_t(rows)},
                         target,logp,dots,uint32_t(t),uint32_t(ih),uint32_t(f),scale,coeff);
                size_t total_dots=size_t(groups)*ih;
                bool use_xmx_bwd=(total_dots>=4096 && int64_t(batch)*t*ih*g<=INT32_MAX);
                BF16* d_dots_bf=nullptr;
                if(use_xmx_bwd && (ik.requires_grad || iq.requires_grad)) {
                    d_dots_bf=graph.temporary<BF16>(73,total_dots);
                    dispatch("f32_to_bf_n",256,{divup(uint32_t(total_dots),256u)},
                             dots,d_dots_bf,uint32_t(total_dots));
                }
                if(ik.requires_grad) {
                    auto dst=destination(ik);
                    if(use_xmx_bwd)
                        ops.mm(Op::TN,g,t*ih,w,d_dots_bf,iq.data,dst,batch);
                    else
                        dispatch("index_bwd_ik_general",256,{divup(uint32_t(ik.size()),256u)},
                                 iq.data,dots,dst,uint32_t(batch),uint32_t(t),uint32_t(g),uint32_t(ih),uint32_t(w));
                    receive(ik,dst);
                }
                if(iq.requires_grad) {
                    auto dst=destination(iq);
                    if(use_xmx_bwd)
                        ops.mm(Op::NN,t*ih,g,w,d_dots_bf,ik.data,dst,batch);
                    else
                        dispatch("index_bwd_iq_general",256,{divup(uint32_t(iq.size()),256u)},
                                 dots,ik.data,dst,uint32_t(iq.size()),uint32_t(t),uint32_t(g),uint32_t(ih),uint32_t(w));
                    receive(iq,dst);
                }
            });
        }
        causal_masks.emplace(mask,std::make_pair(t,q.rows));
        return {mask,divergence};
    }
    auto products=[&](const Tensor& a,const Tensor& b,float* out,int cols,int heads,
                      int keys,int width,float factor) {
        Grid grid{uint32_t(cols/16),uint32_t(t/8),uint32_t(batch*heads)};
        dispatch("head_products",16,grid,a.data,b.data,out,t,cols,heads,keys,width,factor);
    };
    auto mask=saved_array<uint8_t>(rows*t);
    auto target=saved_array<float>(groups),logp=saved_array<float>(groups);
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
    auto dots=saved_array<float>(size_t(groups)*ih);
    auto a=saved_array<float>(iq.size()),b=saved_array<float>(ik.size());
    dispatch("index_widen",128,{uint32_t(iq.size()/128)},iq.data,a);
    dispatch("index_widen",128,{uint32_t(ik.size()/128)},ik.data,b);
    ops.ordered(Op::NT,t*ih,w,g,a,b,dots,batch);
    dispatch("index_logits",128,{uint32_t(groups/128)},dots,logp,t,ih,f,scale);
    dispatch("index_log_prob",32,{uint32_t(rows)},logp,g);
    auto loss_rows=graph.temporary<float>(30,valid);
    auto divergence=owned_array<float>(1);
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
