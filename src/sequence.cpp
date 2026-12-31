#include <axel/tape.hpp>
#include <axel/delta.hpp>
#include <cstdlib>

namespace axel {
void Tape::sum_columns(const float* terms,float* out,int rows,int h,bool add) {
    uint32_t lanes=h<=32?32:h<=64?16:8;
    uint32_t blocks=divup(rows,lanes)>=256 && h<=1024?
        std::min(divup(rows,16*lanes),128u):1u;
    uint32_t stride=4*lanes*blocks;
    float* part=graph.temporary<float>(4,size_t(stride)*h);
    ops.dispatch("column_terms",128,{divup(h,128),stride},terms,part,rows,h,stride);
    float* buffer=blocks>1?graph.temporary<float>(5,size_t(blocks)*h):out;
    ops.dispatch("rms_columns",128,{divup(h,128),blocks},part,buffer,h,blocks>1?0u:uint32_t(add),lanes,blocks);
    if(blocks>1)ops.dispatch("rms_blocks",128,{divup(h,128)},buffer,out,h,uint32_t(add),lanes,blocks);
}
Tensor& Tape::gated_rms(Tensor& x,Tensor& gate,Parameter& scale,float eps) {
    check(x);check(gate);
    int h=scale.size();
    if(h<1 || x.cols%h || gate.cols!=x.cols ||
       x.rows!=gate.rows || !(eps>0.f))throw std::invalid_argument("Invalid gated RMS normalization");
    check_scale(scale,h);
    int rows=x.size()/h;
    auto& y=output(x.rows,x.cols,!options.eval_only);
    auto inv=saved_array<float>(rows);
    Grid grid{divup(rows,4)};
    ops.dispatch("gated_norm",128,grid,x.data,gate.data,scale.master,y.data,inv,rows,h,eps);
    if(!options.eval_only) {
        vjp.emplace_back([this,&x,&gate,&scale,&y,inv,rows,h,grid]{
            if(!written.count(y.grad))return;
            auto dx=destination(x),dz=destination(gate);
            auto dw=graph.temporary<float>(3,x.size());
            ops.dispatch("gated_norm_grad",128,grid,x.data,gate.data,scale.master,inv,
                         y.grad,dx,dz,dw,rows,h);
            receive(x,dx);receive(gate,dz);
            sum_columns(dw,static_cast<float*>(scale.grad),rows,h,!written.insert(scale.grad).second);
        });
    }
    return y;
}

Tensor& Tape::causal_conv(Tensor& x,Parameter& kernels,int sequence,const int32_t* doc_ids) {
    check(x);
    int channels=x.cols,taps=kernels.size()/channels,n=x.size();
    if(sequence<=0 || x.rows%sequence || taps<1 || taps>32)
        throw std::invalid_argument("Invalid sequence or filter length");
    check_scale(kernels,taps*channels);
    auto& y=output(x.rows,x.cols,!options.eval_only);
    auto pre=saved_array<BF16>(n);
    Grid grid{divup(n,256)};
    bool tiled=!doc_ids && taps==4 && sequence%8==0;
    Grid conv{divup(channels,256),uint32_t(x.rows/4)};
    Grid back{divup(channels,512),uint32_t(x.rows/4)};
    if(tiled)ops.dispatch("causal_four",256,conv,x.data,kernels.master,pre,y.data,sequence,channels);
    else if(doc_ids)ops.dispatch("causal_forward_docs",256,grid,x.data,kernels.master,doc_ids,pre,y.data,n,sequence,channels,taps);
    else ops.dispatch("causal_forward",256,grid,x.data,kernels.master,pre,y.data,n,sequence,channels,taps);
    if(!options.eval_only) {
        vjp.emplace_back([this,&x,&kernels,&y,pre,n,sequence,channels,taps,grid,tiled,back,doc_ids]{
            if(!written.count(y.grad))return;
            auto dy=graph.temporary<BF16>(3,n);
            if(tiled && x.requires_grad) {
                auto dx=destination(x);
                ops.dispatch("causal_four_back",512,back,pre,y.grad,dy,kernels.master,dx,sequence,channels);
                receive(x,dx);
            } else {
                if(n%8==0)ops.dispatch("silu_grad8",128,{divup(n,1024)},pre,y.grad,dy,n);
                else ops.dispatch("silu_scaled_grad",256,grid,pre,y.grad,dy,n,1.f);
                if(x.requires_grad) {
                    auto dx=destination(x);
                    if(doc_ids)ops.dispatch("causal_grad_x_docs",256,grid,dy,kernels.master,doc_ids,dx,n,sequence,channels,taps);
                    else ops.dispatch("causal_grad_x",256,grid,dy,kernels.master,dx,n,sequence,channels,taps);
                    receive(x,dx);
                }
            }
            uint32_t add=!written.insert(kernels.grad).second;
            if(!doc_ids && taps==4)ops.dispatch("causal_filter4",256,{divup(channels,256)},x.data,dy,kernels.grad,x.rows,sequence,channels,add);
            else if(doc_ids)ops.dispatch("causal_grad_filter_docs",128,{divup(channels,128),uint32_t(taps)},
                         x.data,dy,doc_ids,kernels.grad,x.rows,sequence,channels,taps,add);
            else ops.dispatch("causal_grad_filter",128,{divup(channels,128),uint32_t(taps)},
                         x.data,dy,kernels.grad,x.rows,sequence,channels,taps,add);
        });
    }
    return y;
}
Tensor& Tape::delta_rule(Tensor& qkv,Tensor& a,Tensor& b,Parameter& log_rate,Parameter& bias,
                         int sequence,int head_width,const int32_t* doc_ids) {
    check(qkv);check(a);check(b);
    int rows=qkv.rows,hv=a.cols;
    check_scale(log_rate,hv);check_scale(bias,hv);
    if(sequence<=0 || rows<=0 || rows%sequence || a.rows!=rows || b.rows!=rows || b.cols!=hv ||
       head_width<1 || head_width>256 || qkv.cols%head_width || qkv.cols/head_width<=hv ||
       (qkv.cols/head_width-hv)%2)
        throw std::invalid_argument("Invalid gated delta-rule inputs");
    int heads=(qkv.cols/head_width-hv)/2;
    if(heads<=0 || hv%heads || hv>512)
        throw std::invalid_argument("Invalid gated delta-rule head ratio");
    if(!device.loaded("delta")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("delta",dir?std::string(dir)+"/delta.bin":"build/delta.bin");
    }

    // Fast exact 64-chunk Xe2 nGEN path when directly aligned & single-document per row-sequence.
    if(!doc_ids && sequence%64==0 && (head_width==64 || head_width==128) && a.size()%64==0 && int64_t(rows)*hv<=(1<<20)) {
        DeltaLayout dim{rows,sequence,heads,hv,head_width};
        dim.validate();
        auto block=std::make_shared<DeltaBlock>(device,dim,ckpt_mode_==CheckpointMode::None?qkv.data:nullptr);
        auto gate=graph.temporary<float>(7,a.size());
        auto beta=saved_array<BF16>(a.size());
        auto& y=output(rows,hv*head_width,!options.eval_only);
        Grid grid{uint32_t(a.size()/64)};
        graph.emit(device.kernel("delta","delta_gates",64),grid,a.data,b.data,log_rate.master,
                   bias.master,gate,beta,hv);
        block->forward(graph,qkv.data,beta,gate,y.data);
        if(!options.eval_only) {
            vjp.emplace_back([this,block,grid,hv,rows,&qkv,&a,&b,&log_rate,&bias,beta,&y]{
                if(!written.count(y.grad))return;
                auto dqkv=destination(qkv),ga=destination(a),gb=destination(b);
                auto dg=graph.temporary<float>(7,a.size());
                auto db=graph.temporary<BF16>(8,b.size());
                auto terms=graph.temporary<float>(9,2ull*a.size());
                block->backward(graph,beta,y.grad,dqkv,db,dg);
                graph.emit(device.kernel("delta","delta_gate_grad",64),grid,a.data,beta,log_rate.master,
                           bias.master,dg,db,ga,gb,terms,hv);
                uint32_t ar=!written.insert(log_rate.grad).second,ab=!written.insert(bias.grad).second;
                graph.emit(device.kernel("delta","delta_gate_reduce",128),{uint32_t(hv)},terms,log_rate.master,
                           log_rate.grad,bias.grad,rows,hv,ar,ab);
                receive(qkv,dqkv);receive(a,ga);receive(b,gb);
            });
        }
        return y;
    }

    int batches=rows/sequence;
    int seq_pad=((sequence+63)/64)*64;
    int rows_pad=batches*seq_pad;
    int d_pad=head_width<=64?64:128;
    // Universal 2D (sequence + head_width) causal padding + sqrt(d_pad / d) rescaling into
    // the 64-chunk Xe2 nGEN DeltaBlock for ANY sequence >= 1 and ANY 1 <= head_width <= 128!
    if(!doc_ids && head_width<=128 && int64_t(rows_pad)*hv<=(1<<20)) {
        DeltaLayout dim{rows_pad,seq_pad,heads,hv,d_pad};
        dim.validate();
        int total_heads=2*heads+hv;
        float out_scale=float(std::sqrt(double(d_pad)/double(head_width)));
        auto qkv_pad=saved_array<BF16>(size_t(rows_pad)*total_heads*d_pad);
        auto beta_unpad=saved_array<BF16>(a.size());
        auto beta_pad=saved_array<BF16>(size_t(rows_pad)*hv);
        auto gate_unpad=graph.temporary<float>(7,a.size());
        auto gate_pad=graph.temporary<float>(63,size_t(rows_pad)*hv);
        auto out_pad=graph.temporary<BF16>(64,size_t(rows_pad)*hv*d_pad);
        auto& y=output(rows,hv*head_width,!options.eval_only);

        graph.emit(device.kernel("delta","delta_gates_n",64),{divup(uint32_t(a.size()),64u)},
                   a.data,b.data,log_rate.master,bias.master,gate_unpad,beta_unpad,
                   uint32_t(hv),uint32_t(a.size()));
        uint32_t qkv_pad_total=uint32_t(size_t(rows_pad)*total_heads*d_pad);
        graph.emit(device.kernel("delta","delta_pad_heads_2d",256),
                   {divup(qkv_pad_total,256u)},
                   qkv.data,qkv_pad,qkv_pad_total,
                   uint32_t(sequence),uint32_t(seq_pad),uint32_t(total_heads),
                   uint32_t(head_width),uint32_t(d_pad),1.f);
        graph.emit(device.kernel("delta","delta_pad_bf16",256),
                   {divup(uint32_t(rows_pad*hv),256u)},
                   beta_unpad,beta_pad,uint32_t(rows_pad*hv),
                   uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv));
        graph.emit(device.kernel("delta","delta_pad_f32",256),
                   {divup(uint32_t(rows_pad*hv),256u)},
                   gate_unpad,gate_pad,uint32_t(rows_pad*hv),
                   uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv));

        auto block=std::make_shared<DeltaBlock>(device,dim,nullptr);
        block->forward(graph,qkv_pad,beta_pad,gate_pad,out_pad);
        graph.emit(device.kernel("delta","delta_unpad_heads_2d",256),
                   {divup(uint32_t(y.size()),256u)},
                   out_pad,y.data,uint32_t(y.size()),
                   uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv),
                   uint32_t(head_width),uint32_t(d_pad),out_scale);

        if(!options.eval_only) {
            vjp.emplace_back([=,&qkv,&a,&b,&log_rate,&bias,&y] {
                if(!written.count(y.grad))return;
                uint32_t dy_pad_total=uint32_t(size_t(rows_pad)*hv*d_pad);
                auto dy_pad=graph.temporary<BF16>(64,dy_pad_total);
                auto dqkv_pad=graph.temporary<BF16>(65,qkv_pad_total);
                auto db_pad=graph.temporary<BF16>(66,size_t(rows_pad)*hv);
                auto dg_pad=graph.temporary<float>(63,size_t(rows_pad)*hv);
                graph.emit(device.kernel("delta","delta_pad_heads_2d",256),
                           {divup(dy_pad_total,256u)},
                           y.grad,dy_pad,dy_pad_total,
                           uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv),
                           uint32_t(head_width),uint32_t(d_pad),out_scale);
                block->backward(graph,beta_pad,dy_pad,dqkv_pad,db_pad,dg_pad);

                auto dqkv=destination(qkv),ga=destination(a),gb=destination(b);
                auto dg=graph.temporary<float>(7,a.size());
                auto db=graph.temporary<BF16>(8,b.size());
                auto terms=graph.temporary<float>(9,2ull*a.size());
                graph.emit(device.kernel("delta","delta_unpad_heads_2d",256),
                           {divup(uint32_t(qkv.size()),256u)},
                           dqkv_pad,dqkv,uint32_t(qkv.size()),
                           uint32_t(sequence),uint32_t(seq_pad),uint32_t(total_heads),
                           uint32_t(head_width),uint32_t(d_pad),1.f);
                graph.emit(device.kernel("delta","delta_unpad_bf16",256),
                           {divup(uint32_t(b.size()),256u)},
                           db_pad,db,uint32_t(b.size()),
                           uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv));
                graph.emit(device.kernel("delta","delta_unpad_f32",256),
                           {divup(uint32_t(a.size()),256u)},
                           dg_pad,dg,uint32_t(a.size()),
                           uint32_t(sequence),uint32_t(seq_pad),uint32_t(hv));
                graph.emit(device.kernel("delta","delta_gate_grad_n",64),
                           {divup(uint32_t(a.size()),64u)},
                           a.data,beta_unpad,log_rate.master,bias.master,dg,db,ga,gb,terms,
                           uint32_t(hv),uint32_t(a.size()));
                uint32_t ar=!written.insert(log_rate.grad).second,ab=!written.insert(bias.grad).second;
                graph.emit(device.kernel("delta","delta_gate_reduce",128),{uint32_t(hv)},
                           terms,log_rate.master,log_rate.grad,bias.grad,rows,hv,ar,ab);
                receive(qkv,dqkv);receive(a,ga);receive(b,gb);
            });
        }
        return y;
    }

    // General GPU causal gated delta-rule path (handles doc_ids varlen packing or 128 < d <= 256).
    auto gate=saved_array<float>(a.size());
    auto beta=saved_array<BF16>(a.size());
    auto states=saved_array<float>(size_t(batches)*hv*(sequence+1)*head_width*head_width);
    auto& y=output(rows,hv*head_width,!options.eval_only);
    const int32_t* doc_arg=doc_ids?doc_ids:reinterpret_cast<const int32_t*>(qkv.data);
    uint32_t has_docs=doc_ids!=nullptr?1u:0u;
    graph.emit(device.kernel("delta","delta_gates_n",64),{divup(uint32_t(a.size()),64u)},
               a.data,b.data,log_rate.master,bias.master,gate,beta,
               uint32_t(hv),uint32_t(a.size()));
    bool fast_slm128=(head_width<=128);
    if(fast_slm128) {
        graph.emit(device.kernel("delta","delta_general_fwd128",128),{uint32_t(batches*hv)},
                   qkv.data,beta,gate,doc_arg,y.data,states,
                   uint32_t(batches),uint32_t(sequence),uint32_t(heads),uint32_t(hv),uint32_t(head_width),has_docs);
    } else {
        graph.emit(device.kernel("delta","delta_general_fwd",16),{uint32_t(batches*hv)},
                   qkv.data,beta,gate,y.data,states,
                   uint32_t(batches),uint32_t(sequence),uint32_t(heads),uint32_t(hv),uint32_t(head_width));
    }
    if(!options.eval_only) {
        vjp.emplace_back([=,&qkv,&a,&b,&log_rate,&bias,&y] {
            if(!written.count(y.grad))return;
            auto dqkv=destination(qkv),ga=destination(a),gb=destination(b);
            auto dg=graph.temporary<float>(7,a.size());
            auto db=graph.temporary<BF16>(8,b.size());
            auto terms=graph.temporary<float>(9,2ull*a.size());
            size_t dqk_elems=size_t(rows)*hv*2*head_width;
            auto dqk_vh=graph.temporary<float>(63,dqk_elems);
            auto dv_part=graph.temporary<float>(64,qkv.size());
            if(fast_slm128) {
                graph.emit(device.kernel("delta","delta_general_bwd128",128),{uint32_t(batches*hv)},
                           qkv.data,beta,gate,doc_arg,states,y.grad,dqk_vh,dv_part,db,dg,
                           uint32_t(batches),uint32_t(sequence),uint32_t(heads),uint32_t(hv),uint32_t(head_width),has_docs);
            } else {
                auto dS_buf=graph.temporary<float>(65,size_t(batches)*hv*head_width*head_width);
                graph.emit(device.kernel("delta","delta_general_bwd2",16),{uint32_t(batches*hv)},
                           qkv.data,beta,gate,states,y.grad,dqk_vh,dv_part,db,dg,dS_buf,
                           uint32_t(batches),uint32_t(sequence),uint32_t(heads),uint32_t(hv),uint32_t(head_width));
            }
            graph.emit(device.kernel("delta","delta_pack_general_dqkv",256),
                       {divup(uint32_t(qkv.size()),256u)},
                       dqk_vh,dv_part,dqkv,uint32_t(rows),uint32_t(heads),uint32_t(hv),uint32_t(head_width));
            graph.emit(device.kernel("delta","delta_gate_grad_n",64),{divup(uint32_t(a.size()),64u)},
                       a.data,beta,log_rate.master,bias.master,dg,db,ga,gb,terms,
                       uint32_t(hv),uint32_t(a.size()));
            uint32_t ar=!written.insert(log_rate.grad).second,ab=!written.insert(bias.grad).second;
            graph.emit(device.kernel("delta","delta_gate_reduce",128),{uint32_t(hv)},
                       terms,log_rate.master,log_rate.grad,bias.grad,rows,hv,ar,ab);
            receive(qkv,dqkv);receive(a,ga);receive(b,gb);
        });
    }
    return y;
}
} // namespace axel
