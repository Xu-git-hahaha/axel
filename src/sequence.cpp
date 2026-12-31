#include <axel/tape.hpp>
#include <axel/delta.hpp>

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
    if((h!=32 && h!=64 && h!=128) || x.cols%h || gate.cols!=x.cols ||
        x.rows!=gate.rows || !(eps>0.f))throw std::invalid_argument("Invalid gated RMS normalization");
    check_scale(scale,h);
    int rows=x.size()/h;
    auto& y=output(x.rows,x.cols,true);
    auto inv=device.array<float>(rows);
    Grid grid{divup(rows,4)};
    ops.dispatch("gated_norm",128,grid,x.data,gate.data,scale.master,y.data,inv,rows,h,eps);
    vjp.emplace_back([this,&x,&gate,&scale,&y,inv,rows,h,grid]{
        if(!written.count(y.grad))return;
        auto dx=destination(x),dz=destination(gate);
        auto dw=graph.temporary<float>(3,x.size());
        ops.dispatch("gated_norm_grad",128,grid,x.data,gate.data,scale.master,inv,
                     y.grad,dx,dz,dw,rows,h);
        receive(x,dx);receive(gate,dz);
        sum_columns(dw,static_cast<float*>(scale.grad),rows,h,!written.insert(scale.grad).second);
    });
    return y;
}

Tensor& Tape::causal_conv(Tensor& x,Parameter& kernels,int sequence) {
    check(x);
    int channels=x.cols,taps=kernels.size()/channels,n=x.size();
    if(sequence<=0 || x.rows%sequence || taps<1 || taps>32)
        throw std::invalid_argument("Invalid sequence or filter length");
    check_scale(kernels,taps*channels);
    auto& y=output(x.rows,x.cols,true);
    auto pre=device.array<BF16>(n);
    Grid grid{divup(n,256)};
    bool tiled=taps==4 && sequence%8==0;
    Grid conv{divup(channels,256),uint32_t(x.rows/4)};
    Grid back{divup(channels,512),uint32_t(x.rows/4)};
    if(tiled)ops.dispatch("causal_four",256,conv,x.data,kernels.master,pre,y.data,sequence,channels);
    else ops.dispatch("causal_forward",256,grid,x.data,kernels.master,pre,y.data,n,sequence,channels,taps);
    vjp.emplace_back([this,&x,&kernels,&y,pre,n,sequence,channels,taps,grid,tiled,back]{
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
                ops.dispatch("causal_grad_x",256,grid,dy,kernels.master,dx,n,sequence,channels,taps);
                receive(x,dx);
            }
        }
        uint32_t add=!written.insert(kernels.grad).second;
        if(taps==4)ops.dispatch("causal_filter4",256,{divup(channels,256)},x.data,dy,kernels.grad,x.rows,sequence,channels,add);
        else ops.dispatch("causal_grad_filter",128,{divup(channels,128),uint32_t(taps)},
                     x.data,dy,kernels.grad,x.rows,sequence,channels,taps,add);
    });
    return y;
}
Tensor& Tape::delta_rule(Tensor& qkv,Tensor& a,Tensor& b,Parameter& log_rate,Parameter& bias,
                         int sequence,int head_width) {
    check(qkv);check(a);check(b);
    int rows=qkv.rows,hv=a.cols;
    check_scale(log_rate,hv);check_scale(bias,hv);
    if(a.rows!=rows || b.rows!=rows || b.cols!=hv || head_width<1 ||
       qkv.cols%head_width || qkv.cols/head_width<=hv || (qkv.cols/head_width-hv)%2)
        throw std::invalid_argument("Invalid gated delta-rule inputs");
    int heads=(qkv.cols/head_width-hv)/2;
    DeltaLayout dim{rows,sequence,heads,hv,head_width};
    dim.validate();
    if(!device.loaded("delta"))throw std::invalid_argument("Load the delta module before recording");
    auto block=std::make_shared<DeltaBlock>(device,dim,qkv.data);
    auto gate=graph.temporary<float>(7,a.size());
    auto beta=device.array<BF16>(a.size());
    auto& y=output(rows,hv*head_width,true);
    Grid grid{uint32_t(a.size()/64)};
    graph.emit(device.kernel("delta","delta_gates",64),grid,a.data,b.data,log_rate.master,
               bias.master,gate,beta,hv);
    block->forward(graph,qkv.data,beta,gate,y.data);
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
    return y;
}
} // namespace axel
