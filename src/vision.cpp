#include <axel/tape.hpp>
#include <climits>

namespace axel {
namespace {
struct Spatial {
    int height,width,rows;
    Spatial(const Tensor& x,int h,int w,int k,int stride,int pad) {
        if(h<1 || w<1 || k<1 || stride<1 || pad<0 || pad>=k ||
           int64_t(h)*w>x.rows || x.rows%(h*w) ||
           int64_t(h)+2LL*pad<k || int64_t(w)+2LL*pad<k ||
           std::max({k,h,w,stride})>65535)
            throw std::invalid_argument("Invalid image layout");
        height=(h+2*pad-k)/stride+1;
        width=(w+2*pad-k)/stride+1;
        auto size=int64_t(x.rows/(h*w))*height*width;
        if(size>INT_MAX)throw std::invalid_argument("Image grid too large");
        rows=int(size);
    }
};
}
Tensor& Tape::conv2d(Tensor& x,Tensor& filters,int h,int w,int k,int stride,int pad) {
    check(x);check(filters);
    Spatial shape(x,h,w,k,stride,pad);
    int c=x.cols,cols=filters.cols,oh=shape.height,ow=shape.width;
    if(int64_t(k)*k*c!=cols || cols>INT_MAX-31)
        throw std::invalid_argument("Incompatible convolution filter");
    if(k==1 && stride==1)return linear(x,filters);
    int pitch=(cols+31)/32*32;
    auto& patches=output(shape.rows,pitch,x.requires_grad);
    bool vec=c%8==0;
    auto pow2=[](int v){return (v&(v-1))==0;};
    bool direct=(k==1 || k==3) && c>=32 && pow2(c) && pow2(oh) && pow2(ow);
    bool narrow=!vec && pitch>=64 && pitch<=512;
    const char* layout=direct?"aligned_patches":vec?"patches8":narrow?"patch_rows":"patches";
    bool spread=direct && k==3 && stride==1 && pad==1;
    if(spread)graph.emit(device.kernel("vision","spread3",128),{divup(x.size(),1024)},
                         x.data,patches.data,x.size(),h,w,c);
    else graph.emit(device.kernel("vision",layout,128),
               {narrow?divup(shape.rows,4):divup(patches.size(),vec?1024:128)},x.data,patches.data,
               patches.size(),h,w,oh,ow,c,k,stride,pad,pitch);
    vjp.emplace_back([=,&x,&patches] {
        if(!x.requires_grad || !written.count(patches.grad))return;
        auto dx=destination(x);
        if(spread)graph.emit(device.kernel("vision","gather3",128),{divup(x.size(),1024)},
                             patches.grad,dx,x.size(),h,w,c);
        else graph.emit(device.kernel("vision",vec?"collect_patches8":"collect_patches",128),
                   {divup(x.size(),vec?1024:128)},
                   patches.grad,dx,x.size(),h,w,oh,ow,c,k,stride,pad,pitch);
        receive(x,dx);
    });
    if(pitch==cols)return linear(patches,filters);
    auto& aligned=output(filters.rows,pitch,filters.requires_grad);
    auto resize=device.kernel("vision","pad_rows",128);
    graph.emit(resize,{divup(aligned.size(),128)},filters.data,aligned.data,aligned.size(),cols,pitch);
    vjp.emplace_back([=,&filters,&aligned] {
        if(!filters.requires_grad || !written.count(aligned.grad))return;
        auto dw=destination(filters);
        graph.emit(resize,{divup(filters.size(),128)},aligned.grad,dw,filters.size(),pitch,cols);
        receive(filters,dw);
    });
    return linear(patches,aligned);
}
Tensor& Tape::max_pool2d(Tensor& x,int h,int w,int k,int stride,int pad) {
    check(x);
    Spatial shape(x,h,w,k,stride,pad);
    int c=x.cols,oh=shape.height,ow=shape.width;
    auto& y=output(shape.rows,c,x.requires_grad);
    auto index=device.array<uint32_t>(y.size());
    graph.emit(device.kernel("vision","pool_max",128),{divup(y.size(),128)},x.data,y.data,
               index,y.size(),h,w,oh,ow,c,k,stride,pad);
    vjp.emplace_back([=,&x,&y] {
        if(!x.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x);
        bool vec=c%8==0;
        graph.emit(device.kernel("vision",vec?"pool_collect8":"pool_collect",128),
                   {divup(x.size(),vec?1024:128)},y.grad,
                   index,dx,x.size(),h,w,oh,ow,c,k,stride,pad);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::global_average(Tensor& x,int area) {
    check(x);
    if(area<1 || x.rows%area)throw std::invalid_argument("Invalid average pool area");
    if(area==1)return x;
    int c=x.cols;
    auto& y=output(x.rows/area,c,x.requires_grad);
    graph.emit(device.kernel("vision","pool_mean",128),{divup(y.size(),128)},
               x.data,y.data,y.size(),c,area);
    vjp.emplace_back([=,&x,&y] {
        if(!x.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x);
        graph.emit(device.kernel("vision","pool_mean_grad",128),{divup(x.size(),128)},
                   y.grad,dx,x.size(),c,area);
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::relu(Tensor& x) {
    check(x);
    auto& y=output(x.rows,x.cols,x.requires_grad);
    Grid grid{divup(x.size(),256)};
    graph.emit(device.kernel("vision","relu_forward",256),grid,x.data,y.data,x.size());
    vjp.emplace_back([=,&x,&y] {
        if(!x.requires_grad || !written.count(y.grad))return;
        auto dx=destination(x);
        graph.emit(device.kernel("vision","relu_backward",256),grid,y.data,y.grad,dx,x.size());
        receive(x,dx);
    });
    return y;
}
Tensor& Tape::bias(Tensor& x,Parameter& b) {
    check(x);check_scale(b,x.cols);
    auto& y=output(x.rows,x.cols,true);
    graph.emit(device.kernel("vision","add_bias",128),{divup(x.size(),128)},x.data,b.master,y.data,x.size(),x.cols);
    vjp.emplace_back([this,&x,&b,&y] {
        if(!written.count(y.grad))return;
        uint32_t add=!written.insert(b.grad).second;
        graph.emit(device.kernel("vision","bias_grad",128),{divup(x.cols,128)},y.grad,b.grad,x.rows,x.cols,add);
        if(x.requires_grad){
            if(written.insert(x.grad).second)graph.move(x.grad,y.grad,size_t(x.size())*2);
            else accumulate(x.grad,y.grad,x.size());
        }
    });
    return y;
}
Tensor& Tape::batch_norm(Tensor& x,Parameter& gamma,Parameter& beta,float eps,
                         float* running_mean,float* running_var,float momentum,BatchNormPost post) {
    check(x);check_scale(gamma,x.cols);check_scale(beta,x.cols);
    if(x.rows<2 || &gamma==&beta || !(eps>0.f) || !std::isfinite(eps) ||
       !(momentum>=0.f && momentum<=1.f) || bool(running_mean)!=bool(running_var) ||
       (running_mean && running_mean==running_var))
        throw std::invalid_argument("Invalid batch normalization");
    const int rows=x.rows,c=x.cols,n=x.size();
    auto skip=post.residual;
    if(skip) {
        check(*skip);
        if(skip->rows!=rows || skip->cols!=c)throw std::invalid_argument("Incompatible batch norm residual");
    }
    uint32_t relu=post.relu;
    auto& y=output(rows,c,true);
    auto mean=device.array<float>(c),inv=device.array<float>(c);
    uint32_t chunks=divup(rows,256);
    auto parts=graph.temporary<float>(51,2ull*chunks*c);
    bool packed=rows%8==0 && (c&(c-1))==0;
    bool stripes=(rows%256==0 || rows==128) && c%32==0;
    Grid plane{divup(c,stripes?32:16),chunks},channels{divup(c,128)};
    Grid elements{divup(n,packed?2048:256)};
    auto reduce=device.kernel("vision","bn_parts",256);
    if(stripes)graph.emit(device.kernel("vision","bn_stat",512),plane,x.data,parts,c,rows);
    else graph.emit(reduce,plane,x.data,x.data,parts,mean,inv,rows,c,0u,x.data,x.data,0u,0u);
    bool short_plane=chunks<=2 && rows%4==0 && (c&(c-1))==0;
    Grid quarter{divup(n,512)};
    auto rm=running_mean?running_mean:mean,rv=running_var?running_var:inv;
    uint32_t track=running_mean!=nullptr;
    if(short_plane) {
        graph.emit(device.kernel("vision","bn_emit",128),quarter,x.data,parts,mean,inv,rows,c,chunks,
                   eps,rm,rv,momentum,track,gamma.master,beta.master,y.data,
                   skip?skip->data:x.data,uint32_t(skip!=nullptr),relu);
    } else {
        graph.emit(device.kernel("vision","bn_finish",128),channels,x.data,parts,mean,inv,rows,c,chunks,
                   eps,rm,rv,momentum,track);
        graph.emit(device.kernel("vision",packed?"bn_apply_rows":"bn_apply",256),elements,x.data,gamma.master,beta.master,mean,inv,y.data,n,c,
                   skip?skip->data:x.data,uint32_t(skip!=nullptr),relu);
    }
    vjp.emplace_back([=,&x,&y,&gamma,&beta] {
        if(!written.count(y.grad))return;
        auto sums=graph.temporary<float>(52,2ull*c);
        bool save=skip && skip->requires_grad;
        auto term=save?destination(*skip):y.grad;
        if(stripes)graph.emit(device.kernel("vision","bn_diff",512),plane,x.data,y.grad,parts,
                              mean,inv,c,y.data,term,relu,uint32_t(save),rows);
        else graph.emit(reduce,plane,x.data,y.grad,parts,mean,inv,rows,c,1u,y.data,term,relu,uint32_t(save));
        if(save)receive(*skip,term);
        uint32_t ag=!written.insert(gamma.grad).second,ab=!written.insert(beta.grad).second;
        if(short_plane && x.requires_grad) {
            auto dx=destination(x);
            graph.emit(device.kernel("vision","bn_emit_grad",128),quarter,parts,gamma.grad,beta.grad,
                       rows,c,chunks,ag,ab,x.data,term,gamma.master,mean,inv,dx,y.data,save?0u:relu);
            receive(x,dx);
            return;
        }
        graph.emit(device.kernel("vision","bn_sums",128),channels,parts,sums,
                   gamma.grad,beta.grad,rows,c,chunks,ag,ab);
        if(!x.requires_grad)return;
        auto dx=destination(x);
        graph.emit(device.kernel("vision",packed?"bn_dx_rows":"bn_dx",256),elements,x.data,term,gamma.master,
                   mean,inv,sums,dx,n,c,y.data,save?0u:relu);
        receive(x,dx);
    });
    return y;
}
} // namespace axel
