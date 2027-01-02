#include <axel/tape.hpp>
#include <climits>
#include <cstdlib>

namespace axel {
namespace {
void ensure_vision(Device& device) {
    if(!device.loaded("vision")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("vision",dir?std::string(dir)+"/vision.bin":"build/vision.bin");
    }
}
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
Tensor& Tape::conv1d(Tensor& x,Tensor& filters,int length,int kernel,int stride,
                     int padding,int dilation,int groups) {
    if(length<1 || kernel<1 || stride<1 || padding<0 || dilation<1 || groups<1 || x.rows%length)
        throw std::invalid_argument("Invalid conv1d geometry");
    return conv2d(x,filters,1,length,1,kernel,1,stride,0,padding,1,dilation,groups);
}
Tensor& Tape::conv2d(Tensor& x,Tensor& filters,int h,int w,int k,int stride,int pad) {
    ensure_vision(device);
    check(x);check(filters);
    Spatial shape(x,h,w,k,stride,pad);
    int c=x.cols,cols=filters.cols,oh=shape.height,ow=shape.width;
    if(int64_t(k)*k*c!=cols || cols>INT_MAX-31)
        throw std::invalid_argument("Incompatible convolution filter");
    if(k==1 && stride==1)return linear(x,filters);
    int pitch=(cols+31)/32*32;
    bool vec=c%8==0;
    auto pow2=[](int v){return (v&(v-1))==0;};
    bool direct=(k==1 || k==3) && c>=32 && pow2(c) && pow2(oh) && pow2(ow);
    bool narrow=!vec && pitch>=64 && pitch<=512;
    const char* layout=direct?"aligned_patches":vec?"patches8":narrow?"patch_rows":"patches";
    bool spread_pow2=direct && k==3 && stride==1 && pad==1;
    bool spread_gen=!spread_pow2 && k==3 && stride==1 && pad==1 && c>=32 && c%32==0 && pitch==cols;
    size_t patch_elems=size_t(shape.rows)*size_t(pitch);
    auto emit_extract=[=](const BF16* src,BF16* dst) {
        if(spread_pow2)
            graph.emit(device.kernel("vision","spread3",128),{divup(x.size(),1024)},
                       src,dst,x.size(),h,w,c);
        else if(spread_gen)
            graph.emit(device.kernel("vision","spread3_general",128),{divup(uint32_t(x.size()),1024u)},
                       src,dst,uint32_t(x.size()),uint32_t(h),uint32_t(w),uint32_t(c));
        else
            graph.emit(device.kernel("vision",layout,128),
                       {narrow?divup(shape.rows,4):divup(uint32_t(patch_elems),vec?1024u:128u)},
                       src,dst,uint32_t(patch_elems),h,w,oh,ow,c,k,stride,pad,pitch);
    };
    auto emit_collect=[=](const BF16* dy_p,BF16* dx_dst) {
        if(spread_pow2)
            graph.emit(device.kernel("vision","gather3",128),{divup(x.size(),1024)},
                       dy_p,dx_dst,x.size(),h,w,c);
        else if(spread_gen)
            graph.emit(device.kernel("vision","gather3_general",128),{divup(uint32_t(x.size()),1024u)},
                       dy_p,dx_dst,uint32_t(x.size()),uint32_t(h),uint32_t(w),uint32_t(c));
        else
            graph.emit(device.kernel("vision",vec?"collect_patches8":"collect_patches",128),
                       {divup(x.size(),vec?1024:128)},
                       dy_p,dx_dst,x.size(),h,w,oh,ow,c,k,stride,pad,pitch);
    };
    // High-resolution zero-persistent-im2col streaming path (> 64 MB patch matrix):
    // reuse shared graph temporary workspace across all layers instead of pinning O(k^2 * N * H * W * C) VRAM.
    if(pitch==cols && ckpt_mode_==CheckpointMode::None && patch_elems*sizeof(BF16)>(64ULL<<20)) {
        bool need_grad=!options.eval_only && (x.requires_grad||filters.requires_grad);
        auto& y=output(shape.rows,filters.rows,need_grad);
        auto patch_tmp=graph.temporary<BF16>(75,patch_elems);
        emit_extract(x.data,patch_tmp);
        ops.mm(Op::NT,shape.rows,pitch,filters.rows,patch_tmp,filters.data,y.data);
        if(need_grad) {
            vjp.emplace_back([=,&x,&filters,&y] {
                if(!written.count(y.grad))return;
                if(filters.requires_grad) {
                    auto remat=graph.temporary<BF16>(75,patch_elems);
                    emit_extract(x.data,remat);
                    gradient(filters,Op::TN,shape.rows,y.grad,remat);
                }
                if(x.requires_grad) {
                    auto dpatches=graph.temporary<BF16>(76,patch_elems);
                    ops.mm(Op::NN,shape.rows,filters.rows,pitch,y.grad,filters.data,dpatches);
                    auto dx=destination(x);
                    emit_collect(dpatches,dx);
                    receive(x,dx);
                }
            });
        }
        return y;
    }
    auto& patches=output(shape.rows,pitch,x.requires_grad);
    emit_extract(x.data,patches.data);
    vjp.emplace_back([=,&x,&patches] {
        if(!x.requires_grad || !written.count(patches.grad))return;
        auto dx=destination(x);
        emit_collect(patches.grad,dx);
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
Tensor& Tape::conv2d(Tensor& x,Tensor& filters,int h,int w,int kh,int kw,
                     int sh,int sw,int ph,int pw,int dh,int dw,int groups) {
    if(groups==1 && dh==1 && dw==1 && kh==kw && sh==sw && ph==pw)
        return conv2d(x,filters,h,w,kh,sh,ph);
    ensure_vision(device);
    check(x);check(filters);
    if(h<1 || w<1 || kh<1 || kw<1 || sh<1 || sw<1 || ph<0 || pw<0 || dh<1 || dw<1 || groups<1 ||
       int64_t(h)*w>x.rows || x.rows%(h*w) || x.cols%groups || filters.rows%groups)
        throw std::invalid_argument("Invalid generalized conv2d geometry");
    int64_t ekh=int64_t(kh-1)*dh+1, ekw=int64_t(kw-1)*dw+1;
    if(int64_t(h)+2LL*ph<ekh || int64_t(w)+2LL*pw<ekw)
        throw std::invalid_argument("Convolution kernel exceeds padded image");
    int oh=int((int64_t(h)+2LL*ph-ekh)/sh+1);
    int ow=int((int64_t(w)+2LL*pw-ekw)/sw+1);
    int batches=x.rows/(h*w);
    if(int64_t(batches)*oh*ow>INT_MAX)throw std::invalid_argument("Image grid too large");
    int rows=batches*oh*ow, c_in=x.cols, c_out=filters.rows;
    int cg=c_in/groups, cout_g=c_out/groups;
    if(int64_t(kh)*kw*cg!=filters.cols)
        throw std::invalid_argument("Incompatible grouped convolution filter shape");
    bool need_grad=!options.eval_only && (x.requires_grad||filters.requires_grad);

    // Direct Depthwise 2D Convolution fast path (zero im2col memory amplification).
    if(groups==c_in && c_out==c_in) {
        auto& y=output(rows,c_out,need_grad);
        graph.emit(device.kernel("vision","dwconv2d_fwd",256),{divup(uint32_t(y.size()),256u)},
                   x.data,filters.data,y.data,uint32_t(y.size()),uint32_t(h),uint32_t(w),
                   uint32_t(oh),uint32_t(ow),uint32_t(c_in),uint32_t(kh),uint32_t(kw),
                   uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
        if(need_grad) {
            vjp.emplace_back([=,&x,&filters,&y] {
                if(!written.count(y.grad))return;
                if(filters.requires_grad) {
                    auto dw_dst=destination(filters);
                    graph.emit(device.kernel("vision","dwconv2d_bwd_w",256),
                               {divup(uint32_t(filters.size()),256u)},
                               x.data,y.grad,dw_dst,uint32_t(filters.size()),uint32_t(batches),
                               uint32_t(h),uint32_t(w),uint32_t(oh),uint32_t(ow),uint32_t(c_in),
                               uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
                    receive(filters,dw_dst);
                    if(filters.size()<(1<<25))optimizer.stage_norm(graph,filters.grad,filters.size());
                }
                if(x.requires_grad) {
                    auto dx_dst=destination(x);
                    graph.emit(device.kernel("vision","dwconv2d_bwd_x",256),
                               {divup(uint32_t(x.size()),256u)},
                               y.grad,filters.data,dx_dst,uint32_t(x.size()),uint32_t(h),uint32_t(w),
                               uint32_t(oh),uint32_t(ow),uint32_t(c_in),uint32_t(kh),uint32_t(kw),
                               uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
                    receive(x,dx_dst);
                }
            });
        }
        return y;
    }

    // Grouped / rectangular / dilated im2col + batched XMX contraction.
    int kg=filters.cols;
    if(int64_t(groups)*rows*kg>INT_MAX)throw std::invalid_argument("Grouped patch matrix too large");
    int patch_total=groups*rows*kg;
    bool stream_patches=(ckpt_mode_==CheckpointMode::None && size_t(patch_total)*sizeof(BF16)>(64ULL<<20));
    BF16* patches=stream_patches?graph.temporary<BF16>(75,patch_total):saved_array<BF16>(patch_total);
    graph.emit(device.kernel("vision","patches_grouped",256),{divup(uint32_t(patch_total),256u)},
               x.data,patches,uint32_t(patch_total),uint32_t(rows),uint32_t(h),uint32_t(w),
               uint32_t(oh),uint32_t(ow),uint32_t(c_in),uint32_t(groups),
               uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
    auto& y=output(rows,c_out,need_grad);
    if(groups==1) {
        ops.mm(Op::NT,rows,kg,c_out,patches,filters.data,y.data,1);
    } else {
        auto grouped_out=graph.temporary<BF16>(59,y.size());
        ops.mm(Op::NT,rows,kg,cout_g,patches,filters.data,grouped_out,groups);
        graph.emit(device.kernel("vision","interleave_groups",256),{divup(uint32_t(y.size()),256u)},
                   grouped_out,y.data,uint32_t(y.size()),uint32_t(rows),uint32_t(cout_g),uint32_t(groups),0u);
    }
    if(need_grad) {
        vjp.emplace_back([=,&x,&filters,&y] {
            if(!written.count(y.grad))return;
            const BF16* dy_grouped=y.grad;
            if(groups>1) {
                auto tmp_dy=graph.temporary<BF16>(59,y.size());
                graph.emit(device.kernel("vision","interleave_groups",256),{divup(uint32_t(y.size()),256u)},
                           y.grad,tmp_dy,uint32_t(y.size()),uint32_t(rows),uint32_t(cout_g),uint32_t(groups),1u);
                dy_grouped=tmp_dy;
            }
            if(filters.requires_grad) {
                BF16* bwd_patches=patches;
                if(stream_patches) {
                    bwd_patches=graph.temporary<BF16>(75,patch_total);
                    graph.emit(device.kernel("vision","patches_grouped",256),{divup(uint32_t(patch_total),256u)},
                               x.data,bwd_patches,uint32_t(patch_total),uint32_t(rows),uint32_t(h),uint32_t(w),
                               uint32_t(oh),uint32_t(ow),uint32_t(c_in),uint32_t(groups),
                               uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
                }
                auto dw=destination(filters);
                ops.mm(Op::TN,cout_g,rows,kg,dy_grouped,bwd_patches,dw,groups);
                receive(filters,dw);
                if(filters.size()<(1<<25))optimizer.stage_norm(graph,filters.grad,filters.size());
            }
            if(x.requires_grad) {
                auto dpatches=graph.temporary<BF16>(54,patch_total);
                ops.mm(Op::NN,rows,cout_g,kg,dy_grouped,filters.data,dpatches,groups);
                auto dx=destination(x);
                graph.emit(device.kernel("vision","collect_patches_grouped",256),
                           {divup(uint32_t(x.size()),256u)},
                           dpatches,dx,uint32_t(x.size()),uint32_t(rows),uint32_t(h),uint32_t(w),
                           uint32_t(oh),uint32_t(ow),uint32_t(c_in),uint32_t(groups),
                           uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,uint32_t(dh),uint32_t(dw));
                receive(x,dx);
            }
        });
    }
    return y;
}
Tensor& Tape::conv_transpose2d(Tensor& x,Tensor& filters,int h,int w,int kh,int kw,
                               int sh,int sw,int ph,int pw,int out_pad_h,int out_pad_w,int groups) {
    ensure_vision(device);
    check(x);check(filters);
    if(h<1 || w<1 || kh<1 || kw<1 || sh<1 || sw<1 || ph<0 || pw<0 ||
       out_pad_h<0 || out_pad_h>=sh || out_pad_w<0 || out_pad_w>=sw || groups<1 ||
       int64_t(h)*w>x.rows || x.rows%(h*w) || x.cols%groups || filters.rows!=x.cols)
        throw std::invalid_argument("Invalid conv_transpose2d geometry");
    int64_t oh64=int64_t(h-1)*sh-2LL*ph+kh+out_pad_h;
    int64_t ow64=int64_t(w-1)*sw-2LL*pw+kw+out_pad_w;
    if(oh64<1 || ow64<1)throw std::invalid_argument("Nonpositive conv_transpose2d output size");
    int oh=int(oh64), ow=int(ow64), batches=x.rows/(h*w);
    if(int64_t(batches)*oh*ow>INT_MAX)throw std::invalid_argument("conv_transpose2d grid too large");
    int rows_in=x.rows, rows_out=batches*oh*ow;
    int tap=kh*kw;
    if(filters.cols%tap)throw std::invalid_argument("Incompatible conv_transpose2d filter columns");
    int cout_g=filters.cols/tap, c_out=cout_g*groups, cin_g=x.cols/groups, kg=filters.cols;
    if(int64_t(groups)*rows_in*kg>INT_MAX)throw std::invalid_argument("conv_transpose2d patch matrix too large");
    int patch_total=groups*rows_in*kg;
    bool need_grad=!options.eval_only && (x.requires_grad||filters.requires_grad);
    auto& y=output(rows_out,c_out,need_grad);

    BF16* x_grouped=x.data;
    if(groups>1) {
        x_grouped=saved_array<BF16>(x.size());
        graph.emit(device.kernel("vision","interleave_groups",256),{divup(uint32_t(x.size()),256u)},
                   x.data,x_grouped,uint32_t(x.size()),uint32_t(rows_in),uint32_t(cin_g),uint32_t(groups),1u);
    }
    auto col_buf=graph.temporary<BF16>(54,patch_total);
    ops.mm(Op::NN,rows_in,cin_g,kg,x_grouped,filters.data,col_buf,groups);
    graph.emit(device.kernel("vision","collect_patches_grouped",256),{divup(uint32_t(y.size()),256u)},
               col_buf,y.data,uint32_t(y.size()),uint32_t(rows_in),uint32_t(oh),uint32_t(ow),
               uint32_t(h),uint32_t(w),uint32_t(c_out),uint32_t(groups),
               uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,1u,1u);
    if(need_grad) {
        vjp.emplace_back([=,&x,&filters,&y] {
            if(!written.count(y.grad))return;
            auto dy_patches=graph.temporary<BF16>(54,patch_total);
            graph.emit(device.kernel("vision","patches_grouped",256),{divup(uint32_t(patch_total),256u)},
                       y.grad,dy_patches,uint32_t(patch_total),uint32_t(rows_in),uint32_t(oh),uint32_t(ow),
                       uint32_t(h),uint32_t(w),uint32_t(c_out),uint32_t(groups),
                       uint32_t(kh),uint32_t(kw),uint32_t(sh),uint32_t(sw),ph,pw,1u,1u);
            if(filters.requires_grad) {
                auto dw=destination(filters);
                ops.mm(Op::TN,cin_g,rows_in,kg,x_grouped,dy_patches,dw,groups);
                receive(filters,dw);
                if(filters.size()<(1<<25))optimizer.stage_norm(graph,filters.grad,filters.size());
            }
            if(x.requires_grad) {
                auto dx=destination(x);
                if(groups==1) {
                    ops.mm(Op::NT,rows_in,kg,cin_g,dy_patches,filters.data,dx,1);
                } else {
                    auto dx_grouped=graph.temporary<BF16>(59,x.size());
                    ops.mm(Op::NT,rows_in,kg,cin_g,dy_patches,filters.data,dx_grouped,groups);
                    graph.emit(device.kernel("vision","interleave_groups",256),{divup(uint32_t(x.size()),256u)},
                               dx_grouped,dx,uint32_t(x.size()),uint32_t(rows_in),uint32_t(cin_g),uint32_t(groups),0u);
                }
                receive(x,dx);
            }
        });
    }
    return y;
}
Tensor& Tape::upsample2d(Tensor& x,int h,int w,int scale_h,int scale_w,bool bilinear,bool align_corners) {
    ensure_vision(device);
    check(x);
    if(h<1 || w<1 || scale_h<1 || scale_w<1 || int64_t(h)*w>x.rows || x.rows%(h*w))
        throw std::invalid_argument("Invalid upsample2d geometry");
    if(scale_h==1 && scale_w==1)return x;
    int batches=x.rows/(h*w);
    int64_t oh64=int64_t(h)*scale_h, ow64=int64_t(w)*scale_w;
    if(oh64>65535 || ow64>65535 || int64_t(batches)*oh64*ow64>INT_MAX/x.cols)
        throw std::invalid_argument("upsample2d output exceeds limits");
    int oh=int(oh64), ow=int(ow64), rows_out=batches*oh*ow, c=x.cols;
    auto& y=output(rows_out,c,x.requires_grad);
    uint32_t bi=bilinear?1u:0u, ac=(bilinear && align_corners)?1u:0u;
    graph.emit(device.kernel("vision","upsample2d_fwd",256),{divup(uint32_t(y.size()),256u)},
               x.data,y.data,uint32_t(y.size()),uint32_t(h),uint32_t(w),uint32_t(oh),uint32_t(ow),
               uint32_t(c),uint32_t(scale_h),uint32_t(scale_w),bi,ac);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!x.requires_grad || !written.count(y.grad))return;
            auto dx=destination(x);
            graph.emit(device.kernel("vision","upsample2d_bwd",256),{divup(uint32_t(x.size()),256u)},
                       y.grad,dx,uint32_t(x.size()),uint32_t(h),uint32_t(w),uint32_t(oh),uint32_t(ow),
                       uint32_t(c),uint32_t(scale_h),uint32_t(scale_w),bi,ac);
            receive(x,dx);
        });
    }
    return y;
}
Tensor& Tape::max_pool2d(Tensor& x,int h,int w,int k,int stride,int pad) {
    ensure_vision(device);
    check(x);
    Spatial shape(x,h,w,k,stride,pad);
    int c=x.cols,oh=shape.height,ow=shape.width;
    auto& y=output(shape.rows,c,x.requires_grad);
    auto index=saved_array<uint32_t>(y.size());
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
    ensure_vision(device);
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
    ensure_vision(device);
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
    ensure_vision(device);
    check(x);check_scale(b,x.cols);
    auto& y=output(x.rows,x.cols,!options.eval_only);
    const float* b_val=b.master?b.master:reinterpret_cast<const float*>(b.weight);
    graph.emit(device.kernel("vision","add_bias",128),{divup(x.size(),128)},x.data,b_val,y.data,x.size(),x.cols);
    vjp.emplace_back([this,&x,&b,&y] {
        if(!written.count(y.grad))return;
        uint32_t add=!written.insert(b.grad).second;
        graph.emit(device.kernel("vision","bias_grad",128),{divup(x.cols,128)},y.grad,b.grad,x.rows,x.cols,add);
        if(x.requires_grad){
            if(written.insert(ensure_grad(x)).second)graph.move(x.grad,y.grad,size_t(x.size())*2);
            else accumulate(x.grad,y.grad,x.size());
        }
    });
    return y;
}
Tensor& Tape::batch_norm(Tensor& x,Parameter& gamma,Parameter& beta,float eps,
                         float* running_mean,float* running_var,float momentum,BatchNormPost post) {
    ensure_vision(device);
    check(x);check_scale(gamma,x.cols);check_scale(beta,x.cols);
    bool frozen_stats=post.use_running_stats || (options.eval_only && running_mean && running_var);
    if((post.use_running_stats && (!running_mean || !running_var)) ||
       (!frozen_stats && x.rows<2) || x.rows<1 || &gamma==&beta || !(eps>0.f) || !std::isfinite(eps) ||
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
    auto& y=output(rows,c,!options.eval_only);
    if(frozen_stats) {
        graph.emit(device.kernel("vision","bn_eval_fwd",256),{divup(uint32_t(n),256u)},
                   x.data,gamma.master,beta.master,running_mean,running_var,eps,y.data,
                   uint32_t(n),uint32_t(c),skip?skip->data:x.data,uint32_t(skip!=nullptr),relu);
        if(!options.eval_only) {
            vjp.emplace_back([=,&x,&y,&gamma,&beta] {
                if(!written.count(y.grad))return;
                uint32_t ag=!written.insert(gamma.grad).second,ab=!written.insert(beta.grad).second;
                graph.emit(device.kernel("vision","bn_eval_bwd_wb",128),{divup(uint32_t(c),128u)},
                           x.data,y.grad,y.data,running_mean,running_var,eps,
                           gamma.grad,beta.grad,uint32_t(rows),uint32_t(c),relu,ag,ab);
                bool save_skip=skip && skip->requires_grad;
                bool save_dx=x.requires_grad;
                if(!save_skip && !save_dx)return;
                BF16* dx_dst=save_dx?destination(x):y.grad;
                BF16* ds_dst=save_skip?destination(*skip):y.grad;
                graph.emit(device.kernel("vision","bn_eval_bwd_dx",256),{divup(uint32_t(n),256u)},
                           y.grad,y.data,gamma.master,running_var,eps,dx_dst,ds_dst,
                           uint32_t(n),uint32_t(c),relu,uint32_t(save_dx),uint32_t(save_skip));
                if(save_dx)receive(x,dx_dst);
                if(save_skip)receive(*skip,ds_dst);
            });
        }
        return y;
    }
    auto mean=saved_array<float>(c),inv=saved_array<float>(c);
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
        uint32_t ag=!written.insert(gamma.grad).second,ab=!written.insert(beta.grad).second;
        if(short_plane && x.requires_grad) {
            auto dx=destination(x);
            graph.emit(device.kernel("vision","bn_emit_grad",128),quarter,parts,gamma.grad,beta.grad,
                       rows,c,chunks,ag,ab,x.data,term,gamma.master,mean,inv,dx,y.data,save?0u:relu);
            receive(x,dx);
            if(save)receive(*skip,term);
            return;
        }
        graph.emit(device.kernel("vision","bn_sums",128),channels,parts,sums,
                   gamma.grad,beta.grad,rows,c,chunks,ag,ab);
        if(!x.requires_grad) {
            if(save)receive(*skip,term);
            return;
        }
        auto dx=destination(x);
        graph.emit(device.kernel("vision",packed?"bn_dx_rows":"bn_dx",256),elements,x.data,term,gamma.master,
                   mean,inv,sums,dx,n,c,y.data,save?0u:relu);
        receive(x,dx);
        if(save)receive(*skip,term);
    });
    return y;
}
} // namespace axel
