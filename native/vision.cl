// Image tensors are contiguous NHWC. Padding exists only in the
// contraction workspace. No extra values enter the parameter table.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
typedef ushort bf;
inline float wide(bf x){return as_float((uint)x<<16);}
inline bf pack(float x){return intel_convert_bfloat16_as_ushort(x);}
#define I ((uint)get_global_id(0))
#define L ((uint)get_local_id(0))
#define B ((uint)get_group_id(0))
#define SIMD __attribute__((intel_reqd_sub_group_size(16)))

SIMD kernel void pad_rows(global const bf *x,global bf *y,uint n,uint before,uint after) {
    if(I<n)y[I]=I%after<before?x[I/after*before+I%after]:0;
}
// For narrow pixel formats, each subgroup owns a whole patch. Its
// origin and clipping bounds are uniform across the subgroup.
__attribute__((intel_reqd_sub_group_size(32)))
kernel void patch_rows(global const bf *x,global bf *y,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,int pad,uint pitch) {
    uint row=I/32,l=I%32;
    if(row>=n/pitch)return;
    uint batch=row/(oh*ow),base=batch*h*w*c;
    int r=(int)(row/ow%oh*stride)-pad,s=(int)(row%ow*stride)-pad;
    uint width=k*c;
    for(uint a=l;a<pitch;a+=32) {
        int i=r+(int)(a/width),j=s*(int)c+(int)(a%width);
        y[row*pitch+a]=a<k*width && (uint)i<h && (uint)j<w*c?x[base+i*w*c+j]:0;
    }
}
SIMD kernel void patches(global const bf *x,global bf *y,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,int pad,uint pitch) {
    if(I>=n)return;
    uint row=I/pitch,a=I%pitch,s=a/c;
    int i=(int)(row/ow%oh*stride+s/k)-pad,j=(int)(row%ow*stride+s%k)-pad;
    uint idx=((row/(oh*ow)*h+i)*w+j)*c+a%c;
    y[I]=s<k*k && (uint)i<h && (uint)j<w?x[idx]:0;
}
// Unit-stride 3x3 neighborhoods on a power-of-two grid. Each input
// vector owns one output per tap. Wrapping gives an exact permutation
// at each tap, whose out-of-bounds positions receive zero padding.
SIMD kernel void spread3(global const bf *x,global bf *y,uint n,uint h,uint w,uint c) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p>>ctz(c),r=(row>>ctz(w))&(h-1),t=row&(w-1);
    uint start=row&~(h*w-1),channel=p&(c-1);
    ushort8 v=vload8(I,x);
    #pragma unroll
    for(uint i=0;i<3;i++) {
        uint a=r+1-i;
        #pragma unroll
        for(uint j=0;j<3;j++) {
            uint b=t+1-j;
            uint dst=start+(a&(h-1))*w+(b&(w-1));
            vstore8(a<h && b<w?v:(ushort8)0,0,y+(dst*9+i*3+j)*c+channel);
        }
    }
}
// Visit valid output pixels in row-major order as in collect_patches8.
SIMD kernel void gather3(global const bf *dy,global bf *dx,uint n,uint h,uint w,uint c) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p>>ctz(c),r=(row>>ctz(w))&(h-1),t=row&(w-1);
    uint start=row&~(h*w-1),channel=p&(c-1);
    float8 v=0.f;
    #pragma unroll
    for(uint i=0;i<3;i++) {
        uint a=r+i-1;
        #pragma unroll
        for(uint j=0;j<3;j++) {
            uint b=t+j-1;
            uint src=start+(a&(h-1))*w+(b&(w-1));
            ushort8 u=vload8(0,dy+(src*9+8-i*3-j)*c+channel);
            if(a<h && b<w)v+=intel_convert_as_bfloat168_float8(u);
        }
    }
    vstore8(intel_convert_bfloat168_as_ushort8(v),I,dx);
}
// Resolution-agnostic unit-stride 3x3 spread & gather for arbitrary H, W (e.g. 224, 112, 56, 28, 14, 7)
// and any 32-aligned channel count C. Modular translation (r + h + 1 - i) % h is a bijection on [0, h)
// for every tap i in {0, 1, 2}, reading each input pixel once (9x fewer global reads than patches8).
SIMD kernel void spread3_general(global const bf *x,global bf *y,uint n,uint h,uint w,uint c) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p/c,channel=p-row*c;
    uint hw=h*w,batch=row/hw,rem=row-batch*hw;
    uint r=rem/w,t=rem-r*w,start=batch*hw;
    ushort8 v=vload8(I,x);
    #pragma unroll
    for(uint i=0;i<3;i++) {
        uint a_raw=r+1u-i;
        uint wa=(r+h+1u-i)%h;
        #pragma unroll
        for(uint j=0;j<3;j++) {
            uint b_raw=t+1u-j;
            uint wb=(t+w+1u-j)%w;
            uint dst=start+wa*w+wb;
            vstore8((a_raw<h && b_raw<w)?v:(ushort8)0,0,y+((size_t)(dst*9u+i*3u+j)*c+channel));
        }
    }
}
SIMD kernel void gather3_general(global const bf *dy,global bf *dx,uint n,uint h,uint w,uint c) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p/c,channel=p-row*c;
    uint hw=h*w,batch=row/hw,rem=row-batch*hw;
    uint r=rem/w,t=rem-r*w,start=batch*hw;
    float8 v=0.f;
    #pragma unroll
    for(uint i=0;i<3;i++) {
        uint a_raw=r+i-1u;
        if(a_raw<h) {
            #pragma unroll
            for(uint j=0;j<3;j++) {
                uint b_raw=t+j-1u;
                if(b_raw<w) {
                    uint src=start+a_raw*w+b_raw;
                    ushort8 u=vload8(0,dy+((size_t)(src*9u+8u-i*3u-j)*c+channel));
                    v+=intel_convert_as_bfloat168_float8(u);
                }
            }
        }
    }
    vstore8(intel_convert_bfloat168_as_ushort8(v),I,dx);
}
// Aligned channel blocks move eight adjacent BF16 features per lane.
// Aligned channel vectors may use bit addressing on power-of-two
// planes. Other image sizes use the ordinary quotient and remainder.
SIMD kernel void aligned_patches(global const bf *x,global bf *y,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,int pad,uint pitch) {
    uint p=I*8;
    if(p>=n)return;
    uint blocks=p>>ctz(c),row=k==3?blocks/9:blocks;
    uint s=blocks-row*k*k;
    int i=(int)(((row>>ctz(ow))&(oh-1))*stride+s/3)-pad;
    int j=(int)((row&(ow-1))*stride+s%3)-pad;
    uint b=row>>ctz(oh*ow);
    uint pos=((b*h+i)*w+j)*c+(p&(c-1));
    ushort8 a=(uint)i<h && (uint)j<w?vload8(0,x+pos):(ushort8)0;
    vstore8(a,I,y);
}
SIMD kernel void patches8(global const bf *x,global bf *y,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,int pad,uint pitch) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p/pitch,a=p%pitch,s=a/c;
    int i=(int)(row/ow%oh*stride+s/k)-pad,j=(int)(row%ow*stride+s%k)-pad;
    uint idx=((row/(oh*ow)*h+i)*w+j)*c+a%c;
    ushort8 z=s<k*k && (uint)i<h && (uint)j<w?vload8(0,x+idx):(ushort8)0;
    vstore8(z,I,y);
}
// One channel vector per work-item. The reduction visits source
// patches in the same row-major order as the scalar implementation.
SIMD kernel void collect_patches8(global const bf *dy,global bf *dx,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,uint pad,uint pitch) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p/c,r=row/w%h+pad,t=row%w+pad;
    uint i0=r<k?0:(r-k)/stride+1,j0=t<k?0:(t-k)/stride+1;
    uint i1=min(oh,r/stride+1),j1=min(ow,t/stride+1);
    uint base=row/(h*w)*oh*ow,channel=p%c;
    float8 v=0.f;
    for(uint i=i0;i<i1;++i)
        for(uint j=j0;j<j1;++j) {
            uint u=base+i*ow+j;
            uint a=(r-i*stride)*k+t-j*stride;
            v+=intel_convert_as_bfloat168_float8(vload8(0,dy+u*pitch+a*c+channel));
        }
    vstore8(intel_convert_bfloat168_as_ushort8(v),I,dx);
}
SIMD kernel void collect_patches(global const bf *dy,global bf *dx,uint n,uint h,uint w,
        uint oh,uint ow,uint c,uint k,uint stride,uint pad,uint pitch) {
    if(I>=n)return;
    uint row=I/c,r=row/w%h+pad,t=row%w+pad;
    uint i0=r<k?0:(r-k)/stride+1,j0=t<k?0:(t-k)/stride+1;
    float v=0.f;
    for(uint i=i0;i<=r/stride && i<oh;++i)
        for(uint j=j0;j<=t/stride && j<ow;++j) {
            uint u=(row/(h*w)*oh+i)*ow+j;
            uint a=(r-i*stride)*k+t-j*stride;
            v+=wide(dy[u*pitch+a*c+I%c]);
        }
    dx[I]=pack(v);
}
SIMD kernel void pool_max(global const bf *x,global bf *y,global uint *idx,
        uint n,uint h,uint w,uint oh,uint ow,uint c,uint k,uint stride,int pad) {
    if(I>=n)return;
    uint row=I/c;
    int r=(int)(row/ow%oh*stride)-pad,t=(int)(row%ow*stride)-pad;
    float best=-INFINITY;
    uint at=0;
    for(int i=max(0,r);i<min((int)h,r+(int)k);i++)
        for(int j=max(0,t);j<min((int)w,t+(int)k);j++){
            uint a=((row/(oh*ow)*h+i)*w+j)*c+I%c;
            float v=wide(x[a]);
            if(v>best || isnan(v)){best=v;at=a;}
        }
    idx[I]=at;y[I]=pack(best);
}
SIMD kernel void pool_collect(global const bf *dy,global const uint *idx,global bf *dx,
        uint n,uint h,uint w,uint oh,uint ow,uint c,uint k,uint stride,uint pad) {
    if(I>=n)return;
    uint row=I/c,r=row/w%h+pad,t=row%w+pad;
    uint i0=r<k?0:(r-k)/stride+1,j0=t<k?0:(t-k)/stride+1;
    float v=0.f;
    for(uint i=i0;i<=r/stride && i<oh;++i)
        for(uint j=j0;j<=t/stride && j<ow;++j){
            uint a=((row/(h*w)*oh+i)*ow+j)*c+I%c;
            if(idx[a]==I)v+=wide(dy[a]);
        }
    dx[I]=pack(v);
}
SIMD kernel void pool_collect8(global const bf *dy,global const uint *idx,global bf *dx,
        uint n,uint h,uint w,uint oh,uint ow,uint c,uint k,uint stride,uint pad) {
    uint p=I*8;
    if(p>=n)return;
    uint row=p/c,r=row/w%h+pad,t=row%w+pad;
    uint i0=r<k?0:(r-k)/stride+1,j0=t<k?0:(t-k)/stride+1;
    float8 v=0.f;
    uint8 lane=p+(uint8)(0,1,2,3,4,5,6,7);
    for(uint i=i0;i<=r/stride && i<oh;++i)
        for(uint j=j0;j<=t/stride && j<ow;++j){
            uint a=((row/(h*w)*oh+i)*ow+j)*c+p%c;
            int8 found=vload8(0,idx+a)==lane;
            float8 g=intel_convert_as_bfloat168_float8(vload8(0,dy+a));
            v=select(v,v+g,found);
        }
    vstore8(intel_convert_bfloat168_as_ushort8(v),I,dx);
}
SIMD kernel void pool_mean(global const bf *x,global bf *y,uint n,uint c,uint area) {
    if(I>=n)return;
    uint start=I/c*area*c+I%c;
    float v=0.f;
    for(uint i=0;i<area;++i)v+=wide(x[start+i*c]);
    y[I]=pack(v/area);
}
SIMD kernel void pool_mean_grad(global const bf *dy,global bf *dx,uint n,uint c,uint area) {
    if(I<n)dx[I]=pack(wide(dy[I/(c*area)*c+I%c])/area);
}
SIMD kernel void relu_forward(global const bf *x,global bf *y,uint n) {
    if(I<n)y[I]=wide(x[I])<=0.f?0:x[I];
}
SIMD kernel void relu_backward(global const bf *y,global const bf *dy,global bf *dx,uint n) {
    if(I<n)dx[I]=y[I]==0?0:dy[I];
}
SIMD kernel void add_bias(global const bf *x,global const float *b,global bf *y,uint n,uint c) {
    if(I<n)y[I]=pack(wide(x[I])+b[I%c]);
}
SIMD kernel void bias_grad(global const bf *dy,global float *db,uint rows,uint c,uint add) {
    if(I>=c)return;
    float v=0.f;
    for(uint i=0;i<rows;++i)v+=wide(dy[i*c+I]);
    db[I]=add?db[I]+v:v;
}

// One workgroup reduces a stripe of rows for 16 adjacent channels.
// Center the forward moments before squaring. Backward uses the same
// reduction order for dBeta and dGamma.
SIMD kernel void bn_parts(global const bf *x,global const bf *dy,global float2 *parts,
        global const float *mean,global const float *inv,uint rows,uint c,uint backward,
        global const bf *out,global bf *term,uint relu,uint save) {
    local float2 scratch[256];
    uint col=B*16+L%16,lane=L/16,chunk=get_group_id(1);
    uint start=chunk*256,stop=min(rows,start+256);
    float2 s=0.f;
    if(col<c){
        float m=backward?mean[col]:wide(x[col]);
        float r=backward?inv[col]:1.f;
        for(uint i=start+lane;i<stop;i+=16) {
            uint a=i*c+col;
            float z=(wide(x[a])-m)*r;
            float v=z;
            if(backward){
                bf u=relu && !out[a]?0:dy[a];
                if(save)term[a]=u;
                v=wide(u);
            }
            s.x+=v;
            s.y=fma(v,z,s.y);
        }
    }
    scratch[L]=s;
    for(uint stride=128;stride>=16;stride/=2){
        barrier(CLK_LOCAL_MEM_FENCE);
        if(L<stride)scratch[L]+=scratch[L+stride];
    }
    if(!lane && col<c)parts[chunk*c+col]=scratch[L];
}
// Complete stripes avoid masked iterations and permit independent sends.
// The summation tree and the input order are shared with the tail path.
inline void stripe_reduce(local float2 *buf,global float2 *parts,uint c,float2 s){
    buf[L]=s;
    #pragma unroll
    for(uint step=256;step>=32;step>>=1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if(L<step)buf[L]+=buf[L+step];
    }
    if(L<32)parts[get_group_id(1)*c+32*B+L]=buf[L];
}
inline float2 stat_row(global const bf *x,uint c,uint count) {
    uint col=B*32+L%32,start=(get_group_id(1)*256+L/32)*c+col;
    float2 s=0.f;
    float origin=wide(x[col]);
    #pragma unroll
    for(uint i=0;i<count;i++){
        float v=wide(x[start+i*16*c])-origin;
        s.x+=v;s.y=fma(v,v,s.y);
    }
    return s;
}
__attribute__((intel_reqd_sub_group_size(32))) kernel void bn_stat(global const bf *x,global float2 *parts,uint c,uint rows) {
    local float2 buf[512];
    float2 s=rows==128?stat_row(x,c,8):stat_row(x,c,16);
    stripe_reduce(buf,parts,c,s);
}
inline float2 diff_row(global const bf *x,global const bf *dy,
        global const float *mean,global const float *inv,uint c,global const bf *out,
        global bf *term,uint relu,uint save,uint count) {
    uint col=B*32+L%32,start=(get_group_id(1)*256+L/32)*c+col;
    float m=mean[col],r=inv[col];
    float2 s=0.f;
    bf v[16];
    #pragma unroll
    for(uint i=0;i<count;i++)v[i]=dy[start+i*16*c];
    if(relu){
        #pragma unroll
        for(uint i=0;i<count;i++)if(!out[start+i*16*c])v[i]=0;
    }
    #pragma unroll
    for(uint i=0;i<count;i++){
        float z=(wide(x[start+i*16*c])-m)*r;
        float g=wide(v[i]);
        s.x+=g;s.y=fma(g,z,s.y);
    }
    if(save){
        #pragma unroll
        for(uint i=0;i<count;i++)term[start+i*16*c]=v[i];
    }
    return s;
}
__attribute__((intel_reqd_sub_group_size(32))) kernel void bn_diff(global const bf *x,global const bf *dy,global float2 *parts,
        global const float *mean,global const float *inv,uint c,global const bf *out,
        global bf *term,uint relu,uint save,uint rows) {
    local float2 buf[512];
    float2 s=rows==128?diff_row(x,dy,mean,inv,c,out,term,relu,save,8):
                       diff_row(x,dy,mean,inv,c,out,term,relu,save,16);
    stripe_reduce(buf,parts,c,s);
}
inline float2 join_bn(global const float2 *parts,uint chunks,uint c,uint col) {
    float2 s=0.f;
    #pragma unroll 8
    for(uint i=0;i<chunks;i++)s+=parts[i*c+col];
    return s;
}
// With only a few partial rows, complete the sum in each consumer.
// A single writer publishes each channel's state. All lanes traverse
// the partials in exactly the same order as the full reduction.
SIMD kernel void bn_emit(global const bf *x,global const float2 *parts,global float *mean,
        global float *inv,uint rows,uint c,uint chunks,float eps,global float *rm,
        global float *rv,float momentum,uint track,global const float *gain,
        global const float *bias,global bf *y,global const bf *skip,uint add,uint relu) {
    uint span=(rows/4)*c;
    if(I>=span)return;
    uint j=I&(c-1);
    float2 s=join_bn(parts,chunks,c,j)/convert_float(rows);
    float m=wide(x[j])+s.x,v=fmax(fma(-s.x,s.x,s.y),0.f);
    float r=1.f/sqrt(v+eps);
    if(I<c) {
        mean[j]=m;inv[j]=r;
        if(track) {
            rm[j]=(1.f-momentum)*rm[j]+momentum*m;
            rv[j]=(1.f-momentum)*rv[j]+momentum*(v*rows/(rows-1));
        }
    }
    #pragma unroll
    for(uint a=0;a<4;a++){
        uint p=I+a*span;
        bf b=pack(fma((wide(x[p])-m)*r,gain[j],bias[j]));
        if(add)b=pack(wide(b)+wide(skip[p]));
        y[p]=relu && wide(b)<=0.f?0:b;
    }
}
SIMD kernel void bn_emit_grad(global const float2 *parts,global float *dg,global float *db,
        uint rows,uint c,uint chunks,uint addg,uint addb,global const bf *x,global const bf *dy,
        global const float *gain,global const float *mean,global const float *inv,
        global bf *dx,global const bf *out,uint relu) {
    uint span=(rows/4)*c;
    if(I>=span)return;
    uint j=I&(c-1);
    float2 total=join_bn(parts,chunks,c,j);
    if(I<c) {
        db[j]=addb?db[j]+total.x:total.x;
        dg[j]=addg?dg[j]+total.y:total.y;
    }
    float2 s=total/convert_float(rows);
    float m=mean[j],r=inv[j],scale=gain[j]*r;
    #pragma unroll
    for(uint a=0;a<4;a++){
        uint p=I+a*span;
        float h=(wide(x[p])-m)*r;
        float v=relu && !out[p]?0.f:wide(dy[p]);
        dx[p]=pack((v-s.x-h*s.y)*scale);
    }
}
SIMD kernel void bn_finish(global const bf *x,global const float2 *parts,global float *mean,
        global float *inv,uint rows,uint c,uint chunks,float eps,global float *rm,
        global float *rv,float momentum,uint track) {
    if(I>=c)return;
    float2 s=join_bn(parts,chunks,c,I)/convert_float(rows);
    float m=wide(x[I])+s.x,v=fmax(fma(-s.x,s.x,s.y),0.f);
    mean[I]=m;inv[I]=1.f/sqrt(v+eps);
    if(track){
        rm[I]=(1.f-momentum)*rm[I]+momentum*m;
        rv[I]=(1.f-momentum)*rv[I]+momentum*(v*rows/(rows-1));
    }
}
// Several spatial rows share one channel's state. Issue independent
// reads without changing the arithmetic within any element.
SIMD kernel void bn_apply_rows(global const bf *x,global const float *gain,global const float *bias,
        global const float *mean,global const float *inv,global bf *y,uint n,uint c,
        global const bf *residual,uint skip,uint relu) {
    uint span=n/8;
    if(I>=span)return;
    uint j=I&(c-1);
    float m=mean[j],r=inv[j],g=gain[j],b=bias[j];
    #pragma unroll
    for(uint a=0;a<8;a++) {
        uint p=I+a*span;
        bf v=pack(fma((wide(x[p])-m)*r,g,b));
        if(skip)v=pack(wide(v)+wide(residual[p]));
        y[p]=relu && wide(v)<=0.f?0:v;
    }
}
SIMD kernel void bn_dx_rows(global const bf *x,global const bf *dy,global const float *gain,
        global const float *mean,global const float *inv,global const float2 *sums,
        global bf *dx,uint n,uint c,global const bf *out,uint relu) {
    uint span=n/8;
    if(I>=span)return;
    uint j=I&(c-1);
    float m=mean[j],r=inv[j],scale=gain[j]*r;
    float2 s=sums[j];
    #pragma unroll
    for(uint a=0;a<8;a++) {
        uint p=I+a*span;
        float h=(wide(x[p])-m)*r;
        float v=relu && !out[p]?0.f:wide(dy[p]);
        dx[p]=pack((v-s.x-h*s.y)*scale);
    }
}
SIMD kernel void bn_apply(global const bf *x,global const float *gain,global const float *bias,
        global const float *mean,global const float *inv,global bf *y,uint n,uint c,
        global const bf *residual,uint skip,uint relu) {
    if(I>=n)return;
    uint j=(c&(c-1))==0?I&(c-1):I%c;
    // Retain both BF16 boundaries before the optional activation.
    bf v=pack(fma((wide(x[I])-mean[j])*inv[j],gain[j],bias[j]));
    if(skip)v=pack(wide(v)+wide(residual[I]));
    y[I]=relu && wide(v)<=0.f?0:v;
}
SIMD kernel void bn_sums(global const float2 *parts,global float2 *sums,global float *dg,
        global float *db,uint rows,uint c,uint chunks,uint addg,uint addb) {
    if(I>=c)return;
    float2 s=join_bn(parts,chunks,c,I);
    sums[I]=s/convert_float(rows);
    db[I]=addb?db[I]+s.x:s.x;
    dg[I]=addg?dg[I]+s.y:s.y;
}
SIMD kernel void bn_dx(global const bf *x,global const bf *dy,global const float *gain,
        global const float *mean,global const float *inv,global const float2 *sums,
        global bf *dx,uint n,uint c,global const bf *out,uint relu) {
    if(I>=n)return;
    uint j=(c&(c-1))==0?I&(c-1):I%c;
    float h=(wide(x[I])-mean[j])*inv[j];
    float2 s=sums[j];
    float v=relu && !out[I]?0.f:wide(dy[I]);
    dx[I]=pack((v-s.x-h*s.y)*(gain[j]*inv[j]));
}

// ============================================================================
// Generalized 2D Convolution: rectangular (kh, kw), strides (sh, sw),
// padding (ph, pw), dilation (dh, dw), arbitrary groups & direct Depthwise.
// ============================================================================
SIMD kernel void dwconv2d_fwd(
    global const bf *x, global const bf *w, global bf *y,
    uint total_out, uint h, uint wi, uint oh, uint ow, uint c,
    uint kh, uint kw, uint sh, uint sw, int ph, int pw, uint dh, uint dw) {
    if (I >= total_out) return;
    uint ch = I % c, pixel = I / c;
    uint ow_i = pixel % ow, oh_i = (pixel / ow) % oh, batch = pixel / (oh * ow);
    int r0 = (int)(oh_i * sh) - ph, c0 = (int)(ow_i * sw) - pw;
    global const bf *x_b = x + (size_t)batch * h * wi * c + ch;
    global const bf *w_c = w + (size_t)ch * kh * kw;
    float acc = 0.f;
    for (uint kr = 0; kr < kh; ++kr) {
        int ir = r0 + (int)(kr * dh);
        if ((uint)ir >= h) continue;
        for (uint kc = 0; kc < kw; ++kc) {
            int ic = c0 + (int)(kc * dw);
            if ((uint)ic < wi)
                acc = fma(wide(x_b[((size_t)ir * wi + (uint)ic) * c]), wide(w_c[kr * kw + kc]), acc);
        }
    }
    y[I] = pack(acc);
}

SIMD kernel void dwconv2d_bwd_x(
    global const bf *dy, global const bf *w, global bf *dx,
    uint total_in, uint h, uint wi, uint oh, uint ow, uint c,
    uint kh, uint kw, uint sh, uint sw, int ph, int pw, uint dh, uint dw) {
    if (I >= total_in) return;
    uint ch = I % c, pixel = I / c;
    uint iw_i = pixel % wi, ih_i = (pixel / wi) % h, batch = pixel / (h * wi);
    global const bf *dy_b = dy + (size_t)batch * oh * ow * c + ch;
    global const bf *w_c = w + (size_t)ch * kh * kw;
    float acc = 0.f;
    for (uint kr = 0; kr < kh; ++kr) {
        int tr = (int)ih_i + ph - (int)(kr * dh);
        if (tr < 0 || (uint)tr % sh != 0) continue;
        uint o_r = (uint)tr / sh;
        if (o_r >= oh) continue;
        for (uint kc = 0; kc < kw; ++kc) {
            int tc = (int)iw_i + pw - (int)(kc * dw);
            if (tc < 0 || (uint)tc % sw != 0) continue;
            uint o_c = (uint)tc / sw;
            if (o_c < ow)
                acc = fma(wide(dy_b[((size_t)o_r * ow + o_c) * c]), wide(w_c[kr * kw + kc]), acc);
        }
    }
    dx[I] = pack(acc);
}

SIMD kernel void dwconv2d_bwd_w(
    global const bf *x, global const bf *dy, global bf *dw_out,
    uint total_w, uint batches, uint h, uint wi, uint oh, uint ow, uint c,
    uint kh, uint kw, uint sh, uint sw, int ph, int pw, uint dh, uint dw) {
    if (I >= total_w) return;
    uint tap = kh * kw, ch = I / tap, rem = I % tap, kr = rem / kw, kc = rem % kw;
    float acc = 0.f;
    for (uint b = 0; b < batches; ++b) {
        global const bf *x_b = x + (size_t)b * h * wi * c + ch;
        global const bf *dy_b = dy + (size_t)b * oh * ow * c + ch;
        for (uint o_r = 0; o_r < oh; ++o_r) {
            int ir = (int)(o_r * sh) - ph + (int)(kr * dh);
            if ((uint)ir >= h) continue;
            for (uint o_c = 0; o_c < ow; ++o_c) {
                int ic = (int)(o_c * sw) - pw + (int)(kc * dw);
                if ((uint)ic < wi)
                    acc = fma(wide(dy_b[((size_t)o_r * ow + o_c) * c]),
                              wide(x_b[((size_t)ir * wi + (uint)ic) * c]), acc);
            }
        }
    }
    dw_out[I] = pack(acc);
}

// Group-major im2col: output is [groups, rows, k_group], where rows = B * oh * ow
// and k_group = kh * kw * (c_in / groups).
SIMD kernel void patches_grouped(
    global const bf *x, global bf *patches,
    uint total, uint rows, uint h, uint wi, uint oh, uint ow,
    uint c_in, uint groups, uint kh, uint kw, uint sh, uint sw, int ph, int pw, uint dh, uint dw) {
    if (I >= total) return;
    uint cg = c_in / groups, kg = kh * kw * cg;
    uint g = I / (rows * kg), rem = I % (rows * kg);
    uint row = rem / kg, col = rem % kg;
    uint batch = row / (oh * ow), o_r = (row / ow) % oh, o_c = row % ow;
    uint s = col / cg, ch = g * cg + (col % cg);
    uint kr = s / kw, kc = s % kw;
    int ir = (int)(o_r * sh) - ph + (int)(kr * dh);
    int ic = (int)(o_c * sw) - pw + (int)(kc * dw);
    patches[I] = ((uint)ir < h && (uint)ic < wi) ? x[((size_t)(batch * h + (uint)ir) * wi + (uint)ic) * c_in + ch] : 0;
}

SIMD kernel void collect_patches_grouped(
    global const bf *dpatches, global bf *dx,
    uint total_in, uint rows, uint h, uint wi, uint oh, uint ow,
    uint c_in, uint groups, uint kh, uint kw, uint sh, uint sw, int ph, int pw, uint dh, uint dw) {
    if (I >= total_in) return;
    uint cg = c_in / groups, kg = kh * kw * cg;
    uint ch = I % c_in, pixel = I / c_in;
    uint g = ch / cg, ch_local = ch % cg;
    uint iw_i = pixel % wi, ih_i = (pixel / wi) % h, batch = pixel / (h * wi);
    global const bf *dp_g = dpatches + (size_t)g * rows * kg;
    float acc = 0.f;
    for (uint kr = 0; kr < kh; ++kr) {
        int tr = (int)ih_i + ph - (int)(kr * dh);
        if (tr < 0 || (uint)tr % sh != 0) continue;
        uint o_r = (uint)tr / sh;
        if (o_r >= oh) continue;
        for (uint kc = 0; kc < kw; ++kc) {
            int tc = (int)iw_i + pw - (int)(kc * dw);
            if (tc < 0 || (uint)tc % sw != 0) continue;
            uint o_c = (uint)tc / sw;
            if (o_c < ow) {
                uint row = (batch * oh + o_r) * ow + o_c;
                uint col = (kr * kw + kc) * cg + ch_local;
                acc += wide(dp_g[(size_t)row * kg + col]);
            }
        }
    }
    dx[I] = pack(acc);
}

// Interleave/de-interleave [groups, rows, cout_g] <-> [rows, groups * cout_g]
SIMD kernel void interleave_groups(
    global const bf *src, global bf *dst, uint total, uint rows, uint cout_g, uint groups, uint reverse) {
    if (I >= total) return;
    uint c_out = groups * cout_g;
    if (!reverse) {
        // dst[row, g * cout_g + c] = src[g, row, c]
        uint row = I / c_out, c_all = I % c_out;
        uint g = c_all / cout_g, c = c_all % cout_g;
        dst[I] = src[((size_t)g * rows + row) * cout_g + c];
    } else {
        // dst[g, row, c] = src[row, g * cout_g + c]
        uint g = I / (rows * cout_g), rem = I % (rows * cout_g);
        uint row = rem / cout_g, c = rem % cout_g;
        dst[I] = src[(size_t)row * c_out + g * cout_g + c];
    }
}

// Frozen running-statistics BatchNorm (supports batch = 1, eval_only, and frozen-BN fine-tuning).
SIMD kernel void bn_eval_fwd(global const bf *x, global const float *gain, global const float *bias,
        global const float *rm, global const float *rv, float eps, global bf *y,
        uint n, uint c, global const bf *residual, uint skip, uint relu) {
    if (I >= n) return;
    uint j = (c & (c - 1)) == 0 ? (I & (c - 1)) : (I % c);
    float inv = rsqrt(rv[j] + eps);
    bf v = pack(fma((wide(x[I]) - rm[j]) * inv, gain[j], bias[j]));
    if (skip) v = pack(wide(v) + wide(residual[I]));
    y[I] = (relu && wide(v) <= 0.f) ? 0 : v;
}

SIMD kernel void bn_eval_bwd_wb(global const bf *x, global const bf *dy, global const bf *out,
        global const float *rm, global const float *rv, float eps,
        global float *dg, global float *db, uint rows, uint c, uint relu, uint addg, uint addb) {
    if (I >= c) return;
    float mean = rm[I], inv = rsqrt(rv[I] + eps);
    float sum_g = 0.f, sum_b = 0.f;
    for (uint r = 0; r < rows; ++r) {
        size_t pos = (size_t)r * c + I;
        float u = (relu && !out[pos]) ? 0.f : wide(dy[pos]);
        float x_hat = (wide(x[pos]) - mean) * inv;
        sum_b += u;
        sum_g = fma(u, x_hat, sum_g);
    }
    dg[I] = addg ? dg[I] + sum_g : sum_g;
    db[I] = addb ? db[I] + sum_b : sum_b;
}

SIMD kernel void bn_eval_bwd_dx(global const bf *dy, global const bf *out,
        global const float *gain, global const float *rv, float eps,
        global bf *dx, global bf *dskip, uint n, uint c, uint relu,
        uint write_dx, uint write_dskip) {
    if (I >= n) return;
    uint j = (c & (c - 1)) == 0 ? (I & (c - 1)) : (I % c);
    bf u_bf = (relu && !out[I]) ? (bf)0 : dy[I];
    if (write_dskip) dskip[I] = u_bf;
    if (write_dx) {
        float scale = gain[j] * rsqrt(rv[j] + eps);
        dx[I] = pack(wide(u_bf) * scale);
    }
}

// 2D spatial upsampling (nearest-neighbor & bilinear with optional align_corners) on NHWC.
inline float upsample_coord(uint out_i, uint in_n, uint out_n, uint align_corners) {
    if (in_n <= 1) return 0.f;
    if (align_corners) return (out_n > 1) ? ((float)out_i * (float)(in_n - 1) / (float)(out_n - 1)) : 0.f;
    float f = ((float)out_i + 0.5f) * ((float)in_n / (float)out_n) - 0.5f;
    return fmax(0.f, fmin(f, (float)(in_n - 1)));
}

SIMD kernel void upsample2d_fwd(global const bf *x, global bf *y,
        uint total_out, uint h, uint w, uint oh, uint ow, uint c,
        uint scale_h, uint scale_w, uint bilinear, uint align_corners) {
    if (I >= total_out) return;
    uint ch = I % c, pixel = I / c;
    uint ow_i = pixel % ow, oh_i = (pixel / ow) % oh, b = pixel / (oh * ow);
    global const bf *xb = x + (size_t)b * h * w * c + ch;
    if (!bilinear) {
        uint ih = oh_i / scale_h, iw = ow_i / scale_w;
        y[I] = xb[((size_t)ih * w + iw) * c];
        return;
    }
    float fy = upsample_coord(oh_i, h, oh, align_corners);
    float fx = upsample_coord(ow_i, w, ow, align_corners);
    uint y0 = (uint)floor(fy), y1 = min(y0 + 1u, h - 1u);
    uint x0 = (uint)floor(fx), x1 = min(x0 + 1u, w - 1u);
    float wy1 = fy - (float)y0, wy0 = 1.f - wy1;
    float wx1 = fx - (float)x0, wx0 = 1.f - wx1;
    float v00 = wide(xb[((size_t)y0 * w + x0) * c]);
    float v01 = wide(xb[((size_t)y0 * w + x1) * c]);
    float v10 = wide(xb[((size_t)y1 * w + x0) * c]);
    float v11 = wide(xb[((size_t)y1 * w + x1) * c]);
    float val = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);
    y[I] = pack(val);
}

SIMD kernel void upsample2d_bwd(global const bf *dy, global bf *dx,
        uint total_in, uint h, uint w, uint oh, uint ow, uint c,
        uint scale_h, uint scale_w, uint bilinear, uint align_corners) {
    if (I >= total_in) return;
    uint ch = I % c, pixel = I / c;
    uint iw = pixel % w, ih = (pixel / w) % h, b = pixel / (h * w);
    global const bf *dyb = dy + (size_t)b * oh * ow * c + ch;
    float acc = 0.f;
    if (!bilinear) {
        uint r0 = ih * scale_h, c0 = iw * scale_w;
        for (uint dr = 0; dr < scale_h; ++dr)
            for (uint dc = 0; dc < scale_w; ++dc)
                acc += wide(dyb[((size_t)(r0 + dr) * ow + (c0 + dc)) * c]);
        dx[I] = pack(acc);
        return;
    }
    int cr = (h > 1 && align_corners) ? (int)((ih * (oh - 1)) / (h - 1)) : (int)(ih * scale_h);
    int cc = (w > 1 && align_corners) ? (int)((iw * (ow - 1)) / (w - 1)) : (int)(iw * scale_w);
    int rad_r = (int)(2 * scale_h + 3), rad_c = (int)(2 * scale_w + 3);
    uint r_lo = (uint)max(0, cr - rad_r), r_hi = (uint)min((int)oh - 1, cr + rad_r);
    uint c_lo = (uint)max(0, cc - rad_c), c_hi = (uint)min((int)ow - 1, cc + rad_c);
    if (h == 1) { r_lo = 0; r_hi = oh - 1; }
    if (w == 1) { c_lo = 0; c_hi = ow - 1; }
    for (uint or_i = r_lo; or_i <= r_hi; ++or_i) {
        float fy = upsample_coord(or_i, h, oh, align_corners);
        uint y0 = (uint)floor(fy), y1 = min(y0 + 1u, h - 1u);
        float wy1 = fy - (float)y0, wy0 = 1.f - wy1;
        float wy = ((y0 == ih) ? wy0 : 0.f) + ((y1 == ih) ? wy1 : 0.f);
        if (wy == 0.f) continue;
        for (uint oc_i = c_lo; oc_i <= c_hi; ++oc_i) {
            float fx = upsample_coord(oc_i, w, ow, align_corners);
            uint x0 = (uint)floor(fx), x1 = min(x0 + 1u, w - 1u);
            float wx1 = fx - (float)x0, wx0 = 1.f - wx1;
            float wx = ((x0 == iw) ? wx0 : 0.f) + ((x1 == iw) ? wx1 : 0.f);
            if (wx != 0.f)
                acc = fma(wide(dyb[((size_t)or_i * ow + oc_i) * c]), wy * wx, acc);
        }
    }
    dx[I] = pack(acc);
}
