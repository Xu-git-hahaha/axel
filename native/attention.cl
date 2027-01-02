// Token-major BF16 at the boundary, head-major FP32 for ordered attention.
#pragma OPENCL FP_CONTRACT OFF
typedef ushort bf;
inline float wide(bf x){return as_float((uint)x<<16);}
inline bf pack(float x){return intel_convert_bfloat16_as_ushort(x);}
inline float bfround(float x){return wide(pack(x));}
#define SIMD __attribute__((intel_reqd_sub_group_size(16)))
#define WIDE __attribute__((intel_reqd_sub_group_size(32)))
#define I ((uint)get_global_id(0))
#define L ((uint)get_sub_group_local_id())
#define B ((uint)get_group_id(0))
SIMD kernel void expand_heads(global const bf *x,global float *y,uint t,uint d,
                              uint h,uint repeat,float scale) {
    uint index=I*8;
    uint bh=index/(t*d),row=index/d%t,col=index%d;
    uint pos=((bh/h*t+row)*(h/repeat)+(bh%h)/repeat)*d+col;
    vstore8(intel_convert_as_bfloat168_float8(vload8(0,x+pos))*scale,I,y);
}
SIMD kernel void reduce_heads(global const float *x,global bf *y,uint t,uint d,
                              uint h,uint repeat,float scale,uint transpose) {
    uint head=I/d%h,batch=I/(t*d*h),row=(I/(d*h))%t,col=I%d;
    uint pos=(batch*h+head)*repeat*t*d+(transpose?col*t+row:row*d+col);
    float s=0.f;
    for(uint j=0;j<min(repeat,4u);j++) {
        float lane=0.f;
        for(uint r=j;r<repeat;r+=4)lane+=x[pos+r*t*d]*scale;
        s+=lane;
    }
    y[I]=pack(s);
}
SIMD kernel void reduce_heads8(global const float *x,global bf *y,uint t,uint d,
                              uint h,uint repeat,float scale,uint transpose) {
    uint i=I*8,head=i/d%h,batch=i/(t*d*h),row=(i/(d*h))%t,col=i%d;
    uint pos=(batch*h+head)*repeat*t*d+row*d+col;
    float8 s=0.f;
    for(uint j=0;j<min(repeat,4u);j++) {
        float8 lane=0.f;
        for(uint r=j;r<repeat;r+=4)lane+=vload8(0,x+pos+r*t*d)*scale;
        s+=lane;
    }
    vstore8(intel_convert_bfloat168_as_ushort8(s),I,y);
}
inline float fold32(float s){
    #pragma unroll
    for(uint k=1;k<32;k*=2)s+=intel_sub_group_shuffle_down(s,s,k);
    return sub_group_broadcast(s,0);
}
inline float fold_parts(float *s,uint count){
    for(uint k=1;k<count;k*=2)
        for(uint j=0;j<count;j+=k*2)s[j]+=s[j+k];
    return s[0];
}
// One SIMD32 subgroup handles one query. The attention mask is shared across heads.
inline void row_softmax(global float *p,global const uchar *mask,uint t,uint heads,uint causal) {
    uint base=B*t,idx=(B/(heads*t)*t+B%t)*t,n=t/256;
    float hi=-FLT_MAX;
    float4 v[16];
    for(uint j=0;j<2*n;j++){
        uint c=(j*32+L)*4;
        // The producer may omit tiles wholly above the causal diagonal.
        // A four-wide load never crosses a 16-column tile boundary.
        float4 a=causal && c>B%t ? (float4)(-INFINITY) : vload4(0,p+base+c);
        int4 valid=convert_int4(vload4(0,mask+idx+c))!=0;
        a=select((float4)(-INFINITY),a,valid);
        v[j]=a;
        hi=fmax(hi,fmax(fmax(a.x,a.z),fmax(a.y,a.w)));
    }
    hi=sub_group_reduce_max(hi);
    float s[8];
    for(uint j=0;j<n;j++) {
        float4 x=exp(v[j]-hi),y=exp(v[j+n]-hi);
        v[j]=x;v[j+n]=y;
        s[j]=fold32(((((((x.x+x.y)+x.z)+x.w)+y.x)+y.y)+y.z)+y.w);
    }
    float z=fold_parts(s,n);
    float inv=z==0.f?0.f:1.f/z;
    for(uint j=0;j<2*n;j++)vstore4(v[j]*inv,0,p+base+(j*32+L)*4);
}
WIDE kernel void softmax_masked(global float *p,global const uchar *mask,uint t,uint heads,uint causal) {
    switch(t) {
        case 256:row_softmax(p,mask,256,heads,causal);break;
        case 512:row_softmax(p,mask,512,heads,causal);break;
        case 1024:row_softmax(p,mask,1024,heads,causal);break;
        case 2048:row_softmax(p,mask,2048,heads,causal);break;
    }
}
// Two subgroups independently reduce the left and right halves of
// one row. The last addition joins the roots of those same two subtrees.
inline void paired_grad(global float *y,global const float *p,int t,int count,local float *shared,uint causal) {
    global const float *d=y;
    const int lane=get_sub_group_local_id(),part=get_sub_group_id();
    const int r=get_group_id(0)*t+part*(t/2)+lane*4;
    float4 a[8],b[8];
    float u[8];
    #pragma unroll
    for (int j=0;j<count;j++){
        int i=r+j*32*4;
        a[j]=vload4(0,p+i);
        b[j]=causal && i%t>B%t ? (float4)(0.f) : vload4(0,d+i);
    }
    #pragma unroll
    for(int j=0;j<count;j++) {
        float z=0.f;
        #pragma unroll
        for(int i=0;i<4;i++)z=fma(a[j][i],b[j][i],z);
        #pragma unroll
        for(int k=1;k<32;k*=2)z+=intel_sub_group_shuffle_down(z,z,k);
        u[j]=z;
    }
    #pragma unroll
    for(int k=1;k<count;k*=2){
        #pragma unroll
        for(int j=0;j<count;j+=2*k)u[j]+=u[j+k];
    }
    if(!lane)shared[part]=u[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float dot=lane<2?shared[lane]:0.0f;
    dot+=intel_sub_group_shuffle_down(dot,dot,1);

    float sm=sub_group_broadcast(dot,0);
    #pragma unroll
    for(int j=0;j<count;j++)
        vstore4(a[j]*(b[j]-sm),0,y+r+j*32*4);
}

WIDE __attribute__((reqd_work_group_size(64,1,1)))
kernel void softmax_grad(global float *dp,global const float *p,uint t,uint causal) {
    local float shared[2];
    switch(t) {
        case 256:paired_grad(dp,p,256,1,shared,causal);break;
        case 512:paired_grad(dp,p,512,2,shared,causal);break;
        case 1024:paired_grad(dp,p,1024,4,shared,causal);break;
        case 2048:paired_grad(dp,p,2048,8,shared,causal);break;
    }
}

SIMD kernel void split_features8(global bf *x, global bf *a,global bf *b,
                                uint n,uint width,uint left,uint backward) {
    uint i=I*8;
    if(i>=n)return;
    uint group=i/width,j=i%width;
    global bf *p=j<left?a+group*left+j:b+group*(width-left)+(j-left);
    if(backward)vstore8(vload8(0,p),I,x);
    else vstore8(vload8(I,x),0,p);
}
SIMD kernel void split_features(global bf *x, global bf *a,global bf *b,
                                uint n,uint width,uint left,uint backward) {
    uint i=I;
    if(i>=n)return;
    uint group=i/width,j=i%width;
    if(j<left) {
        if(backward)x[i]=a[group*left+j];else a[group*left+j]=x[i];
    } else {
        uint k=group*(width-left)+j-left;
        if(backward)x[i]=b[k];else b[k]=x[i];
    }
}
SIMD kernel void pool_tokens(global bf *x,global bf *y,uint n,uint width,uint factor,uint backward) {
    uint i=I;
    if(i>=n)return;
    uint pos=i/width*width*factor+i%width;
    if(backward) {
        bf v=pack(wide(y[i])/(float)factor);
        for(uint j=0;j<factor;j++)x[pos+j*width]=v;
    } else {
        float s=0.f;
        for(uint j=0;j<factor;j++)s+=wide(x[pos+j*width]);
        y[i]=pack(s/(float)factor);
    }
}
// One subgroup handles both halves of each rotation. The unrotated
// suffix copies full cache lines and never enters the trigonometric path.
SIMD kernel void rotary_pairs(global const bf *x,global const bf *table,global bf *y,
                              uint n,uint pitch,uint d,uint r,uint seq,uint inverse) {
    uint start=(I>>4)*d;
    if(start>=n)return;
    uint row=(start/pitch%seq)*r;
    for(uint j=L;j<r/2;j+=16) {
        float c=wide(table[row+j]),s=wide(table[row+j+r/2]);
        uint i=start+j;
        float u=wide(x[i]),v=wide(x[i+r/2]);
        float uc=bfround(u*c),vc=bfround(v*c);
        float us=bfround(u*s),vs=bfround(v*s);
        y[i]=pack(inverse?(uc+vs)+0.f:uc-vs);
        y[i+r/2]=pack(inverse?(vc-us)+0.f:vc+us);
    }
    for(uint j=r;j<d;j+=32){
        uint i=start+j+L*2;
        vstore2(vload2(0,x+i),0,y+i);
    }
}
SIMD kernel void rotary_bf(global const bf *x,global const bf *table,global bf *y,
                           uint n,uint pitch,uint d,uint r,uint seq,uint inverse) {
    uint i=I;
    if(i>=n)return;
    uint c=i%d;
    if(c>=r){y[i]=x[i];return;}
    uint a=(i/pitch%seq)*r+c%(r/2);
    float cosine=wide(table[a]),sine=wide(table[a+r/2]);
    float u=wide(x[i]),v=wide(x[c<r/2?i+r/2:i-r/2]);
    float left=bfround(u*cosine),right=bfround(v*sine);
    float value=(c<r/2)^(inverse!=0)?left-right:left+right;
    // Concatenation contributes a positive zero to both sliced adjoints.
    y[i]=pack(inverse?value+0.f:value);
}
SIMD kernel void sigmoid_mul(global const bf *x,global const bf *g,global bf *y,uint n) {
    uint i=I;
    if(i<n)y[i]=pack(wide(x[i])*bfround(1.f/(1.f+exp(-wide(g[i])))));
}
SIMD kernel void sigmoid_mul_bwd(global const bf *x,global const bf *g,global const bf *dy,
                                global bf *dx,global bf *dg,uint n) {
    uint i=I;
    if(i>=n)return;
    float s=bfround(1.f/(1.f+exp(-wide(g[i]))));
    float t=bfround(wide(x[i])*wide(dy[i]));
    dx[i]=pack(wide(dy[i])*s);
    dg[i]=pack(bfround(t*bfround(1.f-s))*s);
}

// Head-major BF16 products for discrete routing and the detached target.
// Preserve the intermediate BF16 rounding before scaling either result.
SIMD kernel void head_products(global const bf *q,global const bf *k,global float *out,
                              uint rows,uint cols,uint h,uint kv,uint d,float gain) {
    uint bh=get_group_id(2),c=get_group_id(0)*16+L,r=get_group_id(1)*8;
    uint a=((bh/h*rows+r)*h+bh%h)*d;
    uint b=((bh/h*cols+c)*kv+(bh%h)/(h/kv))*d;
    float8 s=0.f;
    for(uint j=0;j<d;j+=16) {
        short8 v;
        #pragma unroll
        for(uint i=0;i<8;i++)v[i]=as_short(q[a+i*h*d+j+L]);
        int8 u=as_int8(vload16(0,k+b+j));
        s=intel_sub_group_bf16_bf16_matrix_mad_k16(v,u,s);
    }
    #pragma unroll
    for(uint i=0;i<8;i++)out[(bh*rows+r+i)*cols+c]=bfround(s[i])*gain;
}
SIMD kernel void causal_blocks(global uchar *mask,uint t,uint f) {
    mask[I]=(I%t)<(((I/t)%t+1)/f)*f;
}
// Keep a deterministic earlier-index tie break for equal BF16 scores.
SIMD kernel void choose_groups(global const float *s,global uchar *mask,
                               uint t,uint h,uint f,uint budget) {
    local float scores[512];
    uint j=get_local_id(0),row=B%t,g=t/f,valid=(row+1)/f;
    uint rank=0;
    // All work items in a row agree on this branch. Skip the score
    // reduction when the budget covers every complete group.
    if(valid>budget) {
        float value=0.f;
        for(uint a=0;a<h;a++)value+=fmax(0.f,s[((B/t*h+a)*t+row)*g+j]);
        scores[j]=value;
        barrier(CLK_LOCAL_MEM_FENCE);
        if(j<valid) {
            // Compare eight scores per load. Equal scores are ordered by
            // their original index, including groups in the partial tail.
            uint a=0;
            uint8 counters=0u;
            for(;a+7<valid;a+=8) {
                float8 v=vload8(0,scores+a);
                uint8 indices=a+(uint8)(0,1,2,3,4,5,6,7);
                counters+=as_uint8((v>value)|((v==value)&(indices<j)))&1u;
            }
            uint4 sums=counters.lo+counters.hi;
            uint2 pair=sums.lo+sums.hi;
            rank=pair.x+pair.y;
            for(;a<valid;++a) {
                float v=scores[a];
                rank+=(v>value)|((v==value)&(a<j));
            }
        }
    }
    for(uint a=0;a<f;a++) {
        uint c=j*f+a;
        mask[B*t+c]=j<valid?(rank<budget):(c<=row);
    }
}
SIMD kernel void index_pool(global const float *p,global float *target,uint t,uint h,uint f) {
    uint n=t/f,r=I/n%t,c=I%n,b=I/n/t;
    uint base=(b*h*t+r)*t+c*f;
    float parts[8];
    for(uint k=0;k<f;k++){
        float z=0.f;
        for(uint j=0;j<min(4u,h);j++){
            float u=0.f;
            for(uint i=j;i<h;i+=4)u+=p[base+i*t*t+k];
            z+=u;
        }
        parts[k]=z*(1.f/h);
    }
    target[I]=fold_parts(parts,f);
}
SIMD kernel void index_widen(global const bf *a,global float *b) {b[I]=wide(a[I]);}
SIMD kernel void index_narrow(global const float *a,global bf *b,uint m,uint n,uint transpose) {
    uint pos=I/(m*n)*(m*n)+(I%n)*m+I/n%m;
    b[I]=pack(a[transpose?pos:I]);
}
SIMD kernel void index_logits(global const float *dots,global float *logits,
                              uint t,uint h,uint f,float scale) {
    uint g=t/f,row=I/g,c=I%g;
    float s=0.f;
    for(uint j=0;j<h;j++)s+=fmax(dots[(row*h+j)*g+c],0.f);
    logits[I]=c<(row%t+1)/f?s*scale:-1.e9f;
}
// Each row contains a power of two complete groups.
WIDE kernel void index_log_prob(global float *scores,uint g) {
    float v[16],z[16],hi=-FLT_MAX;
    uint n=g/32,base=B*g+L;
    for(uint j=0;j<n;j++) {
        v[j]=scores[base+j*32];hi=fmax(hi,v[j]);
    }
    hi=sub_group_reduce_max(hi);
    for(uint j=0;j<n;j++)z[j]=exp(v[j]-hi);
    float normalizer;
    if(g>=256) {
        float terms[2];
        for(uint j=0;j<g/256;j++){
            uint i=B*g+j*128+L*4;
            float4 x=exp(vload4(0,scores+i)-hi),y=exp(vload4(0,scores+i+g/2)-hi);
            terms[j]=fold32(((((((x.x+x.y)+x.z)+x.w)+y.x)+y.y)+y.z)+y.w);
        }
        normalizer=log(fold_parts(terms,g/256));
    } else normalizer=log(fold32(fold_parts(z,n)));
    for(uint j=0;j<n;j++)scores[base+j*32]=(v[j]-hi)-normalizer;
}
WIDE kernel void index_loss(global const float *p,global const float *logp,global float *loss,
                            uint t,uint f) {
    uint g=t/f,base=B*g;
    float4 x=0.f;
    for(uint i=L*4;i<g;i+=128) {
        float4 u=vload4(0,p+base+i),v=vload4(0,logp+base+i);
        x+=u*(log(fmax(u,(float4)1.e-12f))-v);
    }
    float result=fold32(((x.x+x.y)+x.z)+x.w);
    if(!L && B%t>=f-1)loss[B/t*(t-f+1)+B%t-(f-1)]=result;
}
WIDE kernel void index_grad(global const float *target,global const float *logp,global float *dots,
                            uint t,uint h,uint f,float gain,float norm) {
    uint g=t/f,base=B*g,n=g/32;
    float s[16];
    if(g<128) {
        for(uint j=0;j<n;j++)s[j]=fold32(-norm*target[base+j*32+L]);
    } else for(uint j=0;j<g/128;j++) {
        float4 x=-norm*vload4(0,target+base+j*128+L*4);
        s[j]=fold32(((x.x+x.y)+x.z)+x.w);
    }
    float partial=fold_parts(s,g>=128?g/128:n);
    for(uint j=0;j<n;j++){
        uint c=j*32+L,i=base+c;
        float ds=fma(-exp(logp[i]),partial,-norm*target[i]);
        for(uint r=0;r<h;r++){
            uint pos=(B*h+r)*g+c;
            dots[pos]=c<(B%t+1)/f && dots[pos]>0.f?ds*gain:0.f;
        }
    }
}
SIMD kernel void aux_mean(global const ulong *values,global float *loss,uint n,float weight) {
    if(I==0) {
        float total=0.f;
        for(uint j=0;j<n;j++)total+=*((global const float *)values[j]);
        *loss+=total*(1.f/n)*weight;
    }
}

SIMD kernel void order_pack(global const float *x,global float *dst,uint m,uint k,uint parts) {
    uint l=k/parts,b=I/(m*k),r=I/l%m,j=I/l/m%parts;
    dst[I]=x[(b*m+r)*k+j*l+I%l];
}
SIMD kernel void order_finish(global const float *x,global float *dst,uint step,uint parts) {
    uint i=I/step*(step*parts)+I%step;
    float s=x[i];
    for(uint j=1;j<parts;j++)s+=x[i+j*step];
    dst[I]=s;
}

// A compressed key is broadcast over the token axis. Complete the dot
// over query heads before summing the per-token derivatives. Flattening
// the two axes into one contraction changes FP32 rounding.
SIMD kernel void broadcast_keys_grad(global const float *q,global const float *ds,
                                     global bf *dk,uint t,uint g,uint h,uint w) {
    uint item=I/8,l=I%8;
    uint batch=item/(g*w),row=item/w%g,c=item%w;
    local float partial[128];
    float result=0.f;
    for(uint z=0;z<4;z++) {
        float s=0.f;
        for(uint k=l+8*z;k<t;k+=32) {
            uint a=(batch*t+k)*h;
            float v=0.f;
            for(uint i=0;i<h;i++)v=fma(q[(a+i)*w+c],ds[(a+i)*g+row],v);
            s+=v;
        }
        result+=s;
    }
    uint j=get_local_id(0);
    partial[j]=result;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!l) {
        float4 u=vload4(0,partial+j)+vload4(0,partial+j+4);
        dk[item]=pack((u.x+u.z)+(u.y+u.w));
    }
}

// Each token residue class reduces its four query heads in order.
// Join the class sums in two stages to reproduce the original tree.
SIMD kernel void broadcast_keys4(global const float *q,global const float *ds,
                                 global bf *dk,uint t,uint g,uint w) {
    uint row=get_group_id(1)*4,c=B*16+L,batch=get_group_id(2);
    uint j=get_local_id(0),l=j/16;
    local float4 part[512];
    float4 result=0.f;
    #pragma unroll 4
    for(uint k=l;k<t;k+=32) {
        uint a=(batch*t+k)*4;
        float4 v=0.f;
        #pragma unroll
        for(uint i=0;i<4;i++)
            v=fma((float4)q[(a+i)*w+c],vload4(0,ds+(a+i)*g+row),v);
        result+=v;
    }
    part[j]=result;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(j<128)part[j]=((part[j]+part[j+128])+part[j+256])+part[j+384];
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!l) {
        float4 u=(part[L]+part[L+64])+(part[L+32]+part[L+96]);
        float4 v=(part[L+16]+part[L+80])+(part[L+48]+part[L+112]);
        u+=v;
        for(uint i=0;i<4;i++)dk[(batch*g+row+i)*w+c]=pack(u[i]);
    }
}

// A detached attention target needs the rounded scores only. The second
// contraction shares the loaded key panel and preserves the DPAS order.
SIMD kernel void teacher_scores(global const bf *q,global const bf *k,global bf *out,
                                uint t,uint h,uint kv,uint d) {
    uint bh=get_group_id(2),r=get_group_id(1)*16,c=B*16+L;
    if(B>get_group_id(1))return;
    uint a=((bh/h*t+r)*h+bh%h)*d;
    uint b=((bh/h*t+c)*kv+(bh%h)/(h/kv))*d;
    float8 s=0.f,u=0.f;
    #pragma unroll 2
    for(uint j=0;j<d;j+=16) {
        short8 v,w;
        #pragma unroll
        for(uint i=0;i<8;i++){
            v[i]=as_short(q[a+i*h*d+j+L]);
            w[i]=as_short(q[a+(i+8)*h*d+j+L]);
        }
        int8 y=as_int8(vload16(0,k+b+j));
        s=intel_sub_group_bf16_bf16_matrix_mad_k16(v,y,s);
        u=intel_sub_group_bf16_bf16_matrix_mad_k16(w,y,u);
    }
    #pragma unroll
    for(uint i=0;i<8;i++){
        out[(bh*t+r+i)*t+c]=pack(s[i]);
        out[(bh*t+r+i+8)*t+c]=pack(u[i]);
    }
}

// Four independent head sums feed a single ordered feature reduction.
// A fully masked row contributes zero to the auxiliary target.
#define TEACHER(T) \
WIDE kernel void teacher_pool##T(global const bf *x,global float *target,uint h,float scale) { \
    uint part=get_sub_group_id(),row=B%T,stop=(row+1)/4; \
    float4 sums[T/128]; \
    _Pragma("unroll") \
    for(uint j=0;j<T/128;j++)sums[j]=0.f; \
    _Pragma("unroll 1") \
    for(uint head=part;head<h;head+=4) { \
        uint base=((B/T*h+head)*T+row)*T; \
        float4 v[T/128]; \
        float hi=-FLT_MAX; \
        _Pragma("unroll") \
        for(uint j=0;j<T/128;j++){ \
            uint c=j*32+L; \
            float4 a=(float4)(-INFINITY); \
            if(c<stop)a=as_float4(convert_uint4(vload4(c,x+base))<<16)*scale; \
            v[j]=a; \
            hi=fmax(hi,fmax(fmax(a.x,a.z),fmax(a.y,a.w))); \
        } \
        hi=sub_group_reduce_max(hi); \
        float terms[T/256]; \
        _Pragma("unroll") \
        for(uint j=0;j<T/256;j++){ \
            float4 a=exp(v[j]-hi),b=exp(v[j+T/256]-hi); \
            v[j]=a;v[j+T/256]=b; \
            terms[j]=fold32(((((((a.x+a.y)+a.z)+a.w)+b.x)+b.y)+b.z)+b.w); \
        } \
        float z=fold_parts(terms,T/256),inv=z==0.f?0.f:1.f/z; \
        _Pragma("unroll") \
        for(uint j=0;j<T/128;j++)sums[j]+=v[j]*inv; \
    } \
    local float4 shared[T]; \
    _Pragma("unroll") \
    for(uint j=0;j<T/128;j++)shared[part*(T/4)+32*j+L]=sums[j]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    for(uint i=get_local_id(0);i<T/4;i+=128){ \
        float4 p=(((shared[i]+shared[i+T/4])+shared[i+T/2])+shared[i+3*T/4])*(1.f/h); \
        target[B*(T/4)+i]=(p.x+p.y)+(p.z+p.w); \
    } \
}
TEACHER(256)
TEACHER(512)
TEACHER(1024)
TEACHER(2048)

// ============================================================================
// BF16 XMX FlashAttention-2 with 32x32 3-State Block-Sparse & Varlen Tile Map:
//   tile_state == 0: entire 32x32 tile masked / future / cross-doc -> skip before global loads!
//   tile_state == 1: partial boundary tile -> evaluate causal / doc_ids / mask per element.
//   tile_state == 2: dense interior tile -> pure XMX DPAS with zero inner-loop mask/doc reads!
// ============================================================================
SIMD __attribute__((reqd_work_group_size(256,1,1)))
kernel void build_flash_tile_mask(
    global const uchar *mask, global const int *doc_ids, global uchar *tile_map,
    uint t, uint n32, uint causal, uint has_mask, uint has_docs) {
    local uint any_valid;
    local uint all_valid;
    uint k_tile = get_group_id(0), q_tile = get_group_id(1), batch = get_group_id(2);
    uint lid = get_local_id(0);
    if (lid == 0) { any_valid = 0u; all_valid = 1u; }
    barrier(CLK_LOCAL_MEM_FENCE);

    uint q0 = q_tile * 32, k0 = k_tile * 32;
    if (causal && k0 > q0 + 31) {
        if (lid == 0) tile_map[((size_t)batch * n32 + q_tile) * n32 + k_tile] = 0;
        return;
    }
    uint loc_any = 0u, loc_all = 1u;
    for (uint idx = lid; idx < 1024; idx += 256) {
        uint qr = q0 + (idx >> 5), kr = k0 + (idx & 31);
        if (qr >= t || kr >= t) {
            loc_all = 0u;
            continue;
        }
        bool v = (!causal || kr <= qr);
        if (v && has_docs) v = (doc_ids[(size_t)batch * t + qr] == doc_ids[(size_t)batch * t + kr]);
        if (v && has_mask) v = (mask[((size_t)batch * t + qr) * t + kr] != 0);
        if (v) loc_any = 1u;
        else loc_all = 0u;
    }
    if (work_group_any(loc_any != 0u) && lid == 0) any_valid = 1u;
    if (!work_group_all(loc_all != 0u) && lid == 0) all_valid = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        uchar st = (any_valid == 0u) ? (uchar)0 : ((all_valid != 0u) ? (uchar)2 : (uchar)1);
        tile_map[((size_t)batch * n32 + q_tile) * n32 + k_tile] = st;
    }
}

#define DEFINE_FLASH_FWD(SUFFIX, MAX_DC, MAX_D, WG_THREADS, Q_TILE, KV_TILE, KV_STEPS) \
SIMD __attribute__((reqd_work_group_size(WG_THREADS,1,1))) \
kernel void flash_attn_fwd##SUFFIX( \
    global const bf *q, global const bf *k, global const bf *v, \
    global const uchar *mask, global const int *doc_ids, global const uchar *tile_map, \
    global bf *out, global float *lse, \
    uint t, uint d, uint h, uint kv, uint n32, float scale, uint causal, uint has_mask, uint has_docs) { \
    const uint STRIDE = (MAX_D) + 8; \
    local ushort slm_q[(Q_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_kv[(KV_TILE) * ((MAX_D) + 8)]; \
    uint q_blk = get_group_id(0) * (Q_TILE); \
    uint bh_id = get_group_id(1); \
    uint batch = bh_id / h, head = bh_id % h, rep = h / kv, kv_head = head / rep; \
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0); \
    uint q_base = q_blk + sg * 8; \
    bool vec8 = ((d & 7u) == 0u); \
    if (vec8) { \
        uint vec_per_row = d >> 3; \
        for (uint v_idx = lid; v_idx < (Q_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
            uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, qr = q_blk + r_loc; \
            ushort8 val = (qr < t) ? vload8(0, q + (((size_t)batch * t + qr) * h + head) * d + c8) : (ushort8)0; \
            vstore8(val, 0, slm_q + r_loc * STRIDE + c8); \
        } \
        if (d < (MAX_D)) { \
            uint pad_cols = (MAX_D) - d; \
            for (uint idx = lid; idx < (Q_TILE) * pad_cols; idx += (WG_THREADS)) \
                slm_q[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
        } \
    } else { \
        for (uint idx = lid; idx < (Q_TILE) * (MAX_D); idx += (WG_THREADS)) { \
            uint r_loc = idx / (MAX_D), qc = idx % (MAX_D), qr = q_blk + r_loc; \
            slm_q[r_loc * STRIDE + qc] = (qr < t && qc < d) ? q[(((size_t)batch * t + qr) * h + head) * d + qc] : 0; \
        } \
    } \
    int doc_q[8]; \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint qr = q_base + r; \
        doc_q[r] = (has_docs && qr < t) ? doc_ids[(size_t)batch * t + qr] : 0; \
    } \
    float m_i[8], l_i[8]; \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.f; } \
    float8 acc[MAX_DC]; \
    _Pragma("unroll") \
    for (uint dc = 0; dc < (MAX_DC); ++dc) acc[dc] = 0.f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint max_k = causal ? min(t, q_blk + (Q_TILE)) : t; \
    uint q32_0 = q_blk >> 5; \
    for (uint kb = 0; kb < max_k; kb += (KV_TILE)) { \
        uint k32 = kb >> 5; \
        uchar tm0 = tile_map[((size_t)batch * n32 + q32_0) * n32 + k32]; \
        uchar tm1 = ((Q_TILE) == 64 && q32_0 + 1 < n32) ? tile_map[((size_t)batch * n32 + q32_0 + 1) * n32 + k32] : tm0; \
        if ((tm0 | tm1) == 0) continue; \
        bool dense_tile = (tm0 == 2 && (((Q_TILE) < 64) || (q32_0 + 1 < n32 && tm1 == 2))); \
        if (vec8) { \
            uint vec_per_row = d >> 3; \
            for (uint v_idx = lid; v_idx < (KV_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
                uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = kb + r_loc; \
                ushort8 val = (kr < t) ? vload8(0, k + (((size_t)batch * t + kr) * kv + kv_head) * d + c8) : (ushort8)0; \
                vstore8(val, 0, slm_kv + r_loc * STRIDE + c8); \
            } \
            if (d < (MAX_D)) { \
                uint pad_cols = (MAX_D) - d; \
                for (uint idx = lid; idx < (KV_TILE) * pad_cols; idx += (WG_THREADS)) \
                    slm_kv[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
            } \
        } else { \
            for (uint idx = lid; idx < (KV_TILE) * (MAX_D); idx += (WG_THREADS)) { \
                uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = kb + r_loc; \
                slm_kv[r_loc * STRIDE + kc] = (kr < t && kc < d) ? k[(((size_t)batch * t + kr) * kv + kv_head) * d + kc] : 0; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        short8 pa_step[KV_STEPS]; \
        float alpha_step[KV_STEPS][8]; \
        _Pragma("unroll") \
        for (uint step = 0; step < (KV_STEPS); ++step) { \
            uint k_sub = step * 16; \
            float8 s = 0.f; \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                uint kd = dc * 16; \
                short8 qa; \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) qa[r] = as_short(slm_q[(sg * 8 + r) * STRIDE + kd + lane]); \
                ushort16 kb_vec; \
                _Pragma("unroll") \
                for (uint p = 0; p < 16; ++p) kb_vec[p] = slm_kv[(k_sub + lane) * STRIDE + kd + p]; \
                s = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb_vec), s); \
            } \
            if (dense_tile) { \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    float sval = s[r] * scale; \
                    float rmax = sub_group_reduce_max(sval); \
                    float m_new = fmax(m_i[r], rmax); \
                    float alpha = (m_i[r] == -INFINITY) ? 0.f : exp(m_i[r] - m_new); \
                    float pval = exp(sval - m_new); \
                    l_i[r] = l_i[r] * alpha + sub_group_reduce_add(pval); \
                    m_i[r] = m_new; \
                    alpha_step[step][r] = alpha; \
                    pa_step[step][r] = as_short(pack(pval)); \
                } \
            } else { \
                uint k_col = kb + k_sub + lane; \
                int doc_k = (has_docs && k_col < t) ? doc_ids[(size_t)batch * t + k_col] : 0; \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    uint q_row = q_base + r; \
                    bool valid = (q_row < t) && (k_col < t) && (!causal || k_col <= q_row); \
                    if (valid && has_docs) valid = (doc_q[r] == doc_k); \
                    if (valid && has_mask) valid = mask[((size_t)batch * t + q_row) * t + k_col] != 0; \
                    float sval = valid ? s[r] * scale : -INFINITY; \
                    float rmax = sub_group_reduce_max(sval); \
                    float m_new = fmax(m_i[r], rmax); \
                    float alpha = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.f : exp(m_i[r] - m_new); \
                    float pval = (m_new == -INFINITY || sval == -INFINITY) ? 0.f : exp(sval - m_new); \
                    l_i[r] = l_i[r] * alpha + sub_group_reduce_add(pval); \
                    m_i[r] = m_new; \
                    alpha_step[step][r] = alpha; \
                    pa_step[step][r] = as_short(pack(pval)); \
                } \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (vec8) { \
            uint vec_per_row = d >> 3; \
            for (uint v_idx = lid; v_idx < (KV_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
                uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, vr = kb + r_loc; \
                ushort8 val = (vr < t) ? vload8(0, v + (((size_t)batch * t + vr) * kv + kv_head) * d + c8) : (ushort8)0; \
                vstore8(val, 0, slm_kv + r_loc * STRIDE + c8); \
            } \
            if (d < (MAX_D)) { \
                uint pad_cols = (MAX_D) - d; \
                for (uint idx = lid; idx < (KV_TILE) * pad_cols; idx += (WG_THREADS)) \
                    slm_kv[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
            } \
        } else { \
            for (uint idx = lid; idx < (KV_TILE) * (MAX_D); idx += (WG_THREADS)) { \
                uint r_loc = idx / (MAX_D), vc = idx % (MAX_D), vr = kb + r_loc; \
                slm_kv[r_loc * STRIDE + vc] = (vr < t && vc < d) ? v[(((size_t)batch * t + vr) * kv + kv_head) * d + vc] : 0; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        _Pragma("unroll") \
        for (uint step = 0; step < (KV_STEPS); ++step) { \
            uint k_sub = step * 16; \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) acc[dc][r] *= alpha_step[step][r]; \
                ushort16 vb_vec; \
                _Pragma("unroll") \
                for (uint p = 0; p < 16; ++p) vb_vec[p] = slm_kv[(k_sub + p) * STRIDE + dc * 16 + lane]; \
                acc[dc] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa_step[step], as_int8(vb_vec), acc[dc]); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint q_row = q_base + r; \
        if (q_row < t) { \
            float inv_l = l_i[r] > 0.f ? 1.f / l_i[r] : 0.f; \
            if (lane == 0) lse[(size_t)bh_id * t + q_row] = l_i[r] > 0.f ? (m_i[r] + log(l_i[r])) : -INFINITY; \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                uint col = dc * 16 + lane; \
                if (col < d) out[(((size_t)batch * t + q_row) * h + head) * d + col] = pack(acc[dc][r] * inv_l); \
            } \
        } \
    } \
}

DEFINE_FLASH_FWD(64, 4, 64, 128, 64, 32, 2)
DEFINE_FLASH_FWD(128, 8, 128, 128, 64, 32, 2)
DEFINE_FLASH_FWD(256, 16, 256, 64, 32, 16, 1)

SIMD kernel void flash_bwd_prep(global const bf *out, global const bf *dout,
                                global float *dsum, uint total_rows, uint t, uint h, uint d) {
    uint row_h = I / 16, lane = L;
    if (row_h >= total_rows * h) return;
    uint row = row_h / h, head = row_h % h, batch = row / t, q_row = row % t;
    size_t base = ((size_t)row * h + head) * d;
    float s = 0.f;
    for (uint c = lane; c < d; c += 16)
        s = fma(wide(out[base + c]), wide(dout[base + c]), s);
    s = sub_group_reduce_add(s);
    if (lane == 0) dsum[((size_t)batch * h + head) * t + q_row] = s;
}

#define DEFINE_FLASH_BWD_DQ(SUFFIX, MAX_DC, MAX_D, WG_THREADS, Q_TILE, KV_TILE, KV_STEPS) \
SIMD __attribute__((reqd_work_group_size(WG_THREADS,1,1))) \
kernel void flash_attn_bwd_dq##SUFFIX( \
    global const bf *q, global const bf *k, global const bf *v, global const bf *dout, \
    global const uchar *mask, global const int *doc_ids, global const uchar *tile_map, \
    global const float *lse, global const float *dsum, \
    global bf *dq, uint t, uint d, uint h, uint kv, uint n32, float scale, uint causal, uint has_mask, uint has_docs) { \
    const uint STRIDE = (MAX_D) + 8; \
    local ushort slm_q[(Q_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_do[(Q_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_kv[(KV_TILE) * ((MAX_D) + 8)]; \
    uint q_blk = get_group_id(0) * (Q_TILE), bh_id = get_group_id(1); \
    uint batch = bh_id / h, head = bh_id % h, kv_head = head / (h / kv); \
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0); \
    uint q_base = q_blk + sg * 8; \
    bool vec8 = ((d & 7u) == 0u); \
    if (vec8) { \
        uint vec_per_row = d >> 3; \
        for (uint v_idx = lid; v_idx < (Q_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
            uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, qr = q_blk + r_loc; \
            size_t off = (((size_t)batch * t + qr) * h + head) * d + c8; \
            vstore8(qr < t ? vload8(0, q + off) : (ushort8)0, 0, slm_q + r_loc * STRIDE + c8); \
            vstore8(qr < t ? vload8(0, dout + off) : (ushort8)0, 0, slm_do + r_loc * STRIDE + c8); \
        } \
        if (d < (MAX_D)) { \
            uint pad_cols = (MAX_D) - d; \
            for (uint idx = lid; idx < (Q_TILE) * pad_cols; idx += (WG_THREADS)) { \
                uint off_s = (idx / pad_cols) * STRIDE + d + (idx % pad_cols); \
                slm_q[off_s] = 0; slm_do[off_s] = 0; \
            } \
        } \
    } else { \
        for (uint idx = lid; idx < (Q_TILE) * (MAX_D); idx += (WG_THREADS)) { \
            uint r_loc = idx / (MAX_D), qc = idx % (MAX_D), qr = q_blk + r_loc; \
            size_t off = (((size_t)batch * t + qr) * h + head) * d + qc; \
            slm_q[r_loc * STRIDE + qc] = (qr < t && qc < d) ? q[off] : 0; \
            slm_do[r_loc * STRIDE + qc] = (qr < t && qc < d) ? dout[off] : 0; \
        } \
    } \
    float lse_r[8], dsum_r[8]; \
    int doc_q[8]; \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint qr = q_base + r; \
        lse_r[r] = qr < t ? lse[(size_t)bh_id * t + qr] : -INFINITY; \
        dsum_r[r] = qr < t ? dsum[(size_t)bh_id * t + qr] : 0.f; \
        doc_q[r] = (has_docs && qr < t) ? doc_ids[(size_t)batch * t + qr] : 0; \
    } \
    float8 dq_acc[MAX_DC]; \
    _Pragma("unroll") \
    for (uint dc = 0; dc < (MAX_DC); ++dc) dq_acc[dc] = 0.f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint max_k = causal ? min(t, q_blk + (Q_TILE)) : t; \
    uint q32_0 = q_blk >> 5; \
    for (uint kb = 0; kb < max_k; kb += (KV_TILE)) { \
        uint k32 = kb >> 5; \
        uchar tm0 = tile_map[((size_t)batch * n32 + q32_0) * n32 + k32]; \
        uchar tm1 = ((Q_TILE) == 64 && q32_0 + 1 < n32) ? tile_map[((size_t)batch * n32 + q32_0 + 1) * n32 + k32] : tm0; \
        if ((tm0 | tm1) == 0) continue; \
        bool dense_tile = (tm0 == 2 && (((Q_TILE) < 64) || (q32_0 + 1 < n32 && tm1 == 2))); \
        if (vec8) { \
            uint vec_per_row = d >> 3; \
            for (uint v_idx = lid; v_idx < (KV_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
                uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = kb + r_loc; \
                vstore8(kr < t ? vload8(0, v + (((size_t)batch * t + kr) * kv + kv_head) * d + c8) : (ushort8)0, \
                        0, slm_kv + r_loc * STRIDE + c8); \
            } \
            if (d < (MAX_D)) { \
                uint pad_cols = (MAX_D) - d; \
                for (uint idx = lid; idx < (KV_TILE) * pad_cols; idx += (WG_THREADS)) \
                    slm_kv[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
            } \
        } else { \
            for (uint idx = lid; idx < (KV_TILE) * (MAX_D); idx += (WG_THREADS)) { \
                uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = kb + r_loc; \
                slm_kv[r_loc * STRIDE + kc] = (kr < t && kc < d) ? v[(((size_t)batch * t + kr) * kv + kv_head) * d + kc] : 0; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float8 dp_step[KV_STEPS]; \
        _Pragma("unroll") \
        for (uint step = 0; step < (KV_STEPS); ++step) { \
            uint k_sub = step * 16; \
            float8 dp = 0.f; \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                uint kd = dc * 16; \
                short8 doa; \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) doa[r] = as_short(slm_do[(sg * 8 + r) * STRIDE + kd + lane]); \
                ushort16 vb; \
                _Pragma("unroll") \
                for (uint p = 0; p < 16; ++p) vb[p] = slm_kv[(k_sub + lane) * STRIDE + kd + p]; \
                dp = intel_sub_group_bf16_bf16_matrix_mad_k16(doa, as_int8(vb), dp); \
            } \
            dp_step[step] = dp; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (vec8) { \
            uint vec_per_row = d >> 3; \
            for (uint v_idx = lid; v_idx < (KV_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
                uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = kb + r_loc; \
                vstore8(kr < t ? vload8(0, k + (((size_t)batch * t + kr) * kv + kv_head) * d + c8) : (ushort8)0, \
                        0, slm_kv + r_loc * STRIDE + c8); \
            } \
            if (d < (MAX_D)) { \
                uint pad_cols = (MAX_D) - d; \
                for (uint idx = lid; idx < (KV_TILE) * pad_cols; idx += (WG_THREADS)) \
                    slm_kv[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
            } \
        } else { \
            for (uint idx = lid; idx < (KV_TILE) * (MAX_D); idx += (WG_THREADS)) { \
                uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = kb + r_loc; \
                slm_kv[r_loc * STRIDE + kc] = (kr < t && kc < d) ? k[(((size_t)batch * t + kr) * kv + kv_head) * d + kc] : 0; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        _Pragma("unroll") \
        for (uint step = 0; step < (KV_STEPS); ++step) { \
            uint k_sub = step * 16; \
            float8 s = 0.f; \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                uint kd = dc * 16; \
                short8 qa; \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) qa[r] = as_short(slm_q[(sg * 8 + r) * STRIDE + kd + lane]); \
                ushort16 kb_vec; \
                _Pragma("unroll") \
                for (uint p = 0; p < 16; ++p) kb_vec[p] = slm_kv[(k_sub + lane) * STRIDE + kd + p]; \
                s = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb_vec), s); \
            } \
            short8 ds_a; \
            if (dense_tile) { \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    float pval = (lse_r[r] > -1.e30f) ? exp(s[r] * scale - lse_r[r]) : 0.f; \
                    ds_a[r] = as_short(pack(pval * (dp_step[step][r] - dsum_r[r]) * scale)); \
                } \
            } else { \
                uint k_col = kb + k_sub + lane; \
                int doc_k = (has_docs && k_col < t) ? doc_ids[(size_t)batch * t + k_col] : 0; \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    uint q_row = q_base + r; \
                    bool valid = (q_row < t) && (k_col < t) && (!causal || k_col <= q_row); \
                    if (valid && has_docs) valid = (doc_q[r] == doc_k); \
                    if (valid && has_mask) valid = mask[((size_t)batch * t + q_row) * t + k_col] != 0; \
                    float pval = (valid && lse_r[r] > -1.e30f) ? exp(s[r] * scale - lse_r[r]) : 0.f; \
                    ds_a[r] = as_short(pack(pval * (dp_step[step][r] - dsum_r[r]) * scale)); \
                } \
            } \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                ushort16 kb_col; \
                _Pragma("unroll") \
                for (uint p = 0; p < 16; ++p) kb_col[p] = slm_kv[(k_sub + p) * STRIDE + dc * 16 + lane]; \
                dq_acc[dc] = intel_sub_group_bf16_bf16_matrix_mad_k16(ds_a, as_int8(kb_col), dq_acc[dc]); \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint q_row = q_base + r; \
        if (q_row < t) { \
            _Pragma("unroll") \
            for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                uint col = dc * 16 + lane; \
                if (col < d) dq[(((size_t)batch * t + q_row) * h + head) * d + col] = pack(dq_acc[dc][r]); \
            } \
        } \
    } \
}

DEFINE_FLASH_BWD_DQ(64, 4, 64, 128, 64, 32, 2)
DEFINE_FLASH_BWD_DQ(128, 8, 128, 128, 64, 32, 2)
DEFINE_FLASH_BWD_DQ(256, 16, 256, 64, 32, 16, 1)

#define DEFINE_FLASH_BWD_DKV(SUFFIX, MAX_DC, MAX_D, WG_THREADS, KV_TILE, Q_TILE, Q_STEPS) \
SIMD __attribute__((reqd_work_group_size(WG_THREADS,1,1))) \
kernel void flash_attn_bwd_dkv##SUFFIX( \
    global const bf *q, global const bf *k, global const bf *v, global const bf *dout, \
    global const uchar *mask, global const int *doc_ids, global const uchar *tile_map, \
    global const float *lse, global const float *dsum, \
    global void *dk_out, global void *dv_out, uint t, uint d, uint h, uint kv, uint n32, \
    float scale, uint causal, uint has_mask, uint has_docs, uint write_dk, uint write_dv, \
    uint parallel_gqa, uint total_kv_elems) { \
    const uint STRIDE = (MAX_D) + 8; \
    local ushort slm_k[(KV_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_v[(KV_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_qo[(Q_TILE) * ((MAX_D) + 8)]; \
    local ushort slm_q2[(Q_TILE) * ((MAX_D) + 8)]; \
    uint k_blk = get_group_id(0) * (KV_TILE), g1 = get_group_id(1); \
    uint rep = h / kv; \
    uint batch = parallel_gqa ? (g1 / h) : (g1 / kv); \
    uint kv_head = parallel_gqa ? ((g1 % h) / rep) : (g1 % kv); \
    uint rh_begin = parallel_gqa ? ((g1 % h) % rep) : 0; \
    uint rh_end = parallel_gqa ? (rh_begin + 1) : rep; \
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0); \
    uint k_base = k_blk + sg * 8; \
    bool vec8 = ((d & 7u) == 0u); \
    if (vec8) { \
        uint vec_per_row = d >> 3; \
        for (uint v_idx = lid; v_idx < (KV_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
            uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = k_blk + r_loc; \
            size_t off = (((size_t)batch * t + kr) * kv + kv_head) * d + c8; \
            vstore8(kr < t ? vload8(0, k + off) : (ushort8)0, 0, slm_k + r_loc * STRIDE + c8); \
            vstore8(kr < t ? vload8(0, v + off) : (ushort8)0, 0, slm_v + r_loc * STRIDE + c8); \
        } \
        if (d < (MAX_D)) { \
            uint pad_cols = (MAX_D) - d; \
            for (uint idx = lid; idx < (KV_TILE) * pad_cols; idx += (WG_THREADS)) { \
                uint off_s = (idx / pad_cols) * STRIDE + d + (idx % pad_cols); \
                slm_k[off_s] = 0; slm_v[off_s] = 0; \
            } \
        } \
    } else { \
        for (uint idx = lid; idx < (KV_TILE) * (MAX_D); idx += (WG_THREADS)) { \
            uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = k_blk + r_loc; \
            size_t off = (((size_t)batch * t + kr) * kv + kv_head) * d + kc; \
            slm_k[r_loc * STRIDE + kc] = (kr < t && kc < d) ? k[off] : 0; \
            slm_v[r_loc * STRIDE + kc] = (kr < t && kc < d) ? v[off] : 0; \
        } \
    } \
    int doc_k[8]; \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint kr = k_base + r; \
        doc_k[r] = (has_docs && kr < t) ? doc_ids[(size_t)batch * t + kr] : 0; \
    } \
    float8 dk_acc[MAX_DC], dv_acc[MAX_DC]; \
    _Pragma("unroll") \
    for (uint dc = 0; dc < (MAX_DC); ++dc) { dk_acc[dc] = 0.f; dv_acc[dc] = 0.f; } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint q_start = causal ? (k_blk & ~((Q_TILE) - 1u)) : 0; \
    uint k32_0 = k_blk >> 5; \
    for (uint rh = rh_begin; rh < rh_end; ++rh) { \
        uint head = kv_head * rep + rh, bh_id = batch * h + head; \
        for (uint qb = q_start; qb < t; qb += (Q_TILE)) { \
            uint q32 = qb >> 5; \
            uchar tm0 = tile_map[((size_t)batch * n32 + q32) * n32 + k32_0]; \
            uchar tm1 = ((KV_TILE) == 64 && k32_0 + 1 < n32) ? tile_map[((size_t)batch * n32 + q32) * n32 + k32_0 + 1] : tm0; \
            if ((tm0 | tm1) == 0) continue; \
            bool dense_tile = (tm0 == 2 && (((KV_TILE) < 64) || (k32_0 + 1 < n32 && tm1 == 2))); \
            if (vec8) { \
                uint vec_per_row = d >> 3; \
                for (uint v_idx = lid; v_idx < (Q_TILE) * vec_per_row; v_idx += (WG_THREADS)) { \
                    uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, qr = qb + r_loc; \
                    size_t off = (((size_t)batch * t + qr) * h + head) * d + c8; \
                    vstore8(qr < t ? vload8(0, dout + off) : (ushort8)0, 0, slm_qo + r_loc * STRIDE + c8); \
                    vstore8(qr < t ? vload8(0, q + off) : (ushort8)0, 0, slm_q2 + r_loc * STRIDE + c8); \
                } \
                if (d < (MAX_D)) { \
                    uint pad_cols = (MAX_D) - d; \
                    for (uint idx = lid; idx < (Q_TILE) * pad_cols; idx += (WG_THREADS)) { \
                        uint off_s = (idx / pad_cols) * STRIDE + d + (idx % pad_cols); \
                        slm_qo[off_s] = 0; slm_q2[off_s] = 0; \
                    } \
                } \
            } else { \
                for (uint idx = lid; idx < (Q_TILE) * (MAX_D); idx += (WG_THREADS)) { \
                    uint r_loc = idx / (MAX_D), qc = idx % (MAX_D), qr = qb + r_loc; \
                    size_t off = (((size_t)batch * t + qr) * h + head) * d + qc; \
                    slm_qo[r_loc * STRIDE + qc] = (qr < t && qc < d) ? dout[off] : 0; \
                    slm_q2[r_loc * STRIDE + qc] = (qr < t && qc < d) ? q[off] : 0; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll") \
            for (uint step = 0; step < (Q_STEPS); ++step) { \
                uint q_sub = step * 16; \
                uint q_col = qb + q_sub + lane; \
                float lse_q = q_col < t ? lse[(size_t)bh_id * t + q_col] : -INFINITY; \
                float dsum_q = q_col < t ? dsum[(size_t)bh_id * t + q_col] : 0.f; \
                float8 dpt = 0.f, st = 0.f; \
                _Pragma("unroll") \
                for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                    uint kd = dc * 16; \
                    short8 va, ka; \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) { \
                        va[r] = as_short(slm_v[(sg * 8 + r) * STRIDE + kd + lane]); \
                        ka[r] = as_short(slm_k[(sg * 8 + r) * STRIDE + kd + lane]); \
                    } \
                    ushort16 dob, qb_vec; \
                    _Pragma("unroll") \
                    for (uint p = 0; p < 16; ++p) { \
                        dob[p] = slm_qo[(q_sub + lane) * STRIDE + kd + p]; \
                        qb_vec[p] = slm_q2[(q_sub + lane) * STRIDE + kd + p]; \
                    } \
                    dpt = intel_sub_group_bf16_bf16_matrix_mad_k16(va, as_int8(dob), dpt); \
                    st = intel_sub_group_bf16_bf16_matrix_mad_k16(ka, as_int8(qb_vec), st); \
                } \
                short8 pt_a, dst_a; \
                if (dense_tile) { \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) { \
                        float pval = (lse_q > -1.e30f) ? exp(st[r] * scale - lse_q) : 0.f; \
                        pt_a[r] = as_short(pack(pval)); \
                        dst_a[r] = as_short(pack(pval * (dpt[r] - dsum_q) * scale)); \
                    } \
                } else { \
                    int doc_q = (has_docs && q_col < t) ? doc_ids[(size_t)batch * t + q_col] : 0; \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) { \
                        uint k_row = k_base + r; \
                        bool valid = (k_row < t) && (q_col < t) && (!causal || k_row <= q_col); \
                        if (valid && has_docs) valid = (doc_k[r] == doc_q); \
                        if (valid && has_mask) valid = mask[((size_t)batch * t + q_col) * t + k_row] != 0; \
                        float pval = (valid && lse_q > -1.e30f) ? exp(st[r] * scale - lse_q) : 0.f; \
                        pt_a[r] = as_short(pack(pval)); \
                        dst_a[r] = as_short(pack(pval * (dpt[r] - dsum_q) * scale)); \
                    } \
                } \
                if (write_dv) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        ushort16 do_col; \
                        _Pragma("unroll") \
                        for (uint p = 0; p < 16; ++p) do_col[p] = slm_qo[(q_sub + p) * STRIDE + dc * 16 + lane]; \
                        dv_acc[dc] = intel_sub_group_bf16_bf16_matrix_mad_k16(pt_a, as_int8(do_col), dv_acc[dc]); \
                    } \
                } \
                if (write_dk) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        ushort16 q_cols; \
                        _Pragma("unroll") \
                        for (uint p = 0; p < 16; ++p) q_cols[p] = slm_q2[(q_sub + p) * STRIDE + dc * 16 + lane]; \
                        dk_acc[dc] = intel_sub_group_bf16_bf16_matrix_mad_k16(dst_a, as_int8(q_cols), dk_acc[dc]); \
                    } \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } \
    _Pragma("unroll") \
    for (uint r = 0; r < 8; ++r) { \
        uint k_row = k_base + r; \
        if (k_row < t) { \
            size_t base = (((size_t)batch * t + k_row) * kv + kv_head) * d; \
            if (parallel_gqa) { \
                size_t plane_off = (size_t)rh_begin * total_kv_elems + base; \
                global float *dk_f = (global float*)dk_out; \
                global float *dv_f = (global float*)dv_out; \
                if (write_dk) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        uint col = dc * 16 + lane; \
                        if (col < d) dk_f[plane_off + col] = dk_acc[dc][r]; \
                    } \
                } \
                if (write_dv) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        uint col = dc * 16 + lane; \
                        if (col < d) dv_f[plane_off + col] = dv_acc[dc][r]; \
                    } \
                } \
            } else { \
                global bf *dk_b = (global bf*)dk_out; \
                global bf *dv_b = (global bf*)dv_out; \
                if (write_dk) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        uint col = dc * 16 + lane; \
                        if (col < d) dk_b[base + col] = pack(dk_acc[dc][r]); \
                    } \
                } \
                if (write_dv) { \
                    _Pragma("unroll") \
                    for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                        uint col = dc * 16 + lane; \
                        if (col < d) dv_b[base + col] = pack(dv_acc[dc][r]); \
                    } \
                } \
            } \
        } \
    } \
}

DEFINE_FLASH_BWD_DKV(64, 4, 64, 128, 64, 32, 2)
DEFINE_FLASH_BWD_DKV(128, 8, 128, 128, 64, 32, 2)
DEFINE_FLASH_BWD_DKV(256, 16, 256, 64, 32, 16, 1)

// General streaming online-softmax fallback for arbitrary head_width (non-multiple of 16 or > 256).
SIMD kernel void flash_attn_fwd_general(
    global const bf *q, global const bf *k, global const bf *v,
    global const uchar *mask, global bf *out, global float *lse,
    uint t, uint d, uint h, uint kv, float scale, uint causal, uint has_mask) {
    uint q_row = get_group_id(0), bh_id = get_group_id(1), lane = L;
    if (q_row >= t) return;
    uint batch = bh_id / h, head = bh_id % h, kv_head = head / (h / kv);
    global const bf *q_ptr = q + ((batch * t + q_row) * h + head) * d;
    uint max_k = causal ? (q_row + 1) : t;
    float m_i = -INFINITY, l_i = 0.f;
    for (uint kr = 0; kr < max_k; ++kr) {
        if (has_mask && mask[(batch * t + q_row) * t + kr] == 0) continue;
        global const bf *k_ptr = k + ((batch * t + kr) * kv + kv_head) * d;
        float dot = 0.f;
        for (uint c = lane; c < d; c += 16) dot = fma(wide(q_ptr[c]), wide(k_ptr[c]), dot);
        float sval = sub_group_reduce_add(dot) * scale;
        float m_new = fmax(m_i, sval);
        float alpha = m_i == -INFINITY ? 0.f : exp(m_i - m_new);
        float p = exp(sval - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
    }
    float row_lse = l_i > 0.f ? (m_i + log(l_i)) : -INFINITY;
    if (lane == 0) lse[bh_id * t + q_row] = row_lse;
    global bf *o_ptr = out + ((batch * t + q_row) * h + head) * d;
    for (uint c = lane; c < d; c += 16) {
        float acc = 0.f;
        if (l_i > 0.f) {
            for (uint kr = 0; kr < max_k; ++kr) {
                if (has_mask && mask[(batch * t + q_row) * t + kr] == 0) continue;
                global const bf *k_ptr = k + ((batch * t + kr) * kv + kv_head) * d;
                float dot = 0.f;
                for (uint j = 0; j < d; ++j) dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
                float p = exp(dot * scale - row_lse);
                acc = fma(bfround(p), wide(v[((batch * t + kr) * kv + kv_head) * d + c]), acc);
            }
        }
        o_ptr[c] = pack(acc);
    }
}

SIMD kernel void flash_attn_bwd_dq_general(
    global const bf *q, global const bf *k, global const bf *v, global const bf *dout,
    global const uchar *mask, global const float *lse, global const float *dsum,
    global bf *dq, uint t, uint d, uint h, uint kv, float scale, uint causal, uint has_mask) {
    uint q_row = get_group_id(0), bh_id = get_group_id(1), lane = L;
    if (q_row >= t) return;
    uint batch = bh_id / h, head = bh_id % h, kv_head = head / (h / kv);
    global const bf *q_ptr = q + ((batch * t + q_row) * h + head) * d;
    global const bf *do_ptr = dout + ((batch * t + q_row) * h + head) * d;
    float row_lse = lse[bh_id * t + q_row], row_dsum = dsum[bh_id * t + q_row];
    uint max_k = causal ? (q_row + 1) : t;
    for (uint c = lane; c < d; c += 16) {
        float acc = 0.f;
        if (row_lse > -1.e30f) {
            for (uint kr = 0; kr < max_k; ++kr) {
                if (has_mask && mask[(batch * t + q_row) * t + kr] == 0) continue;
                global const bf *k_ptr = k + ((batch * t + kr) * kv + kv_head) * d;
                global const bf *v_ptr = v + ((batch * t + kr) * kv + kv_head) * d;
                float dot = 0.f, dp = 0.f;
                for (uint j = 0; j < d; ++j) {
                    dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
                    dp = fma(wide(do_ptr[j]), wide(v_ptr[j]), dp);
                }
                float p = exp(dot * scale - row_lse);
                float ds = bfround(p * (dp - row_dsum) * scale);
                acc = fma(ds, wide(k_ptr[c]), acc);
            }
        }
        dq[((batch * t + q_row) * h + head) * d + c] = pack(acc);
    }
}

SIMD kernel void flash_attn_bwd_dkv_general(
    global const bf *q, global const bf *k, global const bf *v, global const bf *dout,
    global const uchar *mask, global const float *lse, global const float *dsum,
    global bf *dk, global bf *dv, uint t, uint d, uint h, uint kv,
    float scale, uint causal, uint has_mask, uint write_dk, uint write_dv) {
    uint k_row = get_group_id(0), bkv = get_group_id(1), lane = L;
    if (k_row >= t) return;
    uint batch = bkv / kv, kv_head = bkv % kv, rep = h / kv;
    global const bf *k_ptr = k + ((batch * t + k_row) * kv + kv_head) * d;
    global const bf *v_ptr = v + ((batch * t + k_row) * kv + kv_head) * d;
    uint q_start = causal ? k_row : 0;
    for (uint c = lane; c < d; c += 16) {
        float dk_s = 0.f, dv_s = 0.f;
        for (uint rh = 0; rh < rep; ++rh) {
            uint head = kv_head * rep + rh, bh_id = batch * h + head;
            for (uint qr = q_start; qr < t; ++qr) {
                if (has_mask && mask[(batch * t + qr) * t + k_row] == 0) continue;
                float row_lse = lse[bh_id * t + qr];
                if (row_lse <= -1.e30f) continue;
                float row_dsum = dsum[bh_id * t + qr];
                global const bf *q_ptr = q + ((batch * t + qr) * h + head) * d;
                global const bf *do_ptr = dout + ((batch * t + qr) * h + head) * d;
                float dot = 0.f, dp = 0.f;
                for (uint j = 0; j < d; ++j) {
                    dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
                    dp = fma(wide(do_ptr[j]), wide(v_ptr[j]), dp);
                }
                float p = exp(dot * scale - row_lse);
                float ds = bfround(p * (dp - row_dsum) * scale);
                if (write_dv) dv_s = fma(bfround(p), wide(do_ptr[c]), dv_s);
                if (write_dk) dk_s = fma(ds, wide(q_ptr[c]), dk_s);
            }
        }
        uint base = ((batch * t + k_row) * kv + kv_head) * d + c;
        if (write_dk) dk[base] = pack(dk_s);
        if (write_dv) dv[base] = pack(dv_s);
    }
}

// ============================================================================
// Generalized O(T * g) Sparse Attention Indexer (arbitrary T including 4K/8K+
// & non-power-of-two, arbitrary compression f >= 1, arbitrary head widths d, w).
// ============================================================================
SIMD __attribute__((reqd_work_group_size(64,1,1)))
kernel void index_teacher_general(
    global const bf *q, global const bf *k, global float *target,
    uint t, uint h, uint kv, uint d, uint f, float normal) {
    local float l_red[4];
    uint row = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = L;
    uint batch = row / t, q_t = row % t, g = t / f, valid_g = (q_t + 1) / f, valid_t = valid_g * f;
    global float *tgt_row = target + (size_t)row * g;
    for (uint c = lid; c < g; c += 64) tgt_row[c] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (valid_g == 0) return;
    uint rep = h / kv;
    float inv_h = 1.f / (float)h;
    for (uint head = 0; head < h; ++head) {
        uint kv_h = head / rep;
        global const bf *q_ptr = q + (((size_t)batch * t + q_t) * h + head) * d;
        float m_local = -INFINITY;
        for (uint kt = lid; kt < valid_t; kt += 64) {
            global const bf *k_ptr = k + (((size_t)batch * t + kt) * kv + kv_h) * d;
            float dot = 0.f;
            for (uint j = 0; j < d; ++j) dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
            m_local = fmax(m_local, bfround(dot) * normal);
        }
        float sg_m = sub_group_reduce_max(m_local);
        if (lane == 0) l_red[sg] = sg_m;
        barrier(CLK_LOCAL_MEM_FENCE);
        float row_max = sub_group_reduce_max(lane < 4 ? l_red[lane] : -INFINITY);
        barrier(CLK_LOCAL_MEM_FENCE);

        float s_local = 0.f;
        for (uint kt = lid; kt < valid_t; kt += 64) {
            global const bf *k_ptr = k + (((size_t)batch * t + kt) * kv + kv_h) * d;
            float dot = 0.f;
            for (uint j = 0; j < d; ++j) dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
            s_local += exp(bfround(dot) * normal - row_max);
        }
        float sg_s = sub_group_reduce_add(s_local);
        if (lane == 0) l_red[sg] = sg_s;
        barrier(CLK_LOCAL_MEM_FENCE);
        float row_sum = sub_group_reduce_add(lane < 4 ? l_red[lane] : 0.f);
        float inv_z = row_sum > 0.f ? (inv_h / row_sum) : 0.f;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint cg = lid; cg < valid_g; cg += 64) {
            float grp_p = 0.f;
            for (uint sub = 0; sub < f; ++sub) {
                uint kt = cg * f + sub;
                global const bf *k_ptr = k + (((size_t)batch * t + kt) * kv + kv_h) * d;
                float dot = 0.f;
                for (uint j = 0; j < d; ++j) dot = fma(wide(q_ptr[j]), wide(k_ptr[j]), dot);
                grp_p += exp(bfround(dot) * normal - row_max) * inv_z;
            }
            tgt_row[cg] += grp_p;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

SIMD kernel void index_dots_general(
    global const bf *iq, global const bf *ik, global float *dots,
    uint total_items, uint t, uint g, uint ih, uint w) {
    size_t idx = get_global_id(0);
    if (idx >= total_items) return;
    size_t cg = idx % g, tmp = idx / g, head = tmp % ih, row = tmp / ih;
    uint batch = (uint)(row / t);
    global const bf *q_ptr = iq + (row * ih + head) * w;
    global const bf *k_ptr = ik + ((size_t)batch * g + cg) * w;
    float s = 0.f;
    for (uint j = 0; j < w; ++j) s = fma(wide(q_ptr[j]), wide(k_ptr[j]), s);
    dots[idx] = s;
}

// XMX DPAS 128-thread online-softmax teacher pooling for arbitrary T, f >= 1, and D <= 128.
#define DEFINE_INDEX_TEACHER_XMX(SUFFIX, MAX_DC, MAX_D) \
SIMD __attribute__((reqd_work_group_size(128,1,1))) \
kernel void index_teacher_xmx##SUFFIX( \
    global const bf *q, global const bf *k, global float *target, \
    uint t, uint h, uint kv, uint d, uint f, float normal, uint split_heads, uint total_groups) { \
    const uint STRIDE = (MAX_D) + 8; \
    local ushort slm_q[64 * ((MAX_D) + 8)]; \
    local ushort slm_k[32 * ((MAX_D) + 8)]; \
    local float slm_p[8 * 8 * 16]; \
    uint q_blk = get_group_id(0) * 64, g1 = get_group_id(1); \
    uint batch = split_heads ? (g1 / h) : g1; \
    uint h_begin = split_heads ? (g1 % h) : 0u; \
    uint h_end = split_heads ? (h_begin + 1u) : h; \
    uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0); \
    uint q_base = q_blk + sg * 8, g = t / f, rep = h / kv; \
    float inv_h = 1.f / (float)h; \
    bool vec8 = ((d & 7u) == 0u); \
    global float *t_plane = target + (split_heads ? ((size_t)h_begin * total_groups) : (size_t)0); \
    for (uint r_loc = 0; r_loc < 64; ++r_loc) { \
        uint qr = q_blk + r_loc; \
        if (qr < t) { \
            global float *trow = t_plane + ((size_t)batch * t + qr) * g; \
            for (uint c = lid; c < g; c += 128) trow[c] = 0.f; \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    uint max_qr = min(t, q_blk + 64u); \
    uint max_vt = (max_qr / f) * f; \
    if (max_vt == 0) return; \
    for (uint head = h_begin; head < h_end; ++head) { \
        uint kv_head = head / rep; \
        if (vec8) { \
            uint vec_per_row = d >> 3; \
            for (uint v_idx = lid; v_idx < 64 * vec_per_row; v_idx += 128) { \
                uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, qr = q_blk + r_loc; \
                vstore8(qr < t ? vload8(0, q + (((size_t)batch * t + qr) * h + head) * d + c8) : (ushort8)0, \
                        0, slm_q + r_loc * STRIDE + c8); \
            } \
            if (d < (MAX_D)) { \
                uint pad_cols = (MAX_D) - d; \
                for (uint idx = lid; idx < 64 * pad_cols; idx += 128) \
                    slm_q[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
            } \
        } else { \
            for (uint idx = lid; idx < 64 * (MAX_D); idx += 128) { \
                uint r_loc = idx / (MAX_D), qc = idx % (MAX_D), qr = q_blk + r_loc; \
                slm_q[r_loc * STRIDE + qc] = (qr < t && qc < d) ? q[(((size_t)batch * t + qr) * h + head) * d + qc] : 0; \
            } \
        } \
        float m_i[8], l_i[8], lse[8]; \
        _Pragma("unroll") \
        for (uint r = 0; r < 8; ++r) { m_i[r] = -INFINITY; l_i[r] = 0.f; } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        for (uint kb = 0; kb < max_vt; kb += 32) { \
            if (vec8) { \
                uint vec_per_row = d >> 3; \
                for (uint v_idx = lid; v_idx < 32 * vec_per_row; v_idx += 128) { \
                    uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = kb + r_loc; \
                    vstore8(kr < max_vt ? vload8(0, k + (((size_t)batch * t + kr) * kv + kv_head) * d + c8) : (ushort8)0, \
                            0, slm_k + r_loc * STRIDE + c8); \
                } \
                if (d < (MAX_D)) { \
                    uint pad_cols = (MAX_D) - d; \
                    for (uint idx = lid; idx < 32 * pad_cols; idx += 128) \
                        slm_k[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
                } \
            } else { \
                for (uint idx = lid; idx < 32 * (MAX_D); idx += 128) { \
                    uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = kb + r_loc; \
                    slm_k[r_loc * STRIDE + kc] = (kr < max_vt && kc < d) ? k[(((size_t)batch * t + kr) * kv + kv_head) * d + kc] : 0; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll") \
            for (uint step = 0; step < 2; ++step) { \
                uint k_sub = step * 16, k_col = kb + k_sub + lane; \
                float8 s = 0.f; \
                _Pragma("unroll") \
                for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                    uint kd = dc * 16; \
                    short8 qa; \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) qa[r] = as_short(slm_q[(sg * 8 + r) * STRIDE + kd + lane]); \
                    ushort16 kb_vec; \
                    _Pragma("unroll") \
                    for (uint p = 0; p < 16; ++p) kb_vec[p] = slm_k[(k_sub + lane) * STRIDE + kd + p]; \
                    s = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb_vec), s); \
                } \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    uint qr = q_base + r, vt = ((qr + 1) / f) * f; \
                    float sval = (qr < t && k_col < vt) ? (bfround(s[r]) * normal) : -INFINITY; \
                    float rmax = sub_group_reduce_max(sval); \
                    float m_new = fmax(m_i[r], rmax); \
                    float alpha = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.f : exp(m_i[r] - m_new); \
                    float pval = (m_new == -INFINITY || sval == -INFINITY) ? 0.f : exp(sval - m_new); \
                    l_i[r] = l_i[r] * alpha + sub_group_reduce_add(pval); \
                    m_i[r] = m_new; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
        _Pragma("unroll") \
        for (uint r = 0; r < 8; ++r) \
            lse[r] = (l_i[r] > 0.f) ? (m_i[r] + log(l_i[r])) : -INFINITY; \
        for (uint kb = 0; kb < max_vt; kb += 32) { \
            if (vec8) { \
                uint vec_per_row = d >> 3; \
                for (uint v_idx = lid; v_idx < 32 * vec_per_row; v_idx += 128) { \
                    uint r_loc = v_idx / vec_per_row, c8 = (v_idx % vec_per_row) * 8, kr = kb + r_loc; \
                    vstore8(kr < max_vt ? vload8(0, k + (((size_t)batch * t + kr) * kv + kv_head) * d + c8) : (ushort8)0, \
                            0, slm_k + r_loc * STRIDE + c8); \
                } \
                if (d < (MAX_D)) { \
                    uint pad_cols = (MAX_D) - d; \
                    for (uint idx = lid; idx < 32 * pad_cols; idx += 128) \
                        slm_k[(idx / pad_cols) * STRIDE + d + (idx % pad_cols)] = 0; \
                } \
            } else { \
                for (uint idx = lid; idx < 32 * (MAX_D); idx += 128) { \
                    uint r_loc = idx / (MAX_D), kc = idx % (MAX_D), kr = kb + r_loc; \
                    slm_k[r_loc * STRIDE + kc] = (kr < max_vt && kc < d) ? k[(((size_t)batch * t + kr) * kv + kv_head) * d + kc] : 0; \
                } \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
            _Pragma("unroll") \
            for (uint step = 0; step < 2; ++step) { \
                uint k_sub = step * 16, k0 = kb + k_sub, k_col = k0 + lane; \
                float8 s = 0.f; \
                _Pragma("unroll") \
                for (uint dc = 0; dc < (MAX_DC); ++dc) { \
                    uint kd = dc * 16; \
                    short8 qa; \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) qa[r] = as_short(slm_q[(sg * 8 + r) * STRIDE + kd + lane]); \
                    ushort16 kb_vec; \
                    _Pragma("unroll") \
                    for (uint p = 0; p < 16; ++p) kb_vec[p] = slm_k[(k_sub + lane) * STRIDE + kd + p]; \
                    s = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb_vec), s); \
                } \
                uint cg = k_col / f; \
                bool leader = (lane == 0u) || (((k0 + lane - 1u) / f) != cg); \
                _Pragma("unroll") \
                for (uint r = 0; r < 8; ++r) { \
                    uint qr = q_base + r, vt = ((qr + 1) / f) * f; \
                    slm_p[(sg * 8 + r) * 16 + lane] = (qr < t && k_col < vt && lse[r] > -1.e30f) \
                        ? (exp(bfround(s[r]) * normal - lse[r]) * inv_h) : 0.f; \
                } \
                sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
                if (leader) { \
                    uint j_end = lane + 1u; \
                    while (j_end < 16u && ((k0 + j_end) / f) == cg) ++j_end; \
                    _Pragma("unroll") \
                    for (uint r = 0; r < 8; ++r) { \
                        uint qr = q_base + r, vt = ((qr + 1) / f) * f; \
                        if (qr < t && k_col < vt) { \
                            float grp_sum = 0.f; \
                            for (uint j = lane; j < j_end; ++j) \
                                grp_sum += slm_p[(sg * 8 + r) * 16 + j]; \
                            t_plane[((size_t)batch * t + qr) * g + cg] += grp_sum; \
                        } \
                    } \
                } \
                sub_group_barrier(CLK_LOCAL_MEM_FENCE); \
            } \
            barrier(CLK_LOCAL_MEM_FENCE); \
        } \
    } \
}

DEFINE_INDEX_TEACHER_XMX(64, 4, 64)
DEFINE_INDEX_TEACHER_XMX(128, 8, 128)

// 128-thread SLM-tiled XMX DPAS batched NT dot-product [batch, M=t*ih, K=w] x [batch, N=g, K=w]^T -> FP32 dots
SIMD __attribute__((reqd_work_group_size(128,1,1)))
kernel void index_dots_xmx(
    global const bf *iq, global const bf *ik, global float *dots,
    uint m, uint k, uint n) {
    local ushort slm_a[32 * 33];
    local ushort slm_b[32 * 33];
    uint n0 = get_group_id(0) * 32, m0 = get_group_id(1) * 32, batch = get_group_id(2);
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sg_r = sg >> 1, sg_c = sg & 1;
    iq += (size_t)batch * m * k;
    ik += (size_t)batch * n * k;
    dots += (size_t)batch * m * n;
    float8 acc = 0.f;
    for (uint kb = 0; kb < k; kb += 32) {
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            uint idx = lid + t * 128, r = idx >> 5, c = idx & 31;
            uint gm = m0 + r, gk = kb + c;
            slm_a[r * 33 + c] = (gm < m && gk < k) ? iq[(size_t)gm * k + gk] : 0;
            uint bk = kb + r, bn = n0 + c;
            slm_b[r * 33 + c] = (bk < k && bn < n) ? ik[(size_t)bn * k + bk] : 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            uint ko = step * 16;
            short8 ra;
            #pragma unroll
            for (uint l = 0; l < 8; ++l) ra[l] = as_short(slm_a[(sg_r * 8 + l) * 33 + ko + lane]);
            ushort16 rb;
            #pragma unroll
            for (uint p = 0; p < 16; ++p) rb[p] = slm_b[(ko + p) * 33 + sg_c * 16 + lane];
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ra, as_int8(rb), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    uint gn = n0 + sg_c * 16 + lane;
    if (gn < n) {
        #pragma unroll
        for (uint l = 0; l < 8; ++l) {
            uint gm = m0 + sg_r * 8 + l;
            if (gm < m) dots[(size_t)gm * n + gn] = acc[l];
        }
    }
}

SIMD kernel void f32_to_bf_n(global const float *src, global bf *dst, uint n) {
    uint i = get_global_id(0);
    if (i < n) dst[i] = pack(src[i]);
}

SIMD kernel void reduce_f32_planes(global const float *src, global float *dst, uint n, uint planes) {
    uint i = get_global_id(0);
    if (i >= n) return;
    float s = 0.f;
    for (uint p = 0; p < planes; ++p) s += src[(size_t)p * n + i];
    dst[i] = s;
}

SIMD __attribute__((reqd_work_group_size(256,1,1)))
kernel void index_choose_general(
    global const float *dots, global uchar *mask,
    uint t, uint ih, uint f, uint budget_g) {
    local float slm_scores[2048];
    uint row = get_group_id(0), lid = get_local_id(0);
    uint q_t = row % t, g = t / f, valid = (q_t + 1) / f;
    global uchar *m_row = mask + (size_t)row * t;
    if (valid <= budget_g) {
        for (uint j = lid; j < g; j += 256) {
            for (uint a = 0; a < f; ++a) {
                uint col = j * f + a;
                m_row[col] = (j < valid) ? (uchar)1 : (col <= q_t ? (uchar)1 : (uchar)0);
            }
        }
        return;
    }
    if (valid <= 2048) {
        for (uint j = lid; j < valid; j += 256) {
            float sc = 0.f;
            for (uint a = 0; a < ih; ++a)
                sc += fmax(0.f, bfround(dots[((size_t)row * ih + a) * g + j]));
            slm_scores[j] = sc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint j = lid; j < g; j += 256) {
            uchar keep = 0;
            if (j < valid) {
                float my_score = slm_scores[j];
                uint rank = 0;
                for (uint other = 0; other < valid; ++other) {
                    float o_score = slm_scores[other];
                    if (o_score > my_score || (o_score == my_score && other < j)) ++rank;
                }
                keep = rank < budget_g ? (uchar)1 : (uchar)0;
            }
            for (uint a = 0; a < f; ++a) {
                uint col = j * f + a;
                m_row[col] = (j < valid) ? keep : (col <= q_t ? (uchar)1 : (uchar)0);
            }
        }
        return;
    }
    for (uint j = lid; j < g; j += 256) {
        uchar keep = 0;
        if (j < valid) {
            float my_score = 0.f;
            for (uint a = 0; a < ih; ++a)
                my_score += fmax(0.f, bfround(dots[((size_t)row * ih + a) * g + j]));
            uint rank = 0;
            for (uint other = 0; other < valid; ++other) {
                float o_score = 0.f;
                for (uint a = 0; a < ih; ++a)
                    o_score += fmax(0.f, bfround(dots[((size_t)row * ih + a) * g + other]));
                if (o_score > my_score || (o_score == my_score && other < j)) ++rank;
            }
            keep = rank < budget_g ? (uchar)1 : (uchar)0;
        }
        for (uint a = 0; a < f; ++a) {
            uint col = j * f + a;
            m_row[col] = (j < valid) ? keep : (col <= q_t ? (uchar)1 : (uchar)0);
        }
    }
}

SIMD __attribute__((reqd_work_group_size(64,1,1)))
kernel void index_logprob_general(
    global const float *dots, global float *logp,
    uint t, uint ih, uint f, float scale) {
    local float l_red[4];
    uint row = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = L;
    uint q_t = row % t, g = t / f, valid = (q_t + 1) / f;
    global float *lp = logp + (size_t)row * g;
    float m_loc = -FLT_MAX;
    for (uint c = lid; c < g; c += 64) {
        float s = 0.f;
        for (uint a = 0; a < ih; ++a) s += fmax(dots[((size_t)row * ih + a) * g + c], 0.f);
        float val = c < valid ? (s * scale) : -1.e9f;
        lp[c] = val;
        m_loc = fmax(m_loc, val);
    }
    float sg_m = sub_group_reduce_max(m_loc);
    if (lane == 0) l_red[sg] = sg_m;
    barrier(CLK_LOCAL_MEM_FENCE);
    float hi = sub_group_reduce_max(lane < 4 ? l_red[lane] : -FLT_MAX);
    barrier(CLK_LOCAL_MEM_FENCE);

    float s_loc = 0.f;
    for (uint c = lid; c < g; c += 64) s_loc += exp(lp[c] - hi);
    float sg_s = sub_group_reduce_add(s_loc);
    if (lane == 0) l_red[sg] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float norm_log = log(fmax(sub_group_reduce_add(lane < 4 ? l_red[lane] : 0.f), 1.e-30f));
    for (uint c = lid; c < g; c += 64) lp[c] = (lp[c] - hi) - norm_log;
}

SIMD __attribute__((reqd_work_group_size(64,1,1)))
kernel void index_loss_general(
    global const float *target, global const float *logp, global float *loss,
    uint t, uint f) {
    local float l_red[4];
    uint row = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = L;
    uint g = t / f;
    global const float *p = target + (size_t)row * g;
    global const float *lp = logp + (size_t)row * g;
    float s = 0.f;
    for (uint c = lid; c < g; c += 64) {
        float u = p[c];
        s += u * (log(fmax(u, 1.e-12f)) - lp[c]);
    }
    float sg_s = sub_group_reduce_add(s);
    if (lane == 0) l_red[sg] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = sub_group_reduce_add(lane < 4 ? l_red[lane] : 0.f);
    if (lid == 0 && (row % t) >= f - 1)
        loss[(row / t) * (t - f + 1) + (row % t) - (f - 1)] = tot;
}

SIMD __attribute__((reqd_work_group_size(64,1,1)))
kernel void index_grad_general(
    global const float *target, global const float *logp, global float *dots,
    uint t, uint ih, uint f, float gain, float norm) {
    local float l_red[4];
    uint row = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = L;
    uint q_t = row % t, g = t / f, valid = (q_t + 1) / f;
    if (q_t < f - 1) {
        for (uint c = lid; c < g; c += 64)
            for (uint a = 0; a < ih; ++a) dots[((size_t)row * ih + a) * g + c] = 0.f;
        return;
    }
    global const float *tgt = target + (size_t)row * g;
    global const float *lp = logp + (size_t)row * g;
    float s = 0.f;
    for (uint c = lid; c < g; c += 64) s += -norm * tgt[c];
    float sg_s = sub_group_reduce_add(s);
    if (lane == 0) l_red[sg] = sg_s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float partial = sub_group_reduce_add(lane < 4 ? l_red[lane] : 0.f);
    for (uint c = lid; c < g; c += 64) {
        float ds = fma(-exp(lp[c]), partial, -norm * tgt[c]);
        for (uint a = 0; a < ih; ++a) {
            size_t pos = ((size_t)row * ih + a) * g + c;
            dots[pos] = (c < valid && dots[pos] > 0.f) ? (ds * gain) : 0.f;
        }
    }
}

SIMD kernel void index_bwd_iq_general(
    global const float *dots, global const bf *ik, global bf *diq,
    uint total_iq, uint t, uint g, uint ih, uint w) {
    size_t idx = get_global_id(0);
    if (idx >= total_iq) return;
    size_t col = idx % w, tmp = idx / w, head = tmp % ih, row = tmp / ih;
    uint batch = (uint)(row / t);
    global const float *d_ptr = dots + ((size_t)row * ih + head) * g;
    float s = 0.f;
    for (uint cg = 0; cg < g; ++cg)
        s = fma(d_ptr[cg], wide(ik[((size_t)batch * g + cg) * w + col]), s);
    diq[idx] = pack(s);
}

// Dynamic GPU position-ID RoPE (supports packed varlen sequences & arbitrary KV position offsets).
SIMD kernel void rotary_pos_ids(global const bf *x, global const int *pos_ids, global bf *y,
                                uint n, uint pitch, uint d, uint r, float base, uint inverse) {
    uint i = get_global_id(0);
    if (i >= n) return;
    uint c = i % d;
    if (c >= r) { y[i] = x[i]; return; }
    uint row = i / pitch, half_r = r / 2, j = c % half_r;
    float pos = (float)pos_ids[row];
    float freq = native_powr(base, -((float)(2 * j) / (float)r));
    float angle = pos * freq;
    float cosine = wide(pack(cos(angle)));
    float sine = wide(pack(sin(angle)));
    float u = wide(x[i]), v = wide(x[c < half_r ? i + half_r : i - half_r]);
    float left = bfround(u * cosine), right = bfround(v * sine);
    float value = (c < half_r) ^ (inverse != 0) ? left - right : left + right;
    y[i] = pack(inverse ? value + 0.f : value);
}

SIMD kernel void index_bwd_ik_general(
    global const bf *iq, global const float *dots, global bf *dik,
    uint batch_cnt, uint t, uint g, uint ih, uint w) {
    size_t idx = get_global_id(0);
    if (idx >= (size_t)batch_cnt * g * w) return;
    size_t col = idx % w, tmp = idx / w, cg = tmp % g, b = tmp / g;
    float s = 0.f;
    for (uint qt = 0; qt < t; ++qt) {
        size_t row = b * t + qt;
        for (uint a = 0; a < ih; ++a)
            s = fma(wide(iq[(row * ih + a) * w + col]), dots[(row * ih + a) * g + cg], s);
    }
    dik[idx] = pack(s);
}
