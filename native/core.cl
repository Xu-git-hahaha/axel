// Compiled by Intel ocloc. BF16 values are stored as IEEE upper words.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
typedef ushort bf;
inline float widen(bf x) {return as_float((uint)x<<16);}
inline bf narrow(float x) {return intel_convert_bfloat16_as_ushort(x);}
inline float8 wide8(ushort8 x) {return intel_convert_as_bfloat168_float8(x);}
inline ushort8 pack8(float8 x) {return intel_convert_bfloat168_as_ushort8(x);}
inline float rounded(float x) {return widen(narrow(x));}
#define GROUP __attribute__((intel_reqd_sub_group_size(16)))
#define IDX ((uint)get_global_id(0))
#define LID ((uint)get_local_id(0))
#define WG ((uint)get_group_id(0))

// Row-major fallback for matrices outside the direct XMX generator's domain.
GROUP kernel void gemm(global const bf* a,global const bf* b,global bf* out,
                       uint m,uint k,uint n,uint op) {
    uint i=IDX, batch=get_group_id(1);
    if(i>=m*n)return;
    uint r=i/n,c=i%n;
    a+=batch*m*k; b+=batch*k*n;
    float acc=0;
    for(uint j=0;j<k;j++)
        acc=fma(widen(a[op==2?j*m+r:r*k+j]),widen(b[op==1?c*k+j:j*n+c]),acc);
    out[batch*m*n+i]=narrow(acc);
}

// One block per 2048 contiguous gradient elements.
inline float reduce_block(local float *part,float x) {
    part[LID]=x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=get_local_size(0)/2;stride;stride/=2) {
        if(LID<stride)part[LID]+=part[LID+stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return part[0];
}
#define GROUP32 __attribute__((intel_reqd_sub_group_size(32)))
inline float sum8(float a[8]) {
    return ((a[0]+a[1])+(a[2]+a[3]))+((a[4]+a[5])+(a[6]+a[7]));
}
inline void store_partial_at(local float *buf,global float *out,uint block,float x) {
    float v=sub_group_reduce_add(x);
    if(!get_sub_group_local_id())buf[get_sub_group_id()]=v;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!LID)out[block]=(buf[0]+buf[1])+(buf[2]+buf[3]);
}
inline void store_partial(local float *buf,global float *out,float x) {
    store_partial_at(buf,out,WG,x);
}
// Each descriptor names one gradient tile and its original norm slot.
// Grouping independent tiles changes neither padding nor the reduction tree.
GROUP32 kernel void squares(global const ulong *plan,global float* partial) {
    ulong4 p=vload4(WG,plan);
    global const bf* data=(global const bf*)p.x;
    uint n=p.y,vec=p.z;
    local float tmp[4];
    float x[16];
    #pragma unroll
    for(uint j=0;j<16;++j) {
        uint i=(vec?LID*4+j%4+(j/4)*512:LID*8+j%8+(j/8)*1024);
        float g=i>=n?0.f:(vec?((global const float*)data)[i]:widen(data[i]));
        x[j]=g;
    }
    float y[8];
    #pragma unroll
    for(uint j=0;j<8;++j)y[j]=fma(x[2*j],x[2*j],x[2*j+1]*x[2*j+1]);
    store_partial_at(tmp,partial,(uint)p.w,sum8(y));
}
inline float ordered_sum(global const float* partial,uint n,local float* tmp) {
    uint width=get_local_size(0);
    float s=0;
    // Row reductions fill a half subgroup for short vectors. A scalar
    // reduction across work group totals still uses the full subgroup.
    if(get_num_groups(0)>1 && n>16 && n<32) {
        if(LID<16) {
            s=partial[LID];
            if(LID+16<n)s+=partial[LID+16];
        }
    } else if(n<=128) {
        for(uint i=LID;i<n;i+=width)s+=partial[i];
    } else {
        float4 ps=(float4)(0.f);
        for(uint i=LID;i<n/4;i+=width)ps+=vload4(i,partial);
        if(LID<n%4)ps.s0+=partial[n-n%4+LID];
        s=((ps.x+ps.y)+ps.z)+ps.w;
    }
    tmp[LID]=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint k=width/2;k>=32;k/=2) {
        if(LID<k)tmp[LID]+=tmp[LID+k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for(uint k=1;k<32;k*=2) {
        if(LID<32 && (LID&(2*k-1))==0)tmp[LID]+=tmp[LID+k];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return tmp[0];
}
GROUP32 kernel void large_sum(global const float* values,global float* out,uint n) {
    local float tmp[32];
    uint stride=get_global_size(0);
    float4 sum=(float4)(0.f);
    for(uint i=IDX;i<n/4;i+=stride)sum+=vload4(i,values);
    if(IDX<n%4)sum.x+=values[n-n%4+IDX];
    float v=((sum.x+sum.y)+sum.z)+sum.w;
    v=sub_group_reduce_add(v);
    if(!get_sub_group_local_id())tmp[get_sub_group_id()]=v;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(get_sub_group_id()==0) {
        float reduced=sub_group_reduce_add(tmp[LID]);
        if(!LID)out[WG]=reduced;
    }
}
GROUP32 kernel void finish_norm(global const float* partial,global float* dst,uint n,float floor_val) {
    local float tmp[1024];
    float sum=ordered_sum(partial+WG*n,n,tmp);
    if(!LID)dst[WG]=max(sqrt(sum),floor_val);
}
inline float clip_h(global const float* norm,global const float* h) {
    if(h[9]!=0.f)return min(1.f,native_recip(*norm+1.e-6f));
    float lim=h[8];
    if(lim<=0.f)return 1.f;
    return lim==1.f?min(1.f,native_recip(*norm+1.e-6f))
                   :min(1.f,lim*native_recip(*norm+1.e-6f));
}
inline float adamw(float p,float g,float* m,float* v,global const float* h) {
    if(h[9]!=0.f) {
        *m=fma(0.1f,g-*m,*m);
        *v=fma(.05f*g,g,.95f*(*v));
        return p*h[0]-native_divide(h[1]*(*m),fma(native_sqrt(*v),h[2],1.e-8f));
    }
    *m=fma(h[4],g-*m,*m);
    *v=fma(h[5]*g,g,h[6]*(*v));
    return p*h[0]-native_divide(h[1]*(*m),fma(native_sqrt(*v),h[2],h[7]));
}
GROUP kernel void adam_matrix(global float* master,global bf* w,global const bf* grad,
        global bf* first,global bf* second,global const float* norm,global const float* h,uint n) {
    uint i=IDX;
    if(i>=n)return;
    float m=widen(first[i]),v=widen(second[i]);
    float p=adamw(master[i],widen(grad[i])*clip_h(norm,h),&m,&v,h);
    master[i]=p; w[i]=narrow(p);
    first[i]=narrow(m); second[i]=narrow(v);
}
GROUP kernel void adam_vectors(global const ulong* plan,global const float* norm,global const float* h) {
    plan+=5*WG;
    global float* master=(global float*)plan[0];
    global const float* grad=(global const float*)plan[1];
    global float* first=(global float*)plan[2];
    global float* second=(global float*)plan[3];
    uint n=(uint)plan[4];
    float scale=clip_h(norm,h);
    for(uint i=LID;i<n;i+=256){
        float m=first[i],v=second[i];
        master[i]=adamw(master[i],grad[i]*scale,&m,&v,h);
        first[i]=m; second[i]=v;
    }
}
GROUP32 kernel void direction8(global const bf* grad,global bf* momentum,global const float* norm,
                            global bf* out,global float* partial,uint n,global const float* h) {
    local float tmp[4];
    float8 square=(float8)(0.f);
    uint i=IDX;
    if(i<n/8) {
        float8 g=wide8(pack8(wide8(vload8(i,grad))*clip_h(norm,h)));
        float8 m=wide8(vload8(i,momentum));
        ushort8 v=pack8(fma((float8)(.05f),g-m,m));
        ushort8 u=pack8(fma((float8)(.95f),wide8(v)-g,g));
        vstore8(v,i,momentum);
        vstore8(u,i,out);
        float8 t=wide8(u);
        square=t*t;
    }
    float4 p=square.even+square.odd;
    float2 s=p.even+p.odd;
    store_partial(tmp,partial,s.x+s.y);
}
GROUP32 kernel void direction(global const bf* grad,global bf* momentum,global const float* norm,
                            global bf* out,global float* partial,uint n,global const float* h) {
    local float tmp[4];
    float x[8],scale=clip_h(norm,h);
    #pragma unroll
    for(uint j=0;j<8;j++){
        uint i=WG*1024+8*LID+j;
        x[j]=0;
        if(i<n) {
            float g=rounded(widen(grad[i])*scale);
            float m=widen(momentum[i]);
            m=rounded(fma(.05f,g-m,m));
            momentum[i]=narrow(m);
            float u=rounded(fma(.95f,m-g,g));
            out[i]=narrow(u);
            x[j]=u*u;
        }
    }
    store_partial(tmp,partial,sum8(x));
}
GROUP kernel void normalize8(global bf *x,global const float* norm,uint n) {
    uint i=IDX,batch=get_group_id(1);
    x+=batch*n;
    if(i<n/8)vstore8(pack8(wide8(vload8(i,x))/norm[batch]),i,x);
}
GROUP kernel void normalize_direction(global bf* x,global const float* norm,uint n) {
    uint i=IDX;
    uint batch=get_group_id(1);
    x+=batch*n;
    if(i<n)x[i]=narrow(widen(x[i])/norm[batch]);
}
GROUP kernel void polynomial(global bf* g,global const bf* gg,uint d) {
    uint i=IDX;
    uint base=get_group_id(1)*d*d;
    g+=base;gg+=base;
    if(i<d*d) {
        float y=2.0315f*widen(gg[i])-4.775f*widen(g[i]);
        g[i]=narrow(y+((i/d==i%d)?3.4445f:0.f));
    }
}
GROUP kernel void apply_muon(global float* p,global bf* w,global const bf* u,
                             global const float* h,float factor,uint n) {
    uint i=IDX;
    if(i<n) {
        float updated=p[i]*h[0]-widen(u[i])*(h[3]*factor);
        p[i]=updated; w[i]=narrow(updated);
    }
}

GROUP kernel void add_bf(global const bf* a,global const bf* b,global bf* y,uint n) {
    if(IDX<n)y[IDX]=narrow(widen(a[IDX])+widen(b[IDX]));
}
GROUP kernel void silu_table(global float* table) {
    float a=widen((bf)IDX);
    float den=1.f+exp(-a);
    table[IDX]=rounded(a/den);
    table[65536+2*IDX]=1.f/den;
    table[65536+2*IDX+1]=table[IDX];
}
GROUP kernel void swiglu(global const bf* gate,global const bf* up,global bf* dst,uint n) {
    uint i=IDX;
    if(i<n) {
        float a=widen(gate[i]);
        float act=rounded(a/(1.f+exp(-a)));
        dst[i]=narrow(act*widen(up[i]));
    }
}
GROUP kernel void swiglu_bwd(global const bf* gate,global const bf* up,global const bf* dy,
                             global bf* dg,global bf* du,uint n) {
    uint i=IDX;
    if(i<n) {
        float a=widen(gate[i]),b=widen(up[i]),d=widen(dy[i]);
        float den=1.f+exp(-a), s=1.f/den;
        float da=rounded(d*b);
        dg[i]=narrow((da*s)*(1.f+a*(1.f-s)));
        du[i]=narrow(d*rounded(a/den));
    }
}
GROUP32 kernel void mean_loss(global const float* partial,global float* dst,uint groups,uint count) {
    local float tmp[1024];
    float sum=ordered_sum(partial,groups,tmp);
    if(!LID)*dst=sum*(1.f/(float)count);
}
// Large contiguous means accumulate four adjacent channels per work item.
// Reduce adjacent pairs within each subgroup and then across subgroups.
inline float mean_tile(float x,local float* buf) {
    buf[LID]=x;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=1;stride<1024;stride*=2) {
        if((LID&(2*stride-1))==0)buf[LID]+=buf[LID+stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return buf[0];
}
GROUP32 kernel void mse(global const bf* y,global const float* target,global bf* grad,
                        global float* partial,uint n) {
    local float tmp[1024];
    float4 s=0.f;
    const float scale=2.f/(float)n;
    uint i=IDX;
    for(;i<n/4;i+=get_global_size(0)) {
        ushort4 a=vload4(i,y);
        float4 v=as_float4(convert_uint4(a)<<16);
        float4 err=v-vload4(i,target);
        ushort4 out;
        #pragma unroll
        for(uint j=0;j<4;++j)out[j]=narrow(err[j]*scale);
        vstore4(out,i,grad);
        s+=err*err;
    }
    if(IDX<n%4) {
        i=n-n%4+IDX;
        float err=widen(y[i])-target[i];
        grad[i]=narrow(err*scale);
        s.s0+=err*err;
    }
    float local_sum=((s.x+s.y)+s.z)+s.w;
    float sum=mean_tile(local_sum,tmp);
    if(!LID)partial[WG]=sum;
}
// Float32 cross-entropy for dense class scores and one integer label per row.
GROUP32 kernel void classification(global const bf* y,global const int* labels,
        global bf* grad,global float* rows,uint m,uint c) {
    local float tmp[256];
    y+=WG*c; grad+=WG*c;
    int label=labels[WG];
    if(label<0 || label>=c) {
        if(!LID)rows[WG]=NAN;
        for(uint i=LID;i<c;i+=256)grad[i]=0;
        return;
    }
    float peak=-INFINITY;
    for(uint i=LID;i<c;i+=256)peak=max(peak,widen(y[i]));
    tmp[LID]=peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=128;step;step/=2){
        if(LID<step)tmp[LID]=max(tmp[LID],tmp[LID+step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    peak=tmp[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float s=0;
    for(uint i=LID;i<c;i+=256)s+=exp(widen(y[i])-peak);
    float l=log(reduce_block(tmp,s));
    if(!LID)rows[WG]=l-(widen(y[label])-peak);
    float scale=1.f/(float)m;
    for(uint i=LID;i<c;i+=256) {
        float p=exp((widen(y[i])-peak)-l);
        grad[i]=narrow(fma(p,scale,i==label?-scale:0.f));
    }
}
GROUP kernel void merge_planes(global const float* a,global const float* b,global bf* c) {
    uint i=IDX;
    vstore8(pack8(vload8(i,a)+vload8(i,b)),i,c);
}
GROUP kernel void gather_tokens(global const bf* w,global const int* ids,
                              global bf* out,uint vocab,uint d) {
    uint pos=get_group_id(1),c=IDX;
    int token=ids[pos];
    if(c<d)out[pos*d+c]=(uint)token<vocab?w[(uint)token*d+c]:(bf)0x7fc0;
}
GROUP kernel void token_links(global const int* ids,global int2* links,int n) {
    int row=WG,id=ids[row],next=n,first=row;
    for(int i=LID;i<n;i+=64) {
        if(ids[i]!=id)continue;
        if(i>row)next=min(next,i);
        first=min(first,i);
    }
    int a=work_group_reduce_min(first),b=work_group_reduce_min(next);
    if(LID==0)links[row]=(int2)(a,b);
}
// A unique writer per token. Accumulate repeated positions in input order,
// then round the embedding contribution before adding the output gradient.
GROUP kernel void merge_tokens(global const int* ids,global const int2* links,
        global const bf* dx,global bf* dw,int n,uint vocab,uint d) {
    int pos=get_group_id(1);
    uint col=IDX,id=ids[pos];
    if(col>=d || id>=vocab || links[pos].x!=pos)return;
    float sum=0;
    do {
        float local_sum=0;
        for(int j=0;j<64 && pos<n;++j) {
            local_sum+=widen(dx[pos*d+col]);
            pos=links[pos].y;
        }
        sum+=local_sum;
    } while(pos<n);
    uint idx=id*d+col;
    dw[idx]=narrow(widen(dw[idx])+rounded(sum));
}

// Row reductions for RMSNorm. Short rows follow scalar striding, long rows
// combine four consecutive channels per lane before the adjacent-pair tree.
inline float adjacent32(float x) {
    #pragma unroll
    for(uint d=1;d<32;d*=2)x+=intel_sub_group_shuffle_down(x,x,d);
    return sub_group_broadcast(x,0);
}
inline float4 wide4(ushort4 x) {return as_float4(convert_uint4(x)<<16);}
inline float moment32(global const bf *x,global const bf *dy,global const float *w,
                      uint g,float offset,int backward) {
    uint lane=get_sub_group_local_id();
    float z=0.f;
    if(g<=128 || g%128) {
        for(uint j=lane;j<g;j+=32) {
            float a=widen(x[j]);
            float u=backward?widen(dy[j])*(offset+w[j]):a;
            z+=u*a;
        }
    } else {
        float4 f=0.f;
        for(uint j=4*lane;j<g;j+=128){
            float4 a=wide4(vload4(0,x+j));
            float4 u=backward?wide4(vload4(0,dy+j))*(offset+vload4(0,w+j)):a;
            f+=u*a;
        }
        z=((f.s0+f.s1)+f.s2)+f.s3;
    }
    return adjacent32(z);
}
GROUP32 kernel void rms_forward(global const bf *x,global const float *w,
               global bf *y,global float *inv,uint rows,uint h,uint g,float eps,float offset) {
    uint r=IDX/32,lane=IDX%32;
    if(r>=rows)return;
    float sum=moment32(x+r*g,x+r*g,w,g,0.f,0);
    float u=rsqrt(sum*(1.f/(float)g)+eps);
    if(!lane)inv[r]=u;
    uint col=(r*g)%h;
    for(uint j=lane;j<g;j+=32)
        y[r*g+j]=narrow((widen(x[r*g+j])*u)*(w[col+j]+offset));
}
GROUP32 kernel void rms_dot(global const bf* x,global const bf* dy,global const float* w,
                global const float* inv,global float* a,uint rows,uint h,uint g,float offset) {
    uint r=IDX/32;
    if(r>=rows)return;
    float sum=moment32(x+r*g,dy+r*g,w+((r*g)%h),g,offset,1);
    if(!(IDX%32)){
        float u=inv[r];
        a[r]=((sum*(-.5f))*((u*u)*u))*(1.f/(float)g);
    }
}
GROUP kernel void rms_grad(global const bf *x,global const bf *dy,global const float *w,
                global const float *inv,global const float *a,global bf *dx,global float *part,
                uint rows,uint h,uint g,float offset,uint mode,uint stride,uint heads,uint seq) {
    uint c=IDX,lane=get_group_id(1);
    if(c>=h)return;
    float sw=w[c]+offset, dw=0.f;
    for(uint r=lane;r<rows;r+=stride) {
        // A transposed attention adjoint folds consecutive tokens within
        // each head before the next head enters the FP32 column reduction.
        uint row=heads==1?r:(r/(heads*seq)*seq+r%seq)*heads+r/seq%heads;
        uint i=row*h+c;
        float v=widen(x[i]),d=widen(dy[i]),u=inv[i/g];
        dw+=d*(v*u);
        if(mode) {
            float value=(d*sw)*u+a[i/g]*(v*2.f);
            dx[i]=mode==2?narrow(widen(dx[i])+rounded(value)):narrow(value);
        }
    }
    part[lane*h+c]=dw;
}
// Strided columns are combined in three stages. Rows in a tile are
// interleaved with the other tiles, including the four scalar accumulators.
GROUP kernel void rms_columns(global const float *part,global float *out,uint h,uint add,
                              uint lanes,uint blocks) {
    uint c=IDX,block=get_group_id(1);
    if(c>=h)return;
    float t[32];
    uint stride=lanes*blocks*h;
    // Keep the strided sum and the three binary folds in registers.
    if(lanes==8) {
        float8 v;
        #pragma unroll
        for(uint l=0;l<8;++l) {
            global const float *p=part+c+(l+block*8)*h;
            v[l]=((p[0]+p[stride])+p[2*stride])+p[3*stride];
        }
        float4 q=v.lo+v.hi;
        float2 r=q.lo+q.hi;
        float sum=r.x+r.y;
        out[block*h+c]=add?out[block*h+c]+sum:sum;
        return;
    }
    for(uint l=0;l<lanes;++l) {
        global const float *p=part+c+(l+block*lanes)*h;
        t[l]=((p[0]+p[stride])+p[2*stride])+p[3*stride];
    }
    for(uint n=lanes/2;n;n/=2)for(uint j=0;j<n;++j)t[j]+=t[j+n];
    out[block*h+c]=add?out[block*h+c]+t[0]:t[0];
}
GROUP kernel void rms_blocks(global const float *part,global float *out,uint h,uint add,
                            uint lanes,uint blocks) {
    uint c=IDX;
    if(c>=h)return;
    if(lanes==8) {
        float8 v=0.f;
        uint j=0;
        for(;j+7<blocks;j+=8) {
            #pragma unroll
            for(uint l=0;l<8;++l)v[l]+=part[(j+l)*h+c];
        }
        #pragma unroll
        for(uint l=0;l<8;++l)
            if(j+l<blocks)v[l]+=part[(j+l)*h+c];
        float4 q=v.lo+v.hi;
        float2 r=q.lo+q.hi;
        float sum=r.x+r.y;
        out[c]=add?out[c]+sum:sum;
        return;
    }
    float t[32];
    for(uint l=0;l<lanes;l++) {
        float f=0.f;
        for(uint j=l;j<blocks;j+=lanes)f+=part[j*h+c];
        t[l]=f;
    }
    for(uint n=lanes/2;n;n/=2)for(uint j=0;j<n;++j)t[j]+=t[j+n];
    out[c]=add?out[c]+t[0]:t[0];
}

// The dense reduction owns four adjacent outputs. Keep the same
// serial FP32 addition order for each column.
GROUP kernel void dense_planes(global const float4 *src,global ushort4 *dst,
                               uint count,uint parts) {
    uint i=IDX;
    if(i>=count)return;
    float4 v=src[i];
    for(uint j=1;j<parts;j++)v+=src[i+j*count];
    dst[i]=intel_convert_bfloat164_as_ushort4(v);
}
GROUP kernel void finish_planes(global const float* src,global bf* dst,uint m,uint n,uint pitch,uint parts) {
    uint i=IDX;
    if(i>=m*n)return;
    uint base=pitch==n?i:(i/n*pitch+i%n);
    float value=src[base];
    for(uint j=1;j<parts;++j)value+=src[base+j*m*pitch];
    dst[i]=narrow(value);
}

inline float sigmoid_bf(float value) {
    return rounded(1.f/(1.f+exp(-value)));
}
inline float sigmoid_adj(float delta,float s) {
    return rounded(rounded(delta*rounded(1.f-s))*s);
}
GROUP kernel void silu_scaled(global const bf* x,global bf* y,uint n,float divisor) {
    if(IDX<n){
        float a=rounded(widen(x[IDX])/divisor);
        y[IDX]=narrow(a/(1.f+exp(-a)));
    }
}
GROUP kernel void silu_scaled_grad(global const bf* x,global const bf* dy,global bf* dx,uint n,float divisor) {
    if(IDX<n) {
        float a=rounded(widen(x[IDX])/divisor),s=1.f/(1.f+exp(-a));
        dx[IDX]=narrow(rounded((widen(dy[IDX])*s)*(1.f+a*(1.f-s)))/divisor);
    }
}
GROUP kernel void repeat_stream(global const bf* x,global bf* y,uint n,uint width,uint streams) {
    if(IDX<n)y[IDX]=x[(IDX/(width*streams))*width+IDX%width];
}
GROUP kernel void reduce_stream(global const bf* dy,global bf* dx,uint n,uint width,uint streams) {
    uint i=IDX;
    if(i>=n)return;
    uint j=(i/width)*(streams*width)+i%width;
    float v=0.f;
    for(uint l=0;l<streams;l++)v+=widen(dy[j+l*width]);
    dx[i]=narrow(v);
}
GROUP kernel void mix_stream(global const bf* x,global const bf* logits,global bf* y,
                             uint n,uint width,uint streams) {
    uint i=IDX;
    if(i>=n)return;
    uint j=(i/width)*(streams*width)+i%width;
    float v=0.f;
    for(uint l=0;l<streams;l++,j+=width)v+=rounded(widen(x[j])*sigmoid_bf(widen(logits[j])));
    y[i]=narrow(v/(float)streams);
}
GROUP kernel void mix_stream_grad(global const bf* x,global const bf* logits,global const bf* dy,
                                  global bf* dx,global bf* dz,uint n,uint width,uint streams) {
    uint j=IDX;
    if(j>=n)return;
    uint i=(j/(width*streams))*width+j%width;
    float d=rounded(widen(dy[i])/(float)streams),s=sigmoid_bf(widen(logits[j]));
    dx[j]=narrow(d*s);
    dz[j]=narrow(sigmoid_adj(rounded(d*widen(x[j])),s));
}
GROUP kernel void injection_gate(global const bf* logits,global bf* w,uint n,uint streams) {
    if(IDX<n)w[IDX]=narrow(2.f*sigmoid_bf(rounded(widen(logits[IDX])/(float)streams)));
}
GROUP kernel void inject_stream(global const bf* residual,global const bf* x,global const bf* w,
                              global bf* y,uint n,uint width,uint streams) {
    uint j=IDX;
    if(j>=n)return;
    uint i=(j/(width*streams))*width+j%width;
    y[j]=narrow(widen(residual[j])+rounded(widen(x[i])*widen(w[j/width])));
}
GROUP kernel void inject_values(global const bf* dy,global const bf* w,global bf* dx,
                               uint n,uint width,uint streams) {
    uint i=IDX;
    if(i>=n)return;
    uint row=(i/width)*streams;
    float v=0.f;
    for(uint l=0;l<streams;l++)v+=rounded(widen(dy[(row+l)*width+i%width])*widen(w[row+l]));
    dx[i]=narrow(v);
}
GROUP32 kernel void inject_logits(global const bf* dy,global const bf* x,global const bf* w,
                                  global bf* dz,uint n,uint width,uint streams) {
    uint r=IDX/32,lane=IDX%32;
    if(r>=n)return;
    uint row=r/streams;
    float z=0.f;
    if(width%256==0 && width>=512) {
        float8 t=0.f;
        for(uint j=8*lane;j<width;j+=256) {
            float8 u=wide8(vload8(0,dy+r*width+j))*wide8(vload8(0,x+row*width+j));
            t+=wide8(pack8(u));
        }
        z=((((((t.s0+t.s1)+t.s2)+t.s3)+t.s4)+t.s5)+t.s6)+t.s7;
    } else {
        for(uint j=lane;j<width;j+=32)z+=rounded(widen(dy[r*width+j])*widen(x[row*width+j]));
    }
    z=adjacent32(z);
    if(!lane)dz[r]=narrow(sigmoid_adj(rounded(rounded(z)*2.f),widen(w[r])*.5f)/(float)streams);
}

GROUP kernel void striped_finish(global const float *x,global bf *out,uint rows,uint count) {
    uint i=IDX;
    if(i>=rows*rows*count)return;
    uint base=(i/(rows*rows))*(16*rows*16)+((i/rows)%rows)*16+i%rows;
    float t=x[base];
    #pragma unroll
    for(uint j=1;j<16;j++)t+=x[base+j*rows*16];
    out[i]=narrow(t);
}

// Normalize short feature vectors. The gate sits outside of the first BF16
// rounding, and the affine derivative passes through that same conversion.
GROUP32 kernel void gated_norm(global const bf *x,global const bf *gate,global const float *w,
                               global bf *y,global float *inv,uint rows,uint h,float eps) {
    uint row=IDX/32,lane=IDX%32;
    if(row>=rows)return;
    uint base=row*h;
    float u=rsqrt(moment32(x+base,x+base,w,h,0.f,0)*(1.f/(float)h)+eps);
    if(lane==0)inv[row]=u;
    for(uint i=lane;i<h;i+=32){
        float z=widen(gate[base+i]);
        float s=1.f/(1.f+exp(-z));
        y[base+i]=narrow((rounded(widen(x[base+i])*u)*w[i])*s);
    }
}
GROUP32 kernel void gated_norm_grad(global const bf *x,global const bf *gate,global const float *w,
                global const float *inv,global const bf *dy,global bf *dx,global bf *dg,
                global float *dw,uint rows,uint h) {
    uint row=IDX/32,lane=IDX%32;
    if(row>=rows)return;
    uint base=row*h;
    float u=inv[row],dot=0.f;
    if((h==32 || h==64 || h==128)) {
        float t[4];
        for(uint j=0;j<h/32;j++) {
            uint i=j*32+lane,idx=base+i;
            float x0=widen(x[idx]),v=rounded(x0*u);
            float z=widen(gate[idx]),s=1.f/(1.f+exp(-z));
            float d=widen(dy[idx]),f=d*s;
            dw[idx]=f*v;
            dg[idx]=narrow(((d*(w[i]*v))*(1.f-s))*s);
            t[j]=rounded(f*w[i]);
            dot+=t[j]*x0;
        }
        float a=((-.5f*adjacent32(dot))*((u*u)*u))*(1.f/(float)h);
        for(uint j=0;j<h/32;j++){
            uint idx=base+j*32+lane;
            dx[idx]=narrow(t[j]*u+a*(widen(x[idx])*2.f));
        }
        return;
    }
    for(uint i=lane;i<h;i+=32) {
        uint idx=base+i;
        float x0=widen(x[idx]),v=rounded(x0*u);
        float z=widen(gate[idx]),s=1.f/(1.f+exp(-z));
        float d=widen(dy[idx]),f=d*s;
        dw[idx]=f*v;
        dg[idx]=narrow(((d*(w[i]*v))*(1.f-s))*s);
        dot+=rounded(f*w[i])*x0;
    }
    float a=((-.5f*adjacent32(dot))*((u*u)*u))*(1.f/(float)h);
    for(uint i=lane;i<h;i+=32) {
        uint idx=base+i;
        float z=widen(gate[idx]),s=1.f/(1.f+exp(-z));
        float tj=rounded((widen(dy[idx])*s)*w[i]);
        dx[idx]=narrow(tj*u+a*(widen(x[idx])*2.f));
    }
}
GROUP kernel void column_terms(global const float *x,global float *dest,uint rows,uint h,uint stride) {
    uint c=IDX,start=get_group_id(1);
    if(c>=h)return;
    float v=0.f;
    for(uint i=start;i<rows;i+=stride)v+=x[i*h+c];
    dest[start*h+c]=v;
}

// Depthwise time convolution. Each channel has its own FP32 master
// filter. Convolution and its weight adjoint use BF16 operands.
GROUP kernel void causal_forward(global const bf *x,global const float *w,
               global bf *pre,global bf *out,uint n,uint seq,uint channels,uint taps) {
    uint i=IDX;
    if(i>=n)return;
    uint c=i%channels,time=(i/channels)%seq;
    float sum=0.f;
    for(uint l=0;l<taps;l++){
        uint back=taps-1-l;
        if(time>=back)sum+=widen(x[i-back*channels])*rounded(w[c*taps+l]);
    }
    float v=rounded(sum);
    pre[i]=narrow(v);
    out[i]=narrow(v/(1.f+exp(-v)));
}
GROUP kernel void causal_forward_docs(global const bf *x,global const float *w,
               global const int *doc_ids,global bf *pre,global bf *out,
               uint n,uint seq,uint channels,uint taps) {
    uint i=IDX;
    if(i>=n)return;
    uint c=i%channels,row=i/channels,time=row%seq;
    int my_doc=doc_ids[row];
    float sum=0.f;
    for(uint l=0;l<taps;l++){
        uint back=taps-1-l;
        if(time>=back && doc_ids[row-back]==my_doc)
            sum+=widen(x[i-back*channels])*rounded(w[c*taps+l]);
    }
    float v=rounded(sum);
    pre[i]=narrow(v);
    out[i]=narrow(v/(1.f+exp(-v)));
}
GROUP kernel void causal_grad_x(global const bf *dy,global const float *w,global bf *dx,
                  uint n,uint seq,uint channels,uint taps) {
    uint i=IDX;
    if(i>=n)return;
    uint c=i%channels,time=(i/channels)%seq;
    float sum=0.f;
    for(uint l=0;l<taps;l++){
        uint fwd=taps-1-l;
        if(time+fwd<seq)sum+=widen(dy[i+fwd*channels])*rounded(w[c*taps+l]);
    }
    dx[i]=narrow(sum);
}
GROUP kernel void causal_grad_x_docs(global const bf *dy,global const float *w,
                  global const int *doc_ids,global bf *dx,
                  uint n,uint seq,uint channels,uint taps) {
    uint i=IDX;
    if(i>=n)return;
    uint c=i%channels,row=i/channels,time=row%seq;
    int my_doc=doc_ids[row];
    float sum=0.f;
    for(uint l=0;l<taps;l++){
        uint fwd=taps-1-l;
        if(time+fwd<seq && doc_ids[row+fwd]==my_doc)
            sum+=widen(dy[i+fwd*channels])*rounded(w[c*taps+l]);
    }
    dx[i]=narrow(sum);
}
GROUP kernel void causal_grad_filter(global const bf *x,global const bf *dy,global float *grad,
          uint rows,uint seq,uint channels,uint taps,uint add) {
    uint c=IDX,l=get_group_id(1);
    if(c>=channels)return;
    uint shift=taps-1-l;
    float s=0.f;
    for(uint t=0;t<rows;t++){
        if(t%seq>=shift)s+=widen(x[(t-shift)*channels+c])*widen(dy[t*channels+c]);
    }
    uint j=c*taps+l;
    grad[j]=add?grad[j]+rounded(s):rounded(s);
}
GROUP kernel void causal_grad_filter_docs(global const bf *x,global const bf *dy,
          global const int *doc_ids,global float *grad,
          uint rows,uint seq,uint channels,uint taps,uint add) {
    uint c=IDX,l=get_group_id(1);
    if(c>=channels)return;
    uint shift=taps-1-l;
    float s=0.f;
    for(uint t=0;t<rows;t++){
        if(t%seq>=shift && doc_ids[t]==doc_ids[t-shift])
            s+=widen(x[(t-shift)*channels+c])*widen(dy[t*channels+c]);
    }
    uint j=c*taps+l;
    grad[j]=add?grad[j]+rounded(s):rounded(s);
}

// Dense projections with fewer than sixteen control channels. The operands
// use their original pitches. A partial last tile is padded in registers.
GROUP kernel void thin_nt(global const bf *x,global const bf *w,global float *partial,
                          uint m,uint k,uint n,uint parts) {
    uint row=get_group_id(0)*8,c=LID,part=get_group_id(1);
    uint span=k/parts;
    float8 sum=0.f;
    for(uint j=part*span;j<(part+1)*span;j+=16){
        short8 a;
        #pragma unroll
        for(uint l=0;l<8;l++)a[l]=as_short(x[(row+l)*k+j+c]);
        int8 b=c<n?as_int8(vload16(0,w+c*k+j)):(int8)(0);
        sum=intel_sub_group_bf16_bf16_matrix_mad_k16(a,b,sum);
    }
    if(c<n)for(uint l=0;l<8;l++)partial[(part*m+row+l)*n+c]=sum[l];
}
GROUP kernel void thin_tn(global const bf *x,global const bf *w,global float *partial,
                          uint m,uint k,uint n,uint parts) {
    uint tile=get_group_id(0),c=(tile/2)*16+LID,r=(tile%2)*8,part=get_group_id(1);
    if(r>=m)return;
    uint span=k/parts;
    float8 sum=0.f;
    for(uint j=part*span;j<(part+1)*span;j+=16){
        short8 a;ushort16 b;
        #pragma unroll
        for(uint l=0;l<8;l++)a[l]=r+l<m?as_short(x[(j+LID)*m+r+l]):0;
        #pragma unroll
        for(uint l=0;l<16;l++)b[l]=w[(j+l)*n+c];
        sum=intel_sub_group_bf16_bf16_matrix_mad_k16(a,as_int8(b),sum);
    }
    for(uint l=0;l<8 && r+l<m;l++)partial[(part*m+r+l)*n+c]=sum[l];
}
GROUP kernel void thin_nn(global const bf *x,global const bf *w,global bf *out,uint k,uint n) {
    uint row=get_group_id(1)*8,c=get_group_id(0)*16+LID;
    short8 a;ushort16 b;
    #pragma unroll
    for(uint l=0;l<8;l++)a[l]=LID<k?as_short(x[(row+l)*k+LID]):0;
    #pragma unroll
    for(uint l=0;l<16;l++)b[l]=l<k?w[l*n+c]:0;
    float8 sum=intel_sub_group_bf16_bf16_matrix_mad_k16(a,as_int8(b),(float8)0.f);
    for(uint l=0;l<8;l++)out[(row+l)*n+c]=narrow(sum[l]);
}

// Two narrow projections share their source matrix in the adjoint.
// Preserve separate FP32 accumulator chains and the original K cuts.
GROUP kernel void twin_columns(global const bf* da,global const bf* db,global const bf* x,
                               global float* tmp,uint h,uint rows,uint cols,uint parts) {
    // Eight output rows per subgroup. A tile may cross between the two
    // weights. Read each group of four from its own contiguous allocation.
    uint i=WG/(h/4),offset=(WG%(h/4))*8,col=i*16+LID;
    uint part=get_group_id(1),span=rows/parts;
    global const bf *left=offset<h?da:db,*right=offset+4<h?da:db;
    uint lo=offset<h?offset:offset-h,hi=offset+4<h?offset+4:offset+4-h;
    float8 sum=0.f;
    for(uint j=part*span;j<(part+1)*span;j+=16) {
        uint at=(j+LID)*h;
        ushort8 a=(ushort8)(vload4(0,left+at+lo),vload4(0,right+at+hi));
        ushort16 v;
        #pragma unroll
        for(uint q=0;q<16;q++)v[q]=x[(j+q)*cols+col];
        sum=intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(a),as_int8(v),sum);
    }
    uint start=part*h*cols+col;
    #pragma unroll
    for(uint j=0;j<8;j++) {
        uint row=offset+j;
        tmp[start+(row<h?row:row+(parts-1)*h)*cols]=sum[j];
    }
}
GROUP kernel void twin_input(global const bf* da,global const bf* wa,global const bf* db,
                             global const bf* wb,global bf* dx,uint h,uint cols) {
    uint row=get_group_id(1)*8,col=WG*16+LID;
    short8 a=0,b=0;
    ushort16 x=0,y=0;
    #pragma unroll
    for(uint i=0;i<8;i++)if(LID<h) {
        a[i]=as_short(da[(row+i)*h+LID]);
        b[i]=as_short(db[(row+i)*h+LID]);
    }
    #pragma unroll
    for(uint i=0;i<16;i++)if(i<h) {
        x[i]=wa[i*cols+col];y[i]=wb[i*cols+col];
    }
    float8 u=intel_sub_group_bf16_bf16_matrix_mad_k16(a,as_int8(x),(float8)0.f);
    float8 v=intel_sub_group_bf16_bf16_matrix_mad_k16(b,as_int8(y),(float8)0.f);
    ushort8 rounded_sum=pack8(wide8(pack8(u))+wide8(pack8(v)));
    for(uint i=0;i<8;i++)dx[(row+i)*cols+col]=rounded_sum[i];
}

// Small batched Gram matrices. Rows beyond the matrix and columns beyond
// the final tile are zero in registers, with no out-of-bounds loads.
GROUP kernel void short_gram(global const bf *x,global const bf *w,global float *tmp,
                            uint m,uint k,uint parts) {
    uint batch=get_group_id(2),p=get_group_id(1),r=WG*8,c=LID,n=k/parts;
    x+=batch*m*k;w+=batch*m*k;
    float8 s=0.f;
    for(uint j=p*n;j<(p+1)*n;j+=16) {
        short8 a;
        #pragma unroll
        for(uint l=0;l<8;l++)a[l]=r+l<m?as_short(x[(r+l)*k+j+c]):0;
        int8 b=c<m?as_int8(vload16(0,w+c*k+j)):(int8)0;
        s=intel_sub_group_bf16_bf16_matrix_mad_k16(a,b,s);
    }
    for(uint l=0;l<8 && r+l<m;l++)
        if(c<m)tmp[((p*get_num_groups(2)+batch)*m+r+l)*m+c]=s[l];
}
GROUP kernel void short_batched(global const bf *x,global const bf *w,global bf *y,
                               uint m,uint k,uint n) {
    uint row=get_group_id(1)*8,col=WG*16+LID,b=get_group_id(2);
    short8 a;ushort16 v;
    #pragma unroll
    for(uint i=0;i<8;i++)a[i]=row+i<m && LID<k?as_short(x[(b*m+row+i)*k+LID]):0;
    #pragma unroll
    for(uint i=0;i<16;i++)v[i]=col<n && i<k?w[(b*k+i)*n+col]:0;
    float8 sum=intel_sub_group_bf16_bf16_matrix_mad_k16(a,as_int8(v),(float8)0.f);
    for(uint i=0;i<8 && row+i<m;i++)if(col<n)y[(b*m+row+i)*n+col]=narrow(sum[i]);
}

// Aligned dense parameter blocks. Eight contiguous channels share each
// schedule load and the same clipping factor.
GROUP kernel void adam_matrix8(global float *master,global bf *w,global const bf *grad,
       global bf *first,global bf *second,global const float *norm,global const float *h,uint n) {
    uint i=IDX;
    if(i>=n/8)return;
    float8 g=wide8(vload8(i,grad))*clip_h(norm,h);
    float8 m=wide8(vload8(i,first)),v=wide8(vload8(i,second));
    float8 p=vload8(i,master);
    if(h[9]!=0.f) {
        m=fma((float8)(.1f),g-m,m);
        v=fma(.05f*g,g,.95f*v);
        p=p*h[0]-native_divide(h[1]*m,fma(native_sqrt(v),(float8)(h[2]),(float8)(1.e-8f)));
    } else {
        m=fma((float8)(h[4]),g-m,m);
        v=fma(h[5]*g,g,h[6]*v);
        p=p*h[0]-native_divide(h[1]*m,fma(native_sqrt(v),(float8)(h[2]),(float8)(h[7])));
    }
    vstore8(p,i,master);
    vstore8(pack8(p),i,w);
    vstore8(pack8(m),i,first);
    vstore8(pack8(v),i,second);
}
GROUP kernel void combine8(global bf *dst,global const bf *term,uint n) {
    uint i=IDX;
    if(i<n/8)vstore8(pack8(wide8(vload8(i,dst))+wide8(vload8(i,term))),i,dst);
}
GROUP kernel void rms_columns8(global const bf *x,global const bf *dy,global const float *w,
               global const float *inv,global const float *a,global bf *dx,global float *part,
               uint rows,uint h,uint g,float offset,uint mode,uint stride) {
    uint c=IDX*8,lane=get_group_id(1);
    if(c>=h)return;
    float8 sw=offset+vload8(0,w+c),dw=0.f;
    uint ch=c/g,ng=h/g;
    for(uint r=lane;r<rows;r+=stride){
        uint i=r*h+c,j=r*ng+ch;
        float8 v=wide8(vload8(0,x+i)),delta=wide8(vload8(0,dy+i));
        float u=inv[j];
        dw+=delta*(v*u);
        if(mode) {
            ushort8 value=pack8((delta*sw)*u+a[j]*(v*2.f));
            if(mode==2)value=pack8(wide8(vload8(0,dx+i))+wide8(value));
            vstore8(value,0,dx+i);
        }
    }
    vstore8(dw,0,part+lane*h+c);
}
GROUP kernel void residual4(global const bf *residual,global const bf *x,global const bf *w,
                            global bf *out,uint width) {
    uint col=get_group_id(0)*get_local_size(0)*8+LID*8,row=get_group_id(1);
    if(col>=width)return;
    float8 u=wide8(vload8(0,x+row*width+col));
    #pragma unroll
    for(uint j=0;j<4;j++){
        uint pos=(row*4+j)*width+col;
        float8 z=wide8(pack8(u*widen(w[row*4+j])));
        vstore8(pack8(wide8(vload8(0,residual+pos))+z),0,out+pos);
    }
}
GROUP kernel void residual4_grad(global const bf *dy,global const bf *w,global bf *dx,uint width) {
    uint col=get_group_id(0)*get_local_size(0)*8+LID*8,row=get_group_id(1);
    if(col>=width)return;
    float8 u=0.f;
    #pragma unroll
    for(uint j=0;j<4;j++){
        float8 v=wide8(vload8(0,dy+(row*4+j)*width+col));
        u+=wide8(pack8(v*widen(w[row*4+j])));
    }
    vstore8(pack8(u),0,dx+row*width+col);
}
GROUP kernel void causal_filter4(global const bf *x,global const bf *dy,global float *grad,
                                uint rows,uint seq,uint channels,uint add) {
    uint c=IDX;
    if(c>=channels)return;
    float4 acc=0.f;
    for(uint batch=0;batch<rows;batch+=seq){
        float4 h=0.f;
        #pragma unroll 16
        for(uint j=0;j<seq;j++) {
            uint i=(batch+j)*channels+c;
            h=(float4)(h.yzw,widen(x[i]));
            acc+=h*widen(dy[i]);
        }
    }
    float4 out=as_float4(convert_uint4(intel_convert_bfloat164_as_ushort4(acc))<<16);
    if(add)out+=vload4(c,grad);
    vstore4(out,c,grad);
}

// Token cross entropy accumulates 64 strided streams, then folds
// opposite halves. Keep this topology distinct from a tensor mean.
GROUP kernel void token_mean(global const float *rows,global float *dst,uint count) {
    local float tmp[64];
    float v=0.f;
    for(uint i=LID;i<count;i+=64)v+=rows[i];
    float total=reduce_block(tmp,v);
    if(!LID)*dst=total/(float)count;
}

// Process four time steps for each channel, reusing the same rounded taps.
// Halo reads cannot cross a sequence boundary.
GROUP32 kernel void causal_four(global const bf *x,global const float *w,global bf *pre,
                               global bf *out,uint seq,uint channels) {
    uint col=IDX,start=get_group_id(1)*4;
    if(col>=channels)return;
    uint pos=start*channels+col;
    float4 wt=wide4(intel_convert_bfloat164_as_ushort4(vload4(col,w)));
    float4 h=(float4)(0.f);
    if(start%seq)h.yzw=(float3)(widen(x[pos-3*channels]),widen(x[pos-2*channels]),widen(x[pos-channels]));
    #pragma unroll
    for(uint j=0;j<4;j++,pos+=channels) {
        h=(float4)(h.yzw,widen(x[pos]));
        float4 v=wt*h;
        float z=rounded(((v.x+v.y)+v.z)+v.w);
        pre[pos]=narrow(z);
        out[pos]=narrow(z/(1.f+exp(-z)));
    }
}
inline bf causal_silu_grad(bf a,bf grad) {
    float z=widen(a),s=1.f/(1.f+exp(-z));
    return narrow((widen(grad)*s)*(1.f+z*(1.f-s)));
}
// The filter reduction consumes the same rounded adjoint. Recompute
// the three halo elements locally without reading another group's writes.
GROUP32 kernel void causal_four_back(global const bf *pre,global const bf *grad,global bf *dy,
                                   global const float *w,global bf *dx,uint seq,uint channels) {
    uint col=IDX,start=get_group_id(1)*4+3;
    if(col>=channels)return;
    uint pos=start*channels+col;
    float4 wt=wide4(intel_convert_bfloat164_as_ushort4(vload4(col,w)));
    float4 h=0.f;
    if((start+1)%seq) {
        #pragma unroll
        for(uint i=3;i>0;--i) {
            uint offset=pos+i*channels;
            h=(float4)(h.yzw,widen(causal_silu_grad(pre[offset],grad[offset])));
        }
    }
    #pragma unroll
    for(uint j=0;j<4;j++,pos-=channels) {
        bf g=causal_silu_grad(pre[pos],grad[pos]);
        dy[pos]=g;
        h=(float4)(h.yzw,widen(g));
        float4 v=wt*h;
        dx[pos]=narrow(((v.x+v.y)+v.z)+v.w);
    }
}
GROUP kernel void silu_grad8(global const bf *x,global const bf *dy,global bf *dx,uint n) {
    if(IDX<n/8) {
        float8 a=wide8(vload8(IDX,x)),s=1.f/(1.f+exp(-a));
        vstore8(pack8((wide8(vload8(IDX,dy))*s)*(1.f+a*(1.f-s))),IDX,dx);
    }
}

// Adjacent vocabulary rows may share a reduction tile. Only the first
// input position intersecting each tile writes its updated sum.
GROUP32 kernel void repair_tiles(global const bf *grad,global const int *ids,global float *sums,uint width) {
    uint row=WG,first=ids[row]*width,tile=first/2048+get_group_id(1),base=tile*2048;
    if(base>=first+width)return;
    int prior=0;
    for(uint i=LID;i<row;i+=128) {
        uint other=ids[i]*width;
        prior|=other<base+2048 && other+width>base;
    }
    if(work_group_any(prior))return;
    local float tmp[4];
    float8 x=wide8(vload8(LID,grad+base)),y=wide8(vload8(LID,grad+base+1024));
    float4 a=fma(x.even,x.even,x.odd*x.odd),b=fma(y.even,y.even,y.odd*y.odd);
    float s=((a.x+a.y)+(a.z+a.w))+((b.x+b.y)+(b.z+b.w));
    s=sub_group_reduce_add(s);
    if(!get_sub_group_local_id())tmp[get_sub_group_id()]=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!LID)sums[tile]=(tmp[0]+tmp[1])+(tmp[2]+tmp[3]);
}

// Interleave two K rows per VNNI word, in 128-column panels. A panel
// is private to the current adjoint and is never reused across updates.
GROUP32 kernel void paired_panel(global const bf* src,global bf* dst,uint k,uint h) {
    uint panel=get_group_id(0),row=get_group_id(1)*2;
    uint i=row*2*h+128*panel+LID;
    uint j=panel*k*128+row*256+LID*2;
    #pragma unroll
    for(uint r=0;r<2;r++){
        ushort2 word=(ushort2)(src[i+2*r*h],src[i+(2*r+1)*h]);
        vstore2(word,0,dst+j+256*r);
    }
}

// Recover a pair of BF16 exponents from a block-local base and radix.
// The low master word predicts the carry only when every element agrees.
inline uint min8u(uint8 a){
    uint4 b=min(a.lo,a.hi);uint2 c=min(b.lo,b.hi);return min(c.x,c.y);
}
inline uint max8u(uint8 a){
    uint4 b=max(a.lo,a.hi);uint2 c=max(b.lo,b.hi);return max(c.x,c.y);
}
inline uint8 unpack_plane(uint x){
    return ((uint8)(x)>>(uint8)(0,1,2,3,4,5,6,7))&1u;
}
inline uchar pack_plane(uint8 x){
    x=(x&1u)<<(uint8)(0,1,2,3,4,5,6,7);
    uint4 y=x.lo|x.hi;uint2 z=y.lo|y.hi;return (uchar)(z.x|z.y);
}
// Header bits 30 / 29 indicate 6 / 7-bit codes with implicit carry.
// The 8-bit code has explicit carry. Bit 31 selects two raw BF16 words.
// Each lane owns exactly the same byte ranges when reading and writing.
GROUP32 __attribute__((reqd_work_group_size(64,1,1)))
kernel void panel_adam(global const ulong *table,global const float *norm,global const float *h) {
    table+=(WG/32)*8;
    uint n=(uint)table[6],tile=(uint)table[7]+(WG%32);
    if(tile>=n/512)return;
    global bf* lo=(global bf*)table[0];
    global bf* hi=(global bf*)table[1];
    global const bf* grad=(global const bf*)table[2];
    global bf* first=(global bf*)table[3];
    global uchar* second=(global uchar*)table[4];
    global int* tags=(global int*)table[5];
    uint i=tile*64+LID,tag=as_uint(tags[tile]);
    ushort8 g0=as_ushort8(((global const uint4*)grad)[i]),low=as_ushort8(((global const uint4*)lo)[i]),a=as_ushort8(((global const uint4*)first)[i]),w=as_ushort8(((global const uint4*)hi)[i]);
    uint off=n/2+i;
    uint first4=((global uint*)second)[i];
    uint ex=second[off];
    uint rest=0;
    if(!(tag&(1u<<30))) {
        ex|=(uint)second[off+n/8]<<8;
        if(!(tag&(1u<<29)) || (tag>>31))rest=((global ushort*)(second+3*(n/4)))[i];
    }
    ushort4 head=(ushort4)(as_ushort2(first4),ex,rest);
    uint8 mb,vb;
    if(tag>>31) {
        mb=convert_uint8(a);
        vb=convert_uint8((ushort8)(head,as_ushort4(((global uint2*)(second+n))[i])));
    } else {
        uint span=(tag>>17)&511,inv=1+65535u/span;
        uint8 z=convert_uint8(a),code,carry;
        if(tag&(3u<<29)){
            uint packed=first4;
            code=((uint8)(packed)>>(uint8)(0,4,8,12,16,20,24,28))&15u;
            code|=((z>>10)&16u)|(unpack_plane(head.s2&255u)<<5);
            if(tag&(1u<<29))code|=unpack_plane(head.s2>>8)<<6;
            carry=convert_uint8(low)&32768u;
        }else{
            code=convert_uint8(as_uchar8(head));
            carry=(z<<1)&32768u;
        }
        uint8 rel=(code*inv)>>16;
        uint8 ve=(tag&255u)+code-rel*span;
        uint8 me=((ve+129u)>>1)+256u-rel-((tag>>8)&511u);
        mb=(z&0x807fu)|(me<<7);
        vb=((z>>7)&127u)|carry|(ve<<7);
    }

    uint8 hp=convert_uint8(w)-(vb>>15);
    float8 p=as_float8((hp<<16)|convert_uint8(low));
    float8 m=as_float8(mb<<16),v=as_float8((vb&32767u)<<16);
    float8 g=wide8(g0)*clip_h(norm,h);
    if(h[9]!=0.f) {
        m=fma((float8)(.1f),g-m,m);
        v=fma(.05f*g,g,.95f*v);
        p=p*h[0]-native_divide(h[1]*m,fma(native_sqrt(v),(float8)(h[2]),(float8)(1.e-8f)));
    } else {
        m=fma((float8)(h[4]),g-m,m);
        v=fma(h[5]*g,g,h[6]*v);
        p=p*h[0]-native_divide(h[1]*m,fma(native_sqrt(v),(float8)(h[2]),(float8)(h[7])));
    }
    ushort8 weight=pack8(p);
    uint8 bits=as_uint8(p);
    mb=convert_uint8(pack8(m));
    vb=convert_uint8(pack8(v))|((((bits>>16)^convert_uint8(weight))&1u)<<15);
    ((global uint4*)hi)[i]=as_uint4(weight);((global uint4*)lo)[i]=as_uint4(convert_ushort8(bits));
    uint8 ve=(vb>>7)&255u, me=((ve+129u)>>1)+256u-((mb>>7)&255u);
    uint left=work_group_reduce_min(min8u(ve));
    uint base=work_group_reduce_min(min8u(me));
    uint span=max(4u,work_group_reduce_max(max8u(ve))-left+1u);
    uint8 code=(me-base)*span+(ve-left);
    uint high=work_group_reduce_max(max8u(code));
    int excess=work_group_any(any(((vb^bits)&32768u)!=0));
    uint mark=left|(base<<8)|(span<<17);
    uint8 pair=(mb&0x807fu)|((vb&127u)<<7);
    if(high<128 && !excess) {
        mark|=high<64?1u<<30:1u<<29;
        uint8 z=(code&15u)<<(uint8)(0,4,8,12,16,20,24,28);
        uint4 y=z.lo|z.hi;uint2 q=y.lo|y.hi;
        ((global uint*)second)[i]=q.x|q.y;
        second[off]=pack_plane(code>>5);
        if(high>=64)second[off+n/8]=pack_plane(code>>6);
        ((global uint4*)first)[i]=as_uint4(convert_ushort8(pair|((code&16u)<<10)));
    }else{
        ushort4 h4;
        if(high<256) {
            ((global uint4*)first)[i]=as_uint4(convert_ushort8(pair|((vb&32768u)>>1)));
            h4=as_ushort4(convert_uchar8(code));
        }else {
            mark=1u<<31;
            ((global uint4*)first)[i]=as_uint4(convert_ushort8(mb));
            h4=convert_ushort4(vb.lo);
            ((global uint2*)(second+n))[i]=as_uint2(convert_ushort4(vb.hi));
        }
        ((global uint*)second)[i]=as_uint(h4.lo);
        second[off]=(uchar)h4.s2;
        second[off+n/8]=(uchar)(h4.s2>>8);
        ((global ushort*)(second+3*(n/4)))[i]=h4.s3;
    }
    if(!LID)tags[tile]=as_int(mark);
}

// One workgroup per contiguous parameter span. A missing second moment
// selects momentum SGD with coupled L2 decay. Both use FP32 master weights.
GROUP32 kernel void update_fp32(global const ulong *plan,global const float *norm,
                               global const float *h,float decay,float momentum) {
    plan+=8*WG;
    global float *master=(global float*)plan[0];
    global bf *weight=(global bf*)plan[1];
    global float *first=(global float*)plan[3];
    global float *second=(global float*)plan[4];
    const uint base=plan[5],len=plan[6],vector=plan[7];
    const float factor=clip_h(norm,h);
    for(uint j=LID;j<len;j+=256){
        uint i=base+j;
        float g=(vector?((global const float*)plan[2])[i]:widen(((global const bf*)plan[2])[i]))*factor;
        float p=master[i],m=first[i];
        if(plan[4]) {
            float v=second[i];
            p=adamw(p,g,&m,&v,h);
            second[i]=v;
        } else {
            m=fma(momentum,m,fma(decay,p,g));
            p=fma(-h[3],m,p);
        }
        first[i]=m;master[i]=p;
        if(!vector)weight[i]=narrow(p);
    }
}

// ============================================================================
// Generalized XMX tail GEMM, 2D pad/unpad, masked CE/vocab helpers,
// compact 128-tile AdamW, fused gated mixture, LayerNorm, GroupNorm, GELU,
// transpose, permute3d, concat, slice, broadcast binary ops & grad accumulation.
// ============================================================================

GROUP __attribute__((reqd_work_group_size(128,1,1)))
kernel void xmx_tail(global const bf* a, global const bf* b, global bf* out,
                     uint m, uint k, uint n, uint op) {
    local ushort slm_a[32 * 33];
    local ushort slm_b[32 * 33];
    uint n0 = get_group_id(0) * 32, m0 = get_group_id(1) * 32, batch = get_group_id(2);
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sg_r = sg >> 1, sg_c = sg & 1;
    a += (size_t)batch * m * k;
    b += (size_t)batch * k * n;
    out += (size_t)batch * m * n;
    float8 acc = 0.f;
    for (uint kb = 0; kb < k; kb += 32) {
        #pragma unroll
        for (uint t = 0; t < 8; ++t) {
            uint idx = lid + t * 128, r = idx >> 5, c = idx & 31;
            uint gm = m0 + r, gk = kb + c;
            ushort va = 0;
            if (gm < m && gk < k)
                va = (op == 2) ? a[(size_t)gk * m + gm] : a[(size_t)gm * k + gk];
            slm_a[r * 33 + c] = va;

            uint bk = kb + r, bn = n0 + c;
            ushort vb = 0;
            if (bk < k && bn < n)
                vb = (op == 1) ? b[(size_t)bn * k + bk] : b[(size_t)bk * n + bn];
            slm_b[r * 33 + c] = vb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint step = 0; step < 2; ++step) {
            uint ko = step * 16;
            short8 ra;
            #pragma unroll
            for (uint l = 0; l < 8; ++l)
                ra[l] = as_short(slm_a[(sg_r * 8 + l) * 33 + ko + lane]);
            ushort16 rb;
            #pragma unroll
            for (uint p = 0; p < 16; ++p)
                rb[p] = slm_b[(ko + p) * 33 + sg_c * 16 + lane];
            acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ra, as_int8(rb), acc);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    uint gn = n0 + sg_c * 16 + lane;
    if (gn < n) {
        #pragma unroll
        for (uint l = 0; l < 8; ++l) {
            uint gm = m0 + sg_r * 8 + l;
            if (gm < m) out[(size_t)gm * n + gn] = narrow(acc[l]);
        }
    }
}

GROUP kernel void pad_2d(global const bf* src, global bf* dst,
                         uint r, uint c, uint rp, uint cp, uint batches) {
    size_t i = IDX, total = (size_t)batches * rp * cp;
    if (i >= total) return;
    uint b = (uint)(i / ((size_t)rp * cp));
    size_t rem = i % ((size_t)rp * cp);
    uint row = (uint)(rem / cp), col = (uint)(rem % cp);
    dst[i] = (row < r && col < c) ? src[((size_t)b * r + row) * c + col] : 0;
}

GROUP kernel void unpad_2d(global const bf* src, global bf* dst,
                           uint r, uint c, uint rp, uint cp, uint batches) {
    size_t i = IDX, total = (size_t)batches * r * c;
    if (i >= total) return;
    uint b = (uint)(i / ((size_t)r * c));
    size_t rem = i % ((size_t)r * c);
    uint row = (uint)(rem / c), col = (uint)(rem % c);
    dst[i] = src[((size_t)b * rp + row) * cp + col];
}

// Compact 128-element AdamW tile supporting custom beta1/beta2/eps/max_grad_norm.
GROUP __attribute__((reqd_work_group_size(16,1,1)))
kernel void packed_adam_cl(global bf* lo, global bf* w, global const bf* grad,
                           global bf* first, global bf* second,
                           global const float* norm, global const float* h,
                           global int* tags, global bf* high) {
    uint tile = WG, lane = LID, base = tile * 128;
    int tag = tags[tile];
    float scale = clip_h(norm, h);
    uint m_bits[8], v_bits[8];
    float p_val[8];
    global const uchar* codes = (global const uchar*)(second + tile * 64);
    for (uint j = 0; j < 8; ++j) {
        uint idx = j * 16 + lane;
        uint mu = first[base + idx], vu;
        if (tag < 0) {
            vu = idx < 64 ? second[tile * 64 + idx] : high[tile * 64 + (idx - 64)];
        } else {
            uint e = codes[idx];
            vu = (mu & 0x807fu) | ((((uint)tag & 255u) + (e & 15u)) << 7);
            mu = ((mu >> 8) & 127u) | ((mu & 128u) << 8) | (((((uint)tag >> 8) & 255u) + (e >> 4)) << 7);
        }
        uint carry = vu >> 15;
        uint p_u32 = (((uint)w[base + idx] - carry) << 16) | (uint)lo[base + idx];
        float p = as_float(p_u32);
        float m = as_float(mu << 16);
        float v = as_float((vu & 0x7fffu) << 16);
        float g = widen(grad[base + idx]) * scale;
        p = adamw(p, g, &m, &v, h);
        p_val[j] = p;
        bf w_bf = narrow(p);
        uint new_bits = as_uint(p);
        w[base + idx] = w_bf;
        lo[base + idx] = (bf)(new_bits & 0xffffu);
        uint new_carry = (((new_bits >> 16) ^ (uint)w_bf) & 1u) << 15;
        m_bits[j] = narrow(m);
        v_bits[j] = (uint)narrow(v) | new_carry;
    }
    uint min_me = 255u, max_me = 0u, min_ve = 255u, max_ve = 0u;
    for (uint j = 0; j < 8; ++j) {
        uint me = (m_bits[j] >> 7) & 255u, ve = (v_bits[j] >> 7) & 255u;
        min_me = min(min_me, me); max_me = max(max_me, me);
        min_ve = min(min_ve, ve); max_ve = max(max_ve, ve);
    }
    min_me = sub_group_reduce_min(min_me); max_me = sub_group_reduce_max(max_me);
    min_ve = sub_group_reduce_min(min_ve); max_ve = sub_group_reduce_max(max_ve);
    if ((max_me - min_me) < 16u && (max_ve - min_ve) < 16u) {
        if (lane == 0) tags[tile] = (int)((min_me << 8) | min_ve);
        global uchar* dst_codes = (global uchar*)(second + tile * 64);
        for (uint j = 0; j < 8; ++j) {
            uint idx = j * 16 + lane;
            uint me = ((m_bits[j] >> 7) & 255u) - min_me;
            uint ve = ((v_bits[j] >> 7) & 255u) - min_ve;
            dst_codes[idx] = (uchar)((me << 4) | ve);
            uint m_rot = ((m_bits[j] >> 8) | (m_bits[j] << 8)) & 0x7f80u;
            first[base + idx] = (bf)(m_rot | (v_bits[j] & 0x807fu));
        }
    } else {
        if (lane == 0) tags[tile] = -1;
        for (uint j = 0; j < 8; ++j) {
            uint idx = j * 16 + lane;
            first[base + idx] = (bf)m_bits[j];
            if (idx < 64) second[tile * 64 + idx] = (bf)v_bits[j];
            else high[tile * 64 + (idx - 64)] = (bf)v_bits[j];
        }
    }
}

// Dynamic valid-target count for ignore_index < 0 across static graph replays.
GROUP32 kernel void count_valid_labels(global const int* labels, global float* valid_info,
                                       uint rows, uint cols, uint round_neg_bf) {
    local int counts[256];
    local int bads[256];
    int valid = 0, bad = 0;
    for (uint i = LID; i < rows; i += 256) {
        int id = labels[i];
        if (id >= (int)cols) bad = 1;
        else if (id >= 0) valid += 1;
    }
    counts[LID] = valid;
    bads[LID] = bad;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128; s; s >>= 1) {
        if (LID < s) {
            counts[LID] += counts[LID + s];
            bads[LID] |= bads[LID + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (LID == 0) {
        if (bads[0]) {
            valid_info[0] = NAN;
            valid_info[1] = NAN;
        } else if (counts[0] == 0) {
            valid_info[0] = 0.f;
            valid_info[1] = 0.f;
        } else {
            float cnt = (float)counts[0];
            valid_info[0] = round_neg_bf ? rounded(-1.f / cnt) : (1.f / cnt);
            valid_info[1] = cnt;
        }
    }
}

GROUP kernel void token_mean_masked(global const float *rows, global const float *valid_info,
                                    global float *dst, uint count) {
    local float tmp[64];
    float v = 0.f;
    for (uint i = LID; i < count; i += 64) v += rows[i];
    float total = reduce_block(tmp, v);
    if (!LID) {
        float denom = valid_info[1];
        *dst = isnan(denom) ? NAN : (denom > 0.f ? total / denom : 0.f);
    }
}

GROUP32 kernel void classification_masked(global const bf* y, global const int* labels,
        global const float* valid_info, global bf* grad, global float* rows,
        uint m, uint c, uint write_grad) {
    local float tmp[256];
    y += (size_t)WG * c;
    grad += (size_t)WG * c;
    int label = labels[WG];
    if (label < 0) {
        if (!LID) rows[WG] = 0.f;
        if (write_grad) for (uint i = LID; i < c; i += 256) grad[i] = 0;
        return;
    }
    if (label >= (int)c) {
        if (!LID) rows[WG] = NAN;
        if (write_grad) for (uint i = LID; i < c; i += 256) grad[i] = 0;
        return;
    }
    float peak = -INFINITY;
    for (uint i = LID; i < c; i += 256) peak = max(peak, widen(y[i]));
    tmp[LID] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 128; step; step /= 2) {
        if (LID < step) tmp[LID] = max(tmp[LID], tmp[LID + step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    peak = tmp[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float s = 0;
    for (uint i = LID; i < c; i += 256) s += exp(widen(y[i]) - peak);
    float l = log(reduce_block(tmp, s));
    if (!LID) rows[WG] = l - (widen(y[label]) - peak);
    if (write_grad) {
        float scale = valid_info[0];
        for (uint i = LID; i < c; i += 256) {
            float p = exp((widen(y[i]) - peak) - l);
            grad[i] = narrow(fma(p, scale, i == (uint)label ? -scale : 0.f));
        }
    }
}

GROUP32 kernel void mean_loss_masked(global const float* partial, global const float* valid_info,
                                     global float* dst, uint groups) {
    local float tmp[1024];
    float sum = ordered_sum(partial, groups, tmp);
    if (!LID) {
        float denom = valid_info[1];
        *dst = isnan(denom) ? NAN : (denom > 0.f ? sum * (1.f / denom) : 0.f);
    }
}

GROUP32 kernel void mse_eval(global const bf* y, global const float* target,
                             global float* partial, uint n) {
    local float tmp[1024];
    float4 s = 0.f;
    uint i = IDX;
    for (; i < n / 4; i += get_global_size(0)) {
        ushort4 a = vload4(i, y);
        float4 v = as_float4(convert_uint4(a) << 16);
        float4 err = v - vload4(i, target);
        s += err * err;
    }
    if (IDX < n % 4) {
        i = n - n % 4 + IDX;
        float err = widen(y[i]) - target[i];
        s.s0 += err * err;
    }
    float local_sum = ((s.x + s.y) + s.z) + s.w;
    float sum = mean_tile(local_sum, tmp);
    if (!LID) partial[WG] = sum;
}

GROUP kernel void accum_bf_to_f32(global const bf* tile, global float* accum,
                                  global bf* final_out, uint n, uint is_last) {
    uint i = get_global_id(0);
    if (i >= n) return;
    float s = accum[i] + widen(tile[i]);
    accum[i] = s;
    if (is_last) final_out[i] = narrow(s);
}

// Generalized SLM-tiled 128-thread XMX fused projected mixture (arbitrary rows/width/k/streams).
GROUP __attribute__((reqd_work_group_size(128,1,1)))
kernel void gated_mix_fwd(global const bf* low, global const bf* up, global const bf* x,
                          global bf* y, uint rows, uint k, uint width, uint streams) {
    local ushort slm_a[32 * 33];
    local ushort slm_b[32 * 33];
    uint col0 = get_group_id(0) * 32, row0 = get_group_id(1) * 32;
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sg_r = sg >> 1, sg_c = sg & 1;
    uint out_col = col0 + sg_c * 16 + lane;
    uint x_cols = streams * width;
    float8 total = 0.f;
    for (uint st = 0; st < streams; ++st) {
        float8 acc = 0.f;
        for (uint kb = 0; kb < k; kb += 32) {
            #pragma unroll
            for (uint t = 0; t < 8; ++t) {
                uint idx = lid + t * 128, r = idx >> 5, c = idx & 31;
                uint gm = row0 + r, gk = kb + c;
                slm_a[r * 33 + c] = (gm < rows && gk < k) ? low[(size_t)gm * k + gk] : 0;
                uint bk = kb + r, bn = col0 + c;
                slm_b[r * 33 + c] = (bk < k && bn < width) ? up[(size_t)(st * width + bn) * k + bk] : 0;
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
        if (out_col < width) {
            uint up_row = st * width + out_col;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                uint gr = row0 + sg_r * 8 + r;
                if (gr < rows) {
                    float logit = widen(narrow(acc[r]));
                    float s = sigmoid_bf(logit);
                    float xv = widen(x[(size_t)gr * x_cols + up_row]);
                    total[r] += rounded(xv * s);
                }
            }
        }
    }
    if (out_col < width) {
        float inv_s = 1.f / (float)streams;
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            uint gr = row0 + sg_r * 8 + r;
            if (gr < rows) y[(size_t)gr * width + out_col] = narrow(total[r] * inv_s);
        }
    }
}

GROUP __attribute__((reqd_work_group_size(128,1,1)))
kernel void gated_mix_bwd(global const bf* low, global const bf* up, global const bf* x,
                          global const bf* dy, global bf* dx, global bf* dz,
                          uint rows, uint k, uint width, uint streams) {
    local ushort slm_a[32 * 33];
    local ushort slm_b[32 * 33];
    uint col0 = get_group_id(0) * 32, row0 = get_group_id(1) * 32;
    uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    uint sg_r = sg >> 1, sg_c = sg & 1;
    uint out_col = col0 + sg_c * 16 + lane;
    uint x_cols = streams * width;
    float d_scaled[8];
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        uint gr = row0 + sg_r * 8 + r;
        d_scaled[r] = (gr < rows && out_col < width)
            ? rounded(widen(dy[(size_t)gr * width + out_col]) / (float)streams) : 0.f;
    }
    for (uint st = 0; st < streams; ++st) {
        float8 acc = 0.f;
        for (uint kb = 0; kb < k; kb += 32) {
            #pragma unroll
            for (uint t = 0; t < 8; ++t) {
                uint idx = lid + t * 128, r = idx >> 5, c = idx & 31;
                uint gm = row0 + r, gk = kb + c;
                slm_a[r * 33 + c] = (gm < rows && gk < k) ? low[(size_t)gm * k + gk] : 0;
                uint bk = kb + r, bn = col0 + c;
                slm_b[r * 33 + c] = (bk < k && bn < width) ? up[(size_t)(st * width + bn) * k + bk] : 0;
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
        if (out_col < width) {
            uint up_row = st * width + out_col;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                uint gr = row0 + sg_r * 8 + r;
                if (gr < rows) {
                    size_t pos = (size_t)gr * x_cols + up_row;
                    float logit = widen(narrow(acc[r]));
                    float s = sigmoid_bf(logit);
                    dx[pos] = narrow(d_scaled[r] * s);
                    dz[pos] = narrow(sigmoid_adj(rounded(d_scaled[r] * widen(x[pos])), s));
                }
            }
        }
    }
}

// LayerNorm (row or group-within-row mean + variance normalization with FP32 gamma & beta).
GROUP32 kernel void layer_norm_fwd(global const bf* x, global const float* gamma, global const float* beta,
                                   global bf* y, global float* mean, global float* inv,
                                   uint rows, uint cols, uint g, float eps) {
    uint r = IDX / 32, lane = IDX % 32;
    if (r >= rows) return;
    global const bf* xr = x + (size_t)r * g;
    global bf* yr = y + (size_t)r * g;
    float sum = 0.f;
    for (uint j = lane; j < g; j += 32) sum += widen(xr[j]);
    float mu = adjacent32(sum) * (1.f / (float)g);
    float vsum = 0.f;
    for (uint j = lane; j < g; j += 32) {
        float d = widen(xr[j]) - mu;
        vsum = fma(d, d, vsum);
    }
    float rstd = rsqrt(adjacent32(vsum) * (1.f / (float)g) + eps);
    if (!lane) { mean[r] = mu; inv[r] = rstd; }
    uint c0 = ((size_t)r * g) % cols;
    for (uint j = lane; j < g; j += 32) {
        float nrm = (widen(xr[j]) - mu) * rstd;
        yr[j] = narrow(fma(nrm, gamma[c0 + j], beta[c0 + j]));
    }
}

GROUP32 kernel void layer_norm_bwd_dx(global const bf* x, global const bf* dy, global const float* gamma,
                                      global const float* mean, global const float* inv, global bf* dx,
                                      uint rows, uint cols, uint g, uint accum) {
    uint r = IDX / 32, lane = IDX % 32;
    if (r >= rows) return;
    global const bf* xr = x + (size_t)r * g;
    global const bf* dyr = dy + (size_t)r * g;
    global bf* dxr = dx + (size_t)r * g;
    float mu = mean[r], rstd = inv[r];
    uint c0 = ((size_t)r * g) % cols;
    float s1 = 0.f, s2 = 0.f;
    for (uint j = lane; j < g; j += 32) {
        float dy_g = widen(dyr[j]) * gamma[c0 + j];
        float x_hat = (widen(xr[j]) - mu) * rstd;
        s1 += dy_g;
        s2 = fma(dy_g, x_hat, s2);
    }
    float m1 = adjacent32(s1) * (1.f / (float)g);
    float m2 = adjacent32(s2) * (1.f / (float)g);
    for (uint j = lane; j < g; j += 32) {
        float dy_g = widen(dyr[j]) * gamma[c0 + j];
        float x_hat = (widen(xr[j]) - mu) * rstd;
        float val = (dy_g - m1 - x_hat * m2) * rstd;
        dxr[j] = accum ? narrow(widen(dxr[j]) + rounded(val)) : narrow(val);
    }
}

GROUP kernel void layer_norm_bwd_wb(global const bf* x, global const bf* dy,
                                    global const float* mean, global const float* inv,
                                    global float* dgamma, global float* dbeta,
                                    uint x_rows, uint cols, uint g, uint add_g, uint add_b) {
    uint c = IDX;
    if (c >= cols) return;
    uint ng = cols / g, grp = c / g;
    float dg = 0.f, db = 0.f;
    for (uint r = 0; r < x_rows; ++r) {
        uint stat_idx = r * ng + grp;
        size_t pos = (size_t)r * cols + c;
        float d = widen(dy[pos]);
        float x_hat = (widen(x[pos]) - mean[stat_idx]) * inv[stat_idx];
        dg = fma(d, x_hat, dg);
        db += d;
    }
    dgamma[c] = add_g ? dgamma[c] + dg : dg;
    dbeta[c] = add_b ? dbeta[c] + db : db;
}

// GroupNorm on NHWC flattened [batches * spatial, cols], normalizing each (batch, group).
GROUP32 kernel void group_norm_fwd(global const bf* x, global const float* gamma, global const float* beta,
                                   global bf* y, global float* mean, global float* inv,
                                   uint batches, uint spatial, uint cols, uint groups, float eps) {
    local float scratch[256];
    uint bg = WG;
    if (bg >= batches * groups) return;
    uint b = bg / groups, grp = bg % groups, cg = cols / groups;
    uint elems = spatial * cg;
    global const bf* xb = x + (size_t)b * spatial * cols + grp * cg;
    global bf* yb = y + (size_t)b * spatial * cols + grp * cg;
    float sum = 0.f;
    for (uint i = LID; i < elems; i += 256) {
        uint p = i / cg, ch = i % cg;
        sum += widen(xb[(size_t)p * cols + ch]);
    }
    float mu = reduce_block(scratch, sum) / (float)elems;
    barrier(CLK_LOCAL_MEM_FENCE);
    float vsum = 0.f;
    for (uint i = LID; i < elems; i += 256) {
        uint p = i / cg, ch = i % cg;
        float d = widen(xb[(size_t)p * cols + ch]) - mu;
        vsum = fma(d, d, vsum);
    }
    float rstd = rsqrt(reduce_block(scratch, vsum) / (float)elems + eps);
    if (!LID) { mean[bg] = mu; inv[bg] = rstd; }
    for (uint i = LID; i < elems; i += 256) {
        uint p = i / cg, ch = i % cg, full_c = grp * cg + ch;
        float x_hat = (widen(xb[(size_t)p * cols + ch]) - mu) * rstd;
        yb[(size_t)p * cols + ch] = narrow(fma(x_hat, gamma[full_c], beta[full_c]));
    }
}

GROUP32 kernel void group_norm_bwd_dx(global const bf* x, global const bf* dy, global const float* gamma,
                                      global const float* mean, global const float* inv, global bf* dx,
                                      uint batches, uint spatial, uint cols, uint groups, uint accum) {
    local float scratch[256];
    uint bg = WG;
    if (bg >= batches * groups) return;
    uint b = bg / groups, grp = bg % groups, cg = cols / groups, elems = spatial * cg;
    global const bf* xb = x + (size_t)b * spatial * cols + grp * cg;
    global const bf* dyb = dy + (size_t)b * spatial * cols + grp * cg;
    global bf* dxb = dx + (size_t)b * spatial * cols + grp * cg;
    float mu = mean[bg], rstd = inv[bg];
    float s1 = 0.f, s2 = 0.f;
    for (uint i = LID; i < elems; i += 256) {
        uint p = i / cg, ch = i % cg, full_c = grp * cg + ch;
        float dy_g = widen(dyb[(size_t)p * cols + ch]) * gamma[full_c];
        float x_hat = (widen(xb[(size_t)p * cols + ch]) - mu) * rstd;
        s1 += dy_g;
        s2 = fma(dy_g, x_hat, s2);
    }
    float m1 = reduce_block(scratch, s1) / (float)elems;
    barrier(CLK_LOCAL_MEM_FENCE);
    float m2 = reduce_block(scratch, s2) / (float)elems;
    for (uint i = LID; i < elems; i += 256) {
        uint p = i / cg, ch = i % cg, full_c = grp * cg + ch;
        size_t off = (size_t)p * cols + ch;
        float dy_g = widen(dyb[off]) * gamma[full_c];
        float x_hat = (widen(xb[off]) - mu) * rstd;
        float val = (dy_g - m1 - x_hat * m2) * rstd;
        dxb[off] = accum ? narrow(widen(dxb[off]) + rounded(val)) : narrow(val);
    }
}

GROUP kernel void group_norm_bwd_wb(global const bf* x, global const bf* dy,
                                    global const float* mean, global const float* inv,
                                    global float* dgamma, global float* dbeta,
                                    uint batches, uint spatial, uint cols, uint groups,
                                    uint add_g, uint add_b) {
    uint c = IDX;
    if (c >= cols) return;
    uint cg = cols / groups, grp = c / cg;
    float dg = 0.f, db = 0.f;
    for (uint b = 0; b < batches; ++b) {
        float mu = mean[b * groups + grp], rstd = inv[b * groups + grp];
        size_t base = (size_t)b * spatial * cols + c;
        for (uint p = 0; p < spatial; ++p) {
            float d = widen(dy[base + (size_t)p * cols]);
            float x_hat = (widen(x[base + (size_t)p * cols]) - mu) * rstd;
            dg = fma(d, x_hat, dg);
            db += d;
        }
    }
    dgamma[c] = add_g ? dgamma[c] + dg : dg;
    dbeta[c] = add_b ? dbeta[c] + db : db;
}

// GELU (exact erf and tanh approximation) forward & backward.
GROUP kernel void gelu_fwd(global const bf* x, global bf* y, uint n, uint approx) {
    uint i = IDX;
    if (i >= n) return;
    float v = widen(x[i]);
    if (approx) {
        float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y[i] = narrow(0.5f * v * (1.f + tanh(u)));
    } else {
        y[i] = narrow(0.5f * v * (1.f + erf(v * 0.7071067811865475f)));
    }
}

GROUP kernel void gelu_bwd(global const bf* x, global const bf* dy, global bf* dx,
                           uint n, uint approx, uint accum) {
    uint i = IDX;
    if (i >= n) return;
    float v = widen(x[i]), d = widen(dy[i]), grad;
    if (approx) {
        float v2 = v * v;
        float u = 0.7978845608028654f * (v + 0.044715f * v * v2);
        float th = tanh(u);
        float sech2 = 1.f - th * th;
        float du = 0.7978845608028654f * (1.f + 0.134145f * v2);
        grad = d * (0.5f * (1.f + th) + 0.5f * v * sech2 * du);
    } else {
        float cdf = 0.5f * (1.f + erf(v * 0.7071067811865475f));
        float pdf = 0.3989422804014327f * exp(-0.5f * v * v);
        grad = d * (cdf + v * pdf);
    }
    dx[i] = accum ? narrow(widen(dx[i]) + rounded(grad)) : narrow(grad);
}

// Tiled SLM bank-conflict-free 2D batched transpose: [batches, rows, cols] -> [batches, cols, rows]
GROUP __attribute__((reqd_work_group_size(256,1,1)))
kernel void transpose_2d(global const bf* src, global bf* dst,
                         uint rows, uint cols, uint batches, uint accum) {
    local ushort tile[16][17];
    uint lx = LID & 15, ly = LID >> 4;
    uint c0 = get_group_id(0) * 16, r0 = get_group_id(1) * 16, b = get_group_id(2);
    src += (size_t)b * rows * cols;
    dst += (size_t)b * rows * cols;
    if (r0 + ly < rows && c0 + lx < cols)
        tile[ly][lx] = src[(size_t)(r0 + ly) * cols + (c0 + lx)];
    barrier(CLK_LOCAL_MEM_FENCE);
    uint dr = c0 + ly, dc = r0 + lx;
    if (dr < cols && dc < rows) {
        ushort val = tile[lx][ly];
        size_t pos = (size_t)dr * rows + dc;
        dst[pos] = accum ? narrow(widen(dst[pos]) + widen(val)) : val;
    }
}

GROUP kernel void permute_3d(global const bf* src, global bf* dst, uint total,
                             uint d0, uint d1, uint d2, uint p0, uint p1, uint p2, uint accum) {
    uint i = IDX;
    if (i >= total) return;
    uint dims[3] = {d0, d1, d2};
    uint od1 = dims[p1], od2 = dims[p2];
    uint o0 = i / (od1 * od2), rem = i % (od1 * od2);
    uint o1 = rem / od2, o2 = rem % od2;
    uint idx[3];
    idx[p0] = o0; idx[p1] = o1; idx[p2] = o2;
    ushort val = src[((size_t)idx[0] * d1 + idx[1]) * d2 + idx[2]];
    dst[i] = accum ? narrow(widen(dst[i]) + widen(val)) : val;
}

GROUP kernel void concat_axis1(global bf* a, global bf* b, global bf* y,
                               uint total, uint ca, uint cb, uint reverse,
                               uint accum_a, uint accum_b) {
    uint i = IDX;
    if (i >= total) return;
    uint c_all = ca + cb, r = i / c_all, c = i % c_all;
    if (!reverse) {
        y[i] = (c < ca) ? a[(size_t)r * ca + c] : b[(size_t)r * cb + (c - ca)];
    } else {
        ushort dy = y[i];
        if (c < ca) {
            size_t pa = (size_t)r * ca + c;
            if (accum_a == 1) a[pa] = dy;
            else if (accum_a == 2) a[pa] = narrow(widen(a[pa]) + widen(dy));
        } else {
            size_t pb = (size_t)r * cb + (c - ca);
            if (accum_b == 1) b[pb] = dy;
            else if (accum_b == 2) b[pb] = narrow(widen(b[pb]) + widen(dy));
        }
    }
}

GROUP kernel void slice_2d(global const bf* src, global bf* dst, uint total_sub,
                           uint full_cols, uint r0, uint sub_rows, uint c0, uint sub_cols,
                           uint scatter, uint accum) {
    uint i = IDX;
    if (i >= total_sub) return;
    uint sr = i / sub_cols, sc = i % sub_cols;
    size_t full_pos = (size_t)(r0 + sr) * full_cols + (c0 + sc);
    if (!scatter) {
        dst[i] = src[full_pos];
    } else {
        ushort val = src[i];
        dst[full_pos] = accum ? narrow(widen(dst[full_pos]) + widen(val)) : val;
    }
}

// Elementwise add (0), sub (1), mul (2) with arbitrary 2D broadcasting ([R,C], [1,C], [R,1], [1,1]).
GROUP kernel void bcast_binary_fwd(global const bf* a, global const bf* b, global bf* y,
                                   uint out_r, uint out_c, uint ar, uint ac, uint br, uint bc,
                                   uint op_code) {
    size_t i = IDX, total = (size_t)out_r * out_c;
    if (i >= total) return;
    uint r = (uint)(i / out_c), c = (uint)(i % out_c);
    float va = widen(a[(size_t)(ar == 1 ? 0 : r) * ac + (ac == 1 ? 0 : c)]);
    float vb = widen(b[(size_t)(br == 1 ? 0 : r) * bc + (bc == 1 ? 0 : c)]);
    float res = (op_code == 0) ? (va + vb) : ((op_code == 1) ? (va - vb) : (va * vb));
    y[i] = narrow(res);
}

GROUP kernel void bcast_binary_bwd(global const bf* a, global const bf* b, global const bf* dy,
                                   global bf* dt, uint out_r, uint out_c,
                                   uint ar, uint ac, uint br, uint bc,
                                   uint op_code, uint which_arg, uint accum) {
    uint tr = which_arg == 0 ? ar : br, tc = which_arg == 0 ? ac : bc;
    size_t ti = IDX, t_total = (size_t)tr * tc;
    if (ti >= t_total) return;
    uint r_start = (tr == 1) ? 0 : (uint)(ti / tc), r_end = (tr == 1) ? out_r : (r_start + 1);
    uint c_start = (tc == 1) ? 0 : (uint)(ti % tc), c_end = (tc == 1) ? out_c : (c_start + 1);
    float sum = 0.f;
    for (uint r = r_start; r < r_end; ++r) {
        for (uint c = c_start; c < c_end; ++c) {
            float d = widen(dy[(size_t)r * out_c + c]);
            float term;
            if (op_code == 0) term = d;
            else if (op_code == 1) term = (which_arg == 0) ? d : -d;
            else {
                float other = (which_arg == 0)
                    ? widen(b[(size_t)(br == 1 ? 0 : r) * bc + (bc == 1 ? 0 : c)])
                    : widen(a[(size_t)(ar == 1 ? 0 : r) * ac + (ac == 1 ? 0 : c)]);
                term = rounded(d * other);
            }
            sum += term;
        }
    }
    dt[ti] = accum ? narrow(widen(dt[ti]) + rounded(sum)) : narrow(sum);
}

GROUP kernel void scale_bf(global const bf* x, global bf* y, uint n, float factor, uint accum) {
    uint i = IDX;
    if (i >= n) return;
    float v = widen(x[i]) * factor;
    y[i] = accum ? narrow(widen(y[i]) + rounded(v)) : narrow(v);
}

// Multi-microbatch FP32 gradient accumulation & averaging descriptor kernels.
GROUP kernel void accum_grads(global const ulong* plan) {
    plan += 4 * WG;
    global const void* grad = (global const void*)plan[0];
    global float* accum = (global float*)plan[1];
    uint len = (uint)plan[2], is_vec = (uint)plan[3];
    for (uint j = LID; j < len; j += 256) {
        float g = is_vec ? ((global const float*)grad)[j] : widen(((global const bf*)grad)[j]);
        accum[j] += g;
    }
}

GROUP kernel void finalize_accum_grads(global const ulong* plan, global const float* inv_count) {
    plan += 4 * WG;
    global void* grad = (global void*)plan[0];
    global float* accum = (global float*)plan[1];
    uint len = (uint)plan[2], is_vec = (uint)plan[3];
    float scale = *inv_count;
    for (uint j = LID; j < len; j += 256) {
        float avg = accum[j] * scale;
        accum[j] = 0.f;
        if (is_vec) ((global float*)grad)[j] = avg;
        else ((global bf*)grad)[j] = narrow(avg);
    }
}

// 4D tensor permutation (e.g. NHWC <-> NCHW, BTHD <-> BHTD).
GROUP kernel void permute_4d(global const bf* src, global bf* dst, uint total,
                             uint d0, uint d1, uint d2, uint d3,
                             uint p0, uint p1, uint p2, uint p3, uint accum) {
    uint i = IDX;
    if (i >= total) return;
    uint dims[4] = {d0, d1, d2, d3};
    uint od1 = dims[p1], od2 = dims[p2], od3 = dims[p3];
    uint s0 = od1 * od2 * od3, s1 = od2 * od3;
    uint o0 = i / s0, rem0 = i % s0;
    uint o1 = rem0 / s1, rem1 = rem0 % s1;
    uint o2 = rem1 / od3, o3 = rem1 % od3;
    uint idx[4];
    idx[p0] = o0; idx[p1] = o1; idx[p2] = o2; idx[p3] = o3;
    size_t pos = (((size_t)idx[0] * d1 + idx[1]) * d2 + idx[2]) * d3 + idx[3];
    ushort val = src[pos];
    dst[i] = accum ? narrow(widen(dst[i]) + widen(val)) : val;
}

// Counter-based O(1)-memory Philox-2x32-10 PRNG for deterministic GPU dropout.
inline float philox2x32_u01(uint c0, uint c1, uint k0) {
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint hi = mul_hi(0xD256D193u, c0);
        uint lo = 0xD256D193u * c0;
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9u;
    }
    return (float)(c0 >> 8) * (1.f / 16777216.f);
}

GROUP kernel void advance_rng(global ulong* counter) {
    if (IDX == 0) counter[0] += 1ul;
}

GROUP kernel void dropout_fwd(global const bf* x, global bf* y, global const ulong* step_counter,
                              uint n, float p, float scale, ulong key) {
    uint i = IDX;
    if (i >= n) return;
    ulong st = step_counter[0];
    uint c1 = (uint)st ^ (uint)(key >> 32);
    uint k0 = (uint)key ^ (uint)(st >> 32);
    float u = philox2x32_u01(i, c1, k0);
    y[i] = (u >= p) ? narrow(widen(x[i]) * scale) : (bf)0;
}

GROUP kernel void dropout_bwd(global const bf* dy, global bf* dx, global const ulong* step_counter,
                              uint n, float p, float scale, ulong key, uint accum) {
    uint i = IDX;
    if (i >= n) return;
    ulong st = step_counter[0];
    uint c1 = (uint)st ^ (uint)(key >> 32);
    uint k0 = (uint)key ^ (uint)(st >> 32);
    float u = philox2x32_u01(i, c1, k0);
    float g = (u >= p) ? (widen(dy[i]) * scale) : 0.f;
    dx[i] = accum ? narrow(widen(dx[i]) + rounded(g)) : narrow(g);
}

// Numerically stable row-wise Softmax (mode=0) and LogSoftmax (mode=1).
GROUP32 __attribute__((reqd_work_group_size(256,1,1)))
kernel void softmax_fwd(global const bf* x, global bf* y, uint cols, uint mode) {
    local float tmp[256];
    uint r = WG;
    x += (size_t)r * cols;
    y += (size_t)r * cols;
    float peak = -INFINITY;
    for (uint j = LID; j < cols; j += 256) peak = max(peak, widen(x[j]));
    tmp[LID] = peak;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128; s; s >>= 1) {
        if (LID < s) tmp[LID] = max(tmp[LID], tmp[LID + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    peak = tmp[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    float sum = 0.f;
    for (uint j = LID; j < cols; j += 256) sum += exp(widen(x[j]) - peak);
    float lse = log(reduce_block(tmp, sum));
    for (uint j = LID; j < cols; j += 256) {
        float logp = (widen(x[j]) - peak) - lse;
        y[j] = narrow(mode ? logp : exp(logp));
    }
}

GROUP32 __attribute__((reqd_work_group_size(256,1,1)))
kernel void softmax_bwd(global const bf* y, global const bf* dy, global bf* dx,
                        uint cols, uint mode, uint accum) {
    local float tmp[256];
    uint r = WG;
    y += (size_t)r * cols;
    dy += (size_t)r * cols;
    dx += (size_t)r * cols;
    float dot = 0.f;
    for (uint j = LID; j < cols; j += 256) {
        float d = widen(dy[j]);
        dot += mode ? d : (d * widen(y[j]));
    }
    float total = reduce_block(tmp, dot);
    for (uint j = LID; j < cols; j += 256) {
        float d = widen(dy[j]), yv = widen(y[j]);
        float g = mode ? (d - exp(yv) * total) : (yv * (d - total));
        dx[j] = accum ? narrow(widen(dx[j]) + rounded(g)) : narrow(g);
    }
}

// Axis reductions (sum / mean / max along axis 0 or axis 1).
GROUP32 __attribute__((reqd_work_group_size(256,1,1)))
kernel void reduce_axis1_sum(global const bf* x, global bf* y, uint cols, float scale) {
    local float tmp[256];
    uint r = WG;
    x += (size_t)r * cols;
    float s = 0.f;
    for (uint j = LID; j < cols; j += 256) s += widen(x[j]);
    float total = reduce_block(tmp, s);
    if (LID == 0) y[r] = narrow(total * scale);
}

GROUP kernel void reduce_axis0_sum(global const bf* x, global bf* y, uint rows, uint cols, float scale) {
    uint c = IDX;
    if (c >= cols) return;
    float s = 0.f;
    for (uint r = 0; r < rows; ++r) s += widen(x[(size_t)r * cols + c]);
    y[c] = narrow(s * scale);
}

GROUP kernel void reduce_sum_bwd(global const bf* dy, global bf* dx,
                                 uint rows, uint cols, uint axis, float scale, uint accum) {
    size_t i = IDX, total = (size_t)rows * cols;
    if (i >= total) return;
    uint r = (uint)(i / cols), c = (uint)(i % cols);
    float g = widen(dy[axis == 1 ? r : c]) * scale;
    dx[i] = accum ? narrow(widen(dx[i]) + rounded(g)) : narrow(g);
}

GROUP32 __attribute__((reqd_work_group_size(256,1,1)))
kernel void reduce_axis1_max(global const bf* x, global bf* y, global uint* argmax, uint cols) {
    local float vtmp[256];
    local uint itmp[256];
    uint r = WG;
    x += (size_t)r * cols;
    float best = -INFINITY;
    uint best_i = 0;
    for (uint j = LID; j < cols; j += 256) {
        float v = widen(x[j]);
        if (v > best || (v == best && j < best_i) || isnan(v)) { best = v; best_i = j; }
    }
    vtmp[LID] = best;
    itmp[LID] = best_i;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128; s; s >>= 1) {
        if (LID < s) {
            float vr = vtmp[LID + s];
            uint ir = itmp[LID + s];
            if (vr > vtmp[LID] || (vr == vtmp[LID] && ir < itmp[LID]) || isnan(vr)) {
                vtmp[LID] = vr;
                itmp[LID] = ir;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (LID == 0) {
        y[r] = narrow(vtmp[0]);
        argmax[r] = itmp[0];
    }
}

GROUP kernel void reduce_axis0_max(global const bf* x, global bf* y, global uint* argmax,
                                   uint rows, uint cols) {
    uint c = IDX;
    if (c >= cols) return;
    float best = -INFINITY;
    uint best_r = 0;
    for (uint r = 0; r < rows; ++r) {
        float v = widen(x[(size_t)r * cols + c]);
        if (v > best || isnan(v)) { best = v; best_r = r; }
    }
    y[c] = narrow(best);
    argmax[c] = best_r;
}

GROUP kernel void reduce_max_bwd(global const bf* dy, global const uint* argmax, global bf* dx,
                                 uint rows, uint cols, uint axis, uint accum) {
    size_t i = IDX, total = (size_t)rows * cols;
    if (i >= total) return;
    uint r = (uint)(i / cols), c = (uint)(i % cols);
    uint match = (axis == 1) ? (c == argmax[r]) : (r == argmax[c]);
    float g = match ? widen(dy[axis == 1 ? r : c]) : 0.f;
    dx[i] = accum ? narrow(widen(dx[i]) + g) : narrow(g);
}

// Elementwise clamp, masked_fill, and ternary where with broadcasting.
GROUP kernel void clamp_fwd(global const bf* x, global bf* y, uint n, float lo, float hi) {
    uint i = IDX;
    if (i >= n) return;
    y[i] = narrow(clamp(widen(x[i]), lo, hi));
}

GROUP kernel void clamp_bwd(global const bf* x, global const bf* dy, global bf* dx,
                            uint n, float lo, float hi, uint accum) {
    uint i = IDX;
    if (i >= n) return;
    float v = widen(x[i]);
    float g = (v >= lo && v <= hi) ? widen(dy[i]) : 0.f;
    dx[i] = accum ? narrow(widen(dx[i]) + g) : narrow(g);
}

GROUP kernel void masked_fill_fwd(global const bf* x, global const uchar* mask, global bf* y,
                                  uint rows, uint cols, uint mr, uint mc, ushort fill_bf) {
    size_t i = IDX, total = (size_t)rows * cols;
    if (i >= total) return;
    uint r = (uint)(i / cols), c = (uint)(i % cols);
    uchar m = mask[(size_t)(mr == 1 ? 0 : r) * mc + (mc == 1 ? 0 : c)];
    y[i] = m ? fill_bf : x[i];
}

GROUP kernel void masked_fill_bwd(global const bf* dy, global const uchar* mask, global bf* dx,
                                  uint rows, uint cols, uint mr, uint mc, uint accum) {
    size_t i = IDX, total = (size_t)rows * cols;
    if (i >= total) return;
    uint r = (uint)(i / cols), c = (uint)(i % cols);
    uchar m = mask[(size_t)(mr == 1 ? 0 : r) * mc + (mc == 1 ? 0 : c)];
    ushort g = m ? (bf)0 : dy[i];
    dx[i] = accum ? narrow(widen(dx[i]) + widen(g)) : g;
}

GROUP kernel void where_fwd(global const uchar* cond, global const bf* a, global const bf* b, global bf* y,
                            uint out_r, uint out_c, uint cr, uint cc,
                            uint ar, uint ac, uint br, uint bc) {
    size_t i = IDX, total = (size_t)out_r * out_c;
    if (i >= total) return;
    uint r = (uint)(i / out_c), c = (uint)(i % out_c);
    uchar m = cond[(size_t)(cr == 1 ? 0 : r) * cc + (cc == 1 ? 0 : c)];
    y[i] = m ? a[(size_t)(ar == 1 ? 0 : r) * ac + (ac == 1 ? 0 : c)]
             : b[(size_t)(br == 1 ? 0 : r) * bc + (bc == 1 ? 0 : c)];
}

GROUP kernel void where_bwd(global const uchar* cond, global const bf* dy, global bf* dt,
                            uint out_r, uint out_c, uint cr, uint cc,
                            uint tr, uint tc, uint which_arg, uint accum) {
    size_t ti = IDX, t_total = (size_t)tr * tc;
    if (ti >= t_total) return;
    uint r_start = (tr == 1) ? 0 : (uint)(ti / tc), r_end = (tr == 1) ? out_r : (r_start + 1);
    uint c_start = (tc == 1) ? 0 : (uint)(ti % tc), c_end = (tc == 1) ? out_c : (c_start + 1);
    float sum = 0.f;
    for (uint r = r_start; r < r_end; ++r) {
        for (uint c = c_start; c < c_end; ++c) {
            uchar m = cond[(size_t)(cr == 1 ? 0 : r) * cc + (cc == 1 ? 0 : c)];
            if ((which_arg == 0) ? (m != 0) : (m == 0))
                sum += widen(dy[(size_t)r * out_c + c]);
        }
    }
    dt[ti] = accum ? narrow(widen(dt[ti]) + rounded(sum)) : narrow(sum);
}

// Fast GPU-side token/class ID range validation (sets bad_flag[0] = 1 on any out-of-range entry).
GROUP kernel void check_id_bounds(global const int* ids, global uint* bad_flag,
                                  uint count, int min_val, int classes) {
    uint bad = 0;
    uint step = get_global_size(0);
    for (uint i = IDX; i < count; i += step) {
        int v = ids[i];
        if (v < min_val || v >= classes) bad = 1u;
    }
    if (sub_group_any(bad != 0u) && get_sub_group_local_id() == 0)
        atomic_or(bad_flag, 1u);
}
