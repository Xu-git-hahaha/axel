// Reverse traversal of 64-row recurrent blocks. Source products are
// computed outside the dependency chain, leaving the state in registers.
// The equations are adapted from FLA (see FLA-LICENSE).

inline short8 trans8(global const bf *p,uint pitch,uint offset) {
    return as_short8(vload8(0,p+LANE*pitch+offset));
}
SIMD kernel void delta_local(global const bf *scores,global const bf *dy,global bf *dv,
                            uint hv,uint d) {
    uint z=SGID/(d/2),r=(SGID%8)*8,c=(SGID%(d/2))/8*16+LANE;
    uint base=z/hv*64*hv+z%hv;
    float8 s=0.f;
    #pragma unroll
    for(uint i=0;i<64;i+=16){
        short8 a=trans8(scores+(base+i*hv)*64,hv*64,r);
        int8 b=col16(dy+(base+i*hv)*d+c,hv*d);
        s=MAD16(a,b,s);
    }
    save8(dv+(base+r*hv)*d+c,hv*d,pack8(s));
}
float4 __attribute__((overloadable)) __spirv_RoundFToTF32INTEL(float4);
SIMD kernel void delta_source(global const bf *q,global const float *g,global const bf *dy,
                             global float *update,uint heads,uint hv,uint d) {
    uint z=SGID/(d*d/128),r=(SGID%(d/8))*8,c=(SGID/(d/8))%(d/16)*16+LANE;
    uint base=z/hv*64*hv+z%hv,kbase=base/(hv/heads);
    // The source contraction uses the original TF32 XMX dot. The Q times
    // decay operand is rounded by the device. BF16 dY already fits exactly.
    float8 value=0.f;
    #pragma unroll
    for(uint j=0;j<64;j+=8){
        uint time=j+LANE%8;
        float f=native_exp2(g[base+time*hv]);
        float4 a;
        float8 b;
        #pragma unroll
        for(uint i=0;i<4;i++)a[i]=wide(q[(kbase+time*heads)*d+r+2*i+LANE/8])*f;
        #pragma unroll
        for(uint i=0;i<8;i++)b[i]=wide(dy[(base+(j+i)*hv)*d+c]);
        value=intel_sub_group_tf32_tf32_matrix_mad_k8(__spirv_RoundFToTF32INTEL(a),b,value);
    }
    #pragma unroll
    for(uint i=0;i<8;i++)update[z*d*d+(r+i)*d+c]=value[i];
}

// Hold dH transposed in each subgroup. This cuts the live state to eight
// value columns and preserves the K order of both DPAS contractions.
#define BACKWARD_BODY(D) \
    uint head=(SGID/(D/8))%hv,seq=SGID/(hv*(D/8)); \
    uint c=(SGID%(D/8))*8,khead=head/(hv/heads); \
    float8 state[(D)/16]; \
    _Pragma("unroll") \
    for(uint i=0;i<(D)/16;i++)state[i]=0.f; \
    for(uint block=chunks;block>0;block--){ \
        uint chunk=seq*chunks+block-1; \
        uint base=chunk*64*hv+head; \
        uint idx=(chunk*hv+head)*(D)*(D)+c; \
        float8 product[4]; \
        _Pragma("unroll") \
        for(uint i=0;i<4;i++)product[i]=0.f; \
        _Pragma("unroll") \
        for(uint j=0;j<(D)/16;j++){ \
            ushort8 captured=pack8(state[j]); \
            vstore8(captured,0,dh+idx+(j*16+LANE)*(D)); \
            _Pragma("unroll") \
            for(uint i=0;i<4;i++){ \
                uint at=((chunk*64+i*16+LANE)*heads+khead)*(D)+j*16; \
                int8 keys=as_int8(vload16(0,k+at)); \
                product[i]=MAD16(as_short8(captured),keys,product[i]); \
            } \
        } \
        float last=g[base+63*hv]; \
        short8 value[4]; \
        _Pragma("unroll") \
        for(uint j=0;j<4;j++) { \
            uint off=base+(j*16+LANE)*hv; \
            float8 v=wide8(vload8(0,dv0+off*(D)+c)); \
            float8 u=fma(product[j],(float8)native_exp2(last-g[off]),v); \
            vstore8(pack8(u),0,dv+off*(D)+c); \
            value[j]=as_short8(pack8(-u)); \
        } \
        if(block>1){ \
            _Pragma("unroll") \
            for(uint i=0;i<(D)/16;i++){ \
                float8 h=state[i]*native_exp2(last); \
                _Pragma("unroll") \
                for(uint j=0;j<4;j++){ \
                    uint at=((chunk*hv+head)*64+j*16)*(D)+i*256; \
                    h=MAD16(value[j],as_int8(intel_sub_group_block_read8((global const uint*)(w+at))),h); \
                } \
                float8 p=vload8(0,source+idx+(i*16+LANE)*(D)); \
                state[i]=fma(p,(float8)scale,h); \
            } \
        } \
    }
#define BACKWARD_KERNEL(D) \
    SIMD kernel void delta_reverse##D(global const bf *k,global const bf *w,global const bf *dv0, \
            global const float *g,global const float *source,global bf *dh,global bf *dv, \
            uint heads,uint hv,uint chunks,float scale){BACKWARD_BODY(D)}
BACKWARD_KERNEL(64)
BACKWARD_KERNEL(128)

// Solve the value adjoint and retain its BF16 copy for the key gradient.
SIMD kernel void delta_values(global const bf *inv,global const bf *dv,global const bf *beta,
               global const bf *v,global bf *dv_raw,global bf *result,global float *db,
               uint hv,uint d) {
    uint z=SGID/(d/2),r=(SGID%8)*8,c=(SGID%(d/2))/8*16+LANE;
    uint base=z/hv*64*hv+z%hv;
    float8 s=0.f;
    #pragma unroll
    for(uint i=0;i<64;i+=16){
        short8 a=trans8(inv+(base+i*hv)*64,hv*64,r);
        int8 b=col16(dv+(base+i*hv)*d+c,hv*d);
        s=MAD16(a,b,s);
    }
    #pragma unroll
    for(uint i=0;i<8;i++){
        uint t=base+(r+i)*hv;
        dv_raw[t*d+c]=pack(s[i]);
        result[t*d+c]=pack(s[i]*wide(beta[t]));
        float sum=sub_group_reduce_add(s[i]*wide(v[t*d+c]));
        if(!LANE)db[t*(d/16)+c/16]=sum;
    }
}
SIMD kernel void delta_score_grad(global const bf *raw,global const bf *dy,
                global const bf *adjusted,global const float *g,global bf *ds,global bf *da,
                uint hv,uint d,float scale) {
    uint z=SGID/32,r=SGID%32/4*8,c=SGID%4*16+LANE;
    uint base=z/hv*64*hv+z%hv;
    if((SGID%4)*16>r+7){
        save8(ds+(base+r*hv)*64+c,hv*64,(ushort8)0);
        save8(da+(base+r*hv)*64+c,hv*64,(ushort8)0);
        return;
    }
    float8 a=0.f,s=0.f;
    for(uint i=0;i<d;i+=16) {
        int8 b=as_int8(vload16(0,adjusted+(base+c*hv)*d+i));
        a=MAD16(row8(raw+(base+r*hv)*d+i+LANE,hv*d),b,a);
        s=MAD16(row8(dy+(base+r*hv)*d+i+LANE,hv*d),b,s);
    }
    #pragma unroll
    for(uint i=0;i<8;i++){
        uint idx=(base+(r+i)*hv)*64+c;
        float f=native_exp2(g[base+(r+i)*hv]-g[base+c*hv]);
        ds[idx]=r+i>=c?pack(s[i]*f*scale):0;
        da[idx]=r+i>c?pack(-a[i]*f):0;
    }
}

// Pack one tile per subgroup in DPAS source order. Reuse it for
// every row band of the backward key and query contractions.
SIMD kernel void delta_panels(global const bf *q,global const bf *k,global const bf *beta,
                global bf *qt,global bf *kt,global bf *kb,uint heads,uint hv,uint d) {
    uint t=SGID,z=t/(d/4),c=(t%(d/4))/4*16+LANE,r=t%4*16;
    uint base=z/hv*64*hv+z%hv+r*hv,sub=base/(hv/heads);
    uint offset=r*d+(c/16)*256;
    int8 kv=col16(k+sub*d+c,heads*d);
    ushort16 keys=as_ushort16(kv),scaled;
    #pragma unroll
    for(uint i=0;i<16;i++)scaled[i]=pack(wide(keys[i])*wide(beta[base+i*hv]));
    intel_sub_group_block_write8((global uint*)(kb+z*64*d+offset),as_uint8(scaled));
    if(z%(hv/heads)==0) {
        uint idx=z/(hv/heads)*64*d+offset;
        intel_sub_group_block_write8((global uint*)(kt+idx),as_uint8(kv));
        intel_sub_group_block_write8((global uint*)(qt+idx),as_uint8(col16(q+sub*d+c,heads*d)));
    }
}

// Each subgroup processes 8 tokens and 16 key channels. Keep each
// contraction separate until all FP32 partials have been consumed.
SIMD kernel void delta_keys(global const bf *q,global const bf *k,global const bf *beta,
                global const float *g,global const bf *history,global const bf *dh,
                global const bf *dy,global const bf *adjusted,global const bf *raw,
                global const bf *ds,global const bf *da,global bf *dq,global bf *dk,
                global float *terms,global float *cross,global const bf *qt,global const bf *kt,
                global const bf *scaled,uint heads,uint hv,uint d,float scale) {
    uint z=SGID/(d/2),r=(SGID%8)*8,c=(SGID%(d/2))/8*16+LANE;
    uint group=z/hv*64*hv+z%hv,sub=group/(hv/heads);
    float8 a=0.f,b=0.f,u=0.f,v=0.f;
    for(uint j=0;j<d;j+=16) {
        uint start=(group+r*hv)*d+j+LANE;
        int8 ht=as_int8(vload16(0,history+z*d*d+c*d+j));
        int8 adj=as_int8(vload16(0,dh+z*d*d+c*d+j));
        a=MAD16(row8(dy+start,hv*d),ht,a);
        b=MAD16(row8(adjusted+start,hv*d),adj,b);
        u=MAD16(row8(raw+start,hv*d),ht,u);
    }
    float8 decay=values8(g+group+r*hv,hv);
    a=(a*native_exp2(decay))*scale;
    b*=native_exp2(g[group+63*hv]-decay);
    float8 end=b;
    #pragma unroll
    for(uint j=0;j<64;j+=16) {
        uint idx=(z/(hv/heads)*64+j)*d+(c/16)*256;
        int8 key=as_int8(intel_sub_group_block_read8((global const uint*)(kt+idx)));
        int8 query=as_int8(intel_sub_group_block_read8((global const uint*)(qt+idx)));
        a=MAD16(row8(ds+(group+r*hv)*64+j+LANE,hv*64),key,a);
        b=MAD16(trans8(ds+(group+j*hv)*64,hv*64,r),query,b);
        v=MAD16(row8(da+(group+r*hv)*64+j+LANE,hv*64),key,v);
    }
    #pragma unroll
    for(uint j=0;j<64;j+=16) {
        uint idx=(z*64+j)*d+(c/16)*256;
        uint8 kb=intel_sub_group_block_read8((global const uint*)(scaled+idx));
        b=MAD16(trans8(da+(group+j*hv)*64,hv*64,r),as_int8(kb),b);
    }
    // Preserve the row-first reduction of each (16,16) state tile.
    float8 tailkeys;
    #pragma unroll
    for(uint i=0;i<8;i++)tailkeys[i]=wide(k[(sub+(r+i)*heads)*d+c]);
    float4 pairs=fma(end.even,tailkeys.even,end.odd*tailkeys.odd);
    float2 halves=pairs.even+pairs.odd;
    cross[(z*8+r/8)*d+c]=halves.x+halves.y;
    v=v-u*native_exp2(decay);
    #pragma unroll
    for(uint i=0;i<8;i++){
        uint t=group+(r+i)*hv,idx=(sub+(r+i)*heads)*d+c;
        float key=wide(k[idx]),query=wide(q[idx]);
        float dqi=sub_group_reduce_add(a[i]*query);
        float dbi=sub_group_reduce_add(v[i]*key);
        float dki=sub_group_reduce_add(b[i]*key);

        if(!LANE)vstore4((float4)(dqi,dbi,dki,0.f),0,terms+(t*(d/16)+c/16)*4);
        dq[t*d+c]=pack(a[i]);
        dk[t*d+c]=pack(fma(v[i],wide(beta[t]),b[i]));
    }
}
SIMD kernel void delta_carry(global const bf *h,global const bf *dh,global const float *cross,
                  global float *carry,uint d) {
    uint z=TEAM/(d/32),ks=(TEAM%(d/32))*32,l=get_local_id(0);
    uint lane=LANE,sg=get_sub_group_id();
    local float partial[9*8];
    for(uint j=0;j<d/16;j++) {
        uint pos=(z*d+ks+l/4)*d+j*16+(l%4)*4;
        float4 a=as_float4(convert_uint4(vload4(0,h+pos))<<16);
        float4 b=as_float4(convert_uint4(vload4(0,dh+pos))<<16);
        float4 p=a*b;
        float s=sub_group_reduce_add((p.x+p.y)+(p.z+p.w));
        if(!lane)partial[j*8+sg]=s;
    }
    uint i=(z*8+(sg/2)*2)*d+ks+(sg%2)*16+lane;
    float tail=sub_group_reduce_add(cross[i]+cross[i+d]);
    if(!lane)partial[d/16*8+sg]=tail;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint j=sg;j<=d/16;j+=8) {
        float x=lane<8?partial[j*8+lane]:0.f;
        x=adjacent16(x);
        if(!lane)carry[TEAM*(d/16+1)+j]=x;
    }
}
SIMD kernel void delta_controls(global const float *dbv,global const float *terms,
                global const float *carry,global const float *prefix,global const bf *beta,global bf *db,global float *dg,
                uint hv,uint d) {
    uint t=get_global_id(0),r=t/hv,z=r/64*hv+t%hv;
    float b=0.f,g=0.f,coeff=wide(beta[t]);
    for(uint j=0;j<d/16;j++)b+=dbv[t*(d/16)+j];
    for(uint j=0;j<d/16;j+=2){
        global const float *p=terms+(t*(d/16)+j)*4;
        float x=p[0]+p[4],y=p[1]+p[5],v=p[2]+p[6];
        g+=x;
        b+=y;
        g+=y*coeff-v;
    }
    db[t]=pack(b);
    if(r%64==63) {
        float last=native_exp2(prefix[t]),s=0.f;
        for(uint j=0;j<d/32;j++) {
            uint i=(z*(d/32)+j)*(d/16+1);
            for(uint v=0;v<d/16;v++)s=fma(carry[i+v],last,s);
            s+=carry[i+d/16];
        }
        g+=s;
    }
    dg[t]=g;
}
inline void merge_qk(global const bf *q,global const bf *k,
                  global const float *iq,global const float *ik,
                  global const bf *dq,global const bf *dk,
                  global bf *out,uint heads,uint hv,uint d) {
    uint row=SGID,h=row%heads,t=row/heads,l=LANE;
    uint mult=hv/heads;
    out+=t*(2*heads+hv)*d;
    #pragma unroll
    for(uint a=0;a<2;a++) {
        global const bf *data=(a?k:q)+row*d+4*l;
        global const bf *grad=(a?dk:dq)+row*mult*d+4*l;
        float inv=(a?ik:iq)[row];
        float8 p=0.f;
        for(uint g=0;g<mult;g++) {
            ushort4 lo=vload4(0,grad+g*d);
            ushort4 hi=d==128?vload4(0,grad+g*d+64):(ushort4)0;
            p+=wide8((ushort8)(lo,hi));
        }
        float8 x=wide8((ushort8)(vload4(0,data),d==128?vload4(0,data+64):(ushort4)0));
        float4 pairs=fma(p.even,x.even,p.odd*x.odd);
        float dot=sub_group_reduce_add((pairs.x+pairs.y)+(pairs.z+pairs.w));
        ushort8 value=pack8(p*inv-dot*x*inv);
        global bf *dst=out+(h+a*heads)*d+4*l;
        vstore4(value.lo,0,dst);
        if(d==128)vstore4(value.hi,0,dst+64);
    }
}
SIMD kernel void delta_merge(global const bf *q,global const bf *k,
                  global const float *iq,global const float *ik,
                  global const bf *dq,global const bf *dk,
                  global bf *out,uint heads,uint hv,uint d) {
    if(d==128 && hv==2*heads)merge_qk(q,k,iq,ik,dq,dk,out,heads,2*heads,128);
    else merge_qk(q,k,iq,ik,dq,dk,out,heads,hv,d);
}
SIMD kernel void delta_combine(global const bf *q,global const bf *k,
                  global const float *iq,global const float *ik,
                  global const bf *dq,global const bf *dk,global const bf *dv,
                  global bf *out,uint heads,uint hv,uint d) {
    uint row=SGID,h=row%heads,t=row/heads,l=LANE;
    merge_qk(q,k,iq,ik,dq,dk,out,heads,hv,d);
    out+=t*(2*heads+hv)*d;
    for(uint i=h*16+l;i<hv*d/4;i+=heads*16)
        vstore4(vload4(i,dv+t*hv*d),i,out+2*heads*d);
}

// Derivative of the per-head decay and write controls. Keep the exponential
// and softplus in FP32. The routing projection and its gradient remain BF16.
SIMD kernel void delta_gates(global const bf *a,global const bf *b,
                            global const float *log_rate,global const float *bias,
                            global float *g,global bf *beta,uint cols) {
    uint i=get_global_id(0),c=i%cols;
    float t=wide(a[i])+bias[c];
    g[i]=-exp(log_rate[c])*(t>20.f?t:log1p(exp(t)));
    beta[i]=pack(1.f/(1.f+exp(-wide(b[i]))));
}
SIMD kernel void delta_gate_grad(global const bf *a,global const bf *beta,
                 global const float *log_rate,global const float *bias,global const float *dg,
                 global const bf *db,global bf *ga,global bf *gb,global float *pair,uint cols) {
    uint i=get_global_id(0),c=i%cols;
    float t=wide(a[i])+bias[c];
    float z=exp(t),sig=wide(beta[i]),delta=dg[i]*(-exp(log_rate[c]));
    float s=t>20.f?delta:delta*z/(1.f+z);
    ga[i]=pack(s);
    gb[i]=pack(wide(pack(wide(db[i])*wide(pack(1.f-sig))))*sig);
    pair[2*i]=dg[i]*(t>20.f?t:log1p(z));
    pair[2*i+1]=s;
}
SIMD kernel void delta_gate_reduce(global const float *pair,global const float *log_rate,
            global float *grad_rate,global float *grad_bias,uint rows,uint cols,
            uint add_rate,uint add_bias) {
    local float2 sums[128];
    uint c=TEAM,l=get_local_id(0);
    float2 result=0.f;
    #pragma unroll
    for(uint p=0;p<4;p++){
        float2 lane=0.f;
        for(uint j=l+128*p;j<rows;j+=512)lane+=vload2(0,pair+2*(j*cols+c));
        result+=lane;
    }
    sums[l]=result;
    barrier(CLK_LOCAL_MEM_FENCE);
    #pragma unroll
    for(uint step=64;step;step/=2) {
        if(l<step)sums[l]+=sums[l+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!l) {
        float ga=-sums[0].x*exp(log_rate[c]);
        grad_rate[c]=add_rate?grad_rate[c]+ga:ga;
        grad_bias[c]=add_bias?grad_bias[c]+sums[0].y:sums[0].y;
    }
}

// Bounds-checked gate computation for arbitrary row*hv counts (non-multiples of 64).
SIMD kernel void delta_gates_n(global const bf *a, global const bf *b,
                               global const float *log_rate, global const float *bias,
                               global float *g, global bf *beta, uint cols, uint total) {
    uint i = get_global_id(0);
    if (i >= total) return;
    uint c = i % cols;
    float t = wide(a[i]) + bias[c];
    g[i] = -exp(log_rate[c]) * (t > 20.f ? t : log1p(exp(t)));
    beta[i] = pack(1.f / (1.f + exp(-wide(b[i]))));
}

SIMD kernel void delta_gate_grad_n(global const bf *a, global const bf *beta,
                                   global const float *log_rate, global const float *bias,
                                   global const float *dg, global const bf *db,
                                   global bf *ga, global bf *gb, global float *pair,
                                   uint cols, uint total) {
    uint i = get_global_id(0);
    if (i >= total) return;
    uint c = i % cols;
    float t = wide(a[i]) + bias[c];
    float z = exp(t), sig = wide(beta[i]), delta = dg[i] * (-exp(log_rate[c]));
    float s = t > 20.f ? delta : delta * z / (1.f + z);
    ga[i] = pack(s);
    gb[i] = pack(wide(pack(wide(db[i]) * wide(pack(1.f - sig)))) * sig);
    pair[2 * i] = dg[i] * (t > 20.f ? t : log1p(z));
    pair[2 * i + 1] = s;
}

// Causal sequence padding / unpadding helpers so arbitrary sequence lengths (seq % 64 != 0)
// run through the full Xe2 nGEN 64-chunk DeltaBlock with exact causal semantics.
SIMD kernel void delta_pad_bf16(global const bf *src, global bf *dst,
                                uint total_dst, uint seq, uint seq_pad, uint cols) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint row_p = i / cols, c = i % cols;
    uint b = row_p / seq_pad, t = row_p % seq_pad;
    dst[i] = (t < seq) ? src[((size_t)b * seq + t) * cols + c] : 0;
}

SIMD kernel void delta_unpad_bf16(global const bf *src, global bf *dst,
                                  uint total_dst, uint seq, uint seq_pad, uint cols) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint row = i / cols, c = i % cols;
    uint b = row / seq, t = row % seq;
    dst[i] = src[((size_t)b * seq_pad + t) * cols + c];
}

SIMD kernel void delta_pad_f32(global const float *src, global float *dst,
                               uint total_dst, uint seq, uint seq_pad, uint cols) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint row_p = i / cols, c = i % cols;
    uint b = row_p / seq_pad, t = row_p % seq_pad;
    dst[i] = (t < seq) ? src[((size_t)b * seq + t) * cols + c] : 0.f;
}

SIMD kernel void delta_unpad_f32(global const float *src, global float *dst,
                                 uint total_dst, uint seq, uint seq_pad, uint cols) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint row = i / cols, c = i % cols;
    uint b = row / seq, t = row % seq;
    dst[i] = src[((size_t)b * seq_pad + t) * cols + c];
}

// 2D (sequence + head_width) causal & channel pad/unpad with optional output/adjoint scaling
// so ANY 1 <= head_width <= 128 and ANY sequence >= 1 executes through the Xe2 nGEN DeltaBlock.
SIMD kernel void delta_pad_heads_2d(global const bf *src, global bf *dst,
                                    uint total_dst, uint seq, uint seq_pad,
                                    uint num_heads, uint d, uint d_pad, float scale) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint c = i % d_pad, tmp = i / d_pad, h_id = tmp % num_heads, row_p = tmp / num_heads;
    uint b = row_p / seq_pad, t = row_p % seq_pad;
    if (t < seq && c < d) {
        bf val = src[(((size_t)b * seq + t) * num_heads + h_id) * d + c];
        dst[i] = (scale == 1.f) ? val : pack(wide(val) * scale);
    } else {
        dst[i] = 0;
    }
}

SIMD kernel void delta_unpad_heads_2d(global const bf *src, global bf *dst,
                                      uint total_dst, uint seq, uint seq_pad,
                                      uint num_heads, uint d, uint d_pad, float scale) {
    uint i = get_global_id(0);
    if (i >= total_dst) return;
    uint c = i % d, tmp = i / d, h_id = tmp % num_heads, row = tmp / num_heads;
    uint b = row / seq, t = row % seq;
    bf val = src[(((size_t)b * seq_pad + t) * num_heads + h_id) * d_pad + c];
    dst[i] = (scale == 1.f) ? val : pack(wide(val) * scale);
}

// High-occupancy SLM-resident causal gated delta-rule forward & backward for 1 <= d <= 128
// (supports varlen packed sequences via doc_ids resetting state across document boundaries).
SIMD __attribute__((reqd_work_group_size(128,1,1)))
kernel void delta_general_fwd128(
    global const bf *qkv, global const bf *beta, global const float *gate,
    global const int *doc_ids, global bf *out, global float *states,
    uint batches, uint seq, uint heads, uint hv, uint d, uint has_docs) {
    local float l_S[128 * 129];
    local float l_q[128], l_k[128], l_red1[8], l_red2[8];
    uint b_vh = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = LANE;
    if (b_vh >= batches * hv) return;
    uint b = b_vh / hv, vh = b_vh % hv, rep = hv / heads, kh = vh / rep;
    uint qkv_cols = (2 * heads + hv) * d;
    float scale = rsqrt((float)d);
    global float *S = states + (size_t)b_vh * (seq + 1) * d * d;
    for (uint idx = lid; idx < 128 * 129; idx += 128) l_S[idx] = 0.f;
    if (lid < d) {
        for (uint i = 0; i < d; ++i) S[i * d + lid] = 0.f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint t = 0; t < seq; ++t) {
        uint row = b * seq + t;
        bool reset = has_docs && t > 0 && (doc_ids[row] != doc_ids[row - 1]);
        global const bf *row_qkv = qkv + (size_t)row * qkv_cols;
        global const bf *q_raw = row_qkv + kh * d;
        global const bf *k_raw = row_qkv + (heads + kh) * d;
        global const bf *v_raw = row_qkv + (2 * heads + vh) * d;

        float qi = lid < d ? wide(q_raw[lid]) : 0.f;
        float ki = lid < d ? wide(k_raw[lid]) : 0.f;
        float qs = sub_group_reduce_add(qi * qi);
        float ks = sub_group_reduce_add(ki * ki);
        if (lane == 0) { l_red1[sg] = qs; l_red2[sg] = ks; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float q_tot = lane < 8 ? l_red1[lane] : 0.f;
        float k_tot = lane < 8 ? l_red2[lane] : 0.f;
        float rq = rsqrt(sub_group_reduce_add(q_tot) + 1.e-6f);
        float rk = rsqrt(sub_group_reduce_add(k_tot) + 1.e-6f);
        if (lid < d) {
            l_q[lid] = wide(pack(qi * rq));
            l_k[lid] = wide(pack(ki * rk));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < d) {
            uint j = lid;
            float alpha = reset ? 0.f : exp(gate[row * hv + vh]);
            float bt = wide(beta[row * hv + vh]);
            global float *S_curr = S + (size_t)(t + 1) * d * d;
            float sk = 0.f;
            for (uint i = 0; i < d; ++i)
                sk = fma(alpha * l_S[i * 129 + j], l_k[i], sk);
            float uj = bt * (wide(v_raw[j]) - sk);
            float o_j = 0.f;
            for (uint i = 0; i < d; ++i) {
                float s_ij = fma(l_k[i], uj, alpha * l_S[i * 129 + j]);
                l_S[i * 129 + j] = s_ij;
                S_curr[i * d + j] = s_ij;
                o_j = fma(s_ij, l_q[i], o_j);
            }
            out[((size_t)row * hv + vh) * d + j] = pack(o_j * scale);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

SIMD __attribute__((reqd_work_group_size(128,1,1)))
kernel void delta_general_bwd128(
    global const bf *qkv, global const bf *beta, global const float *gate,
    global const int *doc_ids, global const float *states, global const bf *dy,
    global float *dqk_vh, global float *dv_part, global bf *dbeta, global float *dgate,
    uint batches, uint seq, uint heads, uint hv, uint d, uint has_docs) {
    local float l_dS[128 * 129];
    local float l_q[128], l_k[128], l_u[128], l_du[128], l_dy[128], l_dq[128], l_dk[128];
    local float l_red1[8], l_red2[8];
    uint b_vh = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = LANE;
    if (b_vh >= batches * hv) return;
    uint b = b_vh / hv, vh = b_vh % hv, rep = hv / heads, kh = vh / rep;
    uint qkv_cols = (2 * heads + hv) * d;
    float scale = rsqrt((float)d);
    global const float *S = states + (size_t)b_vh * (seq + 1) * d * d;
    for (uint idx = lid; idx < 128 * 129; idx += 128) l_dS[idx] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int t = (int)seq - 1; t >= 0; --t) {
        uint row = b * seq + (uint)t;
        bool reset = has_docs && t > 0 && (doc_ids[row] != doc_ids[row - 1]);
        global const bf *row_qkv = qkv + (size_t)row * qkv_cols;
        global const bf *q_raw = row_qkv + kh * d;
        global const bf *k_raw = row_qkv + (heads + kh) * d;
        global const bf *v_raw = row_qkv + (2 * heads + vh) * d;
        global const bf *dy_v = dy + ((size_t)row * hv + vh) * d;

        float qi = lid < d ? wide(q_raw[lid]) : 0.f;
        float ki = lid < d ? wide(k_raw[lid]) : 0.f;
        float qs = sub_group_reduce_add(qi * qi);
        float ks = sub_group_reduce_add(ki * ki);
        if (lane == 0) { l_red1[sg] = qs; l_red2[sg] = ks; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float rq = rsqrt(sub_group_reduce_add(lane < 8 ? l_red1[lane] : 0.f) + 1.e-6f);
        float rk = rsqrt(sub_group_reduce_add(lane < 8 ? l_red2[lane] : 0.f) + 1.e-6f);
        if (lid < d) {
            l_q[lid] = wide(pack(qi * rq));
            l_k[lid] = wide(pack(ki * rk));
            l_dy[lid] = wide(dy_v[lid]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float alpha = reset ? 0.f : exp(gate[row * hv + vh]);
        float bt = wide(beta[row * hv + vh]);
        global const float *S_prev = S + (size_t)t * d * d;
        global const float *S_curr = S + (size_t)(t + 1) * d * d;

        if (lid < d) {
            uint i = lid;
            float dq_i = 0.f;
            for (uint j = 0; j < d; ++j) dq_i = fma(S_curr[i * d + j], l_dy[j], dq_i);
            l_dq[i] = dq_i * scale;
        }

        float db_part = 0.f;
        if (lid < d) {
            uint j = lid;
            float du_j = 0.f, sk = 0.f, dy_s = l_dy[j] * scale;
            for (uint i = 0; i < d; ++i) {
                float ds_ij = fma(l_q[i], dy_s, l_dS[i * 129 + j]);
                l_dS[i * 129 + j] = ds_ij;
                du_j = fma(ds_ij, l_k[i], du_j);
                sk = fma(alpha * S_prev[i * d + j], l_k[i], sk);
            }
            float delta_j = wide(v_raw[j]) - sk;
            l_u[j] = bt * delta_j;
            l_du[j] = du_j;
            db_part = du_j * delta_j;
            dv_part[(size_t)row * qkv_cols + (2 * heads + vh) * d + j] = bt * du_j;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        if (lid < d) {
            uint i = lid;
            float dk_i = 0.f;
            for (uint j = 0; j < d; ++j) {
                float dw_j = -bt * l_du[j];
                float s_bar = alpha * S_prev[i * d + j];
                dk_i = fma(l_dS[i * 129 + j], l_u[j], fma(s_bar, dw_j, dk_i));
            }
            l_dk[i] = dk_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float dg_part = 0.f;
        if (lid < d) {
            uint j = lid;
            float dw_j = -bt * l_du[j];
            for (uint i = 0; i < d; ++i) {
                float s_bar = alpha * S_prev[i * d + j];
                float ds_bar = fma(l_k[i], dw_j, l_dS[i * 129 + j]);
                dg_part = fma(ds_bar, s_bar, dg_part);
                l_dS[i * 129 + j] = alpha * ds_bar;
            }
        }
        float dbs = sub_group_reduce_add(db_part);
        float dgs = sub_group_reduce_add(dg_part);
        if (lane == 0) { l_red1[sg] = dbs; l_red2[sg] = dgs; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float db_tot = sub_group_reduce_add(lane < 8 ? l_red1[lane] : 0.f);
        float dg_tot = reset ? 0.f : sub_group_reduce_add(lane < 8 ? l_red2[lane] : 0.f);
        if (lid == 0) {
            dbeta[row * hv + vh] = pack(db_tot);
            dgate[row * hv + vh] = dg_tot;
        }

        float qd = lid < d ? (l_dq[lid] * l_q[lid]) : 0.f;
        float kd = lid < d ? (l_dk[lid] * l_k[lid]) : 0.f;
        float qds = sub_group_reduce_add(qd);
        float kds = sub_group_reduce_add(kd);
        if (lane == 0) { l_red1[sg] = qds; l_red2[sg] = kds; }
        barrier(CLK_LOCAL_MEM_FENCE);
        float q_dot = sub_group_reduce_add(lane < 8 ? l_red1[lane] : 0.f);
        float k_dot = sub_group_reduce_add(lane < 8 ? l_red2[lane] : 0.f);
        if (lid < d) {
            dqk_vh[((size_t)row * hv + vh) * (2 * d) + lid] = rq * (l_dq[lid] - q_dot * l_q[lid]);
            dqk_vh[((size_t)row * hv + vh) * (2 * d) + d + lid] = rk * (l_dk[lid] - k_dot * l_k[lid]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Fallback causal gated delta-rule forward & backward for 128 < head_width <= 256.
SIMD __attribute__((reqd_work_group_size(16,1,1)))
kernel void delta_general_fwd(
    global const bf *qkv, global const bf *beta, global const float *gate,
    global bf *out, global float *states,
    uint batches, uint seq, uint heads, uint hv, uint d) {
    uint b_vh = get_group_id(0), lane = LANE;
    if (b_vh >= batches * hv) return;
    uint b = b_vh / hv, vh = b_vh % hv, rep = hv / heads, kh = vh / rep;
    uint qkv_cols = (2 * heads + hv) * d;
    float scale = rsqrt((float)d);
    global float *S = states + (size_t)b_vh * (seq + 1) * d * d;
    for (uint idx = lane; idx < d * d; idx += 16) S[idx] = 0.f;
    barrier(CLK_GLOBAL_MEM_FENCE);

    for (uint t = 0; t < seq; ++t) {
        uint row = b * seq + t;
        global const bf *row_qkv = qkv + (size_t)row * qkv_cols;
        global const bf *q_raw = row_qkv + kh * d;
        global const bf *k_raw = row_qkv + (heads + kh) * d;
        global const bf *v_raw = row_qkv + (2 * heads + vh) * d;

        float q_sq = 0.f, k_sq = 0.f;
        for (uint i = lane; i < d; i += 16) {
            float qi = wide(q_raw[i]), ki = wide(k_raw[i]);
            q_sq = fma(qi, qi, q_sq);
            k_sq = fma(ki, ki, k_sq);
        }
        float rq = rsqrt(sub_group_reduce_add(q_sq) + 1.e-6f);
        float rk = rsqrt(sub_group_reduce_add(k_sq) + 1.e-6f);

        float alpha = exp(gate[row * hv + vh]);
        float bt = wide(beta[row * hv + vh]);
        global const float *S_prev = S + (size_t)t * d * d;
        global float *S_curr = S + (size_t)(t + 1) * d * d;

        // Each lane j handles value channels j, j+16, ...
        for (uint j = lane; j < d; j += 16) {
            float sk = 0.f;
            for (uint i = 0; i < d; ++i) {
                float kt = wide(pack(wide(k_raw[i]) * rk));
                sk = fma(alpha * S_prev[i * d + j], kt, sk);
            }
            float vj = wide(v_raw[j]);
            float uj = bt * (vj - sk);
            float o_j = 0.f;
            for (uint i = 0; i < d; ++i) {
                float kt = wide(pack(wide(k_raw[i]) * rk));
                float qt = wide(pack(wide(q_raw[i]) * rq));
                float s_ij = fma(kt, uj, alpha * S_prev[i * d + j]);
                S_curr[i * d + j] = s_ij;
                o_j = fma(s_ij, qt, o_j);
            }
            out[((size_t)row * hv + vh) * d + j] = pack(o_j * scale);
        }
        barrier(CLK_GLOBAL_MEM_FENCE);
    }
}

SIMD __attribute__((reqd_work_group_size(16,1,1)))
kernel void delta_general_bwd2(
    global const bf *qkv, global const bf *beta, global const float *gate,
    global const float *states, global const bf *dy,
    global float *dqk_vh, global float *dv_part, global bf *dbeta, global float *dgate,
    global float *dS_buf,
    uint batches, uint seq, uint heads, uint hv, uint d) {
    uint b_vh = get_group_id(0), lane = LANE;
    if (b_vh >= batches * hv) return;
    uint b = b_vh / hv, vh = b_vh % hv, rep = hv / heads, kh = vh / rep;
    uint qkv_cols = (2 * heads + hv) * d;
    float scale = rsqrt((float)d);
    global const float *S = states + (size_t)b_vh * (seq + 1) * d * d;
    global float *dS = dS_buf + (size_t)b_vh * d * d;
    local float l_q[256], l_k[256], l_u[256], l_du[256], l_dy[256], l_dq_t[256], l_dk_t[256];

    for (uint idx = lane; idx < d * d; idx += 16) dS[idx] = 0.f;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    for (int t = (int)seq - 1; t >= 0; --t) {
        uint row = b * seq + (uint)t;
        global const bf *row_qkv = qkv + (size_t)row * qkv_cols;
        global const bf *q_raw = row_qkv + kh * d;
        global const bf *k_raw = row_qkv + (heads + kh) * d;
        global const bf *v_raw = row_qkv + (2 * heads + vh) * d;
        global const bf *dy_v = dy + ((size_t)row * hv + vh) * d;

        float q_sq = 0.f, k_sq = 0.f;
        for (uint i = lane; i < d; i += 16) {
            float qi = wide(q_raw[i]), ki = wide(k_raw[i]);
            q_sq = fma(qi, qi, q_sq);
            k_sq = fma(ki, ki, k_sq);
        }
        float rq = rsqrt(sub_group_reduce_add(q_sq) + 1.e-6f);
        float rk = rsqrt(sub_group_reduce_add(k_sq) + 1.e-6f);

        for (uint i = lane; i < d; i += 16) {
            l_q[i] = wide(pack(wide(q_raw[i]) * rq));
            l_k[i] = wide(pack(wide(k_raw[i]) * rk));
            l_dy[i] = wide(dy_v[i]);
            l_dq_t[i] = 0.f;
            l_dk_t[i] = 0.f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float alpha = exp(gate[row * hv + vh]);
        float bt = wide(beta[row * hv + vh]);
        global const float *S_prev = S + (size_t)t * d * d;
        global const float *S_curr = S + (size_t)(t + 1) * d * d;

        for (uint i = lane; i < d; i += 16) {
            float dq_i = 0.f;
            for (uint j = 0; j < d; ++j) dq_i = fma(S_curr[i * d + j], l_dy[j], dq_i);
            l_dq_t[i] = dq_i * scale;
        }

        float db_part = 0.f;
        for (uint j = lane; j < d; j += 16) {
            float du_j = 0.f, sk = 0.f, dy_s = l_dy[j] * scale;
            for (uint i = 0; i < d; ++i) {
                float ds_ij = fma(l_q[i], dy_s, dS[i * d + j]);
                dS[i * d + j] = ds_ij;
                du_j = fma(ds_ij, l_k[i], du_j);
                sk = fma(alpha * S_prev[i * d + j], l_k[i], sk);
            }
            float vj = wide(v_raw[j]);
            float delta_j = vj - sk;
            l_u[j] = bt * delta_j;
            l_du[j] = du_j;
            db_part = fma(du_j, delta_j, db_part);
            dv_part[(size_t)row * qkv_cols + (2 * heads + vh) * d + j] = bt * du_j;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (uint i = lane; i < d; i += 16) {
            float dk_i = 0.f;
            for (uint j = 0; j < d; ++j) {
                float dw_j = -bt * l_du[j];
                float s_bar = alpha * S_prev[i * d + j];
                dk_i = fma(dS[i * d + j], l_u[j], fma(s_bar, dw_j, dk_i));
            }
            l_dk_t[i] = dk_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        float dg_part = 0.f;
        for (uint j = lane; j < d; j += 16) {
            float dw_j = -bt * l_du[j];
            for (uint i = 0; i < d; ++i) {
                float s_bar = alpha * S_prev[i * d + j];
                float ds_bar = fma(l_k[i], dw_j, dS[i * d + j]);
                dg_part = fma(ds_bar, s_bar, dg_part);
                dS[i * d + j] = alpha * ds_bar;
            }
        }
        float db_sum = sub_group_reduce_add(db_part);
        float dg_sum = sub_group_reduce_add(dg_part);
        if (lane == 0) {
            dbeta[row * hv + vh] = pack(db_sum);
            dgate[row * hv + vh] = dg_sum;
        }

        float q_dot = 0.f, k_dot = 0.f;
        for (uint i = lane; i < d; i += 16) {
            q_dot = fma(l_dq_t[i], l_q[i], q_dot);
            k_dot = fma(l_dk_t[i], l_k[i], k_dot);
        }
        q_dot = sub_group_reduce_add(q_dot);
        k_dot = sub_group_reduce_add(k_dot);
        for (uint i = lane; i < d; i += 16) {
            dqk_vh[((size_t)row * hv + vh) * (2 * d) + i] = rq * (l_dq_t[i] - q_dot * l_q[i]);
            dqk_vh[((size_t)row * hv + vh) * (2 * d) + d + i] = rk * (l_dk_t[i] - k_dot * l_k[i]);
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

// Deterministically reduce per-value-head (dq, dk) contributions into [rows, (2*heads + hv)*d] BF16 dqkv.
SIMD kernel void delta_pack_general_dqkv(
    global const float *dqk_vh, global const float *dv_part,
    global bf *dqkv, uint rows, uint heads, uint hv, uint d) {
    uint qkv_cols = (2 * heads + hv) * d;
    uint idx = get_global_id(0);
    if (idx >= rows * qkv_cols) return;
    uint row = idx / qkv_cols, col = idx % qkv_cols, rep = hv / heads;
    if (col < heads * d) {
        uint kh = col / d, c = col % d;
        float s = 0.f;
        for (uint r = 0; r < rep; ++r)
            s += dqk_vh[((size_t)row * hv + kh * rep + r) * (2 * d) + c];
        dqkv[idx] = pack(s);
    } else if (col < 2 * heads * d) {
        uint kh = (col - heads * d) / d, c = col % d;
        float s = 0.f;
        for (uint r = 0; r < rep; ++r)
            s += dqk_vh[((size_t)row * hv + kh * rep + r) * (2 * d) + d + c];
        dqkv[idx] = pack(s);
    } else {
        dqkv[idx] = pack(dv_part[(size_t)row * qkv_cols + col]);
    }
}
