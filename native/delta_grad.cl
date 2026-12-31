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
