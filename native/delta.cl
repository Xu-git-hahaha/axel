// Dense 64-token delta-rule blocks. The chunk decomposition follows the
// FLA algorithm by Songlin Yang, Yu Zhang and Zhiyuan Li (see FLA-LICENSE).
#pragma OPENCL FP_CONTRACT OFF
typedef ushort bf;
inline float wide(bf x){return as_float((uint)x<<16);}
inline bf pack(float x){return intel_convert_bfloat16_as_ushort(x);}
inline float8 wide8(ushort8 x){return intel_convert_as_bfloat168_float8(x);}
inline ushort8 pack8(float8 x){return intel_convert_bfloat168_as_ushort8(x);}
#define SIMD __attribute__((intel_reqd_sub_group_size(16)))
#define LANE ((uint)get_sub_group_local_id())
#define TEAM ((uint)get_group_id(0))
#define SGID ((uint)get_global_id(0)/16)
#define MAD16 intel_sub_group_bf16_bf16_matrix_mad_k16

inline float adjacent16(float x) {
    #pragma unroll
    for(uint offset=1;offset<16;offset*=2)x+=intel_sub_group_shuffle_down(x,x,offset);
    return sub_group_broadcast(x,0);
}
// Keys and queries are stored compactly, with fewer heads than values.
inline void split_qk(global const bf *src,global bf *q,global bf *k,
                    global float *rq,global float *rk,uint heads,uint hv,uint d) {
    uint row=SGID,h=row%heads,token=row/heads,l=LANE;
    global const bf *p=src+token*(2*heads+hv)*d;
    #pragma unroll
    for(uint a=0;a<2;a++){
        global const bf *in=p+(h+a*heads)*d;
        global bf *out=(a?k:q)+row*d;
        float8 x=l*8<d?wide8(vload8(l,in)):(float8)0.f;
        float8 square=x*x;
        float4 pair=square.even+square.odd;
        float norm=adjacent16((pair.x+pair.y)+(pair.z+pair.w));
        float r=native_rsqrt(norm+1.e-6f);
        if(l==0)(a?rk:rq)[row]=r;
        if(l*8<d)vstore8(pack8(x*r),l,out);
    }
}
SIMD kernel void delta_split(global const bf *src,global bf *q,global bf *k,
                    global float *rq,global float *rk,uint heads,uint hv,uint d) {
    split_qk(src,q,k,rq,rk,heads,hv,d);
}
SIMD kernel void delta_unpack(global const bf *src,global bf *q,global bf *k,global bf *v,
                    global float *rq,global float *rk,uint heads,uint hv,uint d) {
    uint row=SGID,h=row%heads,token=row/heads,l=LANE;
    global const bf *p=src+token*(2*heads+hv)*d;
    split_qk(src,q,k,rq,rk,heads,hv,d);
    for(uint i=h*16+l;i<hv*d/4;i+=heads*16)
        vstore4(vload4(i,p+2*heads*d),i,v+token*hv*d);
}
__attribute__((intel_reqd_sub_group_size(32)))
kernel void delta_prefix(global const float *in,global float *out,uint heads,
                         float factor,uint reverse,global float* packed) {
    local float carry;
    uint t=get_local_id(0),h=TEAM%heads,block=TEAM/heads;
    uint i=(block*64+(reverse?63-t:t))*heads+h;
    float s=sub_group_scan_inclusive_add(in[i]);
    if(t==31)carry=s;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(t>=32)s+=carry;
    out[i]=s*factor;
    if(!reverse)packed[TEAM*64+t]=s*factor;
}

inline short8 row8(global const bf *ptr,uint pitch) {
    short8 a;
    #pragma unroll
    for(uint i=0;i<8;i++)a[i]=as_short(ptr[i*pitch]);
    return a;
}
inline int8 col16(global const bf *ptr,uint pitch){
    ushort16 x;
    #pragma unroll
    for(uint i=0;i<16;i++)x[i]=ptr[i*pitch];
    return as_int8(x);
}
// XMX matrix scores. A subgroup covers eight rows and sixteen columns.
SIMD kernel void delta_gram(global const bf *q,global const bf *k,global const bf *beta,
                           global const float *g,global float *gram,global bf *forward,
                           global bf *adjoint,uint heads,uint hv,uint d,float scale) {
    uint tile=SGID,base=tile/32,repeat=hv/heads;
    uint share=(repeat%2==0)?2:1,groups=hv/share;
    uint head=base%groups*share,offset=base/groups*64;
    uint row=tile%32/4*8,col=tile%4*16+LANE;
    uint pitch=heads*d,logical=(offset*heads+head/(hv/heads))*d;
    float8 s=0.f,dot=0.f,reverse=0.f;
    if((tile%4)*16<=row+7) {
        #pragma unroll
        for(uint j=0;j<64;j+=16) {
            short8 a=row8(q+logical+row*pitch+j+LANE,pitch);
            short8 b=row8(k+logical+row*pitch+j+LANE,pitch);
            int8 key=as_int8(vload16(0,k+logical+col*pitch+j));
            s=MAD16(b,key,s);
            dot=MAD16(a,key,dot);
        }
        // The forward contraction has a single accumulator. Its adjoint
        // rounds separate groups of 64 channels before the scaled sum.
        reverse=fma(dot,(float8)scale,(float8)0.f);
        if(d==128) {
            float8 second=0.f;
            #pragma unroll
            for(uint j=64;j<128;j+=16) {
                short8 a=row8(q+logical+row*pitch+j+LANE,pitch);
                short8 b=row8(k+logical+row*pitch+j+LANE,pitch);
                int8 key=as_int8(vload16(0,k+logical+col*pitch+j));
                s=MAD16(b,key,s);
                dot=MAD16(a,key,dot);
                second=MAD16(a,key,second);
            }
            reverse=fma(second,(float8)scale,reverse);
        }
    }
    // Values in one key group share all three products. Keep the gate,
    // decay and final rounding independent for each value head.
    #pragma unroll
    for(uint p=0;p<2;++p)if(p<share) {
        float remote=g[(offset+col)*hv+head+p];
        #pragma unroll
        for(uint i=0;i<8;i++) {
            uint t=(offset+row+i)*hv+head+p,idx=t*64+col;
            float f=native_exp2(g[t]-remote);
            gram[idx]=row+i>col?(s[i]*f)*wide(beta[t]):0.f;
            forward[idx]=row+i>=col?pack((dot[i]*f)*scale):0;
            adjoint[idx]=row+i>=col?pack(reverse[i]*f):0;
        }
    }
}

inline float16 read_tile(global const float *p,uint pitch) {
    float16 col;
    #pragma unroll
    for(uint i=0;i<16;i++)col[i]=p[i*pitch+LANE];
    return col;
}
inline void save_tile(global float *p,float16 x) {
    #pragma unroll
    for(uint i=0;i<16;i++)p[i*16+LANE]=x[i];
}
inline float16 add_tile(float16 a,float16 b,float16 x) {
    #pragma unroll
    for(uint j=0;j<16;j++){
        float16 col=intel_sub_group_shuffle(a,j);
        x=fma(col,(float16)b[j],x);
    }
    return x;
}
inline float16 mul_tile(float16 a,float16 b) {return add_tile(a,b,(float16)0.f);}
// Complete the inverse from the diagonal outward using previously solved
// tiles. Workspaces preserve full FP32 precision through the final merge.
SIMD kernel void delta_inverse(global const float *src,global bf *out,global float *work,
                               uint heads,uint count,uint level) {
    uint z=SGID/(4-level),c=SGID%(4-level),r=c+level,pitch=heads*64;
    uint base=(z/heads*64+r*16)*pitch+z%heads*64+c*16;
    float16 left=read_tile(work+(z*4+r)*256,16);
    float16 right=read_tile(work+(z*4+c)*256,16);
    float16 a=read_tile(src+base,pitch);
    float16 value;
    if(level==1){
        value=-mul_tile(mul_tile(left,a),right);
        if(c<2)save_tile(work+(count*4+2*z+c)*256,value);
    }else{
        float16 h=read_tile(work+(count*4+2*z+c)*256,16);
        float16 f=add_tile(read_tile(src+base+16,pitch),h,mul_tile(a,right));
        if(level==3)f=add_tile(read_tile(src+base+32,pitch),read_tile(work+(count*6+z)*256,16),f);
        value=-mul_tile(left,f);
        if(level==2 && c==0)save_tile(work+(count*6+z)*256,value);
    }
    #pragma unroll
    for(uint i=0;i<16;i++)out[base+LANE+i*pitch]=pack(value[i]);
}

inline float8 values8(global const float *x,uint pitch) {
    float8 z;
    #pragma unroll
    for(uint i=0;i<8;i++)z[i]=x[i*pitch];
    return z;
}
inline void save8(global bf *out,uint stride,ushort8 x) {
    #pragma unroll
    for(uint i=0;i<8;i++)out[i*stride]=x[i];
}
inline int8 join_halves(float8 lo,float8 hi) {
    return as_int8((ushort16)(pack8(lo),pack8(hi)));
}
SIMD kernel void delta_wy(global const bf *inv,global const bf *k,global const bf *v,
             global const bf *beta,global const float *g,global bf *w,global bf *u,
             global bf *kt,global bf *wt,uint heads,uint hv,uint d,uint direct) {
    uint t=SGID,z=t/(d/4),c=(t%(d/4))/4*16+LANE,r=t%4*16;
    uint base=z/hv*64*hv+z%hv,kbase=base/(hv/heads);
    float8 p=0.f,q=0.f,y=0.f,f=0.f;
    for(uint j=0;j<64;j+=16){
        short8 a=row8(inv+(base+r*hv)*64+j+LANE,hv*64);
        short8 b=row8(inv+(base+(r+8)*hv)*64+j+LANE,hv*64);
        ushort16 keys,vals,scaled;
        #pragma unroll
        for(uint i=0;i<16;i++){
            uint off=base+(j+i)*hv;
            float s=wide(beta[off]);
            float key=wide(k[(kbase+(j+i)*heads)*d+c]);
            float val=wide(v[off*d+c]);
            scaled[i]=pack(key*s);
            keys[i]=pack(wide(scaled[i])*native_exp2(g[off]));
            vals[i]=pack(val*s);
        }
        if(direct && j==r) {
            // Each diagonal row band writes its scaled-key panel once.
            uint dst=(z*64+r)*d+(c/16)*256;
            intel_sub_group_block_write8((global uint*)(kt+dst),as_uint8(scaled));
        }
        p=MAD16(a,as_int8(keys),p);
        q=MAD16(b,as_int8(keys),q);
        y=MAD16(a,as_int8(vals),y);
        f=MAD16(b,as_int8(vals),f);
    }
    if(direct) {
        uint row=(z*64+r)*d+c,token=(base+r*hv)*d+c;
        save8(wt+row,d,pack8(p));save8(wt+row+8*d,d,pack8(q));
        save8(u+token,hv*d,pack8(y));save8(u+token+8*hv*d,hv*d,pack8(f));
        return;
    }
    // Preserve transposed K and W in the packed register order used
    // by DPAS. Each 16 x 16 panel is written by exactly one subgroup.
    uint offset=r*d+(c/16)*256;
    intel_sub_group_block_write8((global uint*)(wt+z*64*d+offset),as_uint8(join_halves(p,q)));
    if(z%(hv/heads)==0) {
        int8 cols=col16(k+(kbase+r*heads)*d+c,heads*d);
        intel_sub_group_block_write8((global uint*)(kt+(z/(hv/heads))*64*d+offset),as_uint8(cols));
    }
    uint row=z*64*d+offset+LANE;
    save8(w+row,16,pack8(p));save8(w+row+128,16,pack8(q));
    save8(u+row,16,pack8(y));save8(u+row+128,16,pack8(f));
}

// Each subgroup retains its key-by-value state as FP32 accumulators.
// Only the copy used for the next product is converted to BF16.
// Keep eight adjacent value channels in each lane, transposed in
// registers. DPAS still visits the original K blocks in increasing order.
#define STATE_BODY(D) \
    uint head=(SGID/(D/8))%hv,seq=SGID/(hv*(D/8)); \
    uint c=(SGID%(D/8))*8,khead=head/(hv/heads); \
    float8 state[(D)/16]; \
    _Pragma("unroll") \
    for(uint i=0;i<(D)/16;i++)state[i]=0.f; \
    for(uint block=0;block<chunks;block++){ \
        uint chunk=seq*chunks+block; \
        uint base=chunk*64*hv+head; \
        uint idx=(chunk*hv+head)*(D)*(D)+c; \
        float8 product[4]; \
        _Pragma("unroll") \
        for(uint i=0;i<4;i++)product[i]=0.f; \
        _Pragma("unroll") \
        for(uint j=0;j<(D)/16;j++){ \
            ushort8 captured=pack8(state[j]); \
            vstore8(captured,0,history+idx+(j*16+LANE)*(D)); \
            _Pragma("unroll") \
            for(uint i=0;i<4;i++){ \
                uint at=((chunk*hv+head)*64+i*16)*(D)+j*256+LANE*16; \
                int8 weights=as_int8(vload16(0,w+at)); \
                product[i]=MAD16(as_short8(captured),weights,product[i]); \
            } \
        } \
        float last=g[base+63*hv]; \
        short8 value[4]; \
        _Pragma("unroll") \
        for(uint j=0;j<4;j++){ \
            uint off=base+(j*16+LANE)*hv; \
            float8 diff=wide8(vload8(0,u+((chunk*hv+head)*64+j*16)*(D)+(c/16)*256+LANE*16+c%16))-product[j]; \
            vstore8(pack8(diff),0,adjusted+off*(D)+c); \
            value[j]=as_short8(pack8(diff*native_exp2(last-g[off]))); \
        } \
        if(block+1<chunks){ \
            _Pragma("unroll") \
            for(uint i=0;i<(D)/16;i++){ \
                float8 h=state[i]*native_exp2(last); \
                _Pragma("unroll") \
                for(uint j=0;j<4;j++){ \
                    uint at=((chunk*heads+khead)*64+j*16)*(D)+i*256; \
                    h=MAD16(value[j],as_int8(intel_sub_group_block_read8((global const uint*)(k+at))),h); \
                } \
                state[i]=h; \
            } \
        } \
    }
#define STATE_KERNEL(D) \
    SIMD kernel void delta_step##D(global const bf *k,global const bf *w,global const bf *u, \
            global const float *g,global bf *history,global bf *adjusted, \
            uint heads,uint hv,uint chunks) {STATE_BODY(D)}
STATE_KERNEL(64)
STATE_KERNEL(128)

SIMD kernel void delta_out(global const bf *q,global const bf *h,global const float *g,
           global const bf *scores,global const bf *adjusted,global bf *out,
           uint heads,uint hv,uint d,float scale) {
    uint tile=SGID,group=tile/(d/2),r=(tile%8)*8,c=(tile%(d/2))/8*16+LANE;
    uint t=(group/hv*64+r)*hv+group%hv,sub=t/(hv/heads);
    float8 v=0.f,e=0.f;
    for(uint j=0;j<d;j+=16){
        short8 a=row8(q+sub*d+j+LANE,heads*d);
        int8 b=col16(h+group*d*d+j*d+c,d);
        v=MAD16(a,b,v);
    }
    e=(v*native_exp2(values8(g+t,hv)))*scale;
    #pragma unroll
    for(uint j=0;j<64;j+=16) {
        short8 a=row8(scores+t*64+j+LANE,hv*64);
        int8 b=col16(adjusted+(group/hv*64+j)*hv*d+(group%hv)*d+c,hv*d);
        e=MAD16(a,b,e);
    }
    save8(out+t*d+c,hv*d,pack8(e));
}
