#define WG 1024
#define SG 32
#define MAX_KEEP 24
#define SLABS 3
#define BACKWARD 1
#define PAIR 1
#define PACK_STORE 1
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_bfloat16_conversions : enable
inline ushort8 rne(float8 v){
    return intel_convert_bfloat168_as_ushort8(v);
}
#if PACK_STORE
typedef uint4 output_words;
#else
typedef ushort output_words;
#endif
inline void write_vjp(ushort8 r,int j,float m,float l,float u,int label,__global output_words* out){
#if PAIR
    uint4 packed=as_uint4(r);
    float4 lo=as_float4(packed<<16),hi=as_float4(packed&0xffff0000u);
    float8 raw=(float8)(lo.x,hi.x,lo.y,hi.y,lo.z,hi.z,lo.w,hi.w);
#else
    float8 raw=intel_convert_as_bfloat168_float8(r);
#endif
    ushort8 bits=rne((raw-m)-l);
    float8 p=exp(intel_convert_as_bfloat168_float8(bits));
    int8 index=(int8)(0,1,2,3,4,5,6,7)+j;
    float8 val=select((float8)(0.f),(float8)(u),index==label);
    float total=(u==0.f)?0.f:u;
#if PACK_STORE
    // Preserve all eight rounded BF16 words in their original positions.
    out[j/8]=as_uint4(rne(fma(-p,(float8)(total),val)));
#else
    vstore8(rne(fma(-p,(float8)(total),val)),0,out+j);
#endif
}
// One work-group per contiguous row. Keep the baseline vector iteration order.
__attribute__((always_inline)) inline void row_joint(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, float weight, uint live_zero,
    __global output_words *restrict out,
    volatile __local ushort8 *bank, const int keep) {
    const int id=get_local_id(0);
    const int row=get_group_id(0);
    __global const ushort *a=x+row*COLS;
    float maxv=-FLT_MAX;
    // Retain the prefix through the max reduction. Each work item reads
    // only its own bank slots. Keep the original lane and element order.
    uint4 retained[MAX_KEEP];
    #pragma unroll
    for (int j=0;j<keep;j++) {
        ushort8 r=vload8(0,a+id*8+j*(WG*8));
        retained[j]=as_uint4(r);
        const float8 v=intel_convert_as_bfloat168_float8(r);
        #pragma unroll
        for (int k=0;k<8;k++) maxv=fmax(maxv,v[k]);
    }
    #pragma unroll
    for(int q=0;q<SLABS;q++){
        const ushort8 r=vload8(0,a+id*8+(q+keep)*(WG*8));
        bank[q*WG+id]=r;
        const float8 v=intel_convert_as_bfloat168_float8(r);
        #pragma unroll
        for(int j=0;j<8;j++)maxv=fmax(maxv,v[j]);
    }
    for (int i=(keep+SLABS)*(WG*8)+id*8; i<COLS; i+=WG*8) {
        const float8 v=intel_convert_as_bfloat168_float8(vload8(0,a+i));
        #pragma unroll
        for (int j=0; j<8; j++) maxv=fmax(maxv,v[j]);
    }
    maxv=work_group_reduce_max(maxv);
    float z=0.f;
    #pragma unroll
    for (int j=0;j<keep;j++) {
        uint4 words=retained[j];
        // Convert the same packed BF16 words via independent high and low halves.
        float4 lo=as_float4(words<<16);
        float4 hi=as_float4(words&0xffff0000u);
        float8 v=(float8)(lo.x,hi.x,lo.y,hi.y,lo.z,hi.z,lo.w,hi.w);
        const float8 p=exp(v-maxv);
        #pragma unroll
        for (int k=0;k<8;k++) z+=p[k];
    }
    #pragma unroll
    for(int q=0;q<SLABS;q++){
        ushort8 r=bank[q*WG+id];
        const float8 v=intel_convert_as_bfloat168_float8(r);
        const float8 p=exp(v-maxv);
        #pragma unroll
        for(int j=0;j<8;j++)z+=p[j];
    }
    for (int i=(keep+SLABS)*(WG*8)+id*8; i<COLS; i+=WG*8) {
        const float8 v=intel_convert_as_bfloat168_float8(vload8(0,a+i));
        const float8 p=exp(v-maxv);
        #pragma unroll
        for (int j=0; j<8; j++) z+=p[j];
    }
    z=work_group_reduce_add(z);
    const float l=log(z);
    int label=labels[row];
    if (id==0) {
        if(label<0 || label>=COLS)losses[row]=NAN;
        else {
            float score=as_float((uint)a[label]<<16);
            ushort bits=intel_convert_bfloat16_as_ushort((score-maxv)-l);
            losses[row]=-as_float((uint)bits<<16);
        }
    }
    // Runtime zero keeps the packed BF16 values live across both reductions.
    // A literal zero lets the compiler retain two FP32 vectors instead.
    const uint4 mask=(uint4)(live_zero);
    float u=label<0?0.f:weight;
#if PACK_STORE
    __global output_words *dest=out+row*(COLS/8);
#else
    __global output_words *dest=out+row*COLS;
#endif
    #pragma unroll
    for(int jj=0;jj<keep;jj++){
        const int j=BACKWARD ? keep-1-jj:jj;
        write_vjp(as_ushort8(retained[j]^mask),id*8+j*WG*8,maxv,l,u,label,dest);
    }
    #pragma unroll
    for(int q=0;q<SLABS;q++)write_vjp(bank[q*WG+id],id*8+(q+keep)*WG*8,maxv,l,u,label,dest);
    for(int i=(keep+SLABS)*WG*8+id*8;i<COLS;i+=WG*8)write_vjp(vload8(0,a+i),i,maxv,l,u,label,dest);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void arc_row_wide(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, float weight, uint live_zero,
    __global output_words *restrict out) {
    volatile __local ushort8 bank[SLABS*WG];
    row_joint(x,losses,COLS,labels,weight,live_zero,out,bank,24);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void arc_row_small(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, float weight, uint live_zero,
    __global output_words *restrict out) {
    volatile __local ushort8 bank[SLABS*WG];
    row_joint(x,losses,COLS,labels,weight,live_zero,out,bank,20);
}

__attribute__((always_inline)) inline void row_joint_masked(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, __global const float *restrict weight_ptr,
    uint live_zero, __global output_words *restrict out,
    volatile __local ushort8 *bank, const int keep, const int write_grad) {
    const int id=get_local_id(0);
    const int row=get_group_id(0);
    const int label=labels[row];
    if(label<0) {
        if(id==0)losses[row]=0.f;
        if(write_grad) {
            __global uint4 *dest=(__global uint4*)(out+row*(COLS/8));
            for(int i=id;i<COLS/8;i+=WG)dest[i]=(uint4)(0u);
        }
        return;
    }
    if(!write_grad) {
        __global const ushort *a=x+row*COLS;
        float maxv=-FLT_MAX;
        for(int i=id*8;i<COLS;i+=WG*8) {
            const float8 v=intel_convert_as_bfloat168_float8(vload8(0,a+i));
            for(int k=0;k<8;k++)maxv=fmax(maxv,v[k]);
        }
        maxv=work_group_reduce_max(maxv);
        float z=0.f;
        for(int i=id*8;i<COLS;i+=WG*8) {
            const float8 p=exp(intel_convert_as_bfloat168_float8(vload8(0,a+i))-maxv);
            for(int k=0;k<8;k++)z+=p[k];
        }
        z=work_group_reduce_add(z);
        if(id==0) {
            if(label>=COLS)losses[row]=NAN;
            else {
                float score=as_float((uint)a[label]<<16);
                ushort bits=intel_convert_bfloat16_as_ushort((score-maxv)-log(z));
                losses[row]=-as_float((uint)bits<<16);
            }
        }
        return;
    }
    row_joint(x,losses,COLS,labels,weight_ptr[0],live_zero,out,bank,keep);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void arc_row_wide_masked(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, __global const float *restrict weight_ptr,
    uint live_zero, __global output_words *restrict out, uint write_grad) {
    volatile __local ushort8 bank[SLABS*WG];
    row_joint_masked(x,losses,COLS,labels,weight_ptr,live_zero,out,bank,24,(int)write_grad);
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void arc_row_small_masked(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, __global const float *restrict weight_ptr,
    uint live_zero, __global output_words *restrict out, uint write_grad) {
    volatile __local ushort8 bank[SLABS*WG];
    row_joint_masked(x,losses,COLS,labels,weight_ptr,live_zero,out,bank,20,(int)write_grad);
}

// Generalized register-resident vocabulary cross-entropy for arbitrary COLS >= 1
// (including 32k/50k/128k/152k vocabularies and non-multiples-of-8 tails).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG,1,1)))
__kernel void arc_row_general(
    __global const ushort *restrict x, __global float *restrict losses, int COLS,
    __global const int *restrict labels, __global const float *restrict weight_ptr,
    __global ushort *restrict out, uint write_grad) {
    const int id=get_local_id(0);
    const int row=get_group_id(0);
    const int label=labels[row];
    __global const ushort *a=x+(size_t)row*COLS;
    __global ushort *dest=out+(size_t)row*COLS;
    if(label<0) {
        if(id==0)losses[row]=0.f;
        if(write_grad) {
            int vecs=COLS/8;
            for(int i=id;i<vecs;i+=WG)vstore8((ushort8)0,i,dest);
            for(int i=vecs*8+id;i<COLS;i+=WG)dest[i]=0;
        }
        return;
    }
    if(COLS%8==0 && COLS<=MAX_KEEP*WG*8) {
        uint4 retained[MAX_KEEP];
        float maxv=-FLT_MAX;
        int strips=(COLS+WG*8-1)/(WG*8);
        for(int j=0;j<strips;++j) {
            int col=j*WG*8+id*8;
            if(col<COLS) {
                ushort8 r=vload8(0,a+col);
                retained[j]=as_uint4(r);
                float8 v=intel_convert_as_bfloat168_float8(r);
                for(int k=0;k<8;++k)maxv=fmax(maxv,v[k]);
            }
        }
        maxv=work_group_reduce_max(maxv);
        float z=0.f;
        for(int j=0;j<strips;++j) {
            int col=j*WG*8+id*8;
            if(col<COLS) {
                float8 v=intel_convert_as_bfloat168_float8(as_ushort8(retained[j]));
                float8 p=exp(v-maxv);
                for(int k=0;k<8;++k)z+=p[k];
            }
        }
        z=work_group_reduce_add(z);
        float l=log(z);
        if(id==0) {
            if(label>=COLS)losses[row]=NAN;
            else {
                float score=as_float((uint)a[label]<<16);
                ushort bits=intel_convert_bfloat16_as_ushort((score-maxv)-l);
                losses[row]=-as_float((uint)bits<<16);
            }
        }
        if(write_grad) {
            float weight=weight_ptr[0];
            __global output_words *pdest=(__global output_words*)dest;
            for(int j=0;j<strips;++j) {
                int col=j*WG*8+id*8;
                if(col<COLS)write_vjp(as_ushort8(retained[j]),col,maxv,l,weight,label,pdest);
            }
        }
        return;
    }
    // Arbitrary width / unaligned tail fallback.
    float maxv=-FLT_MAX;
    int vec8=COLS&~7;
    for(int i=id*8;i<vec8;i+=WG*8) {
        float8 v=intel_convert_as_bfloat168_float8(vload8(0,a+i));
        for(int k=0;k<8;++k)maxv=fmax(maxv,v[k]);
    }
    for(int i=vec8+id;i<COLS;i+=WG)maxv=fmax(maxv,as_float((uint)a[i]<<16));
    maxv=work_group_reduce_max(maxv);
    float z=0.f;
    for(int i=id*8;i<vec8;i+=WG*8) {
        float8 p=exp(intel_convert_as_bfloat168_float8(vload8(0,a+i))-maxv);
        for(int k=0;k<8;++k)z+=p[k];
    }
    for(int i=vec8+id;i<COLS;i+=WG)z+=exp(as_float((uint)a[i]<<16)-maxv);
    z=work_group_reduce_add(z);
    float l=log(z);
    if(id==0) {
        if(label>=COLS)losses[row]=NAN;
        else {
            float score=as_float((uint)a[label]<<16);
            ushort bits=intel_convert_bfloat16_as_ushort((score-maxv)-l);
            losses[row]=-as_float((uint)bits<<16);
        }
    }
    if(write_grad) {
        float weight=weight_ptr[0];
        for(int i=id*8;i<vec8;i+=WG*8) {
            float8 raw=intel_convert_as_bfloat168_float8(vload8(0,a+i));
            ushort8 bits=rne((raw-maxv)-l);
            float8 p=exp(intel_convert_as_bfloat168_float8(bits));
            int8 index=(int8)(0,1,2,3,4,5,6,7)+i;
            float8 val=select((float8)(0.f),(float8)(weight),index==label);
            vstore8(rne(fma(-p,(float8)(weight),val)),0,dest+i);
        }
        for(int i=vec8+id;i<COLS;i+=WG) {
            float raw=as_float((uint)a[i]<<16);
            ushort bits=intel_convert_bfloat16_as_ushort((raw-maxv)-l);
            float p=exp(as_float((uint)bits<<16));
            float val=(i==label)?weight:0.f;
            dest[i]=intel_convert_bfloat16_as_ushort(fma(-p,weight,val));
        }
    }
}
