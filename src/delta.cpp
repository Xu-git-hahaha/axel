#include <axel/delta.hpp>
#include <climits>
std::vector<uint8_t> generate_triangle(int rows,int heads,int order);
std::vector<uint8_t> generate_keys(int,int,int,int);
std::vector<uint8_t> generate_wy(int,int,int,int,bool);
std::vector<uint8_t> generate_output(int,int,int,int);
std::vector<uint8_t> generate_values(bool,int,int,int,int);
std::vector<uint8_t> generate_score_grad(int,int,int);
std::vector<uint8_t> generate_source(int,int,int,int);
std::vector<uint8_t> generate_state(bool,int,int,int,int,int);
namespace axel {
static bool direct_state(DeltaLayout dims) {
    auto [t,seq,h,v,d]=dims;
    int repeat=v/h;
    return !(repeat&(repeat-1)) && 2*v*d<=65535 && t/8<=65535 && seq/64<=65535;
}
static void state(Graph& graph,DeltaLayout dims,bool reverse,BF16* k,BF16* w,BF16* v,
                  float* prefix,BF16* history,BF16* result,float* source) {
    auto [t,seq,h,vh,d]=dims;
    auto& dev=graph.device();
    std::string name=reverse?"reverse":"forward";
    for(int dim:{t,seq,h,vh,d})name+="_"+std::to_string(dim);
    if(!dev.loaded(name))dev.load(name,generate_state(reverse,t,seq,h,vh,d));
    graph.emit(dev.kernel(name,"arc_state",16),{uint32_t(d/8),uint32_t(vh),uint32_t(t/seq)},
               k,w,v,prefix+t*vh,history,result,source);
}
void DeltaLayout::validate() const {
    if(sequence<=0 || tokens<=0 || tokens%sequence || sequence%64 || heads<=0 || values<=0 ||
       heads>values || values%heads || values>512 || int64_t(tokens)*values>(1<<20) ||
       (width!=64 && width!=128))throw std::invalid_argument("Invalid delta-rule dimensions");
}
DeltaBlock::DeltaBlock(Device& device,DeltaLayout dim,const BF16* retained)
    :owner(&device),layout(dim),saved_qkv(retained) {
    layout.validate();
    auto [t,seq,h,vh,d]=dim;
    int keys=h*t,rows=vh*t;
    q=device.array<BF16>(keys*d);
    k=device.array<BF16>(keys*d);
    if(!direct_state(layout) || 2*layout.columns()>65535)saved_qkv=nullptr;
    v=saved_qkv?nullptr:device.array<BF16>(rows*d);
    iq=device.array<float>(keys);
    ik=device.array<float>(keys);
    prefix=device.array<float>(2*rows);
    w=device.array<BF16>(rows*d);
    if(direct_state(layout))scaled_keys=device.array<BF16>(rows*d);
    history=device.array<BF16>(size_t(rows/64)*d*d);
    inverse=device.array<BF16>(rows*64);
    adjusted=device.array<BF16>(rows*d);
    scores=device.array<BF16>(rows*64);
    adjoint_scores=device.array<BF16>(rows*64);
}
DeltaBlock::~DeltaBlock() {
    if(!owner)return;
    for(void* p:{static_cast<void*>(q),static_cast<void*>(k),static_cast<void*>(v),
                 static_cast<void*>(iq),static_cast<void*>(ik),static_cast<void*>(prefix),
                 static_cast<void*>(w),static_cast<void*>(scaled_keys),static_cast<void*>(history),
                 static_cast<void*>(inverse),static_cast<void*>(adjusted),static_cast<void*>(scores),
                 static_cast<void*>(adjoint_scores)}) {
        if(p)owner->free(p);
    }
}

void DeltaBlock::forward(Graph& graph,const BF16* qkv,const BF16* beta,const float* log_gate,BF16* out) {
    auto& dev=graph.device();
    auto [t,seq,h,vh,d]=layout;
    if(&dev!=owner || !dev.loaded("delta") || !qkv || (saved_qkv && qkv!=saved_qkv) || !beta || !log_gate || !out)
        throw std::invalid_argument("Delta module or input missing");
    auto emit=[&](const std::string& name,uint32_t groups,uint32_t simd,const auto&... args) {
        if(groups%simd)throw std::logic_error("Invalid delta grid");
        graph.emit(dev.kernel("delta",name,16*simd),{groups/simd},args...);
    };
    uint32_t tiles=t*vh/64;
    float scale=float(1./std::sqrt(double(d)));
    if(saved_qkv)emit("delta_split",t*h,4,qkv,q,k,iq,ik,h,vh,d);
    else emit("delta_unpack",t*h,4,qkv,q,k,v,iq,ik,h,vh,d);
    graph.emit(dev.kernel("delta","delta_prefix",64),{tiles},log_gate,prefix,vh,1.4426950408889634f,0u,prefix+t*vh);
    auto gram=graph.temporary<float>(24,size_t(t)*vh*64);
    auto u=graph.temporary<BF16>(38,size_t(t)*vh*d);
    emit("delta_gram",tiles*((vh/h)%2?32:16),8,q,k,beta,prefix,gram,scores,adjoint_scores,h,vh,d,scale);
    auto scratch=graph.temporary<float>(6,7ull*tiles*256);
    graph.clear(inverse,size_t(tiles)*64*64*2);
    std::string name="triangle_"+std::to_string(t)+"_"+std::to_string(vh);
    if(!dev.loaded(name))dev.load(name,generate_triangle(t,vh,0x8412));
    graph.emit(dev.kernel(name,"arc_triangle",16),{4,uint32_t(vh),uint32_t(t/64)},gram,inverse,scratch);
    for(uint32_t level=1;level<=3;level++)
        emit("delta_inverse",tiles*(4-level),1,gram,inverse,scratch,vh,tiles,level);
    bool direct=direct_state(layout);
    auto kt=direct?scaled_keys:graph.temporary<BF16>(33,size_t(t)*h*d);
    auto rows_w=direct?w:graph.temporary<BF16>(34,size_t(t)*vh*d);
    if(direct){
        std::string name="wy_"+std::to_string(t)+"_"+std::to_string(h)+"_"
                           +std::to_string(vh)+"_"+std::to_string(d);
        if(saved_qkv)name+="_qkv";
        if(!dev.loaded(name))dev.load(name,generate_wy(t,h,vh,d,saved_qkv!=nullptr));
        graph.emit(dev.kernel(name,"arc_wy",16),{uint32_t(d/16),uint32_t(t/64),uint32_t(vh)},
                   inverse,k,saved_qkv?saved_qkv:v,beta,prefix+t*vh,w,u,scaled_keys);
    }else emit("delta_wy",tiles*(d/4),4,inverse,k,v,beta,prefix,rows_w,u,kt,w,h,vh,d,0u);
    if(direct)state(graph,layout,false,k,w,u,prefix,history,adjusted,prefix);
    else emit("delta_step"+std::to_string(d),t/seq*vh*(d/8),1,kt,rows_w,u,prefix,history,adjusted,h,vh,seq/64);
    if(direct){
        std::string key="output_"+std::to_string(t)+"_"+std::to_string(h)+"_"
                        +std::to_string(vh)+"_"+std::to_string(d);
        if(!dev.loaded(key))dev.load(key,generate_output(t,h,vh,d));
        graph.emit(dev.kernel(key,"arc_output",16),{uint32_t(d/32),uint32_t(t/16),uint32_t(vh)},
                   q,history,prefix+t*vh,scores,adjusted,out);
    } else emit("delta_out",tiles*(d/2),4,q,history,prefix,scores,adjusted,out,h,vh,d,scale);
}
void DeltaBlock::backward(Graph& graph,const BF16* beta,const BF16* dy,
                          BF16* dqkv,BF16* dbeta,float* dgate) {
    auto& dev=graph.device();
    auto [t,seq,h,vh,d]=layout;
    if(&dev!=owner || !dev.loaded("delta") || !dy || !dqkv || !dbeta || !dgate || !beta)
        throw std::invalid_argument("Invalid delta gradient graph");
    auto emit=[&](const std::string& name,uint32_t groups,uint32_t simd,const auto&... args) {
        if(groups%simd)throw std::logic_error("Invalid delta grid");
        graph.emit(dev.kernel("delta",name,16*simd),{groups/simd},args...);
    };
    float scale=float(1./std::sqrt(double(d)));
    uint32_t count=t*vh,tiles=count/64;
    auto dv0=graph.temporary<BF16>(10,count*d);
    auto source=graph.temporary<float>(11,tiles*d*d);
    auto dh=graph.temporary<BF16>(12,tiles*d*d);
    auto dv=graph.temporary<BF16>(13,count*d);
    auto raw=graph.temporary<BF16>(14,count*d);
    auto result=saved_qkv?dqkv:graph.temporary<BF16>(15,count*d);
    auto dbv=graph.temporary<float>(16,count*(d/16));
    auto ds=graph.temporary<BF16>(17,count*64);
    auto da=graph.temporary<BF16>(18,count*64);
    auto dq=graph.temporary<BF16>(19,count*d);
    auto dk=graph.temporary<BF16>(20,count*d);
    auto terms=graph.temporary<float>(21,count*(d/16)*4);
    auto last=graph.temporary<float>(22,tiles*(d/32)*(d/16+1));
    auto cross=graph.temporary<float>(25,tiles*8*d);
    auto dg=graph.temporary<float>(23,count);
    auto transposed=adjoint_scores;
    auto value_kernel=[&](bool adjoint) {
        std::string name=adjoint?"values_":"local_";
        name+=std::to_string(t)+"_"+std::to_string(vh)+"_"+std::to_string(d);
        int offset_heads=adjoint && saved_qkv?2*h:0;
        if(offset_heads)name+="_qkv_"+std::to_string(offset_heads);
        if(!dev.loaded(name))dev.load(name,generate_values(adjoint,t,vh,d,offset_heads));
        return dev.kernel(name,"arc_values",16);
    };
    Grid value_grid{uint32_t(d/32),uint32_t(t/16),uint32_t(vh)};
    if(direct_state(layout))graph.emit(value_kernel(false),value_grid,transposed,dy,dv0);
    else emit("delta_local",tiles*(d/2),4,transposed,dy,dv0,vh,d);
    if(direct_state(layout)) {
        std::string name="source_"+std::to_string(t)+"_"+std::to_string(h)+"_"
                         +std::to_string(vh)+"_"+std::to_string(d);
        if(!dev.loaded(name))dev.load(name,generate_source(t,h,vh,d));
        graph.emit(dev.kernel(name,"arc_source",16),{uint32_t(d/32),uint32_t(t/64*d/16),uint32_t(vh)},
                   q,prefix+count,dy,source);
    } else emit("delta_source",tiles*(d*d/128),8,q,prefix,dy,source,h,vh,d);
    if(direct_state(layout))state(graph,layout,true,k,w,dv0,prefix,dh,dv,source);
    else emit("delta_reverse"+std::to_string(d),t/seq*vh*(d/8),1,
         k,w,dv0,prefix,source,dh,dv,h,vh,seq/64,scale);
    if(direct_state(layout))graph.emit(value_kernel(true),value_grid,inverse,dv,raw,beta,saved_qkv?saved_qkv:v,result,dbv);
    else emit("delta_values",tiles*(d/2),4,inverse,dv,beta,v,raw,result,dbv,vh,d);
    if(direct_state(layout)) {
        auto key="score_grad_"+std::to_string(t)+"_"+std::to_string(vh)+"_"+std::to_string(d);
        if(!dev.loaded(key))dev.load(key,generate_score_grad(t,vh,d));
        graph.emit(dev.kernel(key,"arc_score_grad",16),{4,uint32_t(t/16),uint32_t(vh)},
                   dy,raw,adjusted,prefix+count,ds,da);
    } else emit("delta_score_grad",tiles*32,8,raw,dy,adjusted,prefix,ds,da,vh,d,scale);
    if(direct_state(layout)) {
        std::string name="keys_"+std::to_string(t)+"_"+std::to_string(h)+"_"
                         +std::to_string(vh)+"_"+std::to_string(d);
        if(!dev.loaded(name))dev.load(name,generate_keys(t,h,vh,d));
        graph.emit(dev.kernel(name,"arc_keys",16),{uint32_t(d/16),uint32_t(t/8),uint32_t(vh)},
                   q,k,beta,prefix+count,history,dh,dy,adjusted,raw,ds,da,dq,dk,terms,cross,scaled_keys);
    } else {
        auto qt=graph.temporary<BF16>(33,t*h*d);
        auto kt=graph.temporary<BF16>(34,t*h*d);
        auto scaled=graph.temporary<BF16>(35,count*d);
        emit("delta_panels",tiles*(d/4),4,q,k,beta,qt,kt,scaled,h,vh,d);
        emit("delta_keys",tiles*(d/2),4,q,k,beta,prefix,history,dh,dy,adjusted,raw,ds,da,dq,dk,terms,cross,qt,kt,scaled,h,vh,d,scale);
    }
    emit("delta_carry",tiles*(d/32)*8,8,history,dh,cross,last,d);
    emit("delta_controls",count/16,4,dbv,terms,last,prefix,beta,dbeta,dg,vh,d);
    graph.emit(dev.kernel("delta","delta_prefix",64),{tiles},dg,dgate,vh,1.f,1u,prefix+t*vh);
    if(saved_qkv)emit("delta_merge",t*h,4,q,k,iq,ik,dq,dk,dqkv,h,vh,d);
    else emit("delta_combine",t*h,4,q,k,iq,ik,dq,dk,result,dqkv,h,vh,d);
}
} // namespace axel
