#pragma once
#include "runtime.hpp"
#include <algorithm>
#include <deque>
#include <cmath>
#include <cstring>

namespace axel {
using BF16 = uint16_t;
inline BF16 round_bf(float v) {
    uint32_t u;
    std::memcpy(&u,&v,4);
    if((u & 0x7fffffffu)>0x7f800000u) return 0x7fc0;
    return BF16((u+0x7fff+((u>>16)&1))>>16);
}
inline float widen(BF16 b) {
    uint32_t bits=uint32_t(b)<<16;
    float v;
    std::memcpy(&v,&bits,4);
    return v;
}
inline uint32_t divup(uint32_t a,uint32_t b) {return a/b+(a%b!=0);}
enum class Kind {Linear,Matrix,Vector};
enum class Algorithm {AdamW,Muon,SGD};
struct Options {
    Algorithm algorithm=Algorithm::AdamW;
    double lr=2e-4;
    double decay=0.1;
    int warmup=10;
    bool compact=false;
    bool fp32_state=false;
    float momentum=.9f;
    std::array<float,4> schedule(int step) const;
};
struct Parameter {
    int rows,cols;
    Kind kind;
    float *master;
    BF16 *weight;
    void *grad,*moment,*variance;
    // Compact AdamW matrices use low and weight in place of master.
    BF16 *low=nullptr;
    int32_t *tags=nullptr;
    static constexpr size_t radix_tile=512;
    bool radix() const {return tags && size()%radix_tile==0;}
    void read_matrix(Device&,size_t start,size_t count,float* values,BF16* first,BF16* second) const;
    int size() const {return rows*cols;}
    bool vector() const {return kind==Kind::Vector;}
    bool fp32_state=false;
    bool muon() const {return !variance && !fp32_state;}
};
class Ops {
    friend class Tape;
    void ordered_impl(Op,int,int,int,const float*,const float*,float*,int,bool,bool);
    Graph& graph;
    // Reuse the coordinate table across Newton-Schulz iterations.
    std::map<std::array<int,4>,std::pair<uint32_t*,uint32_t>> gram_tables;
public:
    explicit Ops(Graph& g):graph(g){}
    template<class... T> void dispatch(const std::string& name,uint32_t threads,Grid grid,const T&... args) {
        graph.emit(graph.device().kernel("core",name,threads),grid,args...);
    }
    void ordered(Op op,int m,int k,int n,const float* a,const float* b,float* c,int batch=1,bool causal=false);
    bool split(Op op,int m,int k,int n,const BF16* a,const BF16* b,BF16* c,
               int side=0,const BF16* v=nullptr,BF16* z=nullptr,int batches=1);
    bool segmented(int m,int k,int n,const BF16* a,const BF16* b,BF16* c);
    void token_loss(int rows,int cols,const BF16* logits,const int32_t* target,BF16* grad,float* scalar);
    void gram(const BF16* x,BF16* g,BF16* polynomial,int rows,int cols,int count);
    void mm(Op op,int m,int k,int n,const BF16* a,const BF16* b,BF16* c,int batches=1);
};
class Optimizer {
    Device& d;
    const Options opts;
    std::deque<Parameter> params;
    bool recorded=false;
    friend class Tape;
    float* partial=nullptr;
    std::map<const void*,float*> targets;
    void plan_norm();
    void stage_norm(Graph&,BF16*,int,float* squares=nullptr);
    float* staged_norm(Graph&,BF16*);
    void repair_norm(Graph&,BF16*,float*,const int32_t*,int,int);
public:
    float *norm,*coef;
    Optimizer(Device& dev,Options options);
    Optimizer(const Optimizer&)=delete;
    Parameter& add(Kind kind,int rows,int cols,const float* src);
    void record(Graph& graph);
    void prepare(int step);
    const auto& parameters() const {return params;}
};
} // namespace axel
