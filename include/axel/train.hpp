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
enum class Schedule {Constant,Cosine};
struct Options {
    Algorithm algorithm=Algorithm::AdamW;
    double lr=2e-4;
    double decay=0.1;
    int warmup=10;
    bool compact=false;
    bool fp32_state=false;
    float momentum=.9f;
    double beta1=0.9;
    double beta2=0.95;
    double eps=1e-8;
    float max_grad_norm=1.f;
    Schedule lr_schedule=Schedule::Constant;
    int total_steps=0;
    double min_lr=0.0;
    int grad_accum_steps=1;
    bool autotune=false;
    bool eval_only=false;
    double learning_rate(int step,double lr_override=-1.0) const;
    std::array<float,4> schedule(int step) const;
    std::array<float,10> coefficients(int step,double lr_override=-1.0) const;
    bool default_hyperparams() const {
        return beta1==0.9 && beta2==0.95 && eps==1e-8 && max_grad_norm==1.f;
    }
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
    void read_floats(Device&,float* dst) const;
    void write_floats(Device&,const float* src);
    int size() const {return rows*cols;}
    size_t numel() const {return size_t(rows)*size_t(cols);}
    bool vector() const {return kind==Kind::Vector;}
    bool fp32_state=false;
    bool muon() const {return !variance && !fp32_state;}
};
class Ops {
    friend class Tape;
    void ordered_impl(Op,int,int,int,const float*,const float*,float*,int,bool,bool);
    Graph& graph;
    bool autotune=false;
    // Reuse the coordinate table across Newton-Schulz iterations.
    std::map<std::array<int,4>,std::pair<uint32_t*,uint32_t>> gram_tables;
public:
    explicit Ops(Graph& g,bool tune=false):graph(g),autotune(tune){}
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
    std::vector<void*> owned;
    bool recorded=false;
    friend class Tape;
    float* partial=nullptr;
    size_t partial_capacity_=0;
    int step_count_=0;
    std::map<const void*,float*> targets;
    void plan_norm();
    void stage_norm(Graph&,BF16*,int,float* squares=nullptr);
    float* staged_norm(Graph&,BF16*);
    void repair_norm(Graph&,BF16*,float*,const int32_t*,int,int);
    template<class T> T* alloc_owned(size_t count) {
        T* p=d.array<T>(count);
        owned.push_back(p);
        return p;
    }
    void* alloc_raw(size_t bytes,bool packed=false) {
        void* p=d.alloc(bytes,packed);
        owned.push_back(p);
        return p;
    }
public:
    float *norm,*coef;
    Optimizer(Device& dev,Options options);
    Optimizer(const Optimizer&)=delete;
    ~Optimizer();
    Parameter& add(Kind kind,int rows,int cols,const float* src);
    void record(Graph& graph);
    void prepare(int step,double lr_override=-1.0);
    Device& device() {return d;}
    const Options& options() const {return opts;}
    int step_count() const noexcept {return step_count_;}
    int next_step() noexcept {return ++step_count_;}
    std::deque<Parameter>& parameters() {return params;}
    const std::deque<Parameter>& parameters() const {return params;}
};
} // namespace axel
