#pragma once
#include <axel/tape.hpp>
#include <functional>
#include <random>
#include <string>
#include <vector>

// A dense text recipe. All operations and optimizer policies live in the
// engine. A caller can supply the initial FP32 values in registration order.
namespace text {
using namespace axel;

enum class Init { Zero, Unit, Normal, LogUniform };
using Initializer=std::function<void(const std::string&,Init,float*,size_t)>;
struct Generator {
    std::mt19937 rng;
    explicit Generator(unsigned seed):rng(seed){}
    void operator()(const std::string&,Init kind,float* data,size_t n) {
        if(kind==Init::Normal) {
            std::normal_distribution<float> draw(0.f,.02f);
            for(size_t j=0;j<n;j++)data[j]=draw(rng);
        } else if(kind==Init::LogUniform) {
            std::uniform_real_distribution<float> draw(.01f,16.f);
            for(size_t j=0;j<n;j++)data[j]=std::log(draw(rng));
        } else std::fill_n(data,n,kind==Init::Unit?1.f:0.f);
    }
};
struct Recipe {
    static constexpr int vocabulary=248320,hidden=1536,intermediate=3648;
    static constexpr int streams=4,rank=192,context=1024,head=128;
    static constexpr int values=12,keys=6,kv=2,filter=4;
    static constexpr int routing=4,index_head=64,compress=4,budget=256;
    static constexpr int rotary=32;
    static constexpr float base=10000000.f;
    int layers=20;
};

class LanguageModel:public Recipe {
    Tape& t;
    Initializer init;
    std::string prefix;
    Tensor *table;
    struct Mixer {
        Parameter* norm;
        Tensor *down,*up,*side;
    };
    struct Layer {
        bool indexed;
        Parameter *bias=nullptr,*rate=nullptr,*filter_weight=nullptr,*scale=nullptr;
        Parameter *qn=nullptr,*kn=nullptr,*iqn=nullptr,*ikn=nullptr;
        Tensor *q=nullptr,*k=nullptr,*v=nullptr,*o=nullptr,*idx=nullptr;
        Tensor *a=nullptr,*b=nullptr,*z=nullptr;
        Tensor *gate,*up,*down;
        Mixer attn,mix;
    };
    std::vector<Layer> blocks;
    Mixer final;
    Tensor* matrix(const std::string& name,int r,int c,Kind kind=Kind::Linear) {
        std::vector<float> data(size_t(r)*c);
        init(prefix+name+".weight",Init::Normal,data.data(),data.size());
        count+=data.size();
        return &t.parameter(r,c,data.data(),kind);
    }
    Parameter* vector(const std::string& name,int n,Init kind=Init::Zero) {
        std::vector<float> data(n);
        init(prefix+name,kind,data.data(),n);
        count+=n;
        return &t.scale(n,data.data());
    }
    Mixer mixer(const std::string& name,bool side=true) {
        int n=streams*hidden;
        return {vector(name+".hc_norm.weight",n),
                matrix(name+".input_mix_weight_down",rank,n),
                matrix(name+".input_mix_weight_up",n,rank),
                side?matrix(name+".block_inject_weight",streams,n):nullptr};
    }
    std::pair<Tensor&,Tensor*> mix(Tensor& x,Mixer& m) {
        return t.normalized_gate(x,*m.norm,*m.down,*m.up,streams,m.side);
    }
    Tensor& normalized_heads(Tensor& x,Parameter& norm) {
        return t.view(t.rms(t.view(x,norm.size()),norm,0,1.e-6f,1.f,
                            norm.size()==head?x.cols/head:1,norm.size()==head?context:1),x.cols);
    }
    Tensor& recurrent(Tensor& x,Layer& layer) {
        auto& qkv=t.linear(x,*layer.q);
        auto& z=t.linear(x,*layer.z);
        auto& b=t.linear(x,*layer.b);
        auto& a=t.linear(x,*layer.a);
        auto& conv=t.causal_conv(qkv,*layer.filter_weight,context);
        auto& rule=t.delta_rule(conv,a,b,*layer.rate,*layer.bias,context,head);
        return t.linear(t.gated_rms(rule,z,*layer.scale),*layer.o);
    }
    Tensor& indexed(Tensor& x,Layer& layer) {
        auto [queries,gate]=t.split(t.linear(x,*layer.q),2*head,head);
        auto& q=t.rotary(normalized_heads(queries,*layer.qn),context,head,rotary,base);
        auto& keys=t.linear(x,*layer.k);
        auto& k=t.rotary(normalized_heads(keys,*layer.kn),context,head,rotary,base);
        auto& v=t.linear(x,*layer.v);
        auto [u,w]=t.split(t.linear(x,*layer.idx),(routing+1)*index_head,routing*index_head);
        auto& iq=t.rotary(normalized_heads(u,*layer.iqn),context,index_head,rotary,base);
        auto& ik=t.rotary(normalized_heads(t.pool(w,compress),*layer.ikn),context/compress,
                          index_head,rotary,base,compress);
        auto route=t.index_mask(q,k,iq,ik,context,head,budget);
        auto& y=t.attention(q,k,v,route.first,context,head);
        return t.linear(t.sigmoid_gate(y,gate),*layer.o);
    }
public:
    size_t count=0;
    LanguageModel(Tape& tape,Initializer source,Recipe spec={}):Recipe(spec),t(tape),init(std::move(source)) {
        if(!init || layers<1 || layers>256)throw std::invalid_argument("Invalid text recipe");
        prefix="model.";
        table=matrix("embed_tokens",vocabulary,hidden,Kind::Matrix);
        for(int j=0;j<layers;j++) {
            prefix="model.layers."+std::to_string(j)+".";
            Layer layer{};
            layer.indexed=(j+1)%4==0;
            if(layer.indexed) {
                layer.q=matrix("self_attn.q_proj",2*values*head,hidden);
                layer.k=matrix("self_attn.k_proj",kv*head,hidden);
                layer.v=matrix("self_attn.v_proj",kv*head,hidden);
                layer.o=matrix("self_attn.o_proj",hidden,values*head);
                layer.qn=vector("self_attn.q_norm.weight",head);
                layer.kn=vector("self_attn.k_norm.weight",head);
                layer.idx=matrix("self_attn.indexer.index_qk_proj",(routing+1)*index_head,hidden);
                layer.iqn=vector("self_attn.indexer.q_layernorm.weight",index_head);
                layer.ikn=vector("self_attn.indexer.k_layernorm.weight",index_head);
            } else {
                int channels=(keys*2+values)*head;
                layer.bias=vector("linear_attn.dt_bias",values,Init::Unit);
                layer.rate=vector("linear_attn.A_log",values,Init::LogUniform);
                layer.filter_weight=vector("linear_attn.conv1d.weight",channels*filter,Init::Normal);
                layer.scale=vector("linear_attn.norm.weight",head,Init::Unit);
                layer.o=matrix("linear_attn.out_proj",hidden,values*head);
                layer.q=matrix("linear_attn.in_proj_qkv",channels,hidden);
                layer.z=matrix("linear_attn.in_proj_z",values*head,hidden);
                layer.b=matrix("linear_attn.in_proj_b",values,hidden);
                layer.a=matrix("linear_attn.in_proj_a",values,hidden);
            }
            layer.gate=matrix("mlp.gate_proj",intermediate,hidden);
            layer.up=matrix("mlp.up_proj",intermediate,hidden);
            layer.down=matrix("mlp.down_proj",hidden,intermediate);
            layer.attn=mixer("attn_hyper_connection");
            layer.mix=mixer("mlp_hyper_connection");
            blocks.push_back(layer);
        }
        prefix="model.";
        final=mixer("hyper_connection_mixer",false);
    }
    Tensor& forward(const int32_t *ids) {
        Tensor* x=&t.repeat(t.embedding(*table,ids,context),streams);
        for(auto& layer:blocks) {
            auto [a,w]=mix(*x,layer.attn);
            auto& out=layer.indexed?indexed(a,layer):recurrent(a,layer);
            auto& h=t.inject(*x,out,*w);
            auto [b,z]=mix(h,layer.mix);
            auto& y=t.mlp(b,*layer.gate,*layer.up,*layer.down);
            x=&t.inject(h,y,*z);
        }
        auto [last,unused]=mix(*x,final);
        return t.linear(last,*table);
    }
};
} // namespace text
