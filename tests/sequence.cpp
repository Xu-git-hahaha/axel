#include <axel/tape.hpp>
#include <axel/delta.hpp>
#include <cstdio>
#include <random>

std::vector<uint8_t> generate_score_grad(int,int,int);
std::vector<uint8_t> generate_teacher(int,int,int,int,int);
using namespace axel;
namespace {
// Public products must overwrite the entire destination, including
// unused tiles. A 32-column remainder needs two subgroups along N.
void causal_product(int n) {
    Device dev;
    std::vector<float> data(n*n,1.f);
    auto x=dev.array<float>(data.size()),y=dev.array<float>(data.size());
    dev.transfer(x,data.data(),data.size()*sizeof(float));
    dev.transfer(y,data.data(),data.size()*sizeof(float));
    Graph graph(dev);
    Ops(graph).ordered(Op::NT,n,n,n,x,x,y,1,true);
    graph.run();
    dev.transfer(data.data(),y,data.size()*sizeof(float));
    for(int i=0;i<n;i++)for(int j=0;j<n;j++){
        float z=data[i*n+j];
        if(j<=i?z!=float(n):(z!=0.f && z!=float(n)))
            throw std::runtime_error("Incomplete public causal product");
    }
}
// Compare only the lower triangle read by the detached causal target.
// Include multiple sequences and a non-power-of-two query/key head ratio.
void teacher(int t,int h,int kv,int depth,int batch) {
    Device dev;
    dev.load_file("attention","build/attention.bin");
    dev.load("scores",generate_teacher(t,h,kv,depth,batch));
    std::mt19937 rng(211);
    std::normal_distribution<float> sample(0.f,.2f);
    auto make=[&](int heads){
        std::vector<BF16> data(t*batch*heads*depth);
        for(auto& v:data)v=round_bf(sample(rng));
        auto p=dev.array<BF16>(data.size());
        dev.transfer(p,data.data(),data.size()*2);
        return p;
    };
    auto q=make(h),k=make(kv);
    size_t n=size_t(batch)*h*t*t;
    auto actual=dev.array<BF16>(n),ref=dev.array<BF16>(n);
    dev.zero(actual,2*n);
    Graph graph(dev);
    graph.emit(dev.kernel("attention","teacher_scores",16),
               {uint32_t(t/16),uint32_t(t/16),uint32_t(batch*h)},q,k,ref,t,h,kv,depth);
    graph.emit(dev.kernel("scores","arc_teacher",16),
               {uint32_t(t/32*(h/kv)),uint32_t(t/32*kv),uint32_t(batch)},q,k,actual);
    graph.run();
    std::vector<BF16> a(n),b(n);
    dev.transfer(a.data(),actual,2*n);
    dev.transfer(b.data(),ref,2*n);
    for(size_t row=0;row<n/t;++row)
        if(!std::equal(a.data()+row*t,a.data()+row*t+row%t+1,b.data()+row*t))
            throw std::runtime_error("Teacher score mismatch");
}
// Validate both diagonals, the zero region and the interleaved head
// stride against the independent subgroup implementation.
void score_grad(int t,int heads,int depth) {
    Device dev;
    dev.load_file("delta","build/delta.bin");
    dev.load("score",generate_score_grad(t,heads,depth));
    std::mt19937 gen(19);
    std::normal_distribution<float> normal(0.f,.2f);
    int rows=t*heads,n=rows*64;
    auto matrix=[&]{
        std::vector<BF16> data(rows*depth);
        for(auto& x:data)x=round_bf(normal(gen));
        auto dst=dev.array<BF16>(data.size());
        dev.transfer(dst,data.data(),data.size()*sizeof(BF16));
        return dst;
    };
    auto dy=matrix(),raw=matrix(),value=matrix();
    std::vector<float> gate(2*rows);
    for(int i=0;i<rows;i++) {
        int time=i/heads,chunk=time/64*heads+i%heads;
        gate[rows+chunk*64+time%64]=gate[i]=normal(gen);
    }
    auto g=dev.array<float>(2*rows);
    dev.transfer(g,gate.data(),gate.size()*sizeof(float));
    auto ref=dev.array<BF16>(2*n),out=dev.array<BF16>(2*n);
    Graph graph(dev);
    graph.emit(dev.kernel("delta","delta_score_grad",128),{uint32_t(rows/16)},
               raw,dy,value,g,ref,ref+n,heads,depth,float(1./std::sqrt(double(depth))));
    graph.emit(dev.kernel("score","arc_score_grad",16),{4,uint32_t(t/16),uint32_t(heads)},
               dy,raw,value,g+rows,out,out+n);
    graph.run();
    std::vector<BF16> a(2*n),b(2*n);
    dev.transfer(a.data(),out,a.size()*sizeof(BF16));
    dev.transfer(b.data(),ref,b.size()*sizeof(BF16));
    if(a!=b)throw std::runtime_error("Delta score gradient mismatch");
}
// A caller retaining the packed input may skip both copies of V. Compare
// all public results with a separate value allocation, including dBeta.
void packed_values(int heads,int values,int depth) {
    Device dev;
    dev.load_file("delta","build/delta.bin");
    constexpr int t=256;
    DeltaLayout layout{t,128,heads,values,depth};
    std::mt19937 gen(27);
    std::normal_distribution<float> normal(0.f,.12f);
    auto input=[&](int size,float bias){
        std::vector<BF16> host(size);
        for(auto& x:host)x=round_bf(bias+normal(gen));
        auto p=dev.array<BF16>(size);
        dev.transfer(p,host.data(),size*sizeof(BF16));
        return p;
    };
    int rows=t*values,n=t*layout.columns(),m=rows*depth;
    auto qkv=input(n,0.f),beta=input(rows,.5f),dy=input(m,0.f);
    std::vector<float> rate(rows);
    for(auto& x:rate)x=-.1f-std::abs(normal(gen));
    auto gate=dev.array<float>(rows);
    dev.transfer(gate,rate.data(),rows*sizeof(float));
    auto run=[&](const BF16* saved){
        DeltaBlock block(dev,layout,saved);
        Graph graph(dev);
        auto out=dev.array<BF16>(m),dqkv=dev.array<BF16>(n);
        auto db=dev.array<BF16>(rows);
        auto dg=dev.array<float>(rows);
        block.forward(graph,qkv,beta,gate,out);
        block.backward(graph,beta,dy,dqkv,db,dg);
        graph.run();
        std::vector<BF16> data(m+n+3*rows);
        dev.transfer(data.data(),out,m*sizeof(BF16));
        dev.transfer(data.data()+m,dqkv,n*sizeof(BF16));
        dev.transfer(data.data()+m+n,db,rows*sizeof(BF16));
        dev.transfer(data.data()+m+n+rows,dg,rows*sizeof(float));
        return data;
    };
    auto copied=run(nullptr);
    if(copied!=run(qkv))throw std::runtime_error("Packed value mismatch");
}
// Integer scores deliberately tie. The partial final group remains
// causal even when all complete slots have been consumed.
void grouped_mask() {
    Device dev;
    dev.load_file("attention","build/attention.bin");
    constexpr int t=256,h=3,batch=2;
    for(int f:{2,4,8}) {
        int g=t/f,budget=9;
        std::vector<float> scores(batch*h*t*g);
        for(size_t i=0;i<scores.size();++i)scores[i]=float(int((i^((i/13)*19))%9)-4);
        auto src=dev.array<float>(scores.size());
        dev.transfer(src,scores.data(),scores.size()*4);
        std::vector<uint8_t> mask(batch*t*t);
        auto out=dev.array<uint8_t>(mask.size());
        Graph graph(dev);
        graph.emit(dev.kernel("attention","choose_groups",g),{batch*t},src,out,t,h,f,budget);
        graph.run();
        dev.transfer(mask.data(),out,mask.size());
        for(int r=0;r<batch*t;++r) {
            int row=r%t,valid=(row+1)/f;
            std::vector<float> votes(g);
            for(int a=0;a<h;++a)for(int j=0;j<valid;++j)
                votes[j]+=std::max(0.f,scores[((r/t*h+a)*t+row)*g+j]);
            for(int j=0;j<g;++j) {
                int rank=0;
                for(int i=0;i<valid;++i)rank+=votes[i]>votes[j] || (votes[i]==votes[j] && i<j);
                for(int p=0;p<f;++p) {
                    bool expected=j<valid ? rank<budget : j*f+p<=row;
                    if(mask[r*t+j*f+p]!=expected)throw std::runtime_error("Causal ranking mismatch");
                }
            }
        }
    }
}
// Run the same Q, K and V twice. A mask supplied by the caller always
// takes the dense route, so it also exercises the values skipped by the
// internal causal producer. Seed its first pass with a fully open mask.
void compare_attention(int t,int h,int batch) {
    Device dev;
    dev.load_file("core","build/core.bin");
    dev.load_file("attention","build/attention.bin");
    Tape tape(dev);
    constexpr int d=64;
    int rows=t*batch;
    std::mt19937 gen(81);
    std::normal_distribution<float> normal;
    auto input=[&](int width)->Tensor& {
        auto& x=tape.input(rows,width,true);
        std::vector<BF16> v(x.size());
        for(auto& a:v)a=round_bf(.25f*normal(gen));
        tape.feed(x,v.data());
        return x;
    };
    auto seed=gen;
    auto& q=input(h*d);
    auto& k=input(d);
    auto& v=input(d);
    gen=seed;
    normal.reset();
    auto& q2=input(h*d);
    auto& k2=input(d);
    auto& v2=input(d);
    auto& iq=input(4*d);
    auto& ik=tape.pool(input(d),4);
    auto mask=tape.index_mask(q,k,iq,ik,t,d,128).first;
    auto external=dev.array<uint8_t>(rows*t);
    std::vector<uint8_t> host(rows*t,1);
    dev.transfer(external,host.data(),host.size());
    auto& a=tape.attention(q,k,v,mask,t,d);
    auto& b=tape.attention(q2,k2,v2,external,t,d);
    auto& scale=tape.scale(h*d,std::vector<float>(h*d,0.f).data());
    auto& out=tape.rms(tape.add(a,b),scale);
    auto labels=dev.array<float>(out.size());
    std::vector<float> target(out.size());
    for(auto& x:target)x=normal(gen);
    dev.transfer(labels,target.data(),target.size()*sizeof(float));
    tape.mse(out,labels);
    tape.step();
    dev.transfer(host.data(),mask,host.size());
    dev.transfer(external,host.data(),host.size());
    tape.step();
    auto same=[&](const BF16* x,const BF16* y,int n) {
        std::vector<BF16> u(n),v(n);
        dev.transfer(u.data(),x,n*sizeof(BF16));
        dev.transfer(v.data(),y,n*sizeof(BF16));
        if(u!=v || !std::any_of(u.begin(),u.end(),[](BF16 x){return widen(x)!=0.f;}))
            throw std::runtime_error("Dense and causal attention disagree or are empty");
    };
    same(a.data,b.data,a.size());
    same(q.grad,q2.grad,q.size());
    same(k.grad,k2.grad,k.size());
    same(v.grad,v2.grad,v.size());
}
constexpr int t=1024,d=128,width=4*d;
void verify(bool recurrent) {
    Device dev;
    dev.load_file("core","build/core.bin");
    if(recurrent)dev.load_file("delta","build/delta.bin");
    else dev.load_file("attention","build/attention.bin");
    Tape tape(dev);
    std::mt19937 gen(105);
    std::normal_distribution<float> normal;
    auto sample=[&] {return round_bf(.25f*normal(gen));};
    auto input=[&](int channels)->Tensor& {
        auto& v=tape.input(t,channels,true);
        std::vector<BF16> data(v.size());
        std::generate(data.begin(),data.end(),sample);
        tape.feed(v,data.data());
        return v;
    };
    auto scale=[&](int n,float value)->Parameter& {
        return tape.scale(n,std::vector<float>(n,value).data());
    };
    auto& x=input(recurrent?2*width:width);
    Tensor* out;
    const uint8_t* selection=nullptr;
    const float* auxiliary=nullptr;
    Tensor *key_index=nullptr;
    if(recurrent) {
        auto& conv=tape.causal_conv(x,scale(x.cols*4,.3f),t);
        auto& a=input(4);
        auto& b=input(4);
        auto& u=tape.delta_rule(conv,a,b,scale(4,-2.f),scale(4,1.f),t,d);
        out=&tape.gated_rms(u,input(width),scale(d,1.f));
    } else {
        auto& q=tape.view(tape.rms(tape.view(x,d),scale(d,0.f)),width);
        auto& k=input(2*d);
        auto& v=input(2*d);
        auto mask=dev.array<uint8_t>(t*t);
        std::vector<uint8_t> causal(t*t);
        for(int i=0;i<t;i++)std::fill_n(causal.data()+i*t,i+1,1);
        dev.transfer(mask,causal.data(),causal.size());
        auto& dense=tape.attention(q,k,v,mask,t,d);
        auto& index=input(4*64);
        auto& keys=tape.pool(input(64),4);
        auto route=tape.index_mask(q,k,index,keys,t,d,128);
        selection=route.first;
        auxiliary=route.second;
        key_index=&keys;
        tape.auxiliary_scale(.01f);
        out=&tape.add(dense,tape.attention(q,k,v,selection,t,d));
    }
    auto target=dev.array<float>(t*width);
    std::vector<float> labels(t*width);
    for(float& v:labels)v=normal(gen);
    dev.transfer(target,labels.data(),labels.size()*sizeof(float));
    tape.mse(*out,target);
    bool changed=false;
    std::vector<BF16> grad(x.size());
    for(int i=0;i<3;i++) {
        auto result=tape.step();
        if(result.step!=i+1 || !(result.grad_norm>0.f))
            throw std::runtime_error("No parameter gradient");
        std::vector<BF16> current(x.size());
        dev.transfer(current.data(),x.grad,current.size()*sizeof(BF16));
        if(!std::all_of(current.begin(),current.end(),[](BF16 v){return std::isfinite(widen(v));}))
            throw std::runtime_error("Nonfinite input gradient");
        if(selection) {
            std::vector<uint8_t> active(t*t);
            dev.transfer(active.data(),selection,active.size());
            for(int r=0;r<t;r++) {
                int seen=0;
                for(int c=0;c<t;c++)if(active[r*t+c]) {
                    if(c>r)throw std::runtime_error("Noncausal index mask");
                    ++seen;
                }
                if(seen!=std::min(128,4*((r+1)/4))+(r+1)%4)
                    throw std::runtime_error("Incorrect active key count");
            }
            float kl=0;
            dev.transfer(&kl,auxiliary,sizeof(kl));
            std::vector<BF16> dk(key_index->size());
            dev.transfer(dk.data(),key_index->grad,dk.size()*sizeof(BF16));
            if(!(kl>0.f && std::isfinite(kl)) ||
               !std::all_of(dk.begin(),dk.end(),[](BF16 v){return std::isfinite(widen(v));}) ||
               !std::any_of(dk.begin(),dk.end(),[](BF16 v){return widen(v)!=0.f;}))
                throw std::runtime_error("Missing index loss or invalid key gradient");
        }
        changed|=i && current!=grad;
        grad.swap(current);
    }
    if(!changed)throw std::runtime_error("Input gradients stayed constant");
}
}
int main() try {
    causal_product(32);
    causal_product(96);
    causal_product(512);
    teacher(256,6,2,32,2);
    teacher(512,4,4,64,1);
    teacher(1024,12,2,128,1);
    score_grad(64,1,64);
    score_grad(192,5,128);
    score_grad(1024,12,128);
    packed_values(2,2,64);
    packed_values(3,6,128);
    packed_values(1,4,128);
    grouped_mask();
    compare_attention(256,3,2);
    compare_attention(512,4,1);
    compare_attention(1024,3,1);
    compare_attention(2048,2,1);
    verify(true);
    verify(false);
    std::puts("Sequence training OK");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
