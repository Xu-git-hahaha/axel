#include <axel/tape.hpp>
#include <cstdio>
#include <random>

using namespace axel;
namespace {
constexpr int rows=1024, groups=4, span=1536, width=groups*span, rank_dim=192;
struct State {
    std::vector<BF16> output,input_grad;
    std::vector<float> master;
    bool operator==(const State& other) const {
        return output==other.output && input_grad==other.input_grad && master==other.master;
    }
};

State test(Algorithm algo,bool fuse) {
    Device device;
    device.load_file("core","build/core.bin");
    Tape graph(device,Options{algo});
    std::mt19937 generator(67);
    std::normal_distribution<float> random;
    std::vector<float> scale(width),buffer(rank_dim*width);
    auto matrix=[&](int r,int c)->Tensor&{
        for(int i=0;i<r*c;i++)buffer[i]=.02f*random(generator);
        return graph.parameter(r,c,buffer.data());
    };
    auto& x=graph.input(rows,width,true);
    auto& norm=graph.scale(width,scale.data());
    auto& down=matrix(rank_dim,width);
    auto& up=matrix(width,rank_dim);
    auto& branch=matrix(groups,width);
    auto compose=[&]()->Tensor&{
        if(fuse) {
            auto [y,side]=graph.normalized_gate(x,norm,down,up,groups,&branch);
            return graph.inject(x,y,*side);
        }
        auto& z=graph.rms(x,norm,span);
        auto [low,side]=graph.project_pair(z,down,branch);
        auto& high=graph.linear(graph.silu(low,float(groups)),up);
        return graph.inject(x,graph.mix(z,high,groups),side);
    };
    auto& residual=compose();
    // Flush the pending injection with an unrelated operation to force
    // the separate RMS path for the reference.
    if(!fuse)graph.add(x,x);
    auto& out=graph.rms(residual,graph.scale(width,scale.data()),span);
    auto labels=device.array<float>(x.size());
    device.zero(labels,size_t(x.size())*4);
    graph.mse(out,labels);
    std::vector<BF16> data(x.size());
    for(auto& a:data)a=round_bf(random(generator));
    graph.feed(x,data.data());
    for(int step=0;step<2;step++) {
        auto result=graph.step();
        if(!(result.loss>0 && result.grad_norm>0))throw std::runtime_error("Empty residual path");
    }
    State state;
    state.output.resize(out.size());state.input_grad.resize(x.size());
    device.transfer(state.output.data(),out.data,2ull*out.size());
    device.transfer(state.input_grad.data(),x.grad,2ull*x.size());
    for(auto& p:graph.parameters()) {
        size_t base=state.master.size();
        state.master.resize(base+p.size());
        device.transfer(state.master.data()+base,p.master,4ull*p.size());
    }
    return state;
}

void check_labels(){
    Device device;
    device.load_file("core","build/core.bin");
    Tape tape(device);
    constexpr int size=64;
    std::vector<float> w(size*size,.125f);
    auto& table=tape.parameter(size,size,w.data(),Kind::Matrix);
    auto ids=device.array<int32_t>(size);
    auto& x=tape.embedding(table,ids,size);
    tape.cross_entropy(tape.linear(x,table),ids);
    std::vector<int32_t> host(size,3);
    host[5]=size;
    device.transfer(ids,host.data(),4*size);
    bool rejected=false;
    try {tape.step();}catch(const std::out_of_range&){rejected=true;}
    if(!rejected)throw std::runtime_error("Invalid label accepted");
    std::vector<float> actual(size*size);
    device.transfer(actual.data(),tape.parameters().front().master,4*actual.size());
    if(actual!=w)throw std::runtime_error("Invalid labels modified parameters");
    host[5]=1;
    device.transfer(ids,host.data(),4*size);
    if(tape.step().step!=1)throw std::runtime_error("Invalid labels advanced schedule");
}
}
int main() try {
    check_labels();
    for(auto algo:{Algorithm::AdamW,Algorithm::Muon})
        if(!(test(algo,true)==test(algo,false)))
            throw std::runtime_error("Projected mixture differs from separate operations");
    std::puts("Stream and index tests passed");
}catch(const std::exception& e){
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
