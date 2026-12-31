// Synthetic data. Replace the two host buffers each step with the next batch.
#include <axel/tape.hpp>
#include <cstdio>
#include <random>
#include <vector>

int main(int argc,char** argv) try {
    using namespace axel;
    if(argc>3)throw std::invalid_argument("usage: train [adamw|muon] [steps]");
    std::string name=argc>1?argv[1]:"adamw";
    int steps=argc>2?std::stoi(argv[2]):6;
    if(steps<=0 || (name!="adamw" && name!="muon"))
        throw std::invalid_argument("Expected adamw or muon and a positive step count");
    Device device;
    device.load_file("core","build/core.bin");
    Options options;
    options.algorithm=name=="muon"?Algorithm::Muon:Algorithm::AdamW;
    Tape trainer(device,options);
    constexpr int batch=256,width=512,hidden=1024;
    std::mt19937 rng(42);
    auto matrix=[&](int rows,int cols)->Tensor& {
        std::normal_distribution<float> init(0.f,1.f/std::sqrt(float(cols)));
        std::vector<float> weights(rows*cols);
        for(auto& v:weights)v=init(rng);
        return trainer.parameter(rows,cols,weights.data());
    };
    auto& x=trainer.input(batch,width);
    auto& gate=matrix(hidden,width);
    auto& up=matrix(hidden,width);
    auto& down=matrix(width,hidden);
    auto& scores=trainer.mlp(x,gate,up,down);
    auto labels=device.array<int32_t>(batch);
    trainer.cross_entropy(scores,labels);
    auto features=device.host<BF16>(batch*width);
    auto classes=device.host<int32_t>(batch);
    std::normal_distribution<float> sample;
    for(int i=0;i<steps;++i) {
        for(int row=0;row<batch;++row) {
            int argmax=0;
            BF16* v=features+row*width;
            for(int j=0;j<width;++j) {
                v[j]=round_bf(sample(rng));
                if(widen(v[j])>widen(v[argmax]))argmax=j;
            }
            classes[row]=argmax;
        }
        trainer.feed(x,features);
        device.transfer(labels,classes,batch*sizeof(int32_t));
        Metrics m=trainer.step();
        std::printf("step %d  loss %.6f  grad_norm %.6f  lr %.6g\n",m.step,m.loss,m.grad_norm,m.lr);
    }
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
