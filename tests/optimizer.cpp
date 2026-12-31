// Binary test adapter. Input is an FP32 initializer followed by FP32 gradients.
// Output per step is the pre-clip norm, FP32 master and raw optimizer states.
#include <axel/train.hpp>
#include <iostream>
using namespace axel;
static void read_exact(void* p,size_t bytes) {
    if(!std::cin.read(static_cast<char*>(p),bytes))throw std::runtime_error("Insufficient input");
}
int main(int argc,char** argv) try {
    if(argc<6||argc>7)throw std::invalid_argument("optimizer core.bin adamw|muon|vector|matrix rows cols steps [count]");
    std::string mode=argv[2];
    if(mode!="adamw" && mode!="muon" && mode!="vector" && mode!="matrix")
        throw std::invalid_argument("Unknown optimizer mode");
    int r=std::stoi(argv[3]),c=std::stoi(argv[4]),steps=std::stoi(argv[5]);
    if(r<1||c<1||c>INT32_MAX/r||steps<1)throw std::invalid_argument("Invalid extent");
    int n=r*c;
    int count=argc==7?std::stoi(argv[6]):1;
    if(count<1||count>64)throw std::invalid_argument("Invalid count");
    Device dev;
    dev.load_file("core",argv[1]);
    Graph work(dev);
    Optimizer opt(dev,Options{mode=="muon"?Algorithm::Muon:Algorithm::AdamW});
    std::vector<float> values(n);
    std::vector<BF16> packed(n);
    for(int i=0;i<count;++i){
        read_exact(values.data(),4ull*n);
        opt.add(mode=="vector"?Kind::Vector:mode=="matrix"?Kind::Matrix:Kind::Linear,r,c,values.data());
    }
    opt.record(work);
    auto save=[&](void* src,size_t bytes) {
        dev.transfer(values.data(),src,bytes);
        std::cout.write(reinterpret_cast<const char*>(values.data()),bytes);
    };
    for(int t=1;t<=steps;++t) {
        for(auto& param:opt.parameters()) {
        read_exact(values.data(),4ull*n);
        if(param.vector())dev.transfer(param.grad,values.data(),4ull*n);
        else {
            std::transform(values.begin(),values.end(),packed.begin(),round_bf);
            dev.transfer(param.grad,packed.data(),2ull*n);
        }
        }
        opt.prepare(t);
        work.run();
        save(opt.norm,4);
        for(auto& param:opt.parameters()) {
        save(param.master,n*4ull);
        save(param.moment,n*(param.vector()?4ull:2ull));
        if(param.variance)save(param.variance,n*(param.vector()?4ull:2ull));
        }
        std::cout.flush();
    }
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
