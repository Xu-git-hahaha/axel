#include "qwen4.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

int main(int argc,char** argv) try {
    using namespace axel;
    if(argc<3 || argc>4)
        throw std::invalid_argument("usage: pretrain adamw|muon steps [initial-f32-stream] < tokens.i32");
    std::string method=argv[1];
    int steps=std::stoi(argv[2]);
    if(steps<1 || (method!="adamw" && method!="muon"))
        throw std::invalid_argument("Invalid optimizer or step count");
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    Device device;
    for(std::string module:{"core","vocab","delta","attention"})
        device.load_file(module,"build/"+module+".bin");
    Options options;
    options.compact=true;
    if(method=="muon")options.algorithm=Algorithm::Muon;
    Tape tape(device,options);
    std::ifstream reader;
    text::Initializer source=text::Generator(42);
    if(argc==4) {
        reader.open(argv[3],std::ios::binary);
        if(!reader)throw std::runtime_error("Cannot open the FP32 initialization stream");
        source=[&](const std::string& name,text::Init,float* p,size_t n) {
            if(!reader.read(reinterpret_cast<char*>(p),n*4))
                throw std::runtime_error("Incomplete initialization at "+name);
        };
    }
    text::LanguageModel model(tape,std::move(source));
    if(model.count!=999663720)throw std::logic_error("Incorrect text parameter count");
    constexpr int n=text::Recipe::context;
    auto ids=device.array<int32_t>(n+1);
    auto& logits=model.forward(ids);
    tape.auxiliary_scale(.01f);
    tape.token_loss(logits,ids+1);
    std::cout<<"parameters "<<model.count<<" tensors "<<tape.parameters().size()
             <<" commands "<<tape.commands()<<std::endl;
    std::array<int32_t,n+1> tokens{};
    for(int i=0;i<steps;i++) {
        if(i)tokens[0]=tokens[n];
        int start=i?1:0;
        if(!std::cin.read(reinterpret_cast<char*>(tokens.data()+start),4*(n+1-start)))
            throw std::runtime_error("Unexpected end of token stream");
        auto begin=std::chrono::steady_clock::now();
        device.transfer(ids,tokens.data(),sizeof(tokens));
        auto result=tape.step();
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        std::cout<<std::setprecision(10)<<result.step<<" "<<result.loss<<" "
                 <<result.grad_norm<<" "<<result.lr<<" "<<ms<<std::endl;
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 1;
}
