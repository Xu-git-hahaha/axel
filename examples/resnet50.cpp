// ResNet-50 v1.5. Images and activations use NHWC, filters use OHWI.
// The only dataset-specific layer is the ten-class linear classifier.
#include <axel/tape.hpp>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>

using namespace axel;
namespace {
struct ResNet50 {
    Tape& tape;
    Device& device;
    std::istream* initial;
    std::mt19937 rng{42};
    size_t count=0;
    const float* values(std::vector<float>& a) {
        count+=a.size();
        if(initial && !initial->read(reinterpret_cast<char*>(a.data()),a.size()*sizeof(float)))
            throw std::runtime_error("Missing initial values");
        return a.data();
    }
    Parameter& affine(int n,float value) {
        std::vector<float> a(n,value);
        return tape.scale(n,values(a));
    }
    Tensor& conv_bn(Tensor& x,int hw,int out,int k,int stride,bool active,Tensor* residual=nullptr) {
        const int inner=k*k*x.cols;
        std::vector<float> a(out*inner);
        if(!initial) {
            std::normal_distribution<float> normal(0.f,std::sqrt(2.f/(k*k*out)));
            for(auto& v:a)v=normal(rng);
        }
        auto& filter=tape.parameter(out,inner,values(a));
        auto& conv=tape.conv2d(x,filter,hw,hw,k,stride,k/2);
        auto& gain=affine(out,1.f);
        auto& bias=affine(out,0.f);
        auto mean=device.array<float>(out),var=device.array<float>(out);
        device.zero(mean,out*4);
        std::vector<float> ones(out,1.f);
        device.transfer(var,ones.data(),out*4);
        return tape.batch_norm(conv,gain,bias,1.e-5f,mean,var,.1f,{residual,active});
    }
    Tensor& forward(Tensor& input) {
        auto& stem=conv_bn(input,32,64,7,2,true);
        auto x=&tape.max_pool2d(stem,16,16,3,2,1);
        int hw=8,width=64;
        for(int blocks:{3,4,6,3}){
            for(int j=0;j<blocks;j++){
                int stride=(j==0 && width!=64)?2:1;
                auto& a=conv_bn(*x,hw,width,1,1,true);
                auto& b=conv_bn(a,hw,width,3,stride,true);
                bool project=stride!=1 || x->cols!=4*width;
                auto& y=conv_bn(b,hw/stride,4*width,1,1,!project,project?nullptr:x);
                x=project?&conv_bn(*x,hw,4*width,1,stride,true,&y):&y;
                hw/=stride;
            }
            width*=2;
        }
        auto& features=tape.global_average(*x,hw*hw);
        std::vector<float> w(10*features.cols),b(10);
        if(!initial){
            float limit=1.f/std::sqrt(float(features.cols));
            std::uniform_real_distribution<float> sample(-limit,limit);
            for(auto& v:w)v=sample(rng);
            for(auto& v:b)v=sample(rng);
        }
        auto& fc=tape.parameter(10,features.cols,values(w));
        auto& bias=tape.scale(10,values(b));
        if(count!=23528522)throw std::logic_error("ResNet-50 parameter count changed");
        return tape.bias(tape.linear(features,fc),bias);
    }
};
struct Images {
    std::vector<BF16> pixels;
    std::vector<int32_t> labels;
    size_t count=0;
    Images(const char* path,size_t max_needed) {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f)throw std::runtime_error("Cannot open CIFAR-10 binary batch");
        auto bytes=f.tellg();
        if(bytes<=0 || bytes%3073!=0)
            throw std::runtime_error("Invalid CIFAR-10 binary file size");
        size_t available=size_t(bytes/3073);
        count=std::min(available,max_needed);
        f.seekg(0,std::ios::beg);
        pixels.resize(count*3072);
        labels.resize(count);
        const float mean[]={.4914f,.4822f,.4465f},sd[]={.2470f,.2435f,.2616f};
        BF16 lut[3][256];
        for(int j=0;j<3;++j)for(int p=0;p<256;p++)
            lut[j][p]=round_bf((p/255.f-mean[j])/sd[j]);
        std::array<unsigned char,3073> row{};
        for(size_t i=0;i<count;i++){
            if(!f.read(reinterpret_cast<char*>(row.data()),row.size()) || row[0]>=10)
                throw std::runtime_error("Truncated image or invalid CIFAR-10 label");
            labels[i]=row[0];
            for(int p=0;p<1024;p++)for(int j=0;j<3;j++)
                pixels[i*3072+3*p+j]=lut[j][row[1+j*1024+p]];
        }
    }
};
}
int main(int argc,char** argv) try {
    if(argc<3 || argc>6)throw std::invalid_argument(
        "usage: build/resnet50 adamw|sgd data_batch_1.bin [steps [batch [initial.f32]]]");
    std::string method=argv[1];
    int steps=argc>=4?std::stoi(argv[3]):32,batch=argc>=5?std::stoi(argv[4]):128;
    if((method!="adamw" && method!="sgd") || steps<1 || batch<1 || batch>1024)
        throw std::invalid_argument("Expected steps >= 1 and 1..1024 images per batch");
    Images data(argv[2],size_t(steps)*size_t(batch));
    std::ifstream file;
    if(argc==6) {
        file.open(argv[5],std::ios::binary);
        if(!file)throw std::runtime_error("Cannot open FP32 initialization stream");
    }
    Device device;
    device.load_file("core","build/core.bin");
    device.load_file("vision","build/vision.bin");
    Options options;
    options.algorithm=method=="sgd"?Algorithm::SGD:Algorithm::AdamW;
    options.lr=method=="sgd"?.01:.001;
    options.warmup=0;options.decay=.0005;options.momentum=.9f;
    options.fp32_state=true;
    Tape tape(device,options);
    auto& x=tape.input(batch*1024,3);
    ResNet50 model{tape,device,argc==6?&file:nullptr};
    auto& y=model.forward(x);
    if(argc==6 && file.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("Additional initial values");
    auto label=device.array<int32_t>(batch);
    tape.cross_entropy(y,label);
    int warmup=std::min(5,steps-1);
    std::cout<<"resnet50 "<<method<<" params "<<model.count<<" batch "<<batch
             <<" steps "<<steps<<" warmup "<<warmup<<" commands "<<tape.commands()<<std::endl;
    std::vector<BF16> wrap_pixels;
    std::vector<int32_t> wrap_labels;
    double sum=0;
    for(int i=0;i<steps;i++){
        size_t offset=(size_t(i)*size_t(batch))%data.count;
        const BF16* px_ptr=nullptr;
        const int32_t* lb_ptr=nullptr;
        if(offset+size_t(batch)<=data.count) {
            px_ptr=data.pixels.data()+3072*offset;
            lb_ptr=data.labels.data()+offset;
        } else {
            wrap_pixels.resize(size_t(batch)*3072);
            wrap_labels.resize(size_t(batch));
            for(int b=0;b<batch;++b) {
                size_t idx=(offset+size_t(b))%data.count;
                std::copy_n(data.pixels.data()+3072*idx,3072,wrap_pixels.data()+3072*size_t(b));
                wrap_labels[b]=data.labels[idx];
            }
            px_ptr=wrap_pixels.data();
            lb_ptr=wrap_labels.data();
        }
        auto start=std::chrono::steady_clock::now();
        tape.feed(x,px_ptr);
        device.transfer(label,lb_ptr,size_t(batch)*4);
        auto v=tape.step();
        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(i>=warmup)sum+=ms;
        std::cout<<std::setprecision(10)<<v.step<<" "<<v.loss<<" "<<v.grad_norm<<" "<<v.lr<<" "<<ms<<std::endl;
    }
    std::cout<<"images_per_second "<<(steps-warmup)*batch*1000./sum<<std::endl;
} catch(const std::exception& e){
    std::cerr<<e.what()<<"\n";return 1;
}
