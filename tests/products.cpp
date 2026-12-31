#include <axel/runtime.hpp>
#include <cstdio>
#include <random>
#include <cstring>
using namespace axel;

static uint16_t as_bf(int x){
    float v=float(x);
    uint32_t i;
    std::memcpy(&i,&v,sizeof(i));
    return (i+0x7fff+((i>>16)&1))>>16;
}
static void test(Device& d,Op op,int m,int k,int n,int batches=1) {
    auto call=xmx(d,op,m,k,n,batches);
    const bool ta=op==Op::TN, tb=op==Op::NT;
    std::vector<uint16_t> a(m*k*batches),b(n*k*batches),c(m*n*batches);
    std::mt19937 rng(4307);
    std::vector<int8_t> ai(a.size()),bi(b.size());
    for(size_t i=0;i<a.size();++i)a[i]=as_bf(ai[i]=int(rng()%5)-2);
    for(size_t i=0;i<b.size();++i)b[i]=as_bf(bi[i]=int(rng()%5)-2);
    auto x=d.array<uint16_t>(a.size()),y=d.array<uint16_t>(b.size()),z=d.array<uint16_t>(c.size());
    d.transfer(x,a.data(),a.size()*2); d.transfer(y,b.data(),b.size()*2);
    Graph g(d);
    call.append(g,x,y,z);
    g.run();
    d.transfer(c.data(),z,c.size()*2);
    int samples=std::min(32768,int(c.size()));
    for(int j=0;j<samples;++j){
        int idx=(j<2?j*(int(c.size())-1):int(rng()%c.size()));
        int batch=idx/(m*n),r=(idx/n)%m,col=idx%n,sum=0;
        for(int p=0;p<k;++p)
            sum+=ai[batch*m*k+(ta?p*m+r:r*k+p)]*bi[batch*k*n+(tb?col*k+p:p*n+col)];
        if(as_bf(sum)!=c[idx]){
            std::fprintf(stderr,"op=%d, i=%d got=%04x expected=%04x\n",int(op),idx,c[idx],as_bf(sum));
            throw std::runtime_error("BF16 product mismatch");
        }
    }
    std::printf("%s %d x [%d,%d,%d] exact %d samples\n",
        ta?"TN":tb?"NT":"NN",batches,m,k,n,samples);
}
int main() try {
    Device d;
    std::puts(d.name());
    test(d,Op::NT,1024,1536,4608);
    test(d,Op::NN,1024,4608,1536);
    test(d,Op::TN,4608,1024,1536);
    test(d,Op::NN,256,512,256,3);
    test(d,Op::NT,256,512,256,3);
    test(d,Op::TN,256,384,512);
    test(d,Op::NN,32,32,64);
    test(d,Op::NT,32,64,32);
    test(d,Op::TN,64,32,32);
    test(d,Op::TN,32,1056,96);
    test(d,Op::TN,64,128,128);
    test(d,Op::TN,128,256,384);
    test(d,Op::NN,32,512,96);
    test(d,Op::NT,128,1152,512);
    test(d,Op::NT,256,1024,384);
    test(d,Op::NN,384,1024,288);
    test(d,Op::NT,480,544,416);
    test(d,Op::TN,96,2048,160);
    test(d,Op::TN,192,1280,224);
    test(d,Op::NT,128,256,128);
    test(d,Op::NN,192,192,1536);
    test(d,Op::TN,192,1536,192);
} catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
