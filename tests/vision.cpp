#include <axel/tape.hpp>
#include <cstdio>
#include <random>
using namespace axel;
namespace {
void near(float x,float ref,float tol=1.e-5f) {
    if(!(std::abs(x-ref)<=tol))
        throw std::runtime_error("Vision test mismatch "+std::to_string(x)+" / "+std::to_string(ref));
}
template<typename T> T read(Device& d,const T* p) {
    T x;
    d.transfer(&x,p,sizeof(x));
    return x;
}
void spatial(Device& d) {
    Tape t(d);
    auto& x=t.input(16,1,true);
    BF16 image[16];
    for(int i=0;i<16;i++)image[i]=round_bf(i+1.f);
    t.feed(x,image);
    float kernel[9]={0,0,0,0,1,0,0,0,0};
    auto& w=t.parameter(1,9,kernel);
    auto& conv=t.conv2d(x,w,4,4,3,1,1);
    auto& max=t.max_pool2d(conv,4,4,3,2,1);
    auto& y=t.global_average(max,4);
    auto label=d.array<float>(1);
    float target=10.f;
    d.transfer(label,&target,4);
    t.mse(y,label);
    near(t.step().loss,1.f);
    near(widen(read(d,y.data)),11.f);
    near(widen(read(d,w.grad+4)),22.f);
    for(int i=0;i<16;i++)
        near(widen(read(d,x.grad+i)),(i%2 && (i/4)%2)?.5f:0.f);
}
void norm(Device& d) {
    Tape t(d);
    constexpr int n=258,c=3;
    auto& x=t.input(n,c,true);
    std::vector<BF16> a(n*c);
    for(int i=0;i<n*c;i++)a[i]=round_bf((i/c%2?1.f:-1.f)+i%c);
    t.feed(x,a.data());
    float ones[c]={1,1,1},zeros[c]={};
    auto& g=t.scale(c,ones);
    auto& b=t.scale(c,zeros);
    auto& bias=t.scale(c,zeros);
    auto rm=d.array<float>(c),rv=d.array<float>(c);
    d.zero(rm,4*c);d.transfer(rv,ones,4*c);
    auto& y=t.bias(t.relu(t.batch_norm(x,g,b,1.e-5f,rm,rv)),bias);
    auto target=d.array<float>(n*c);
    d.zero(target,4*n*c);
    t.mse(y,target);
    near(t.step().loss,.5f);
    float scale=widen(round_bf(2.f/(n*c)))*float(n/2);
    for(int j=0;j<c;j++){
        near(read(d,rm+j),.1f*j);
        near(read(d,rv+j),.9f+.1f*n/(n-1));
        for(auto p:{g.grad,b.grad,bias.grad})near(read(d,static_cast<float*>(p)+j),scale);
        near(widen(read(d,x.grad+j)),0.f,1.e-6f);
    }
}
// Use independent tensor storage so the two backward paths both have
// to produce the same branch gradients, including a pre-existing term.
void normalization_post(Device& d,int rows,int c,bool residual,bool relu) {
    Tape t(d);
    int n=rows*c;
    std::mt19937 rng(71);
    auto pair=[&] {
        std::vector<BF16> data(n);
        for(auto& x:data)x=round_bf(float(int(rng()%73)-36)/16.f);
        auto& a=t.input(rows,c,true);
        auto& b=t.input(rows,c,true);
        t.feed(a,data.data());t.feed(b,data.data());
        return std::pair<Tensor*,Tensor*>{&a,&b};
    };
    auto [x,u]=pair();
    auto [skip,side]=pair();
    std::vector<float> gain(c,.75f),bias(c,.0625f);
    auto& g=t.scale(c,gain.data());
    auto& b=t.scale(c,bias.data());
    auto& gr=t.scale(c,gain.data());
    auto& br=t.scale(c,bias.data());
    auto& fused=t.batch_norm(*x,g,b,1.e-5f,nullptr,nullptr,.1f,{residual?skip:nullptr,relu});
    auto separate=&t.batch_norm(*u,gr,br);
    if(residual)separate=&t.add(*separate,*side);
    if(relu)separate=&t.relu(*separate);
    auto y=&t.add(fused,*separate);
    if(residual)y=&t.add(*y,t.add(*skip,*side));
    auto label=d.array<float>(n);
    d.zero(label,4*n);
    t.mse(*y,label);
    auto equal=[&](const void* a,const void* b,int bytes) {
        std::vector<unsigned char> left(bytes),right(bytes);
        d.transfer(left.data(),a,bytes);d.transfer(right.data(),b,bytes);
        if(left!=right)throw std::runtime_error("BatchNorm post-operation mismatch");
    };
    for(int i=0;i<2;i++){
        t.step();
        equal(fused.data,separate->data,n*2);
        equal(x->grad,u->grad,n*2);
        equal(g.grad,gr.grad,c*4);
        equal(b.grad,br.grad,c*4);
        if(residual)equal(skip->grad,side->grad,n*2);
    }
}
// Compare vectorized image transforms to the scalar fallback, including
// a padded final row, rectangular layouts and overlapping pool windows.
void image_tiles(Device& d,int h,int w,int c,int k,int stride,const char* fast) {
    int pad=k/2,oh=(h+2*pad-k)/stride+1,ow=(w+2*pad-k)/stride+1;
    int rows=3*oh*ow,n=3*h*w*c,pitch=(k*k*c+31)/32*32,count=rows*pitch;
    std::mt19937 rng(45);
    auto input=[&](int n){
        std::vector<BF16> host(n);
        for(auto& z:host)z=round_bf(float(int(rng()%1000)-500)/257.f);
        auto x=d.array<BF16>(n);
        d.transfer(x,host.data(),n*2);
        return x;
    };
    auto x=input(n),dy=input(count);
    auto a=d.array<BF16>(std::max(n,count)),b=d.array<BF16>(std::max(n,count));
    auto equal=[&](Graph& g,int size){
        g.run();
        std::vector<BF16> left(size),right(size);
        d.transfer(left.data(),a,size*2);d.transfer(right.data(),b,size*2);
        if(left!=right)throw std::runtime_error("Image transform mismatch");
    };
    auto kernel=[&](const char* name){return d.kernel("vision",name,128);};
    Graph gather(d);
    gather.emit(kernel("patches"),{divup(count,128)},x,a,count,h,w,oh,ow,c,k,stride,pad,pitch);
    bool spread=std::string(fast)=="spread3";
    if(spread)gather.emit(kernel(fast),{divup(n,1024)},x,b,n,h,w,c);
    else gather.emit(kernel(fast),{c%8?divup(rows,4):divup(count,1024)},x,b,count,h,w,oh,ow,c,k,stride,pad,pitch);
    equal(gather,count);
    if(c%8)return;
    Graph collect(d);
    collect.emit(kernel("collect_patches"),{divup(n,128)},dy,a,n,h,w,oh,ow,c,k,stride,pad,pitch);
    if(spread)collect.emit(kernel("gather3"),{divup(n,1024)},dy,b,n,h,w,c);
    else collect.emit(kernel("collect_patches8"),{divup(n,1024)},dy,b,n,h,w,oh,ow,c,k,stride,pad,pitch);
    equal(collect,n);
    auto dst=d.array<BF16>(rows*c);
    auto idx=d.array<uint32_t>(rows*c);
    Graph pool(d);
    pool.emit(kernel("pool_max"),{divup(rows*c,128)},x,dst,idx,rows*c,h,w,oh,ow,c,k,stride,pad);
    pool.emit(kernel("pool_collect"),{divup(n,128)},dy,idx,a,n,h,w,oh,ow,c,k,stride,pad);
    pool.emit(kernel("pool_collect8"),{divup(n,1024)},dy,idx,b,n,h,w,oh,ow,c,k,stride,pad);
    equal(pool,n);
}
void update(Device& d,Algorithm which) {
    Options opts{which,.01,.02,0};
    opts.fp32_state=true;
    Optimizer opt(d,opts);
    Graph graph(d);
    std::vector<float> weight(2050,.5f);
    auto& w=opt.add(Kind::Linear,1,2050,weight.data());
    auto& b=opt.add(Kind::Vector,1,1,weight.data());
    opt.record(graph);
    std::vector<BF16> grad(2050);
    float expected=.5f,m=0.f,v=0.f;
    for(int i=1;i<=2;i++){
        float g=i==1?.25f:-.125f;
        grad.back()=round_bf(g);
        d.transfer(w.grad,grad.data(),grad.size()*2);
        d.transfer(b.grad,&g,4);
        opt.prepare(i);
        graph.run();
        near(read(d,opt.norm),std::sqrt(2*g*g));
        if(which==Algorithm::SGD){
            m=.9f*m+g+.02f*expected;
            expected-=.01f*m;
        }else{
            m=.9f*m+.1f*g;
            v=.95f*v+.05f*g*g;
            auto h=opts.schedule(i);
            expected=expected*h[0]-h[1]*m/(std::sqrt(v)*h[2]+1.e-8f);
        }
        near(read(d,w.master+2049),expected);
        near(read(d,b.master),expected);
        near(widen(read(d,w.weight+2049)),widen(round_bf(expected)));
    }
}
}
int main() try {
    Device d;
    d.load_file("core","build/core.bin");
    d.load_file("vision","build/vision.bin");
    update(d,Algorithm::SGD);
    update(d,Algorithm::AdamW);
    spatial(d);norm(d);
    normalization_post(d,128,32,true,true);
    normalization_post(d,512,64,false,true);
    normalization_post(d,1024,48,true,true);
    normalization_post(d,1024,64,true,true);
    normalization_post(d,768,32,false,true);
    normalization_post(d,513,19,true,false);
    image_tiles(d,9,13,3,5,2,"patch_rows");
    image_tiles(d,16,8,32,3,2,"aligned_patches");
    image_tiles(d,8,16,64,1,2,"aligned_patches");
    image_tiles(d,7,11,24,3,1,"patches8");
    image_tiles(d,1,1,32,3,1,"spread3");
    image_tiles(d,4,8,64,3,1,"spread3");
    std::puts("Vision tests passed");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());return 1;
}
