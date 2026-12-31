#include <axel/tape.hpp>
#include <axel/detail/gram.hpp>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

std::vector<uint8_t> generate_forge(int*);
using namespace axel;
static void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}

static std::vector<float> run(Algorithm algorithm,bool shared) {
    Device d;
    d.load_file("core","build/core.bin");
    Tape tape(d,Options{algorithm,1.e-3,.1,2});
    constexpr int m=32,k=64;
    std::mt19937 rng(731);
    std::normal_distribution<float> sample;
    std::vector<float> weights(k*k);
    for(auto& w:weights)w=sample(rng)/std::sqrt(float(k));
    auto& w=tape.parameter(k,k,weights.data());
    auto& x=tape.input(m,k,true);
    auto& out=tape.linear(x,w);
    auto& result=shared?tape.add(out,tape.linear(x,w)):out;
    auto y=d.array<float>(m*k);
    d.zero(y,m*k*4);
    tape.mse(result,y);
    auto host=d.host<BF16>(m*k);
    std::vector<float> master(k*k);
    for(int i=0;i<6;++i) {
        for(int j=0;j<m*k;++j)host[j]=round_bf(sample(rng));
        tape.feed(x,host);
        auto stats=tape.step();
        require(stats.step==i+1 && stats.lr==(i?1.e-3f:5.e-4f),"schedule mismatch");
        require(std::isfinite(stats.loss) && stats.loss>0.f,"invalid loss");
        require(std::isfinite(stats.grad_norm) && stats.grad_norm>0.f,"invalid norm");
        if(!i){
            std::vector<BF16> actual(m*k);
            d.transfer(actual.data(),result.data,m*k*2);
            // A small independent check of the forward result and shared branch.
            for(int r=0;r<m;r++)for(int c=0;c<k;c++){
                double s=0;
                for(int j=0;j<k;j++)s+=widen(host[r*k+j])*widen(round_bf(weights[c*k+j]));
                float expected=widen(round_bf(float(s)))*(shared?2.f:1.f);
                require(std::abs(widen(actual[r*k+c])-expected)<.033f,"bad linear output");
            }
        }
    }
    const auto& p=tape.parameters().front();
    require(tape.parameters().size()==1,"parameter identity lost");
    require(p.muon()==(algorithm==Algorithm::Muon),"wrong optimizer route");
    d.transfer(master.data(),p.master,k*k*4);
    require(master!=weights,"weights unchanged");
    for(auto v:master)require(std::isfinite(v),"nonfinite update");
    std::vector<BF16> mirror(k*k);
    d.transfer(mirror.data(),p.weight,k*k*2);
    for(int i=0;i<k*k;++i)require(round_bf(master[i])==mirror[i],"BF16 mirror mismatch");
    return master;
}
static void compact_adam(int rows) {
    Device d;
    d.load_file("core","build/core.bin");
    Options options;
    options.compact=true;
    Optimizer plain(d,{}),packed(d,options);
    Graph g(d);
    const int n=128*rows;
    std::vector<float> init(n),a(n),b(n);
    std::vector<BF16> grad(n),ma(n),mb(n),va(n),vb(n);
    std::mt19937 gen(192);
    std::normal_distribution<float> sample(0.f,.03f);
    for(float& v:init)v=sample(gen);
    // Include both tie directions, zeros, repeated bits and an uneven grid.
    uint32_t cases[]={0x3f808000,0x3f818000,0x80000000,0x00000000,0xbf818000};
    std::memcpy(init.data(),cases,sizeof(cases));
    auto& p=plain.add(Kind::Matrix,rows,128,init.data());
    auto& q=packed.add(Kind::Matrix,rows,128,init.data());
    require(q.tags && q.low && !q.master,"compact state not active");
    plain.record(g);
    packed.record(g);
    for(int t=0;t<=16;++t) {
        if(t) {
            for(int i=0;i<n;i++) {
                float x=sample(gen);
                if(q.radix()) {
                    // Mix uniform exponents, outliers, zero gradients and
                    // cancellation in the same dispatch. Change regimes
                    // during replay to exercise transitions between layouts.
                    int block=i/512;
                    if(block==0 || (t>8 && block%4==1))x=.03125f;
                    if(block%4==2 && i%512==0)x=t<7?0.f:.0625f;
                    if(block%4==3 && i%512==1)x*=1.e-8f;
                } else {
                    if(i%256<128 && t<7)x=.03125f;
                    if(i%256==128 || (t>=7 && i%256==0))x*=1.e-8f;
                }
                grad[i]=round_bf(x);
            }
            d.transfer(p.grad,grad.data(),n*2);
            d.transfer(q.grad,grad.data(),n*2);
            plain.prepare(t);
            packed.prepare(t);
            g.run();
        }
        p.read_matrix(d,0,n,a.data(),ma.data(),va.data());
        for(size_t start=0;start<size_t(n);start+=1001) {
            size_t len=std::min<size_t>(1001,n-start);
            q.read_matrix(d,start,len,b.data()+start,mb.data()+start,vb.data()+start);
        }
        require(!std::memcmp(a.data(),b.data(),n*4) && ma==mb && va==vb,"AdamW layout mismatch");
    }
}
// Use dimensions outside the example model and compare the graph with
// separate linear layers, including each BF16 adjoint after the update.
static std::vector<BF16> mlp(bool fuse) {
    Device d;
    d.load_file("core","build/core.bin");
    Tape tape(d);
    constexpr int m=256,k=512,n=512,o=1024;
    std::mt19937 rng(409);
    std::normal_distribution<float> sample(0.f,.03f);
    auto parameter=[&](int r,int c)->Tensor& {
        std::vector<float> w(r*c);
        for(float& v:w)v=sample(rng);
        return tape.parameter(r,c,w.data());
    };
    auto& x=tape.input(m,k,true);
    auto& gate=parameter(n,k);
    auto& up=parameter(n,k);
    auto& down=parameter(o,n);
    auto reference=[&]() -> Tensor& {
        auto& a=tape.linear(x,gate);
        auto& b=tape.linear(x,up);
        return tape.linear(tape.swiglu(a,b),down);
    };
    auto& result=fuse?tape.mlp(x,gate,up,down):reference();
    auto target=d.array<float>(m*o);
    d.zero(target,m*o*4);
    tape.mse(result,target);
    auto data=d.host<BF16>(m*k);
    for(int i=0;i<m*k;++i)data[i]=round_bf(sample(rng)*20.f);
    tape.feed(x,data);
    auto stats=tape.step();
    require(stats.grad_norm>0.f && std::isfinite(stats.loss),"invalid MLP step");
    std::vector<BF16> output;
    auto append=[&](const BF16* p,int n) {
        auto pos=output.size();
        output.resize(pos+n);
        d.transfer(output.data()+pos,p,2*n);
    };
    append(result.data,result.size());
    for(Tensor* t:{&x,&gate,&up,&down})append(t->grad,t->size());
    return output;
}
// Compare the fused final product to a separate BF16 matmul and FP32 update.
static void matrix_step() {
    Device d;
    d.load_file("core","build/core.bin");
    std::mt19937 rng(41);
    std::normal_distribution<float> sample(0.f,.03f);
    auto input=[&](int size) {
        std::vector<BF16> v(size);
        for(auto& value:v)value=round_bf(sample(rng));
        auto p=d.array<BF16>(size);
        d.transfer(p,v.data(),2ull*size);
        return p;
    };
    auto h=d.array<float>(4);
    auto coeff=Options{}.schedule(3);
    d.transfer(h,coeff.data(),sizeof(coeff));
    for(auto [r,c]:{std::pair{1088,1024},std::pair{1024,1088},std::pair{1024,1024}}) {
        int k=std::min(r,c),n=r*c;
        auto cfg=detail::matrix_step_config(r,c);
        int wm=cfg[5],wn=cfg[6];
        auto a=input(r*k),b=input(k*c),u=d.array<BF16>(n);
        auto w=d.array<BF16>(n),ref=d.array<BF16>(n);
        auto p=d.array<float>(n),q=d.array<float>(n);
        std::vector<float> left(n),right(n);
        for(float& t:left)t=sample(rng);
        d.transfer(p,left.data(),4ull*n);
        d.transfer(q,left.data(),4ull*n);
        float scale=float(.2*std::sqrt(double(std::max(r,c))));
        uint32_t bits;
        std::memcpy(&bits,&scale,4);
        uint64_t row[]={uintptr_t(w),uintptr_t(p),0,bits};
        auto table=d.array<uint64_t>(4);
        d.transfer(table,row,sizeof(row));
        std::string name="update_"+std::to_string(r)+"_"+std::to_string(c);
        d.load(name,generate_forge(cfg.data()));
        Graph g(d);
        Ops ops(g);
        g.emit(d.kernel(name,"arc_matrix_step",16*wm*wn),
               {uint32_t(c/(32*wn)),uint32_t(r/(32*wm)),1},a,b,table,h);
        ops.mm(Op::NN,r,k,c,a,b,u);
        ops.dispatch("apply_muon",256,{divup(n,256)},q,ref,u,h,scale,n);
        g.run();
        d.transfer(left.data(),p,4ull*n);
        d.transfer(right.data(),q,4ull*n);
        require(!std::memcmp(left.data(),right.data(),4ull*n),"Fused FP32 master mismatch");
        d.transfer(left.data(),w,2ull*n);
        d.transfer(right.data(),ref,2ull*n);
        require(!std::memcmp(left.data(),right.data(),2ull*n),"Fused BF16 weight mismatch");
    }
}

// Compare the mirrored XMX product and polynomial with two independent
// products. Cover opposite orientations and a batch with a non-square tile.
static void gram_products() {
    Device dev;
    dev.load_file("core","build/core.bin");
    std::mt19937 rng(209);
    std::normal_distribution<float> sample(0.f,.02f);
    for(auto [d,k]:{std::pair{192,512},std::pair{256,768},std::pair{640,1024},std::pair{1280,1536}}) {
        constexpr int batch=3;
        std::vector<BF16> data(d*k*batch);
        for(auto& v:data)v=round_bf(sample(rng));
        auto x=dev.array<BF16>(data.size());
        dev.transfer(x,data.data(),2*data.size());
        int n=d*d*batch;
        auto gram=dev.array<BF16>(n),actual=dev.array<BF16>(n);
        auto ref=dev.array<BF16>(n),square=dev.array<BF16>(n);
        for(bool transposed:{false,true}) {
            Graph g(dev);
            Ops ops(g);
            ops.gram(x,gram,actual,transposed?k:d,transposed?d:k,batch);
            ops.mm(transposed?Op::TN:Op::NT,d,k,d,x,x,ref,batch);
            ops.mm(Op::NN,d,d,d,ref,ref,square,batch);
            ops.dispatch("polynomial",256,{divup(d*d,256),batch},ref,square,d);
            g.run();
            std::vector<BF16> a(n),b(n);
            dev.transfer(a.data(),actual,n*2);
            dev.transfer(b.data(),ref,n*2);
            require(a==b,"Muon Gram polynomial mismatch");
        }
    }
}
// Compare both register layouts at the crossover and with a partial strip.
// Any change to the reduction order or BF16 conversion is observable here.
static void vocabulary_rows() {
    Device dev;
    dev.load_file("vocab","build/vocab.bin");
    std::mt19937 rng(912);
    constexpr int rows=4;
    for(int cols:{27*8192,27*8192+8,30*8192+2560}) {
        const size_t n=size_t(rows)*cols;
        auto x=dev.array<BF16>(n),a=dev.array<BF16>(n),b=dev.array<BF16>(n);
        auto labels=dev.array<int32_t>(rows);
        auto ma=dev.array<float>(rows),mb=dev.array<float>(rows);
        std::vector<BF16> input(n),first(n),second(n);
        for(auto& v:input)v=round_bf((int(rng()%8192)-4096)/1024.f);
        std::array<int32_t,rows> targets{0,20*8192,24*8192,cols-1};
        std::array<float,rows> l{},r{};
        dev.transfer(x,input.data(),2*n);
        dev.transfer(labels,targets.data(),sizeof(targets));
        Graph g(dev);
        g.emit(dev.kernel("vocab","arc_row_small",1024),{rows},x,ma,cols,labels,-.25f,0u,a);
        g.emit(dev.kernel("vocab","arc_row_wide",1024),{rows},x,mb,cols,labels,-.25f,0u,b);
        g.run();
        dev.transfer(first.data(),a,2*n);
        dev.transfer(second.data(),b,2*n);
        dev.transfer(l.data(),ma,sizeof(l));
        dev.transfer(r.data(),mb,sizeof(r));
        require(first==second && l==r && l[0]>0.f,"Vocabulary row layout mismatch");
    }
}
// A view keeps both weights and inputs identical while forcing the
// two separate adjoints as an independent reference.
static std::vector<BF16> narrow_gradients(int rows,int cols,int h,bool pair) {
    Device dev;
    dev.load_file("core","build/core.bin");
    Tape t(dev,Options{});
    std::mt19937 rng(201);
    auto draw=[&](){return (int(rng()%8192)-4096)/65536.f;};
    std::vector<float> ws(h*cols),ys(rows*h);
    std::vector<BF16> inputs(rows*cols);
    for(auto& v:inputs)v=round_bf(draw());
    for(auto& v:ys)v=draw();
    for(auto& v:ws)v=draw();
    auto& u=t.parameter(h,cols,ws.data());
    for(auto& v:ws)v=draw();
    auto& v=t.parameter(h,cols,ws.data());
    auto& x=t.input(rows,cols,true);
    auto& other=pair?x:t.view(x,cols);
    auto& a=t.linear(x,u);
    auto& b=t.linear(other,v);
    auto targets=dev.array<float>(ys.size());
    dev.transfer(targets,ys.data(),4*ys.size());
    t.mse(t.add(a,t.silu(b)),targets);
    t.feed(x,inputs.data());
    t.step();
    std::vector<BF16> result;
    for(auto y:{&x,&u,&v}) {
        size_t at=result.size();
        result.resize(at+y->size());
        dev.transfer(result.data()+at,y->grad,2ull*y->size());
    }
    return result;
}
// Compare delayed products with direct TNs using the same saved operands.
// A second use of the shared parameter must wait for the first contribution.
static void grouped_gradients(int rows,int out,int hidden) {
    Device d;
    d.load_file("core","build/core.bin");
    Tape t(d);
    std::mt19937 rng(1749);
    auto draw=[&](){return float(int(rng()%513)-256)/4096.f;};
    auto weight=[&](int m,int n)->Tensor& {
        std::vector<float> init(m*n);
        for(auto& v:init)v=draw();
        return t.parameter(m,n,init.data());
    };
    auto input=[&](int n)->Tensor& {
        auto& x=t.input(rows,n,true);
        std::vector<BF16> values(x.size());
        for(auto& v:values)v=round_bf(draw());
        t.feed(x,values.data());
        return x;
    };
    auto& shared=weight(out,256);
    auto& up=weight(hidden,96);
    auto& down=weight(out,hidden);
    auto& a=input(256);
    auto& b=input(96);
    auto& c=input(256);
    auto& left=t.linear(a,shared);
    auto& mid=t.linear(b,up);
    auto& branch=t.linear(mid,down);
    auto& right=t.linear(c,shared);
    auto& y=t.add(t.add(t.silu(left),branch),right);
    auto target=d.array<float>(y.size());
    d.zero(target,y.size()*4);
    t.mse(y,target);
    Graph reference(d);
    auto direct=[&](Tensor& x,Tensor& y) {
        auto dst=d.array<BF16>(y.cols*x.cols);
        xmx(d,Op::TN,y.cols,rows,x.cols).append(reference,y.grad,x.data,dst);
        return dst;
    };
    auto first=direct(c,right),second=direct(a,left);
    auto u=direct(b,mid),v=direct(mid,branch);
    Ops(reference).dispatch("combine8",128,{divup(shared.size(),1024)},first,second,shared.size());
    auto verify=[&](Tensor& w,BF16* expected) {
        std::vector<BF16> x(w.size()),ref(w.size());
        d.transfer(x.data(),w.grad,w.size()*2);
        d.transfer(ref.data(),expected,w.size()*2);
        require(x==ref,"Grouped parameter gradient mismatch");
    };
    for(int i=0;i<2;i++) {
        t.step();
        reference.run();
        verify(shared,first);
        verify(up,u);
        verify(down,v);
    }
}
int main() try {
    grouped_gradients(1056,96,64);
    grouped_gradients(2048,64,128);
    for(int n:{8,9,12,16}) {
        int r=n==12?1024:768,c=n==12?1536:192;
        require(narrow_gradients(r,c,n,true)==narrow_gradients(r,c,n,false),"Projection pair mismatch");
    }
    vocabulary_rows();
    compact_adam(31);
    compact_adam(64);
    compact_adam(132);
    matrix_step();
    gram_products();
    require(mlp(true)==mlp(false),"MLP fusion mismatch");
    for(bool shared:{true,false}) {
        auto a=run(Algorithm::AdamW,shared);
        auto m=run(Algorithm::Muon,shared);
        require(a!=m,"optimizer paths coincided");
        require(a==run(Algorithm::AdamW,shared) && m==run(Algorithm::Muon,shared),"replay mismatch");
    }
    std::puts("Training tests passed");
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
