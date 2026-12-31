#include <axel/tape.hpp>
#include <climits>

std::vector<uint8_t> generate_forge(int*);
std::vector<uint8_t> generate_tn(int*);
std::vector<uint8_t> generate_residual(int,int);
std::vector<uint8_t> generate_fold(int,int,int,int,int);
namespace axel {
int reduction_planes(Op,int,int,int,int);
Tape::Tape(Device& device,Options options)
    :device(device),graph(device),ops(graph),options(options),
     optimizer(device,options),loss(device.array<float>(1)) {}
void Tape::check(const Tensor& x) const {
    if(x.tape!=this)throw std::invalid_argument("Operand from a different tape");
    if(ready)throw std::logic_error("Training graph already recorded");
}
Tensor& Tape::output(int rows,int cols,bool trainable) {
    if(ready || rows<1 || cols<1 || rows>INT32_MAX/cols)
        throw std::invalid_argument("Invalid tensor shape or graph state");
    int n=rows*cols;
    return tensors.emplace_back(Tensor{rows,cols,device.array<BF16>(n),
        trainable?device.array<BF16>(n):nullptr,trainable,this});
}
Tensor& Tape::input(int rows,int cols,bool track_grad) {
    auto& x=output(rows,cols,track_grad);
    inputs.insert(&x);
    return x;
}
Tensor& Tape::parameter(int rows,int cols,const float* initial,Kind kind) {
    if(kind==Kind::Vector)throw std::invalid_argument("Expected a matrix");
    auto& p=optimizer.add(kind,rows,cols,initial);
    return tensors.emplace_back(Tensor{rows,cols,p.weight,static_cast<BF16*>(p.grad),true,this});
}
Parameter& Tape::scale(int cols,const float* initial) {
    return optimizer.add(Kind::Vector,1,cols,initial);
}
void Tape::check_scale(const Parameter& weight,int size) const {
    const auto& params=optimizer.parameters();
    if(!weight.vector() || weight.size()!=size ||
       std::none_of(params.begin(),params.end(),[&](const auto& p){return &p==&weight;}))
        throw std::invalid_argument("Invalid scale or parameter from a different tape");
}
Tensor& Tape::rms(Tensor& x,Parameter& weight,int group,float eps,float offset,int heads,int sequence) {
    check(x);
    int h=x.cols,g=group?group:h;
    if(heads<1 || sequence<1 || x.rows%heads || x.rows/heads%sequence)
        throw std::invalid_argument("Invalid head-major RMS reduction");
    check_scale(weight,h);
    if(g<1 || h%g || !(eps>0.f))throw std::invalid_argument("Invalid RMSNorm parameters");
    auto& y=output(x.rows,h,true);
    int rows=x.size()/g;
    float* inv=device.array<float>(rows);
    Grid grid{divup(rows,4)};
    if(graph.pending && injection.out==x.data && injection.width==g && h==4*g &&
       g%128==0 && g>128 && g<=2048 && offset==1.f && eps==1.e-6f) {
        auto name="inject_"+std::to_string(g);
        if(!device.loaded(name))device.load(name,generate_residual(g,4));
        graph.pending={};
        graph.emit(device.kernel(name,"arc_residual_rms",16),{uint32_t(rows)},
                   injection.residual,injection.values,injection.weights,x.data,weight.master,y.data,inv);
    } else ops.dispatch("rms_forward",128,grid,x.data,weight.master,y.data,inv,rows,h,g,eps,offset);
    vjp.emplace_back([this,&x,&y,&weight,inv,h,g,rows,grid,offset,heads,sequence]{
        if(!written.count(y.grad))return;
        uint32_t mode=x.requires_grad?(written.insert(x.grad).second?1:2):0;
        auto at=norm_inputs.find(y.grad);
        if(at!=norm_inputs.end() && at->second.dy) {
            const auto& p=at->second;
            auto dy=p.dy,down=p.weight;
            int k=p.width;
            if(mode==2) {
                std::string key="fold_"+std::to_string(k)+"_"+std::to_string(h)+"_"
                               +std::to_string(g)+"_"+std::to_string(x.rows)+"_"+std::to_string(p.streams);
                if(!device.loaded(key))device.load(key,generate_fold(k,h,g,x.rows,p.streams));
                float* part=graph.temporary<float>(4,size_t(32)*h);
                auto kernel=device.kernel(key,"arc_fold_pair",128);
                Grid tiles{32,uint32_t(h/g)};
                const void* skip=graph.take_skip(x.grad,2ull*x.size());
                if(p.streams) {
                    auto panel=graph.temporary<BF16>(39,size_t(k)*h);
                    ops.dispatch("paired_panel",128,{uint32_t(h/128),uint32_t(k/4)},down,panel,k,h);
                    graph.emit(kernel,tiles,dy,panel,x.data,weight.master,inv,p.delta,skip,x.grad,part,
                               p.low,p.up,p.branch,p.side);
                } else graph.emit(kernel,tiles,dy,down,x.data,weight.master,inv,y.grad,skip,x.grad,part);
                uint32_t add=!written.insert(weight.grad).second;
                ops.dispatch("rms_columns",128,{divup(h,128)},part,weight.grad,h,add,8u,1u);
                return;
            }
            gradient(y,Op::NN,k,dy,down);
        }
        float* a=mode?graph.temporary<float>(3,rows):inv;
        if(mode)ops.dispatch("rms_dot",128,grid,x.data,y.grad,weight.master,inv,a,rows,h,g,offset);
        uint32_t lanes=h<=32?32:h<=64?16:8;
        uint32_t blocks=divup(x.rows,lanes)>=256 && h<=1024?
            std::min(divup(x.rows,16*lanes),128u):1u;
        uint32_t stride=4*lanes*blocks;
        float* part=graph.temporary<float>(4,size_t(stride)*h);
        if(heads==1 && g%8==0 && h>=1024)
            ops.dispatch("rms_columns8",64,{divup(h,512),stride},x.data,y.grad,weight.master,inv,a,
                         mode?x.grad:y.grad,part,x.rows,h,g,offset,mode,stride);
        else ops.dispatch("rms_grad",128,{divup(h,128),stride},x.data,y.grad,weight.master,inv,a,
                     mode?x.grad:y.grad,part,x.rows,h,g,offset,mode,stride,heads,sequence);
        uint32_t add=!written.insert(weight.grad).second;
        void* buffer=blocks>1?graph.temporary<float>(5,size_t(blocks)*h):weight.grad;
        ops.dispatch("rms_columns",128,{divup(h,128),blocks},part,buffer,h,blocks>1?0u:add,lanes,blocks);
        if(blocks>1)ops.dispatch("rms_blocks",128,{divup(h,128)},buffer,weight.grad,h,add,lanes,blocks);
    });
    return y;
}
void Tape::accumulate(BF16* dst,BF16* term,int n) {
    if(dst==term)return;
    if(n%8==0)ops.dispatch("combine8",128,{divup(n,1024)},dst,term,n);
    else ops.dispatch("add_bf",256,{divup(n,256)},dst,term,dst,n);
}
void Tape::gradient(Tensor& x,Op op,int k,const BF16* a,const BF16* b) {
    if(!x.requires_grad)return;
    bool first=written.insert(x.grad).second;
    // If another branch already contributed, consume that BF16 adjoint
    // inside the product epilogue. Both BF16 roundings are retained.
    int m=x.rows,n=x.cols;
    if(!first && op==Op::NN && m%128==0 && n%128==0 && k%32==0 &&
       k>=160 && std::max({m,k,n})<32768 && m>=256 && n>=256 &&
       !((uintptr_t(a)|uintptr_t(b)|uintptr_t(x.grad))&63) &&
       reduction_planes(op,m,k,n,1)==1) {
        int width=k>=512 && n%192==0?48:32;
        int when=k>=512?2:1;
        int policy=(1<<20)|(1<<24)|(when<<22)|534;
        int cfg[15]={m,k,n,32,width,4,4,3,2,0,256,policy};
        std::string key="plus";
        for(int v:cfg)key+="_"+std::to_string(v);
        if(!device.loaded(key))device.load(key,generate_forge(cfg));
        graph.emit(device.kernel(key,"arc_plus",256),{uint32_t(n/(width*4)),uint32_t(m/128)},
                   a,b,x.grad,x.grad);
        return;
    }
    // Large output projections can store exact groups of eight squares
    // before the BF16 gradient leaves the register file.
    if(first && op==Op::TN && m>=65536 && m%128==0 && n%512==0 &&
       k>=384 && k%32==0 && k<=65536 && m<=(1<<20) && n<=65536 &&
       x.size()<(1<<30) && optimizer.targets.count(x.grad) &&
       reduction_planes(op,m,k,n,1)==1) {
        int cfg[15]={m,k,n,32,64,4,8,3,2,0,256,9762|32768};
        std::string key="partial";
        for(int v:cfg)key+="_"+std::to_string(v);
        if(!device.loaded(key))device.load(key,generate_tn(cfg));
        auto squares=graph.temporary<float>(37,x.size()/8);
        graph.emit(device.kernel(key,"arc_tnpart",512),{uint32_t(n/512),uint32_t(m/128)},
                   a,b,x.grad,squares);
        optimizer.stage_norm(graph,x.grad,x.size(),squares);
        return;
    }
    auto dst=first?x.grad:device.array<BF16>(x.size());
    ops.mm(op,x.rows,k,x.cols,a,b,dst);
    accumulate(x.grad,dst,x.size());
    if(op==Op::TN && x.size()<1<<25)optimizer.stage_norm(graph,x.grad,x.size());
}
Tensor& Tape::embedding(Tensor& table,const int32_t* ids,int tokens) {
    check(table);
    if(tokens<1 || !ids)throw std::invalid_argument("Missing token IDs");
    bool is_table=false;
    for(auto& p:optimizer.parameters())
        if(p.weight==table.data && p.kind==Kind::Matrix)is_table=true;
    if(!is_table)throw std::invalid_argument("Create the embedding parameter with Kind::Matrix");
    auto& x=output(tokens,table.cols,true);
    ranges.push_back({ids,tokens,table.rows});
    Grid grid{divup(table.cols,256),uint32_t(tokens)};
    ops.dispatch("gather_tokens",256,grid,table.data,ids,x.data,table.rows,table.cols);
    vjp.emplace_back([this,&table,&x,ids,grid,tokens] {
        if(!written.count(x.grad))return;
        if(written.insert(table.grad).second)graph.clear(table.grad,size_t(table.size())*2);
        int* links=device.array<int>(2ull*tokens);
        ops.dispatch("token_links",64,{uint32_t(tokens)},ids,links,tokens);
        auto prior=tokens<=4096?optimizer.staged_norm(graph,table.grad):nullptr;
        ops.dispatch("merge_tokens",256,grid,ids,links,x.grad,table.grad,
                     tokens,table.rows,table.cols);
        if(prior)optimizer.repair_norm(graph,table.grad,prior,ids,tokens,table.cols);
    });
    return x;
}
Tensor& Tape::linear(Tensor& x,Tensor& w) {
    check(x);check(w);
    if(x.cols!=w.cols)throw std::invalid_argument("Incompatible linear dimensions");
    auto& y=output(x.rows,w.rows,x.requires_grad||w.requires_grad);
    ops.mm(Op::NT,x.rows,x.cols,w.rows,x.data,w.data,y.data);
    record_linear(x,w,y);
    return y;
}
void Tape::record_linear(Tensor& x,Tensor& w,Tensor& y) {
    struct Linear {
        Tape* tape;
        Tensor &x,&w,&y;
        void operator()() const {
            if(!tape->written.count(y.grad))return;
            // Inputs and output adjoints are tape-owned until the end
            // of backward. Never queue scratch operands or a second write.
            auto& g=tape->graph;
            int m=w.rows,k=x.rows,n=w.cols;
            if(w.requires_grad && k>=1024 && k<=(1<<20) && w.size()<=196608 &&
               m%32==0 && n%32==0 && k%32==0 &&
               !((uintptr_t(y.grad)|uintptr_t(x.data)|uintptr_t(w.grad))&63) &&
               tape->optimizer.targets.count(w.grad) && !tape->written.count(w.grad) &&
               reduction_planes(Op::TN,m,k,n,1)==1) {
                g.flush();
                g.resolve(y.grad);
                g.resolve(x.data);
                tape->written.insert(w.grad);
                g.deferred.push_back({m,k,n,y.grad,x.data,w.grad});
            } else tape->gradient(w,Op::TN,x.rows,y.grad,x.data);
            tape->gradient(x,Op::NN,w.rows,y.grad,w.data);
        }
    };
    Linear current{this,x,w,y};
    auto prev=vjp.empty()?nullptr:vjp.back().target<Linear>();
    int r=x.rows,c=x.cols,h=w.rows;
    if(!prev || &prev->x!=&x || prev->w.rows!=h || h<8 || h>16 || h%4 ||
       !x.requires_grad || !w.requires_grad || !prev->w.requires_grad ||
       w.data==prev->w.data || w.data==x.data || prev->w.data==x.data ||
       r<640 || c%16 || r%16) {
        vjp.emplace_back(current);
        return;
    }
    // Only adjacent linear projections of the same input may share a read.
    // Retain the original reverse order when a value is unused or shared.
    vjp.back()=[this,a=current,b=*prev,r,c,h]{
        int parts=reduction_planes(Op::TN,h,r,c,1);
        if(!written.count(a.y.grad) || !written.count(b.y.grad) ||
           written.count(a.w.grad) || written.count(b.w.grad) ||
           written.count(a.x.grad) || r%(16*parts)) {
            a(); b(); return;
        }
        int size=h*c;
        auto tmp=graph.temporary<float>(0,2ull*parts*size);
        ops.dispatch("twin_columns",16,{uint32_t(c/16*(h/4)),uint32_t(parts)},
                     a.y.grad,b.y.grad,a.x.data,tmp,h,r,c,parts);
        auto finish=[&](Tensor& w,const float* p) {
            written.insert(w.grad);
            ops.dispatch("dense_planes",128,{divup(size,512)},p,w.grad,size/4,parts);
            if(size<(1<<25))optimizer.stage_norm(graph,w.grad,size);
        };
        finish(a.w,tmp);finish(b.w,tmp+size_t(parts)*size);
        written.insert(a.x.grad);
        ops.dispatch("twin_input",16,{uint32_t(c/16),uint32_t(r/8)},
                     a.y.grad,a.w.data,b.y.grad,b.w.data,a.x.grad,h,c);
    };
}
void Tape::activation(Tensor& gate,Tensor& up,Tensor& y,bool fused) {
    int n=y.size();
    if(!fused)ops.dispatch("swiglu",256,{divup(n,256)},gate.data,up.data,y.data,n);
    vjp.emplace_back([this,&gate,&up,&y,n] {
        if(!written.count(y.grad))return;
        auto target=[&](Tensor& x){
            return x.requires_grad && written.insert(x.grad).second?x.grad:device.array<BF16>(n);
        };
        auto dg=target(gate),du=target(up);
        ops.dispatch("swiglu_bwd",256,{divup(n,256)},gate.data,up.data,y.grad,dg,du,n);
        if(gate.requires_grad)accumulate(gate.grad,dg,n);
        if(up.requires_grad)accumulate(up.grad,du,n);
    });
}
Tensor& Tape::swiglu(Tensor& gate,Tensor& up) {
    check(gate);check(up);
    if(gate.rows!=up.rows || gate.cols!=up.cols)throw std::invalid_argument("SwiGLU shape mismatch");
    auto& y=output(gate.rows,gate.cols,gate.requires_grad||up.requires_grad);
    activation(gate,up,y);
    return y;
}
Tensor& Tape::add(Tensor& a,Tensor& b) {
    check(a);check(b);
    if(a.rows!=b.rows || a.cols!=b.cols)throw std::invalid_argument("Add shape mismatch");
    auto& y=output(a.rows,a.cols,a.requires_grad||b.requires_grad);
    int n=a.size();
    ops.dispatch("add_bf",256,{divup(n,256)},a.data,b.data,y.data,n);
    vjp.emplace_back([this,&a,&b,&y,n] {
        if(!written.count(y.grad))return;
        for(auto x:{&a,&b}) {
            if(!x->requires_grad)continue;
            if(written.insert(x->grad).second)graph.move(x->grad,y.grad,2ull*n);
            else accumulate(x->grad,y.grad,n);
        }
    });
    return y;
}
Tensor& Tape::mlp(Tensor& x,Tensor& gate,Tensor& up,Tensor& down) {
    check(x);check(gate);check(up);check(down);
    int m=x.rows,k=x.cols,n=gate.rows;
    if(gate.cols!=k || up.cols!=k || up.rows!=n || down.cols!=n)
        throw std::invalid_argument("Invalid gated MLP dimensions");
    if(m%64==0 && n%64==0 && k%32==0 && m>=256 && n>=256 && k>=384 &&
       std::max({m,k,n})<=65536 && int64_t(m)*n<(1<<30) &&
       int64_t(m)*k<(1<<30) && int64_t(n)*k<(1<<30)) {
        if(!silu_table) {
            silu_table=device.array<float>(3*65536);
            Graph setup(device);
            Ops(setup).dispatch("silu_table",256,{256},silu_table);
            setup.run();
        }
        auto& g=output(m,n,x.requires_grad||gate.requires_grad);
        auto& u=output(m,n,x.requires_grad||up.requires_grad);
        auto& y=output(m,n,g.requires_grad||u.requires_grad);
        int wm=m%256==0?8:(m%128==0?4:2);
        int cfg[15]={m,k,n,32,32,wm,4,3,2,1,256,(1<<25)|44,0,0,0};
        std::string key="paired";
        for(int v:cfg)key+="_"+std::to_string(v);
        if(!device.loaded(key))device.load(key,generate_forge(cfg));
        graph.emit(device.kernel(key,"arc_paired",16*wm*4),
                   {uint32_t(m/(32*wm)),uint32_t(n/64)},
                   x.data,gate.data,g.data,up.data,u.data,y.data,silu_table);
        // Interleave the independent activation adjoint with the down
        // projection's TN product. The two input adjoints still round to
        // BF16 separately before being summed by the final NN epilogue.
        int d=down.rows;
        int width=n%192==0?48:32;
        int span=d/(4*width);
        if(d>=32*width && d%(8*width)==0 && d<=16384 && m<=16384 &&
           n%(2*width)==0 && span<=32 && (m/16)%span==0 && m/16>=span+6 &&
           std::max({m*n,m*d,d*n})<=(1<<28) && k%128==0 && m%128==0 &&
           n>=384 && k<65536 && down.requires_grad && x.requires_grad &&
           reduction_planes(Op::TN,d,m,n,1)==1 && reduction_planes(Op::NN,m,n,k,1)==1) {
            auto& out=output(m,d,true);
            ops.mm(Op::NT,m,n,d,y.data,down.data,out.data);
            vjp.emplace_back([this,&x,&gate,&up,&down,&g,&u,&y,&out,d,m,k,n,width,span]{
                if(!written.count(out.grad))return;
                ops.mm(Op::NN,m,d,n,out.grad,down.data,y.grad);
                auto dw=destination(down);
                int wm=d%256==0?8:d%128==0?4:2,wn=n%(4*width)==0?4:2;
                int cfg[15]={d,m,n,32,width,wm,wn,span/2,2,1,256,0x70001636};
                std::string key="weave";
                for(int v:cfg)key+="_"+std::to_string(v);
                if(!device.loaded(key))device.load(key,generate_tn(cfg));
                graph.emit(device.kernel(key,"arc_weave",16*wm*wn),
                           {uint32_t(d/(32*wm)),uint32_t(n/(width*wn))},
                           out.grad,y.data,dw,g.data,u.data,y.grad,g.grad,u.grad,silu_table+65536);
                receive(down,dw);
                if(down.size()<(1<<25))optimizer.stage_norm(graph,down.grad,down.size());
                gradient(up,Op::TN,m,u.grad,x.data);
                gradient(gate,Op::TN,m,g.grad,x.data);
                int cols=k%192==0?48:32;
                int pair[15]={m,n,k,32,cols,4,4,3,2,0,256,(1<<27)|(1<<24)|(1<<20)|566};
                key="twin";
                for(int v:pair)key+="_"+std::to_string(v);
                if(!device.loaded(key))device.load(key,generate_forge(pair));
                auto dx=destination(x);
                graph.emit(device.kernel(key,"arc_twin",256),
                           {uint32_t(k/(cols*4)),uint32_t(m/128)},u.grad,up.data,dx,g.grad,gate.data);
                receive(x,dx);
            });
            return out;
        }
        record_linear(x,gate,g);
        record_linear(x,up,u);
        activation(g,u,y,true);
        return linear(y,down);
    }
    auto& g=linear(x,gate);
    auto& u=linear(x,up);
    return linear(swiglu(g,u),down);
}
void Tape::auxiliary_scale(float value) {
    if(ready || !std::isfinite(value))throw std::invalid_argument("Invalid auxiliary scale");
    auxiliary_weight=value;
}
void Tape::finish(Tensor& y) {
    if(!auxiliary.empty()){
        auto values=device.array<float*>(auxiliary.size());
        device.transfer(values,auxiliary.data(),auxiliary.size()*sizeof(float*));
        graph.emit(device.kernel("attention","aux_mean",16),{1},values,loss,
                   uint32_t(auxiliary.size()),auxiliary_weight);
    }
    optimizer.plan_norm();
    written.insert(y.grad);
    for(auto it=vjp.rbegin();it!=vjp.rend();++it)(*it)();
    for(auto& p:optimizer.parameters())
        if(!written.count(p.grad))
            throw std::logic_error("Parameter does not participate in the loss");
    graph.materialize();
    graph.flush_tn();
    optimizer.record(graph);
    graph.finish();
    ready=true;
}
void Tape::mse(Tensor& y,const float* target) {
    check(y);
    if(!y.requires_grad || !target)throw std::invalid_argument("MSE needs labels and trainable output");
    int n=y.size();
    uint32_t blocks=n<=255*1024?1u:std::min(64u,divup(n,16*1024));
    float* partial=device.array<float>(blocks);
    ops.dispatch("mse",1024,{blocks},y.data,target,y.grad,partial,n);
    ops.dispatch("mean_loss",1024,{1},partial,loss,blocks,n);
    finish(y);
}
void Tape::token_loss(Tensor& y,const int32_t* labels) {
    check(y);
    if(!y.requires_grad || !labels)throw std::invalid_argument("Expected token targets and trainable output");
    ranges.push_back({labels,y.rows,y.cols});
    ops.token_loss(y.rows,y.cols,y.data,labels,y.grad,loss);
    finish(y);
}
void Tape::cross_entropy(Tensor& y,const int32_t* labels) {
    check(y);
    if(!y.requires_grad || !labels)throw std::invalid_argument("CE needs labels and trainable output");
    ranges.push_back({labels,y.rows,y.cols});
    float* rows=device.array<float>(y.rows);
    ops.dispatch("classification",256,{uint32_t(y.rows)},y.data,labels,y.grad,rows,y.rows,y.cols);
    ops.dispatch("mean_loss",1024,{1},rows,loss,y.rows,y.rows);
    finish(y);
}
void Tape::feed(Tensor& x,const BF16* data) {
    if(!inputs.count(&x) || !data)throw std::invalid_argument("Invalid input");
    device.transfer(x.data,data,2ull*x.size());
}
void Tape::validate_ids() {
    // Reject a malformed batch before any weight or optimizer state changes.
    for(const auto& range:ranges){
        id_check.resize(range.length);
        device.transfer(id_check.data(),range.ptr,id_check.size()*sizeof(int32_t));
        for(int id:id_check)if(id<0 || id>=range.classes)
            throw std::out_of_range("Token or class outside the allowed range");
    }
}
Metrics Tape::step() {
    if(!ready)throw std::logic_error("Call a loss function to complete the graph");
    validate_ids();
    int next=iteration+1;
    optimizer.prepare(next);
    graph.run();
    Metrics m{next,0,0,options.schedule(next)[3]};
    device.transfer(&m.loss,loss,4);
    device.transfer(&m.grad_norm,optimizer.norm,4);
    iteration=next;
    if(!std::isfinite(m.loss)||!std::isfinite(m.grad_norm))
        throw std::runtime_error("Nonfinite step. Discard this tape before resuming training");
    return m;
}
} // namespace axel
