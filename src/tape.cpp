#include <axel/tape.hpp>
#include <algorithm>
#include <climits>
#include <cstdlib>

std::vector<uint8_t> generate_forge(int*);
std::vector<uint8_t> generate_tn(int*);
std::vector<uint8_t> generate_residual(int,int);
std::vector<uint8_t> generate_fold(int,int,int,int,int);
namespace axel {
int reduction_planes(Op,int,int,int,int);

Tape::Tape(Device& device,Options options)
    :device(device),graph(device),ops(graph,options.autotune),options(options),
     owned_optimizer_(std::make_unique<Optimizer>(device,options)),
     optimizer(*owned_optimizer_),loss(nullptr) {
    if(!device.loaded("core")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("core",dir?std::string(dir)+"/core.bin":"build/core.bin");
    }
    loss=owned_array<float>(1);
}

Tape::Tape(Device& device,Optimizer& shared_optimizer,Options options)
    :device(device),graph(device),ops(graph,options.autotune),options(options),
     owned_optimizer_(nullptr),optimizer(shared_optimizer),loss(nullptr) {
    if(&shared_optimizer.device()!=&device)
        throw std::invalid_argument("Shared Optimizer belongs to a different Device");
    if(!device.loaded("core")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("core",dir?std::string(dir)+"/core.bin":"build/core.bin");
    }
    loss=owned_array<float>(1);
}

Tape::~Tape() {
    device.sync();
    id_check_graph_.reset();
    accum_graph_.reset();
    apply_graph_.reset();
    for(void* p:owned_buffers)device.free(p);
}

void* Tape::workspace_bytes(size_t bytes) {
    if(!bytes)throw std::invalid_argument("Empty workspace allocation");
    if(ckpt_mode_==CheckpointMode::None) {
        void* p=device.alloc(bytes);
        owned_buffers.push_back(p);
        return p;
    }
    if(ckpt_mode_==CheckpointMode::RecomputeBackward && ckpt_replay_ && ckpt_cursor_<ckpt_replay_->size()) {
        return (*ckpt_replay_)[ckpt_cursor_++];
    }
    if(ckpt_cursor_>=ckpt_slots_.size()) {
        void* p=device.alloc(bytes);
        owned_buffers.push_back(p);
        ckpt_slots_.emplace_back(p,bytes);
    } else if(ckpt_slots_[ckpt_cursor_].second<bytes) {
        void* p=device.alloc(bytes);
        owned_buffers.push_back(p);
        ckpt_slots_[ckpt_cursor_]={p,bytes};
    }
    void* ptr=ckpt_slots_[ckpt_cursor_++].first;
    if(ckpt_mode_==CheckpointMode::ForwardCapture && ckpt_capture_)ckpt_capture_->push_back(ptr);
    return ptr;
}

void Tape::check(const Tensor& x) const {
    if(x.tape!=this)throw std::invalid_argument("Operand from a different tape");
    if(ready || forward_ready)throw std::logic_error("Training graph already recorded");
}

BF16* Tape::acquire_grad_buf(size_t bytes) {
    size_t req=std::max<size_t>(256,(bytes+255)&~size_t(255));
    auto it=grad_pool_.lower_bound(req);
    if(it!=grad_pool_.end() && it->first<=std::max<size_t>(req*2,req+(size_t(1)<<20))) {
        BF16* ptr=it->second;
        grad_pool_.erase(it);
        return ptr;
    }
    auto* raw=owned_array<uint8_t>(req);
    auto* ptr=reinterpret_cast<BF16*>(raw);
    grad_buf_sizes_[ptr]=req;
    return ptr;
}

void Tape::release_grad_buf(BF16* ptr) {
    if(!ptr)return;
    auto it=grad_buf_sizes_.find(ptr);
    if(it!=grad_buf_sizes_.end())grad_pool_.emplace(it->second,ptr);
}

BF16* Tape::ensure_grad(Tensor& x) {
    if(!x.requires_grad)return nullptr;
    Tensor* owner=x.grad_owner?x.grad_owner:&x;
    if(!owner->grad) {
        if(!owner->poolable_grad || owner->retained_grad)
            owner->grad=owned_array<BF16>(owner->size());
        else
            owner->grad=acquire_grad_buf(owner->numel()*sizeof(BF16));
    }
    x.grad=owner->grad;
    return x.grad;
}

void Tape::recycle_dead_grads(int completed_vjp_idx) {
    if(ckpt_mode_!=CheckpointMode::None || !grad_pool_active_)return;
    auto is_pinned=[&](const BF16* ptr) {
        if(graph.skip.dst==ptr || graph.skip.src==ptr)return true;
        for(const auto& d:graph.deferred)
            if(d.a==ptr || d.b==ptr || d.dst==ptr)return true;
        for(const auto& [k,p]:norm_inputs)
            if(k==ptr || p.skip==ptr || p.dy==ptr || p.delta==ptr || p.branch==ptr)return true;
        return false;
    };
    for(auto& t:tensors) {
        if(!t.poolable_grad || t.retained_grad || !t.grad || t.born_vjp_index<completed_vjp_idx)continue;
        if(is_pinned(t.grad))continue;
        BF16* ptr=t.grad;
        written.erase(ptr);
        graph.staged.erase(ptr);
        t.grad=nullptr;
        release_grad_buf(ptr);
    }
}

Tensor& Tape::output(int rows,int cols,bool trainable) {
    if(ready || forward_ready || rows<1 || cols<1 || rows>INT32_MAX/cols)
        throw std::invalid_argument("Invalid tensor shape or graph state");
    bool grad_needed=trainable && !options.eval_only;
    int n=rows*cols;
    BF16* d=saved_array<BF16>(n);
    bool lazy_pool=(ckpt_mode_==CheckpointMode::None);
    BF16* g=(grad_needed && !lazy_pool)?saved_array<BF16>(n):nullptr;
    auto& t=tensors.emplace_back(Tensor{rows,cols,d,g,grad_needed,this});
    t.grad_owner=&t;
    t.born_vjp_index=int(vjp.size());
    t.poolable_grad=grad_needed && lazy_pool;
    return t;
}

Tensor& Tape::input(int rows,int cols,bool track_grad) {
    if(ckpt_mode_!=CheckpointMode::None)
        throw std::logic_error("Create graph inputs outside checkpoint()");
    auto& x=output(rows,cols,track_grad && !options.eval_only);
    x.poolable_grad=false;
    if(x.requires_grad && !x.grad)x.grad=saved_array<BF16>(x.size());
    inputs.insert(&x);
    return x;
}

Tensor& Tape::parameter(int rows,int cols,const float* initial,Kind kind) {
    if(ckpt_mode_!=CheckpointMode::None)
        throw std::logic_error("Register parameters outside checkpoint()");
    if(kind==Kind::Vector)throw std::invalid_argument("Expected a matrix");
    auto& p=optimizer.add(kind,rows,cols,initial);
    bool grad_needed=!options.eval_only;
    return tensors.emplace_back(Tensor{rows,cols,p.weight,
        grad_needed?static_cast<BF16*>(p.grad):nullptr,grad_needed,this});
}

Tensor& Tape::bind(Parameter& p) {
    if(ckpt_mode_!=CheckpointMode::None)
        throw std::logic_error("Bind parameters outside checkpoint()");
    if(ready || forward_ready)
        throw std::logic_error("Training graph already recorded");
    if(p.vector())throw std::invalid_argument("Pass Kind::Vector scale parameters directly to norm/bias ops");
    const auto& params=optimizer.parameters();
    if(std::none_of(params.begin(),params.end(),[&](const auto& item){return &item==&p;}))
        throw std::invalid_argument("Parameter does not belong to this Tape's Optimizer");
    if(!options.eval_only && !p.grad)
        throw std::invalid_argument("Cannot bind an eval-only parameter into a training Tape");
    bool grad_needed=!options.eval_only;
    return tensors.emplace_back(Tensor{p.rows,p.cols,p.weight,
        grad_needed?static_cast<BF16*>(p.grad):nullptr,grad_needed,this});
}

Parameter& Tape::parameter_entry(const Tensor& param_tensor) {
    for(auto& p:optimizer.parameters())
        if(p.weight==param_tensor.data)return p;
    throw std::invalid_argument("Tensor is not a registered matrix parameter on this Tape");
}

Parameter& Tape::scale(int cols,const float* initial) {
    if(ckpt_mode_!=CheckpointMode::None)
        throw std::logic_error("Register parameters outside checkpoint()");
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
    auto& y=output(x.rows,h,!options.eval_only);
    int rows=x.size()/g;
    float* inv=saved_array<float>(rows);
    Grid grid{divup(rows,4)};
    if(graph.pending && injection.out==x.data && injection.width==g && h==4*g &&
       g%128==0 && g>128 && g<=2048 && offset==1.f && eps==1.e-6f) {
        auto name="inject_"+std::to_string(g);
        if(!device.loaded(name))device.load(name,generate_residual(g,4));
        graph.pending={};
        graph.emit(device.kernel(name,"arc_residual_rms",16),{uint32_t(rows)},
                   injection.residual,injection.values,injection.weights,x.data,weight.master,y.data,inv);
    } else ops.dispatch("rms_forward",128,grid,x.data,weight.master,y.data,inv,rows,h,g,eps,offset);
    if(!options.eval_only) {
        vjp.emplace_back([this,&x,&y,&weight,inv,h,g,rows,grid,offset,heads,sequence]{
            if(!written.count(y.grad)){norm_inputs.erase(y.grad);return;}
            uint32_t mode=x.requires_grad?(written.insert(ensure_grad(x)).second?1:2):0;
            auto at=norm_inputs.find(y.grad);
            if(at!=norm_inputs.end() && at->second.dy) {
                const auto p=at->second;
                norm_inputs.erase(at);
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
            } else if(at!=norm_inputs.end()) {
                norm_inputs.erase(at);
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
    }
    return y;
}

Tensor& Tape::layer_norm(Tensor& x,Parameter& gamma,Parameter& beta,int group,float eps) {
    check(x);
    int cols=x.cols,g=group?group:cols;
    check_scale(gamma,cols);
    check_scale(beta,cols);
    if(&gamma==&beta || g<1 || cols%g || !(eps>0.f) || !std::isfinite(eps))
        throw std::invalid_argument("Invalid LayerNorm parameters");
    int rows=x.size()/g;
    auto& y=output(x.rows,cols,!options.eval_only);
    float* mean=saved_array<float>(rows);
    float* inv=saved_array<float>(rows);
    Grid grid{divup(uint32_t(rows),4u)};
    ops.dispatch("layer_norm_fwd",128,grid,x.data,gamma.master,beta.master,y.data,mean,inv,
                 uint32_t(rows),uint32_t(cols),uint32_t(g),eps);
    if(!options.eval_only) {
        vjp.emplace_back([=,&x,&y,&gamma,&beta] {
            if(!written.count(y.grad))return;
            uint32_t add_g=!written.insert(gamma.grad).second;
            uint32_t add_b=!written.insert(beta.grad).second;
            ops.dispatch("layer_norm_bwd_wb",256,{divup(uint32_t(cols),256u)},
                         x.data,y.grad,mean,inv,gamma.grad,beta.grad,
                         uint32_t(x.rows),uint32_t(cols),uint32_t(g),add_g,add_b);
            if(x.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
                ops.dispatch("layer_norm_bwd_dx",128,grid,x.data,y.grad,gamma.master,mean,inv,x.grad,
                             uint32_t(rows),uint32_t(cols),uint32_t(g),accum);
            }
        });
    }
    return y;
}

Tensor& Tape::group_norm(Tensor& x,int height,int width,int groups,Parameter& gamma,Parameter& beta,float eps) {
    check(x);
    int cols=x.cols;
    check_scale(gamma,cols);
    check_scale(beta,cols);
    if(&gamma==&beta || height<1 || width<1 || groups<1 || cols%groups ||
       int64_t(height)*width>x.rows || x.rows%(height*width) || !(eps>0.f) || !std::isfinite(eps))
        throw std::invalid_argument("Invalid GroupNorm parameters");
    int spatial=height*width,batches=x.rows/spatial,bg=batches*groups;
    auto& y=output(x.rows,cols,!options.eval_only);
    float* mean=saved_array<float>(bg);
    float* inv=saved_array<float>(bg);
    ops.dispatch("group_norm_fwd",256,{uint32_t(bg)},x.data,gamma.master,beta.master,y.data,mean,inv,
                 uint32_t(batches),uint32_t(spatial),uint32_t(cols),uint32_t(groups),eps);
    if(!options.eval_only) {
        vjp.emplace_back([=,&x,&y,&gamma,&beta] {
            if(!written.count(y.grad))return;
            uint32_t add_g=!written.insert(gamma.grad).second;
            uint32_t add_b=!written.insert(beta.grad).second;
            ops.dispatch("group_norm_bwd_wb",256,{divup(uint32_t(cols),256u)},
                         x.data,y.grad,mean,inv,gamma.grad,beta.grad,
                         uint32_t(batches),uint32_t(spatial),uint32_t(cols),uint32_t(groups),add_g,add_b);
            if(x.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
                ops.dispatch("group_norm_bwd_dx",256,{uint32_t(bg)},x.data,y.grad,gamma.master,mean,inv,x.grad,
                             uint32_t(batches),uint32_t(spatial),uint32_t(cols),uint32_t(groups),accum);
            }
        });
    }
    return y;
}

Tensor& Tape::gelu(Tensor& x,bool approximate) {
    check(x);
    int n=x.size();
    uint32_t approx=approximate?1u:0u;
    auto& y=output(x.rows,x.cols,x.requires_grad);
    Grid grid{divup(uint32_t(n),256u)};
    ops.dispatch("gelu_fwd",256,grid,x.data,y.data,uint32_t(n),approx);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("gelu_bwd",256,grid,x.data,y.grad,x.grad,uint32_t(n),approx,accum);
        });
    }
    return y;
}

void Tape::accumulate(BF16* dst,BF16* term,int n) {
    if(dst==term)return;
    if(n%8==0)ops.dispatch("combine8",128,{divup(n,1024)},dst,term,n);
    else ops.dispatch("add_bf",256,{divup(n,256)},dst,term,dst,n);
}

void Tape::gradient(Tensor& x,Op op,int k,const BF16* a,const BF16* b) {
    if(!x.requires_grad)return;
    ensure_grad(x);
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
    bool pool_tmp=(!first && ckpt_mode_==CheckpointMode::None);
    auto dst=first?x.grad:(pool_tmp?acquire_grad_buf(x.numel()*sizeof(BF16)):saved_array<BF16>(x.size()));
    ops.mm(op,x.rows,k,x.cols,a,b,dst);
    accumulate(x.grad,dst,x.size());
    if(pool_tmp)release_grad_buf(dst);
    if(op==Op::TN && x.size()<1<<25)optimizer.stage_norm(graph,x.grad,x.size());
}

Tensor& Tape::embedding(Tensor& table,const int32_t* ids,int tokens) {
    check(table);
    if(tokens<1 || !ids)throw std::invalid_argument("Missing token IDs");
    bool is_table=false;
    for(auto& p:optimizer.parameters())
        if(p.weight==table.data && p.kind==Kind::Matrix)is_table=true;
    if(!is_table)throw std::invalid_argument("Create the embedding parameter with Kind::Matrix");
    auto& x=output(tokens,table.cols,!options.eval_only);
    ranges.push_back({ids,tokens,table.rows,false});
    Grid grid{divup(table.cols,256),uint32_t(tokens)};
    ops.dispatch("gather_tokens",256,grid,table.data,ids,x.data,table.rows,table.cols);
    if(!options.eval_only) {
        vjp.emplace_back([this,&table,&x,ids,grid,tokens] {
            if(!written.count(x.grad))return;
            if(written.insert(table.grad).second)graph.clear(table.grad,size_t(table.size())*2);
            int* links=saved_array<int>(2ull*tokens);
            ops.dispatch("token_links",64,{uint32_t(tokens)},ids,links,tokens);
            auto prior=tokens<=4096?optimizer.staged_norm(graph,table.grad):nullptr;
            ops.dispatch("merge_tokens",256,grid,ids,links,x.grad,table.grad,
                         tokens,table.rows,table.cols);
            if(prior)optimizer.repair_norm(graph,table.grad,prior,ids,tokens,table.cols);
        });
    }
    return x;
}

Tensor& Tape::linear(Tensor& x,Tensor& w) {
    check(x);check(w);
    if(x.cols!=w.cols)throw std::invalid_argument("Incompatible linear dimensions");
    auto& y=output(x.rows,w.rows,x.requires_grad||w.requires_grad);
    ops.mm(Op::NT,x.rows,x.cols,w.rows,x.data,w.data,y.data);
    if(y.requires_grad)record_linear(x,w,y);
    return y;
}

Tensor& Tape::bmm(Tensor& a,Tensor& b,int batches,Op op) {
    check(a);check(b);
    if(batches<1 || a.rows%batches || b.rows%batches)
        throw std::invalid_argument("Invalid batched matrix dimensions");
    int ar=a.rows/batches,ac=a.cols,br=b.rows/batches,bc=b.cols;
    int m=(op==Op::TN)?ac:ar;
    int k=(op==Op::TN)?ar:ac;
    int kb=(op==Op::NT)?bc:br;
    int n=(op==Op::NT)?br:bc;
    if(k!=kb)throw std::invalid_argument("Incompatible bmm contraction dimension");
    auto& y=output(batches*m,n,a.requires_grad||b.requires_grad);
    ops.mm(op,m,k,n,a.data,b.data,y.data,batches);
    if(y.requires_grad) {
        vjp.emplace_back([=,&a,&b,&y] {
            if(!written.count(y.grad))return;
            if(a.requires_grad) {
                auto da=destination(a);
                if(op==Op::NN)ops.mm(Op::NT,m,n,k,y.grad,b.data,da,batches);
                else if(op==Op::NT)ops.mm(Op::NN,m,n,k,y.grad,b.data,da,batches);
                else {
                    // C = A^T @ B (A: [k, m], B: [k, n], dY: [m, n]) -> dA = B @ dY^T ([k, m])
                    ops.mm(Op::NT,k,n,m,b.data,y.grad,da,batches);
                }
                receive(a,da);
            }
            if(b.requires_grad) {
                auto db=destination(b);
                if(op==Op::NN)ops.mm(Op::TN,k,m,n,a.data,y.grad,db,batches);
                else if(op==Op::NT) {
                    // C = A @ B^T (A: [m, k], B: [n, k], dY: [m, n]) -> dB = dY^T @ A ([n, k])
                    ops.mm(Op::TN,n,m,k,y.grad,a.data,db,batches);
                } else {
                    // C = A^T @ B (A: [k, m], B: [k, n], dY: [m, n]) -> dB = A @ dY ([k, n])
                    ops.mm(Op::NN,k,m,n,a.data,y.grad,db,batches);
                }
                receive(b,db);
            }
        });
    }
    return y;
}

Tensor& Tape::transpose(Tensor& x,int batches) {
    check(x);
    if(batches<1 || x.rows%batches)throw std::invalid_argument("Invalid transpose batch count");
    int r=x.rows/batches,c=x.cols;
    auto& y=output(batches*c,r,x.requires_grad);
    ops.dispatch("transpose_2d",256,{divup(uint32_t(c),16u),divup(uint32_t(r),16u),uint32_t(batches)},
                 x.data,y.data,uint32_t(r),uint32_t(c),uint32_t(batches),0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("transpose_2d",256,{divup(uint32_t(r),16u),divup(uint32_t(c),16u),uint32_t(batches)},
                         y.grad,x.grad,uint32_t(c),uint32_t(r),uint32_t(batches),accum);
        });
    }
    return y;
}

Tensor& Tape::permute3d(Tensor& x,int d0,int d1,int d2,int p0,int p1,int p2) {
    check(x);
    if(d0<1 || d1<1 || d2<1 || int64_t(d0)*d1*d2!=x.size())
        throw std::invalid_argument("permute3d dimensions do not match tensor size");
    int perm[3]={p0,p1,p2};
    bool seen[3]={};
    for(int p:perm) {
        if(p<0 || p>2 || seen[p])throw std::invalid_argument("Invalid permute3d axis permutation");
        seen[p]=true;
    }
    int dims[3]={d0,d1,d2};
    int od0=dims[p0],od1=dims[p1],od2=dims[p2];
    auto& y=output(od0*od1,od2,x.requires_grad);
    int total=x.size();
    ops.dispatch("permute_3d",256,{divup(uint32_t(total),256u)},
                 x.data,y.data,uint32_t(total),
                 uint32_t(d0),uint32_t(d1),uint32_t(d2),
                 uint32_t(p0),uint32_t(p1),uint32_t(p2),0u);
    if(y.requires_grad) {
        int inv[3]={};
        inv[p0]=0;inv[p1]=1;inv[p2]=2;
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("permute_3d",256,{divup(uint32_t(total),256u)},
                         y.grad,x.grad,uint32_t(total),
                         uint32_t(od0),uint32_t(od1),uint32_t(od2),
                         uint32_t(inv[0]),uint32_t(inv[1]),uint32_t(inv[2]),accum);
        });
    }
    return y;
}

Tensor& Tape::reshape(Tensor& x,const std::vector<int>& dims) {
    check(x);
    if(dims.empty() || dims.size()>8)
        throw std::invalid_argument("reshape supports 1 to 8 dimensions");
    size_t known=1;
    int infer_idx=-1;
    for(size_t i=0;i<dims.size();++i) {
        if(dims[i]==-1) {
            if(infer_idx!=-1)throw std::invalid_argument("reshape accepts at most one -1 dimension");
            infer_idx=int(i);
        } else if(dims[i]<1) {
            throw std::invalid_argument("Invalid reshape dimension");
        } else {
            if(known>x.numel()/size_t(dims[i]))throw std::invalid_argument("reshape dimension overflow");
            known*=size_t(dims[i]);
        }
    }
    std::vector<int> resolved=dims;
    if(infer_idx!=-1) {
        if(x.numel()%known!=0)throw std::invalid_argument("Cannot infer reshape dimension");
        size_t inferred=x.numel()/known;
        if(inferred>INT32_MAX)throw std::invalid_argument("Inferred dimension exceeds INT32_MAX");
        resolved[infer_idx]=int(inferred);
    } else if(known!=x.numel()) {
        throw std::invalid_argument("reshape element count mismatch");
    }
    int cols=resolved.back();
    size_t rows_sz=x.numel()/size_t(cols);
    if(rows_sz>INT32_MAX)throw std::invalid_argument("Flattened rows exceed INT32_MAX");
    auto& alias=tensors.emplace_back(Tensor{int(rows_sz),cols,x.data,x.grad,x.requires_grad,this,std::move(resolved)});
    alias.grad_owner=x.grad_owner?x.grad_owner:&x;
    alias.poolable_grad=false;
    return alias;
}

Tensor& Tape::permute(Tensor& x,const std::vector<int>& dims,const std::vector<int>& order) {
    check(x);
    size_t rank=dims.size();
    if(rank<1 || rank>4 || order.size()!=rank)
        throw std::invalid_argument("permute supports 1D to 4D tensors");
    size_t prod=1;
    for(int d:dims) {
        if(d<1 || prod>x.numel()/size_t(d))throw std::invalid_argument("Invalid permute dimensions");
        prod*=size_t(d);
    }
    if(prod!=x.numel())throw std::invalid_argument("permute dimensions do not match tensor size");
    bool seen[4]={};
    bool identity=true;
    std::vector<int> out_shape(rank);
    for(size_t i=0;i<rank;++i) {
        int p=order[i];
        if(p<0 || size_t(p)>=rank || seen[p])throw std::invalid_argument("Invalid permute axis order");
        seen[p]=true;
        if(size_t(p)!=i)identity=false;
        out_shape[i]=dims[p];
    }
    if(identity)return reshape(x,out_shape);
    if(rank==2) {
        auto& y=transpose(x,1);
        y.shape=std::move(out_shape);
        return y;
    }
    if(rank==3) {
        auto& y=permute3d(x,dims[0],dims[1],dims[2],order[0],order[1],order[2]);
        y.shape=std::move(out_shape);
        return y;
    }
    int od0=out_shape[0],od1=out_shape[1],od2=out_shape[2],od3=out_shape[3];
    size_t out_rows=size_t(od0)*od1*od2;
    if(out_rows>INT32_MAX)throw std::invalid_argument("Permuted rows exceed INT32_MAX");
    auto& y=output(int(out_rows),od3,x.requires_grad);
    y.shape=std::move(out_shape);
    uint32_t total=uint32_t(x.size());
    ops.dispatch("permute_4d",256,{divup(total,256u)},x.data,y.data,total,
                 uint32_t(dims[0]),uint32_t(dims[1]),uint32_t(dims[2]),uint32_t(dims[3]),
                 uint32_t(order[0]),uint32_t(order[1]),uint32_t(order[2]),uint32_t(order[3]),0u);
    if(y.requires_grad) {
        int inv[4]={};
        for(int i=0;i<4;++i)inv[order[i]]=i;
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("permute_4d",256,{divup(total,256u)},y.grad,x.grad,total,
                         uint32_t(od0),uint32_t(od1),uint32_t(od2),uint32_t(od3),
                         uint32_t(inv[0]),uint32_t(inv[1]),uint32_t(inv[2]),uint32_t(inv[3]),accum);
        });
    }
    return y;
}

Tensor& Tape::permute(Tensor& x,const std::vector<int>& order) {
    return permute(x,x.shape,order);
}

Tensor& Tape::dropout(Tensor& x,float p,uint64_t seed) {
    check(x);
    if(!(p>=0.f && p<1.f) || !std::isfinite(p))
        throw std::invalid_argument("dropout probability must be in [0, 1)");
    if(p==0.f || options.eval_only)return x;
    if(!rng_counter_) {
        rng_counter_=owned_array<uint64_t>(1);
        device.zero(rng_counter_,sizeof(uint64_t));
    }
    uint64_t salt=++rng_salt_;
    uint64_t key=seed^(salt*0x9E3779B97F4A7C15ull);
    float scale=1.f/(1.f-p);
    uint32_t n=uint32_t(x.size());
    auto& y=output(x.rows,x.cols,x.requires_grad);
    y.shape=x.shape;
    Grid grid{divup(n,256u)};
    ops.dispatch("dropout_fwd",256,grid,x.data,y.data,rng_counter_,n,p,scale,key);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("dropout_bwd",256,grid,y.grad,x.grad,rng_counter_,n,p,scale,key,accum);
        });
    }
    return y;
}

Tensor& Tape::softmax(Tensor& x) {
    check(x);
    auto& y=output(x.rows,x.cols,x.requires_grad);
    y.shape=x.shape;
    ops.dispatch("softmax_fwd",256,{uint32_t(x.rows)},x.data,y.data,uint32_t(x.cols),0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("softmax_bwd",256,{uint32_t(x.rows)},y.data,y.grad,x.grad,
                         uint32_t(x.cols),0u,accum);
        });
    }
    return y;
}

Tensor& Tape::log_softmax(Tensor& x) {
    check(x);
    auto& y=output(x.rows,x.cols,x.requires_grad);
    y.shape=x.shape;
    ops.dispatch("softmax_fwd",256,{uint32_t(x.rows)},x.data,y.data,uint32_t(x.cols),1u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("softmax_bwd",256,{uint32_t(x.rows)},y.data,y.grad,x.grad,
                         uint32_t(x.cols),1u,accum);
        });
    }
    return y;
}

Tensor& Tape::reduce_sum(Tensor& x,int axis) {
    check(x);
    if(axis!=0 && axis!=1)throw std::invalid_argument("reduce_sum axis must be 0 or 1");
    int r=(axis==1)?x.rows:1, c=(axis==1)?1:x.cols;
    auto& y=output(r,c,x.requires_grad);
    if(axis==1)ops.dispatch("reduce_axis1_sum",256,{uint32_t(x.rows)},x.data,y.data,uint32_t(x.cols),1.f);
    else ops.dispatch("reduce_axis0_sum",256,{divup(uint32_t(x.cols),256u)},
                      x.data,y.data,uint32_t(x.rows),uint32_t(x.cols),1.f);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("reduce_sum_bwd",256,{divup(uint32_t(x.size()),256u)},
                         y.grad,x.grad,uint32_t(x.rows),uint32_t(x.cols),uint32_t(axis),1.f,accum);
        });
    }
    return y;
}

Tensor& Tape::reduce_mean(Tensor& x,int axis) {
    check(x);
    if(axis!=0 && axis!=1)throw std::invalid_argument("reduce_mean axis must be 0 or 1");
    int r=(axis==1)?x.rows:1, c=(axis==1)?1:x.cols;
    float scale=1.f/float(axis==1?x.cols:x.rows);
    auto& y=output(r,c,x.requires_grad);
    if(axis==1)ops.dispatch("reduce_axis1_sum",256,{uint32_t(x.rows)},x.data,y.data,uint32_t(x.cols),scale);
    else ops.dispatch("reduce_axis0_sum",256,{divup(uint32_t(x.cols),256u)},
                      x.data,y.data,uint32_t(x.rows),uint32_t(x.cols),scale);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("reduce_sum_bwd",256,{divup(uint32_t(x.size()),256u)},
                         y.grad,x.grad,uint32_t(x.rows),uint32_t(x.cols),uint32_t(axis),scale,accum);
        });
    }
    return y;
}

Tensor& Tape::reduce_max(Tensor& x,int axis) {
    check(x);
    if(axis!=0 && axis!=1)throw std::invalid_argument("reduce_max axis must be 0 or 1");
    int r=(axis==1)?x.rows:1, c=(axis==1)?1:x.cols;
    auto& y=output(r,c,x.requires_grad);
    uint32_t* argmax=saved_array<uint32_t>(axis==1?x.rows:x.cols);
    if(axis==1)ops.dispatch("reduce_axis1_max",256,{uint32_t(x.rows)},x.data,y.data,argmax,uint32_t(x.cols));
    else ops.dispatch("reduce_axis0_max",256,{divup(uint32_t(x.cols),256u)},
                      x.data,y.data,argmax,uint32_t(x.rows),uint32_t(x.cols));
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("reduce_max_bwd",256,{divup(uint32_t(x.size()),256u)},
                         y.grad,argmax,x.grad,uint32_t(x.rows),uint32_t(x.cols),uint32_t(axis),accum);
        });
    }
    return y;
}

Tensor& Tape::clamp(Tensor& x,float min_val,float max_val) {
    check(x);
    if(!std::isfinite(min_val) || !std::isfinite(max_val) || min_val>max_val)
        throw std::invalid_argument("Invalid clamp bounds");
    uint32_t n=uint32_t(x.size());
    auto& y=output(x.rows,x.cols,x.requires_grad);
    y.shape=x.shape;
    Grid grid{divup(n,256u)};
    ops.dispatch("clamp_fwd",256,grid,x.data,y.data,n,min_val,max_val);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("clamp_bwd",256,grid,x.data,y.grad,x.grad,n,min_val,max_val,accum);
        });
    }
    return y;
}

Tensor& Tape::masked_fill(Tensor& x,const uint8_t* mask,float value,int mask_rows,int mask_cols) {
    check(x);
    if(!mask || !std::isfinite(value))throw std::invalid_argument("Invalid masked_fill arguments");
    int mr=mask_rows?mask_rows:x.rows, mc=mask_cols?mask_cols:x.cols;
    if((mr!=x.rows && mr!=1) || (mc!=x.cols && mc!=1))
        throw std::invalid_argument("Incompatible mask shape for masked_fill");
    BF16 fill_bf=round_bf(value);
    auto& y=output(x.rows,x.cols,x.requires_grad);
    y.shape=x.shape;
    Grid grid{divup(uint32_t(x.size()),256u)};
    ops.dispatch("masked_fill_fwd",256,grid,x.data,mask,y.data,
                 uint32_t(x.rows),uint32_t(x.cols),uint32_t(mr),uint32_t(mc),fill_bf);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("masked_fill_bwd",256,grid,y.grad,mask,x.grad,
                         uint32_t(x.rows),uint32_t(x.cols),uint32_t(mr),uint32_t(mc),accum);
        });
    }
    return y;
}

Tensor& Tape::where(const uint8_t* cond,Tensor& a,Tensor& b,int cond_rows,int cond_cols) {
    check(a);check(b);
    if(!cond)throw std::invalid_argument("Null condition mask in where");
    bool row_ok=(a.rows==b.rows || a.rows==1 || b.rows==1);
    bool col_ok=(a.cols==b.cols || a.cols==1 || b.cols==1);
    if(!row_ok || !col_ok)throw std::invalid_argument("Incompatible tensor shapes in where");
    int out_r=std::max(a.rows,b.rows), out_c=std::max(a.cols,b.cols);
    int cr=cond_rows?cond_rows:out_r, cc=cond_cols?cond_cols:out_c;
    if((cr!=out_r && cr!=1) || (cc!=out_c && cc!=1) || int64_t(out_r)*out_c>INT32_MAX)
        throw std::invalid_argument("Incompatible condition mask shape in where");
    auto& y=output(out_r,out_c,a.requires_grad||b.requires_grad);
    ops.dispatch("where_fwd",256,{divup(uint32_t(y.size()),256u)},
                 cond,a.data,b.data,y.data,
                 uint32_t(out_r),uint32_t(out_c),uint32_t(cr),uint32_t(cc),
                 uint32_t(a.rows),uint32_t(a.cols),uint32_t(b.rows),uint32_t(b.cols));
    if(y.requires_grad) {
        vjp.emplace_back([=,&a,&b,&y] {
            if(!written.count(y.grad))return;
            if(a.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(a)).second?0u:1u;
                ops.dispatch("where_bwd",256,{divup(uint32_t(a.size()),256u)},
                             cond,y.grad,a.grad,
                             uint32_t(out_r),uint32_t(out_c),uint32_t(cr),uint32_t(cc),
                             uint32_t(a.rows),uint32_t(a.cols),0u,accum);
            }
            if(b.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(b)).second?0u:1u;
                ops.dispatch("where_bwd",256,{divup(uint32_t(b.size()),256u)},
                             cond,y.grad,b.grad,
                             uint32_t(out_r),uint32_t(out_c),uint32_t(cr),uint32_t(cc),
                             uint32_t(b.rows),uint32_t(b.cols),1u,accum);
            }
        });
    }
    return y;
}

Tensor& Tape::concat(Tensor& a,Tensor& b,int axis) {
    check(a);check(b);
    if(axis!=0 && axis!=1)throw std::invalid_argument("concat axis must be 0 or 1");
    if(axis==0) {
        if(a.cols!=b.cols || a.rows>INT32_MAX-b.rows)
            throw std::invalid_argument("Incompatible row concat dimensions");
        auto& y=output(a.rows+b.rows,a.cols,a.requires_grad||b.requires_grad);
        graph.move(y.data,a.data,size_t(a.size())*2);
        graph.move(y.data+a.size(),b.data,size_t(b.size())*2);
        if(y.requires_grad) {
            vjp.emplace_back([this,&a,&b,&y] {
                if(!written.count(y.grad))return;
                if(a.requires_grad) {
                    if(written.insert(ensure_grad(a)).second)graph.move(a.grad,y.grad,size_t(a.size())*2);
                    else accumulate(a.grad,y.grad,a.size());
                }
                if(b.requires_grad) {
                    BF16* src=y.grad+a.size();
                    if(written.insert(ensure_grad(b)).second)graph.move(b.grad,src,size_t(b.size())*2);
                    else accumulate(b.grad,src,b.size());
                }
            });
        }
        return y;
    }
    if(a.rows!=b.rows || a.cols>INT32_MAX-b.cols)
        throw std::invalid_argument("Incompatible column concat dimensions");
    auto& y=output(a.rows,a.cols+b.cols,a.requires_grad||b.requires_grad);
    int total=y.size();
    ops.dispatch("concat_axis1",256,{divup(uint32_t(total),256u)},
                 a.data,b.data,y.data,uint32_t(total),uint32_t(a.cols),uint32_t(b.cols),0u,0u,0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&a,&b,&y] {
            if(!written.count(y.grad))return;
            uint32_t mode_a=a.requires_grad?(written.insert(ensure_grad(a)).second?1u:2u):0u;
            uint32_t mode_b=b.requires_grad?(written.insert(ensure_grad(b)).second?1u:2u):0u;
            if(!mode_a && !mode_b)return;
            BF16* ga=mode_a?a.grad:y.grad;
            BF16* gb=mode_b?b.grad:y.grad;
            ops.dispatch("concat_axis1",256,{divup(uint32_t(total),256u)},
                         ga,gb,y.grad,uint32_t(total),uint32_t(a.cols),uint32_t(b.cols),1u,mode_a,mode_b);
        });
    }
    return y;
}

Tensor& Tape::concat(const std::vector<Tensor*>& parts,int axis) {
    if(parts.empty())throw std::invalid_argument("Empty concat tensor list");
    for(auto* p:parts)if(!p)throw std::invalid_argument("Null tensor in concat");
    Tensor* cur=parts[0];
    check(*cur);
    for(size_t i=1;i<parts.size();++i)cur=&concat(*cur,*parts[i],axis);
    return *cur;
}

Tensor& Tape::slice(Tensor& x,int row_offset,int rows,int col_offset,int cols) {
    check(x);
    if(row_offset<0 || col_offset<0 || rows<1 || cols<1 ||
       row_offset>x.rows-rows || col_offset>x.cols-cols)
        throw std::invalid_argument("Slice out of bounds");
    auto& y=output(rows,cols,x.requires_grad);
    int total=y.size();
    ops.dispatch("slice_2d",256,{divup(uint32_t(total),256u)},
                 x.data,y.data,uint32_t(total),uint32_t(x.cols),
                 uint32_t(row_offset),uint32_t(rows),uint32_t(col_offset),uint32_t(cols),0u,0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            bool first=written.insert(ensure_grad(x)).second;
            if(first)graph.clear(x.grad,size_t(x.size())*2);
            ops.dispatch("slice_2d",256,{divup(uint32_t(total),256u)},
                         y.grad,x.grad,uint32_t(total),uint32_t(x.cols),
                         uint32_t(row_offset),uint32_t(rows),uint32_t(col_offset),uint32_t(cols),
                         1u,first?0u:1u);
        });
    }
    return y;
}

Tensor& Tape::binary_broadcast(Tensor& a,Tensor& b,int op_code) {
    check(a);check(b);
    bool row_ok=(a.rows==b.rows || a.rows==1 || b.rows==1);
    bool col_ok=(a.cols==b.cols || a.cols==1 || b.cols==1);
    if(!row_ok || !col_ok)throw std::invalid_argument("Incompatible tensor shapes for broadcast binary op");
    int out_r=std::max(a.rows,b.rows),out_c=std::max(a.cols,b.cols);
    auto& y=output(out_r,out_c,a.requires_grad||b.requires_grad);
    int total=y.size();
    ops.dispatch("bcast_binary_fwd",256,{divup(uint32_t(total),256u)},
                 a.data,b.data,y.data,
                 uint32_t(out_r),uint32_t(out_c),
                 uint32_t(a.rows),uint32_t(a.cols),uint32_t(b.rows),uint32_t(b.cols),
                 uint32_t(op_code));
    if(y.requires_grad) {
        vjp.emplace_back([=,&a,&b,&y] {
            if(!written.count(y.grad))return;
            if(a.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(a)).second?0u:1u;
                ops.dispatch("bcast_binary_bwd",256,{divup(uint32_t(a.size()),256u)},
                             a.data,b.data,y.grad,a.grad,
                             uint32_t(out_r),uint32_t(out_c),
                             uint32_t(a.rows),uint32_t(a.cols),uint32_t(b.rows),uint32_t(b.cols),
                             uint32_t(op_code),0u,accum);
            }
            if(b.requires_grad) {
                uint32_t accum=written.insert(ensure_grad(b)).second?0u:1u;
                ops.dispatch("bcast_binary_bwd",256,{divup(uint32_t(b.size()),256u)},
                             a.data,b.data,y.grad,b.grad,
                             uint32_t(out_r),uint32_t(out_c),
                             uint32_t(a.rows),uint32_t(a.cols),uint32_t(b.rows),uint32_t(b.cols),
                             uint32_t(op_code),1u,accum);
            }
        });
    }
    return y;
}

Tensor& Tape::scale_by(Tensor& x,float factor) {
    check(x);
    if(!std::isfinite(factor))throw std::invalid_argument("Nonfinite scale factor");
    int n=x.size();
    auto& y=output(x.rows,x.cols,x.requires_grad);
    Grid grid{divup(uint32_t(n),256u)};
    ops.dispatch("scale_bf",256,grid,x.data,y.data,uint32_t(n),factor,0u);
    if(y.requires_grad) {
        vjp.emplace_back([=,&x,&y] {
            if(!written.count(y.grad) || !x.requires_grad)return;
            uint32_t accum=written.insert(ensure_grad(x)).second?0u:1u;
            ops.dispatch("scale_bf",256,grid,y.grad,x.grad,uint32_t(n),factor,accum);
        });
    }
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
            const int cores=int(tape->device.xe_cores());
            bool underfilled_deep_k=(k>=16384 && (m/64)*((n+31)/32)<cores*2);
            if(w.requires_grad && !underfilled_deep_k && k>=1024 && k<=(1<<20) && w.size()<=196608 &&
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
    y.born_vjp_index=int(vjp.size())-1;
    vjp.back()=[this,a=current,b=*prev,r,c,h]{
        int parts=reduction_planes(Op::TN,h,r,c,1);
        BF16* axg=ensure_grad(a.x);
        if(!written.count(a.y.grad) || !written.count(b.y.grad) ||
           written.count(a.w.grad) || written.count(b.w.grad) ||
           written.count(axg) || r%(16*parts)) {
            a(); b(); return;
        }
        int size=h*c;
        auto tmp=graph.temporary<float>(0,2ull*parts*size);
        ops.dispatch("twin_columns",16,{uint32_t(c/16*(h/4)),uint32_t(parts)},
                     a.y.grad,b.y.grad,a.x.data,tmp,h,r,c,parts);
        auto finish=[&](Tensor& w,const float* p) {
            ensure_grad(w);
            written.insert(w.grad);
            ops.dispatch("dense_planes",128,{divup(size,512)},p,w.grad,size/4,parts);
            if(size<(1<<25))optimizer.stage_norm(graph,w.grad,size);
        };
        finish(a.w,tmp);finish(b.w,tmp+size_t(parts)*size);
        written.insert(axg);
        ops.dispatch("twin_input",16,{uint32_t(c/16),uint32_t(r/8)},
                     a.y.grad,a.w.data,b.y.grad,b.w.data,axg,h,c);
    };
}

void Tape::activation(Tensor& gate,Tensor& up,Tensor& y,bool fused) {
    int n=y.size();
    if(!fused)ops.dispatch("swiglu",256,{divup(n,256)},gate.data,up.data,y.data,n);
    if(y.requires_grad) {
        vjp.emplace_back([this,&gate,&up,&y,n] {
            if(!written.count(y.grad))return;
            bool pool_tmp=(ckpt_mode_==CheckpointMode::None);
            auto target=[&](Tensor& x){
                if(x.requires_grad && written.insert(ensure_grad(x)).second)return x.grad;
                return pool_tmp?acquire_grad_buf(size_t(n)*sizeof(BF16)):saved_array<BF16>(n);
            };
            auto dg=target(gate),du=target(up);
            ops.dispatch("swiglu_bwd",256,{divup(n,256)},gate.data,up.data,y.grad,dg,du,n);
            if(gate.requires_grad)accumulate(gate.grad,dg,n);
            if(up.requires_grad)accumulate(up.grad,du,n);
            if(pool_tmp && (!gate.requires_grad || dg!=gate.grad))release_grad_buf(dg);
            if(pool_tmp && (!up.requires_grad || du!=up.grad))release_grad_buf(du);
        });
    }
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
    if(a.rows!=b.rows || a.cols!=b.cols)return binary_broadcast(a,b,0);
    auto& y=output(a.rows,a.cols,a.requires_grad||b.requires_grad);
    int n=a.size();
    ops.dispatch("add_bf",256,{divup(n,256)},a.data,b.data,y.data,n);
    if(y.requires_grad) {
        vjp.emplace_back([this,&a,&b,&y,n] {
            if(!written.count(y.grad))return;
            for(auto x:{&a,&b}) {
                if(!x->requires_grad)continue;
                if(written.insert(ensure_grad(*x)).second)graph.move(x->grad,y.grad,2ull*n);
                else accumulate(x->grad,y.grad,n);
            }
        });
    }
    return y;
}

Tensor& Tape::sub(Tensor& a,Tensor& b) {
    return binary_broadcast(a,b,1);
}

Tensor& Tape::mul(Tensor& a,Tensor& b) {
    return binary_broadcast(a,b,2);
}

Tensor& Tape::mlp(Tensor& x,Tensor& gate,Tensor& up,Tensor& down) {
    check(x);check(gate);check(up);check(down);
    int m=x.rows,k=x.cols,n=gate.rows;
    if(gate.cols!=k || up.cols!=k || up.rows!=n || down.cols!=n)
        throw std::invalid_argument("Invalid gated MLP dimensions");
    if(!options.eval_only && m%64==0 && n%64==0 && k%32==0 && m>=256 && n>=256 && k>=384 &&
       std::max({m,k,n})<=65536 && int64_t(m)*n<(1<<30) &&
       int64_t(m)*k<(1<<30) && int64_t(n)*k<(1<<30)) {
        if(!silu_table) {
            silu_table=owned_array<float>(3*65536);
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
                ensure_grad(y);ensure_grad(g);ensure_grad(u);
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
        g.born_vjp_index=int(vjp.size());
        record_linear(x,gate,g);
        u.born_vjp_index=int(vjp.size());
        record_linear(x,up,u);
        y.born_vjp_index=int(vjp.size());
        activation(g,u,y,true);
        return linear(y,down);
    }
    auto& g=linear(x,gate);
    auto& u=linear(x,up);
    return linear(swiglu(g,u),down);
}

Tensor& Tape::checkpoint(Tensor& x,const std::function<Tensor&(Tensor&)>& segment) {
    return checkpoint(std::vector<Tensor*>{&x},[&x,segment]() -> Tensor& {return segment(x);});
}

Tensor& Tape::checkpoint(const std::vector<Tensor*>& segment_inputs,const std::function<Tensor&()>& segment) {
    if(!segment || segment_inputs.empty())
        throw std::invalid_argument("Invalid checkpoint segment or inputs");
    for(Tensor* in:segment_inputs) {
        if(!in)throw std::invalid_argument("Null tensor input to checkpoint");
        check(*in);
    }
    if(ckpt_mode_!=CheckpointMode::None)
        throw std::logic_error("Nested checkpoint() is not supported");

    // Flush any pending cross-op fusion before entering the shared checkpoint arena.
    graph.flush();

    auto captured=std::make_shared<std::vector<void*>>();
    std::vector<std::function<void()>> saved_vjp;
    saved_vjp.swap(vjp);
    auto saved_norms=norm_inputs;
    auto saved_ranges_len=ranges.size();
    auto saved_aux_len=auxiliary.size();
    uint64_t saved_rng_salt=rng_salt_;

    ckpt_mode_=CheckpointMode::ForwardCapture;
    ckpt_capture_=captured.get();
    ckpt_cursor_=0;
    Tensor* inner_out=nullptr;
    try {
        inner_out=&segment();
        graph.flush();
    } catch(...) {
        ckpt_mode_=CheckpointMode::None;
        ckpt_capture_=nullptr;
        rng_salt_=saved_rng_salt;
        vjp.swap(saved_vjp);
        throw;
    }
    ckpt_mode_=CheckpointMode::None;
    ckpt_capture_=nullptr;
    // Discard forward-capture VJPs and norm folding state; recompute pass builds fresh VJPs.
    vjp.swap(saved_vjp);
    norm_inputs=saved_norms;

    bool any_grad=!options.eval_only && inner_out->requires_grad;
    auto& outer_y=output(inner_out->rows,inner_out->cols,any_grad);
    graph.move(outer_y.data,inner_out->data,size_t(inner_out->size())*2);

    if(any_grad) {
        vjp.emplace_back([this,segment,captured,&outer_y,saved_ranges_len,saved_aux_len,saved_rng_salt] {
            if(!written.count(outer_y.grad))return;
            graph.materialize();
            graph.flush_tn();
            graph.flush();

            std::vector<std::function<void()>> outer_vjp;
            outer_vjp.swap(vjp);
            auto outer_norms=norm_inputs;
            size_t ranges_before=ranges.size();
            size_t aux_before=auxiliary.size();
            uint64_t outer_rng_salt=rng_salt_;
            rng_salt_=saved_rng_salt;

            ckpt_mode_=CheckpointMode::RecomputeBackward;
            ckpt_replay_=captured.get();
            ckpt_cursor_=0;
            size_t slots_before=ckpt_slots_.size();

            Tensor& recomputed=segment();
            rng_salt_=outer_rng_salt;
            graph.flush();
            // Do not duplicate ID range checks or auxiliary loss pointers during recompute.
            if(ranges.size()>ranges_before)ranges.resize(ranges_before);
            if(auxiliary.size()>aux_before)auxiliary.resize(aux_before);
            (void)saved_ranges_len;
            (void)saved_aux_len;

            if(recomputed.requires_grad && ensure_grad(recomputed)) {
                graph.move(recomputed.grad,outer_y.grad,size_t(outer_y.size())*2);
                written.insert(recomputed.grad);
            }
            for(auto it=vjp.rbegin();it!=vjp.rend();++it)(*it)();

            // Ensure all kernels reading the shared checkpoint arena are emitted before
            // an earlier checkpointed segment reuses the same arena slots.
            graph.materialize();
            graph.flush_tn();
            graph.flush();

            for(void* ptr:*captured)written.erase(ptr);
            for(size_t i=0;i<ckpt_slots_.size();++i) {
                written.erase(ckpt_slots_[i].first);
                if(i>=slots_before)norm_inputs.erase(static_cast<BF16*>(ckpt_slots_[i].first));
            }
            ckpt_mode_=CheckpointMode::None;
            ckpt_replay_=nullptr;
            norm_inputs=std::move(outer_norms);
            vjp.swap(outer_vjp);
        });
    }
    return outer_y;
}

void Tape::compile_forward(Tensor& y) {
    check(y);
    if(rng_counter_)ops.dispatch("advance_rng",16,{1},rng_counter_);
    graph.finish();
    forward_ready=true;
}

void Tape::auxiliary_scale(float value) {
    if(ready || forward_ready || !std::isfinite(value))
        throw std::invalid_argument("Invalid auxiliary scale");
    auxiliary_weight=value;
}

void Tape::setup_accumulation() {
    const auto& params=optimizer.parameters();
    if(params.empty()) {
        accum_scale_=owned_array<float>(1);
        accum_graph_=std::make_unique<Graph>(device);
        accum_graph_->finish();
        apply_graph_=std::make_unique<Graph>(device);
        apply_graph_->finish();
        return;
    }
    accum_buffers_.resize(params.size());
    std::vector<uint64_t> plan;
    for(size_t idx=0;idx<params.size();++idx) {
        const auto& p=params[idx];
        float* abuf=owned_array<float>(p.size());
        device.zero(abuf,size_t(p.size())*sizeof(float));
        accum_buffers_[idx]=abuf;
        for(size_t off=0;off<size_t(p.size());off+=2048) {
            size_t len=std::min<size_t>(2048,size_t(p.size())-off);
            uintptr_t gptr=uintptr_t(p.grad)+off*(p.vector()?4u:2u);
            plan.insert(plan.end(),{gptr,uintptr_t(abuf+off),len,uint64_t(p.vector())});
        }
    }
    uint32_t tiles=uint32_t(plan.size()/4);
    auto* plan_dev=owned_array<uint64_t>(plan.size());
    device.transfer(plan_dev,plan.data(),plan.size()*sizeof(uint64_t));
    accum_scale_=owned_array<float>(1);

    accum_graph_=std::make_unique<Graph>(device);
    Ops(*accum_graph_).dispatch("accum_grads",256,{tiles},plan_dev);
    accum_graph_->finish();

    apply_graph_=std::make_unique<Graph>(device);
    Ops(*apply_graph_).dispatch("finalize_accum_grads",256,{tiles},plan_dev,accum_scale_);
    optimizer.record(*apply_graph_);
    apply_graph_->finish();
}

void Tape::finish(Tensor& y) {
    if(!auxiliary.empty()){
        if(!device.loaded("attention")) {
            const char* dir=std::getenv("AXEL_MODULE_DIR");
            device.load_file("attention",dir?std::string(dir)+"/attention.bin":"build/attention.bin");
        }
        auto values=owned_array<float*>(auxiliary.size());
        device.transfer(values,auxiliary.data(),auxiliary.size()*sizeof(float*));
        graph.emit(device.kernel("attention","aux_mean",16),{1},values,loss,
                   uint32_t(auxiliary.size()),auxiliary_weight);
    }
    if(options.eval_only) {
        graph.finish();
        forward_ready=true;
        has_eval_loss=true;
        return;
    }
    size_t total_poolable_bytes=0;
    for(const auto& t:tensors)
        if(t.poolable_grad && !t.retained_grad)total_poolable_bytes+=t.numel()*sizeof(BF16);
    grad_pool_active_=(total_poolable_bytes>(32ULL<<20));
    optimizer.plan_norm();
    written.insert(ensure_grad(y));
    for(int idx=int(vjp.size())-1;idx>=0;--idx) {
        vjp[idx]();
        recycle_dead_grads(idx);
    }
    for(auto& p:optimizer.parameters())
        if(!written.count(p.grad))
            throw std::logic_error("Parameter does not participate in the loss");
    graph.materialize();
    graph.flush_tn();
    if(rng_counter_)ops.dispatch("advance_rng",16,{1},rng_counter_);
    if(options.grad_accum_steps>1) {
        graph.finish();
        setup_accumulation();
    } else {
        optimizer.record(graph);
        graph.finish();
    }
    ready=true;
}

void Tape::mse(Tensor& y,const float* target) {
    check(y);
    if(!target || (!options.eval_only && !y.requires_grad))
        throw std::invalid_argument("MSE needs labels and trainable output");
    int n=y.size();
    uint32_t blocks=n<=255*1024?1u:std::min(64u,divup(n,16*1024));
    float* partial=owned_array<float>(blocks);
    if(options.eval_only)ops.dispatch("mse_eval",1024,{blocks},y.data,target,partial,n);
    else ops.dispatch("mse",1024,{blocks},y.data,target,ensure_grad(y),partial,n);
    ops.dispatch("mean_loss",1024,{1},partial,loss,blocks,n);
    finish(y);
}

void Tape::token_loss(Tensor& y,const int32_t* labels) {
    check(y);
    if(!labels || (!options.eval_only && !y.requires_grad))
        throw std::invalid_argument("Expected token targets and trainable output");
    ranges.push_back({labels,y.rows,y.cols,true});
    ops.token_loss(y.rows,y.cols,y.data,labels,options.eval_only?nullptr:ensure_grad(y),loss);
    finish(y);
}

void Tape::linear_token_loss(Tensor& hidden,Tensor& weight,const int32_t* labels,int chunk_rows) {
    check(hidden);check(weight);
    if(hidden.cols!=weight.cols)
        throw std::invalid_argument("Incompatible linear_token_loss dimensions");
    if(!labels || chunk_rows<0 || (!options.eval_only && !hidden.requires_grad && !weight.requires_grad))
        throw std::invalid_argument("Expected token targets and trainable hidden/weight");
    int total_rows=hidden.rows, d=hidden.cols, vocab=weight.rows;
    int eff_chunk=chunk_rows;
    if(eff_chunk==0) {
        eff_chunk=std::min<int>(total_rows,std::max<int>(1,int((256ULL<<20)/(size_t(vocab)*sizeof(BF16)))));
        for(int cand:{4096,2048,1024,512,256}) {
            if(cand<=total_rows && int64_t(cand)*vocab<=INT32_MAX &&
               size_t(cand)*size_t(vocab)*sizeof(BF16)<=(384ULL<<20)) {
                eff_chunk=cand;
                break;
            }
        }
    }
    eff_chunk=std::min(total_rows,eff_chunk);
    if(eff_chunk<1 || int64_t(eff_chunk)*vocab>INT32_MAX)
        throw std::invalid_argument("linear_token_loss chunk exceeds INT32_MAX; use smaller chunk_rows");
    if(!device.loaded("vocab")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("vocab",dir?std::string(dir)+"/vocab.bin":"build/vocab.bin");
    }
    ranges.push_back({labels,total_rows,vocab,true});
    float* losses=owned_array<float>(total_rows);
    float* valid_info=owned_array<float>(2);
    ops.dispatch("count_valid_labels",256,{1},labels,valid_info,uint32_t(total_rows),uint32_t(vocab),1u);

    int num_chunks=(total_rows+eff_chunk-1)/eff_chunk;
    uint32_t write_grad=(!options.eval_only && (hidden.requires_grad || weight.requires_grad))?1u:0u;
    if(write_grad && hidden.requires_grad)ensure_grad(hidden);
    if(write_grad && weight.requires_grad)ensure_grad(weight);
    auto chunk_logits=graph.temporary<BF16>(70,size_t(eff_chunk)*vocab);
    BF16* dw_tile=(write_grad && weight.requires_grad && num_chunks>1)
        ?graph.temporary<BF16>(72,size_t(vocab)*d):nullptr;

    for(int c=0;c<num_chunks;++c) {
        int r0=c*eff_chunk, cl=std::min(eff_chunk,total_rows-r0);
        const BF16* h_ptr=hidden.data+size_t(r0)*d;
        ops.mm(Op::NT,cl,d,vocab,h_ptr,weight.data,chunk_logits);
        if(vocab>=23*8192 && vocab%8==0) {
            auto name=vocab>=27*8192?"arc_row_wide_masked":"arc_row_small_masked";
            graph.emit(device.kernel("vocab",name,1024),{uint32_t(cl)},
                       chunk_logits,losses+r0,vocab,labels+r0,valid_info,uint32_t(0),chunk_logits,write_grad);
        } else {
            graph.emit(device.kernel("vocab","arc_row_general",1024),{uint32_t(cl)},
                       chunk_logits,losses+r0,vocab,labels+r0,valid_info,chunk_logits,write_grad);
        }
        if(write_grad) {
            if(hidden.requires_grad)
                ops.mm(Op::NN,cl,vocab,d,chunk_logits,weight.data,hidden.grad+size_t(r0)*d);
            if(weight.requires_grad) {
                if(c==0) {
                    ops.mm(Op::TN,vocab,cl,d,chunk_logits,h_ptr,weight.grad);
                } else {
                    ops.mm(Op::TN,vocab,cl,d,chunk_logits,h_ptr,dw_tile);
                    accumulate(weight.grad,dw_tile,weight.size());
                }
            }
        }
    }
    ops.dispatch("token_mean_masked",64,{1},losses,valid_info,loss,uint32_t(total_rows));
    auto& anchor=output(1,1,!options.eval_only);
    if(!options.eval_only) {
        vjp.emplace_back([this,&hidden,&weight,&anchor] {
            if(!written.count(anchor.grad))return;
            if(hidden.requires_grad)written.insert(hidden.grad);
            if(weight.requires_grad) {
                written.insert(weight.grad);
                if(weight.size()<(1<<25))optimizer.stage_norm(graph,weight.grad,weight.size());
            }
        });
    }
    finish(anchor);
}

void Tape::cross_entropy(Tensor& y,const int32_t* labels) {
    check(y);
    if(!labels || (!options.eval_only && !y.requires_grad))
        throw std::invalid_argument("CE needs labels and trainable output");
    ranges.push_back({labels,y.rows,y.cols,true});
    float* rows=owned_array<float>(y.rows);
    float* valid_info=owned_array<float>(2);
    ops.dispatch("count_valid_labels",256,{1},labels,valid_info,uint32_t(y.rows),uint32_t(y.cols),0u);
    uint32_t write_grad=options.eval_only?0u:1u;
    BF16* grad_arg=options.eval_only?y.data:ensure_grad(y);
    ops.dispatch("classification_masked",256,{uint32_t(y.rows)},
                 y.data,labels,valid_info,grad_arg,rows,uint32_t(y.rows),uint32_t(y.cols),write_grad);
    ops.dispatch("mean_loss_masked",1024,{1},rows,valid_info,loss,uint32_t(y.rows));
    finish(y);
}

void Tape::set_lr(double lr) {
    if(!(lr>=0.0) || !std::isfinite(lr))throw std::invalid_argument("Invalid learning rate override");
    lr_override_=lr;
}

void Tape::clear_lr_override() {
    lr_override_=-1.0;
}

void Tape::feed(Tensor& x,const BF16* data) {
    if(!inputs.count(&x) || !data)throw std::invalid_argument("Invalid input");
    device.transfer(x.data,data,2ull*x.size());
}

void Tape::feed_ids(int32_t* dst,const int32_t* host_src,int count) {
    if(!dst || !host_src || count<1)throw std::invalid_argument("Invalid ID array upload");
    device.transfer(dst,host_src,size_t(count)*sizeof(int32_t));
}

void Tape::validate_ids() {
    // Reject a malformed batch before any weight or optimizer state changes.
    if(ranges.empty())return;
    size_t total_ids=0;
    for(const auto& range:ranges)total_ids+=size_t(range.length);
    if(total_ids>1024 && (ready || forward_ready)) {
        if(!id_check_graph_) {
            bad_id_flag_=owned_array<uint32_t>(1);
            id_check_graph_=std::make_unique<Graph>(device);
            id_check_graph_->clear(bad_id_flag_,sizeof(uint32_t));
            Ops check_ops(*id_check_graph_);
            for(const auto& range:ranges) {
                int min_val=range.allow_negative?INT32_MIN:0;
                uint32_t groups=std::min(64u,divup(uint32_t(range.length),256u));
                check_ops.dispatch("check_id_bounds",256,{groups},
                                   range.ptr,bad_id_flag_,uint32_t(range.length),min_val,range.classes);
            }
            id_check_graph_->finish();
        }
        id_check_graph_->run();
        uint32_t bad=0;
        device.transfer(&bad,bad_id_flag_,sizeof(uint32_t));
        if(bad)throw std::out_of_range("Token or class outside the allowed range");
        return;
    }
    for(const auto& range:ranges){
        id_check.resize(range.length);
        device.transfer(id_check.data(),range.ptr,id_check.size()*sizeof(int32_t));
        for(int id:id_check)
            if((!range.allow_negative && id<0) || id>=range.classes)
                throw std::out_of_range("Token or class outside the allowed range");
    }
}

void Tape::forward() {
    if(!forward_ready && !ready)
        throw std::logic_error("Call compile_forward() or a loss function before forward()");
    if(ready && !options.eval_only && options.grad_accum_steps<=1)
        throw std::logic_error("Use Options::eval_only=true or compile_forward() for pure forward execution");
    validate_ids();
    graph.run();
}

float Tape::eval() {
    if(!forward_ready || !has_eval_loss)
        throw std::logic_error("Construct Tape with Options::eval_only=true and attach a loss before eval()");
    validate_ids();
    graph.run();
    float value=0.f;
    device.transfer(&value,loss,sizeof(float));
    if(!std::isfinite(value))throw std::runtime_error("Nonfinite evaluation loss");
    return value;
}

float Tape::accumulate() {
    if(!ready || options.grad_accum_steps<=1 || !accum_graph_)
        throw std::logic_error("Set Options::grad_accum_steps > 1 before recording to use accumulate()");
    validate_ids();
    graph.run();
    float micro_loss=0.f;
    device.transfer(&micro_loss,loss,sizeof(float));
    if(!std::isfinite(micro_loss))
        throw std::runtime_error("Nonfinite micro-batch loss during gradient accumulation");
    accum_graph_->run();
    accum_loss_sum_+=double(micro_loss);
    ++accum_count_;
    return micro_loss;
}

Metrics Tape::step() {
    if(!ready)throw std::logic_error("Call a loss function to complete the graph");
    validate_ids();
    int next=optimizer.next_step();
    double cur_lr=options.learning_rate(next,lr_override_);
    if(options.grad_accum_steps>1) {
        graph.run();
        float last_loss=0.f;
        device.transfer(&last_loss,loss,sizeof(float));
        if(!std::isfinite(last_loss))
            throw std::runtime_error("Nonfinite micro-batch loss. Discard this tape before resuming training");
        accum_graph_->run();
        double mean_loss=(accum_loss_sum_+double(last_loss))/double(accum_count_+1);
        float inv_count=1.f/float(accum_count_+1);
        device.transfer(accum_scale_,&inv_count,sizeof(float));
        optimizer.prepare(next,lr_override_);
        apply_graph_->run();
        accum_loss_sum_=0.0;
        accum_count_=0;
        Metrics m{next,float(mean_loss),0.f,float(cur_lr)};
        device.transfer(&m.grad_norm,optimizer.norm,4);
        iteration=next;
        if(!std::isfinite(m.loss)||!std::isfinite(m.grad_norm))
            throw std::runtime_error("Nonfinite step. Discard this tape before resuming training");
        return m;
    }
    optimizer.prepare(next,lr_override_);
    graph.run();
    Metrics m{next,0,0,float(cur_lr)};
    device.transfer(&m.loss,loss,4);
    device.transfer(&m.grad_norm,optimizer.norm,4);
    iteration=next;
    if(!std::isfinite(m.loss)||!std::isfinite(m.grad_norm))
        throw std::runtime_error("Nonfinite step. Discard this tape before resuming training");
    return m;
}
} // namespace axel
