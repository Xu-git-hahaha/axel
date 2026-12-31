#pragma once
#include "train.hpp"
#include <functional>
#include <set>
#include <memory>
#include <utility>

namespace axel {

class Tape;
struct Tensor {
    int rows,cols;
    BF16 *data,*grad;
    bool requires_grad;
    const Tape* tape;
    int size() const {return rows*cols;}
};

struct Metrics {
    int step;
    float loss,grad_norm,lr;
};

// Optional BF16 residual addition followed by an optional ReLU.
struct BatchNormPost {
    Tensor* residual=nullptr;
    bool relu=false;
};

// Static reverse-mode graph. The first forward pass records the list once.
// Each step rereads its input buffers, executes backward and updates parameters.
class Tape {
    Device& device;
    Graph graph;
    Ops ops;
    Options options;
    Optimizer optimizer;
    std::deque<Tensor> tensors;
    std::vector<void*> owned_buffers;
    std::vector<std::function<void()>> vjp;
    std::set<void*> written;
    struct IdRange {const int32_t* ptr; int length,classes; bool allow_negative=false;};
    std::vector<IdRange> ranges;
    std::vector<int32_t> id_check;
    std::set<Tensor*> inputs;
    void validate_ids();
    int iteration=0;
    bool ready=false;
    bool forward_ready=false;
    bool has_eval_loss=false;
    double lr_override_=-1.0;
    float *loss;
    std::vector<float*> auxiliary;
    std::map<const uint8_t*,std::pair<int,int>> causal_masks;
    float auxiliary_weight=.01f;

    // Micro-batch gradient accumulation graphs and FP32 accumulation state.
    std::unique_ptr<Graph> accum_graph_;
    std::unique_ptr<Graph> apply_graph_;
    std::vector<float*> accum_buffers_;
    float* accum_scale_=nullptr;
    double accum_loss_sum_=0.0;
    int accum_count_=0;
    void setup_accumulation();

    // Activation checkpointing shared slot pool across checkpointed segments.
    enum class CheckpointMode {None, ForwardCapture, RecomputeBackward};
    CheckpointMode ckpt_mode_=CheckpointMode::None;
    std::vector<std::pair<void*,size_t>> ckpt_slots_;
    std::vector<void*>* ckpt_capture_=nullptr;
    const std::vector<void*>* ckpt_replay_=nullptr;
    size_t ckpt_cursor_=0;
    void* workspace_bytes(size_t bytes);
    template<class T> T* saved_array(size_t n) {
        if(!n || n>std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("Invalid workspace buffer length");
        return static_cast<T*>(workspace_bytes(n*sizeof(T)));
    }
    template<class T> T* owned_array(size_t n) {
        T* p=device.array<T>(n);
        owned_buffers.push_back(p);
        return p;
    }

    Tensor& output(int rows,int cols,bool trainable);
    void check(const Tensor& x) const;
    void finish(Tensor&);
    BF16* destination(Tensor& x);
    void receive(Tensor& x,BF16* term);
    void accumulate(BF16* dst,BF16* term,int n);
    void gradient(Tensor& x,Op op,int k,const BF16* a,const BF16* b);
    void check_scale(const Parameter&,int size) const;
    void sum_columns(const float* terms,float* out,int rows,int h,bool add);
    void activation(Tensor& gate,Tensor& up,Tensor& y,bool fused=false);
    void record_linear(Tensor& x,Tensor& w,Tensor& y);
    Tensor& binary_broadcast(Tensor& a,Tensor& b,int op_code);
    std::pair<Tensor&,Tensor&> project_pair(Tensor& x,Tensor& main,Tensor& side,
                                               std::shared_ptr<bool> folded);
    struct Projection {
        const BF16 *dy=nullptr,*weight=nullptr;
        int width=0;
        BF16* skip=nullptr;
        const BF16 *low=nullptr,*up=nullptr,*delta=nullptr,*branch=nullptr,*side=nullptr;
        int streams=0;
    };
    std::map<BF16*,Projection> norm_inputs;
    struct Injection {
        BF16 *residual,*values,*weights,*out;
        int width;
    } injection{};
    float *silu_table=nullptr;
public:
    Tape(Device& device,Options options={});
    Tape(const Tape&)=delete;
    Tape& operator=(const Tape&)=delete;
    ~Tape();
    Tensor& input(int rows,int cols,bool track_grad=false);
    Tensor& parameter(int rows,int cols,const float* initial,Kind kind=Kind::Linear);
    Parameter& scale(int cols,const float* initial);
    Tensor& rms(Tensor& x,Parameter& weight,int group=0,float eps=1.e-6f,float offset=1.f,
                int heads=1,int sequence=1);
    Tensor& layer_norm(Tensor& x,Parameter& gamma,Parameter& beta,int group=0,float eps=1.e-5f);
    Tensor& group_norm(Tensor& x,int height,int width,int groups,Parameter& gamma,Parameter& beta,
                       float eps=1.e-5f);
    Tensor& gated_rms(Tensor& x,Tensor& gate,Parameter& weight,float eps=1.e-6f);
    Tensor& causal_conv(Tensor& x,Parameter& kernels,int sequence);
    Tensor& delta_rule(Tensor& qkv,Tensor& a,Tensor& b,Parameter& log_rate,Parameter& bias,
                       int sequence,int head_width);
    // The auxiliary object is the mean KL divergence over registered indexers.
    void auxiliary_scale(float factor);
    std::pair<const uint8_t*,const float*> index_mask(Tensor& q,Tensor& k,Tensor& iq,Tensor& ik,
                                                       int sequence,int width,int budget);
    Tensor& attention(Tensor& q,Tensor& k,Tensor& v,const uint8_t* mask,int sequence,int head_width);
    Tensor& flash_attention(Tensor& q,Tensor& k,Tensor& v,int sequence,int head_width,
                            bool causal=true,const uint8_t* mask=nullptr);
    std::pair<Tensor&,Tensor&> split(Tensor& x,int group_width,int left);
    Tensor& concat(Tensor& a,Tensor& b,int axis=1);
    Tensor& concat(const std::vector<Tensor*>& parts,int axis=1);
    Tensor& slice(Tensor& x,int row_offset,int rows,int col_offset,int cols);
    Tensor& transpose(Tensor& x,int batches=1);
    Tensor& permute3d(Tensor& x,int d0,int d1,int d2,int p0,int p1,int p2);
    Tensor& bmm(Tensor& a,Tensor& b,int batches,Op op=Op::NN);
    Tensor& pool(Tensor& x,int factor);
    Tensor& sigmoid_gate(Tensor& value,Tensor& gate);
    Tensor& rotary(Tensor& x,int sequence,int width,int rotated,float base,int stride=1);
    Tensor& view(Tensor& x,int columns);
    Tensor& embedding(Tensor& table,const int32_t* ids,int tokens);
    Tensor& linear(Tensor& x,Tensor& weight);
    // Images are flattened NHWC, convolution filters are [out, kh*kw*(in/groups)].
    Tensor& conv2d(Tensor& x,Tensor& filters,int height,int width,int kernel,int stride=1,int padding=0);
    Tensor& conv2d(Tensor& x,Tensor& filters,int height,int width,int kh,int kw,
                   int sh,int sw,int ph,int pw,int dh=1,int dw=1,int groups=1);
    Tensor& batch_norm(Tensor& x,Parameter& gamma,Parameter& beta,float epsilon=1.e-5f,
                       float* running_mean=nullptr,float* running_var=nullptr,float momentum=.1f,
                       BatchNormPost post={});
    Tensor& relu(Tensor& x);
    Tensor& gelu(Tensor& x,bool approximate=false);
    Tensor& max_pool2d(Tensor& x,int height,int width,int kernel,int stride,int padding=0);
    Tensor& global_average(Tensor& x,int area);
    Tensor& bias(Tensor& x,Parameter& bias);
    Tensor& silu(Tensor& x,float divisor=1.f);
    Tensor& repeat(Tensor& x,int copies);
    Tensor& mix(Tensor& x,Tensor& logits,int streams);
    Tensor& inject(Tensor& residual,Tensor& values,Tensor& logits);
    std::pair<Tensor&,Tensor&> project_pair(Tensor& x,Tensor& main,Tensor& side);
    std::pair<Tensor&,Tensor*> gated(Tensor& x,Tensor& down,Tensor& up,int streams,
                                     Tensor* side=nullptr);
    std::pair<Tensor&,Tensor*> normalized_gate(Tensor& x,Parameter& scale,Tensor& down,Tensor& up,
                                               int streams,Tensor* side=nullptr);
    Tensor& swiglu(Tensor& gate,Tensor& up);
    Tensor& add(Tensor& a,Tensor& b);
    Tensor& sub(Tensor& a,Tensor& b);
    Tensor& mul(Tensor& a,Tensor& b);
    Tensor& scale_by(Tensor& x,float factor);
    Tensor& mlp(Tensor& x,Tensor& gate,Tensor& up,Tensor& down);
    Tensor& checkpoint(Tensor& x,const std::function<Tensor&(Tensor&)>& segment);
    Tensor& checkpoint(const std::vector<Tensor*>& segment_inputs,const std::function<Tensor&()>& segment);
    void compile_forward(Tensor& output);
    void mse(Tensor& prediction,const float* targets);
    void token_loss(Tensor& logits,const int32_t* labels);
    void cross_entropy(Tensor& logits,const int32_t* labels);
    void set_lr(double lr);
    void clear_lr_override();
    void forward();
    float eval();
    float accumulate();
    Metrics step();
    void feed(Tensor& input,const BF16* data);
    auto profile(){return graph.profile();}
    size_t commands() const {return graph.size();}
    const auto& parameters() const {return optimizer.parameters();}
};
} // namespace axel
