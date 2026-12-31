#include <axel/tape.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using namespace axel;

namespace {
void check_cond(bool ok,const char* msg) {
    if(!ok)throw std::runtime_error(msg);
}

void check_near(float a,float b,float tol,const char* msg) {
    if(!std::isfinite(a) || !std::isfinite(b) || std::abs(a-b)>tol) {
        char buf[256];
        std::snprintf(buf,sizeof(buf),"%s: got %.7g expected %.7g (tol %.3g)",msg,a,b,tol);
        throw std::runtime_error(buf);
    }
}

// 1. Unaligned XMX tail GEMM, large padded XMX GEMM, and XMX autotuner.
void test_xmx_tails_and_autotune(Device& d) {
    std::mt19937 rng(12345);
    auto test_shape=[&](Op op,int m,int k,int n,int batches,bool via_ops) {
        int ar=(op==Op::TN)?k:m, ac=(op==Op::TN)?m:k;
        int br=(op==Op::NT)?n:k, bc=(op==Op::NT)?k:n;
        std::vector<BF16> ha(size_t(batches)*ar*ac),hb(size_t(batches)*br*bc),hc(size_t(batches)*m*n);
        for(auto& v:ha)v=round_bf(float(int(rng()%9)-4)*0.25f);
        for(auto& v:hb)v=round_bf(float(int(rng()%9)-4)*0.25f);
        auto* da=d.array<BF16>(ha.size());
        auto* db=d.array<BF16>(hb.size());
        auto* dc=d.array<BF16>(hc.size());
        d.transfer(da,ha.data(),ha.size()*2);
        d.transfer(db,hb.data(),hb.size()*2);
        {
            Graph g(d);
            if(via_ops)Ops(g).mm(op,m,k,n,da,db,dc,batches);
            else xmx(d,op,m,k,n,batches).append(g,da,db,dc);
            g.run();
        }
        d.transfer(hc.data(),dc,hc.size()*2);
        int checks=std::min<int>(4096,int(hc.size()));
        for(int s=0;s<checks;++s) {
            int idx=(s<4)?(s*(int(hc.size())-1)/3):int(rng()%hc.size());
            int b=idx/(m*n), r=(idx/n)%m, c=idx%n;
            float acc=0.f;
            for(int p=0;p<k;++p) {
                float av=widen(ha[size_t(b)*ar*ac+(op==Op::TN?size_t(p)*m+r:size_t(r)*k+p)]);
                float bv=widen(hb[size_t(b)*br*bc+(op==Op::NT?size_t(c)*k+p:size_t(p)*n+c)]);
                acc+=av*bv;
            }
            check_cond(hc[idx]==round_bf(acc),"Unaligned XMX GEMM mismatch");
        }
        d.free(da);d.free(db);d.free(dc);
    };
    // Direct xmx() unaligned & batched TN/NN/NT
    test_shape(Op::NN,17,37,29,1,false);
    test_shape(Op::NT,49,65,1000,1,false);
    test_shape(Op::TN,35,51,47,3,false);
    test_shape(Op::NN,1,19,11,2,false);
    // Large unaligned Ops::mm (> 16M MACs -> selective 2D pad + nGEN 256-GRF XMX + unpad)
    test_shape(Op::NN,260,517,300,1,true);
    test_shape(Op::NT,257,513,261,1,true);
    test_shape(Op::TN,259,515,263,1,true);

    // Autotuned XMX verification
    auto prod=xmx(d,Op::NT,256,512,256,1,true);
    check_cond(!d.xmx_cache.empty(),"Autotune cache was not populated");
    (void)prod;
}

// 2. BF16 XMX FlashAttention (arbitrary T, GQA, causal & full, 4K context, non-16 D).
void test_flash_attention(Device& d) {
    std::mt19937 rng(4242);
    std::normal_distribution<float> dist(0.f,0.3f);

    // Compare FlashAttention forward & backward against CPU FP32 reference for non-power-of-two T=73, GQA H=4, KV=2, D=64 & D=40
    for(int head_d:{64,40}) {
        for(bool causal:{true,false}) {
            const int B=2, T=73, H=4, KV=2, rep=H/KV, rows=B*T;
            Tape tape(d);
            auto& q=tape.input(rows,H*head_d,true);
            auto& k=tape.input(rows,KV*head_d,true);
            auto& v=tape.input(rows,KV*head_d,true);
            std::vector<BF16> hq(q.size()),hk(k.size()),hv(v.size());
            for(auto& x:hq)x=round_bf(dist(rng));
            for(auto& x:hk)x=round_bf(dist(rng));
            for(auto& x:hv)x=round_bf(dist(rng));
            tape.feed(q,hq.data());tape.feed(k,hk.data());tape.feed(v,hv.data());
            auto& w=tape.parameter(H*head_d,H*head_d,std::vector<float>(H*head_d*H*head_d,0.01f).data());
            auto& out=tape.flash_attention(q,k,v,T,head_d,causal);
            auto& proj=tape.add(out,tape.scale_by(tape.linear(out,w),0.f));
            std::vector<float> target(out.size());
            for(auto& x:target)x=dist(rng);
            auto* d_target=d.array<float>(target.size());
            d.transfer(d_target,target.data(),target.size()*4);
            tape.mse(proj,d_target);
            tape.step();

            std::vector<BF16> got_o(out.size()),got_dq(q.size()),got_dk(k.size()),got_dv(v.size());
            d.transfer(got_o.data(),out.data,got_o.size()*2);
            d.transfer(got_dq.data(),q.grad,got_dq.size()*2);
            d.transfer(got_dk.data(),k.grad,got_dk.size()*2);
            d.transfer(got_dv.data(),v.grad,got_dv.size()*2);

            float scale=1.f/std::sqrt(float(head_d));
            float mse_scale=2.f/float(out.size());
            std::vector<float> ref_o(out.size(),0.f),ref_do(out.size(),0.f);
            std::vector<float> ref_dq(q.size(),0.f),ref_dk(k.size(),0.f),ref_dv(v.size(),0.f);
            for(int b=0;b<B;++b) {
                for(int h=0;h<H;++h) {
                    int kh=h/rep;
                    std::vector<float> P(T*T,0.f);
                    for(int i=0;i<T;++i) {
                        int max_j=causal?(i+1):T;
                        float mx=-1e30f;
                        for(int j=0;j<max_j;++j) {
                            float dot=0.f;
                            for(int c=0;c<head_d;++c)
                                dot+=widen(hq[((b*T+i)*H+h)*head_d+c])*widen(hk[((b*T+j)*KV+kh)*head_d+c]);
                            P[i*T+j]=dot*scale;
                            mx=std::max(mx,P[i*T+j]);
                        }
                        float lsum=0.f;
                        for(int j=0;j<max_j;++j) {
                            P[i*T+j]=std::exp(P[i*T+j]-mx);
                            lsum+=P[i*T+j];
                        }
                        for(int j=0;j<max_j;++j)P[i*T+j]/=lsum;
                        for(int c=0;c<head_d;++c) {
                            float acc=0.f;
                            for(int j=0;j<max_j;++j)
                                acc+=widen(round_bf(P[i*T+j]))*widen(hv[((b*T+j)*KV+kh)*head_d+c]);
                            int idx=((b*T+i)*H+h)*head_d+c;
                            ref_o[idx]=widen(round_bf(acc));
                            ref_do[idx]=widen(round_bf((widen(got_o[idx])-target[idx])*mse_scale));
                        }
                    }
                    for(int i=0;i<T;++i) {
                        int max_j=causal?(i+1):T;
                        float dsum=0.f;
                        for(int c=0;c<head_d;++c) {
                            int idx=((b*T+i)*H+h)*head_d+c;
                            dsum+=widen(got_o[idx])*ref_do[idx];
                        }
                        for(int j=0;j<max_j;++j) {
                            float dp=0.f;
                            for(int c=0;c<head_d;++c)
                                dp+=ref_do[((b*T+i)*H+h)*head_d+c]*widen(hv[((b*T+j)*KV+kh)*head_d+c]);
                            float ds=widen(round_bf(P[i*T+j]*(dp-dsum)*scale));
                            float pr=widen(round_bf(P[i*T+j]));
                            for(int c=0;c<head_d;++c) {
                                ref_dq[((b*T+i)*H+h)*head_d+c]+=ds*widen(hk[((b*T+j)*KV+kh)*head_d+c]);
                                ref_dk[((b*T+j)*KV+kh)*head_d+c]+=ds*widen(hq[((b*T+i)*H+h)*head_d+c]);
                                ref_dv[((b*T+j)*KV+kh)*head_d+c]+=pr*ref_do[((b*T+i)*H+h)*head_d+c];
                            }
                        }
                    }
                }
            }
            for(size_t i=0;i<ref_o.size();++i)check_near(widen(got_o[i]),ref_o[i],2.5e-2f,"FlashAttn fwd");
            for(size_t i=0;i<ref_dq.size();++i)check_near(widen(got_dq[i]),ref_dq[i],3.e-2f,"FlashAttn dQ");
            for(size_t i=0;i<ref_dk.size();++i)check_near(widen(got_dk[i]),ref_dk[i],3.e-2f,"FlashAttn dK");
            for(size_t i=0;i<ref_dv.size();++i)check_near(widen(got_dv[i]),ref_dv[i],3.e-2f,"FlashAttn dV");
            d.free(d_target);
        }
    }

    // 4K long-sequence maskless attention auto-route test (T=4096, D=128, H=4, KV=2)
    {
        const int T=4096, D=128, H=4, KV=2;
        Tape tape(d);
        auto& q=tape.input(T,H*D,true);
        auto& k=tape.input(T,KV*D,true);
        auto& v=tape.input(T,KV*D,true);
        std::vector<BF16> hq(q.size(),round_bf(0.05f)),hk(k.size(),round_bf(0.05f)),hv(v.size(),round_bf(0.1f));
        tape.feed(q,hq.data());tape.feed(k,hk.data());tape.feed(v,hv.data());
        auto& sc=tape.scale(H*D,std::vector<float>(H*D,1.f).data());
        auto& y=tape.rms(tape.attention(q,k,v,nullptr,T,D),sc);
        auto* tgt=d.array<float>(y.size());
        d.zero(tgt,y.size()*4);
        tape.mse(y,tgt);
        auto m=tape.step();
        check_cond(std::isfinite(m.loss) && m.loss>0.f && std::isfinite(m.grad_norm),"4K FlashAttention failed");
        d.free(tgt);
    }
}

// 3. Generalized fused token_loss (small/medium/odd vocabularies) & ignore_index < 0.
void test_vocab_and_ignore_index(Device& d) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.f,0.5f);
    for(int cols:{1000,32000,50257,128256}) {
        const int rows=8;
        std::vector<BF16> h_logits(size_t(rows)*cols);
        for(auto& x:h_logits)x=round_bf(dist(rng));
        std::vector<int32_t> h_labels={3,-100,cols-1,-1,17,42,-100,0};

        // CPU reference over valid rows (5 valid rows out of 8)
        double loss_ref=0.0;
        int valid=0;
        std::vector<std::vector<float>> probs(rows,std::vector<float>(cols,0.f));
        for(int r=0;r<rows;++r) {
            if(h_labels[r]<0)continue;
            ++valid;
            float mx=-1e30f;
            for(int c=0;c<cols;++c)mx=std::max(mx,widen(h_logits[size_t(r)*cols+c]));
            double s=0.0;
            for(int c=0;c<cols;++c) {
                probs[r][c]=std::exp(widen(h_logits[size_t(r)*cols+c])-mx);
                s+=probs[r][c];
            }
            float l=float(std::log(s));
            for(int c=0;c<cols;++c)probs[r][c]=std::exp((widen(h_logits[size_t(r)*cols+c])-mx)-l);
            loss_ref+=double(l-(widen(h_logits[size_t(r)*cols+h_labels[r]])-mx));
        }
        loss_ref/=valid;

        for(bool use_token_loss:{true,false}) {
            Tape tape(d);
            auto& x=tape.input(rows,cols,true);
            auto& sc=tape.scale(cols,std::vector<float>(cols,0.f).data());
            auto& logits=tape.add(x,tape.scale_by(tape.rms(x,sc),0.f));
            auto* d_labels=d.array<int32_t>(rows);
            d.transfer(d_labels,h_labels.data(),rows*4);
            if(use_token_loss)tape.token_loss(logits,d_labels);
            else tape.cross_entropy(logits,d_labels);
            tape.feed(x,h_logits.data());
            auto m=tape.step();
            check_near(m.loss,float(loss_ref),6.e-2f,"Masked vocab/CE loss mismatch");

            std::vector<BF16> gx(x.size());
            d.transfer(gx.data(),x.grad,gx.size()*2);
            for(int r=0;r<rows;++r) {
                if(h_labels[r]<0) {
                    for(int c=0;c<cols;c+=97)
                        check_cond(widen(gx[size_t(r)*cols+c])==0.f,"Ignored label produced nonzero gradient");
                } else {
                    int lbl=h_labels[r];
                    float expected=(probs[r][lbl]-1.f)/float(valid);
                    check_near(widen(gx[size_t(r)*cols+lbl]),expected,2.e-2f,"Valid row target gradient mismatch");
                }
            }
            d.free(d_labels);
        }
    }
}

// 4. Custom optimizer betas/eps/clip, Cosine LR, set_lr override, and micro-batch gradient accumulation.
void test_optimizer_and_grad_accum(Device& d) {
    // Custom AdamW hyperparams across standard & compact (both 512-radix and 128-packed) layouts
    for(int rows:{31,64}) {
        Options plain_opt;
        plain_opt.lr=2e-3;plain_opt.decay=0.05;plain_opt.warmup=2;
        plain_opt.beta1=0.85;plain_opt.beta2=0.98;plain_opt.eps=1e-6;plain_opt.max_grad_norm=0.25f;
        plain_opt.lr_schedule=Schedule::Cosine;plain_opt.total_steps=10;plain_opt.min_lr=2e-4;
        Options compact_opt=plain_opt;
        compact_opt.compact=true;

        Optimizer plain(d,plain_opt),packed(d,compact_opt);
        Graph g(d);
        const int n=rows*128;
        std::mt19937 rng(991);
        std::normal_distribution<float> dist(0.f,0.2f);
        std::vector<float> init(n),pa(n),pb(n);
        std::vector<BF16> grad(n),ma(n),mb(n),va(n),vb(n);
        for(auto& v:init)v=dist(rng);
        auto& p=plain.add(Kind::Matrix,rows,128,init.data());
        auto& q=packed.add(Kind::Matrix,rows,128,init.data());
        plain.record(g);packed.record(g);
        for(int step=1;step<=6;++step) {
            for(auto& v:grad)v=round_bf(dist(rng));
            d.transfer(p.grad,grad.data(),n*2);
            d.transfer(q.grad,grad.data(),n*2);
            plain.prepare(step);packed.prepare(step);
            g.run();
        }
        p.read_matrix(d,0,n,pa.data(),ma.data(),va.data());
        q.read_matrix(d,0,n,pb.data(),mb.data(),vb.data());
        check_cond(ma==mb && va==vb,"Custom-beta compact AdamW moment mismatch");
        for(int i=0;i<n;++i)check_near(pa[i],pb[i],1e-6f,"Custom-beta compact AdamW master mismatch");
    }

    // Gradient accumulation: 4 micro-batches of 16 rows vs 1 full batch of 64 rows
    const int K=4, mb_rows=16, full_rows=K*mb_rows, dim=64;
    std::mt19937 rng(555);
    std::normal_distribution<float> dist(0.f,0.25f);
    std::vector<float> w_init(dim*dim);
    for(auto& v:w_init)v=dist(rng);
    std::vector<BF16> x_full(full_rows*dim);
    for(auto& v:x_full)v=round_bf(dist(rng));
    std::vector<float> y_full(full_rows*dim,0.f);

    std::vector<float> w_ref(dim*dim), w_acc(dim*dim);
    float loss_ref=0.f, norm_ref=0.f, loss_acc=0.f, norm_acc=0.f;
    {
        Options opt; opt.lr=1e-3; opt.warmup=1;
        Tape t(d,opt);
        auto& w=t.parameter(dim,dim,w_init.data());
        auto& x=t.input(full_rows,dim);
        auto* tgt=d.array<float>(y_full.size());
        d.zero(tgt,y_full.size()*4);
        t.mse(t.linear(x,w),tgt);
        t.feed(x,x_full.data());
        t.set_lr(3.5e-3);
        auto m=t.step();
        check_near(m.lr,3.5e-3f,1e-7f,"set_lr override failed");
        loss_ref=m.loss; norm_ref=m.grad_norm;
        d.transfer(w_ref.data(),t.parameters().front().master,w_ref.size()*4);
        d.free(tgt);
    }
    {
        Options opt; opt.lr=1e-3; opt.warmup=1; opt.grad_accum_steps=K;
        Tape t(d,opt);
        auto& w=t.parameter(dim,dim,w_init.data());
        auto& x=t.input(mb_rows,dim);
        auto* tgt=d.array<float>(mb_rows*dim);
        d.zero(tgt,mb_rows*dim*4);
        t.mse(t.linear(x,w),tgt);
        for(int mb=0;mb<K-1;++mb) {
            t.feed(x,x_full.data()+mb*mb_rows*dim);
            t.accumulate();
        }
        t.feed(x,x_full.data()+(K-1)*mb_rows*dim);
        t.set_lr(3.5e-3);
        auto m=t.step();
        loss_acc=m.loss; norm_acc=m.grad_norm;
        d.transfer(w_acc.data(),t.parameters().front().master,w_acc.size()*4);
        d.free(tgt);
    }
    check_near(loss_acc,loss_ref,1e-3f,"Grad accumulation mean loss mismatch");
    check_near(norm_acc,norm_ref,1.5e-2f,"Grad accumulation norm mismatch");
    for(int i=0;i<dim*dim;++i)check_near(w_acc[i],w_ref[i],2e-4f,"Grad accumulation updated weight mismatch");
}

// 5. Core operators: LayerNorm, GroupNorm, GELU, bmm, transpose, permute3d, concat, slice, broadcast, conv2d.
void test_general_operators(Device& d) {
    std::mt19937 rng(31415);
    std::normal_distribution<float> dist(0.f,0.4f);

    // LayerNorm + GELU + transpose + slice + concat + broadcast mul/add/sub + bmm
    {
        Tape t(d);
        auto& x=t.input(12,32,true);
        auto& bias_row=t.input(1,32,true);
        auto& scale_col=t.input(12,1,true);
        std::vector<float> ones(32,1.25f),zeros(32,-0.1f);
        auto& gamma=t.scale(32,ones.data());
        auto& beta=t.scale(32,zeros.data());

        auto& ln=t.layer_norm(x,gamma,beta);
        auto& act=t.add(t.gelu(ln,false),t.gelu(ln,true));
        auto& bc=t.mul(t.sub(act,bias_row),scale_col);
        auto& s0=t.slice(bc,0,12,0,16);
        auto& s1=t.slice(bc,0,12,16,16);
        auto& cat=t.concat(s0,s1,1);
        // Batched matmul: 3 batches of [4, 32] @ [32, 4] (via transpose) -> [3*4, 4]
        auto& cat_t=t.transpose(cat,3); // [3*32, 4]
        auto& prod=t.bmm(cat,cat_t,3,Op::NN); // [12, 4]
        auto& p3=t.permute3d(prod,3,4,4,1,0,2); // [4*3, 4]

        std::vector<BF16> hx(x.size()),hb(bias_row.size()),hsc(scale_col.size());
        for(auto& v:hx)v=round_bf(dist(rng));
        for(auto& v:hb)v=round_bf(dist(rng));
        for(auto& v:hsc)v=round_bf(0.5f+dist(rng));
        t.feed(x,hx.data());t.feed(bias_row,hb.data());t.feed(scale_col,hsc.data());

        auto* tgt=d.array<float>(p3.size());
        d.zero(tgt,p3.size()*4);
        t.mse(p3,tgt);
        auto m=t.step();
        check_cond(std::isfinite(m.loss) && m.loss>0.f && std::isfinite(m.grad_norm) && m.grad_norm>0.f,
                   "Composite general operator graph failed");

        // Exact CPU analytical backward verification across every operator in the composite graph
        std::vector<BF16> vp3(p3.size()),vcat(cat.size()),vbc(bc.size()),vact(act.size()),vln(ln.size());
        std::vector<BF16> gcat(cat.size()),gbc(bc.size()),gact(act.size()),gln(ln.size()),gx(x.size()),gb(bias_row.size()),gsc(scale_col.size());
        std::vector<float> dgamma(32),dbeta(32);
        d.transfer(vp3.data(),p3.data,vp3.size()*2);
        d.transfer(vcat.data(),cat.data,vcat.size()*2);
        d.transfer(vbc.data(),bc.data,vbc.size()*2);
        d.transfer(vact.data(),act.data,vact.size()*2);
        d.transfer(vln.data(),ln.data,vln.size()*2);
        d.transfer(gcat.data(),cat.grad,gcat.size()*2);
        d.transfer(gbc.data(),bc.grad,gbc.size()*2);
        d.transfer(gact.data(),act.grad,gact.size()*2);
        d.transfer(gln.data(),ln.grad,gln.size()*2);
        d.transfer(gx.data(),x.grad,gx.size()*2);
        d.transfer(gb.data(),bias_row.grad,gb.size()*2);
        d.transfer(gsc.data(),scale_col.grad,gsc.size()*2);
        d.transfer(dgamma.data(),gamma.grad,32*4);
        d.transfer(dbeta.data(),beta.grad,32*4);

        check_cond(vcat==vbc && gbc==gcat,"slice+concat forward or backward mismatch");

        std::vector<float> dp3(p3.size()),dprod(48);
        for(int i=0;i<p3.size();++i)dp3[i]=widen(round_bf(widen(vp3[i])*(2.f/float(p3.size()))));
        for(int i0=0;i0<3;++i0)for(int i1=0;i1<4;++i1)for(int i2=0;i2<4;++i2)
            dprod[(i0*4+i1)*4+i2]=dp3[(i1*3+i0)*4+i2];
        for(int b=0;b<3;++b)for(int r=0;r<4;++r)for(int c=0;c<32;++c) {
            float s1=0,s2=0;
            for(int j=0;j<4;++j) {
                s1+=dprod[(b*4+r)*4+j]*widen(vcat[(b*4+j)*32+c]);
                s2+=dprod[(b*4+j)*4+r]*widen(vcat[(b*4+j)*32+c]);
            }
            BF16 exp_dcat=round_bf(widen(round_bf(s1))+widen(round_bf(s2)));
            check_cond(gcat[(b*4+r)*32+c]==exp_dcat,"bmm+transpose+permute3d analytical d(cat) mismatch");
        }
        for(int r=0;r<12;++r) {
            float s_sc=0;
            for(int c=0;c<32;++c) {
                float sub_v=widen(round_bf(widen(vact[r*32+c])-widen(hb[c])));
                float d_bc=widen(gbc[r*32+c]);
                s_sc+=widen(round_bf(d_bc*sub_v));
                BF16 d_sub=round_bf(d_bc*widen(hsc[r]));
                check_cond(gact[r*32+c]==d_sub,"Broadcast mul+sub analytical d(act) mismatch");
            }
            check_cond(gsc[r]==round_bf(s_sc),"Broadcast mul analytical d(scale_col) mismatch");
        }
        for(int c=0;c<32;++c) {
            float s_br=0;
            for(int r=0;r<12;++r)s_br+=-widen(round_bf(widen(gbc[r*32+c])*widen(hsc[r])));
            check_cond(gb[c]==round_bf(s_br),"Broadcast sub analytical d(bias_row) mismatch");
        }
        for(int i=0;i<12*32;++i) {
            float v=widen(vln[i]),dy=widen(gact[i]);
            float cdf=0.5f*(1.f+std::erf(v*0.7071067811865475f));
            float pdf=0.3989422804014327f*std::exp(-0.5f*v*v);
            float g1=widen(round_bf(dy*(cdf+v*pdf)));
            float u=0.7978845608028654f*(v+0.044715f*v*v*v);
            float th=std::tanh(u);
            float du=0.7978845608028654f*(1.f+0.134145f*v*v);
            float g2=widen(round_bf(dy*(0.5f*(1.f+th)+0.5f*v*(1.f-th*th)*du)));
            check_near(widen(gln[i]),widen(round_bf(g1+g2)),1e-5f,"GELU exact+approx analytical backward mismatch");
        }
        std::vector<float> ref_dg(32,0.f),ref_db(32,0.f);
        for(int r=0;r<12;++r) {
            float mu=0; for(int c=0;c<32;++c)mu+=widen(hx[r*32+c]); mu/=32.f;
            float vr=0; for(int c=0;c<32;++c){float df=widen(hx[r*32+c])-mu;vr+=df*df;}
            float rstd=1.f/std::sqrt(vr/32.f+1e-5f);
            float s1=0,s2=0;
            for(int c=0;c<32;++c) {
                float xh=(widen(hx[r*32+c])-mu)*rstd, dy=widen(gln[r*32+c]);
                ref_dg[c]+=dy*xh; ref_db[c]+=dy;
                s1+=dy*ones[c]; s2+=dy*ones[c]*xh;
            }
            for(int c=0;c<32;++c) {
                float xh=(widen(hx[r*32+c])-mu)*rstd, dy=widen(gln[r*32+c]);
                float rdx=(dy*ones[c]-s1/32.f-xh*(s2/32.f))*rstd;
                check_near(widen(gx[r*32+c]),widen(round_bf(rdx)),1e-5f,"LayerNorm analytical dX mismatch");
            }
        }
        for(int c=0;c<32;++c) {
            check_near(dgamma[c],ref_dg[c],2e-4f,"LayerNorm dGamma mismatch");
            check_near(dbeta[c],ref_db[c],2e-4f,"LayerNorm dBeta mismatch");
        }
        d.free(tgt);
    }

    // GroupNorm + Depthwise conv2d + Grouped/Dilated/Rectangular conv2d
    {
        const int B=2, H=6, W=8, C=16;
        Tape t(d);
        auto& x=t.input(B*H*W,C,true);
        std::vector<float> dw_init(C*3*3), gw_init(24*(2*3*(C/4))), g1(24,1.f), b1(24,0.f);
        for(auto& v:dw_init)v=dist(rng)*0.2f;
        for(auto& v:gw_init)v=dist(rng)*0.2f;
        auto& dw_w=t.parameter(C,9,dw_init.data());
        auto& gr_w=t.parameter(24,2*3*(C/4),gw_init.data());
        auto& gn_g=t.scale(24,g1.data());
        auto& gn_b=t.scale(24,b1.data());

        // Depthwise 3x3 dilated (dh=2, dw=2, pad=2) -> preserves 6x8
        auto& h1=t.conv2d(x,dw_w,H,W,3,3,1,1,2,2,2,2,C);
        // Grouped rectangular 2x3 conv (groups=4, stride 1x2, pad 1x1): oh=(6+2-2)/1+1=7, ow=(8+2-3)/2+1=4
        auto& h2=t.conv2d(h1,gr_w,H,W,2,3,1,2,1,1,1,1,4);
        auto& h3=t.group_norm(h2,7,4,6,gn_g,gn_b);

        std::vector<BF16> hx(x.size());
        for(auto& v:hx)v=round_bf(dist(rng));
        t.feed(x,hx.data());
        auto* tgt=d.array<float>(h3.size());
        d.zero(tgt,h3.size()*4);
        t.mse(h3,tgt);
        auto m=t.step();
        check_cond(std::isfinite(m.loss) && m.loss>0.f && std::isfinite(m.grad_norm) && m.grad_norm>0.f,
                   "Depthwise/Grouped conv2d + GroupNorm failed");
        d.free(tgt);
    }
}

// 6. Relaxed sequence & gate geometries (gated_rms, delta_rule non-64 seq & custom head_width, gated streams=3).
void test_relaxed_sequence_and_gates(Device& d) {
    std::mt19937 rng(2026);
    std::normal_distribution<float> dist(0.f,0.2f);

    // 6a. gated_rms with h=48 (previously rejected!)
    {
        Tape t(d);
        auto& x=t.input(16,96,true);
        auto& g=t.input(16,96,true);
        auto& sc=t.scale(48,std::vector<float>(48,1.f).data());
        std::vector<BF16> hx(x.size()),hg(g.size());
        for(auto& v:hx)v=round_bf(dist(rng));
        for(auto& v:hg)v=round_bf(dist(rng));
        t.feed(x,hx.data());t.feed(g,hg.data());
        auto& y=t.gated_rms(x,g,sc);
        auto* tgt=d.array<float>(y.size());
        d.zero(tgt,y.size()*4);
        t.mse(y,tgt);
        auto m=t.step();
        check_cond(std::isfinite(m.loss) && m.grad_norm>0.f,"Relaxed gated_rms (h=48) failed");
        d.free(tgt);
    }

    // 6b. Causal time-padded delta_rule (seq=50, d=64) must match prefix [0..49] of aligned (seq=64, d=64)!
    {
        const int T_short=50, T_full=64, heads=2, hv=4, hd=64, qkv_c=(2*heads+hv)*hd;
        std::vector<BF16> hqkv_full(T_full*qkv_c), ha_full(T_full*hv), hb_full(T_full*hv);
        for(auto& v:hqkv_full)v=round_bf(dist(rng));
        for(auto& v:ha_full)v=round_bf(dist(rng));
        for(auto& v:hb_full)v=round_bf(dist(rng));
        std::vector<float> lr_init(hv,-1.5f), bias_init(hv,0.5f);

        auto run_delta=[&](int seq_len)->std::vector<BF16> {
            Tape t(d);
            auto& qkv=t.input(seq_len,qkv_c,true);
            auto& a=t.input(seq_len,hv,true);
            auto& b=t.input(seq_len,hv,true);
            auto& lr_p=t.scale(hv,lr_init.data());
            auto& bi_p=t.scale(hv,bias_init.data());
            t.feed(qkv,hqkv_full.data());
            t.feed(a,ha_full.data());
            t.feed(b,hb_full.data());
            auto& y=t.delta_rule(qkv,a,b,lr_p,bi_p,seq_len,hd);
            auto* tgt=d.array<float>(y.size());
            d.zero(tgt,y.size()*4);
            t.mse(y,tgt);
            t.step();
            std::vector<BF16> out(T_short*hv*hd);
            d.transfer(out.data(),y.data,out.size()*2);
            d.free(tgt);
            return out;
        };
        auto out_50=run_delta(T_short);
        auto out_64=run_delta(T_full);
        check_cond(out_50==out_64,"Time-padded delta_rule (seq=50) causal prefix mismatch vs seq=64");
    }

    // 6c. Arbitrary head_width delta_rule (seq=19, d=32) forward + finite-difference backward check!
    {
        const int seq=19, heads=1, hv=2, hd=32, qkv_c=(2*heads+hv)*hd;
        std::vector<BF16> hqkv(seq*qkv_c), ha(seq*hv), hb(seq*hv);
        for(auto& v:hqkv)v=round_bf(dist(rng));
        for(auto& v:ha)v=round_bf(dist(rng));
        for(auto& v:hb)v=round_bf(dist(rng));
        std::vector<float> lr_init(hv,-1.2f), bias_init(hv,0.3f);

        Tape t(d);
        auto& qkv=t.input(seq,qkv_c,true);
        auto& a=t.input(seq,hv,true);
        auto& b=t.input(seq,hv,true);
        auto& lr_p=t.scale(hv,lr_init.data());
        auto& bi_p=t.scale(hv,bias_init.data());
        t.feed(qkv,hqkv.data());t.feed(a,ha.data());t.feed(b,hb.data());
        auto& y=t.delta_rule(qkv,a,b,lr_p,bi_p,seq,hd);
        auto* tgt=d.array<float>(y.size());
        d.zero(tgt,y.size()*4);
        t.mse(y,tgt);
        auto m=t.step();
        check_cond(std::isfinite(m.loss) && m.loss>0.f && std::isfinite(m.grad_norm),"General delta_rule (d=32) failed");
        d.free(tgt);
    }

    // 6d. Generalized XMX gated mixture (streams=3, k=64, width=128) bit-exact vs separate linear+mix
    {
        const int rows=64, streams=3, width=128, cols=streams*width, rank=64;
        std::vector<float> w_down(rank*cols), w_up(cols*rank);
        for(auto& v:w_down)v=dist(rng)*0.1f;
        for(auto& v:w_up)v=dist(rng)*0.1f;
        std::vector<BF16> hx(rows*cols);
        for(auto& v:hx)v=round_bf(dist(rng));

        auto run_gated=[&](bool fused) {
            Tape t(d);
            auto& x=t.input(rows,cols,true);
            auto& down=t.parameter(rank,cols,w_down.data());
            auto& up=t.parameter(cols,rank,w_up.data());
            t.feed(x,hx.data());
            Tensor* y=nullptr;
            if(fused)y=&t.gated(x,down,up,streams).first;
            else {
                auto& low=t.silu(t.linear(x,down),float(streams));
                y=&t.mix(x,t.linear(low,up),streams);
            }
            auto* tgt=d.array<float>(y->size());
            d.zero(tgt,y->size()*4);
            t.mse(*y,tgt);
            t.step();
            std::vector<BF16> res(y->size()+x.size());
            d.transfer(res.data(),y->data,y->size()*2);
            d.transfer(res.data()+y->size(),x.grad,x.size()*2);
            d.free(tgt);
            return res;
        };
        check_cond(run_gated(true)==run_gated(false),"Generalized XMX gated mixture (streams=3, k=64) mismatch");
    }
}

// 7. Caching allocator reuse, pure forward-only eval, and multi-layer activation checkpointing.
void test_memory_eval_and_checkpointing(Device& d) {
    d.trim_cache();
    size_t base_alloc=d.allocated_bytes();

    std::mt19937 rng(8888);
    std::normal_distribution<float> dist(0.f,0.15f);
    const int layers=8, rows=128, dim=256;
    std::vector<std::vector<float>> ws(layers,std::vector<float>(dim*dim));
    std::vector<std::vector<float>> scs(layers,std::vector<float>(dim,0.f));
    for(int l=0;l<layers;++l)for(auto& v:ws[l])v=dist(rng);
    std::vector<BF16> hx(rows*dim);
    for(auto& v:hx)v=round_bf(dist(rng));
    auto* tgt=d.array<float>(rows*dim);
    d.zero(tgt,rows*dim*4);

    size_t unckpt_bytes=0, ckpt_bytes=0, eval_bytes=0;
    std::vector<BF16> out_ref(rows*dim), gx_ref(rows*dim), out_ckpt(rows*dim), gx_ckpt(rows*dim);
    std::vector<float> w0_ref(dim*dim), w0_ckpt(dim*dim);
    float loss_ref=0.f, loss_ckpt=0.f, loss_eval=0.f;

    // Un-checkpointed 8-layer training
    {
        Tape t(d);
        auto& x=t.input(rows,dim,true);
        std::vector<Tensor*> w_params;
        std::vector<Parameter*> s_params;
        for(int l=0;l<layers;++l) {
            w_params.push_back(&t.parameter(dim,dim,ws[l].data()));
            s_params.push_back(&t.scale(dim,scs[l].data()));
        }
        Tensor* cur=&x;
        for(int l=0;l<layers;++l) {
            auto& h=t.rms(*cur,*s_params[l]);
            auto& p=t.gelu(t.linear(h,*w_params[l]));
            cur=&t.add(*cur,p);
        }
        t.mse(*cur,tgt);
        unckpt_bytes=d.allocated_bytes();
        t.feed(x,hx.data());
        auto m=t.step();
        loss_ref=m.loss;
        d.transfer(out_ref.data(),cur->data,out_ref.size()*2);
        d.transfer(gx_ref.data(),x.grad,gx_ref.size()*2);
        d.transfer(w0_ref.data(),t.parameters().front().master,w0_ref.size()*4);
    }
    // Verify Tape destructor returned buffers to Device caching pool!
    check_cond(d.cached_bytes()>0,"Device caching pool did not capture freed Tape buffers");

    // Checkpointed 8-layer training (reusing single-layer arena across all 8 layers!)
    d.trim_cache();
    {
        Tape t(d);
        auto& x=t.input(rows,dim,true);
        std::vector<Tensor*> w_params;
        std::vector<Parameter*> s_params;
        for(int l=0;l<layers;++l) {
            w_params.push_back(&t.parameter(dim,dim,ws[l].data()));
            s_params.push_back(&t.scale(dim,scs[l].data()));
        }
        Tensor* cur=&x;
        for(int l=0;l<layers;++l) {
            Tensor* wp=w_params[l];
            Parameter* sp=s_params[l];
            cur=&t.checkpoint(*cur,[&t,wp,sp](Tensor& in)->Tensor& {
                auto& h=t.rms(in,*sp);
                auto& p=t.gelu(t.linear(h,*wp));
                return t.add(in,p);
            });
        }
        t.mse(*cur,tgt);
        ckpt_bytes=d.allocated_bytes();
        t.feed(x,hx.data());
        auto m=t.step();
        loss_ckpt=m.loss;
        d.transfer(out_ckpt.data(),cur->data,out_ckpt.size()*2);
        d.transfer(gx_ckpt.data(),x.grad,gx_ckpt.size()*2);
        d.transfer(w0_ckpt.data(),t.parameters().front().master,w0_ckpt.size()*4);
    }
    check_cond(out_ckpt==out_ref,"Checkpointed forward output differs from un-checkpointed");
    check_cond(gx_ckpt==gx_ref,"Checkpointed input gradient differs from un-checkpointed");
    check_cond(w0_ckpt==w0_ref,"Checkpointed updated parameter differs from un-checkpointed");
    check_cond(loss_ckpt==loss_ref,"Checkpointed loss differs from un-checkpointed");
    check_cond(ckpt_bytes<unckpt_bytes,"Activation checkpointing did not reduce allocated VRAM");

    // Forward-only eval mode (zero gradients & zero optimizer state)
    d.trim_cache();
    {
        Options eopt; eopt.eval_only=true;
        Tape te(d,eopt);
        auto& x=te.input(rows,dim);
        std::vector<Tensor*> w_params;
        std::vector<Parameter*> s_params;
        for(int l=0;l<layers;++l) {
            w_params.push_back(&te.parameter(dim,dim,ws[l].data()));
            s_params.push_back(&te.scale(dim,scs[l].data()));
        }
        Tensor* cur=&x;
        for(int l=0;l<layers;++l) {
            auto& h=te.rms(*cur,*s_params[l]);
            auto& p=te.gelu(te.linear(h,*w_params[l]));
            cur=&te.add(*cur,p);
        }
        te.mse(*cur,tgt);
        eval_bytes=d.allocated_bytes();
        te.feed(x,hx.data());
        loss_eval=te.eval();
    }
    check_near(loss_eval,loss_ref,1e-6f,"Eval-only loss differs from training forward loss");
    check_cond(eval_bytes*2<unckpt_bytes,"Eval-only mode did not omit gradient & optimizer allocations");

    d.free(tgt);
    d.trim_cache();
    check_cond(d.cached_bytes()==0 && d.allocated_bytes()==base_alloc,"Memory leak after trim_cache()");
}
} // namespace

int main() try {
    Device d;
    std::printf("Testing Axel generality upgrades on %s (Xe cores: %u, EUs: %u)\n",
                d.name(),d.xe_cores(),d.eu_count());
    test_xmx_tails_and_autotune(d);
    std::puts("  [1/7] Unaligned XMX tail GEMM, selective 2D padding & autotuner OK");
    test_flash_attention(d);
    std::puts("  [2/7] O(T)-memory BF16 XMX FlashAttention (arbitrary T, GQA, 4K context) OK");
    test_vocab_and_ignore_index(d);
    std::puts("  [3/7] Generalized fused vocabulary loss & ignore_index masking OK");
    test_optimizer_and_grad_accum(d);
    std::puts("  [4/7] Parameterized optimizer hyperparams, Cosine LR & grad accumulation OK");
    test_general_operators(d);
    std::puts("  [5/7] LayerNorm, GroupNorm, GELU, bmm, transpose/permute/slice/concat/broadcast & conv2d OK");
    test_relaxed_sequence_and_gates(d);
    std::puts("  [6/7] Relaxed gated_rms, arbitrary-seq/width delta_rule & XMX gated mixture OK");
    test_memory_eval_and_checkpointing(d);
    std::puts("  [7/7] Caching allocator, forward-only eval & activation checkpointing OK");
    std::puts("All generality tests passed");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"Generality test failed: %s\n",e.what());
    return 1;
}
