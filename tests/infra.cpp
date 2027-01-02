#include <axel/tape.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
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

// 1. Ultra-deep K >= 65536 Split-K, dynamic Split-K, and unbound gated mixture.
void test_gated_and_deep_split_k(Device& d) {
    std::mt19937 rng(2027);
    // Ultra-deep K = 65600 (>= 65536, non-Qwen4 shape) via Ops::mm general K-slab Split-K.
    {
        const int M=16, K=65600, N=32;
        std::vector<BF16> ha(size_t(M)*K),hb(size_t(K)*N),hc(size_t(M)*N);
        for(auto& v:ha)v=round_bf(float(int(rng()%5)-2)*0.125f);
        for(auto& v:hb)v=round_bf(float(int(rng()%5)-2)*0.125f);
        auto* da=d.array<BF16>(ha.size());
        auto* db=d.array<BF16>(hb.size());
        auto* dc=d.array<BF16>(hc.size());
        d.transfer(da,ha.data(),ha.size()*2);
        d.transfer(db,hb.data(),hb.size()*2);
        {
            Graph g(d);
            Ops(g).mm(Op::NN,M,K,N,da,db,dc,1);
            g.run();
        }
        d.transfer(hc.data(),dc,hc.size()*2);
        for(int r=0;r<M;r+=5) {
            for(int c=0;c<N;c+=7) {
                float acc=0.f;
                for(int k=0;k<K;++k)
                    acc+=widen(ha[size_t(r)*K+k])*widen(hb[size_t(k)*N+c]);
                check_near(widen(hc[r*N+c]),acc,0.25f,"Ultra-deep K>=65536 Split-K mismatch");
            }
        }
        d.free(da);d.free(db);d.free(dc);
    }

    // Dynamic hardware-aware Split-K on uncalibrated deep-K 2D & narrow shapes.
    for(auto [op,m,k,n]:std::vector<std::tuple<Op,int,int,int>>{
        {Op::NT,128,4096,128},{Op::TN,128,4096,128},{Op::NT,8,3072,128},{Op::TN,8,3072,128}}) {
        int ar=(op==Op::TN)?k:m, ac=(op==Op::TN)?m:k;
        int br=(op==Op::NT)?n:k, bc=(op==Op::NT)?k:n;
        std::vector<BF16> ha(size_t(ar)*ac),hb(size_t(br)*bc),hc(size_t(m)*n);
        for(auto& v:ha)v=round_bf(float(int(rng()%7)-3)*0.125f);
        for(auto& v:hb)v=round_bf(float(int(rng()%7)-3)*0.125f);
        auto* da=d.array<BF16>(ha.size());
        auto* db=d.array<BF16>(hb.size());
        auto* dc=d.array<BF16>(hc.size());
        d.transfer(da,ha.data(),ha.size()*2);
        d.transfer(db,hb.data(),hb.size()*2);
        {
            Graph g(d);
            Ops(g).mm(op,m,k,n,da,db,dc,1);
            g.run();
        }
        d.transfer(hc.data(),dc,hc.size()*2);
        for(int idx=0;idx<m*n;idx+=19) {
            int r=idx/n,c=idx%n;
            float acc=0.f;
            for(int p=0;p<k;++p) {
                float av=widen(ha[op==Op::TN?size_t(p)*m+r:size_t(r)*k+p]);
                float bv=widen(hb[op==Op::NT?size_t(c)*k+p:size_t(p)*n+c]);
                acc+=av*bv;
            }
            check_near(widen(hc[idx]),acc,0.15f,"Dynamic Split-K contraction mismatch");
        }
        d.free(da);d.free(db);d.free(dc);
    }

    // Unbound Tape::gated: 3-stream unaligned 128-thread XMX path AND 4-stream non-1536 nGEN path.
    for(auto [rows,width,k,streams]:std::vector<std::tuple<int,int,int,int>>{
        {77,96,48,3},{256,2048,64,4}}) {
        std::normal_distribution<float> dist(0.f,0.2f);
        std::vector<BF16> hx(size_t(rows)*streams*width);
        std::vector<float> hdown(size_t(k)*streams*width),hup(size_t(streams)*width*k),ht(size_t(rows)*width);
        for(auto& v:hx)v=round_bf(dist(rng));
        for(auto& v:hdown)v=dist(rng);
        for(auto& v:hup)v=dist(rng);
        for(auto& v:ht)v=dist(rng);
        auto* dt=d.array<float>(ht.size());
        d.transfer(dt,ht.data(),ht.size()*4);

        Tape t1(d), t2(d);
        auto& x1=t1.input(rows,streams*width,true);
        auto& dn1=t1.parameter(k,streams*width,hdown.data());
        auto& up1=t1.parameter(streams*width,k,hup.data());
        t1.feed(x1,hx.data());
        auto [y1,b1]=t1.gated(x1,dn1,up1,streams);
        (void)b1;
        t1.mse(y1,dt);
        auto m1=t1.step();

        auto& x2=t2.input(rows,streams*width,true);
        auto& dn2=t2.parameter(k,streams*width,hdown.data());
        auto& up2=t2.parameter(streams*width,k,hup.data());
        t2.feed(x2,hx.data());
        auto& low2=t2.linear(x2,dn2);
        auto& wide2=t2.linear(low2,up2);
        auto& y2=t2.mix(x2,wide2,streams);
        t2.mse(y2,dt);
        auto m2=t2.step();

        check_near(m1.loss,m2.loss,1e-2f,"Unbound gated forward loss mismatch");
        check_near(m1.grad_norm,m2.grad_norm,3e-2f,"Unbound gated backward grad_norm mismatch");
        d.free(dt);
    }
}

// 2. Unlocked Tape::index_mask (non-pow2 T, d%32!=0, w%32!=0, f=3, and 4K T=4096).
void test_unlocked_index_mask(Device& d) {
    std::mt19937 rng(31337);
    std::normal_distribution<float> dist(0.f,0.25f);
    for(auto [T,D,W,F,budget]:std::vector<std::tuple<int,int,int,int,int>>{
        {192,48,24,3,21},{4096,64,32,8,64}}) {
        const int H=4,KV=2,IH=2,rows=T;
        Tape tape(d);
        auto& q=tape.input(rows,H*D,false);
        auto& k=tape.input(rows,KV*D,false);
        auto& iq=tape.input(rows,IH*W,true);
        auto& ik=tape.input(rows/F,W,true);
        auto& dummy_w=tape.parameter(H*D,H*D,std::vector<float>(H*D*H*D,0.01f).data());
        std::vector<BF16> hq(q.size()),hk(k.size()),hiq(iq.size()),hik(ik.size());
        for(auto& v:hq)v=round_bf(dist(rng));
        for(auto& v:hk)v=round_bf(dist(rng));
        for(auto& v:hiq)v=round_bf(dist(rng));
        for(auto& v:hik)v=round_bf(dist(rng));
        tape.feed(q,hq.data());tape.feed(k,hk.data());
        tape.feed(iq,hiq.data());tape.feed(ik,hik.data());

        auto [mask,kl]=tape.index_mask(q,k,iq,ik,T,D,budget);
        auto& out=tape.linear(q,dummy_w);
        std::vector<float> tgt(out.size(),0.f);
        auto* dtgt=d.array<float>(tgt.size());
        d.transfer(dtgt,tgt.data(),tgt.size()*4);
        tape.mse(out,dtgt);
        auto m=tape.step();
        check_cond(std::isfinite(m.loss) && std::isfinite(m.grad_norm),"Nonfinite index_mask step");

        float kl_val=0.f;
        d.transfer(&kl_val,kl,4);
        check_cond(std::isfinite(kl_val) && kl_val>=0.f,"Invalid index_mask KL divergence");

        // Verify causal mask and budget constraint on sampled rows.
        std::vector<uint8_t> hmask(size_t(T)*T);
        d.transfer(hmask.data(),mask,hmask.size());
        for(int r:{0,T/3,T-1}) {
            int active=0;
            for(int c=0;c<T;++c) {
                if(c>r)check_cond(hmask[size_t(r)*T+c]==0,"Future key unmasked in index_mask");
                active+=(hmask[size_t(r)*T+c]!=0);
            }
            int expected_active=std::min(((r+1)/F)*F,budget)+((r+1)%F);
            check_cond(active==expected_active,"index_mask budget violated");
        }
        d.free(dtgt);
    }
}

// 3. 2D-padded nGEN DeltaBlock (D=48, D=96) + Varlen Sequence Packing (doc_ids & pos_ids RoPE).
void test_delta_ngen_padding_and_varlen(Device& d) {
    std::mt19937 rng(777);
    std::normal_distribution<float> dist(0.f,0.2f);

    // Arbitrary head_width = 48 & 96, non-64 sequence = 70 -> 2D-padded nGEN DeltaBlock vs CPU recurrence.
    for(int D:{48,96}) {
        const int B=1,T=70,H=2,HV=4,rows=B*T,qkv_cols=(2*H+HV)*D;
        std::vector<BF16> hqkv(rows*qkv_cols),ha(rows*HV),hb(rows*HV);
        for(auto& v:hqkv)v=round_bf(dist(rng));
        for(auto& v:ha)v=round_bf(dist(rng));
        for(auto& v:hb)v=round_bf(dist(rng));
        std::vector<float> hlog(HV,-1.2f),hbias(HV,0.1f),htgt(rows*HV*D);
        for(auto& v:htgt)v=dist(rng);
        auto* dtgt=d.array<float>(htgt.size());
        d.transfer(dtgt,htgt.data(),htgt.size()*4);

        Tape tape(d);
        auto& qkv=tape.input(rows,qkv_cols,true);
        auto& a=tape.input(rows,HV,true);
        auto& b=tape.input(rows,HV,true);
        auto& lr=tape.scale(HV,hlog.data());
        auto& bs=tape.scale(HV,hbias.data());
        tape.feed(qkv,hqkv.data());tape.feed(a,ha.data());tape.feed(b,hb.data());
        auto& y=tape.delta_rule(qkv,a,b,lr,bs,T,D);
        tape.mse(y,dtgt);
        auto met=tape.step();
        check_cond(std::isfinite(met.loss) && met.grad_norm>0.f,"Nonfinite 2D-padded nGEN delta_rule");

        std::vector<BF16> got_y(y.size());
        d.transfer(got_y.data(),y.data,got_y.size()*2);
        // Compare against exact CPU causal delta recurrence.
        const int rep=HV/H;
        const float q_scale=1.f/std::sqrt(float(D));
        for(int vh=0;vh<HV;++vh) {
            int qkh=vh/rep;
            std::vector<float> S(D*D,0.f);
            float rate=std::exp(hlog[vh]);
            for(int t=0;t<T;++t) {
                float av=widen(ha[t*HV+vh])+hbias[vh];
                float softplus=av>20.f?av:std::log1p(std::exp(av));
                float g=std::exp(-rate*softplus);
                float bv=1.f/(1.f+std::exp(-widen(hb[t*HV+vh])));
                std::vector<float> qv(D),kv(D),vv(D);
                float qn=1e-6f,kn=1e-6f;
                for(int c=0;c<D;++c) {
                    qv[c]=widen(hqkv[t*qkv_cols+qkh*D+c]);
                    kv[c]=widen(hqkv[t*qkv_cols+(H+qkh)*D+c]);
                    vv[c]=widen(hqkv[t*qkv_cols+(2*H+vh)*D+c]);
                    qn+=qv[c]*qv[c]; kn+=kv[c]*kv[c];
                }
                float qr=q_scale/std::sqrt(qn), kr=1.f/std::sqrt(kn);
                for(int c=0;c<D;++c){qv[c]*=qr;kv[c]*=kr;}
                for(float& s:S)s*=g;
                for(int j=0;j<D;++j) {
                    float sk=0.f;
                    for(int i=0;i<D;++i)sk+=S[i*D+j]*kv[i];
                    float delta=bv*(vv[j]-sk);
                    for(int i=0;i<D;++i)S[i*D+j]+=kv[i]*delta;
                }
                for(int j=0;j<D;++j) {
                    float out_j=0.f;
                    for(int i=0;i<D;++i)out_j+=S[i*D+j]*qv[i];
                    check_near(widen(got_y[(t*HV+vh)*D+j]),out_j,3.5e-2f,"2D-padded nGEN DeltaBlock forward mismatch");
                }
            }
        }
        d.free(dtgt);
    }

    // Varlen sequence packing: 2 packed documents [len=19, len=29] == separate single-doc runs!
    const int L0=19, L1=29, T=L0+L1, H=2, D=32, C=H*D;
    std::vector<int32_t> hdocs(T),hpos(T),hpos0(L0),hpos1(L1);
    for(int i=0;i<T;++i) {
        hdocs[i]=(i<L0)?0:1;
        hpos[i]=(i<L0)?i:(i-L0);
    }
    std::iota(hpos0.begin(),hpos0.end(),0);
    std::iota(hpos1.begin(),hpos1.end(),0);
    auto *ddocs=d.array<int32_t>(T),*dpos=d.array<int32_t>(T);
    auto *dpos0=d.array<int32_t>(L0),*dpos1=d.array<int32_t>(L1);
    d.transfer(ddocs,hdocs.data(),T*4);d.transfer(dpos,hpos.data(),T*4);
    d.transfer(dpos0,hpos0.data(),L0*4);d.transfer(dpos1,hpos1.data(),L1*4);

    std::vector<BF16> hx(T*C),hqkv(T*3*C),ha(T*H),hb(T*H);
    for(auto& v:hx)v=round_bf(dist(rng));
    for(auto& v:hqkv)v=round_bf(dist(rng));
    for(auto& v:ha)v=round_bf(dist(rng));
    for(auto& v:hb)v=round_bf(dist(rng));
    std::vector<float> hkern(4*C),hlr(H,-0.8f),hbs(H,0.05f),htgt(T*C);
    for(auto& v:hkern)v=dist(rng);
    for(auto& v:htgt)v=dist(rng);
    auto *dtgt=d.array<float>(T*C),*dtgt0=d.array<float>(L0*C),*dtgt1=d.array<float>(L1*C);
    d.transfer(dtgt,htgt.data(),T*C*4);
    d.transfer(dtgt0,htgt.data(),L0*C*4);
    d.transfer(dtgt1,htgt.data()+L0*C,L1*C*4);

    // Packed graph (causal_conv + dynamic pos_ids rotary + flash_attention + delta_rule with doc_ids)
    Tape tp(d);
    auto& xp=tp.input(T,C,true);
    auto& qkvp=tp.input(T,3*C,true);
    auto& ap=tp.input(T,H,true);
    auto& bp=tp.input(T,H,true);
    auto& kp=tp.scale(4*C,hkern.data());
    auto& lrp=tp.scale(H,hlr.data());
    auto& bsp=tp.scale(H,hbs.data());
    tp.feed(xp,hx.data());tp.feed(qkvp,hqkv.data());tp.feed(ap,ha.data());tp.feed(bp,hb.data());
    auto& conv_p=tp.causal_conv(xp,kp,T,ddocs);
    auto& rot_p=tp.rotary(conv_p,dpos,D,D,10000.f);
    auto& fa_p=tp.flash_attention(rot_p,rot_p,rot_p,T,D,true,nullptr,ddocs);
    auto& dr_p=tp.delta_rule(qkvp,ap,bp,lrp,bsp,T,D,ddocs);
    auto& out_p=tp.add(fa_p,dr_p);
    tp.mse(out_p,dtgt);
    tp.step();
    std::vector<BF16> yp(T*C),dxp(T*C);
    d.transfer(yp.data(),out_p.data,yp.size()*2);
    d.transfer(dxp.data(),xp.grad,dxp.size()*2);

    // Separate unpacked runs for doc 0 and doc 1
    auto run_single=[&](int len,int off,const int32_t* pos_dev,const float* tgt_dev,
                        std::vector<BF16>& y_out,std::vector<BF16>& dx_out) {
        Tape ts(d);
        auto& xs=ts.input(len,C,true);
        auto& qkvs=ts.input(len,3*C,true);
        auto& as=ts.input(len,H,true);
        auto& bs=ts.input(len,H,true);
        auto& ks=ts.scale(4*C,hkern.data());
        auto& lrs=ts.scale(H,hlr.data());
        auto& bss=ts.scale(H,hbs.data());
        ts.feed(xs,hx.data()+off*C);
        ts.feed(qkvs,hqkv.data()+off*3*C);
        ts.feed(as,ha.data()+off*H);
        ts.feed(bs,hb.data()+off*H);
        auto& conv_s=ts.causal_conv(xs,ks,len);
        auto& rot_s=ts.rotary(conv_s,pos_dev,D,D,10000.f);
        auto& fa_s=ts.flash_attention(rot_s,rot_s,rot_s,len,D,true);
        auto& dr_s=ts.delta_rule(qkvs,as,bs,lrs,bss,len,D);
        auto& out_s=ts.add(fa_s,dr_s);
        ts.mse(out_s,tgt_dev);
        ts.step();
        y_out.resize(len*C); dx_out.resize(len*C);
        d.transfer(y_out.data(),out_s.data,y_out.size()*2);
        d.transfer(dx_out.data(),xs.grad,dx_out.size()*2);
    };
    std::vector<BF16> y0,dx0,y1,dx1;
    run_single(L0,0,dpos0,dtgt0,y0,dx0);
    run_single(L1,L0,dpos1,dtgt1,y1,dx1);

    for(int i=0;i<L0*C;++i) {
        check_near(widen(yp[i]),widen(y0[i]),1e-2f,"Varlen packed doc 0 forward leakage");
        // MSE backward scales by 1/T vs 1/L0 -> ratio L0/T.
        check_near(widen(dxp[i]),widen(dx0[i])*(float(L0)/float(T)),2e-2f,"Varlen packed doc 0 backward leakage");
    }
    for(int i=0;i<L1*C;++i) {
        check_near(widen(yp[L0*C+i]),widen(y1[i]),1e-2f,"Varlen packed doc 1 forward leakage");
        check_near(widen(dxp[L0*C+i]),widen(dx1[i])*(float(L1)/float(T)),2e-2f,"Varlen packed doc 1 backward leakage");
    }
    d.free(ddocs);d.free(dpos);d.free(dpos0);d.free(dpos1);
    d.free(dtgt);d.free(dtgt0);d.free(dtgt1);
}

// 4. Shared Optimizer across multi-shape training + eval Tapes, Parameter I/O & Parameterless Tape.
void test_shared_optimizer_and_param_io(Device& d) {
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.f,0.15f);
    Options train_opts;
    train_opts.lr=1e-2;
    train_opts.warmup=0;
    train_opts.compact=true; // Also tests compact radix/128-tile read_floats/write_floats!

    const int D=128;
    std::vector<float> w_init(D*D),s_init(D,1.f);
    for(auto& v:w_init)v=dist(rng);

    Tape tape16(d,train_opts);
    auto& x16=tape16.input(16,D);
    auto& w16=tape16.parameter(D,D,w_init.data());
    auto& sc=tape16.scale(D,s_init.data());
    Parameter& wp=tape16.parameter_entry(w16);

    std::vector<BF16> hx32(32*D);
    std::vector<float> htarget32(32*D);
    for(int i=0;i<32*D;++i) {
        float val=dist(rng);
        hx32[i]=round_bf(val);
        htarget32[i]=0.5f*val;
    }
    auto *dt16=d.array<float>(16*D),*dt32=d.array<float>(32*D),*dt5=d.array<float>(5*D);
    d.transfer(dt16,htarget32.data(),16*D*4);
    d.transfer(dt32,htarget32.data(),32*D*4);
    d.transfer(dt5,htarget32.data(),5*D*4);

    tape16.feed(x16,hx32.data());
    tape16.mse(tape16.linear(tape16.rms(x16,sc),w16),dt16);

    // Second training Tape (32 rows) and third eval_only Tape (5 rows) sharing live GPU weights!
    Tape tape32(d,tape16.shared_optimizer(),train_opts);
    auto& x32=tape32.input(32,D);
    auto& w32=tape32.bind(wp);
    tape32.feed(x32,hx32.data());
    tape32.mse(tape32.linear(tape32.rms(x32,sc),w32),dt32);

    Options eval_opts;
    eval_opts.eval_only=true;
    Tape tape_val(d,tape16.shared_optimizer(),eval_opts);
    auto& x5=tape_val.input(5,D);
    auto& w5=tape_val.bind(wp);
    tape_val.feed(x5,hx32.data());
    tape_val.mse(tape_val.linear(tape_val.rms(x5,sc),w5),dt5);

    float loss_before=tape_val.eval();
    auto m1=tape16.step();
    auto m2=tape32.step();
    auto m3=tape16.step();
    auto m4=tape32.step();
    float loss_after=tape_val.eval();
    check_cond(m1.step==1 && m2.step==2 && m3.step==3 && m4.step==4,"Shared optimizer step counter mismatch");
    check_cond(loss_after<loss_before,"Shared optimizer training did not reduce live eval_tape loss");

    // Parameter::read_floats / write_floats round-trip on compact matrix & vector parameter.
    std::vector<float> snap_w(D*D),snap_s(D);
    wp.read_floats(d,snap_w.data());
    sc.read_floats(d,snap_s.data());
    tape16.step();
    float loss_perturbed=tape_val.eval();
    (void)loss_perturbed;
    wp.write_floats(d,snap_w.data());
    sc.write_floats(d,snap_s.data());
    check_near(tape_val.eval(),loss_after,1e-5f,"Parameter::write_floats did not restore live eval loss");

    // Parameterless pure input-grad Tape.
    {
        Tape pure(d);
        auto& xin=pure.input(8,16,true);
        std::vector<BF16> hxin(128,round_bf(1.5f));
        std::vector<float> hzero(128,0.5f);
        auto* dzero=d.array<float>(128);
        d.transfer(dzero,hzero.data(),128*4);
        pure.feed(xin,hxin.data());
        pure.mse(pure.scale_by(xin,2.f),dzero);
        auto mp=pure.step();
        check_near(mp.loss,6.25f,1e-3f,"Parameterless Tape loss mismatch");
        std::vector<BF16> gxin(128);
        d.transfer(gxin.data(),xin.grad,128*2);
        // d/dx [ mean((2x - 0.5)^2) ] = 4*(2*1.5 - 0.5)/128 = 10/128 = 0.078125
        check_near(widen(gxin[0]),0.078125f,1e-3f,"Parameterless Tape input grad mismatch");
        d.free(dzero);
    }
    d.free(dt16);d.free(dt32);d.free(dt5);
}

// 5. N-D Shape (reshape, 4D permute) & > INT32_MAX chunked linear_token_loss.
void test_nd_shapes_and_chunked_loss(Device& d) {
    std::mt19937 rng(2028);
    std::normal_distribution<float> dist(0.f,0.2f);

    // 4D permute NHWC [2, 5, 7, 12] -> NCHW [2, 12, 5, 7] -> NHWC [2, 5, 7, 12]
    {
        Tape tape(d);
        auto& x=tape.input(2*5*7,12,true);
        auto& x4=tape.reshape(x,{2,5,7,-1});
        check_cond(x4.ndim()==4 && x4.shape==std::vector<int>({2,5,7,12}),"reshape -1 inference failed");
        auto& nchw=tape.permute(x4,{0,3,1,2});
        check_cond(nchw.shape==std::vector<int>({2,12,5,7}),"4D permute output shape mismatch");
        auto& back=tape.permute(nchw,{0,2,3,1});
        check_cond(back.shape==std::vector<int>({2,5,7,12}),"4D inverse permute shape mismatch");
        auto& flat=tape.reshape(back,{70,12});

        std::vector<BF16> hx(70*12);
        std::vector<float> ht(70*12,0.f);
        for(size_t i=0;i<hx.size();++i)hx[i]=round_bf(float(int(i%17)-8)*0.25f);
        auto* dt=d.array<float>(ht.size());
        d.transfer(dt,ht.data(),ht.size()*4);
        tape.feed(x,hx.data());
        tape.mse(flat,dt);
        tape.step();

        std::vector<BF16> hy(70*12),hdx(70*12);
        d.transfer(hy.data(),flat.data,hy.size()*2);
        d.transfer(hdx.data(),x.grad,hdx.size()*2);
        for(size_t i=0;i<hx.size();++i) {
            check_cond(hy[i]==hx[i],"4D permute round-trip value mismatch");
            check_near(widen(hdx[i]),2.f*widen(hx[i])/float(hx.size()),1e-3f,"4D permute backward mismatch");
        }
        d.free(dt);
    }

    // Chunked linear_token_loss vs full linear + token_loss (with ignore_index = -1 and tied embedding).
    {
        const int T=96, D=64, V=512;
        std::vector<float> w_init(V*D);
        for(auto& v:w_init)v=dist(rng);
        std::vector<int32_t> h_in(T),h_lbl(T);
        for(int i=0;i<T;++i) {
            h_in[i]=int(rng()%V);
            h_lbl[i]=(i%7==0)?-1:int(rng()%V);
        }
        auto *d_in=d.array<int32_t>(T),*d_lbl=d.array<int32_t>(T);
        d.transfer(d_in,h_in.data(),T*4);d.transfer(d_lbl,h_lbl.data(),T*4);

        Tape full_t(d), chunk_t(d);
        auto& wf=full_t.parameter(V,D,w_init.data(),Kind::Matrix);
        auto& hf=full_t.embedding(wf,d_in,T);
        full_t.token_loss(full_t.linear(hf,wf),d_lbl);
        auto mf=full_t.step();

        auto& wc=chunk_t.parameter(V,D,w_init.data(),Kind::Matrix);
        auto& hc=chunk_t.embedding(wc,d_in,T);
        chunk_t.linear_token_loss(hc,wc,d_lbl,25); // Unaligned chunk_rows = 25 across 4 chunks!
        auto mc=chunk_t.step();

        check_near(mc.loss,mf.loss,1e-4f,"Chunked linear_token_loss scalar loss mismatch");
        check_near(mc.grad_norm,mf.grad_norm,2e-2f,"Chunked linear_token_loss tied grad_norm mismatch");
        d.free(d_in);d.free(d_lbl);
    }

    // > INT32_MAX virtual logits test: T = 16384, V = 135168 -> T * V = 2,214,592,512 > INT32_MAX!
    {
        const int T=16384, D=64, V=135168;
        check_cond(size_t(T)*size_t(V)>size_t(INT32_MAX),"Virtual logit count must exceed INT32_MAX");
        std::vector<float> w_init(size_t(V)*D);
        for(size_t i=0;i<w_init.size();++i)w_init[i]=float(int(i%11)-5)*0.01f;
        std::vector<BF16> h_hid(size_t(T)*D);
        for(size_t i=0;i<h_hid.size();++i)h_hid[i]=round_bf(float(int(i%9)-4)*0.05f);
        std::vector<int32_t> h_lbl(T);
        for(int i=0;i<T;++i)h_lbl[i]=(i*131)%V;
        auto* d_lbl=d.array<int32_t>(T);
        d.transfer(d_lbl,h_lbl.data(),T*4);

        Tape big(d);
        auto& hid=big.input(T,D,true);
        auto& wt=big.parameter(V,D,w_init.data());
        big.feed(hid,h_hid.data());
        big.linear_token_loss(hid,wt,d_lbl,512); // 512 * 135168 * 2 = 138 MB scratch!
        auto mb=big.step();
        check_cond(std::isfinite(mb.loss) && mb.loss>0.f && std::isfinite(mb.grad_norm) && mb.grad_norm>0.f,
                   "> INT32_MAX chunked linear_token_loss failed");
        d.free(d_lbl);
    }
}

// 6. Frozen BatchNorm (batch = 1 in eval_only AND frozen running stats during fine-tuning).
void test_frozen_batch_norm(Device& d) {
    const int C=16;
    std::vector<float> hgamma(C),hbeta(C),hrm(C),hrv(C);
    for(int c=0;c<C;++c) {
        hgamma[c]=0.8f+0.02f*c;
        hbeta[c]=-0.1f+0.01f*c;
        hrm[c]=0.25f-0.03f*c;
        hrv[c]=1.2f+0.1f*c;
    }
    auto *drm=d.array<float>(C),*drv=d.array<float>(C);
    d.transfer(drm,hrm.data(),C*4);d.transfer(drv,hrv.data(),C*4);

    // batch = 1 (rows = 1) in eval_only mode
    std::vector<BF16> hx1(C),hres1(C);
    std::vector<float> ht1(C,0.f);
    for(int c=0;c<C;++c){hx1[c]=round_bf(0.5f*c-1.f);hres1[c]=round_bf(0.25f);}
    auto* dt1=d.array<float>(C);
    d.transfer(dt1,ht1.data(),C*4);

    Options eval_opts;
    eval_opts.eval_only=true;
    Tape te(d,eval_opts);
    auto& xe=te.input(1,C);
    auto& re=te.input(1,C);
    auto& ge=te.scale(C,hgamma.data());
    auto& be=te.scale(C,hbeta.data());
    te.feed(xe,hx1.data());te.feed(re,hres1.data());
    auto& ye=te.batch_norm(xe,ge,be,1e-5f,drm,drv,0.1f,{&re,true,false});
    te.mse(ye,dt1);
    float eval_loss=te.eval();
    check_cond(std::isfinite(eval_loss),"Frozen eval_only batch=1 BatchNorm failed");

    std::vector<BF16> got_y(C);
    d.transfer(got_y.data(),ye.data,C*2);
    for(int c=0;c<C;++c) {
        float v=(widen(hx1[c])-hrm[c])/std::sqrt(hrv[c]+1e-5f)*hgamma[c]+hbeta[c];
        v=widen(round_bf(v))+widen(hres1[c]);
        v=std::max(0.f,widen(round_bf(v)));
        check_near(widen(got_y[c]),v,1e-2f,"Frozen batch=1 BatchNorm value mismatch");
    }

    // batch = 1 training with post.use_running_stats = true (running stats must NOT mutate!)
    Tape tf(d);
    auto& xf=tf.input(1,C,true);
    auto& rf=tf.input(1,C,true);
    auto& gf=tf.scale(C,hgamma.data());
    auto& bf_p=tf.scale(C,hbeta.data());
    tf.feed(xf,hx1.data());tf.feed(rf,hres1.data());
    auto& yf=tf.batch_norm(xf,gf,bf_p,1e-5f,drm,drv,0.1f,{&rf,true,true});
    tf.mse(yf,dt1);
    auto mf=tf.step();
    check_near(mf.loss,eval_loss,1e-5f,"Frozen fine-tune BatchNorm loss mismatch");
    std::vector<float> rm_after(C),rv_after(C);
    d.transfer(rm_after.data(),drm,C*4);d.transfer(rv_after.data(),drv,C*4);
    for(int c=0;c<C;++c) {
        check_near(rm_after[c],hrm[c],0.f,"Frozen BatchNorm mutated running_mean");
        check_near(rv_after[c],hrv[c],0.f,"Frozen BatchNorm mutated running_var");
    }
    d.free(drm);d.free(drv);d.free(dt1);
}

// 7. O(1)-memory Philox GPU dropout & universal ops (softmax, log_softmax, reduce_*, clamp,
//    masked_fill, where, conv1d, conv_transpose2d, upsample2d).
void test_dropout_and_universal_ops(Device& d) {
    std::mt19937 rng(424242);
    std::normal_distribution<float> dist(0.f,0.4f);

    // Philox GPU dropout: forward/backward mask agreement, step-to-step RNG advance, and checkpoint determinism.
    {
        const int N=1024;
        std::vector<BF16> hx(N,round_bf(1.f));
        std::vector<float> ht(N,0.f);
        auto* dt=d.array<float>(N);
        d.transfer(dt,ht.data(),N*4);

        Tape td(d);
        auto& x=td.input(32,32,true);
        td.feed(x,hx.data());
        auto& y=td.checkpoint(x,[&](Tensor& s)->Tensor& {return td.dropout(s,0.25f,12345ull);});
        td.mse(y,dt);
        td.step();
        std::vector<BF16> y_s1(N),dx_s1(N);
        d.transfer(y_s1.data(),y.data,N*2);
        d.transfer(dx_s1.data(),x.grad,N*2);

        int zeros1=0;
        float scale=1.f/0.75f;
        for(int i=0;i<N;++i) {
            float yv=widen(y_s1[i]), dxv=widen(dx_s1[i]);
            if(yv==0.f) {
                ++zeros1;
                check_near(dxv,0.f,0.f,"Dropout backward nonzero on dropped element");
            } else {
                check_near(yv,widen(round_bf(scale)),1e-3f,"Dropout scale mismatch");
                // dy = 2 * y / N, dx = dy * scale
                float dy_ref=widen(round_bf(2.f*yv/float(N)));
                check_near(dxv,dy_ref*scale,2e-3f,"Checkpointed dropout backward mask mismatch");
            }
        }
        check_cond(zeros1>180 && zeros1<330,"Dropout drop rate outside expected binomial bounds");

        td.step();
        std::vector<BF16> y_s2(N);
        d.transfer(y_s2.data(),y.data,N*2);
        int diffs=0;
        for(int i=0;i<N;++i)diffs+=(y_s1[i]!=y_s2[i]);
        check_cond(diffs>100,"Philox dropout counter did not advance between steps");
        d.free(dt);
    }

    // Softmax, LogSoftmax, ReduceSum/Mean/Max, Clamp, MaskedFill, Where exact analytical CPU reference check.
    {
        const int R=7,C=13,N=R*C;
        std::vector<float> x_f(N),b_f(N),w_sm(N),tgt(R,0.2f);
        for(int i=0;i<N;++i) {
            x_f[i]=widen(round_bf(dist(rng)));
            b_f[i]=widen(round_bf(dist(rng)));
            w_sm[i]=widen(round_bf(0.3f*float((i%7)-3)));
        }
        std::vector<uint8_t> hmask(N),hcond(C);
        for(int i=0;i<N;++i)hmask[i]=(i%5==0)?1:0;
        for(int c=0;c<C;++c)hcond[c]=(c%2==0)?1:0;
        auto *dmask=d.array<uint8_t>(N),*dcond=d.array<uint8_t>(C);
        auto *dtgt=d.array<float>(R);
        d.transfer(dmask,hmask.data(),N);
        d.transfer(dcond,hcond.data(),C);
        d.transfer(dtgt,tgt.data(),R*4);

        Tape t(d);
        auto& x=t.input(R,C,true);
        auto& b=t.input(R,C,true);
        auto& ws=t.input(R,C,false);
        std::vector<BF16> hxb(N),hbb(N),hwb(N);
        for(int i=0;i<N;++i){hxb[i]=round_bf(x_f[i]);hbb[i]=round_bf(b_f[i]);hwb[i]=round_bf(w_sm[i]);}
        t.feed(x,hxb.data());t.feed(b,hbb.data());t.feed(ws,hwb.data());
        auto& c1=t.clamp(x,-0.6f,0.6f);
        auto& mf=t.masked_fill(c1,dmask,-1.f);
        auto& wh=t.where(dcond,mf,b,1,C);
        auto& sm=t.mul(t.softmax(wh),ws);
        auto& lsm=t.mul(t.log_softmax(wh),ws);
        auto& comb=t.add(sm,t.scale_by(lsm,0.25f));
        auto& rsum=t.reduce_sum(comb,1);
        auto& rmean=t.reduce_mean(wh,1);
        auto& rmax=t.reduce_max(wh,1);
        auto& out=t.add(rsum,t.add(rmean,rmax));
        t.mse(out,dtgt);
        auto m=t.step();

        std::vector<BF16> gy(R),gx(N),gb(N);
        d.transfer(gy.data(),out.data,R*2);
        d.transfer(gx.data(),x.grad,N*2);
        d.transfer(gb.data(),b.grad,N*2);

        // Exact analytical CPU FP32 reference for forward & backward.
        std::vector<float> wh_ref(N),dwh_ref(N,0.f);
        for(int r=0;r<R;++r) {
            float mx=-1e30f;
            int argm=0;
            for(int c=0;c<C;++c) {
                int i=r*C+c;
                float cv=std::clamp(x_f[i],-0.6f,0.6f);
                float mv=hmask[i]?widen(round_bf(-1.f)):cv;
                float wv=hcond[c]?mv:b_f[i];
                wh_ref[i]=wv;
                if(wv>mx){mx=wv;argm=c;}
            }
            float z=0.f;
            for(int c=0;c<C;++c)z+=std::exp(wh_ref[r*C+c]-mx);
            float lse=mx+std::log(z);
            float row_rsum=0.f,row_rmean=0.f;
            std::vector<float> p(C);
            for(int c=0;c<C;++c) {
                int i=r*C+c;
                p[c]=std::exp(wh_ref[i]-lse);
                float logp=wh_ref[i]-lse;
                row_rsum+=p[c]*w_sm[i]+0.25f*logp*w_sm[i];
                row_rmean+=wh_ref[i]/float(C);
            }
            float row_out=row_rsum+row_rmean+mx;
            check_near(widen(gy[r]),row_out,2e-2f,"Universal ops forward mismatch");
            float dout=2.f*(row_out-tgt[r])/float(R);
            float dot_sm=0.f,sum_lsm=0.f;
            for(int c=0;c<C;++c) {
                int i=r*C+c;
                dot_sm+=(dout*w_sm[i])*p[c];
                sum_lsm+=(0.25f*dout*w_sm[i]);
            }
            for(int c=0;c<C;++c) {
                int i=r*C+c;
                float d_sm=p[c]*((dout*w_sm[i])-dot_sm);
                float d_lsm=(0.25f*dout*w_sm[i])-p[c]*sum_lsm;
                float d_mean=dout/float(C);
                float d_max=(c==argm)?dout:0.f;
                dwh_ref[i]=d_sm+d_lsm+d_mean+d_max;
                float exp_gb=hcond[c]?0.f:dwh_ref[i];
                float exp_gx=(hcond[c] && !hmask[i] && x_f[i]>=-0.6f && x_f[i]<=0.6f)?dwh_ref[i]:0.f;
                check_near(widen(gb[i]),exp_gb,1.5e-2f,"Universal ops where b-grad mismatch");
                check_near(widen(gx[i]),exp_gx,1.5e-2f,"Universal ops analytical x-grad mismatch");
            }
        }
        (void)m;
        // Also test axis=0 reductions.
        {
            Tape t0(d);
            auto& x0=t0.input(R,C,true);
            t0.feed(x0,hxb.data());
            auto& y0=t0.add(t0.reduce_sum(x0,0),t0.add(t0.reduce_mean(x0,0),t0.reduce_max(x0,0)));
            std::vector<float> t0_tgt(C,0.f);
            auto* dt0=d.array<float>(C);
            d.transfer(dt0,t0_tgt.data(),C*4);
            t0.mse(y0,dt0);
            auto m0=t0.step();
            check_cond(std::isfinite(m0.loss),"axis=0 reductions failed");
            d.free(dt0);
        }
        d.free(dmask);d.free(dcond);d.free(dtgt);
    }

    // conv1d (grouped & dilated), conv_transpose2d (strided & grouped), and upsample2d (nearest & bilinear).
    {
        // conv1d: B=2, L=15, Cin=12, Cout=16, K=3, stride=2, pad=1, dilation=2, groups=4
        Tape tc1(d);
        auto& x1=tc1.input(2*15,12,true);
        std::vector<float> w1(16*3*(12/4),0.1f);
        for(auto& v:w1)v=dist(rng);
        auto& f1=tc1.parameter(16,3*3,w1.data());
        std::vector<BF16> hx1(2*15*12);
        for(auto& v:hx1)v=round_bf(dist(rng));
        tc1.feed(x1,hx1.data());
        auto& y1=tc1.conv1d(x1,f1,15,3,2,1,2,4);
        check_cond(y1.rows==2*7 && y1.cols==16,"conv1d output shape mismatch");
        std::vector<float> tgt1(y1.size(),0.f);
        auto* dt1=d.array<float>(tgt1.size());
        d.transfer(dt1,tgt1.data(),tgt1.size()*4);
        tc1.mse(y1,dt1);
        auto mc1=tc1.step();
        check_cond(std::isfinite(mc1.loss) && mc1.grad_norm>0.f,"conv1d step failed");
        d.free(dt1);

        // conv_transpose2d + upsample2d (bilinear) finite-difference check on small grid.
        const int B=1,H=4,W=4,Cin=4,Cout=4,KH=3,KW=3,G=2;
        std::vector<float> x_init(B*H*W*Cin),w_init(Cin*KH*KW*(Cout/G));
        for(auto& v:x_init)v=dist(rng);
        for(auto& v:w_init)v=dist(rng);
        // oh = (4-1)*2 - 2*1 + 3 + 1 = 8, then upsample2d scale 2x2 -> 16x16
        const int out_elems=B*16*16*Cout;
        std::vector<float> utgt(out_elems);
        for(auto& v:utgt)v=dist(rng);
        auto* dutgt=d.array<float>(out_elems);
        d.transfer(dutgt,utgt.data(),out_elems*4);

        auto run_decoder=[&](const std::vector<float>& xv,std::vector<BF16>* dx_out)->float {
            Options opts;
            opts.eval_only=(dx_out==nullptr);
            Tape t(d,opts);
            auto& x=t.input(B*H*W,Cin,dx_out!=nullptr);
            auto& f=t.parameter(Cin,KH*KW*(Cout/G),w_init.data());
            std::vector<BF16> hxb(xv.size());
            for(size_t i=0;i<xv.size();++i)hxb[i]=round_bf(xv[i]);
            t.feed(x,hxb.data());
            auto& deconv=t.conv_transpose2d(x,f,H,W,KH,KW,2,2,1,1,1,1,G);
            check_cond(deconv.rows==B*8*8 && deconv.cols==Cout,"conv_transpose2d shape mismatch");
            auto& up_bi=t.upsample2d(deconv,8,8,2,2,true,false);
            auto& up_nn=t.upsample2d(deconv,8,8,2,2,false,false);
            auto& sum_u=t.add(up_bi,t.scale_by(up_nn,0.25f));
            t.mse(sum_u,dutgt);
            if(!dx_out)return t.eval();
            auto m=t.step();
            dx_out->resize(xv.size());
            d.transfer(dx_out->data(),x.grad,xv.size()*2);
            return m.loss;
        };
        std::vector<BF16> dx_dec;
        run_decoder(x_init,&dx_dec);
        for(int i=0;i<10;++i) {
            int idx=i*6;
            float eps=0.0625f;
            auto xp=x_init,xm=x_init;
            xp[idx]=widen(round_bf(x_init[idx]+eps));
            xm[idx]=widen(round_bf(x_init[idx]-eps));
            float step=xp[idx]-xm[idx];
            if(step<=0.f)continue;
            float fd=(run_decoder(xp,nullptr)-run_decoder(xm,nullptr))/step;
            check_near(widen(dx_dec[idx]),fd,2.5e-2f,"conv_transpose2d + upsample2d gradient mismatch");
        }
        d.free(dutgt);
    }
}

// 8. v1.2 General Engine Optimizations: spread3_general/gather3_general, >64MB streaming conv2d + 32-plane Split-K,
//    block-sparse FlashAttention tile skipping, auto-chunked linear_token_loss, and GPU check_id_bounds.
void test_v12_general_engine_optimizations(Device& d) {
    std::mt19937 rng(2029);
    std::normal_distribution<float> dist(0.f,0.2f);

    // 8a. Non-power-of-two odd spatial 3x3 conv2d (spread3_general + gather3_general) vs exact CPU FP32 reference.
    {
        const int B=2,H=15,W=21,C=32,Cout=32;
        std::vector<BF16> hx(B*H*W*C);
        std::vector<float> hw(Cout*9*C),htgt(B*H*W*Cout);
        for(auto& v:hx)v=round_bf(dist(rng));
        for(size_t i=0;i<hw.size();++i)hw[i]=widen(round_bf(dist(rng)));
        for(auto& v:htgt)v=dist(rng);
        auto* dtgt=d.array<float>(htgt.size());
        d.transfer(dtgt,htgt.data(),htgt.size()*4);

        Tape t(d);
        auto& x=t.input(B*H*W,C,true);
        auto& f=t.parameter(Cout,9*C,hw.data());
        t.feed(x,hx.data());
        auto& y=t.conv2d(x,f,H,W,3,1,1);
        t.mse(y,dtgt);
        auto m=t.step();
        check_cond(std::isfinite(m.loss) && m.grad_norm>0.f,"spread3_general step failed");

        std::vector<BF16> hy(y.size()),hdx(x.size());
        d.transfer(hy.data(),y.data,hy.size()*2);
        d.transfer(hdx.data(),x.grad,hdx.size()*2);

        std::vector<float> ref_y(y.size(),0.f),ref_dy(y.size(),0.f),ref_dx(x.size(),0.f);
        for(int b=0;b<B;++b)
            for(int r=0;r<H;++r)
                for(int c0=0;c0<W;++c0) {
                    int out_row=(b*H+r)*W+c0;
                    for(int co=0;co<Cout;++co) {
                        float acc=0.f;
                        for(int ki=0;ki<3;++ki)
                            for(int kj=0;kj<3;++kj) {
                                int ir=r+ki-1,ic=c0+kj-1;
                                if(ir>=0 && ir<H && ic>=0 && ic<W) {
                                    int in_row=(b*H+ir)*W+ic;
                                    int tap=ki*3+kj;
                                    for(int ci=0;ci<C;++ci)
                                        acc+=widen(hx[in_row*C+ci])*hw[co*(9*C)+tap*C+ci];
                                }
                            }
                        int oidx=out_row*Cout+co;
                        ref_y[oidx]=acc;
                        ref_dy[oidx]=widen(round_bf(2.f*(widen(round_bf(acc))-htgt[oidx])/float(y.size())));
                    }
                }
        for(int b=0;b<B;++b)
            for(int r=0;r<H;++r)
                for(int c0=0;c0<W;++c0) {
                    int out_row=(b*H+r)*W+c0;
                    for(int co=0;co<Cout;++co) {
                        float g=ref_dy[out_row*Cout+co];
                        for(int ki=0;ki<3;++ki)
                            for(int kj=0;kj<3;++kj) {
                                int ir=r+ki-1,ic=c0+kj-1;
                                if(ir>=0 && ir<H && ic>=0 && ic<W) {
                                    int in_row=(b*H+ir)*W+ic;
                                    int tap=ki*3+kj;
                                    for(int ci=0;ci<C;++ci)
                                        ref_dx[in_row*C+ci]+=g*hw[co*(9*C)+tap*C+ci];
                                }
                            }
                    }
                }
        for(size_t i=0;i<hy.size();i+=19)
            check_near(widen(hy[i]),ref_y[i],2e-2f,"spread3_general forward mismatch");
        for(size_t i=0;i<hdx.size();i+=19)
            check_near(widen(hdx[i]),ref_dx[i],2e-2f,"gather3_general backward mismatch");
        d.free(dtgt);
    }

    // 8b. High-res >64MB zero-persistent-im2col streaming conv2d + 32-plane Split-K & gradient liveness pooling.
    {
        d.trim_cache();
        size_t base_mem=d.allocated_bytes();
        const int B=8,H=112,W=112,C=64; // rows = 100352, pitch = 576 -> 115.6 MB patch matrix (> 64 MB)!
        std::vector<float> hw(C*9*C),hg(C,1.f),hb(C,0.f),htgt(B*H*W*C,0.f);
        for(auto& v:hw)v=dist(rng)*0.1f;
        std::vector<BF16> hx(B*H*W*C);
        for(size_t i=0;i<hx.size();++i)hx[i]=round_bf(float(int(i%13)-6)*0.05f);
        auto* dtgt=d.array<float>(htgt.size());
        d.transfer(dtgt,htgt.data(),htgt.size()*4);

        {
            Tape t(d);
            auto& x=t.input(B*H*W,C,true);
            auto& f1=t.parameter(C,9*C,hw.data());
            auto& f2=t.parameter(C,9*C,hw.data());
            auto& f3=t.parameter(C,9*C,hw.data());
            auto& g1=t.scale(C,hg.data());
            auto& b1=t.scale(C,hb.data());
            t.feed(x,hx.data());
            auto& h1=t.relu(t.conv2d(x,f1,H,W,3,1,1));
            h1.retain_grad();
            auto& h2=t.relu(t.conv2d(h1,f2,H,W,3,1,1));
            auto& h3=t.batch_norm(t.conv2d(h2,f3,H,W,3,1,1),g1,b1,1e-5f,nullptr,nullptr,0.1f,{&h1,true});
            t.mse(h3,dtgt);
            auto m=t.step();
            size_t used_mb=(d.allocated_bytes()-base_mem)/(1024*1024);
            // Without streaming im2col + grad pooling, 3 layers of 115.6 MB data + grad would exceed 800 MB!
            check_cond(std::isfinite(m.loss) && m.grad_norm>0.f && used_mb<500,
                       "High-res streaming conv2d + liveness pool VRAM/convergence check failed");
            check_cond(h1.grad!=nullptr && h2.grad==nullptr,
                       "Tensor::retain_grad() vs pooled intermediate grad contract failed");
        }
        d.free(dtgt);
    }

    // 8c. Block-sparse FlashAttention 3-state tile skipping (non-multiple-of-64 T=160, sparse window mask) vs CPU ref.
    {
        const int T=160,H=4,KV=2,D=64;
        std::vector<BF16> hq(T*H*D),hk(T*KV*D),hv(T*KV*D);
        for(auto& v:hq)v=round_bf(dist(rng));
        for(auto& v:hk)v=round_bf(dist(rng));
        for(auto& v:hv)v=round_bf(dist(rng));
        std::vector<uint8_t> hmask(T*T,0);
        // Local window of 24 + block sink [0..16): leaves majority of 32x32 tiles completely empty (state 0)!
        for(int r=0;r<T;++r)
            for(int c=0;c<=r;++c)
                if(c<16 || r-c<24)hmask[r*T+c]=1;
        std::vector<float> htgt(T*H*D);
        for(auto& v:htgt)v=dist(rng);
        auto* dmask=d.array<uint8_t>(T*T);
        auto* dtgt=d.array<float>(htgt.size());
        d.transfer(dmask,hmask.data(),T*T);
        d.transfer(dtgt,htgt.data(),htgt.size()*4);

        Tape t(d);
        auto& q=t.input(T,H*D,true);
        auto& k=t.input(T,KV*D,true);
        auto& v=t.input(T,KV*D,true);
        t.feed(q,hq.data());t.feed(k,hk.data());t.feed(v,hv.data());
        auto& out=t.flash_attention(q,k,v,T,D,true,dmask);
        t.mse(out,dtgt);
        t.step();

        std::vector<BF16> hout(T*H*D),hdq(T*H*D),hdk(T*KV*D);
        d.transfer(hout.data(),out.data,hout.size()*2);
        d.transfer(hdq.data(),q.grad,hdq.size()*2);
        d.transfer(hdk.data(),k.grad,hdk.size()*2);

        float scale=1.f/std::sqrt(float(D));
        int rep=H/KV;
        std::vector<float> ref_out(T*H*D,0.f),ref_dq(T*H*D,0.f),ref_dk(T*KV*D,0.f),dy(T*H*D);
        for(int r=0;r<T;++r) {
            for(int h=0;h<H;++h) {
                int kvh=h/rep;
                std::vector<float> p(T,0.f);
                float mx=-1e30f;
                for(int c=0;c<=r;++c) {
                    if(!hmask[r*T+c])continue;
                    float dot=0.f;
                    for(int j=0;j<D;++j)dot+=widen(hq[r*H*D+h*D+j])*widen(hk[c*KV*D+kvh*D+j]);
                    p[c]=dot*scale;
                    mx=std::max(mx,p[c]);
                }
                float se=0.f;
                for(int c=0;c<=r;++c)if(hmask[r*T+c]){p[c]=std::exp(p[c]-mx);se+=p[c];}
                for(int c=0;c<=r;++c)if(hmask[r*T+c])p[c]/=se;
                for(int j=0;j<D;++j) {
                    float o=0.f;
                    for(int c=0;c<=r;++c)if(hmask[r*T+c])o+=p[c]*widen(hv[c*KV*D+kvh*D+j]);
                    int idx=r*H*D+h*D+j;
                    ref_out[idx]=o;
                    dy[idx]=widen(round_bf(2.f*(widen(round_bf(o))-htgt[idx])/float(T*H*D)));
                }
                float dsum=0.f;
                for(int j=0;j<D;++j)dsum+=widen(round_bf(ref_out[r*H*D+h*D+j]))*dy[r*H*D+h*D+j];
                for(int c=0;c<=r;++c) {
                    if(!hmask[r*T+c])continue;
                    float dp=0.f;
                    for(int j=0;j<D;++j)dp+=dy[r*H*D+h*D+j]*widen(hv[c*KV*D+kvh*D+j]);
                    float ds=p[c]*(dp-dsum)*scale;
                    for(int j=0;j<D;++j) {
                        ref_dq[r*H*D+h*D+j]+=ds*widen(hk[c*KV*D+kvh*D+j]);
                        ref_dk[c*KV*D+kvh*D+j]+=ds*widen(hq[r*H*D+h*D+j]);
                    }
                }
            }
        }
        for(int i=0;i<T*H*D;i+=17) {
            check_near(widen(hout[i]),ref_out[i],1.5e-2f,"Block-sparse FlashAttention forward mismatch");
            check_near(widen(hdq[i]),ref_dq[i],1.5e-2f,"Block-sparse FlashAttention dQ mismatch");
        }
        for(int i=0;i<T*KV*D;i+=17)
            check_near(widen(hdk[i]),ref_dk[i],1.5e-2f,"Block-sparse FlashAttention dK mismatch");
        d.free(dmask);d.free(dtgt);
    }

    // 8d. Auto-chunked linear_token_loss (default chunk_rows=0), feed_ids, and GPU check_id_bounds (>1024 IDs).
    {
        const int T=2048,D=64,V=384;
        std::vector<float> hw(V*D);
        for(auto& v:hw)v=dist(rng);
        std::vector<int32_t> hin(T),hlbl(T);
        for(int i=0;i<T;++i){hin[i]=i%V;hlbl[i]=(i+1)%V;}
        auto *din=d.array<int32_t>(T),*dlbl=d.array<int32_t>(T);

        Tape t(d);
        auto& w=t.parameter(V,D,hw.data(),Kind::Matrix);
        t.feed_ids(din,hin.data(),T);
        t.feed_ids(dlbl,hlbl.data(),T);
        auto& h=t.embedding(w,din,T);
        t.linear_token_loss(h,w,dlbl); // chunk_rows = 0 auto-selection!
        auto m1=t.step();
        check_cond(std::isfinite(m1.loss) && m1.loss>0.f,"Auto-chunked linear_token_loss failed");

        // Snapshot weights, inject 1 out-of-range ID at index 1999 (>1024 GPU check_id_bounds path), verify rejection!
        std::vector<float> w_before(V*D),w_after(V*D);
        t.parameter_entry(w).read_floats(d,w_before.data());
        hlbl[1999]=V; // invalid class!
        t.feed_ids(dlbl,hlbl.data(),T);
        bool caught=false;
        try { t.step(); } catch(const std::out_of_range&) { caught=true; }
        check_cond(caught,"GPU check_id_bounds failed to reject out-of-range token ID");
        t.parameter_entry(w).read_floats(d,w_after.data());
        check_cond(w_before==w_after,"Rejected malformed batch mutated model weights");
        d.free(din);d.free(dlbl);
    }
}
} // namespace

int main() try {
    Device d;
    for(const char* m:{"core","vocab","delta","attention","vision"})
        d.load_file(m,std::string("build/")+m+".bin");

    std::printf("[1/8] Ultra-deep K>=65536 Split-K, dynamic Split-K & unbound gated...\n");
    test_gated_and_deep_split_k(d);

    std::printf("[2/8] Unlocked index_mask (non-pow2, unaligned d/w, f=3, 4K context)...\n");
    test_unlocked_index_mask(d);

    std::printf("[3/8] 2D-padded nGEN DeltaBlock (D=48/96) & varlen doc_ids + pos_ids RoPE...\n");
    test_delta_ngen_padding_and_varlen(d);

    std::printf("[4/8] Shared Optimizer multi-Tape, Parameter read/write & parameterless Tape...\n");
    test_shared_optimizer_and_param_io(d);

    std::printf("[5/8] N-D Shape (reshape/4D permute) & >INT32_MAX chunked linear_token_loss...\n");
    test_nd_shapes_and_chunked_loss(d);

    std::printf("[6/8] Frozen BatchNorm (batch=1 eval_only & frozen fine-tuning)...\n");
    test_frozen_batch_norm(d);

    std::printf("[7/8] Philox O(1) GPU dropout & universal ops (softmax/reduce/where/conv1d/deconv/upsample)...\n");
    test_dropout_and_universal_ops(d);

    std::printf("[8/8] Axel 1.2 general engine optimizations (spread3_general, streaming conv2d, sparse FlashAttn, GPU ID check)...\n");
    test_v12_general_engine_optimizations(d);

    std::printf("ALL AXEL 1.2 INFRASTRUCTURE TESTS PASSED!\n");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"INFRA TEST FAILED: %s\n",e.what());
    return 1;
}
