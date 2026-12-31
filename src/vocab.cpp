#include <axel/train.hpp>
#include <climits>
#include <cstdlib>

std::vector<uint8_t> generate_forge(int*);

namespace axel {
void Ops::token_loss(int rows,int cols,const BF16* logits,const int32_t* target,BF16* grad,float* scalar) {
    if(rows<=0 || cols<=0 || int64_t(rows)*cols>INT32_MAX)
        throw std::invalid_argument("Invalid vocabulary logits dimensions");
    Device& device=graph.device();
    if(!device.loaded("vocab")) {
        const char* dir=std::getenv("AXEL_MODULE_DIR");
        device.load_file("vocab",dir?std::string(dir)+"/vocab.bin":"build/vocab.bin");
    }
    auto losses=graph.temporary<float>(57,rows);
    auto valid_info=graph.temporary<float>(58,2);
    dispatch("count_valid_labels",256,{1},target,valid_info,uint32_t(rows),uint32_t(cols),1u);
    uint32_t write_grad=grad!=nullptr?1u:0u;
    BF16* grad_arg=grad?grad:const_cast<BF16*>(logits);
    if(cols>=23*8192 && cols%8==0) {
        auto name=cols>=27*8192?"arc_row_wide_masked":"arc_row_small_masked";
        graph.emit(device.kernel("vocab",name,1024),{uint32_t(rows)},
                   logits,losses,cols,target,valid_info,uint32_t(0),grad_arg,write_grad);
    } else {
        graph.emit(device.kernel("vocab","arc_row_general",1024),{uint32_t(rows)},
                   logits,losses,cols,target,valid_info,grad_arg,write_grad);
    }
    dispatch("token_mean_masked",64,{1},losses,valid_info,scalar,uint32_t(rows));
}

// Assign the ordered reduction to 32 streams. A tile contains K/64 blocks
// and one completion slot. Keep two FP32 planes until the final BF16 write.
bool Ops::segmented(int m,int k,int n,const BF16* a,const BF16* b,BF16* out) {
    if(k<65536 || k>262144 || k%256 || m%128 || n%768 || m<128 || n<768 ||
       m>4096 || n>4096 || (uintptr_t(a)|uintptr_t(b)|uintptr_t(out))%64)
        return false;
    constexpr int streams=32,r=32,c=48,wm=4,wn=8;
    const int columns=n/256;
    const int tiles=int(divup(m,192))*columns;
    if(tiles<=streams || tiles>2*streams)return false;
    const int slab=k/4,period=k/64+1,total=tiles*period;
    const int chunk=int(divup(total,streams));
    std::vector<int> cuts(tiles,k);
    for(int step=1;step<streams;++step) {
        int boundary=total-step*chunk;
        if(boundary<=0)continue;
        int end=boundary%period-1;
        if(end>0)cuts[boundary/period]=end*64;
    }
    int cfg[15]={m,k,n,r,c,wm,wn,2,2,0,256,(1<<28)|(1<<21)|546,slab};
    auto& dev=graph.device();
    std::string key="segmented";
    for(int v:cfg)key+="_"+std::to_string(v);
    if(!dev.loaded(key))dev.load(key,generate_forge(cfg));
    auto fn=dev.kernel(key,"arc_stream_k",16*wm*wn);
    auto current=dev.array<float>(m*n),saved=dev.array<float>(m*n);
    graph.adopt(current);graph.adopt(saved);
    graph.clear(current,4ull*m*n);
    graph.clear(saved,4ull*m*n);
    Grid grid{uint32_t(n/(wn*c)),uint32_t(m/(wm*r))};
    int groups=(m/r)*(n/c);
    for(int base=0;base<k;base+=slab) {
        std::vector<uint32_t> records(size_t(groups)*8);
        int end=slab/64-1;
        for(int i=0;i<m;i+=r) for(int j=0;j<n;j+=c) {
            uint32_t* rec=records.data()+8*((i/r)*(n/c)+j/c);
            int first=slab,last=0;
            int points[c/16];
            for(int p=0;p<c/16;p++) {
                int cut=cuts[(i/192)*columns+(j+16*p)/256];
                int pos=points[p]=cut-base;
                if(pos>0 && pos<slab) {first=std::min(first,pos);last=std::max(last,pos);}
                if(pos==slab && cut<k)rec[6]|=1u<<p;
            }
            for(int p=0;p<c/16;p++)
                if(points[p]>0 && points[p]<slab)rec[points[p]==first?1:3]|=1u<<p;
            first/=64;last/=64;
            rec[0]=std::min(first,end);
            rec[2]=std::max(0,(last>first?last:end)-first);
            rec[4]=std::max(0,end-last);
        }
        auto table=dev.array<uint32_t>(records.size());
        graph.adopt(table);
        dev.transfer(table,records.data(),records.size()*4);
        graph.emit(fn,grid,a+base,b+size_t(base)*n,current,table,saved);
    }
    dispatch("merge_planes",128,{uint32_t(m*n/1024)},current,saved,out);
    return true;
}
} // namespace axel
