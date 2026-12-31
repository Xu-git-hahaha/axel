#pragma once
#include <level_zero/ze_api.h>
#include <array>
#include <vector>
#include <stdexcept>
#include <string>
#include <map>
#include <cstdint>
#include <utility>
#include <limits>
#include <type_traits>
#include <set>
#include <functional>

#define AXEL_VERSION_MAJOR 1
#define AXEL_VERSION_MINOR 0
#define AXEL_VERSION_PATCH 0
#define AXEL_VERSION "1.0.0"

namespace axel {
void check(ze_result_t result,const char *operation);
#define AXEL_ZE(operation) ::axel::check((operation), #operation)

struct Grid { uint32_t x, y=1, z=1; };
struct Kernel { ze_kernel_handle_t handle; uint32_t threads; };

class Device {
    ze_context_handle_t context{};
    ze_device_handle_t gpu{};
    ze_command_queue_handle_t queue{};
    ze_command_list_handle_t copy{};
    uint32_t ordinal{};
    struct Allocation {
        size_t bytes;
        bool packed;
        bool host;
    };
    std::map<void*,Allocation> allocations;
    std::multimap<size_t,void*> device_cache[2];
    std::multimap<size_t,void*> host_cache;
    size_t active_bytes_=0;
    size_t cached_bytes_=0;
    std::map<std::string,ze_module_handle_t> modules;
    std::map<std::string,Kernel> kernels;
    ze_device_properties_t properties{};
    void init_device(int index);
    friend class Graph;
    void release() noexcept;
public:
    std::map<std::array<int,5>,std::array<int,15>> xmx_cache;
    Device();
    explicit Device(int index);
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    ~Device() { release(); }
    const char* name() const {return properties.name;}
    uint32_t id() const {return properties.deviceId;}
    uint32_t xe_cores() const noexcept {
        uint32_t cores=properties.numSlices*properties.numSubslicesPerSlice;
        return cores?cores:32u;
    }
    uint32_t eu_count() const noexcept {
        uint32_t eus=xe_cores()*properties.numEUsPerSubslice;
        return eus?eus:256u;
    }
    void* alloc(size_t bytes,bool packed=false);
    void* alloc_host(size_t bytes);
    void free(void* ptr) noexcept;
    void trim_cache() noexcept;
    size_t allocated_bytes() const noexcept {return active_bytes_;}
    size_t cached_bytes() const noexcept {return cached_bytes_;}
    template<class T> T* host(size_t n) {
        if(!n || n>std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("Invalid host buffer length");
        return static_cast<T*>(alloc_host(n*sizeof(T)));
    }
    template<class T> T *array(size_t n) {
        if (!n || n>std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("Invalid device buffer length");
        return static_cast<T*>(alloc(n*sizeof(T)));
    }
    void transfer(void* dst,const void* src,size_t bytes);
    void zero(void* dst,size_t bytes);
    void load(const std::string& key,const std::vector<uint8_t>& bytes);
    void load_file(const std::string& key,const std::string& path);
    bool loaded(const std::string& key) const {return modules.count(key)!=0;}
    Kernel kernel(const std::string& key,const std::string& name,uint32_t threads);
    void sync();
};

// Kernel arguments are copied into a regular Level Zero list at recording time.
// Referenced allocations are owned by Device and live across replays.
class Graph {
    Device& dev;
    ze_command_list_handle_t commands{};
    bool closed=false, ordered=false;
    size_t count=0;
    uint64_t *timestamps=nullptr;
    std::vector<std::string> labels;
    std::map<unsigned,std::pair<void*,size_t>> scratch;
    std::vector<void*> retired_scratch;
    std::vector<void*> adopted;
    // A staged reduction remains valid until its input is used again.
    // Conservative invalidation includes read-only arguments.
    friend class Optimizer;
    friend class Tape;
    // The next consumer may fold a pending producer into its kernel.
    // Flush before any intervening command or list close.
    std::function<void()> pending;
    void flush() {
        if(pending)std::exchange(pending,{})();
    }
    // A residual edge can borrow its completed upstream gradient until
    // the first read of the destination. Only Tape may register this edge.
    struct Skip {void* dst=nullptr;const void* src=nullptr;size_t bytes=0;} skip;
    void materialize();
    const void* take_skip(void* dst,size_t bytes);
    // Only Tape may queue a parameter gradient with persistent operands.
    // Any subsequent access to its destination orders the whole group.
    struct DeferredTN {
        int m,k,n;
        const void *a,*b;
        void *dst;
    };
    std::vector<DeferredTN> deferred;
    void flush_tn();
    template<class T> void resolve(const T& arg) {
        if constexpr(std::is_pointer_v<T>) {
            if(skip.dst && uintptr_t(arg)-uintptr_t(skip.dst)<skip.bytes)materialize();
            for(auto& p:deferred)
                if(uintptr_t(arg)-uintptr_t(p.dst)<2u*p.m*p.n) {
                    flush_tn();
                    return;
                }
        }
    }
    std::set<const void*> staged;
    void stamp(const char* label);
    void stamp(Kernel k);
    void before();
    template<class T> void bind(Kernel kernel,uint32_t i,const T& value) {
        if constexpr(std::is_pointer_v<T>)staged.erase(value);
        AXEL_ZE(zeKernelSetArgumentValue(kernel.handle,i,sizeof(T),&value));
    }
public:
    explicit Graph(Device& d);
    ~Graph();
    Graph(const Graph&)=delete;
    Graph& operator=(const Graph&)=delete;
    Device& device() {return dev;}
    void adopt(void* ptr) {if(ptr)adopted.push_back(ptr);}
    // Short-lived workspaces only. All consumers of a slot must precede its
    // next use on this ordered command list. Never save it for backward.
    template<class T> T* temporary(unsigned slot,size_t count) {
        if(!count || count>std::numeric_limits<size_t>::max()/sizeof(T))
            throw std::invalid_argument("Invalid temporary buffer length");
        auto& p=scratch[slot];
        if(p.second<count*sizeof(T)) {
            // Do not free old slot buffer during recording if earlier commands in
            // this command list already bound its address! Keep old buffer alive
            // until ~Graph() and track replaced buffers for release at ~Graph().
            if(p.first)retired_scratch.push_back(p.first);
            p={dev.array<T>(count),count*sizeof(T)};
        }
        return static_cast<T*>(p.first);
    }
    template<class... T> void emit(Kernel k,Grid grid,const T&... args) {
        if(!grid.x||!grid.y||!grid.z)throw std::invalid_argument("Empty kernel launch");
        if(skip.dst || !deferred.empty())(resolve(args),...);
        before();
        uint32_t i=0;
        (bind(k,i++,args),...);
        ze_group_count_t groups{grid.x,grid.y,grid.z};
        AXEL_ZE(zeCommandListAppendLaunchKernel(commands,k.handle,&groups,nullptr,0,nullptr));
        ++count;
        if(timestamps)stamp(k);
    }
    void move(void* dst,const void* src,size_t bytes);
    void clear(void* dst,size_t bytes);
    void finish();
    void submit();
    std::vector<std::pair<std::string,double>> profile();
    void wait() {dev.sync();}
    void run() {submit(); wait();}
    size_t size() const {return count+bool(pending);}
    bool in_order() const {return ordered;}
};

enum class Op {NN,NT,TN};
struct Product {
    Kernel kernel;
    Grid grid;
    int m=0,k=0,n=0,op=0;
    bool tail=false;
    void append(Graph& g,const void* a,const void* b,void* c) const {
        if(tail)g.emit(kernel,grid,a,b,c,uint32_t(m),uint32_t(k),uint32_t(n),uint32_t(op));
        else g.emit(kernel,grid,a,b,c);
    }
};
Product xmx(Device&,Op,int m,int k,int n,int batches=1,bool autotune=false);
} // namespace axel
