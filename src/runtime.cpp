#include <axel/runtime.hpp>
#include <fstream>
#include <sstream>
#include <iterator>
#include <algorithm>
#include <cstdlib>

namespace axel {
namespace {
size_t round_bucket(size_t bytes) {
    if(bytes<=4096)return (bytes+255)&~size_t(255);
    size_t step=4096;
    while(step<(bytes>>3) && step<(size_t(1)<<24))step<<=1;
    return (bytes+step-1)&~(step-1);
}
}
void check(ze_result_t r,const char* where) {
    if (r!=ZE_RESULT_SUCCESS) {
        std::ostringstream msg;
        msg<<where<<" returned Level Zero error 0x"<<std::hex<<uint32_t(r);
        throw std::runtime_error(msg.str());
    }
}

Device::Device() { init_device(-1); }
Device::Device(int index) {
    if(index<0)throw std::invalid_argument("Negative device index");
    init_device(index);
}
void Device::init_device(int index) {
    try {
        properties.stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
        AXEL_ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
        uint32_t n=0;
        AXEL_ZE(zeDriverGet(&n,nullptr));
        std::vector<ze_driver_handle_t> drivers(n);
        AXEL_ZE(zeDriverGet(&n,drivers.data()));
        ze_driver_handle_t chosen{},fallback_driver{};
        ze_device_handle_t fallback_gpu{};
        ze_device_properties_t fallback_props{};
        int seen=0;
        for(auto d:drivers) {
            uint32_t count=0;
            AXEL_ZE(zeDeviceGet(d,&count,nullptr));
            std::vector<ze_device_handle_t> devices(count);
            AXEL_ZE(zeDeviceGet(d,&count,devices.data()));
            for(auto device:devices) {
                ze_device_properties_t cand{};
                cand.stype=ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
                AXEL_ZE(zeDeviceGetProperties(device,&cand));
                if(cand.type!=ZE_DEVICE_TYPE_GPU || cand.vendorId!=0x8086)continue;
                if(index>=0) {
                    if(seen==index){gpu=device;chosen=d;properties=cand;break;}
                    ++seen;
                    continue;
                }
                if(cand.deviceId==0xe223) {
                    gpu=device;chosen=d;properties=cand;break;
                }
                if(!fallback_gpu) {
                    fallback_gpu=device;fallback_driver=d;fallback_props=cand;
                }
            }
            if(gpu)break;
        }
        if(!gpu && index<0 && fallback_gpu) {
            gpu=fallback_gpu;chosen=fallback_driver;properties=fallback_props;
        }
        if(!gpu)throw std::runtime_error("Axel Xe2 requires an Intel Arc Pro B70 (0xe223)");
        ze_context_desc_t ctx{};
        ctx.stype=ZE_STRUCTURE_TYPE_CONTEXT_DESC;
        AXEL_ZE(zeContextCreate(chosen,&ctx,&context));
        uint32_t families=0;
        AXEL_ZE(zeDeviceGetCommandQueueGroupProperties(gpu,&families,nullptr));
        std::vector<ze_command_queue_group_properties_t> props(families);
        for(auto& item:props)item.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
        AXEL_ZE(zeDeviceGetCommandQueueGroupProperties(gpu,&families,props.data()));
        while(ordinal<families && !(props[ordinal].flags&ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
            ++ordinal;
        if(ordinal==families)throw std::runtime_error("GPU has no compute queue");
        ze_command_queue_desc_t q{};
        q.stype=ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        q.ordinal=ordinal;
        q.mode=ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        AXEL_ZE(zeCommandQueueCreate(context,gpu,&q,&queue));
        q.mode=ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        AXEL_ZE(zeCommandListCreateImmediate(context,gpu,&q,&copy));
    } catch (...) {release();throw;}
}
void Device::trim_cache() noexcept {
    if(queue)zeCommandQueueSynchronize(queue,UINT64_MAX);
    for(auto& pool:device_cache) {
        for(auto& [sz,ptr]:pool) {
            allocations.erase(ptr);
            zeMemFree(context,ptr);
        }
        pool.clear();
    }
    for(auto& [sz,ptr]:host_cache) {
        allocations.erase(ptr);
        zeMemFree(context,ptr);
    }
    host_cache.clear();
    cached_bytes_=0;
}
void Device::free(void* ptr) noexcept {
    if(!ptr)return;
    auto it=allocations.find(ptr);
    if(it==allocations.end())return;
    const auto info=it->second;
    if(active_bytes_>=info.bytes)active_bytes_-=info.bytes;
    cached_bytes_+=info.bytes;
    if(info.host)host_cache.emplace(info.bytes,ptr);
    else device_cache[info.packed?1:0].emplace(info.bytes,ptr);
}
void Device::release() noexcept {
    if(queue)zeCommandQueueSynchronize(queue,UINT64_MAX);
    if(copy)zeCommandListDestroy(copy);
    for(auto& e:kernels)zeKernelDestroy(e.second.handle);
    for(auto& e:modules)zeModuleDestroy(e.second);
    device_cache[0].clear();
    device_cache[1].clear();
    host_cache.clear();
    for(auto& [p,info]:allocations)zeMemFree(context,p);
    allocations.clear();
    active_bytes_=cached_bytes_=0;
    if(queue)zeCommandQueueDestroy(queue);
    if(context)zeContextDestroy(context);
}
void* Device::alloc(size_t bytes,bool packed) {
    if(!bytes)throw std::invalid_argument("Empty device allocation");
    size_t req=round_bucket(bytes);
    auto& pool=device_cache[packed?1:0];
    auto it=pool.lower_bound(bytes);
    if(it!=pool.end() && it->first<=std::max(req*2,bytes+65536)) {
        void* p=it->second;
        size_t blk=it->first;
        pool.erase(it);
        cached_bytes_-=blk;
        active_bytes_+=blk;
        return p;
    }
    ze_device_mem_alloc_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
    ze_relaxed_allocation_limits_exp_desc_t large{};
    large.stype=ZE_STRUCTURE_TYPE_RELAXED_ALLOCATION_LIMITS_EXP_DESC;
    large.flags=ZE_RELAXED_ALLOCATION_LIMITS_EXP_FLAG_MAX_SIZE;
    // High-entropy state is already bit packed. The hardware compression
    // hint is optional. Retry without it on drivers lacking the extension.
    ze_memory_compression_hints_ext_desc_t raw{};
    raw.stype=ZE_STRUCTURE_TYPE_MEMORY_COMPRESSION_HINTS_EXT_DESC;
    raw.flags=ZE_MEMORY_COMPRESSION_HINTS_EXT_FLAG_UNCOMPRESSED;
    if(packed)desc.pNext=&raw;
    if(req>properties.maxMemAllocSize){large.pNext=desc.pNext;desc.pNext=&large;}
    void* p{};
    auto status=zeMemAllocDevice(context,&desc,req,256,gpu,&p);
    if(status!=ZE_RESULT_SUCCESS && cached_bytes_>0) {
        trim_cache();
        status=zeMemAllocDevice(context,&desc,req,256,gpu,&p);
    }
    if(status!=ZE_RESULT_SUCCESS && packed)return alloc(bytes,false);
    AXEL_ZE(status);
    allocations.emplace(p,Allocation{req,packed,false});
    active_bytes_+=req;
    return p;
}
void* Device::alloc_host(size_t bytes) {
    if(!bytes)throw std::invalid_argument("Empty host allocation");
    size_t req=round_bucket(bytes);
    auto it=host_cache.lower_bound(bytes);
    if(it!=host_cache.end() && it->first<=std::max(req*2,bytes+65536)) {
        void* p=it->second;
        size_t blk=it->first;
        host_cache.erase(it);
        cached_bytes_-=blk;
        active_bytes_+=blk;
        return p;
    }
    ze_host_mem_alloc_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC;
    void* p{};
    auto status=zeMemAllocHost(context,&desc,req,256,&p);
    if(status!=ZE_RESULT_SUCCESS && cached_bytes_>0) {
        trim_cache();
        status=zeMemAllocHost(context,&desc,req,256,&p);
    }
    AXEL_ZE(status);
    allocations.emplace(p,Allocation{req,false,true});
    active_bytes_+=req;
    return p;
}
void Device::transfer(void* dst,const void* src,size_t bytes) {
    AXEL_ZE(zeCommandListAppendMemoryCopy(copy,dst,src,bytes,nullptr,0,nullptr));
}
void Device::zero(void* dst,size_t bytes) {
    uint8_t zero=0;
    AXEL_ZE(zeCommandListAppendMemoryFill(copy,dst,&zero,1,bytes,nullptr,0,nullptr));
}
void Device::load(const std::string& key,const std::vector<uint8_t>& bytes) {
    if(loaded(key))throw std::invalid_argument("Duplicate module "+key);
    ze_module_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_MODULE_DESC;
    desc.format=ZE_MODULE_FORMAT_NATIVE;
    desc.inputSize=bytes.size();
    desc.pInputModule=bytes.data();
    ze_module_handle_t module{};
    ze_module_build_log_handle_t log{};
    auto r=zeModuleCreate(context,gpu,&desc,&module,&log);
    std::string details;
    if(log) {
        size_t n=0;
        if(r!=ZE_RESULT_SUCCESS && zeModuleBuildLogGetString(log,&n,nullptr)==ZE_RESULT_SUCCESS && n) {
            details.resize(n);
            zeModuleBuildLogGetString(log,&n,details.data());
        }
        zeModuleBuildLogDestroy(log);
    }
    check(r,("zeModuleCreate "+key+" "+details).c_str());
    modules.emplace(key,module);
}
void Device::load_file(const std::string& key,const std::string& path) {
    std::ifstream f(path,std::ios::binary);
    if(!f)throw std::runtime_error("Cannot open "+path);
    std::vector<uint8_t> data(std::istreambuf_iterator<char>(f),{});
    load(key,data);
}
Kernel Device::kernel(const std::string& key,const std::string& name,uint32_t threads) {
    std::string id=key+"/"+name+"/"+std::to_string(threads);
    auto it=kernels.find(id);
    if(it!=kernels.end())return it->second;
    ze_kernel_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_KERNEL_DESC;
    desc.pKernelName=name.c_str();
    Kernel k{nullptr,threads};
    check(zeKernelCreate(modules.at(key),&desc,&k.handle),("zeKernelCreate "+id).c_str());
    // These kernels dereference device addresses from a table at run time.
    if(name=="squares" || name=="adam_vectors" || name=="update_fp32" || name=="panel_adam" ||
       name=="arc_matrix_step" || name=="arc_group_tn" || name=="arc_group_norm" ||
       name=="accum_grads" || name=="finalize_accum_grads")
        AXEL_ZE(zeKernelSetIndirectAccess(k.handle,ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE));
    kernels.emplace(id,k);
    AXEL_ZE(zeKernelSetGroupSize(k.handle,threads,1,1));
    return k;
}
void Device::sync(){AXEL_ZE(zeCommandQueueSynchronize(queue,UINT64_MAX));}
Graph::Graph(Device& d):dev(d) {
    if(const char* setting=std::getenv("AXEL_PROFILE");setting && std::string(setting)=="1")
        timestamps=d.array<uint64_t>(65536);
    ze_command_list_desc_t desc{};
    desc.stype=ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    desc.commandQueueGroupOrdinal=dev.ordinal;
    desc.flags=ZE_COMMAND_LIST_FLAG_IN_ORDER;
    auto result=zeCommandListCreate(dev.context,dev.gpu,&desc,&commands);
    if(result==ZE_RESULT_SUCCESS)ordered=true;
    else {
        desc.flags=0;
        AXEL_ZE(zeCommandListCreate(dev.context,dev.gpu,&desc,&commands));
    }
}
Graph::~Graph() {
    if(commands){
        zeCommandQueueSynchronize(dev.queue,UINT64_MAX);
        zeCommandListDestroy(commands);
    }
    if(timestamps)dev.free(timestamps);
    for(auto& [slot,p]:scratch)if(p.first)dev.free(p.first);
    for(void* p:retired_scratch)dev.free(p);
    for(void* p:adopted)dev.free(p);
}
void Graph::stamp(const char* name) {
    if(labels.size()>=65536)throw std::length_error("Graph timestamp capacity exceeded");
    AXEL_ZE(zeCommandListAppendWriteGlobalTimestamp(commands,timestamps+labels.size(),nullptr,0,nullptr));
    labels.emplace_back(name);
}
void Graph::stamp(Kernel k) {
    for(auto& entry:dev.kernels)if(entry.second.handle==k.handle) {
        stamp(entry.first.c_str());
        return;
    }
    throw std::logic_error("Invalid kernel handle");
}
std::vector<std::pair<std::string,double>> Graph::profile() {
    if(!timestamps || labels.empty())return {};
    wait();
    std::vector<uint64_t> words(labels.size());
    dev.transfer(words.data(),timestamps,words.size()*8);
    uint32_t bits=dev.properties.timestampValidBits;
    uint64_t mask=bits>=64?UINT64_MAX:(uint64_t(1)<<bits)-1;
    std::vector<std::pair<std::string,double>> result;
    for(size_t i=1;i<words.size();++i)
        result.emplace_back(labels[i],((words[i]-words[i-1])&mask)*1e6/dev.properties.timerResolution);
    return result;
}
void Graph::before() {
    flush();
    if(closed)throw std::logic_error("Graph already closed");
    if(!count && timestamps)stamp("begin");
    if(count && !ordered)AXEL_ZE(zeCommandListAppendBarrier(commands,nullptr,0,nullptr));
}
void Graph::materialize() {
    if(!skip.dst)return;
    auto edge=std::exchange(skip,{});
    move(edge.dst,edge.src,edge.bytes);
}
const void* Graph::take_skip(void* dst,size_t bytes) {
    if(skip.dst==dst && skip.bytes==bytes)return std::exchange(skip,{}).src;
    return dst;
}
void Graph::move(void* dst,const void* src,size_t bytes) {
    materialize();
    resolve(dst);resolve(src);
    staged.erase(dst);
    before();
    AXEL_ZE(zeCommandListAppendMemoryCopy(commands,dst,src,bytes,nullptr,0,nullptr));
    ++count;
    if(timestamps)stamp("copy");
}
void Graph::clear(void* dst,size_t bytes) {
    materialize();
    resolve(dst);
    staged.erase(dst);
    before();
    uint8_t pattern=0;
    AXEL_ZE(zeCommandListAppendMemoryFill(commands,dst,&pattern,1,bytes,nullptr,0,nullptr));
    ++count;
    if(timestamps)stamp("clear");
}
void Graph::finish(){
    materialize();
    flush_tn();
    flush();
    if(!closed) { AXEL_ZE(zeCommandListClose(commands)); closed=true; }
}
void Graph::submit(){
    finish();
    AXEL_ZE(zeCommandQueueExecuteCommandLists(dev.queue,1,&commands,nullptr));
}
} // namespace axel
