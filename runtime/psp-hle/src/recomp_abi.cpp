#include "psp_hle/recomp_abi.hpp"
#include "psp_hle/kernel_hle.hpp"
#include "psp_hle/nid_table.hpp"

#include <array>
#include <cstdio>
#include <unordered_map>

namespace psp_hle {

namespace {

struct NidStubTarget {
    uint32_t    nid       = 0;
    const char* lib_name  = nullptr;
    const char* func_name = nullptr;
};

struct IndirectCacheSlot {
    uint32_t      vaddr   = 0;
    RecompFn      fn      = nullptr;
    NidStubTarget stub{};
    bool          is_stub = false;
};

constexpr size_t kIndirectCacheSize = 16384u;
constexpr uint32_t kIndirectCacheMask = static_cast<uint32_t>(kIndirectCacheSize - 1u);

std::array<IndirectCacheSlot, kIndirectCacheSize>& indirect_cache() {
    static std::array<IndirectCacheSlot, kIndirectCacheSize> cache{};
    return cache;
}

std::unordered_map<uint32_t, RecompFn>& function_map() {
    static std::unordered_map<uint32_t, RecompFn> map;
    return map;
}

std::unordered_map<uint32_t, NidStubTarget>& nid_stub_map() {
    static std::unordered_map<uint32_t, NidStubTarget> map;
    return map;
}

} // namespace

void register_recomp_function(uint32_t vaddr, RecompFn fn) {
    if (fn != nullptr) {
        function_map()[vaddr] = fn;
        indirect_cache()[(vaddr >> 2) & kIndirectCacheMask] = {};
    }
}

void register_recomp_table(const RecompFnEntry* entries, size_t count) {
    if (!entries) return;
    auto& map = function_map();
    map.reserve(map.size() + count);
    for (size_t i = 0; i < count; ++i) {
        if (entries[i].fn != nullptr) {
            map[entries[i].vaddr] = entries[i].fn;
        }
    }
    indirect_cache().fill({});
}

void clear_recomp_functions() {
    function_map().clear();
    indirect_cache().fill({});
}

RecompFn lookup_recomp_function(uint32_t vaddr) {
    const auto& map = function_map();
    const auto it = map.find(vaddr);
    return (it != map.end()) ? it->second : nullptr;
}

size_t recomp_function_count() {
    return function_map().size();
}

void register_nid_stub(uint32_t stub_vaddr, uint32_t nid, const char* lib_name, const char* func_name) {
    nid_stub_map()[stub_vaddr] = NidStubTarget{nid, lib_name, func_name};
    indirect_cache()[(stub_vaddr >> 2) & kIndirectCacheMask] = {};
}

void clear_nid_stubs() {
    nid_stub_map().clear();
    indirect_cache().fill({});
}

void dispatch_indirect(uint32_t vaddr, CpuContext& ctx, GuestMemory& mem) {
    auto& slot = indirect_cache()[(vaddr >> 2) & kIndirectCacheMask];
    if (slot.vaddr == vaddr && vaddr != 0u) {
        if (!slot.is_stub) {
            slot.fn(ctx, mem);
            return;
        }
        dispatch_nid(slot.stub.nid, slot.stub.lib_name, slot.stub.func_name, ctx, mem);
        return;
    }

    if (const RecompFn fn = lookup_recomp_function(vaddr)) {
        slot.vaddr   = vaddr;
        slot.fn      = fn;
        slot.is_stub = false;
        fn(ctx, mem);
        return;
    }
    const auto& stubs = nid_stub_map();
    const auto it = stubs.find(vaddr);
    if (it != stubs.end()) {
        slot.vaddr   = vaddr;
        slot.fn      = nullptr;
        slot.stub    = it->second;
        slot.is_stub = true;
        dispatch_nid(it->second.nid, it->second.lib_name, it->second.func_name, ctx, mem);
        return;
    }
    std::fprintf(stderr, "[HALT] reason=unresolved_indirect_call pc=0x%08X ra=0x%08X target=0x%08X\n",
                 ctx.pc, ctx.gpr[31], vaddr);
    ctx.halted = true;
}

void dispatch_nid(uint32_t nid, const char* lib_name, const char* func_name, CpuContext& ctx, GuestMemory& mem) {
    NidTable::global().dispatch(nid, lib_name, func_name, ctx, mem);
}

} // namespace psp_hle
