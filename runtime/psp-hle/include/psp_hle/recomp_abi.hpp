#pragma once

#include "psp_hle/cpu_context.hpp"

#include <cstddef>
#include <cstdint>

namespace psp_hle {

using RecompFn = void (*)(CpuContext&, GuestMemory&);

struct RecompFnEntry {
    uint32_t vaddr = 0;
    RecompFn fn    = nullptr;
};

void register_recomp_function(uint32_t vaddr, RecompFn fn);
void register_recomp_table(const RecompFnEntry* entries, size_t count);
void clear_recomp_functions();
[[nodiscard]] RecompFn lookup_recomp_function(uint32_t vaddr);
[[nodiscard]] size_t recomp_function_count();

void register_nid_stub(uint32_t stub_vaddr, uint32_t nid, const char* lib_name, const char* func_name);
void clear_nid_stubs();

void dispatch_indirect(uint32_t vaddr, CpuContext& ctx, GuestMemory& mem);
void dispatch_nid(uint32_t nid, const char* lib_name, const char* func_name, CpuContext& ctx, GuestMemory& mem);

} // namespace psp_hle
