#pragma once

#include "allegrex_recomp/mips_decoder.hpp"
#include "allegrex_recomp/target_config.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/prx_loader.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace allegrex_recomp {

struct JumpTable {
    uint32_t              jr_vaddr   = 0;
    uint32_t              table_addr = 0;
    uint8_t               jump_reg   = 0;
    std::vector<uint32_t> targets;
};

struct BasicBlock {
    uint32_t                 start_vaddr = 0;
    uint32_t                 end_vaddr   = 0; // Exclusive (includes delay slot if branch/jump)
    std::vector<DecodedInsn> insns;
    std::vector<uint32_t>    succs;
};

struct LiftedFunction {
    uint32_t                        entry_vaddr = 0;
    std::string                     name;
    std::map<uint32_t, BasicBlock>  blocks;
    std::set<uint32_t>              local_labels;
    std::map<uint32_t, JumpTable>   jump_tables; // keyed by jr_vaddr
};

struct UnhandledOpcode {
    uint32_t vaddr = 0;
    uint32_t raw   = 0;
};

struct CfgProgram {
    std::vector<LiftedFunction>               functions;
    std::set<uint32_t>                        function_entries;
    std::unordered_map<uint32_t, std::string> function_names;
    std::unordered_map<uint32_t, psp_hle::PrxImport> stub_map;
    std::vector<JumpTable>                    jump_tables;
    std::vector<UnhandledOpcode>              unhandled_opcodes;
};

bool build_cfg_program(
    const psp_hle::LoadedPrx&        prx,
    const psp_hle::GuestMemory&      mem,
    const std::vector<AddressRange>& exclude_ranges,
    CfgProgram&                      out,
    std::string*                     err_out = nullptr);

} // namespace allegrex_recomp
