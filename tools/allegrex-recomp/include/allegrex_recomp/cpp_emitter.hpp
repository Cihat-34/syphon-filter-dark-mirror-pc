#pragma once

#include "allegrex_recomp/cfg_builder.hpp"
#include "allegrex_recomp/target_config.hpp"
#include "psp_hle/prx_loader.hpp"

#include <string>

namespace allegrex_recomp {

struct EmitStats {
    uint32_t relocations_applied   = 0;
    uint32_t functions_lifted      = 0;
    uint32_t nids_bound            = 0;
    uint32_t jump_tables_recovered = 0;
    uint32_t unhandled_opcodes     = 0;
    uint32_t chunks_emitted        = 0;
    uint32_t instructions_lifted   = 0;
};

bool emit_recompiled_project(
    const std::string&        out_dir,
    const TargetConfig&       cfg,
    const psp_hle::LoadedPrx& prx,
    const CfgProgram&         prog,
    EmitStats&                stats_out,
    std::string*              err_out = nullptr);

} // namespace allegrex_recomp
