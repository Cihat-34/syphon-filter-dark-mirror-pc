#include "allegrex_recomp/cfg_builder.hpp"
#include "allegrex_recomp/cpp_emitter.hpp"
#include "allegrex_recomp/target_config.hpp"
#include "psp_hle/cpu_context.hpp"
#include "psp_hle/iso_reader.hpp"
#include "psp_hle/prx_loader.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

void print_usage(const char* argv0) {
    std::fprintf(stderr,
        "Usage: %s --iso <path-to-iso> --target <target.toml> --out <output-dir>\n",
        argv0 ? argv0 : "allegrex_recomp");
}

} // namespace

int main(int argc, char** argv) {
    std::string iso_path;
    std::string target_path;
    std::string out_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--iso" && i + 1 < argc) {
            iso_path = argv[++i];
        } else if (arg == "--target" && i + 1 < argc) {
            target_path = argv[++i];
        } else if (arg == "--out" && i + 1 < argc) {
            out_dir = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (iso_path.empty() || target_path.empty() || out_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    allegrex_recomp::TargetConfig cfg;
    std::string err;
    if (!allegrex_recomp::load_target_config(target_path, cfg, &err)) {
        std::fprintf(stderr, "ERROR: %s\n", err.c_str());
        return 1;
    }

    psp_hle::IsoReader iso;
    if (!iso.open(iso_path, &err)) {
        std::fprintf(stderr, "ERROR: Failed to open ISO '%s': %s\n", iso_path.c_str(), err.c_str());
        return 1;
    }

    psp_hle::ParamSfoInfo sfo;
    if (!iso.read_param_sfo(sfo, &err)) {
        std::fprintf(stderr, "ERROR: Failed to read PARAM.SFO: %s\n", err.c_str());
        return 1;
    }

    if (sfo.disc_id != cfg.disc_id) {
        std::fprintf(stderr, "ERROR: ISO DISC_ID mismatch: expected '%s', got '%s'\n",
            cfg.disc_id.c_str(), sfo.disc_id.c_str());
        return 1;
    }

    psp_hle::GuestMemory mem;
    psp_hle::LoadedPrx prx;
    if (!psp_hle::load_prx_from_iso(iso, cfg.boot_path, cfg.base_addr, mem, prx, &err)) {
        std::fprintf(stderr, "ERROR: Failed to load PRX '%s': %s\n", cfg.boot_path.c_str(), err.c_str());
        return 1;
    }

    std::printf("[allegrex_recomp] Loaded %s (%s): base=0x%08X entry=0x%08X text=0x%08X..0x%08X relocs=%u exports=%zu imports=%zu\n",
        sfo.disc_id.c_str(),
        sfo.title.c_str(),
        prx.base_addr,
        prx.entry_vaddr,
        prx.text_vaddr,
        prx.text_vaddr + prx.text_size,
        prx.relocations_applied,
        prx.exports.size(),
        prx.imports.size());

    const auto excludes = cfg.resolved_exclude_ranges();
    allegrex_recomp::CfgProgram prog;
    if (!allegrex_recomp::build_cfg_program(prx, mem, excludes, prog, &err)) {
        std::fprintf(stderr, "ERROR: CFG/Decode failed: %s\n", err.c_str());
        for (const auto& u : prog.unhandled_opcodes) {
            std::fprintf(stderr, "  UNHANDLED OPCODE at vaddr=0x%08X raw=0x%08X\n", u.vaddr, u.raw);
        }
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        std::fprintf(stderr, "ERROR: Failed to create output directory '%s': %s\n",
            out_dir.c_str(), ec.message().c_str());
        return 1;
    }

    allegrex_recomp::EmitStats stats;
    if (!allegrex_recomp::emit_recompiled_project(out_dir, cfg, prx, prog, stats, &err)) {
        std::fprintf(stderr, "ERROR: Code emission failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("[allegrex_recomp] Success: functions=%u, jump_tables=%u, nids=%u, relocs=%u, chunks=%u, insns=%u, unhandled=%u\n",
        stats.functions_lifted,
        stats.jump_tables_recovered,
        stats.nids_bound,
        stats.relocations_applied,
        stats.chunks_emitted,
        stats.instructions_lifted,
        stats.unhandled_opcodes);

    return 0;
}
