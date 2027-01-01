#include "allegrex_recomp/cfg_builder.hpp"

#include <algorithm>
#include <cstdio>
#include <queue>
#include <unordered_set>

namespace allegrex_recomp {
namespace {

bool is_excluded(uint32_t vaddr, const std::vector<AddressRange>& excludes) noexcept {
    for (const auto& r : excludes) {
        if (r.contains(vaddr)) {
            return true;
        }
    }
    return false;
}

bool is_valid_code(uint32_t vaddr, uint32_t text_start, uint32_t text_end,
                   const std::vector<AddressRange>& excludes) noexcept {
    return (vaddr & 3u) == 0u &&
           vaddr >= text_start &&
           vaddr < text_end &&
           !is_excluded(vaddr, excludes);
}

int32_t s16(uint32_t raw) noexcept {
    return static_cast<int32_t>(static_cast<int16_t>(raw & 0xFFFFu));
}

bool resolve_lui_addiu_chain(const psp_hle::GuestMemory& mem, uint32_t start_pc, uint32_t text_start,
                             uint8_t target_reg, int32_t initial_offset, uint32_t& out_addr) noexcept {
    int32_t offset = initial_offset;
    uint8_t cur_reg = target_reg;
    for (uint32_t k = 1; k <= 24; ++k) {
        if (start_pc < text_start + k * 4u) {
            break;
        }
        const uint32_t pc = start_pc - k * 4u;
        const uint32_t w  = mem.read32(pc);
        const uint32_t op = (w >> 26) & 0x3Fu;
        const uint8_t  rs = static_cast<uint8_t>((w >> 21) & 0x1Fu);
        const uint8_t  rt = static_cast<uint8_t>((w >> 16) & 0x1Fu);
        const uint8_t  rd = static_cast<uint8_t>((w >> 11) & 0x1Fu);
        const uint32_t fn = w & 0x3Fu;

        if (op == 0x0Fu && rt == cur_reg) { // lui rt, imm
            const uint32_t hi = (w & 0xFFFFu) << 16;
            out_addr = static_cast<uint32_t>(static_cast<int32_t>(hi) + offset);
            return true;
        }
        if ((op == 0x09u || op == 0x08u) && rt == cur_reg) { // addiu / addi
            offset += s16(w);
            cur_reg = rs;
            continue;
        }
        if (op == 0x0Du && rt == cur_reg && rs == cur_reg) { // ori
            offset += static_cast<int32_t>(w & 0xFFFFu);
            continue;
        }
        // If cur_reg was overwritten by anything else, abort this path
        if ((op == 0x00u && rd == cur_reg && fn != 0x08u) ||
            ((op >= 0x08u && op <= 0x0Fu) && rt == cur_reg) ||
            ((op >= 0x20u && op <= 0x26u) && rt == cur_reg)) {
            return false;
        }
        // Stop on control flow boundaries (except k == 1, where start_pc is the delay slot of the call/jump)
        if (k > 1u && (op == 0x03u || (op == 0x00u && (fn == 0x08u || fn == 0x09u)))) {
            break;
        }
    }
    return false;
}

bool resolve_jump_table_base(const psp_hle::GuestMemory& mem, uint32_t jr_pc, uint32_t text_start,
                             uint8_t jump_reg, uint32_t& out_table_addr) noexcept {
    // Find lw $jump_reg, lo($base) preceding jr $jump_reg
    for (uint32_t k = 1; k <= 16; ++k) {
        if (jr_pc < text_start + k * 4u) {
            break;
        }
        const uint32_t lw_pc = jr_pc - k * 4u;
        const uint32_t w     = mem.read32(lw_pc);
        const uint32_t op    = (w >> 26) & 0x3Fu;
        const uint8_t  rs    = static_cast<uint8_t>((w >> 21) & 0x1Fu);
        const uint8_t  rt    = static_cast<uint8_t>((w >> 16) & 0x1Fu);
        const uint8_t  rd    = static_cast<uint8_t>((w >> 11) & 0x1Fu);
        const uint32_t fn    = w & 0x3Fu;

        if (op == 0x23u && rt == jump_reg) { // lw jump_reg, lo(base_reg)
            const int32_t lw_off = s16(w);
            uint8_t base_reg = rs;

            // Trace base_reg backwards through addiu / addu to find lui + addiu
            int32_t extra_off = lw_off;
            for (uint32_t j = 1; j <= 16; ++j) {
                if (lw_pc < text_start + j * 4u) {
                    break;
                }
                const uint32_t ppc = lw_pc - j * 4u;
                const uint32_t pw  = mem.read32(ppc);
                const uint32_t pop = (pw >> 26) & 0x3Fu;
                const uint8_t  prs = static_cast<uint8_t>((pw >> 21) & 0x1Fu);
                const uint8_t  prt = static_cast<uint8_t>((pw >> 16) & 0x1Fu);
                const uint8_t  prd = static_cast<uint8_t>((pw >> 11) & 0x1Fu);
                const uint32_t pfn = pw & 0x3Fu;

                if (pop == 0x0Fu && prt == base_reg) { // lui
                    out_table_addr = static_cast<uint32_t>(
                        static_cast<int32_t>((pw & 0xFFFFu) << 16) + extra_off);
                    return true;
                }
                if ((pop == 0x09u || pop == 0x08u) && prt == base_reg) { // addiu
                    extra_off += s16(pw);
                    base_reg = prs;
                    continue;
                }
                if (pop == 0x00u && pfn == 0x21u && prd == base_reg) { // addu prd, prs, prt
                    // One operand is shifted index, the other is table base
                    if (resolve_lui_addiu_chain(mem, ppc, text_start, prs, extra_off, out_table_addr)) {
                        return true;
                    }
                    if (resolve_lui_addiu_chain(mem, ppc, text_start, prt, extra_off, out_table_addr)) {
                        return true;
                    }
                    return false;
                }
                if ((pop == 0x00u && prd == base_reg) ||
                    ((pop >= 0x08u && pop <= 0x0Fu) && prt == base_reg) ||
                    ((pop >= 0x20u && pop <= 0x26u) && prt == base_reg)) {
                    return false;
                }
            }
            return false;
        }

        // Stop if jump_reg was written by a different instruction
        if ((op == 0x00u && rd == jump_reg && fn != 0x08u) ||
            ((op >= 0x08u && op <= 0x0Fu) && rt == jump_reg) ||
            ((op >= 0x20u && op <= 0x26u) && rt == jump_reg)) {
            return false;
        }
    }
    return false;
}

uint32_t find_jump_table_bound(const psp_hle::GuestMemory& mem, uint32_t jr_pc, uint32_t text_start) noexcept {
    // Look backwards up to 24 instructions for sltiu $t, $idx, N (or slti) preceding a guard branch
    for (uint32_t k = 1; k <= 24; ++k) {
        if (jr_pc < text_start + k * 4u) {
            break;
        }
        const uint32_t pc = jr_pc - k * 4u;
        const uint32_t w  = mem.read32(pc);
        const uint32_t op = (w >> 26) & 0x3Fu;
        if (op == 0x0Bu || op == 0x0Au) { // sltiu / slti
            const int32_t imm = s16(w);
            if (imm > 0 && imm <= 4096) {
                return static_cast<uint32_t>(imm);
            }
        }
        if (op == 0x03u || (op == 0x00u && (w & 0x3Fu) == 0x08u)) { // jal / jr stops search
            break;
        }
    }
    return 0;
}

std::string make_fn_name(uint32_t vaddr) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "fn_%08x", vaddr);
    return std::string(buf);
}

} // namespace

bool build_cfg_program(
    const psp_hle::LoadedPrx&        prx,
    const psp_hle::GuestMemory&      mem,
    const std::vector<AddressRange>& exclude_ranges,
    CfgProgram&                      out,
    std::string*                     err_out)
{
    out = CfgProgram{};

    const uint32_t text_start = prx.text_vaddr;
    const uint32_t text_end   = prx.text_vaddr + prx.text_size;
    if (text_end <= text_start) {
        if (err_out) {
            *err_out = "Loaded PRX has empty .text section";
        }
        return false;
    }

    for (const auto& imp : prx.imports) {
        out.stub_map[imp.stub_vaddr] = imp;
    }

    // Index all R_MIPS_32 relocations
    std::unordered_map<uint32_t, uint32_t> rel32_map;
    rel32_map.reserve(prx.reloc_records.size());
    std::vector<uint32_t> data_rel32_code_ptrs;
    for (const auto& rec : prx.reloc_records) {
        if (rec.type == psp_hle::R_MIPS_32) {
            rel32_map[rec.target_vaddr] = rec.relocated_value;
            if (is_valid_code(rec.relocated_value, text_start, text_end, exclude_ranges)) {
                data_rel32_code_ptrs.push_back(rec.target_vaddr);
            }
        }
    }

    // Scan .text for jal targets and indirect jr != $ra jump table candidates
    std::unordered_set<uint32_t> jal_targets;
    struct PendingJt {
        uint32_t jr_vaddr;
        uint32_t table_addr;
        uint8_t  jump_reg;
        uint32_t bound_limit;
    };
    std::vector<PendingJt> pending_jts;
    std::unordered_set<uint32_t> jt_starts;

    for (uint32_t va = text_start; va < text_end; va += 4u) {
        if (is_excluded(va, exclude_ranges)) {
            continue;
        }
        const uint32_t w  = mem.read32(va);
        const uint32_t op = (w >> 26) & 0x3Fu;
        if (op == 0x03u) { // jal
            const uint32_t tgt = ((va + 4u) & 0xF0000000u) | ((w & 0x03FFFFFFu) << 2);
            if (is_valid_code(tgt, text_start, text_end, exclude_ranges) &&
                out.stub_map.find(tgt) == out.stub_map.end()) {
                jal_targets.insert(tgt);
            }
        } else if (op == 0x00u && (w & 0x3Fu) == 0x08u) { // jr
            const uint8_t rs = static_cast<uint8_t>((w >> 21) & 0x1Fu);
            if (rs != 31u) {
                uint32_t tbl_addr = 0;
                if (resolve_jump_table_base(mem, va, text_start, rs, tbl_addr)) {
                    auto it = rel32_map.find(tbl_addr);
                    if (it != rel32_map.end() &&
                        is_valid_code(it->second, text_start, text_end, exclude_ranges)) {
                        const uint32_t bound = find_jump_table_bound(mem, va, text_start);
                        pending_jts.push_back(PendingJt{va, tbl_addr, rs, bound});
                        jt_starts.insert(tbl_addr);
                    }
                }
            }
        }
    }

    // Extract jump table entries and mark their .rodata/.data slots
    std::unordered_set<uint32_t> jump_table_slots;
    std::unordered_map<uint32_t, JumpTable> jt_by_jr;
    for (const auto& pj : pending_jts) {
        JumpTable jt;
        jt.jr_vaddr   = pj.jr_vaddr;
        jt.table_addr = pj.table_addr;
        jt.jump_reg   = pj.jump_reg;

        for (uint32_t i = 0; i < 4096u; ++i) {
            if (pj.bound_limit > 0 && i >= pj.bound_limit) {
                break;
            }
            const uint32_t slot = pj.table_addr + i * 4u;
            if (i > 0 && jt_starts.count(slot)) {
                break;
            }
            auto it = rel32_map.find(slot);
            if (it == rel32_map.end()) {
                break;
            }
            const uint32_t tgt = it->second;
            if (!is_valid_code(tgt, text_start, text_end, exclude_ranges)) {
                break;
            }
            if (pj.bound_limit == 0 && i > 0 && jal_targets.count(tgt)) {
                break;
            }
            jt.targets.push_back(tgt);
            jump_table_slots.insert(slot);
        }

        if (!jt.targets.empty()) {
            jt_by_jr[jt.jr_vaddr] = jt;
            out.jump_tables.push_back(std::move(jt));
        }
    }

    // Seed initial function entries
    std::set<uint32_t> seeds;
    if (is_valid_code(prx.entry_vaddr, text_start, text_end, exclude_ranges)) {
        seeds.insert(prx.entry_vaddr);
    }
    for (const auto& exp : prx.exports) {
        if (!exp.is_var && is_valid_code(exp.vaddr, text_start, text_end, exclude_ranges)) {
            seeds.insert(exp.vaddr);
        }
    }
    for (uint32_t tgt : jal_targets) {
        seeds.insert(tgt);
    }
    for (uint32_t slot : data_rel32_code_ptrs) {
        if (jump_table_slots.count(slot) == 0) {
            seeds.insert(rel32_map[slot]);
        }
    }

    out.function_entries = seeds;

    // Helper: trace reachable instruction addresses of a function to find covered code & new seeds
    std::unordered_set<uint32_t> covered_code;
    auto trace_function_reachability = [&](uint32_t entry, std::set<uint32_t>& new_seeds) {
        std::unordered_set<uint32_t> visited_pcs;
        std::queue<uint32_t> q;
        q.push(entry);

        while (!q.empty()) {
            uint32_t pc = q.front();
            q.pop();

            while (true) {
                if (!visited_pcs.insert(pc).second) {
                    break;
                }
                if (!is_valid_code(pc, text_start, text_end, exclude_ranges)) {
                    break;
                }
                covered_code.insert(pc);
                const DecodedInsn d = decode_allegrex(mem.read32(pc), pc);
                if (d.op == OpCode::Invalid) {
                    out.unhandled_opcodes.push_back(UnhandledOpcode{pc, d.raw});
                    break;
                }

                if (d.has_delay_slot) {
                    const uint32_t ds_pc = pc + 4u;
                    if (is_valid_code(ds_pc, text_start, text_end, exclude_ranges)) {
                        covered_code.insert(ds_pc);
                        const DecodedInsn ds = decode_allegrex(mem.read32(ds_pc), ds_pc);
                        if (ds.op == OpCode::Invalid) {
                            out.unhandled_opcodes.push_back(UnhandledOpcode{ds_pc, ds.raw});
                        }
                    }

                    if (d.op == OpCode::Jal) {
                        if (out.stub_map.find(d.target) == out.stub_map.end() &&
                            is_valid_code(d.target, text_start, text_end, exclude_ranges) &&
                            out.function_entries.count(d.target) == 0) {
                            new_seeds.insert(d.target);
                        }
                        pc += 8u;
                        continue;
                    }
                    if (d.op == OpCode::Jalr) {
                        pc += 8u;
                        continue;
                    }
                    if (d.is_branch) {
                        if (is_valid_code(d.target, text_start, text_end, exclude_ranges)) {
                            q.push(d.target);
                        }
                        if (d.is_call && is_valid_code(d.target, text_start, text_end, exclude_ranges) &&
                            out.function_entries.count(d.target) == 0) {
                            // bltzal/bgezal used as local PIC or call
                        }
                        pc += 8u;
                        continue;
                    }
                    if (d.op == OpCode::J) {
                        if (d.target != entry &&
                            (out.function_entries.count(d.target) != 0 ||
                             out.stub_map.find(d.target) != out.stub_map.end())) {
                            // Tail call
                            break;
                        }
                        if (is_valid_code(d.target, text_start, text_end, exclude_ranges)) {
                            q.push(d.target);
                        }
                        break;
                    }
                    if (d.op == OpCode::Jr) {
                        if (!d.is_return) {
                            auto jt_it = jt_by_jr.find(pc);
                            if (jt_it != jt_by_jr.end()) {
                                for (uint32_t t : jt_it->second.targets) {
                                    q.push(t);
                                }
                            }
                        }
                        break;
                    }
                    break;
                }

                if (d.op == OpCode::Break) {
                    break;
                }

                pc += 4u;
                // Stop fallthrough if we hit another function entry
                if (pc != entry && out.function_entries.count(pc) != 0) {
                    break;
                }
            }
        }
    };

    // Fixpoint loop: expand known functions, then discover uncovered addiu $sp, $sp, -N prologues
    std::set<uint32_t> processed_entries;
    bool changed = true;
    while (changed) {
        changed = false;
        std::set<uint32_t> to_process;
        for (uint32_t e : out.function_entries) {
            if (processed_entries.count(e) == 0) {
                to_process.insert(e);
            }
        }
        if (!to_process.empty()) {
            changed = true;
            std::set<uint32_t> discovered;
            for (uint32_t e : to_process) {
                processed_entries.insert(e);
                trace_function_reachability(e, discovered);
            }
            for (uint32_t ns : discovered) {
                out.function_entries.insert(ns);
            }
            continue;
        }

        // Scan .text for uncovered addiu $sp, $sp, -N prologues
        for (uint32_t va = text_start; va < text_end; va += 4u) {
            if (is_excluded(va, exclude_ranges) || covered_code.count(va) != 0) {
                continue;
            }
            const uint32_t w  = mem.read32(va);
            const uint32_t op = (w >> 26) & 0x3Fu;
            const uint8_t  rs = static_cast<uint8_t>((w >> 21) & 0x1Fu);
            const uint8_t  rt = static_cast<uint8_t>((w >> 16) & 0x1Fu);
            if (op == 0x09u && rs == 29u && rt == 29u && s16(w) < 0) {
                out.function_entries.insert(va);
                changed = true;
            }
        }

        // Scan covered .text instructions for lui + addiu/ori pairs materializing uncovered .text function pointers
        auto is_valid_leaf_candidate = [&](uint32_t entry) -> bool {
            std::unordered_set<uint32_t> visited_pcs;
            std::queue<uint32_t> q;
            q.push(entry);
            uint32_t insn_count = 0;
            bool saw_terminator = false;

            while (!q.empty()) {
                uint32_t pc = q.front();
                q.pop();

                while (true) {
                    if (!visited_pcs.insert(pc).second) {
                        break;
                    }
                    if (++insn_count > 2048u || !is_valid_code(pc, text_start, text_end, exclude_ranges)) {
                        return false;
                    }
                    const DecodedInsn d = decode_allegrex(mem.read32(pc), pc);
                    if (d.op == OpCode::Invalid) {
                        return false;
                    }
                    if (d.has_delay_slot) {
                        const uint32_t ds_pc = pc + 4u;
                        if (!is_valid_code(ds_pc, text_start, text_end, exclude_ranges)) {
                            return false;
                        }
                        const DecodedInsn ds = decode_allegrex(mem.read32(ds_pc), ds_pc);
                        if (ds.op == OpCode::Invalid) {
                            return false;
                        }
                        if (d.op == OpCode::Jal || d.op == OpCode::Jalr) {
                            pc += 8u;
                            continue;
                        }
                        if (d.is_branch) {
                            if (is_valid_code(d.target, text_start, text_end, exclude_ranges)) {
                                q.push(d.target);
                            }
                            pc += 8u;
                            continue;
                        }
                        if (d.op == OpCode::J) {
                            saw_terminator = true;
                            if (d.target != entry &&
                                out.function_entries.count(d.target) == 0 &&
                                out.stub_map.find(d.target) == out.stub_map.end() &&
                                is_valid_code(d.target, text_start, text_end, exclude_ranges)) {
                                q.push(d.target);
                            }
                            break;
                        }
                        if (d.op == OpCode::Jr) {
                            saw_terminator = true;
                            break;
                        }
                        break;
                    }
                    if (d.op == OpCode::Break) {
                        saw_terminator = true;
                        break;
                    }
                    pc += 4u;
                    if (pc != entry && out.function_entries.count(pc) != 0) {
                        saw_terminator = true;
                        break;
                    }
                }
            }
            return saw_terminator;
        };

        for (uint32_t va = text_start; va < text_end; va += 4u) {
            if (covered_code.count(va) == 0) {
                continue;
            }
            const uint32_t w  = mem.read32(va);
            const uint32_t op = (w >> 26) & 0x3Fu;
            const uint8_t  rs = static_cast<uint8_t>((w >> 21) & 0x1Fu);
            const uint8_t  rt = static_cast<uint8_t>((w >> 16) & 0x1Fu);
            if ((op != 0x09u && op != 0x0Du) || rs == 0u || rt == 0u) {
                continue;
            }
            if (op == 0x09u && rs == 29u) {
                continue;
            }
            const int32_t lo = (op == 0x09u) ? s16(w) : static_cast<int32_t>(w & 0xFFFFu);
            uint32_t target_addr = 0;
            if (!resolve_lui_addiu_chain(mem, va, text_start, rs, lo, target_addr)) {
                continue;
            }
            if (!is_valid_code(target_addr, text_start, text_end, exclude_ranges) ||
                out.stub_map.find(target_addr) != out.stub_map.end() ||
                covered_code.count(target_addr) != 0 ||
                out.function_entries.count(target_addr) != 0) {
                continue;
            }
            if (is_valid_leaf_candidate(target_addr)) {
                out.function_entries.insert(target_addr);
                changed = true;
            }
        }
    }

    if (!out.unhandled_opcodes.empty()) {
        // Deduplicate unhandled opcodes by vaddr
        std::sort(out.unhandled_opcodes.begin(), out.unhandled_opcodes.end(),
            [](const UnhandledOpcode& a, const UnhandledOpcode& b) { return a.vaddr < b.vaddr; });
        out.unhandled_opcodes.erase(
            std::unique(out.unhandled_opcodes.begin(), out.unhandled_opcodes.end(),
                [](const UnhandledOpcode& a, const UnhandledOpcode& b) { return a.vaddr == b.vaddr; }),
            out.unhandled_opcodes.end());
        if (err_out) {
            *err_out = "Encountered unhandled Allegrex opcodes during CFG discovery";
        }
        return false;
    }

    for (uint32_t entry : out.function_entries) {
        out.function_names[entry] = make_fn_name(entry);
    }

    // Build exact per-function BasicBlocks
    out.functions.reserve(out.function_entries.size());
    for (uint32_t entry : out.function_entries) {
        LiftedFunction fn;
        fn.entry_vaddr = entry;
        fn.name        = out.function_names[entry];

        // Pass 1: find all block leaders inside fn
        std::set<uint32_t> leaders;
        std::unordered_set<uint32_t> visited_insns;
        std::queue<uint32_t> q;
        leaders.insert(entry);
        q.push(entry);

        while (!q.empty()) {
            uint32_t pc = q.front();
            q.pop();

            while (true) {
                if (!visited_insns.insert(pc).second) {
                    break;
                }
                if (!is_valid_code(pc, text_start, text_end, exclude_ranges)) {
                    if (err_out) {
                        char buf[128];
                        std::snprintf(buf, sizeof(buf),
                            "Function 0x%08X reached invalid/excluded PC 0x%08X", entry, pc);
                        *err_out = buf;
                    }
                    return false;
                }

                const DecodedInsn d = decode_allegrex(mem.read32(pc), pc);
                if (d.op == OpCode::Invalid) {
                    out.unhandled_opcodes.push_back(UnhandledOpcode{pc, d.raw});
                    if (err_out) {
                        *err_out = "Unhandled opcode in function CFG pass";
                    }
                    return false;
                }

                if (d.has_delay_slot) {
                    const uint32_t ds_pc = pc + 4u;
                    if (!is_valid_code(ds_pc, text_start, text_end, exclude_ranges)) {
                        if (err_out) {
                            *err_out = "Delay slot outside valid .text";
                        }
                        return false;
                    }
                    const DecodedInsn ds = decode_allegrex(mem.read32(ds_pc), ds_pc);
                    if (ds.op == OpCode::Invalid) {
                        out.unhandled_opcodes.push_back(UnhandledOpcode{ds_pc, ds.raw});
                        if (err_out) {
                            *err_out = "Unhandled opcode in delay slot";
                        }
                        return false;
                    }

                    if (d.op == OpCode::Jal || d.op == OpCode::Jalr) {
                        const uint32_t fall = pc + 8u;
                        leaders.insert(fall);
                        q.push(fall);
                        break;
                    }
                    if (d.is_branch) {
                        const uint32_t fall = pc + 8u;
                        leaders.insert(d.target);
                        leaders.insert(fall);
                        q.push(d.target);
                        q.push(fall);
                        break;
                    }
                    if (d.op == OpCode::J) {
                        const bool is_tail = (d.target != entry) &&
                            (out.function_entries.count(d.target) != 0 ||
                             out.stub_map.find(d.target) != out.stub_map.end());
                        if (!is_tail) {
                            leaders.insert(d.target);
                            q.push(d.target);
                        }
                        break;
                    }
                    if (d.op == OpCode::Jr) {
                        if (!d.is_return) {
                            auto jt_it = jt_by_jr.find(pc);
                            if (jt_it != jt_by_jr.end()) {
                                fn.jump_tables[pc] = jt_it->second;
                                for (uint32_t t : jt_it->second.targets) {
                                    leaders.insert(t);
                                    q.push(t);
                                }
                            }
                        }
                        break;
                    }
                    break;
                }

                if (d.op == OpCode::Break) {
                    break;
                }

                pc += 4u;
                if (pc != entry && out.function_entries.count(pc) != 0) {
                    break;
                }
            }
        }

        // Pass 2: construct BasicBlock objects for each leader
        for (uint32_t leader : leaders) {
            BasicBlock bb;
            bb.start_vaddr = leader;

            uint32_t pc = leader;
            while (true) {
                const DecodedInsn d = decode_allegrex(mem.read32(pc), pc);
                bb.insns.push_back(d);

                if (d.has_delay_slot) {
                    const DecodedInsn ds = decode_allegrex(mem.read32(pc + 4u), pc + 4u);
                    bb.insns.push_back(ds);
                    bb.end_vaddr = pc + 8u;

                    if (d.op == OpCode::Jal || d.op == OpCode::Jalr) {
                        bb.succs.push_back(pc + 8u);
                    } else if (d.is_branch) {
                        bb.succs.push_back(d.target);
                        bb.succs.push_back(pc + 8u);
                        fn.local_labels.insert(d.target);
                    } else if (d.op == OpCode::J) {
                        const bool is_tail = (d.target != entry) &&
                            (out.function_entries.count(d.target) != 0 ||
                             out.stub_map.find(d.target) != out.stub_map.end());
                        if (!is_tail) {
                            bb.succs.push_back(d.target);
                            fn.local_labels.insert(d.target);
                        }
                    } else if (d.op == OpCode::Jr && !d.is_return) {
                        auto jt_it = fn.jump_tables.find(pc);
                        if (jt_it != fn.jump_tables.end()) {
                            for (uint32_t t : jt_it->second.targets) {
                                bb.succs.push_back(t);
                                fn.local_labels.insert(t);
                            }
                        }
                    }
                    break;
                }

                if (d.op == OpCode::Break) {
                    bb.end_vaddr = pc + 4u;
                    break;
                }

                pc += 4u;
                if (leaders.count(pc) != 0) {
                    bb.end_vaddr = pc;
                    bb.succs.push_back(pc);
                    break;
                }
                if (pc != entry && out.function_entries.count(pc) != 0) {
                    bb.end_vaddr = pc;
                    break;
                }
            }

            fn.blocks.emplace(leader, std::move(bb));
        }

        // Only add local labels for targets that are actual blocks
        for (auto it = fn.local_labels.begin(); it != fn.local_labels.end();) {
            if (fn.blocks.find(*it) == fn.blocks.end()) {
                it = fn.local_labels.erase(it);
            } else {
                ++it;
            }
        }

        out.functions.push_back(std::move(fn));
    }

    return true;
}

} // namespace allegrex_recomp
