#include "psp_hle/prx_loader.hpp"

#include "psp_hle/io_hle.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

namespace psp_hle {

namespace {

uint16_t rd16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t rd32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

struct PendingHi16 {
    uint32_t target_vaddr = 0;
    uint32_t insn         = 0;
    uint32_t reloc_base   = 0;
    uint8_t  val_base     = 0;
};

} // namespace

bool load_prx_from_bytes(
    const uint8_t* elf_data,
    size_t         elf_size,
    uint32_t       base_addr,
    GuestMemory&   mem,
    LoadedPrx&     out,
    std::string*   err_out) {
    out = LoadedPrx{};
    out.base_addr = base_addr;

    if (!elf_data || elf_size < 52) {
        if (err_out) *err_out = "PRX/ELF data too small";
        return false;
    }
    if (elf_data[0] != 0x7F || elf_data[1] != 'E' || elf_data[2] != 'L' || elf_data[3] != 'F') {
        if (err_out) *err_out = "Invalid ELF magic (expected \\x7FELF)";
        return false;
    }
    if (elf_data[4] != 1 || elf_data[5] != 1) {
        if (err_out) *err_out = "Unsupported ELF class/endianness (expected ELF32 LE)";
        return false;
    }

    const uint16_t e_type      = rd16(elf_data + 16);
    const uint16_t e_machine   = rd16(elf_data + 18);
    const uint32_t e_entry     = rd32(elf_data + 24);
    const uint32_t e_phoff     = rd32(elf_data + 28);
    const uint32_t e_shoff     = rd32(elf_data + 32);
    const uint16_t e_phentsize = rd16(elf_data + 42);
    const uint16_t e_phnum     = rd16(elf_data + 44);
    const uint16_t e_shentsize = rd16(elf_data + 46);
    const uint16_t e_shnum     = rd16(elf_data + 48);
    const uint16_t e_shstrndx  = rd16(elf_data + 50);

    if (e_machine != 8u) {
        if (err_out) *err_out = "Unsupported ELF machine (expected MIPS = 8)";
        return false;
    }
    if (e_type != ET_PSP_PRX && e_type != 2u) {
        if (err_out) *err_out = "Unsupported ELF type (expected 0xFFA0 PRX or 0x0002 EXEC)";
        return false;
    }

    const uint32_t load_base = (e_type == ET_PSP_PRX) ? base_addr : 0u;
    out.entry_vaddr = load_base + e_entry;

    // 1. Parse and load PT_LOAD program headers
    if (e_phoff + static_cast<size_t>(e_phnum) * e_phentsize > elf_size) {
        if (err_out) *err_out = "ELF program headers out of bounds";
        return false;
    }

    uint32_t max_end = 0;
    for (uint16_t i = 0; i < e_phnum; ++i) {
        const uint8_t* p = elf_data + e_phoff + static_cast<size_t>(i) * e_phentsize;
        ElfSegment seg;
        seg.type   = rd32(p + 0);
        seg.offset = rd32(p + 4);
        seg.vaddr  = rd32(p + 8);
        seg.paddr  = rd32(p + 12);
        seg.filesz = rd32(p + 16);
        seg.memsz  = rd32(p + 20);
        seg.flags  = rd32(p + 24);
        seg.align  = rd32(p + 28);
        out.segments.push_back(seg);

        if (seg.type == 1u) { // PT_LOAD
            if (static_cast<size_t>(seg.offset) + seg.filesz > elf_size) {
                if (err_out) *err_out = "PT_LOAD segment exceeds ELF size";
                return false;
            }
            const uint32_t dst_vaddr = load_base + seg.vaddr;
            if (!mem.write_bytes(dst_vaddr, elf_data + seg.offset, seg.filesz)) {
                if (err_out) *err_out = "PT_LOAD segment exceeds GuestMemory bounds";
                return false;
            }
            if (seg.memsz > seg.filesz) {
                mem.zero(dst_vaddr + seg.filesz, seg.memsz - seg.filesz);
            }
            max_end = std::max(max_end, seg.vaddr + seg.memsz);
        }
    }
    out.image_size = max_end;

    // 2. Parse Section Headers
    if (e_shoff == 0 || e_shnum == 0 ||
        e_shoff + static_cast<size_t>(e_shnum) * e_shentsize > elf_size) {
        if (err_out) *err_out = "ELF section headers missing or out of bounds";
        return false;
    }

    std::vector<uint32_t> sh_name_offsets(e_shnum, 0);
    for (uint16_t i = 0; i < e_shnum; ++i) {
        const uint8_t* s = elf_data + e_shoff + static_cast<size_t>(i) * e_shentsize;
        sh_name_offsets[i] = rd32(s + 0);
        ElfSection sec;
        sec.type      = rd32(s + 4);
        sec.flags     = rd32(s + 8);
        sec.addr      = rd32(s + 12);
        sec.offset    = rd32(s + 16);
        sec.size      = rd32(s + 20);
        sec.link      = rd32(s + 24);
        sec.info      = rd32(s + 28);
        sec.addralign = rd32(s + 32);
        sec.entsize   = rd32(s + 36);
        out.sections.push_back(std::move(sec));
    }

    if (e_shstrndx < e_shnum) {
        const auto& strsec = out.sections[e_shstrndx];
        if (static_cast<size_t>(strsec.offset) + strsec.size <= elf_size) {
            const char* strtab = reinterpret_cast<const char*>(elf_data + strsec.offset);
            for (uint16_t i = 0; i < e_shnum; ++i) {
                const uint32_t noff = sh_name_offsets[i];
                if (noff < strsec.size) {
                    size_t end = noff;
                    while (end < strsec.size && strtab[end] != '\0') ++end;
                    out.sections[i].name.assign(strtab + noff, end - noff);
                }
            }
        }
    }

    const ElfSection* modinfo_sec = nullptr;
    const ElfSection* ent_sec     = nullptr;
    const ElfSection* stub_sec    = nullptr;

    for (const auto& sec : out.sections) {
        if (sec.name == ".text") {
            out.text_vaddr = load_base + sec.addr;
            out.text_size  = sec.size;
        } else if (sec.name == ".rodata.sceModuleInfo") {
            modinfo_sec = &sec;
        } else if (sec.name == ".lib.ent") {
            ent_sec = &sec;
        } else if (sec.name == ".lib.stub") {
            stub_sec = &sec;
        }
    }

    // 3. Apply SHT_PRXRELOC (0x700000A0) relocations
    std::vector<PendingHi16> pending_hi16;
    for (const auto& sec : out.sections) {
        if (sec.type != SHT_PRXRELOC) continue;
        if (static_cast<size_t>(sec.offset) + sec.size > elf_size) {
            if (err_out) *err_out = "Relocation section out of bounds: " + sec.name;
            return false;
        }
        pending_hi16.clear();

        for (uint32_t pos = 0; pos + 8 <= sec.size; pos += 8) {
            const uint8_t* rec     = elf_data + sec.offset + pos;
            const uint32_t r_off   = rd32(rec + 0);
            const uint32_t r_info  = rd32(rec + 4);
            const uint8_t  rtype   = static_cast<uint8_t>(r_info & 0xFFu);
            const uint8_t  ofs_b   = static_cast<uint8_t>((r_info >> 8) & 0xFFu);
            const uint8_t  val_b   = static_cast<uint8_t>((r_info >> 16) & 0xFFu);

            const uint32_t ofs_seg_vaddr =
                (ofs_b < out.segments.size()) ? out.segments[ofs_b].vaddr : 0u;
            const uint32_t val_seg_vaddr =
                (val_b < out.segments.size()) ? out.segments[val_b].vaddr : 0u;

            const uint32_t target_vaddr = load_base + ofs_seg_vaddr + r_off;
            const uint32_t reloc_base   = load_base + val_seg_vaddr;
            if (!mem.is_valid(target_vaddr, 4)) continue;

            const uint32_t word = mem.read32(target_vaddr);
            switch (rtype) {
                case R_MIPS_NONE:
                    break;
                case R_MIPS_32: {
                    const uint32_t new_val = word + reloc_base;
                    mem.write32(target_vaddr, new_val);
                    out.reloc_records.push_back(PrxRelocRecord{target_vaddr, new_val, rtype, sec.name});
                    ++out.relocations_applied;
                    break;
                }
                case R_MIPS_26: {
                    const uint32_t target = ((word & 0x03FFFFFFu) << 2) + reloc_base;
                    const uint32_t patched = (word & 0xFC000000u) | ((target >> 2) & 0x03FFFFFFu);
                    mem.write32(target_vaddr, patched);
                    ++out.relocations_applied;
                    break;
                }
                case R_MIPS_HI16: {
                    pending_hi16.push_back(PendingHi16{target_vaddr, word, reloc_base, val_b});
                    ++out.relocations_applied;
                    break;
                }
                case R_MIPS_LO16: {
                    const int32_t lo_s16 = static_cast<int16_t>(word & 0xFFFFu);
                    // Pair pending HI16 entries matching val_base (or all if val_base differs)
                    for (auto it = pending_hi16.begin(); it != pending_hi16.end();) {
                        if (it->val_base == val_b) {
                            const int32_t hi_s32 = static_cast<int32_t>(static_cast<uint16_t>(it->insn & 0xFFFFu)) << 16;
                            const uint32_t full = static_cast<uint32_t>(hi_s32 + lo_s16) + it->reloc_base;
                            const uint16_t new_hi = static_cast<uint16_t>((full + 0x8000u) >> 16);
                            mem.write32(it->target_vaddr, (it->insn & 0xFFFF0000u) | new_hi);
                            it = pending_hi16.erase(it);
                        } else {
                            ++it;
                        }
                    }
                    const uint16_t new_lo = static_cast<uint16_t>((static_cast<uint32_t>(lo_s16) + reloc_base) & 0xFFFFu);
                    mem.write32(target_vaddr, (word & 0xFFFF0000u) | new_lo);
                    ++out.relocations_applied;
                    break;
                }
                default:
                    if (err_out) *err_out = "Unsupported SHT_PRXRELOC type";
                    return false;
            }
        }
    }

    // 4. Parse relocated .rodata.sceModuleInfo
    if (modinfo_sec && modinfo_sec->size >= 52) {
        const uint32_t mi_va = load_base + modinfo_sec->addr;
        out.modinfo_vaddr = mi_va;
        char name_buf[29]{};
        mem.read_bytes(mi_va + 4, name_buf, 28);
        out.modname  = std::string(name_buf);
        out.gp_vaddr = mem.read32(mi_va + 32);
    }

    // 5. Parse relocated .lib.ent exports
    if (ent_sec && ent_sec->size >= 16) {
        const uint32_t ent_base = load_base + ent_sec->addr;
        uint32_t off = 0;
        while (off + 16 <= ent_sec->size) {
            const uint32_t va        = ent_base + off;
            const uint32_t name_ptr  = mem.read32(va + 0);
            const uint8_t  ent_words = mem.read8(va + 8);
            const uint8_t  var_cnt   = mem.read8(va + 9);
            const uint16_t func_cnt  = mem.read16(va + 10);
            const uint32_t tbl_ptr   = mem.read32(va + 12);

            const std::string lib_name = name_ptr ? mem.read_cstr(name_ptr, 128) : "syslib";
            const uint32_t total = static_cast<uint32_t>(func_cnt) + static_cast<uint32_t>(var_cnt);
            for (uint32_t idx = 0; idx < total; ++idx) {
                const uint32_t nid  = mem.read32(tbl_ptr + idx * 4u);
                const uint32_t addr = mem.read32(tbl_ptr + (total + idx) * 4u);
                out.exports.push_back(PrxExport{lib_name, nid, addr, idx >= func_cnt});
            }
            const uint32_t step = (ent_words >= 4) ? static_cast<uint32_t>(ent_words) * 4u : 16u;
            off += step;
        }
    }

    // 6. Parse relocated .lib.stub imports
    if (stub_sec && stub_sec->size >= 20) {
        const uint32_t stub_base = load_base + stub_sec->addr;
        uint32_t off = 0;
        while (off + 20 <= stub_sec->size) {
            const uint32_t va         = stub_base + off;
            const uint32_t name_ptr   = mem.read32(va + 0);
            const uint16_t version    = mem.read16(va + 4);
            const uint16_t attribute  = mem.read16(va + 6);
            const uint8_t  ent_words  = mem.read8(va + 8);
            const uint16_t func_cnt   = mem.read16(va + 10);
            const uint32_t nid_ptr    = mem.read32(va + 12);
            const uint32_t stub_ptr   = mem.read32(va + 16);

            const std::string lib_name = name_ptr ? mem.read_cstr(name_ptr, 128) : "";
            for (uint16_t i = 0; i < func_cnt; ++i) {
                const uint32_t nid    = mem.read32(nid_ptr + static_cast<uint32_t>(i) * 4u);
                const uint32_t s_addr = stub_ptr + static_cast<uint32_t>(i) * 8u;
                out.imports.push_back(PrxImport{lib_name, version, attribute, nid, s_addr});
            }
            const uint32_t step = (ent_words >= 5) ? static_cast<uint32_t>(ent_words) * 4u : 20u;
            off += step;
        }
    }

    return true;
}

bool load_prx_from_iso(
    const IsoReader& iso,
    std::string_view iso_path,
    uint32_t         base_addr,
    GuestMemory&     mem,
    LoadedPrx&       out,
    std::string*     err_out) {
    std::vector<uint8_t> bytes;
    if (!iso.read_file(iso_path, bytes, err_out)) {
        return false;
    }
    // The code is recompiled ahead of time, so a mod may only change data in place: same size or it is ignored.
    if (const auto* mod = find_mod_file(iso_path)) {
        std::ifstream        f(*mod, std::ios::binary);
        std::vector<uint8_t> patched((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (patched.size() == bytes.size()) bytes = std::move(patched);
    }
    return load_prx_from_bytes(bytes.data(), bytes.size(), base_addr, mem, out, err_out);
}

} // namespace psp_hle
