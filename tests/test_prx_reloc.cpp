#include "psp_hle/nid_table.hpp"
#include "psp_hle/prx_loader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace psp_hle;

#define SF_CHECK(cond)                                                                         \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            std::abort();                                                                      \
        }                                                                                      \
    } while (0)

namespace {

void wr16(std::vector<uint8_t>& b, size_t off, uint16_t v) {
    b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

void wr32(std::vector<uint8_t>& b, size_t off, uint32_t v) {
    b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void write_shdr(std::vector<uint8_t>& b, size_t off, uint32_t name, uint32_t type,
                uint32_t flags, uint32_t addr, uint32_t offset, uint32_t size,
                uint32_t link, uint32_t info, uint32_t align, uint32_t entsz) {
    wr32(b, off + 0, name);
    wr32(b, off + 4, type);
    wr32(b, off + 8, flags);
    wr32(b, off + 12, addr);
    wr32(b, off + 16, offset);
    wr32(b, off + 20, size);
    wr32(b, off + 24, link);
    wr32(b, off + 28, info);
    wr32(b, off + 32, align);
    wr32(b, off + 36, entsz);
}

} // namespace

int main() {
    // Verify 267 audited NIDs are registered
    SF_CHECK(NidTable::known_entries().size() == 267);
    SF_CHECK(NidTable::global().find_known(0x446d8de6u) != nullptr); // sceKernelCreateThread

    // Synthesize minimal ELF32 PSP PRX (e_type=0xFFA0)
    // Layout in file/vaddr:
    //   0x000..0x034: Elf32_Ehdr
    //   0x034..0x054: Elf32_Phdr (PT_LOAD vaddr=0, offset=0x80, filesz=0x180, memsz=0x180)
    //   0x080..0x0C0: .text (vaddr 0x00..0x40)
    //     +0x00: jal 0x00000020 -> 0x0C000008 (R_MIPS_26)
    //     +0x04: lui $a0, 0x0001 -> 0x3C040001 (R_MIPS_HI16)
    //     +0x08: addiu $a0, $a0, -16 -> 0x2484FFF0 (R_MIPS_LO16 -> 0x00010000 - 16 = 0x0000FFF0)
    //   0x0C0..0x0C8: .data (vaddr 0x40..0x48)
    //     +0x00: 0x00000020 (R_MIPS_32)
    //   0x0C8..0x0FC: .rodata.sceModuleInfo (vaddr 0x48..0x7C)
    //   0x100..0x110: .lib.ent (vaddr 0x80..0x90)
    //   0x110..0x118: export table (vaddr 0x90..0x98): nid=0xd632acdb, addr=0x00000000
    //   0x118..0x12C: .lib.stub (vaddr 0x98..0xAC)
    //   0x12C..0x138: "sceKernel" + nid + stub (vaddr 0xAC..0xB8)
    //   0x200..0x220: .rel.text (4 entries * 8 = 32B)
    //   0x220..0x228: .rel.data (1 entry * 8 = 8B)
    //   0x228..0x2A0: .shstrtab
    //   0x2A0..0x400: Section headers (8 sections)
    std::vector<uint8_t> elf(0x480, 0);
    elf[0] = 0x7F; elf[1] = 'E'; elf[2] = 'L'; elf[3] = 'F';
    elf[4] = 1; elf[5] = 1; elf[6] = 1;
    wr16(elf, 16, ET_PSP_PRX);
    wr16(elf, 18, 8);
    wr32(elf, 20, 1);
    wr32(elf, 24, 0x00000000u); // e_entry
    wr32(elf, 28, 0x34u);       // e_phoff
    wr32(elf, 32, 0x2A0u);      // e_shoff
    wr16(elf, 40, 52);
    wr16(elf, 42, 32);
    wr16(elf, 44, 1);
    wr16(elf, 46, 40);
    wr16(elf, 48, 9);
    wr16(elf, 50, 8);

    // PHDR[0]
    wr32(elf, 0x34 + 0, 1);     // PT_LOAD
    wr32(elf, 0x34 + 4, 0x80);
    wr32(elf, 0x34 + 8, 0x0);
    wr32(elf, 0x34 + 16, 0x180);
    wr32(elf, 0x34 + 20, 0x180);
    wr32(elf, 0x34 + 24, 7);

    // .text at 0x80 (vaddr 0x00)
    wr32(elf, 0x80 + 0x00, 0x0C000008u); // jal 0x20
    wr32(elf, 0x80 + 0x04, 0x3C040001u); // lui $a0, 1
    wr32(elf, 0x80 + 0x08, 0x2484FFF0u); // addiu $a0, $a0, -16 (0xFFF0)

    // .data at 0xC0 (vaddr 0x40)
    wr32(elf, 0x80 + 0x40, 0x00000020u);

    // .rodata.sceModuleInfo at 0xC8 (vaddr 0x48)
    std::memcpy(elf.data() + 0x80 + 0x4C, "TestPrx", 7);
    wr32(elf, 0x80 + 0x48 + 32, 0x08804040u); // gp

    // .lib.ent at 0x100 (vaddr 0x80)
    elf[0x80 + 0x80 + 8] = 4;
    elf[0x80 + 0x80 + 9] = 0;
    wr16(elf, 0x80 + 0x80 + 10, 1);
    wr32(elf, 0x80 + 0x80 + 12, 0x08804090u);
    wr32(elf, 0x80 + 0x90, 0xd632acdbu); // module_start
    wr32(elf, 0x80 + 0x94, 0x08804000u);

    // .lib.stub at 0x118 (vaddr 0x98)
    wr32(elf, 0x80 + 0x98 + 0, 0x088040ACu);
    wr16(elf, 0x80 + 0x98 + 4, 0x0011);
    wr16(elf, 0x80 + 0x98 + 6, 0x4001);
    elf[0x80 + 0x98 + 8] = 5;
    wr16(elf, 0x80 + 0x98 + 10, 1);
    wr32(elf, 0x80 + 0x98 + 12, 0x088040B4u);
    wr32(elf, 0x80 + 0x98 + 16, 0x08804020u);
    std::memcpy(elf.data() + 0x80 + 0xAC, "sceCtrl", 8);
    wr32(elf, 0x80 + 0xB4, 0x1f803938u);

    // .rel.text at 0x200
    wr32(elf, 0x200 + 0, 0x00u); wr32(elf, 0x200 + 4, R_MIPS_26);
    wr32(elf, 0x200 + 8, 0x04u); wr32(elf, 0x200 + 12, R_MIPS_HI16);
    wr32(elf, 0x200 + 16, 0x08u); wr32(elf, 0x200 + 20, R_MIPS_LO16);

    // .rel.data at 0x220
    wr32(elf, 0x220 + 0, 0x40u); wr32(elf, 0x220 + 4, R_MIPS_32);

    // .shstrtab at 0x228
    const char strtab[] = "\0.text\0.data\0.rel.text\0.rel.data\0.rodata.sceModuleInfo\0.lib.ent\0.lib.stub\0.shstrtab\0";
    std::memcpy(elf.data() + 0x228, strtab, sizeof(strtab));

    // Section headers at 0x2A0
    write_shdr(elf, 0x2A0 + 0 * 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    write_shdr(elf, 0x2A0 + 1 * 40, 1, 1, 6, 0x00, 0x80, 0x40, 0, 0, 4, 0);
    write_shdr(elf, 0x2A0 + 2 * 40, 7, 1, 3, 0x40, 0xC0, 0x08, 0, 0, 4, 0);
    write_shdr(elf, 0x2A0 + 3 * 40, 13, SHT_PRXRELOC, 0, 0, 0x200, 24, 0, 1, 4, 8);
    write_shdr(elf, 0x2A0 + 4 * 40, 23, SHT_PRXRELOC, 0, 0, 0x220, 8, 0, 2, 4, 8);
    write_shdr(elf, 0x2A0 + 5 * 40, 33, 1, 2, 0x48, 0xC8, 52, 0, 0, 4, 0);
    write_shdr(elf, 0x2A0 + 6 * 40, 55, 1, 2, 0x80, 0x100, 16, 0, 0, 4, 0);
    write_shdr(elf, 0x2A0 + 7 * 40, 64, 1, 2, 0x98, 0x118, 20, 0, 0, 4, 0);
    write_shdr(elf, 0x2A0 + 8 * 40, 74, 3, 0, 0, 0x228, sizeof(strtab), 0, 0, 1, 0);

    GuestMemory mem;
    LoadedPrx prx;
    std::string err;
    const uint32_t base = 0x08804000u;
    const bool ok = load_prx_from_bytes(elf.data(), elf.size(), base, mem, prx, &err);
    SF_CHECK(ok && err.empty());
    SF_CHECK(prx.relocations_applied == 4);
    SF_CHECK(prx.entry_vaddr == base);
    SF_CHECK(prx.modname == "TestPrx");
    SF_CHECK(prx.exports.size() == 1 && prx.exports[0].nid == 0xd632acdbu);
    SF_CHECK(prx.imports.size() == 1 && prx.imports[0].library == "sceCtrl");

    // Check R_MIPS_26: target = 0x08804020 -> ((0x08804020 >> 2) & 0x03FFFFFF) | 0x0C000000
    SF_CHECK(mem.read32(base + 0x00u) == (0x0C000000u | ((0x08804020u >> 2) & 0x03FFFFFFu)));

    // Check R_MIPS_HI16 + R_MIPS_LO16 with negative lo16 (-16):
    // 0x0000FFF0 + 0x08804000 = 0x08813FF0 -> hi = 0x0881, lo = 0x3FF0
    const uint32_t patched_lui   = mem.read32(base + 0x04u);
    const uint32_t patched_addiu = mem.read32(base + 0x08u);
    const uint32_t hi = patched_lui & 0xFFFFu;
    const int32_t  lo = static_cast<int16_t>(patched_addiu & 0xFFFFu);
    const uint32_t reconstructed = (hi << 16) + static_cast<uint32_t>(lo);
    SF_CHECK(reconstructed == 0x08813FF0u);

    // Check R_MIPS_32: 0x00000020 + 0x08804000 = 0x08804020
    SF_CHECK(mem.read32(base + 0x40u) == 0x08804020u);

    std::printf("[test_prx_reloc] PASS\n");
    return 0;
}
