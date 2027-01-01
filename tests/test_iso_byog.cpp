#include "bend_common/target_config.hpp"
#include "psp_hle/iso_reader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

size_t write_dir_record(std::vector<uint8_t>& b, size_t off, uint32_t lba, uint32_t sz, uint8_t flags, const char* name, uint8_t name_len) {
    const size_t rec_len = 33u + name_len + ((name_len & 1u) == 0 ? 1u : 0u);
    b[off + 0] = static_cast<uint8_t>(rec_len);
    wr32(b, off + 2, lba);
    wr32(b, off + 10, sz);
    b[off + 25] = flags;
    b[off + 32] = name_len;
    std::memcpy(b.data() + off + 33, name, name_len);
    return rec_len;
}

std::vector<uint8_t> build_test_sfo() {
    // 2 entries: DISC_ID ("UCUS98641"), TITLE ("Test DM")
    const char keys[] = "DISC_ID\0TITLE\0";
    const char val1[] = "UCUS98641\0\0\0"; // 12B
    const char val2[] = "Test DM\0";       // 8B
    const uint32_t key_off  = 20u + 2u * 16u;
    const uint32_t data_off = key_off + sizeof(keys);
    std::vector<uint8_t> sfo(data_off + 20u, 0);
    sfo[0] = 0x00; sfo[1] = 'P'; sfo[2] = 'S'; sfo[3] = 'F';
    wr32(sfo, 4, 0x00000101u);
    wr32(sfo, 8, key_off);
    wr32(sfo, 12, data_off);
    wr32(sfo, 16, 2u);

    // Entry 0: DISC_ID
    wr16(sfo, 20, 0);
    wr16(sfo, 22, 0x0204);
    wr32(sfo, 24, 10);
    wr32(sfo, 28, 12);
    wr32(sfo, 32, 0);

    // Entry 1: TITLE
    wr16(sfo, 36, 8);
    wr16(sfo, 38, 0x0204);
    wr32(sfo, 40, 8);
    wr32(sfo, 44, 8);
    wr32(sfo, 48, 12);

    std::memcpy(sfo.data() + key_off, keys, sizeof(keys));
    std::memcpy(sfo.data() + data_off, val1, 12);
    std::memcpy(sfo.data() + data_off + 12, val2, 8);
    return sfo;
}

} // namespace

int main() {
    const auto sfo_bytes = build_test_sfo();
    const char dummy_txt[] = "HELLO_BYOG";

    // Build 22-sector synthetic ISO9660 image
    // LBA 16: PVD
    // LBA 17: Volume Descriptor Set Terminator
    // LBA 18: Root dir -> PSP_GAME (LBA 19)
    // LBA 19: PSP_GAME dir -> PARAM.SFO (LBA 20), SYSDIR (LBA 21? skip; put DUMMY.TXT at LBA 21)
    // LBA 20: PARAM.SFO
    // LBA 21: DUMMY.TXT
    std::vector<uint8_t> iso(22u * IsoReader::SECTOR_SIZE, 0);

    // PVD at LBA 16
    size_t pvd = 16u * IsoReader::SECTOR_SIZE;
    iso[pvd + 0] = 1;
    std::memcpy(iso.data() + pvd + 1, "CD001", 5);
    std::memset(iso.data() + pvd + 40, ' ', 32);
    std::memcpy(iso.data() + pvd + 40, "UCUS_98641", 10);
    wr32(iso, pvd + 80, 22u);
    // Root directory record at offset 156
    const char dot[1] = {0};
    write_dir_record(iso, pvd + 156, 18u, IsoReader::SECTOR_SIZE, 0x02u, dot, 1);

    // Terminator at LBA 17
    size_t term = 17u * IsoReader::SECTOR_SIZE;
    iso[term + 0] = 255;
    std::memcpy(iso.data() + term + 1, "CD001", 5);

    // Root dir at LBA 18
    size_t pos = 18u * IsoReader::SECTOR_SIZE;
    pos += write_dir_record(iso, pos, 18u, IsoReader::SECTOR_SIZE, 0x02u, "\x00", 1);
    pos += write_dir_record(iso, pos, 18u, IsoReader::SECTOR_SIZE, 0x02u, "\x01", 1);
    pos += write_dir_record(iso, pos, 19u, IsoReader::SECTOR_SIZE, 0x02u, "PSP_GAME", 8);

    // PSP_GAME dir at LBA 19
    pos = 19u * IsoReader::SECTOR_SIZE;
    pos += write_dir_record(iso, pos, 19u, IsoReader::SECTOR_SIZE, 0x02u, "\x00", 1);
    pos += write_dir_record(iso, pos, 18u, IsoReader::SECTOR_SIZE, 0x02u, "\x01", 1);
    pos += write_dir_record(iso, pos, 20u, static_cast<uint32_t>(sfo_bytes.size()), 0x00u, "PARAM.SFO;1", 11);
    pos += write_dir_record(iso, pos, 21u, sizeof(dummy_txt) - 1, 0x00u, "DUMMY.TXT;1", 11);

    std::memcpy(iso.data() + 20u * IsoReader::SECTOR_SIZE, sfo_bytes.data(), sfo_bytes.size());
    std::memcpy(iso.data() + 21u * IsoReader::SECTOR_SIZE, dummy_txt, sizeof(dummy_txt) - 1);

    const auto tmp_iso = std::filesystem::temp_directory_path() / "sf_test_byog.iso";
    {
        std::ofstream ofs(tmp_iso, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(iso.data()), static_cast<std::streamsize>(iso.size()));
    }

    IsoReader reader;
    std::string err;
    SF_CHECK(reader.open(tmp_iso.string(), &err));
    SF_CHECK(reader.volume_id() == "UCUS_98641");

    ParamSfoInfo sfo;
    SF_CHECK(reader.read_param_sfo(sfo, &err));
    SF_CHECK(sfo.disc_id == "UCUS98641");
    SF_CHECK(sfo.title == "Test DM");

    std::vector<uint8_t> dfile;
    SF_CHECK(reader.read_file("psp_game/dummy.txt", dfile, &err));
    SF_CHECK(std::string(dfile.begin(), dfile.end()) == "HELLO_BYOG");
    reader.close();
    std::filesystem::remove(tmp_iso);

    // Also test BendTargetConfig defaults & TOML loader
    const auto tmp_toml = std::filesystem::temp_directory_path() / "sf_test_target.toml";
    {
        std::ofstream ofs(tmp_toml);
        ofs << "disc_id = \"UCUS98641\"\n"
            << "title = \"Dark Mirror\"\n"
            << "base_addr = 0x08804000\n"
            << "cpu_mhz = 266\n"
            << "has_havok = false\n"
            << "exclude_code_ranges = [\"0x396780..0x397ce0\"]\n";
    }
    bend_common::BendTargetConfig cfg;
    SF_CHECK(bend_common::BendTargetConfig::load_from_toml(tmp_toml.string(), cfg, &err));
    SF_CHECK(cfg.disc_id == "UCUS98641");
    SF_CHECK(cfg.base_addr == 0x08804000u);
    SF_CHECK(cfg.cpu_mhz == 266u);
    SF_CHECK(!cfg.has_havok);
    SF_CHECK(cfg.is_excluded_code(0x396780u));
    SF_CHECK(!cfg.is_excluded_code(0x397CE0u));
    std::filesystem::remove(tmp_toml);

    std::printf("[test_iso_byog] PASS\n");
    return 0;
}
