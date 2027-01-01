#include "psp_hle/utility_hle.hpp"

#include "psp_hle/io_hle.hpp"
#include "psp_hle/nid_table.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <vector>

namespace psp_hle {

namespace {

enum SavedataStatus : int32_t {
    PSP_UTILITY_DIALOG_NONE     = 0,
    PSP_UTILITY_DIALOG_INIT     = 1,
    PSP_UTILITY_DIALOG_VISIBLE  = 2,
    PSP_UTILITY_DIALOG_QUIT     = 3,
    PSP_UTILITY_DIALOG_FINISHED = 4,
};

enum SavedataMode : int32_t {
    MODE_AUTOLOAD        = 0,
    MODE_AUTOSAVE        = 1,
    MODE_LOAD            = 2,
    MODE_SAVE            = 3,
    MODE_LISTLOAD        = 4,
    MODE_LISTSAVE        = 5,
    MODE_LISTDELETE      = 6,
    MODE_DELETE          = 7,
    MODE_SIZES           = 8,
    MODE_AUTODELETE      = 9,
    MODE_SINGLEDELETE    = 10,
    MODE_LIST            = 11,
    MODE_FILES           = 12,
    MODE_MAKEDATASECURE  = 13,
    MODE_MAKEDATA        = 14,
    MODE_READDATASECURE  = 15,
    MODE_READDATA        = 16,
    MODE_WRITEDATASECURE = 17,
    MODE_WRITEDATA       = 18,
    MODE_ERASESECURE     = 19,
    MODE_ERASE           = 20,
    MODE_DELETEDATA      = 21,
    MODE_GETSIZE         = 22,
};

constexpr uint32_t SCE_UTILITY_SAVEDATA_ERROR_LOAD_NO_DATA   = 0x80110307u;
constexpr uint32_t SCE_UTILITY_SAVEDATA_ERROR_DELETE_NO_DATA = 0x80110347u;
constexpr uint32_t SCE_UTILITY_SAVEDATA_ERROR_SAVE_ERROR     = 0x80110381u;
constexpr uint32_t SCE_UTILITY_SAVEDATA_ERROR_INVALID_PARAM  = 0x80110004u;

// 32-bit PSP SceUtilitySavedataParam offsets:
//   0x000..0x02F: pspUtilityDialogCommon (size=0x00, result=0x1C)
//   0x030: mode (int32)
//   0x03C: gameName[13]
//   0x04C: saveName[20]
//   0x060: saveNameList (uint32 ptr)
//   0x064: fileName[13]
//   0x074: dataBuf (uint32 ptr)
//   0x078: dataBufSize (uint32)
//   0x07C: dataSize (uint32)
//   0x080: sfoParam (0x504 bytes)
//   0x584: icon0FileData (16 bytes: buf, bufSize, size, unknown)
//   0x5D0: msFree (uint32 ptr)
//   0x5D4: msData (uint32 ptr)
//   0x5D8: utilityData (uint32 ptr)
//   0x5F4: idList (uint32 ptr)
constexpr uint32_t OFF_BASE_SIZE     = 0x000u;
constexpr uint32_t OFF_BASE_RESULT   = 0x01Cu;
constexpr uint32_t OFF_MODE          = 0x030u;
constexpr uint32_t OFF_GAME_NAME     = 0x03Cu;
constexpr uint32_t OFF_SAVE_NAME     = 0x04Cu;
constexpr uint32_t OFF_FILE_NAME     = 0x064u;
constexpr uint32_t OFF_DATA_BUF      = 0x074u;
constexpr uint32_t OFF_DATA_BUF_SIZE = 0x078u;
constexpr uint32_t OFF_DATA_SIZE     = 0x07Cu;
constexpr uint32_t OFF_SFO_PARAM     = 0x080u;
constexpr uint32_t SFO_PARAM_SIZE    = 0x504u;
constexpr uint32_t OFF_ICON0_DATA    = 0x584u;
constexpr uint32_t OFF_MS_FREE       = 0x5D0u;
constexpr uint32_t OFF_MS_DATA       = 0x5D4u;
constexpr uint32_t OFF_UTILITY_DATA  = 0x5D8u;
constexpr uint32_t OFF_ID_LIST       = 0x5F4u;
constexpr uint32_t MIN_PARAM_SIZE    = 0x5D0u;

SavedataStatus g_status      = PSP_UTILITY_DIALOG_NONE;
uint32_t       g_param_vaddr = 0u;

std::string read_fixed_cstr(const GuestMemory& mem, uint32_t vaddr, size_t max_bytes) {
    std::string out;
    out.reserve(max_bytes);
    for (size_t i = 0; i < max_bytes; ++i) {
        if (!mem.is_valid(vaddr + static_cast<uint32_t>(i), 1)) break;
        const char c = static_cast<char>(mem.read8(vaddr + static_cast<uint32_t>(i)));
        if (c == '\0') break;
        out.push_back(c);
    }
    return out;
}

std::string sanitize_component(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
            c == '"' || c == '<' || c == '>' || c == '|') {
            continue;
        }
        out.push_back(c);
    }
    return out;
}

std::filesystem::path savedata_root() {
    std::error_code ec;
    const auto root = get_ms0_root() / "PSP" / "SAVEDATA";
    std::filesystem::create_directories(root, ec);
    return root;
}

std::filesystem::path resolve_save_dir(const std::string& game_name, const std::string& save_name) {
    const std::string g = sanitize_component(game_name);
    const std::string s = sanitize_component(save_name);
    if (s == "<>" || s.empty()) {
        return savedata_root() / g;
    }
    return savedata_root() / (g + s);
}

void write_size_str(GuestMemory& mem, uint32_t vaddr, uint32_t kb) {
    char buf[8]{};
    if (kb >= 1024u) {
        std::snprintf(buf, sizeof(buf), "%u MB", kb / 1024u);
    } else {
        std::snprintf(buf, sizeof(buf), "%u KB", kb);
    }
    mem.zero(vaddr, 8);
    mem.write_bytes(vaddr, buf, std::min<size_t>(std::strlen(buf), 7));
}

uint32_t dir_size_kb(const std::filesystem::path& dir) {
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return 0u;
    uint64_t total = 0u;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) {
            total += entry.file_size(ec);
        }
    }
    if (total == 0u) return 0u;
    return static_cast<uint32_t>((total + 1023u) / 1024u);
}

uint32_t execute_savedata(GuestMemory& mem, uint32_t param_vaddr) {
    if (param_vaddr == 0u || !mem.is_valid(param_vaddr, OFF_DATA_SIZE + 4u)) {
        return SCE_UTILITY_SAVEDATA_ERROR_INVALID_PARAM;
    }

    const uint32_t struct_size = mem.read32(param_vaddr + OFF_BASE_SIZE);
    const int32_t  mode        = static_cast<int32_t>(mem.read32(param_vaddr + OFF_MODE));
    const std::string game_name = read_fixed_cstr(mem, param_vaddr + OFF_GAME_NAME, 13);
    const std::string save_name = read_fixed_cstr(mem, param_vaddr + OFF_SAVE_NAME, 20);
    const std::string file_name = read_fixed_cstr(mem, param_vaddr + OFF_FILE_NAME, 13);

    const uint32_t data_buf      = mem.read32(param_vaddr + OFF_DATA_BUF);
    const uint32_t data_buf_size = mem.read32(param_vaddr + OFF_DATA_BUF_SIZE);
    const uint32_t data_size     = mem.read32(param_vaddr + OFF_DATA_SIZE);

    const std::filesystem::path save_dir = resolve_save_dir(game_name, save_name);
    const std::string clean_file         = sanitize_component(file_name);
    const std::filesystem::path data_path =
        clean_file.empty() ? std::filesystem::path{} : (save_dir / clean_file);

    std::error_code ec;
    uint32_t result = 0u;

    switch (mode) {
        case MODE_AUTOSAVE:
        case MODE_SAVE:
        case MODE_LISTSAVE:
        case MODE_MAKEDATASECURE:
        case MODE_MAKEDATA:
        case MODE_WRITEDATASECURE:
        case MODE_WRITEDATA: {
            std::filesystem::create_directories(save_dir, ec);
            if (ec) {
                result = SCE_UTILITY_SAVEDATA_ERROR_SAVE_ERROR;
                break;
            }
            if (!data_path.empty() && data_buf != 0u && data_size > 0u) {
                if (!mem.is_valid(data_buf, data_size)) {
                    result = SCE_UTILITY_SAVEDATA_ERROR_INVALID_PARAM;
                    break;
                }
                std::ofstream ofs(data_path, std::ios::binary | std::ios::trunc);
                if (!ofs) {
                    result = SCE_UTILITY_SAVEDATA_ERROR_SAVE_ERROR;
                    break;
                }
                ofs.write(reinterpret_cast<const char*>(mem.ptr(data_buf)), data_size);
                if (!ofs.good()) {
                    result = SCE_UTILITY_SAVEDATA_ERROR_SAVE_ERROR;
                    break;
                }
            }
            // Write SFO_PARAM.BIN (sfoParam: 0x504 bytes) if provided.
            if (struct_size >= OFF_SFO_PARAM + SFO_PARAM_SIZE &&
                mem.is_valid(param_vaddr + OFF_SFO_PARAM, SFO_PARAM_SIZE)) {
                std::ofstream sfo_ofs(save_dir / "SFO_PARAM.BIN", std::ios::binary | std::ios::trunc);
                if (sfo_ofs) {
                    sfo_ofs.write(reinterpret_cast<const char*>(mem.ptr(param_vaddr + OFF_SFO_PARAM)),
                                  SFO_PARAM_SIZE);
                }
            }
            // Write ICON0.PNG if provided.
            if (struct_size >= MIN_PARAM_SIZE && mem.is_valid(param_vaddr + OFF_ICON0_DATA, 12)) {
                const uint32_t icon_buf  = mem.read32(param_vaddr + OFF_ICON0_DATA + 0u);
                const uint32_t icon_size = mem.read32(param_vaddr + OFF_ICON0_DATA + 8u);
                if (icon_buf != 0u && icon_size > 0u && mem.is_valid(icon_buf, icon_size)) {
                    std::ofstream icon_ofs(save_dir / "ICON0.PNG", std::ios::binary | std::ios::trunc);
                    if (icon_ofs) {
                        icon_ofs.write(reinterpret_cast<const char*>(mem.ptr(icon_buf)), icon_size);
                    }
                }
            }
            result = 0u;
            break;
        }

        case MODE_AUTOLOAD:
        case MODE_LOAD:
        case MODE_LISTLOAD:
        case MODE_READDATASECURE:
        case MODE_READDATA: {
            if (data_path.empty() || !std::filesystem::exists(data_path, ec)) {
                result = SCE_UTILITY_SAVEDATA_ERROR_LOAD_NO_DATA;
                break;
            }
            const uint64_t fsize = std::filesystem::file_size(data_path, ec);
            if (ec) {
                result = SCE_UTILITY_SAVEDATA_ERROR_LOAD_NO_DATA;
                break;
            }
            const uint32_t to_read = static_cast<uint32_t>(std::min<uint64_t>(fsize, data_buf_size));
            if (to_read > 0u && (data_buf == 0u || !mem.is_valid(data_buf, to_read))) {
                result = SCE_UTILITY_SAVEDATA_ERROR_INVALID_PARAM;
                break;
            }
            if (to_read > 0u) {
                std::ifstream ifs(data_path, std::ios::binary);
                if (!ifs) {
                    result = SCE_UTILITY_SAVEDATA_ERROR_LOAD_NO_DATA;
                    break;
                }
                ifs.read(reinterpret_cast<char*>(mem.ptr(data_buf)), to_read);
            }
            mem.write32(param_vaddr + OFF_DATA_SIZE, to_read);
            // Restore sfoParam (0x504 bytes) from SFO_PARAM.BIN if present.
            if (struct_size >= OFF_SFO_PARAM + SFO_PARAM_SIZE &&
                mem.is_valid(param_vaddr + OFF_SFO_PARAM, SFO_PARAM_SIZE)) {
                const auto sfo_path = save_dir / "SFO_PARAM.BIN";
                if (std::filesystem::exists(sfo_path, ec)) {
                    std::ifstream sfo_ifs(sfo_path, std::ios::binary);
                    if (sfo_ifs) {
                        sfo_ifs.read(reinterpret_cast<char*>(mem.ptr(param_vaddr + OFF_SFO_PARAM)),
                                     SFO_PARAM_SIZE);
                    }
                } else if (to_read > 0u) {
                    // Fallback for saves created without SFO_PARAM.BIN: copy leading ASCII profile name
                    // from DATA.BIN into sfoParam.savedataTitle (offset 0x80 inside sfoParam).
                    std::string title;
                    for (uint32_t i = 0; i < std::min<uint32_t>(to_read, 127u); ++i) {
                        const uint8_t ch = mem.read8(data_buf + i);
                        if (ch == 0u) break;
                        if (ch < 0x20u || ch >= 0x7Fu) {
                            title.clear();
                            break;
                        }
                        title.push_back(static_cast<char>(ch));
                    }
                    if (!title.empty()) {
                        mem.zero(param_vaddr + OFF_SFO_PARAM + 0x80u, 128u);
                        mem.write_bytes(param_vaddr + OFF_SFO_PARAM + 0x80u, title.data(), title.size());
                    }
                }
            }
            result = 0u;
            break;
        }

        case MODE_DELETE:
        case MODE_LISTDELETE:
        case MODE_AUTODELETE:
        case MODE_SINGLEDELETE: {
            if (!std::filesystem::exists(save_dir, ec)) {
                result = SCE_UTILITY_SAVEDATA_ERROR_DELETE_NO_DATA;
            } else {
                std::filesystem::remove_all(save_dir, ec);
                result = ec ? SCE_UTILITY_SAVEDATA_ERROR_DELETE_NO_DATA : 0u;
            }
            break;
        }

        case MODE_ERASE:
        case MODE_ERASESECURE:
        case MODE_DELETEDATA: {
            if (data_path.empty() || !std::filesystem::exists(data_path, ec)) {
                result = SCE_UTILITY_SAVEDATA_ERROR_DELETE_NO_DATA;
            } else {
                std::filesystem::remove(data_path, ec);
                result = ec ? SCE_UTILITY_SAVEDATA_ERROR_DELETE_NO_DATA : 0u;
            }
            break;
        }

        case MODE_SIZES:
        case MODE_GETSIZE: {
            if (struct_size >= OFF_MS_FREE + 4u) {
                const uint32_t ms_free = mem.read32(param_vaddr + OFF_MS_FREE);
                if (ms_free != 0u && mem.is_valid(ms_free, 20u)) {
                    mem.write32(ms_free + 0x00u, 32768u);   // clusterSize
                    mem.write32(ms_free + 0x04u, 16384u);   // freeClusters
                    mem.write32(ms_free + 0x08u, 524288u);  // freeSpaceKB (512 MB)
                    write_size_str(mem, ms_free + 0x0Cu, 524288u);
                }
            }
            if (struct_size >= OFF_MS_DATA + 4u) {
                const uint32_t ms_data = mem.read32(param_vaddr + OFF_MS_DATA);
                if (ms_data != 0u && mem.is_valid(ms_data, 0x40u)) {
                    const uint32_t kb = dir_size_kb(save_dir);
                    mem.write32(ms_data + 0x24u, 32768u);
                    mem.write32(ms_data + 0x28u, kb);
                    write_size_str(mem, ms_data + 0x2Cu, kb);
                    mem.write32(ms_data + 0x34u, ((kb + 31u) / 32u) * 32u);
                    write_size_str(mem, ms_data + 0x38u, ((kb + 31u) / 32u) * 32u);
                }
            }
            if (struct_size >= OFF_UTILITY_DATA + 4u) {
                const uint32_t util_data = mem.read32(param_vaddr + OFF_UTILITY_DATA);
                if (util_data != 0u && mem.is_valid(util_data, 0x1Cu)) {
                    const uint32_t kb = std::max<uint32_t>(32u, (data_size + 1023u) / 1024u);
                    mem.write32(util_data + 0x00u, 32768u);
                    mem.write32(util_data + 0x04u, kb);
                    write_size_str(mem, util_data + 0x08u, kb);
                    mem.write32(util_data + 0x10u, ((kb + 31u) / 32u) * 32u);
                    write_size_str(mem, util_data + 0x14u, ((kb + 31u) / 32u) * 32u);
                }
            }
            result = 0u;
            break;
        }

        case MODE_LIST:
        case MODE_FILES: {
            if (mode == MODE_LIST && struct_size >= OFF_ID_LIST + 4u) {
                const uint32_t id_list = mem.read32(param_vaddr + OFF_ID_LIST);
                if (id_list != 0u && mem.is_valid(id_list, 12u)) {
                    const uint32_t max_count   = mem.read32(id_list + 0x00u);
                    const uint32_t entries_ptr = mem.read32(id_list + 0x08u);
                    const std::string prefix   = sanitize_component(game_name);
                    uint32_t count             = 0u;
                    for (const auto& ent : std::filesystem::directory_iterator(savedata_root(), ec)) {
                        if (count >= max_count) break;
                        if (!ent.is_directory(ec)) continue;
                        const std::string name = ent.path().filename().string();
                        if (!prefix.empty() && name.compare(0, prefix.size(), prefix) != 0) continue;
                        const std::string suffix = name.substr(prefix.size());
                        if (entries_ptr != 0u && mem.is_valid(entries_ptr + count * 0x48u, 0x48u)) {
                            const uint32_t entry_vaddr = entries_ptr + count * 0x48u;
                            mem.zero(entry_vaddr, 0x48u);
                            mem.write32(entry_vaddr + 0x00u, 0x11FFu);
                            mem.write_bytes(entry_vaddr + 0x34u, suffix.data(),
                                            std::min<size_t>(suffix.size(), 19u));
                        }
                        ++count;
                    }
                    mem.write32(id_list + 0x04u, count);
                }
            }
            result = 0u;
            break;
        }

        default:
            result = 0u;
            break;
    }

    mem.write32(param_vaddr + OFF_BASE_RESULT, result);
    return result;
}

} // namespace

void init_utility_hle() {
    g_status      = PSP_UTILITY_DIALOG_NONE;
    g_param_vaddr = 0u;
    (void)savedata_root();
}

void hle_sceUtilitySavedataInitStart(CpuContext& ctx, GuestMemory& mem) {
    const uint32_t param = ctx.gpr[4];
    const int32_t mode = (param != 0u && mem.is_valid(param, OFF_MODE + 4u))
                             ? static_cast<int32_t>(mem.read32(param + OFF_MODE))
                             : -1;
    std::fprintf(stderr, "[utility-hle] SavedataInitStart(param=0x%08X, mode=%d, prev_status=%d)\n",
                 param, mode, static_cast<int>(g_status));
    if (g_status != PSP_UTILITY_DIALOG_NONE) {
        ctx.gpr[2] = 0x80110001u;
        return;
    }
    g_param_vaddr = param;
    g_status      = PSP_UTILITY_DIALOG_INIT;
    ctx.gpr[2]    = 0u;
}

void advance_savedata_state(GuestMemory& mem) {
    if (g_status == PSP_UTILITY_DIALOG_INIT) {
        const uint32_t res = execute_savedata(mem, g_param_vaddr);
        g_status = PSP_UTILITY_DIALOG_VISIBLE;
        std::fprintf(stderr, "[utility-hle] Savedata: INIT->VISIBLE (res=0x%08X)\n", res);
    } else if (g_status == PSP_UTILITY_DIALOG_VISIBLE) {
        g_status = PSP_UTILITY_DIALOG_QUIT;
        std::fprintf(stderr, "[utility-hle] Savedata: VISIBLE->QUIT\n");
    } else if (g_status == PSP_UTILITY_DIALOG_FINISHED) {
        g_status      = PSP_UTILITY_DIALOG_NONE;
        g_param_vaddr = 0u;
        std::fprintf(stderr, "[utility-hle] Savedata: FINISHED->NONE\n");
    }
}

void hle_sceUtilitySavedataGetStatus(CpuContext& ctx, GuestMemory& mem) {
    const int32_t ret_status = static_cast<int32_t>(g_status);
    static int32_t s_last_get_status = -1;
    if (ret_status != s_last_get_status) {
        s_last_get_status = ret_status;
        std::fprintf(stderr, "[utility-hle] SavedataGetStatus() -> %d\n", ret_status);
    }
    advance_savedata_state(mem);
    ctx.gpr[2] = static_cast<uint32_t>(ret_status);
}

void hle_sceUtilitySavedataUpdate(CpuContext& ctx, GuestMemory& mem) {
    advance_savedata_state(mem);
    ctx.gpr[2] = 0u;
}

void hle_sceUtilitySavedataShutdownStart(CpuContext& ctx, GuestMemory& /*mem*/) {
    std::fprintf(stderr, "[utility-hle] SavedataShutdownStart(status=%d)\n", static_cast<int>(g_status));
    if (g_status != PSP_UTILITY_DIALOG_NONE) {
        g_status = PSP_UTILITY_DIALOG_FINISHED;
    }
    ctx.gpr[2] = 0u;
}

void register_utility_hle() {
    auto& tbl = NidTable::global();
    tbl.register_handler(0x50c4cd57u, "sceUtility", "sceUtilitySavedataInitStart",
                         hle_sceUtilitySavedataInitStart);
    tbl.register_handler(0x8874dbe0u, "sceUtility", "sceUtilitySavedataGetStatus",
                         hle_sceUtilitySavedataGetStatus);
    tbl.register_handler(0xd4b95ffbu, "sceUtility", "sceUtilitySavedataUpdate",
                         hle_sceUtilitySavedataUpdate);
    tbl.register_handler(0x9790b33cu, "sceUtility", "sceUtilitySavedataShutdownStart",
                         hle_sceUtilitySavedataShutdownStart);
}

} // namespace psp_hle
