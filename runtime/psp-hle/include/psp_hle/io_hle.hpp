#pragma once

#include <filesystem>
#include <functional>
#include <string_view>

namespace psp_hle {

class IsoReader;

void init_io_hle(IsoReader* iso);
void register_io_hle();

void set_ms0_root(const std::filesystem::path& root);
[[nodiscard]] const std::filesystem::path& get_ms0_root();

/// Host file under mods/<mod>/ that replaces this disc file, nullptr if there is none.
[[nodiscard]] const std::filesystem::path* find_mod_file(std::string_view disc_path);

/// Called with the disc path (upper case, no leading slash) of every disc file the game opens.
void set_disc_open_listener(std::function<void(std::string_view)> listener);

} // namespace psp_hle
