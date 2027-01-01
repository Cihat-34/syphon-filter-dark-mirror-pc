#include "bend_common/target_config.hpp"

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace bend_common {

namespace {

std::string trim(std::string s) {
    auto is_ws = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string strip_comment(const std::string& line) {
    bool in_quote = false;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"') {
            in_quote = !in_quote;
        } else if (line[i] == '#' && !in_quote) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(std::string s) {
    s = trim(std::move(s));
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

std::vector<std::string> parse_string_array(const std::string& raw) {
    std::vector<std::string> items;
    const size_t l = raw.find('[');
    const size_t r = raw.rfind(']');
    if (l == std::string::npos || r == std::string::npos || r <= l) return items;
    const std::string body = raw.substr(l + 1, r - l - 1);
    std::stringstream ss(body);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        std::string u = unquote(tok);
        if (!u.empty()) items.push_back(std::move(u));
    }
    return items;
}

bool parse_range(const std::string& s, AddressRange& out) {
    const size_t dots = s.find("..");
    if (dots == std::string::npos) return false;
    const std::string a = trim(s.substr(0, dots));
    const std::string b = trim(s.substr(dots + 2));
    char* end_a = nullptr;
    char* end_b = nullptr;
    const unsigned long va = std::strtoul(a.c_str(), &end_a, 0);
    const unsigned long vb = std::strtoul(b.c_str(), &end_b, 0);
    if (end_a == a.c_str() || end_b == b.c_str()) return false;
    out.start = static_cast<uint32_t>(va);
    out.end   = static_cast<uint32_t>(vb);
    return true;
}

} // namespace

BendTargetConfig BendTargetConfig::dark_mirror_default() {
    BendTargetConfig cfg;
    cfg.disc_id      = "UCUS98641";
    cfg.title        = "Syphon Filter: Dark Mirror";
    cfg.boot_path    = "PSP_GAME/SYSDIR/BOOT.BIN";
    cfg.base_addr    = 0x08804000u;
    cfg.cpu_mhz      = 266u;
    cfg.has_havok    = false;
    cfg.has_underwater = false;
    cfg.exclude_code_ranges.push_back(AddressRange{0x396780u, 0x397CE0u});
    return cfg;
}

BendTargetConfig BendTargetConfig::logans_shadow_default() {
    BendTargetConfig cfg;
    cfg.disc_id      = "UCUS98606";
    cfg.title        = "Syphon Filter: Logan's Shadow";
    cfg.boot_path    = "PSP_GAME/SYSDIR/BOOT.BIN";
    cfg.base_addr    = 0x08804000u;
    cfg.cpu_mhz      = 333u;
    cfg.has_havok    = true;
    cfg.has_underwater = true;
    cfg.external_prx.push_back("PSP_GAME/USRDIR/LS.PRX");
    return cfg;
}

bool BendTargetConfig::load_from_toml(const std::string& path, BendTargetConfig& out, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs) {
        if (err_out) *err_out = "Failed to open target config: " + path;
        return false;
    }

    out = BendTargetConfig{};
    std::string line;
    std::string accum;
    bool in_array = false;

    while (std::getline(ifs, line)) {
        std::string clean = trim(strip_comment(line));
        if (clean.empty()) continue;
        if (clean.front() == '[') continue;

        if (!in_array) {
            accum = clean;
        } else {
            accum += " " + clean;
        }

        const size_t open_b  = accum.find('[');
        const size_t close_b = accum.rfind(']');
        if (open_b != std::string::npos && (close_b == std::string::npos || close_b < open_b)) {
            in_array = true;
            continue;
        }
        in_array = false;

        const size_t eq = accum.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = trim(accum.substr(0, eq));
        const std::string val = trim(accum.substr(eq + 1));

        if (key == "disc_id") out.disc_id = unquote(val);
        else if (key == "title") out.title = unquote(val);
        else if (key == "boot_path") out.boot_path = unquote(val);
        else if (key == "base_addr") out.base_addr = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 0));
        else if (key == "cpu_mhz") out.cpu_mhz = static_cast<uint32_t>(std::strtoul(val.c_str(), nullptr, 0));
        else if (key == "has_havok") out.has_havok = (val == "true");
        else if (key == "has_underwater") out.has_underwater = (val == "true");
        else if (key == "external_prx") out.external_prx = parse_string_array(val);
        else if (key == "exclude_code_ranges") {
            out.exclude_code_ranges.clear();
            for (const auto& rstr : parse_string_array(val)) {
                AddressRange r;
                if (parse_range(rstr, r)) {
                    out.exclude_code_ranges.push_back(r);
                }
            }
        }
    }

    if (out.disc_id.empty()) {
        if (err_out) *err_out = "Missing disc_id in target config: " + path;
        return false;
    }
    return true;
}

} // namespace bend_common
