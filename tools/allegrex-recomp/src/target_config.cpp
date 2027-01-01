#include "allegrex_recomp/target_config.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>

namespace allegrex_recomp {
namespace {

std::string trim(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && std::isspace(static_cast<unsigned char>(sv[a]))) {
        ++a;
    }
    size_t b = sv.size();
    while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) {
        --b;
    }
    return std::string(sv.substr(a, b - a));
}

std::string strip_comment(std::string_view line) {
    bool in_quote = false;
    char quote_ch = '\0';
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (!in_quote && (c == '"' || c == '\'')) {
            in_quote = true;
            quote_ch = c;
        } else if (in_quote && c == quote_ch) {
            in_quote = false;
        } else if (!in_quote && c == '#') {
            return std::string(line.substr(0, i));
        }
    }
    return std::string(line);
}

std::string unquote(std::string s) {
    s = trim(s);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        return s.substr(1, s.size() - 2);
    }
    return s;
}

bool parse_u32(const std::string& raw, uint32_t& out) {
    std::string s = trim(raw);
    if (s.empty()) {
        return false;
    }
    s.erase(std::remove(s.begin(), s.end(), '_'), s.end());
    try {
        size_t idx = 0;
        const unsigned long val = std::stoul(s, &idx, 0);
        if (idx != s.size()) {
            return false;
        }
        out = static_cast<uint32_t>(val);
        return true;
    } catch (...) {
        return false;
    }
}

bool parse_range_token(const std::string& token_raw, AddressRange& out) {
    std::string tok = unquote(token_raw);
    const size_t dots = tok.find("..");
    if (dots != std::string::npos) {
        uint32_t a = 0;
        uint32_t b = 0;
        if (parse_u32(tok.substr(0, dots), a) && parse_u32(tok.substr(dots + 2), b)) {
            out = AddressRange{a, b};
            return true;
        }
        return false;
    }
    const size_t dash = tok.find('-');
    if (dash != std::string::npos) {
        uint32_t a = 0;
        uint32_t b = 0;
        if (parse_u32(tok.substr(0, dash), a) && parse_u32(tok.substr(dash + 1), b)) {
            out = AddressRange{a, b};
            return true;
        }
    }
    return false;
}

void parse_exclude_array(const std::string& rhs, std::vector<AddressRange>& out) {
    std::string s = trim(rhs);
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    // Check for nested pairs like [[0x396780, 0x397ce0], ...]
    if (s.find('[') != std::string::npos) {
        size_t pos = 0;
        while (pos < s.size()) {
            const size_t open = s.find('[', pos);
            if (open == std::string::npos) {
                break;
            }
            const size_t close = s.find(']', open);
            if (close == std::string::npos) {
                break;
            }
            const std::string inner = s.substr(open + 1, close - open - 1);
            const size_t comma = inner.find(',');
            if (comma != std::string::npos) {
                uint32_t a = 0;
                uint32_t b = 0;
                if (parse_u32(inner.substr(0, comma), a) && parse_u32(inner.substr(comma + 1), b)) {
                    out.push_back(AddressRange{a, b});
                }
            }
            pos = close + 1;
        }
        return;
    }

    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trim(item);
        if (item.empty()) {
            continue;
        }
        AddressRange r{};
        if (parse_range_token(item, r)) {
            out.push_back(r);
        }
    }
}

} // namespace

std::vector<AddressRange> TargetConfig::resolved_exclude_ranges() const {
    std::vector<AddressRange> res;
    res.reserve(raw_exclude_ranges.size());
    for (const auto& r : raw_exclude_ranges) {
        AddressRange adj = r;
        if (adj.start < base_addr && adj.end <= 0x08000000u) {
            adj.start += base_addr;
            adj.end += base_addr;
        }
        if (adj.end > adj.start) {
            res.push_back(adj);
        }
    }
    return res;
}

bool load_target_config(const std::string& toml_path, TargetConfig& out, std::string* err_out) {
    std::ifstream in(toml_path);
    if (!in) {
        if (err_out) {
            *err_out = "Failed to open target config: " + toml_path;
        }
        return false;
    }

    TargetConfig cfg;
    std::string line;
    std::string pending_key;
    std::string pending_val;
    int bracket_depth = 0;

    auto process_kv = [&](const std::string& key, const std::string& val) {
        if (key == "disc_id") {
            cfg.disc_id = unquote(val);
        } else if (key == "base_addr") {
            uint32_t v = 0;
            if (parse_u32(val, v)) {
                cfg.base_addr = v;
            }
        } else if (key == "boot_path") {
            cfg.boot_path = unquote(val);
        } else if (key == "chunk_size") {
            uint32_t v = 0;
            if (parse_u32(val, v) && v > 0) {
                cfg.chunk_size = v;
            }
        } else if (key == "exclude_code_ranges") {
            parse_exclude_array(val, cfg.raw_exclude_ranges);
        }
    };

    while (std::getline(in, line)) {
        const std::string clean = trim(strip_comment(line));
        if (clean.empty()) {
            continue;
        }

        if (bracket_depth > 0) {
            pending_val += " " + clean;
            for (char c : clean) {
                if (c == '[') ++bracket_depth;
                else if (c == ']') --bracket_depth;
            }
            if (bracket_depth <= 0) {
                process_kv(pending_key, pending_val);
                pending_key.clear();
                pending_val.clear();
                bracket_depth = 0;
            }
            continue;
        }

        if (clean.front() == '[') {
            continue; // [table] header
        }

        const size_t eq = clean.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = trim(clean.substr(0, eq));
        const std::string val = trim(clean.substr(eq + 1));

        int depth = 0;
        bool in_q = false;
        char q_ch = '\0';
        for (char c : val) {
            if (!in_q && (c == '"' || c == '\'')) {
                in_q = true;
                q_ch = c;
            } else if (in_q && c == q_ch) {
                in_q = false;
            } else if (!in_q) {
                if (c == '[') ++depth;
                else if (c == ']') --depth;
            }
        }

        if (depth > 0) {
            pending_key = key;
            pending_val = val;
            bracket_depth = depth;
        } else {
            process_kv(key, val);
        }
    }

    if (cfg.disc_id.empty()) {
        if (err_out) {
            *err_out = "target.toml missing required 'disc_id'";
        }
        return false;
    }

    out = std::move(cfg);
    return true;
}

} // namespace allegrex_recomp
