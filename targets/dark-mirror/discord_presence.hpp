#pragma once
/// Discord Rich Presence over Discord's own local pipe; no library, no network access of our own.
/// Discord gets the mission name and the start time, nothing else. Without Discord running it does nothing.

#include <memory>
#include <string>
#include <string_view>

namespace sfdm_discord {

class Presence {
public:
    Presence();
    ~Presence();
    Presence(const Presence&)            = delete;
    Presence& operator=(const Presence&) = delete;

    /// `app_id`: application id from discord.com/developers (public, not a secret).
    void start(const std::string& app_id, bool turkish);
    void stop();
    /// Disc path the game just opened; cheap, any thread.
    void on_file_opened(std::string_view disc_path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace sfdm_discord
