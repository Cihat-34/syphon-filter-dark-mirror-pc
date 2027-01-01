#include "discord_presence.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <thread>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace sfdm_discord {
namespace {

using namespace std::chrono_literals;

struct Mission {
    const char* folder;
    const char* en;
    const char* tr;
};
constexpr Mission kMissions[] = {
#include "discord_missions.inc"
};
constexpr int kMenu = -1;

// Local pipe (Windows) or socket (elsewhere) of the Discord client.
class Pipe {
public:
    ~Pipe() { close(); }

#ifdef _WIN32
    bool open() {
        const char* env = std::getenv("SF_DISCORD_PIPE"); // tests: another pipe than Discord's
        for (int i = 0; i < 10; ++i) {
            const std::string name = std::string("\\\\.\\pipe\\") + (env ? env : "discord-ipc-") + std::to_string(i);
            h_ = CreateFileA(name.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr);
            if (h_ != INVALID_HANDLE_VALUE) return true;
        }
        return false;
    }
    void close() {
        if (h_ != INVALID_HANDLE_VALUE) CloseHandle(h_);
        h_ = INVALID_HANDLE_VALUE;
    }
    bool write(const std::string& data) {
        DWORD n = 0;
        return WriteFile(h_, data.data(), static_cast<DWORD>(data.size()), &n, nullptr) && n == data.size();
    }
    // Bytes waiting, -1 once the other side is gone.
    int waiting() {
        DWORD n = 0;
        return PeekNamedPipe(h_, nullptr, 0, nullptr, &n, nullptr) ? static_cast<int>(n) : -1;
    }
    int read(char* out, size_t size) {
        DWORD n = 0;
        return ReadFile(h_, out, static_cast<DWORD>(size), &n, nullptr) ? static_cast<int>(n) : -1;
    }

private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    bool open() {
        const char* dir = nullptr;
        for (const char* v : {"XDG_RUNTIME_DIR", "TMPDIR", "TMP", "TEMP"}) {
            if ((dir = std::getenv(v)) != nullptr) break;
        }
        const char* env = std::getenv("SF_DISCORD_PIPE");
        for (int i = 0; i < 10; ++i) {
            const std::string path = std::string(dir ? dir : "/tmp") + "/" + (env ? env : "discord-ipc-") + std::to_string(i);
            sockaddr_un       addr{};
            addr.sun_family = AF_UNIX;
            if (path.size() >= sizeof(addr.sun_path)) return false;
            std::memcpy(addr.sun_path, path.c_str(), path.size() + 1u);
            fd_ = ::socket(AF_UNIX, SOCK_STREAM, 0);
            if (fd_ >= 0 && ::connect(fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) return true;
            close();
        }
        return false;
    }
    void close() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    bool write(const std::string& data) {
#ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        return ::send(fd_, data.data(), data.size(), flags) == static_cast<ssize_t>(data.size());
    }
    int waiting() {
        pollfd p{fd_, POLLIN, 0};
        if (::poll(&p, 1, 0) < 0) return -1;
        if (p.revents & POLLIN) return 1;
        return (p.revents & (POLLHUP | POLLERR)) ? -1 : 0;
    }
    int read(char* out, size_t size) {
        const ssize_t n = ::recv(fd_, out, size, 0);
        return n > 0 ? static_cast<int>(n) : -1;
    }

private:
    int fd_ = -1;
#endif
};

std::string frame(uint32_t op, const std::string& json) {
    std::string out(8, '\0');
    for (int i = 0; i < 4; ++i) {
        out[static_cast<size_t>(i)]      = static_cast<char>((op >> (8 * i)) & 0xFFu);
        out[static_cast<size_t>(i) + 4u] = static_cast<char>((json.size() >> (8 * i)) & 0xFFu);
    }
    return out + json;
}

unsigned long process_id() {
#ifdef _WIN32
    return GetCurrentProcessId();
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

} // namespace

struct Presence::Impl {
    std::mutex              mutex;
    std::condition_variable wake;
    std::thread             thread;
    std::string             app_id;
    bool                    turkish = false;
    bool                    quit    = false;
    int                     mission = kMenu;
    long long               since   = 0;

    bool wait(std::unique_lock<std::mutex>& lock, std::chrono::milliseconds t) {
        return wake.wait_for(lock, t, [this] { return quit; });
    }

    // Answers pings and takes complete frames out of `in`. Returns false when Discord closed the pipe.
    static bool pump(Pipe& pipe, std::string& in, bool& ready) {
        for (int n = pipe.waiting(); n != 0; n = pipe.waiting()) {
            char buf[1024];
            if (n < 0) return false;
            const int got = pipe.read(buf, std::min(sizeof(buf), static_cast<size_t>(n > 1 ? n : 1024)));
            if (got <= 0) return false;
            in.append(buf, static_cast<size_t>(got));
            while (in.size() >= 8u) {
                uint32_t op = 0, len = 0;
                for (int i = 3; i >= 0; --i) {
                    op  = (op << 8) | static_cast<uint8_t>(in[static_cast<size_t>(i)]);
                    len = (len << 8) | static_cast<uint8_t>(in[static_cast<size_t>(i) + 4u]);
                }
                if (len > 65536u) return false;
                if (in.size() < 8u + len) break;
                const std::string json = in.substr(8u, len);
                in.erase(0, 8u + len);
                if (op == 2u) {
                    std::printf("[discord] Closed: %.200s\n", json.c_str());
                    return false;
                }
                if (op == 3u && !pipe.write(frame(4u, json))) return false;
                if (op == 1u && json.find("\"READY\"") != std::string::npos) ready = true;
            }
        }
        return true;
    }

    std::string activity(int m, unsigned nonce) const {
        const char* text = m == kMenu ? (turkish ? "Ana menüde" : "In the main menu")
                                      : (turkish ? kMissions[m].tr : kMissions[m].en);
        // The texts are our own and hold no character that JSON would need escaped.
        return std::string(R"({"cmd":"SET_ACTIVITY","args":{"pid":)") + std::to_string(process_id()) +
               R"(,"activity":{"details":")" + text + R"(","timestamps":{"start":)" + std::to_string(since) +
               R"(},"instance":false}},"nonce":")" + std::to_string(nonce) + "\"}";
    }

    void run() {
        std::unique_lock lock(mutex);
        unsigned         nonce = 0;
        while (!quit) {
            lock.unlock();
            Pipe        pipe;
            std::string in;
            bool        ready = false;
            bool        open  = pipe.open() && pipe.write(frame(0u, R"({"v":1,"client_id":")" + app_id + "\"}"));
            lock.lock();
            int  shown = kMenu - 1;
            auto next  = std::chrono::steady_clock::now();
            while (open && !quit) {
                const int want = mission;
                lock.unlock();
                open = pump(pipe, in, ready);
                // Discord takes five updates in 20 seconds.
                if (open && ready && want != shown && std::chrono::steady_clock::now() >= next) {
                    open  = pipe.write(frame(1u, activity(want, ++nonce)));
                    shown = want;
                    next  = std::chrono::steady_clock::now() + 5s;
                }
                lock.lock();
                if (open) wait(lock, 500ms);
            }
            if (!quit) wait(lock, 15s); // Discord is not running: look again later
        }
    }
};

Presence::Presence() : impl_(std::make_unique<Impl>()) {}
Presence::~Presence() { stop(); }

void Presence::start(const std::string& app_id, bool turkish) {
    if (impl_->thread.joinable() || app_id.empty() ||
        !std::all_of(app_id.begin(), app_id.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        return;
    }
    impl_->app_id  = app_id;
    impl_->turkish = turkish;
    impl_->quit    = false;
    impl_->since   = static_cast<long long>(std::time(nullptr));
    impl_->thread  = std::thread([this] { impl_->run(); });
}

void Presence::stop() {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->quit = true;
    }
    impl_->wake.notify_all();
    if (impl_->thread.joinable()) impl_->thread.join(); // closing the pipe clears the status
}

void Presence::on_file_opened(std::string_view path) {
    int found = kMenu;
    if (const size_t at = path.find("GAMEDATA/SINGLE/"); at != std::string_view::npos) {
        const size_t dir = path.find('/', at + 16u);
        if (dir == std::string_view::npos) return;
        const std::string_view folder = path.substr(dir + 1u, path.find('/', dir + 1u) - dir - 1u);
        const auto* m = std::find_if(std::begin(kMissions), std::end(kMissions),
                                     [&](const Mission& x) { return folder == x.folder; });
        if (m == std::end(kMissions)) return;
        found = static_cast<int>(m - std::begin(kMissions));
    } else if (path.find("GAMEDATA/FRONTEND/") == std::string_view::npos) {
        return;
    }
    std::lock_guard lock(impl_->mutex);
    impl_->mission = found;
}

} // namespace sfdm_discord
