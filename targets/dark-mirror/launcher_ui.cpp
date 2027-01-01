#include "launcher_ui.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#endif

namespace sfdm_launcher {
namespace {

constexpr int kWindowWidth  = 1280;
constexpr int kWindowHeight = 720;
constexpr int kTextPadX     = 6;
constexpr int kTextPadY     = 4;
constexpr const char* kIniFileName = "sfdm_launcher.ini";

std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out(sv);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::filesystem::path get_executable_dir() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path();
    }
#endif
    return {};
}

struct RgbaColor {
    uint8_t r = 255;
    uint8_t g = 255;
    uint8_t b = 255;
    uint8_t a = 255;
};

bool operator==(const RgbaColor& a, const RgbaColor& b) noexcept {
    return a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a;
}

bool point_in_rect(float px, float py, const SDL_FRect& r) noexcept {
    return px >= r.x && px < (r.x + r.w) && py >= r.y && py < (r.y + r.h);
}

void set_draw_color(SDL_Renderer* renderer, RgbaColor c) {
    SDL_SetRenderDrawColor(renderer, c.r, c.g, c.b, c.a);
}

struct UiScale {
    int   win_w         = kWindowWidth;
    int   win_h         = kWindowHeight;
    int   out_w         = kWindowWidth;
    int   out_h         = kWindowHeight;
    float pixel_density = 1.0f;
    float scale_x       = 1.0f;
    float scale_y       = 1.0f;
    float dpi_scale     = 1.0f;

    void refresh(SDL_Window* window, SDL_Renderer* renderer) noexcept {
        SDL_GetWindowSize(window, &win_w, &win_h);
        SDL_GetCurrentRenderOutputSize(renderer, &out_w, &out_h);
        pixel_density = SDL_GetWindowPixelDensity(window);

        win_w = std::max(1, win_w);
        win_h = std::max(1, win_h);
        out_w = std::max(1, out_w);
        out_h = std::max(1, out_h);

        scale_x = static_cast<float>(out_w) / static_cast<float>(kWindowWidth);
        scale_y = static_cast<float>(out_h) / static_cast<float>(kWindowHeight);
        dpi_scale = std::max(1.0f, std::min(scale_x, scale_y));
        if (pixel_density > dpi_scale) {
            dpi_scale = pixel_density;
        }
    }

    float x(float design_x) const noexcept { return std::round(design_x * scale_x); }
    float y(float design_y) const noexcept { return std::round(design_y * scale_y); }

    SDL_FRect rect(const SDL_FRect& r) const noexcept {
        const float x0 = std::round(r.x * scale_x);
        const float y0 = std::round(r.y * scale_y);
        const float x1 = std::round((r.x + r.w) * scale_x);
        const float y1 = std::round((r.y + r.h) * scale_y);
        return SDL_FRect{x0, y0, std::max(1.0f, x1 - x0), std::max(1.0f, y1 - y0)};
    }

    void to_design_mouse(float win_mx, float win_my, float& out_dx, float& out_dy) const noexcept {
        out_dx = win_mx * (static_cast<float>(kWindowWidth) / static_cast<float>(win_w));
        out_dy = win_my * (static_cast<float>(kWindowHeight) / static_cast<float>(win_h));
    }
};

void draw_panel_box(SDL_Renderer* renderer, const SDL_FRect& rect, RgbaColor fill, RgbaColor border) {
    set_draw_color(renderer, fill);
    SDL_RenderFillRect(renderer, &rect);
    set_draw_color(renderer, border);
    SDL_RenderRect(renderer, &rect);
}

#ifdef _WIN32

template <typename T>
class ComPtr {
public:
    ComPtr() = default;
    ~ComPtr() { reset(); }
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    T** put() noexcept {
        reset();
        return &ptr_;
    }
    T* get() const noexcept { return ptr_; }
    T* operator->() const noexcept { return ptr_; }
    explicit operator bool() const noexcept { return ptr_ != nullptr; }

    void reset() noexcept {
        if (ptr_) {
            ptr_->Release();
            ptr_ = nullptr;
        }
    }

private:
    T* ptr_ = nullptr;
};

std::wstring utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) return {};
    const int needed = MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) return {};
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), needed);
    return out;
}

SDL_Texture* decode_png_wic(SDL_Renderer* renderer, const std::vector<uint8_t>& png_bytes) {
    if (!renderer || png_bytes.empty()) {
        return nullptr;
    }

    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool should_uninit = SUCCEEDED(co_hr);
    if (FAILED(co_hr) && co_hr != RPC_E_CHANGED_MODE) {
        return nullptr;
    }

    SDL_Texture* texture = nullptr;
    {
        ComPtr<IWICImagingFactory> factory;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory,
                                      nullptr,
                                      CLSCTX_INPROC_SERVER,
                                      IID_IWICImagingFactory,
                                      reinterpret_cast<void**>(factory.put()));
        if (SUCCEEDED(hr) && factory) {
            ComPtr<IWICStream> stream;
            hr = factory->CreateStream(stream.put());
            if (SUCCEEDED(hr) && stream) {
                hr = stream->InitializeFromMemory(const_cast<BYTE*>(png_bytes.data()),
                                                  static_cast<DWORD>(png_bytes.size()));
            }

            ComPtr<IWICBitmapDecoder> decoder;
            if (SUCCEEDED(hr)) {
                hr = factory->CreateDecoderFromStream(stream.get(),
                                                      nullptr,
                                                      WICDecodeMetadataCacheOnLoad,
                                                      decoder.put());
            }

            ComPtr<IWICBitmapFrameDecode> frame;
            if (SUCCEEDED(hr) && decoder) {
                hr = decoder->GetFrame(0, frame.put());
            }

            UINT w = 0;
            UINT h = 0;
            if (SUCCEEDED(hr) && frame) {
                hr = frame->GetSize(&w, &h);
            }

            ComPtr<IWICFormatConverter> converter;
            if (SUCCEEDED(hr) && w > 0 && h > 0 && w <= 4096 && h <= 4096) {
                hr = factory->CreateFormatConverter(converter.put());
                if (SUCCEEDED(hr) && converter) {
                    hr = converter->Initialize(frame.get(),
                                               GUID_WICPixelFormat32bppRGBA,
                                               WICBitmapDitherTypeNone,
                                               nullptr,
                                               0.0,
                                               WICBitmapPaletteTypeCustom);
                }
            } else {
                hr = E_FAIL;
            }

            if (SUCCEEDED(hr) && converter) {
                const UINT stride = w * 4u;
                std::vector<uint8_t> pixels(static_cast<size_t>(stride) * h);
                hr = converter->CopyPixels(nullptr, stride, static_cast<UINT>(pixels.size()), pixels.data());
                if (SUCCEEDED(hr)) {
                    texture = SDL_CreateTexture(renderer,
                                                SDL_PIXELFORMAT_RGBA32,
                                                SDL_TEXTUREACCESS_STATIC,
                                                static_cast<int>(w),
                                                static_cast<int>(h));
                    if (texture) {
                        SDL_UpdateTexture(texture, nullptr, pixels.data(), static_cast<int>(stride));
                        SDL_SetTextureScaleMode(texture, SDL_SCALEMODE_LINEAR);
                    }
                }
            }
        }
    }

    if (should_uninit) {
        CoUninitialize();
    }
    return texture;
}

bool save_surface_png_wic(SDL_Surface* src_surface, const std::filesystem::path& out_path) {
    if (!src_surface) return false;

    SDL_Surface* bgra = SDL_ConvertSurface(src_surface, SDL_PIXELFORMAT_BGRA32);
    if (!bgra) return false;

    const HRESULT co_hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    const bool should_uninit = SUCCEEDED(co_hr);
    if (FAILED(co_hr) && co_hr != RPC_E_CHANGED_MODE) {
        SDL_DestroySurface(bgra);
        return false;
    }

    bool ok = false;
    {
        ComPtr<IWICImagingFactory> factory;
        HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory,
                                      nullptr,
                                      CLSCTX_INPROC_SERVER,
                                      IID_IWICImagingFactory,
                                      reinterpret_cast<void**>(factory.put()));
        ComPtr<IWICStream> stream;
        if (SUCCEEDED(hr) && factory) {
            hr = factory->CreateStream(stream.put());
        }
        if (SUCCEEDED(hr) && stream) {
            hr = stream->InitializeFromFilename(out_path.c_str(), GENERIC_WRITE);
        }
        ComPtr<IWICBitmapEncoder> encoder;
        if (SUCCEEDED(hr)) {
            hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, encoder.put());
        }
        if (SUCCEEDED(hr) && encoder) {
            hr = encoder->Initialize(stream.get(), WICBitmapEncoderNoCache);
        }
        ComPtr<IWICBitmapFrameEncode> frame;
        if (SUCCEEDED(hr)) {
            hr = encoder->CreateNewFrame(frame.put(), nullptr);
        }
        if (SUCCEEDED(hr) && frame) {
            hr = frame->Initialize(nullptr);
        }
        if (SUCCEEDED(hr)) {
            hr = frame->SetSize(static_cast<UINT>(bgra->w), static_cast<UINT>(bgra->h));
        }
        WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
        if (SUCCEEDED(hr)) {
            hr = frame->SetPixelFormat(&fmt);
        }
        if (SUCCEEDED(hr)) {
            hr = frame->WritePixels(static_cast<UINT>(bgra->h),
                                    static_cast<UINT>(bgra->pitch),
                                    static_cast<UINT>(bgra->pitch * bgra->h),
                                    static_cast<BYTE*>(bgra->pixels));
        }
        if (SUCCEEDED(hr)) {
            hr = frame->Commit();
        }
        if (SUCCEEDED(hr)) {
            hr = encoder->Commit();
        }
        ok = SUCCEEDED(hr);
    }

    if (should_uninit) {
        CoUninitialize();
    }
    SDL_DestroySurface(bgra);
    return ok;
}

struct RenderedText {
    SDL_Texture* texture = nullptr;
    int          w       = 0;
    int          h       = 0;
};

RenderedText render_gdi_text(SDL_Renderer* renderer,
                             std::string_view utf8_text,
                             int font_px,
                             bool bold,
                             RgbaColor color) {
    RenderedText result;
    if (!renderer || utf8_text.empty()) {
        return result;
    }

    const std::wstring wide = utf8_to_wide(utf8_text);
    if (wide.empty()) {
        return result;
    }

    HDC hdc = CreateCompatibleDC(nullptr);
    if (!hdc) {
        return result;
    }

    HFONT font = CreateFontW(-font_px,
                             0,
                             0,
                             0,
                             bold ? FW_SEMIBOLD : FW_NORMAL,
                             FALSE,
                             FALSE,
                             FALSE,
                             DEFAULT_CHARSET,
                             OUT_TT_PRECIS,
                             CLIP_DEFAULT_PRECIS,
                             CLEARTYPE_QUALITY,
                             DEFAULT_PITCH | FF_SWISS,
                             L"Segoe UI");
    if (!font) {
        DeleteDC(hdc);
        return result;
    }

    HGDIOBJ old_font = SelectObject(hdc, font);

    RECT calc_rc{0, 0, 0, 0};
    DrawTextW(hdc, wide.c_str(), static_cast<int>(wide.size()), &calc_rc,
              DT_CALCRECT | DT_SINGLELINE | DT_NOPREFIX);

    const int tex_w = std::max(1, static_cast<int>(calc_rc.right - calc_rc.left) + kTextPadX * 2);
    const int tex_h = std::max(1, static_cast<int>(calc_rc.bottom - calc_rc.top) + kTextPadY * 2);

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize        = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth       = tex_w;
    bmi.bmiHeader.biHeight      = -tex_h; // top-down
    bmi.bmiHeader.biPlanes      = 1;
    bmi.bmiHeader.biBitCount    = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* dib_bits = nullptr;
    HBITMAP bmp = CreateDIBSection(hdc, &bmi, DIB_RGB_COLORS, &dib_bits, nullptr, 0);
    if (!bmp || !dib_bits) {
        if (bmp) DeleteObject(bmp);
        SelectObject(hdc, old_font);
        DeleteObject(font);
        DeleteDC(hdc);
        return result;
    }

    HGDIOBJ old_bmp = SelectObject(hdc, bmp);
    std::memset(dib_bits, 0, static_cast<size_t>(tex_w) * static_cast<size_t>(tex_h) * 4u);

    SetBkMode(hdc, TRANSPARENT);
    SetTextColor(hdc, RGB(255, 255, 255));

    RECT draw_rc{kTextPadX, kTextPadY, tex_w - kTextPadX, tex_h - kTextPadY};
    DrawTextW(hdc, wide.c_str(), static_cast<int>(wide.size()), &draw_rc,
              DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    GdiFlush();

    // Convert ClearType RGB subpixel coverage on black into clean, crisp straight-alpha glyphs.
    uint32_t* px = static_cast<uint32_t*>(dib_bits);
    const size_t total = static_cast<size_t>(tex_w) * static_cast<size_t>(tex_h);
    for (size_t i = 0; i < total; ++i) {
        const uint32_t v = px[i];
        const uint32_t b = v & 0xFFu;
        const uint32_t g = (v >> 8) & 0xFFu;
        const uint32_t r = (v >> 16) & 0xFFu;
        const uint32_t cov = (r * 77u + g * 150u + b * 29u + 128u) >> 8;
        if (cov == 0u) {
            px[i] = 0u;
        } else {
            const uint32_t alpha = (cov * color.a + 127u) / 255u;
            px[i] = (alpha << 24) |
                    (static_cast<uint32_t>(color.r) << 16) |
                    (static_cast<uint32_t>(color.g) << 8) |
                    static_cast<uint32_t>(color.b);
        }
    }

    SDL_Texture* tex = SDL_CreateTexture(renderer,
                                         SDL_PIXELFORMAT_BGRA32,
                                         SDL_TEXTUREACCESS_STATIC,
                                         tex_w,
                                         tex_h);
    if (tex) {
        SDL_UpdateTexture(tex, nullptr, dib_bits, tex_w * 4);
        SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
        SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_NEAREST);
        result.texture = tex;
        result.w       = tex_w;
        result.h       = tex_h;
    }

    SelectObject(hdc, old_bmp);
    DeleteObject(bmp);
    SelectObject(hdc, old_font);
    DeleteObject(font);
    DeleteDC(hdc);
    return result;
}

#endif // _WIN32

class TextCache {
public:
    explicit TextCache(SDL_Renderer* renderer) : renderer_(renderer) {}
    ~TextCache() { clear(); }

    TextCache(const TextCache&) = delete;
    TextCache& operator=(const TextCache&) = delete;

    void clear() {
        for (auto& entry : entries_) {
            if (entry.tex) {
                SDL_DestroyTexture(entry.tex);
            }
        }
        entries_.clear();
    }

    void draw(const UiScale& scale,
              std::string_view text,
              float design_x,
              float design_y,
              int design_font_px,
              bool bold,
              RgbaColor color,
              bool center_x = false,
              bool center_y = false) {
        if (!renderer_ || text.empty()) return;

        const int phys_font_px =
            std::max(8, static_cast<int>(std::lround(static_cast<double>(design_font_px) * scale.dpi_scale)));

        const Entry* found = nullptr;
        for (const auto& e : entries_) {
            if (e.font_px == phys_font_px && e.bold == bold && e.color == color && e.text == text) {
                found = &e;
                break;
            }
        }

        if (!found) {
            Entry created;
            created.text    = std::string(text);
            created.font_px = phys_font_px;
            created.bold    = bold;
            created.color   = color;
#ifdef _WIN32
            const RenderedText rt = render_gdi_text(renderer_, text, phys_font_px, bold, color);
            created.tex = rt.texture;
            created.w   = rt.w;
            created.h   = rt.h;
#endif
            entries_.push_back(std::move(created));
            found = &entries_.back();
        }

        if (!found->tex) return;

        const float px = scale.x(design_x);
        const float py = scale.y(design_y);
        const float dst_x = center_x
                                ? std::floor(px - static_cast<float>(found->w) * 0.5f + 0.5f)
                                : (px - static_cast<float>(kTextPadX));
        const float dst_y = center_y
                                ? std::floor(py - static_cast<float>(found->h) * 0.5f + 0.5f)
                                : (py - static_cast<float>(kTextPadY));

        const SDL_FRect dst{
            dst_x,
            dst_y,
            static_cast<float>(found->w),
            static_cast<float>(found->h)
        };
        SDL_RenderTexture(renderer_, found->tex, nullptr, &dst);
    }

private:
    struct Entry {
        std::string  text;
        int          font_px = 14;
        bool         bold    = false;
        RgbaColor    color{};
        SDL_Texture* tex     = nullptr;
        int          w       = 0;
        int          h       = 0;
    };

    SDL_Renderer*      renderer_ = nullptr;
    std::vector<Entry> entries_;
};

SDL_Texture* create_fallback_bg_texture(SDL_Renderer* renderer) {
    SDL_Texture* tex = SDL_CreateTexture(renderer,
                                         SDL_PIXELFORMAT_RGBA32,
                                         SDL_TEXTUREACCESS_STATIC,
                                         kWindowWidth,
                                         kWindowHeight);
    if (!tex) return nullptr;

    std::vector<uint8_t> pixels(static_cast<size_t>(kWindowWidth) * kWindowHeight * 4u);
    for (int y = 0; y < kWindowHeight; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(kWindowHeight - 1);
        for (int x = 0; x < kWindowWidth; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(kWindowWidth - 1);
            const float glow = std::max(0.0f, 1.0f - ((nx - 0.78f) * (nx - 0.78f) * 2.5f +
                                                      (ny - 0.44f) * (ny - 0.44f) * 3.0f));
            float r = 8.0f + 12.0f * nx + 20.0f * glow;
            float g = 14.0f + 22.0f * nx + 52.0f * glow;
            float b = 24.0f + 38.0f * nx + 82.0f * glow;

            if ((x % 40) == 0 || (y % 40) == 0) {
                r += 4.0f;
                g += 9.0f;
                b += 14.0f;
            }
            if ((y % 4) == 0) {
                r *= 0.95f;
                g *= 0.95f;
                b *= 0.95f;
            }

            const size_t idx = (static_cast<size_t>(y) * kWindowWidth + static_cast<size_t>(x)) * 4u;
            pixels[idx + 0] = static_cast<uint8_t>(std::clamp(r, 0.0f, 255.0f));
            pixels[idx + 1] = static_cast<uint8_t>(std::clamp(g, 0.0f, 255.0f));
            pixels[idx + 2] = static_cast<uint8_t>(std::clamp(b, 0.0f, 255.0f));
            pixels[idx + 3] = 255u;
        }
    }

    SDL_UpdateTexture(tex, nullptr, pixels.data(), kWindowWidth * 4);
    SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
    return tex;
}

SDL_Texture* create_vignette_texture(SDL_Renderer* renderer) {
    constexpr int kVigW = 320;
    constexpr int kVigH = 180;
    SDL_Texture* tex = SDL_CreateTexture(renderer,
                                         SDL_PIXELFORMAT_RGBA32,
                                         SDL_TEXTUREACCESS_STATIC,
                                         kVigW,
                                         kVigH);
    if (!tex) return nullptr;

    std::vector<uint8_t> pixels(static_cast<size_t>(kVigW) * kVigH * 4u);
    for (int y = 0; y < kVigH; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(kVigH - 1);
        const float edge_y = std::abs(ny - 0.5f) * 2.0f;
        for (int x = 0; x < kVigW; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(kVigW - 1);
            // Rich dark scrim behind left UI card while letting right-side PIC1 artwork pop
            const float left_scrim = (1.0f - std::clamp((nx - 0.25f) / 0.55f, 0.0f, 1.0f)) * 0.62f;
            const float edge_scrim = edge_y * edge_y * 0.28f;
            const float alpha_f = std::clamp(0.14f + left_scrim + edge_scrim, 0.0f, 0.88f);

            const size_t idx = (static_cast<size_t>(y) * kVigW + static_cast<size_t>(x)) * 4u;
            pixels[idx + 0] = 6u;
            pixels[idx + 1] = 10u;
            pixels[idx + 2] = 18u;
            pixels[idx + 3] = static_cast<uint8_t>(alpha_f * 255.0f);
        }
    }

    SDL_UpdateTexture(tex, nullptr, pixels.data(), kVigW * 4);
    SDL_SetTextureBlendMode(tex, SDL_BLENDMODE_BLEND);
    SDL_SetTextureScaleMode(tex, SDL_SCALEMODE_LINEAR);
    return tex;
}

struct UiStrings {
    const char* window_title;
    const char* subtitle_prefix;
    const char* res_section;
    const char* res_cli_note;
    const char* res_native_title;
    const char* res_native_sub;
    const char* res_720_title;
    const char* res_720_sub;
    const char* res_1080_title;
    const char* res_1080_sub;
    const char* res_1440_title;
    const char* res_1440_sub;
    const char* res_4k_title;
    const char* res_4k_sub;
    const char* ctrl_section;
    const char* ctrl_psp_title;
    const char* ctrl_psp_sub;
    const char* ctrl_modern_title;
    const char* ctrl_modern_sub;
    const char* hud_title;
    const char* hud_sub;
    const char* hud_on;
    const char* hud_off;
    const char* fs_title;
    const char* fs_sub;
    const char* fs_on;
    const char* fs_off;
    const char* sens_title;
    const char* axes_title;
    const char* invert_x_on;
    const char* invert_x_off;
    const char* invert_y_on;
    const char* invert_y_off;
    const char* dir_normal;
    const char* dir_swapped;
    const char* assist_title;
    const char* assist_sub;
    const char* assist_on;
    const char* assist_off;
    const char* discord_title;
    const char* discord_sub;
    const char* cheatsheet_title;
    const char* modern_row1;
    const char* modern_row2;
    const char* modern_row3;
    const char* psp_row1;
    const char* psp_row2;
    const char* psp_row3;
    const char* btn_play;
    const char* btn_exit;
    const char* iso_title;
    const char* iso_browse;
    const char* iso_select; // replaces the play button until a valid ISO is chosen
    const char* iso_none;
    const char* iso_missing;
    const char* iso_unreadable;
    const char* iso_wrong;
    const char* iso_ok;
    const char* footer_keys;
    const char* footer_ini;
    const char* tab_general;
    const char* tab_binds;
    const char* btn_reset_binds;
    const char* col_action;
    const char* col_kbm;
    const char* col_gamepad;
    const char* bind_hint_idle;
    const char* bind_hint_listen_kbm;
    const char* bind_hint_listen_gp;
    const char* bind_listening;
};

struct KeybindUiState {
    bool active_binds_tab = false;
    int  scroll_offset    = 0;
    int  capture_action   = -1;
    bool capture_is_gp    = false;
    bool gamepad_present  = false;
};

constexpr int kBindActionCount = static_cast<int>(psp_gfx::BindAction::COUNT);
constexpr int kVisibleBindRows = 9;

[[nodiscard]] const char* get_bind_action_label(psp_gfx::BindAction act, LauncherLanguage lang) noexcept {
    const bool tr = (lang == LauncherLanguage::TR);
    switch (act) {
        case psp_gfx::BindAction::MOVE_UP:        return tr ? "İleri Git (Lx/Ly)"              : "Move Forward (Lx/Ly)";
        case psp_gfx::BindAction::MOVE_DOWN:      return tr ? "Geri Git (Lx/Ly)"               : "Move Backward (Lx/Ly)";
        case psp_gfx::BindAction::MOVE_LEFT:      return tr ? "Sola Kay (Lx/Ly)"               : "Strafe Left (Lx/Ly)";
        case psp_gfx::BindAction::MOVE_RIGHT:     return tr ? "Sağa Kay (Lx/Ly)"               : "Strafe Right (Lx/Ly)";
        case psp_gfx::BindAction::WALK:           return tr ? "Gizli Yürüme (Stealth)"         : "Stealth Walk";
        case psp_gfx::BindAction::FIRE:           return tr ? "Ateş Et (PSP R Tetik)"          : "Fire (PSP R Trigger)";
        case psp_gfx::BindAction::AIM:            return tr ? "Nişan / Yakınlaştır (PSP L)"    : "Aim / Zoom (PSP L Trigger)";
        case psp_gfx::BindAction::INTERACT:       return tr ? "Etkileşim / Tırman (D-Yukarı)"  : "Interact / Climb (D-Pad Up)";
        case psp_gfx::BindAction::RELOAD:         return tr ? "\u015earj\u00f6r De\u011fi\u015ftir (PSP \u015earj\u00f6r)" : "Reload (PSP Reload)";
        case psp_gfx::BindAction::CROUCH:         return tr ? "Eğil / Kalk (D-Aşağı)"          : "Crouch (PSP D-Pad Down)";
        case psp_gfx::BindAction::VISOR:          return tr ? "Vizör / Gözlük (D-Sol)"         : "Visor / Goggles (D-Pad Left)";
        case psp_gfx::BindAction::WEAPON_CYCLE:   return tr ? "Silah Değiştir / Menü (D-Sağ)"  : "Weapon Cycle / Menu (D-Right)";
        case psp_gfx::BindAction::ACTION_ITEM:    return tr ? "Ekipman / Eylem (D-Sol)"        : "Action / Item (D-Pad Left)";
        case psp_gfx::BindAction::MAP_OBJECTIVES: return tr ? "Harita / Görevler (Select)"     : "Map / Objectives (Select)";
        case psp_gfx::BindAction::PAUSE:          return tr ? "Duraklat / Geç (Start)"         : "Pause / Skip (Start)";
        case psp_gfx::BindAction::MENU_CONFIRM:   return tr ? "Menü Onayla (Çarpı)"            : "Menu Confirm (Cross)";
        case psp_gfx::BindAction::MENU_BACK:      return tr ? "Menü Geri (Üçgen / Daire)"      : "Menu Back (Triangle/Circle)";
        default:                                  return "";
    }
}

const UiStrings& get_strings(LauncherLanguage lang) noexcept {
    static constexpr UiStrings kEn{
        "Syphon Filter: Dark Mirror - Launcher",
        "PC Static Recompilation",
        "RENDER RESOLUTION",
        "(CLI --res override active)",
        "Native",
        "480x272 (1x PSP)",
        "720p",
        "1280x726 (2.7x)",
        "1080p",
        "1920x1088 (4x)",
        "2K",
        "2560x1452 (5.3x)",
        "4K",
        "3840x2176 (8x)",
        "CONTROLS & HUD",
        "Original PSP",
        "Classic Z/X/A/S + D-Pad",
        "Modern Gamepad + KB/Mouse",
        "WASD + Mouse Look + XInput",
        "FPS / Mode HUD",
        "Show live FPS, resolution & control mode overlay",
        "ON",
        "OFF",
        "Display Mode",
        "Fullscreen (F11 / Alt+Enter)",
        "FULL",
        "WIN",
        "Mouse Sensitivity",
        "Camera Axes",
        "Invert X: ON",
        "Invert X: OFF",
        "Invert Y: ON",
        "Invert Y: OFF",
        "Dir: Normal (WASD Move)",
        "Dir: Swapped (Look Stick)",
        "Aim Assist",
        "For mouse and gamepad",
        "ON",
        "OFF",
        "Discord Status",
        "Shows your mission on your profile",
        "CONTROLS & HOTKEYS",
        "WASD / LS: Move (Lx/Ly)  \u2022  Mouse: 360\u00b0 Look  \u2022  LMB/RMB: Fire/Aim  \u2022  Space: Action  \u2022  R: Reload",
        "Tab: Visor  \u2022  Ctrl: Crouch  \u2022  Q/Wheel: Weapons  \u2022  Shift: Walk  \u2022  M: Map  \u2022  Esc: Pause/Back",
        "Menu: Enter/A Confirm  \u2022  Esc/B/Y Back  \u2022  F4: Invert Y  \u2022  F5: Dir  \u2022  F8: Mouse Lock",
        "WASD / Left Stick: Move   \u2022   Z / X / A / S: Triangle / Cross / Square / Circle",
        "Arrow Keys: D-Pad   \u2022   Q / E: L / R Triggers   \u2022   Space: Start   \u2022   Tab: Select",
        "F8: Mouse Lock   \u2022   F9: Switch to Modern Mode   \u2022   F10: Cycle Resolution",
        "Play Game",
        "Exit",
        "GAME FILE (ISO)",
        "Browse (O)",
        "Select Game ISO",
        "Choose your own USA ISO, or drag it onto this window",
        "File not found",
        "Not a readable PSP ISO",
        "Wrong game or region",
        "Ready",
        "Enter: Play  \u2022  Esc: Exit  \u2022  F1/L: EN/TR  \u2022  K: Keys  \u2022  H: HUD  \u2022  X/Y: Invert  \u2022  D: Dir  \u2022  A: Assist",
        "Config: sfdm_launcher.ini",
        "General Settings",
        "Keybindings (17)",
        "Reset Defaults",
        "ACTION",
        "KB / MOUSE",
        "GAMEPAD",
        "Click any KB/Mouse or Gamepad slot to rebind  \u2022  Scroll/Arrows browse  \u2022  Del clears slot",
        "Press any keyboard key, mouse button, or wheel... (RMB to cancel, Del to clear)",
        "Press any gamepad button or LT/RT trigger... (Esc / RMB to cancel, Del to clear)",
        "Press Key...",
    };

    static constexpr UiStrings kTr{
        "Syphon Filter: Dark Mirror - Ba\u015flat\u0131c\u0131",
        "PC Statik Derleme",
        "G\u00d6R\u00dcNT\u00dc \u00c7\u00d6Z\u00dcN\u00dcRL\u00dc\u011e\u00dc",
        "(CLI --res ge\u00e7ersiz k\u0131l\u0131yor)",
        "Orijinal",
        "480x272 (1x PSP)",
        "720p",
        "1280x726 (2.7x)",
        "1080p",
        "1920x1088 (4x)",
        "2K",
        "2560x1452 (5.3x)",
        "4K",
        "3840x2176 (8x)",
        "KONTROLLER VE HUD",
        "Orijinal PSP",
        "Klasik Z/X/A/S + Y\u00f6n Tu\u015flar\u0131",
        "Modern Gamepad + Klavye/Fare",
        "WASD + Fare Bak\u0131\u015f\u0131 + XInput",
        "FPS / Mod HUD",
        "Canl\u0131 FPS, \u00e7\u00f6z\u00fcn\u00fcrl\u00fck ve kontrol modu g\u00f6stergesi",
        "A\u00c7IK",
        "KAPALI",
        "G\u00f6r\u00fcnt\u00fc Modu",
        "Tam Ekran (F11 / Alt+Enter)",
        "TAM",
        "PEN",
        "Fare Hassasiyeti",
        "Kamera Eksenleri",
        "Ters X: A\u00c7IK",
        "Ters X: KAPALI",
        "Ters Y: A\u00c7IK",
        "Ters Y: KAPALI",
        "Y\u00f6n: Normal (WASD Hareket)",
        "Y\u00f6n: Ters (Analog Bak\u0131\u015f)",
        "Ni\u015fan Yard\u0131m\u0131",
        "Fare ve gamepad i\u00e7in",
        "A\u00c7IK",
        "KAPALI",
        "Discord Durumu",
        "Oynad\u0131\u011f\u0131n g\u00f6revi profilinde g\u00f6sterir",
        "KONTROLLER VE KISAYOLLAR",
        "WASD / Sol Analog: Hareket  \u2022  Fare: 360\u00b0 Bak\u0131\u015f  \u2022  Sol/Sa\u011f T\u0131k: Ate\u015f/Ni\u015fan  \u2022  Space: Eylem  \u2022  R: \u015earj\u00f6r",
        "Tab: Viz\u00f6r  \u2022  Ctrl: E\u011fil  \u2022  Q/Tekerlek: Silah  \u2022  Shift: Y\u00fcr\u00fc  \u2022  M: Harita  \u2022  Esc: Duraklat/Geri",
        "Men\u00fc: Enter/A Onayla  \u2022  Esc/B/Y Geri  \u2022  F4: Ters Y  \u2022  F5: Y\u00f6n  \u2022  F8: Fare Kilidi",
        "WASD / Sol Analog: Hareket   \u2022   Z / X / A / S: \u00dc\u00e7gen / \u00c7arp\u0131 / Kare / Daire",
        "Y\u00f6n Tu\u015flar\u0131: D-Pad   \u2022   Q / E: L / R Tetik   \u2022   Space: Start   \u2022   Tab: Select",
        "F8: Fare Kilidi   \u2022   F9: Modern Moda Ge\u00e7   \u2022   F10: \u00c7\u00f6z\u00fcn\u00fcrl\u00fck De\u011fi\u015ftir",
        "Oyunu Ba\u015flat",
        "\u00c7\u0131k\u0131\u015f",
        "OYUN DOSYASI (ISO)",
        "Se\u00e7 (O)",
        "Oyunun ISO Dosyas\u0131n\u0131 Se\u00e7",
        "Kendi ABD (USA) ISO dosyan\u0131 se\u00e7 ya da bu pencereye s\u00fcr\u00fckle",
        "Dosya bulunamad\u0131",
        "Okunabilir bir PSP ISO'su de\u011fil",
        "Yanl\u0131\u015f oyun ya da b\u00f6lge",
        "Haz\u0131r",
        "Enter: Ba\u015flat  \u2022  Esc: \u00c7\u0131k  \u2022  F1/L: EN/TR  \u2022  K: Tu\u015flar  \u2022  H: HUD  \u2022  X/Y: Ters  \u2022  D: Y\u00f6n  \u2022  A: Ni\u015fan",
        "Ayarlar: sfdm_launcher.ini",
        "Genel Ayarlar",
        "Tu\u015f Atamalar\u0131 (17)",
        "Varsay\u0131lanlara S\u0131f\u0131rla",
        "EYLEM",
        "KLAVYE / FARE",
        "GAMEPAD",
        "De\u011fi\u015ftirmek i\u00e7in bir kutuya t\u0131klay\u0131n  \u2022  Tekerlek/Oklar ile kayd\u0131r\u0131n  \u2022  Del: Temizle",
        "Yeni klavye tu\u015fu, fare d\u00fc\u011fmesi veya tekerlek se\u00e7in... (\u0130ptal: Sa\u011f T\u0131k, Temizle: Del)",
        "Herhangi bir gamepad tu\u015funa veya LT/RT teti\u011fine bas\u0131n... (\u0130ptal: Esc/Sa\u011f T\u0131k)",
        "Tu\u015fa Bas\u0131n...",
    };

    return (lang == LauncherLanguage::TR) ? kTr : kEn;
}

void draw_option_card(SDL_Renderer* renderer,
                      TextCache& text_cache,
                      const UiScale& scale,
                      const SDL_FRect& design_rect,
                      const char* title,
                      const char* subtitle,
                      int title_px,
                      bool selected,
                      bool hovered) {
    const RgbaColor fill = selected ? RgbaColor{14, 116, 144, 195}
                                    : (hovered ? RgbaColor{30, 41, 59, 230} : RgbaColor{17, 24, 39, 220});
    const RgbaColor border = selected ? RgbaColor{56, 189, 248, 255}
                                      : (hovered ? RgbaColor{100, 116, 139, 225} : RgbaColor{51, 65, 85, 175});
    const SDL_FRect phys_rc = scale.rect(design_rect);
    draw_panel_box(renderer, phys_rc, fill, border);

    if (selected) {
        const SDL_FRect accent = scale.rect(SDL_FRect{design_rect.x + 1.0f, design_rect.y + 1.0f,
                                                      design_rect.w - 2.0f, 3.0f});
        set_draw_color(renderer, RgbaColor{125, 211, 252, 255});
        SDL_RenderFillRect(renderer, &accent);
    }

    const float cx = design_rect.x + design_rect.w * 0.5f;
    text_cache.draw(scale, title, cx, design_rect.y + design_rect.h * 0.36f, title_px, true,
                    selected ? RgbaColor{255, 255, 255, 255} : RgbaColor{226, 232, 240, 255},
                    true, true);
    text_cache.draw(scale, subtitle, cx, design_rect.y + design_rect.h * 0.72f, 13, false,
                    selected ? RgbaColor{186, 230, 253, 255} : RgbaColor{148, 163, 184, 255},
                    true, true);
}

constexpr float kMinMouseSens  = 0.20f;
constexpr float kMaxMouseSens  = 4.00f;
constexpr float kStepMouseSens = 0.10f;

float clamp_mouse_sens(float v) noexcept {
    if (!std::isfinite(v)) return 1.00f;
    const float snapped = std::round(v * 20.0f) / 20.0f;
    return std::clamp(snapped, kMinMouseSens, kMaxMouseSens);
}

struct LauncherLayout {
    SDL_FRect lang_toggle_rect{1104.0f, 22.0f, 140.0f, 40.0f};
    SDL_FRect lang_en_rect{1104.0f, 22.0f, 70.0f, 40.0f};
    SDL_FRect lang_tr_rect{1174.0f, 22.0f, 70.0f, 40.0f};

    SDL_FRect card_rect{36.0f, 92.0f, 740.0f, 554.0f};

    SDL_FRect tab_general_rect{64.0f, 100.0f, 206.0f, 30.0f};
    SDL_FRect tab_binds_rect{280.0f, 100.0f, 220.0f, 30.0f};
    SDL_FRect reset_binds_rect{544.0f, 100.0f, 204.0f, 30.0f};

    SDL_FRect credit_logo_rect{642.0f, 7.0f, 70.0f, 70.0f};

    SDL_FRect res_rects[5]{
        {64.0f, 160.0f, 128.0f, 56.0f},
        {203.0f, 160.0f, 128.0f, 56.0f},
        {342.0f, 160.0f, 128.0f, 56.0f},
        {481.0f, 160.0f, 128.0f, 56.0f},
        {620.0f, 160.0f, 128.0f, 56.0f},
    };

    SDL_FRect ctrl_rects[2]{
        {64.0f, 246.0f, 333.0f, 56.0f},
        {415.0f, 246.0f, 333.0f, 56.0f},
    };

    SDL_FRect hud_row_rect{64.0f, 310.0f, 333.0f, 34.0f};
    SDL_FRect hud_pill_rect{311.0f, 313.0f, 76.0f, 28.0f};
    SDL_FRect fs_row_rect{415.0f, 310.0f, 333.0f, 34.0f};
    SDL_FRect fs_pill_rect{662.0f, 313.0f, 76.0f, 28.0f};

    SDL_FRect sens_row_rect{64.0f, 350.0f, 684.0f, 36.0f};
    SDL_FRect sens_minus_rect{318.0f, 354.0f, 32.0f, 28.0f};
    SDL_FRect sens_track_rect{358.0f, 354.0f, 224.0f, 28.0f};
    SDL_FRect sens_plus_rect{590.0f, 354.0f, 32.0f, 28.0f};
    SDL_FRect sens_val_rect{634.0f, 354.0f, 102.0f, 28.0f};

    SDL_FRect axes_row_rect{64.0f, 392.0f, 684.0f, 36.0f};
    SDL_FRect invert_x_rect{224.0f, 396.0f, 122.0f, 28.0f};
    SDL_FRect invert_y_rect{356.0f, 396.0f, 122.0f, 28.0f};
    SDL_FRect ctrl_dir_rect{488.0f, 396.0f, 248.0f, 28.0f};

    SDL_FRect assist_row_rect{64.0f, 434.0f, 333.0f, 34.0f};
    SDL_FRect assist_pill_rect{311.0f, 437.0f, 76.0f, 28.0f};
    SDL_FRect discord_row_rect{415.0f, 434.0f, 333.0f, 34.0f};
    SDL_FRect discord_pill_rect{662.0f, 437.0f, 76.0f, 28.0f};

    SDL_FRect cheatsheet_rect{64.0f, 474.0f, 684.0f, 90.0f};

    SDL_FRect bind_scroll_up_rect{698.0f, 138.0f, 22.0f, 24.0f};
    SDL_FRect bind_scroll_dn_rect{724.0f, 138.0f, 22.0f, 24.0f};
    SDL_FRect bind_banner_rect{64.0f, 510.0f, 684.0f, 52.0f};

    [[nodiscard]] SDL_FRect bind_row_rect(int vis_i) const noexcept {
        return {64.0f, 168.0f + static_cast<float>(vis_i) * 37.0f, 684.0f, 34.0f};
    }
    [[nodiscard]] SDL_FRect bind_kbm_rect(int vis_i) const noexcept {
        return {406.0f, 171.0f + static_cast<float>(vis_i) * 37.0f, 174.0f, 28.0f};
    }
    [[nodiscard]] SDL_FRect bind_gp_rect(int vis_i) const noexcept {
        return {590.0f, 171.0f + static_cast<float>(vis_i) * 37.0f, 146.0f, 28.0f};
    }

    SDL_FRect play_rect{64.0f, 574.0f, 446.0f, 54.0f};
    SDL_FRect exit_rect{528.0f, 574.0f, 220.0f, 54.0f};
    SDL_FRect iso_rect{800.0f, 546.0f, 444.0f, 100.0f};
    SDL_FRect iso_browse_rect{1130.0f, 554.0f, 104.0f, 28.0f};
};

struct IsoUiState {
    IsoCheck         check;
    std::string      rejected; // last picked file that is not the game, shown until the next pick
    IsoCheck         rejected_check;
    bool             dialog_open = false;
    [[nodiscard]] bool ready() const noexcept { return check.status == IsoCheck::Status::OK; }
};

std::filesystem::path path_from_utf8(const std::string& s) {
    return std::filesystem::path(std::u8string(s.begin(), s.end()));
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const std::u8string s = p.u8string();
    return std::string(s.begin(), s.end());
}

// Keeps the end of a long text ("...folder/name.iso"), cutting between whole characters.
std::string keep_tail(const std::string& s, size_t max_chars) {
    const auto starts_char = [](char c) { return (static_cast<unsigned char>(c) & 0xC0u) != 0x80u; };
    size_t chars = static_cast<size_t>(std::count_if(s.begin(), s.end(), starts_char));
    if (chars <= max_chars) return s;
    size_t i = 0;
    while (i < s.size() && (chars > max_chars - 1u || !starts_char(s[i]))) {
        if (starts_char(s[i])) --chars;
        ++i;
        while (i < s.size() && !starts_char(s[i])) ++i;
    }
    return "\u2026" + s.substr(i);
}

void render_launcher_frame(SDL_Renderer* renderer,
                           TextCache& text_cache,
                           const UiScale& scale,
                           const LauncherLayout& layout,
                           SDL_Texture* bg_tex,
                           SDL_Texture* vignette_tex,
                           SDL_Texture* logo_tex,
                           const IsoUiState& iso_ui,
                           const LauncherConfig& cfg,
                           const std::string& disc_id,
                           bool cli_res_overridden,
                           float mouse_x,
                           float mouse_y,
                           const KeybindUiState& bind_ui = {}) {
    const UiStrings& str = get_strings(cfg.language);

    SDL_SetRenderDrawColor(renderer, 7, 11, 19, 255);
    SDL_RenderClear(renderer);

    const SDL_FRect full_rc{0.0f, 0.0f, static_cast<float>(scale.out_w), static_cast<float>(scale.out_h)};
    if (bg_tex) {
        SDL_RenderTexture(renderer, bg_tex, nullptr, &full_rc);
    }
    if (vignette_tex) {
        SDL_RenderTexture(renderer, vignette_tex, nullptr, &full_rc);
    }

    // Top header bar
    const SDL_FRect header_bar = scale.rect(SDL_FRect{0.0f, 0.0f, static_cast<float>(kWindowWidth), 84.0f});
    set_draw_color(renderer, RgbaColor{7, 12, 21, 195});
    SDL_RenderFillRect(renderer, &header_bar);
    set_draw_color(renderer, RgbaColor{56, 189, 248, 70});
    SDL_RenderLine(renderer, 0.0f, scale.y(84.0f), static_cast<float>(scale.out_w), scale.y(84.0f));

    // Tactical accent bar + Title
    const SDL_FRect accent_bar = scale.rect(SDL_FRect{36.0f, 20.0f, 5.0f, 44.0f});
    set_draw_color(renderer, RgbaColor{56, 189, 248, 255});
    SDL_RenderFillRect(renderer, &accent_bar);

    text_cache.draw(scale, "SYPHON FILTER: DARK MIRROR", 54.0f, 15.0f, 28, true, RgbaColor{241, 245, 249, 255});
    const std::string sub = std::string(str.subtitle_prefix) + "  \u2022  " + disc_id;
    text_cache.draw(scale, sub, 54.0f, 52.0f, 14, false, RgbaColor{148, 163, 184, 255});

    // Translation credit
    if (logo_tex) {
        const SDL_FRect logo_rc = scale.rect(layout.credit_logo_rect);
        SDL_RenderTexture(renderer, logo_tex, nullptr, &logo_rc);
    }
    text_cache.draw(scale, "Patriots \u00c7eviri - Dante", 726.0f, 42.0f, 20, true,
                    RgbaColor{241, 245, 249, 255}, false, true);

    // Top-right EN | TR pill toggle
    const bool hover_en = point_in_rect(mouse_x, mouse_y, layout.lang_en_rect);
    const bool hover_tr = point_in_rect(mouse_x, mouse_y, layout.lang_tr_rect);
    const bool is_en = (cfg.language == LauncherLanguage::EN);

    draw_panel_box(renderer, scale.rect(layout.lang_toggle_rect),
                   RgbaColor{15, 23, 42, 235}, RgbaColor{56, 189, 248, 125});
    if (is_en) {
        draw_panel_box(renderer, scale.rect(layout.lang_en_rect),
                       RgbaColor{14, 165, 233, 245}, RgbaColor{56, 189, 248, 255});
        if (hover_tr) {
            const SDL_FRect r = scale.rect(layout.lang_tr_rect);
            set_draw_color(renderer, RgbaColor{51, 65, 85, 165});
            SDL_RenderFillRect(renderer, &r);
        }
    } else {
        draw_panel_box(renderer, scale.rect(layout.lang_tr_rect),
                       RgbaColor{14, 165, 233, 245}, RgbaColor{56, 189, 248, 255});
        if (hover_en) {
            const SDL_FRect r = scale.rect(layout.lang_en_rect);
            set_draw_color(renderer, RgbaColor{51, 65, 85, 165});
            SDL_RenderFillRect(renderer, &r);
        }
    }
    set_draw_color(renderer, RgbaColor{56, 189, 248, 95});
    SDL_RenderLine(renderer, scale.x(1174.0f), scale.y(26.0f), scale.x(1174.0f), scale.y(58.0f));

    text_cache.draw(scale, "EN", 1139.0f, 42.0f, 16, true,
                    is_en ? RgbaColor{255, 255, 255, 255} : RgbaColor{148, 163, 184, 255},
                    true, true);
    text_cache.draw(scale, "TR", 1209.0f, 42.0f, 16, true,
                    !is_en ? RgbaColor{255, 255, 255, 255} : RgbaColor{148, 163, 184, 255},
                    true, true);

    // Main left tactical control card
    draw_panel_box(renderer, scale.rect(layout.card_rect),
                   RgbaColor{10, 16, 28, 224}, RgbaColor{56, 189, 248, 80});

    auto draw_pill = [&](const SDL_FRect& rc, const char* label, bool active, bool hovered,
                         RgbaColor active_fill = {14, 165, 233, 235},
                         RgbaColor active_border = {125, 211, 252, 255}) {
        const RgbaColor fill = active
            ? active_fill
            : (hovered ? RgbaColor{51, 65, 85, 245} : RgbaColor{30, 41, 59, 235});
        const RgbaColor border = active
            ? active_border
            : (hovered ? RgbaColor{56, 189, 248, 220} : RgbaColor{100, 116, 139, 200});
        draw_panel_box(renderer, scale.rect(rc), fill, border);
        text_cache.draw(scale, label, rc.x + rc.w * 0.5f, rc.y + rc.h * 0.5f, 13, true,
                        active ? RgbaColor{255, 255, 255, 255} : RgbaColor{203, 213, 225, 255},
                        true, true);
    };

    // Card header tabs: General Settings | Keybindings (17) + Reset Defaults
    draw_pill(layout.tab_general_rect, str.tab_general, !bind_ui.active_binds_tab,
              point_in_rect(mouse_x, mouse_y, layout.tab_general_rect));
    draw_pill(layout.tab_binds_rect, str.tab_binds, bind_ui.active_binds_tab,
              point_in_rect(mouse_x, mouse_y, layout.tab_binds_rect));
    if (bind_ui.active_binds_tab) {
        draw_pill(layout.reset_binds_rect, str.btn_reset_binds, false,
                  point_in_rect(mouse_x, mouse_y, layout.reset_binds_rect));
    }

    if (!bind_ui.active_binds_tab) {
    // Section 1: Resolution
    text_cache.draw(scale, str.res_section, 64.0f, 138.0f, 14, true, RgbaColor{56, 189, 248, 255});
    if (cli_res_overridden) {
        text_cache.draw(scale, str.res_cli_note, 310.0f, 139.0f, 13, false, RgbaColor{251, 191, 36, 240});
    }

    const char* res_titles[5]{str.res_native_title, str.res_720_title, str.res_1080_title,
                              str.res_1440_title, str.res_4k_title};
    const char* res_subs[5]{str.res_native_sub, str.res_720_sub, str.res_1080_sub, str.res_1440_sub, str.res_4k_sub};
    for (int i = 0; i < 5; ++i) {
        draw_option_card(renderer,
                         text_cache,
                         scale,
                         layout.res_rects[i],
                         res_titles[i],
                         res_subs[i],
                         16,
                         static_cast<int>(cfg.resolution) == i,
                         point_in_rect(mouse_x, mouse_y, layout.res_rects[i]));
    }

    // Section 2: Controls & HUD
    text_cache.draw(scale, str.ctrl_section, 64.0f, 224.0f, 14, true, RgbaColor{56, 189, 248, 255});
    const char* ctrl_titles[2]{str.ctrl_psp_title, str.ctrl_modern_title};
    const char* ctrl_subs[2]{str.ctrl_psp_sub, str.ctrl_modern_sub};
    const int ctrl_title_px[2]{16, 15};
    for (int i = 0; i < 2; ++i) {
        draw_option_card(renderer,
                         text_cache,
                         scale,
                         layout.ctrl_rects[i],
                         ctrl_titles[i],
                         ctrl_subs[i],
                         ctrl_title_px[i],
                         static_cast<int>(cfg.controls) == i,
                         point_in_rect(mouse_x, mouse_y, layout.ctrl_rects[i]));
    }

    // Toggleable FPS / Mode HUD (left column) & Fullscreen Mode (right column)
    const bool hover_hud = point_in_rect(mouse_x, mouse_y, layout.hud_row_rect);
    const bool hud_on = cfg.hud_status;
    draw_panel_box(renderer,
                   scale.rect(layout.hud_row_rect),
                   hover_hud ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   hud_on ? RgbaColor{56, 189, 248, 150} : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.hud_title, 78.0f, 318.0f, 14, true, RgbaColor{241, 245, 249, 255});

    draw_panel_box(renderer,
                   scale.rect(layout.hud_pill_rect),
                   hud_on ? RgbaColor{14, 165, 233, 235} : RgbaColor{30, 41, 59, 235},
                   hud_on ? RgbaColor{125, 211, 252, 255} : RgbaColor{100, 116, 139, 200});
    text_cache.draw(scale,
                    hud_on ? str.hud_on : str.hud_off,
                    layout.hud_pill_rect.x + layout.hud_pill_rect.w * 0.5f,
                    layout.hud_pill_rect.y + layout.hud_pill_rect.h * 0.5f,
                    12,
                    true,
                    hud_on ? RgbaColor{255, 255, 255, 255} : RgbaColor{148, 163, 184, 255},
                    true,
                    true);

    const bool hover_fs = point_in_rect(mouse_x, mouse_y, layout.fs_row_rect);
    const bool fs_on = cfg.fullscreen;
    draw_panel_box(renderer,
                   scale.rect(layout.fs_row_rect),
                   hover_fs ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   fs_on ? RgbaColor{56, 189, 248, 150} : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.fs_title, 429.0f, 314.0f, 13, true, RgbaColor{241, 245, 249, 255});
    text_cache.draw(scale, str.fs_sub, 429.0f, 329.0f, 11, false, RgbaColor{148, 163, 184, 255});

    draw_panel_box(renderer,
                   scale.rect(layout.fs_pill_rect),
                   fs_on ? RgbaColor{14, 165, 233, 235} : RgbaColor{30, 41, 59, 235},
                   fs_on ? RgbaColor{125, 211, 252, 255} : RgbaColor{100, 116, 139, 200});
    text_cache.draw(scale,
                    fs_on ? str.fs_on : str.fs_off,
                    layout.fs_pill_rect.x + layout.fs_pill_rect.w * 0.5f,
                    layout.fs_pill_rect.y + layout.fs_pill_rect.h * 0.5f,
                    12,
                    true,
                    fs_on ? RgbaColor{255, 255, 255, 255} : RgbaColor{148, 163, 184, 255},
                    true,
                    true);

    // Mouse Sensitivity slider + stepper row
    const bool hover_sens = point_in_rect(mouse_x, mouse_y, layout.sens_row_rect);
    const bool hover_minus = point_in_rect(mouse_x, mouse_y, layout.sens_minus_rect);
    const bool hover_plus = point_in_rect(mouse_x, mouse_y, layout.sens_plus_rect);
    const bool hover_track = point_in_rect(mouse_x, mouse_y, layout.sens_track_rect);
    draw_panel_box(renderer,
                   scale.rect(layout.sens_row_rect),
                   hover_sens ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   hover_sens ? RgbaColor{56, 189, 248, 150} : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.sens_title, 80.0f, 359.0f, 15, true, RgbaColor{241, 245, 249, 255});

    draw_panel_box(renderer,
                   scale.rect(layout.sens_minus_rect),
                   hover_minus ? RgbaColor{51, 65, 85, 245} : RgbaColor{30, 41, 59, 235},
                   hover_minus ? RgbaColor{56, 189, 248, 255} : RgbaColor{100, 116, 139, 200});
    text_cache.draw(scale, "-",
                    layout.sens_minus_rect.x + layout.sens_minus_rect.w * 0.5f,
                    layout.sens_minus_rect.y + layout.sens_minus_rect.h * 0.5f,
                    17, true, RgbaColor{241, 245, 249, 255}, true, true);

    const SDL_FRect track_bar{
        layout.sens_track_rect.x,
        layout.sens_track_rect.y + 10.0f,
        layout.sens_track_rect.w,
        8.0f
    };
    draw_panel_box(renderer,
                   scale.rect(track_bar),
                   RgbaColor{2, 6, 23, 235},
                   hover_track ? RgbaColor{56, 189, 248, 220} : RgbaColor{51, 65, 85, 190});
    const float sens_val = clamp_mouse_sens(cfg.mouse_sensitivity);
    const float sens_t = std::clamp((sens_val - kMinMouseSens) / (kMaxMouseSens - kMinMouseSens), 0.0f, 1.0f);
    if (sens_t > 0.0f) {
        const SDL_FRect fill_bar{
            track_bar.x + 1.0f,
            track_bar.y + 1.0f,
            std::max(1.0f, (track_bar.w - 2.0f) * sens_t),
            track_bar.h - 2.0f
        };
        const SDL_FRect phys_fill = scale.rect(fill_bar);
        set_draw_color(renderer, RgbaColor{14, 165, 233, 245});
        SDL_RenderFillRect(renderer, &phys_fill);
    }
    const float thumb_x = track_bar.x + sens_t * (track_bar.w - 10.0f);
    const SDL_FRect thumb_rect{thumb_x, layout.sens_track_rect.y + 4.0f, 10.0f, 20.0f};
    draw_panel_box(renderer,
                   scale.rect(thumb_rect),
                   RgbaColor{125, 211, 252, 255},
                   RgbaColor{241, 245, 249, 255});

    draw_panel_box(renderer,
                   scale.rect(layout.sens_plus_rect),
                   hover_plus ? RgbaColor{51, 65, 85, 245} : RgbaColor{30, 41, 59, 235},
                   hover_plus ? RgbaColor{56, 189, 248, 255} : RgbaColor{100, 116, 139, 200});
    text_cache.draw(scale, "+",
                    layout.sens_plus_rect.x + layout.sens_plus_rect.w * 0.5f,
                    layout.sens_plus_rect.y + layout.sens_plus_rect.h * 0.5f,
                    17, true, RgbaColor{241, 245, 249, 255}, true, true);

    char sens_buf[32];
    std::snprintf(sens_buf, sizeof(sens_buf), "%.2fx", static_cast<double>(sens_val));
    draw_panel_box(renderer,
                   scale.rect(layout.sens_val_rect),
                   RgbaColor{14, 116, 144, 185},
                   RgbaColor{56, 189, 248, 215});
    text_cache.draw(scale, sens_buf,
                    layout.sens_val_rect.x + layout.sens_val_rect.w * 0.5f,
                    layout.sens_val_rect.y + layout.sens_val_rect.h * 0.5f,
                    14, true, RgbaColor{255, 255, 255, 255}, true, true);

    // Axis Inversion & Control Direction row
    const bool hover_axes = point_in_rect(mouse_x, mouse_y, layout.axes_row_rect);
    const bool hover_invx = point_in_rect(mouse_x, mouse_y, layout.invert_x_rect);
    const bool hover_invy = point_in_rect(mouse_x, mouse_y, layout.invert_y_rect);
    const bool hover_dir  = point_in_rect(mouse_x, mouse_y, layout.ctrl_dir_rect);
    draw_panel_box(renderer,
                   scale.rect(layout.axes_row_rect),
                   hover_axes ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   (cfg.invert_x || cfg.invert_y || cfg.control_direction == LauncherControlDirection::SWAPPED)
                       ? RgbaColor{56, 189, 248, 150}
                       : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.axes_title, 80.0f, 401.0f, 15, true, RgbaColor{241, 245, 249, 255});

    draw_pill(layout.invert_x_rect, cfg.invert_x ? str.invert_x_on : str.invert_x_off, cfg.invert_x, hover_invx);
    draw_pill(layout.invert_y_rect, cfg.invert_y ? str.invert_y_on : str.invert_y_off, cfg.invert_y, hover_invy);
    const bool dir_swapped = (cfg.control_direction == LauncherControlDirection::SWAPPED);
    draw_pill(layout.ctrl_dir_rect, dir_swapped ? str.dir_swapped : str.dir_normal, dir_swapped, hover_dir);

    // Aim assist row
    const bool hover_assist = point_in_rect(mouse_x, mouse_y, layout.assist_row_rect);
    draw_panel_box(renderer,
                   scale.rect(layout.assist_row_rect),
                   hover_assist ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   cfg.aim_assist ? RgbaColor{56, 189, 248, 150} : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.assist_title, 78.0f, 438.0f, 13, true, RgbaColor{241, 245, 249, 255});
    text_cache.draw(scale, str.assist_sub, 78.0f, 453.0f, 11, false, RgbaColor{148, 163, 184, 255});
    draw_pill(layout.assist_pill_rect, cfg.aim_assist ? str.assist_on : str.assist_off, cfg.aim_assist, hover_assist);

    // Discord status row
    const bool hover_discord = point_in_rect(mouse_x, mouse_y, layout.discord_row_rect);
    draw_panel_box(renderer,
                   scale.rect(layout.discord_row_rect),
                   hover_discord ? RgbaColor{26, 37, 56, 225} : RgbaColor{15, 23, 42, 210},
                   cfg.discord_status ? RgbaColor{56, 189, 248, 150} : RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.discord_title, 429.0f, 438.0f, 13, true, RgbaColor{241, 245, 249, 255});
    text_cache.draw(scale, str.discord_sub, 429.0f, 453.0f, 11, false, RgbaColor{148, 163, 184, 255});
    draw_pill(layout.discord_pill_rect, cfg.discord_status ? str.assist_on : str.assist_off, cfg.discord_status,
              hover_discord);

    // Readable Controls / Shortcuts cheatsheet box
    draw_panel_box(renderer,
                   scale.rect(layout.cheatsheet_rect),
                   RgbaColor{13, 20, 34, 215},
                   RgbaColor{51, 65, 85, 165});
    text_cache.draw(scale, str.cheatsheet_title, 80.0f, 480.0f, 13, true, RgbaColor{56, 189, 248, 255});

    const bool is_modern = (cfg.controls == LauncherControlProfile::MODERN_KBM_GAMEPAD);
    text_cache.draw(scale, is_modern ? str.modern_row1 : str.psp_row1, 80.0f, 501.0f, 13, false,
                    RgbaColor{226, 232, 240, 255});
    text_cache.draw(scale, is_modern ? str.modern_row2 : str.psp_row2, 80.0f, 521.0f, 13, false,
                    RgbaColor{226, 232, 240, 255});
    text_cache.draw(scale, is_modern ? str.modern_row3 : str.psp_row3, 80.0f, 541.0f, 13, false,
                    RgbaColor{148, 163, 184, 255});
    } else {
        // Keybindings Tab
        const bool is_tr = (cfg.language == LauncherLanguage::TR);
        text_cache.draw(scale, str.col_action,  76.0f,  142.0f, 13, true, RgbaColor{56, 189, 248, 255});
        text_cache.draw(scale, str.col_kbm,     458.0f, 142.0f, 13, true, RgbaColor{56, 189, 248, 255});
        text_cache.draw(scale, str.col_gamepad, 628.0f, 142.0f, 13, true, RgbaColor{56, 189, 248, 255});

        const int max_scroll = std::max(0, kBindActionCount - kVisibleBindRows);
        const int scroll = std::clamp(bind_ui.scroll_offset, 0, max_scroll);
        char range_buf[32];
        std::snprintf(range_buf, sizeof(range_buf), "%d-%d / %d",
                      scroll + 1, std::min(kBindActionCount, scroll + kVisibleBindRows), kBindActionCount);
        text_cache.draw(scale, range_buf, 646.0f, 142.0f, 12, false, RgbaColor{148, 163, 184, 255});

        draw_pill(layout.bind_scroll_up_rect, "\u25b2", false,
                  point_in_rect(mouse_x, mouse_y, layout.bind_scroll_up_rect));
        draw_pill(layout.bind_scroll_dn_rect, "\u25bc", false,
                  point_in_rect(mouse_x, mouse_y, layout.bind_scroll_dn_rect));

        for (int vi = 0; vi < kVisibleBindRows; ++vi) {
            const int idx = scroll + vi;
            if (idx >= kBindActionCount) break;
            const auto act = static_cast<psp_gfx::BindAction>(idx);
            const SDL_FRect row_rc = layout.bind_row_rect(vi);
            const SDL_FRect kbm_rc = layout.bind_kbm_rect(vi);
            const SDL_FRect gp_rc  = layout.bind_gp_rect(vi);

            const bool hover_row = point_in_rect(mouse_x, mouse_y, row_rc);
            const bool cap_kbm = (bind_ui.capture_action == idx && !bind_ui.capture_is_gp);
            const bool cap_gp  = (bind_ui.capture_action == idx && bind_ui.capture_is_gp);

            draw_panel_box(renderer, scale.rect(row_rc),
                           hover_row ? RgbaColor{24, 34, 52, 225} : RgbaColor{15, 23, 42, 205},
                           (cap_kbm || cap_gp) ? RgbaColor{251, 191, 36, 220} : RgbaColor{51, 65, 85, 160});
            text_cache.draw(scale, get_bind_action_label(act, cfg.language), 78.0f, row_rc.y + 8.0f,
                            14, true, RgbaColor{241, 245, 249, 255});

            const std::string kbm_txt = cap_kbm
                ? std::string(str.bind_listening)
                : psp_gfx::display_kbm_bind(cfg.bindings[static_cast<size_t>(idx)].kbm, is_tr);
            const std::string gp_txt = cap_gp
                ? std::string(str.bind_listening)
                : psp_gfx::display_gp_bind(cfg.bindings[static_cast<size_t>(idx)].gp, is_tr);

            draw_pill(kbm_rc, kbm_txt.c_str(), cap_kbm, point_in_rect(mouse_x, mouse_y, kbm_rc),
                      RgbaColor{217, 119, 6, 235}, RgbaColor{251, 191, 36, 255});
            draw_pill(gp_rc, gp_txt.c_str(), cap_gp, point_in_rect(mouse_x, mouse_y, gp_rc),
                      RgbaColor{217, 119, 6, 235}, RgbaColor{251, 191, 36, 255});
        }

        const bool capturing = (bind_ui.capture_action >= 0);
        draw_panel_box(renderer, scale.rect(layout.bind_banner_rect),
                       capturing ? RgbaColor{45, 32, 12, 230} : RgbaColor{13, 20, 34, 215},
                       capturing ? RgbaColor{251, 191, 36, 235} : RgbaColor{51, 65, 85, 165});
        const char* hint = capturing
            ? (bind_ui.capture_is_gp ? str.bind_hint_listen_gp : str.bind_hint_listen_kbm)
            : str.bind_hint_idle;
        text_cache.draw(scale, hint,
                        layout.bind_banner_rect.x + layout.bind_banner_rect.w * 0.5f,
                        layout.bind_banner_rect.y + layout.bind_banner_rect.h * 0.5f,
                        13, capturing,
                        capturing ? RgbaColor{253, 224, 71, 255} : RgbaColor{148, 163, 184, 255},
                        true, true);
    }

    // Primary action buttons
    const bool hover_play = point_in_rect(mouse_x, mouse_y, layout.play_rect);
    const bool hover_exit = point_in_rect(mouse_x, mouse_y, layout.exit_rect);

    draw_panel_box(renderer,
                   scale.rect(layout.play_rect),
                   hover_play ? RgbaColor{14, 165, 233, 255} : RgbaColor{2, 132, 199, 245},
                   RgbaColor{125, 211, 252, 255});
    text_cache.draw(scale, iso_ui.ready() ? str.btn_play : str.iso_select,
                    layout.play_rect.x + layout.play_rect.w * 0.5f,
                    layout.play_rect.y + layout.play_rect.h * 0.5f,
                    19, true, RgbaColor{255, 255, 255, 255}, true, true);

    draw_panel_box(renderer,
                   scale.rect(layout.exit_rect),
                   hover_exit ? RgbaColor{51, 65, 85, 240} : RgbaColor{30, 41, 59, 225},
                   hover_exit ? RgbaColor{148, 163, 184, 225} : RgbaColor{71, 85, 105, 185});
    text_cache.draw(scale, str.btn_exit,
                    layout.exit_rect.x + layout.exit_rect.w * 0.5f,
                    layout.exit_rect.y + layout.exit_rect.h * 0.5f,
                    17, true, RgbaColor{226, 232, 240, 255}, true, true);

    // Game file panel (bottom right)
    const bool iso_error = !iso_ui.rejected.empty() ||
                           (!iso_ui.ready() && iso_ui.check.status != IsoCheck::Status::NONE);
    draw_panel_box(renderer,
                   scale.rect(layout.iso_rect),
                   RgbaColor{10, 16, 28, 224},
                   iso_error ? RgbaColor{248, 113, 113, 200} : RgbaColor{56, 189, 248, 80});
    text_cache.draw(scale, str.iso_title, 814.0f, 560.0f, 14, true, RgbaColor{56, 189, 248, 255});
    draw_pill(layout.iso_browse_rect, str.iso_browse, !iso_ui.ready(),
              point_in_rect(mouse_x, mouse_y, layout.iso_browse_rect));
    const std::string& shown = iso_ui.rejected.empty() ? cfg.iso_path : iso_ui.rejected;
    if (shown.empty()) {
        text_cache.draw(scale, str.iso_none, 814.0f, 602.0f, 13, false, RgbaColor{226, 232, 240, 255});
    } else {
        const std::filesystem::path p = path_from_utf8(shown);
        text_cache.draw(scale, keep_tail(path_to_utf8(p.filename()), 46), 814.0f, 584.0f, 14, true,
                        RgbaColor{241, 245, 249, 255});
        text_cache.draw(scale, keep_tail(path_to_utf8(p.parent_path()), 60), 814.0f, 603.0f, 12, false,
                        RgbaColor{148, 163, 184, 255});
        const IsoCheck& c = iso_ui.rejected.empty() ? iso_ui.check : iso_ui.rejected_check;
        std::string status = c.status == IsoCheck::Status::OK         ? str.iso_ok
                           : c.status == IsoCheck::Status::WRONG_GAME ? str.iso_wrong
                           : c.status == IsoCheck::Status::UNREADABLE ? str.iso_unreadable
                                                                      : str.iso_missing;
        if (!c.disc_id.empty()) status += "  \u2022  " + c.disc_id;
        if (c.status == IsoCheck::Status::WRONG_GAME) status += " \u2260 " + disc_id;
        text_cache.draw(scale, status, 814.0f, 622.0f, 13, true,
                        iso_error ? RgbaColor{252, 165, 165, 255} : RgbaColor{74, 222, 128, 255});
    }

    // Bottom footer
    const SDL_FRect footer_bar = scale.rect(SDL_FRect{0.0f, 668.0f, static_cast<float>(kWindowWidth), 52.0f});
    set_draw_color(renderer, RgbaColor{7, 12, 21, 210});
    SDL_RenderFillRect(renderer, &footer_bar);
    set_draw_color(renderer, RgbaColor{56, 189, 248, 60});
    SDL_RenderLine(renderer, 0.0f, scale.y(668.0f), static_cast<float>(scale.out_w), scale.y(668.0f));

    text_cache.draw(scale, str.footer_keys, 36.0f, 685.0f, 14, false, RgbaColor{148, 163, 184, 255});
    text_cache.draw(scale, str.footer_ini, 1050.0f, 685.0f, 14, false, RgbaColor{148, 163, 184, 255});
}

} // namespace

std::string resolve_ini_path() {
    std::error_code ec;
    const std::filesystem::path cwd_path(kIniFileName);
    if (std::filesystem::exists(cwd_path, ec)) {
        return cwd_path.string();
    }

    const std::filesystem::path exe_dir = get_executable_dir();
    if (!exe_dir.empty()) {
        const std::filesystem::path exe_ini = exe_dir / kIniFileName;
        if (std::filesystem::exists(exe_ini, ec)) {
            return exe_ini.string();
        }
    }

    return cwd_path.string();
}

bool load_launcher_config(LauncherConfig& out_cfg, const std::string& ini_path) {
    const std::string path = ini_path.empty() ? resolve_ini_path() : ini_path;
    std::ifstream in(path);
    if (!in.is_open()) {
        return false;
    }

    std::string line;
    while (std::getline(in, line)) {
        const std::string trimmed = trim_ascii(line);
        if (trimmed.empty() || trimmed[0] == ';' || trimmed[0] == '#' || trimmed[0] == '[') {
            continue;
        }
        const size_t eq = trimmed.find('=');
        if (eq == std::string::npos) {
            continue;
        }
        const std::string key = to_lower_ascii(trim_ascii(std::string_view(trimmed).substr(0, eq)));
        const std::string val = to_lower_ascii(trim_ascii(std::string_view(trimmed).substr(eq + 1)));

        if (key == "iso_path") {
            out_cfg.iso_path = trim_ascii(std::string_view(trimmed).substr(eq + 1)); // keeps its case
        } else if (key == "language") {
            if (val == "tr") {
                out_cfg.language = LauncherLanguage::TR;
            } else if (val == "en") {
                out_cfg.language = LauncherLanguage::EN;
            }
        } else if (key == "resolution") {
            if (val == "native" || val == "psp" || val == "480x272") {
                out_cfg.resolution = LauncherResolution::NATIVE;
            } else if (val == "720p" || val == "hd" || val == "1280x726") {
                out_cfg.resolution = LauncherResolution::HD_720P;
            } else if (val == "1080p" || val == "fhd" || val == "1920x1088") {
                out_cfg.resolution = LauncherResolution::FHD_1080P;
            } else if (val == "2k" || val == "1440p" || val == "qhd" || val == "2560x1452") {
                out_cfg.resolution = LauncherResolution::QHD_1440P;
            } else if (val == "4k" || val == "2160p" || val == "uhd" || val == "3840x2176") {
                out_cfg.resolution = LauncherResolution::UHD_4K;
            }
        } else if (key == "controls") {
            if (val == "psp" || val == "original") {
                out_cfg.controls = LauncherControlProfile::PSP_ORIGINAL;
            } else if (val == "modern" || val == "kbm" || val == "gamepad") {
                out_cfg.controls = LauncherControlProfile::MODERN_KBM_GAMEPAD;
            }
        } else if (key == "hud_status") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.hud_status = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.hud_status = false;
            }
        } else if (key == "fullscreen") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.fullscreen = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.fullscreen = false;
            }
        } else if (key == "mouse_sensitivity") {
            char* end = nullptr;
            const float parsed = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && *end == '\0' && std::isfinite(parsed)) {
                out_cfg.mouse_sensitivity = clamp_mouse_sens(parsed);
            }
        } else if (key == "mouse_sensitivity_x") {
            char* end = nullptr;
            const float parsed = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && *end == '\0' && std::isfinite(parsed)) {
                out_cfg.mouse_sensitivity_x = std::clamp(parsed, 0.05f, 10.0f);
            }
        } else if (key == "mouse_sensitivity_y") {
            char* end = nullptr;
            const float parsed = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && *end == '\0' && std::isfinite(parsed)) {
                out_cfg.mouse_sensitivity_y = std::clamp(parsed, 0.05f, 10.0f);
            }
        } else if (key == "gamepad_deadzone") {
            char* end = nullptr;
            const float parsed = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && *end == '\0' && std::isfinite(parsed)) {
                out_cfg.gamepad_deadzone = std::clamp(parsed, 0.0f, 0.90f);
            }
        } else if (key == "gamepad_sensitivity") {
            char* end = nullptr;
            const float parsed = std::strtof(val.c_str(), &end);
            if (end != val.c_str() && *end == '\0' && std::isfinite(parsed)) {
                out_cfg.gamepad_sensitivity = std::clamp(parsed, 0.1f, 5.0f);
            }
        } else if (key == "invert_x") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.invert_x = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.invert_x = false;
            }
        } else if (key == "aim_assist") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.aim_assist = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.aim_assist = false;
            }
        } else if (key == "discord_status") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.discord_status = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.discord_status = false;
            }
        } else if (key == "discord_app_id") {
            out_cfg.discord_app_id = val;
        } else if (key == "invert_y") {
            if (val == "1" || val == "true" || val == "on" || val == "yes") {
                out_cfg.invert_y = true;
            } else if (val == "0" || val == "false" || val == "off" || val == "no") {
                out_cfg.invert_y = false;
            }
        } else if (key == "control_direction" || key == "mouse_aim_mode") {
            if (val == "swapped" || val == "analog" || val == "direct_analog" || val == "advanced") {
                out_cfg.control_direction = LauncherControlDirection::SWAPPED;
            } else if (val == "normal" || val == "standard" || val == "face") {
                out_cfg.control_direction = LauncherControlDirection::NORMAL;
            }
        } else if (key.rfind("bind_kbm_", 0) == 0 || key.rfind("bind_gp_", 0) == 0) {
            const bool is_kbm = (key.rfind("bind_kbm_", 0) == 0);
            const std::string_view suffix = std::string_view(key).substr(is_kbm ? 9 : 8);
            for (int i = 0; i < kBindActionCount; ++i) {
                const auto act = static_cast<psp_gfx::BindAction>(i);
                if (suffix == psp_gfx::bind_action_ini_key(act)) {
                    if (is_kbm) {
                        psp_gfx::InputBindKbm kb{};
                        if (psp_gfx::parse_kbm_bind(val, kb)) {
                            out_cfg.bindings[static_cast<size_t>(i)].kbm = kb;
                        }
                    } else {
                        psp_gfx::InputBindGp gp{};
                        if (psp_gfx::parse_gp_bind(val, gp)) {
                            out_cfg.bindings[static_cast<size_t>(i)].gp = gp;
                        }
                    }
                    break;
                }
            }
        }
    }
    return true;
}

bool save_launcher_config(const LauncherConfig& cfg, const std::string& ini_path) {
    const std::string path = ini_path.empty() ? resolve_ini_path() : ini_path;
    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        const std::filesystem::path exe_dir = get_executable_dir();
        if (exe_dir.empty()) return false;
        out.open((exe_dir / kIniFileName).string(), std::ios::trunc);
        if (!out.is_open()) return false;
    }

    const char* lang_str = (cfg.language == LauncherLanguage::TR) ? "tr" : "en";
    const char* res_str = "1080p";
    switch (cfg.resolution) {
        case LauncherResolution::NATIVE:    res_str = "native"; break;
        case LauncherResolution::HD_720P:   res_str = "720p";   break;
        case LauncherResolution::FHD_1080P: res_str = "1080p";  break;
        case LauncherResolution::QHD_1440P: res_str = "2k";     break;
        case LauncherResolution::UHD_4K:    res_str = "4k";     break;
    }
    const char* ctrl_str = (cfg.controls == LauncherControlProfile::PSP_ORIGINAL) ? "psp" : "modern";
    const char* dir_str  = (cfg.control_direction == LauncherControlDirection::SWAPPED) ? "swapped" : "normal";
    const char* aim_str  = (cfg.control_direction == LauncherControlDirection::SWAPPED) ? "analog" : "standard";
    char sens_buf[32];
    char sens_x_buf[32];
    char sens_y_buf[32];
    char dz_buf[32];
    char gp_sens_buf[32];
    std::snprintf(gp_sens_buf, sizeof(gp_sens_buf), "%.2f", static_cast<double>(std::clamp(cfg.gamepad_sensitivity, 0.1f, 5.0f)));
    std::snprintf(sens_buf, sizeof(sens_buf), "%.2f", static_cast<double>(clamp_mouse_sens(cfg.mouse_sensitivity)));
    std::snprintf(sens_x_buf, sizeof(sens_x_buf), "%.2f", static_cast<double>(std::clamp(cfg.mouse_sensitivity_x, 0.05f, 10.0f)));
    std::snprintf(sens_y_buf, sizeof(sens_y_buf), "%.2f", static_cast<double>(std::clamp(cfg.mouse_sensitivity_y, 0.05f, 10.0f)));
    std::snprintf(dz_buf, sizeof(dz_buf), "%.2f", static_cast<double>(std::clamp(cfg.gamepad_deadzone, 0.0f, 0.90f)));

    out << "[Launcher]\n"
        << "language=" << lang_str << "\n"
        << "resolution=" << res_str << "\n"
        << "iso_path=" << cfg.iso_path << "\n"
        << "controls=" << ctrl_str << "\n"
        << "hud_status=" << (cfg.hud_status ? "1" : "0") << "\n"
        << "fullscreen=" << (cfg.fullscreen ? "1" : "0") << "\n"
        << "mouse_sensitivity=" << sens_buf << "\n"
        << "mouse_sensitivity_x=" << sens_x_buf << "\n"
        << "mouse_sensitivity_y=" << sens_y_buf << "\n"
        << "invert_x=" << (cfg.invert_x ? "1" : "0") << "\n"
        << "invert_y=" << (cfg.invert_y ? "1" : "0") << "\n"
        << "aim_assist=" << (cfg.aim_assist ? "1" : "0") << "\n"
        << "discord_status=" << (cfg.discord_status ? "1" : "0") << "\n"
        << "discord_app_id=" << cfg.discord_app_id << "\n"
        << "control_direction=" << dir_str << "\n"
        << "mouse_aim_mode=" << aim_str << "\n"
        << "gamepad_deadzone=" << dz_buf << "\n"
        << "gamepad_sensitivity=" << gp_sens_buf << "\n";
    for (int i = 0; i < kBindActionCount; ++i) {
        const auto act = static_cast<psp_gfx::BindAction>(i);
        const char* akey = psp_gfx::bind_action_ini_key(act);
        if (!akey || !*akey) continue;
        const auto& pair = cfg.bindings[static_cast<size_t>(i)];
        out << "bind_kbm_" << akey << "=" << psp_gfx::format_kbm_bind(pair.kbm) << "\n";
        out << "bind_gp_"  << akey << "=" << psp_gfx::format_gp_bind(pair.gp)   << "\n";
    }
    return out.good();
}

void resolution_to_dimensions(LauncherResolution res, uint32_t& out_w, uint32_t& out_h) noexcept {
    switch (res) {
        case LauncherResolution::NATIVE:
            out_w = 480u;
            out_h = 272u;
            break;
        case LauncherResolution::HD_720P: // keeps the 480:272 aspect
            out_w = 1280u;
            out_h = 726u;
            break;
        case LauncherResolution::FHD_1080P:
            out_w = 1920u;
            out_h = 1088u;
            break;
        case LauncherResolution::QHD_1440P:
            out_w = 2560u;
            out_h = 1452u;
            break;
        case LauncherResolution::UHD_4K:
            out_w = 3840u;
            out_h = 2176u;
            break;
    }
}

LauncherResult run_launcher_ui(const LauncherConfig& initial_cfg,
                               const IsoChecker& check_iso,
                               const std::string& expected_disc_id,
                               bool cli_res_overridden) {
    LauncherResult result;
    result.config = initial_cfg;

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        std::fprintf(stderr, "[launcher] SDL_Init failed: %s\n", SDL_GetError());
        return result;
    }

    SDL_Gamepad* ui_gamepad = nullptr;
    SDL_JoystickID ui_gamepad_id = 0;
    auto open_ui_gamepad = [&]() {
        if (ui_gamepad && SDL_GamepadConnected(ui_gamepad)) return;
        if (ui_gamepad) { SDL_CloseGamepad(ui_gamepad); ui_gamepad = nullptr; ui_gamepad_id = 0; }
        int cnt = 0;
        if (SDL_JoystickID* ids = SDL_GetGamepads(&cnt)) {
            if (cnt > 0) {
                ui_gamepad = SDL_OpenGamepad(ids[0]);
                if (ui_gamepad) ui_gamepad_id = ids[0];
            }
            SDL_free(ids);
        }
    };
    open_ui_gamepad();

    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    const UiStrings* str = &get_strings(result.config.language);

    if (!SDL_CreateWindowAndRenderer(str->window_title,
                                     kWindowWidth,
                                     kWindowHeight,
                                     SDL_WINDOW_HIGH_PIXEL_DENSITY |
                                         (std::getenv("SF_LAUNCHER_CAPTURE_DIR") ? SDL_WINDOW_HIDDEN : 0),
                                     &window,
                                     &renderer)) {
        std::fprintf(stderr, "[launcher] SDL_CreateWindowAndRenderer failed: %s\n", SDL_GetError());
        SDL_Quit();
        return result;
    }

    SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);

    UiScale scale;
    scale.refresh(window, renderer);

    IsoUiState iso_ui;
    SDL_Texture* bg_tex = nullptr;
    const auto reload_background = [&]() {
        if (bg_tex) SDL_DestroyTexture(bg_tex);
        bg_tex = nullptr;
#ifdef _WIN32
        bg_tex = decode_png_wic(renderer, iso_ui.check.pic1_png);
#endif
        if (!bg_tex) bg_tex = create_fallback_bg_texture(renderer);
    };
    if (!result.config.iso_path.empty()) iso_ui.check = check_iso(result.config.iso_path);
    reload_background();
    const auto pick_iso = [&](const std::string& path) {
        IsoCheck c = check_iso(path);
        if (c.status != IsoCheck::Status::OK) { // keep the working ISO, if there is one
            iso_ui.rejected       = path;
            iso_ui.rejected_check = std::move(c);
            return;
        }
        iso_ui.rejected.clear();
        iso_ui.check           = std::move(c);
        result.config.iso_path = path;
        reload_background();
        LauncherConfig saved = initial_cfg; // remember the file even if the game is not started now
        saved.iso_path       = path;
        save_launcher_config(saved);
    };
    // The dialog answers on another thread; the path comes back as an event.
    const uint32_t iso_event = SDL_RegisterEvents(1);
    const auto open_iso_dialog = [&]() {
        if (iso_ui.dialog_open) return;
        iso_ui.dialog_open = true;
        static constexpr SDL_DialogFileFilter kFilters[] = {{"PSP ISO", "iso"}};
        static std::string s_folder;
        s_folder = result.config.iso_path.empty()
                       ? std::string()
                       : path_to_utf8(path_from_utf8(result.config.iso_path).parent_path());
        SDL_ShowOpenFileDialog(
            [](void* type, const char* const* files, int) {
                SDL_Event e{};
                e.type       = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(type));
                e.user.type  = e.type;
                e.user.data1 = (files && files[0]) ? SDL_strdup(files[0]) : nullptr;
                if (!files) std::fprintf(stderr, "[launcher] File dialog failed: %s\n", SDL_GetError());
                if (!SDL_PushEvent(&e)) SDL_free(e.user.data1);
            },
            reinterpret_cast<void*>(static_cast<uintptr_t>(iso_event)), window, kFilters, 1,
            s_folder.empty() ? nullptr : s_folder.c_str(), false);
    };
    const auto play_or_browse = [&]() -> bool {
        if (iso_ui.ready()) return true;
        open_iso_dialog();
        return false;
    };
    SDL_Texture* vignette_tex = create_vignette_texture(renderer);
    SDL_Texture* logo_tex = nullptr;
#ifdef _WIN32
    static constexpr uint8_t kLogoPng[] = {
#include "patriots_logo_png.inc"
    };
    logo_tex = decode_png_wic(renderer, std::vector<uint8_t>(std::begin(kLogoPng), std::end(kLogoPng)));
#endif

    TextCache text_cache(renderer);
    const LauncherLayout layout;

    if (const char* capture_dir = std::getenv("SF_LAUNCHER_CAPTURE_DIR"); capture_dir && *capture_dir) {
#ifdef _WIN32
        std::error_code ec;
        const std::filesystem::path dir_path(capture_dir);
        std::filesystem::create_directories(dir_path, ec);

        LauncherConfig cap_cfg = result.config;
        cap_cfg.language = LauncherLanguage::EN;
        render_launcher_frame(renderer, text_cache, scale, layout, bg_tex, vignette_tex, logo_tex,
                              iso_ui, cap_cfg, expected_disc_id, cli_res_overridden, -1.0f, -1.0f);
        if (SDL_Surface* surf_en = SDL_RenderReadPixels(renderer, nullptr)) {
            save_surface_png_wic(surf_en, dir_path / "launcher_en.png");
            SDL_DestroySurface(surf_en);
        }
        SDL_RenderPresent(renderer);

        cap_cfg.language = LauncherLanguage::TR;
        render_launcher_frame(renderer, text_cache, scale, layout, bg_tex, vignette_tex, logo_tex,
                              iso_ui, cap_cfg, expected_disc_id, cli_res_overridden, -1.0f, -1.0f);
        if (SDL_Surface* surf_tr = SDL_RenderReadPixels(renderer, nullptr)) {
            save_surface_png_wic(surf_tr, dir_path / "launcher_tr.png");
            SDL_DestroySurface(surf_tr);
        }
        SDL_RenderPresent(renderer);
#endif
        text_cache.clear();
        if (vignette_tex) SDL_DestroyTexture(vignette_tex);
        if (logo_tex) SDL_DestroyTexture(logo_tex);
        if (bg_tex) SDL_DestroyTexture(bg_tex);
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(window);
        SDL_Quit();
        result.should_launch = false;
        return result;
    }

    float mouse_x = -1.0f;
    float mouse_y = -1.0f;
    bool running = true;
    bool dragging_sens = false;
    KeybindUiState bind_ui{};
    bind_ui.gamepad_present = (ui_gamepad != nullptr);
    result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity);

    const auto set_sens_from_track_x = [&](float dx) {
        const float rel = std::clamp((dx - layout.sens_track_rect.x) / layout.sens_track_rect.w, 0.0f, 1.0f);
        result.config.mouse_sensitivity = clamp_mouse_sens(kMinMouseSens + rel * (kMaxMouseSens - kMinMouseSens));
    };

    const auto toggle_language = [&](LauncherLanguage next_lang) {
        if (result.config.language != next_lang) {
            result.config.language = next_lang;
            str = &get_strings(result.config.language);
            SDL_SetWindowTitle(window, str->window_title);
        }
    };

    while (running) {
        SDL_Event ev;
        if (SDL_WaitEventTimeout(&ev, 16)) {
            do {
                if (bind_ui.capture_action >= 0) {
                    const size_t cap_i = static_cast<size_t>(bind_ui.capture_action);
                    if (ev.type == SDL_EVENT_QUIT) {
                        result.should_launch = false;
                        running = false;
                        break;
                    }
                    if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && ev.button.button == SDL_BUTTON_RIGHT && bind_ui.capture_is_gp) {
                        bind_ui.capture_action = -1;
                        continue;
                    }
                    if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat) {
                        if (ev.key.key == SDLK_DELETE) {
                            if (bind_ui.capture_is_gp) result.config.bindings[cap_i].gp = {};
                            else result.config.bindings[cap_i].kbm = {};
                            bind_ui.capture_action = -1;
                            continue;
                        }
                        if (!bind_ui.capture_is_gp) {
                            const auto act = static_cast<psp_gfx::BindAction>(bind_ui.capture_action);
                            if (ev.key.scancode == SDL_SCANCODE_ESCAPE &&
                                act != psp_gfx::BindAction::PAUSE && act != psp_gfx::BindAction::MENU_BACK) {
                                bind_ui.capture_action = -1;
                            } else {
                                result.config.bindings[cap_i].kbm = {psp_gfx::KbmBindKind::KEY, static_cast<uint32_t>(ev.key.scancode)};
                                bind_ui.capture_action = -1;
                            }
                            continue;
                        }
                        if (ev.key.scancode == SDL_SCANCODE_ESCAPE) {
                            bind_ui.capture_action = -1;
                            continue;
                        }
                    }
                    if (!bind_ui.capture_is_gp) {
                        if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                            result.config.bindings[cap_i].kbm = {psp_gfx::KbmBindKind::MOUSE_BUTTON, ev.button.button};
                            bind_ui.capture_action = -1;
                            continue;
                        }
                        if (ev.type == SDL_EVENT_MOUSE_WHEEL) {
                            const float wy = (ev.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) ? -ev.wheel.y : ev.wheel.y;
                            if (std::abs(wy) > 0.0f) {
                                result.config.bindings[cap_i].kbm = {psp_gfx::KbmBindKind::MOUSE_WHEEL, (wy > 0.0f) ? 2u : 3u};
                                bind_ui.capture_action = -1;
                            }
                            continue;
                        }
                    } else {
                        if (ev.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
                            result.config.bindings[cap_i].gp = {psp_gfx::GpBindKind::BUTTON, ev.gbutton.button};
                            bind_ui.capture_action = -1;
                            continue;
                        }
                        if (ev.type == SDL_EVENT_GAMEPAD_AXIS_MOTION &&
                            (ev.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || ev.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) &&
                            ev.gaxis.value > 16000) {
                            result.config.bindings[cap_i].gp = {psp_gfx::GpBindKind::AXIS_POS, ev.gaxis.axis};
                            bind_ui.capture_action = -1;
                            continue;
                        }
                        if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
                            bind_ui.capture_action = -1;
                            continue;
                        }
                    }
                }

                if (ev.type == iso_event) {
                    iso_ui.dialog_open = false;
                    if (ev.user.data1) {
                        pick_iso(static_cast<const char*>(ev.user.data1));
                        SDL_free(ev.user.data1);
                    }
                    continue;
                }

                switch (ev.type) {
                    case SDL_EVENT_DROP_FILE:
                        if (ev.drop.data) pick_iso(ev.drop.data);
                        break;

                    case SDL_EVENT_QUIT:
                        result.should_launch = false;
                        running = false;
                        break;

                    case SDL_EVENT_GAMEPAD_ADDED:
                        open_ui_gamepad();
                        bind_ui.gamepad_present = (ui_gamepad != nullptr);
                        break;

                    case SDL_EVENT_GAMEPAD_REMOVED:
                        if (ui_gamepad && ev.gdevice.which == ui_gamepad_id) {
                            SDL_CloseGamepad(ui_gamepad);
                            ui_gamepad = nullptr;
                            ui_gamepad_id = 0;
                            open_ui_gamepad();
                        }
                        bind_ui.gamepad_present = (ui_gamepad != nullptr);
                        break;

                    case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    case SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED: {
                        const float prev_dpi = scale.dpi_scale;
                        scale.refresh(window, renderer);
                        if (std::abs(scale.dpi_scale - prev_dpi) > 0.01f) {
                            text_cache.clear();
                        }
                        break;
                    }

                    case SDL_EVENT_MOUSE_MOTION:
                        scale.to_design_mouse(ev.motion.x, ev.motion.y, mouse_x, mouse_y);
                        if (dragging_sens) {
                            set_sens_from_track_x(mouse_x);
                        }
                        break;

                    case SDL_EVENT_MOUSE_BUTTON_UP:
                        if (ev.button.button == SDL_BUTTON_LEFT) {
                            dragging_sens = false;
                        }
                        break;

                    case SDL_EVENT_MOUSE_WHEEL:
                        if (!bind_ui.active_binds_tab && point_in_rect(mouse_x, mouse_y, layout.sens_row_rect)) {
                            const float wy = (ev.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) ? -ev.wheel.y : ev.wheel.y;
                            if (wy > 0.0f) {
                                result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity + kStepMouseSens);
                            } else if (wy < 0.0f) {
                                result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity - kStepMouseSens);
                            }
                        } else if (bind_ui.active_binds_tab && point_in_rect(mouse_x, mouse_y, layout.card_rect)) {
                            const float wy = (ev.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) ? -ev.wheel.y : ev.wheel.y;
                            const int max_scroll = std::max(0, kBindActionCount - kVisibleBindRows);
                            if (wy > 0.0f) bind_ui.scroll_offset = std::max(0, bind_ui.scroll_offset - 1);
                            else if (wy < 0.0f) bind_ui.scroll_offset = std::min(max_scroll, bind_ui.scroll_offset + 1);
                        }
                        break;

                    case SDL_EVENT_MOUSE_BUTTON_DOWN:
                        if (ev.button.button == SDL_BUTTON_LEFT) {
                            scale.to_design_mouse(ev.button.x, ev.button.y, mouse_x, mouse_y);

                            if (point_in_rect(mouse_x, mouse_y, layout.lang_en_rect)) {
                                toggle_language(LauncherLanguage::EN);
                            } else if (point_in_rect(mouse_x, mouse_y, layout.lang_tr_rect)) {
                                toggle_language(LauncherLanguage::TR);
                            } else if (point_in_rect(mouse_x, mouse_y, layout.tab_general_rect)) {
                                bind_ui.active_binds_tab = false;
                                bind_ui.capture_action = -1;
                            } else if (point_in_rect(mouse_x, mouse_y, layout.tab_binds_rect)) {
                                bind_ui.active_binds_tab = true;
                                bind_ui.capture_action = -1;
                            } else if (bind_ui.active_binds_tab && point_in_rect(mouse_x, mouse_y, layout.reset_binds_rect)) {
                                result.config.bindings = psp_gfx::default_input_bindings();
                                bind_ui.capture_action = -1;
                            } else if (!bind_ui.active_binds_tab) {
                                if (point_in_rect(mouse_x, mouse_y, layout.res_rects[0])) {
                                    result.config.resolution = LauncherResolution::NATIVE;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.res_rects[1])) {
                                    result.config.resolution = LauncherResolution::HD_720P;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.res_rects[2])) {
                                    result.config.resolution = LauncherResolution::FHD_1080P;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.res_rects[3])) {
                                    result.config.resolution = LauncherResolution::QHD_1440P;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.res_rects[4])) {
                                    result.config.resolution = LauncherResolution::UHD_4K;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.ctrl_rects[0])) {
                                    result.config.controls = LauncherControlProfile::PSP_ORIGINAL;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.ctrl_rects[1])) {
                                    result.config.controls = LauncherControlProfile::MODERN_KBM_GAMEPAD;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.hud_row_rect)) {
                                    result.config.hud_status = !result.config.hud_status;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.fs_row_rect)) {
                                    result.config.fullscreen = !result.config.fullscreen;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.sens_minus_rect)) {
                                    result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity - kStepMouseSens);
                                } else if (point_in_rect(mouse_x, mouse_y, layout.sens_plus_rect)) {
                                    result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity + kStepMouseSens);
                                } else if (point_in_rect(mouse_x, mouse_y, layout.sens_track_rect)) {
                                    dragging_sens = true;
                                    set_sens_from_track_x(mouse_x);
                                } else if (point_in_rect(mouse_x, mouse_y, layout.invert_x_rect)) {
                                    result.config.invert_x = !result.config.invert_x;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.invert_y_rect)) {
                                    result.config.invert_y = !result.config.invert_y;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.assist_row_rect)) {
                                    result.config.aim_assist = !result.config.aim_assist;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.discord_row_rect)) {
                                    result.config.discord_status = !result.config.discord_status;
                                } else if (point_in_rect(mouse_x, mouse_y, layout.ctrl_dir_rect)) {
                                    result.config.control_direction =
                                        (result.config.control_direction == LauncherControlDirection::NORMAL)
                                            ? LauncherControlDirection::SWAPPED
                                            : LauncherControlDirection::NORMAL;
                                }
                            } else {
                                const int max_scroll = std::max(0, kBindActionCount - kVisibleBindRows);
                                if (point_in_rect(mouse_x, mouse_y, layout.bind_scroll_up_rect)) {
                                    bind_ui.scroll_offset = std::max(0, bind_ui.scroll_offset - 1);
                                } else if (point_in_rect(mouse_x, mouse_y, layout.bind_scroll_dn_rect)) {
                                    bind_ui.scroll_offset = std::min(max_scroll, bind_ui.scroll_offset + 1);
                                } else {
                                    for (int vi = 0; vi < kVisibleBindRows; ++vi) {
                                        const int idx = bind_ui.scroll_offset + vi;
                                        if (idx >= kBindActionCount) break;
                                        if (point_in_rect(mouse_x, mouse_y, layout.bind_kbm_rect(vi))) {
                                            bind_ui.capture_action = idx;
                                            bind_ui.capture_is_gp  = false;
                                            break;
                                        }
                                        if (point_in_rect(mouse_x, mouse_y, layout.bind_gp_rect(vi))) {
                                            bind_ui.capture_action = idx;
                                            bind_ui.capture_is_gp  = true;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (point_in_rect(mouse_x, mouse_y, layout.play_rect)) {
                                result.should_launch = play_or_browse();
                                running = !result.should_launch;
                            } else if (point_in_rect(mouse_x, mouse_y, layout.iso_browse_rect)) {
                                open_iso_dialog();
                            } else if (point_in_rect(mouse_x, mouse_y, layout.exit_rect)) {
                                result.should_launch = false;
                                running = false;
                            }
                        }
                        break;

                    case SDL_EVENT_KEY_DOWN:
                        switch (ev.key.key) {
                            case SDLK_RETURN:
                            case SDLK_KP_ENTER:
                                result.should_launch = play_or_browse();
                                running = !result.should_launch;
                                break;
                            case SDLK_O:
                                open_iso_dialog();
                                break;
                            case SDLK_ESCAPE:
                                result.should_launch = false;
                                running = false;
                                break;
                            case SDLK_K:
                                bind_ui.active_binds_tab = !bind_ui.active_binds_tab;
                                bind_ui.capture_action = -1;
                                break;
                            case SDLK_UP:
                            case SDLK_DOWN:
                                if (bind_ui.active_binds_tab) {
                                    const int max_scroll = std::max(0, kBindActionCount - kVisibleBindRows);
                                    bind_ui.scroll_offset = std::clamp(
                                        bind_ui.scroll_offset + (ev.key.key == SDLK_DOWN ? 1 : -1),
                                        0, max_scroll);
                                }
                                break;
                            case SDLK_L:
                            case SDLK_F1:
                                toggle_language(result.config.language == LauncherLanguage::EN
                                                    ? LauncherLanguage::TR
                                                    : LauncherLanguage::EN);
                                break;
                            case SDLK_1:
                                result.config.resolution = LauncherResolution::NATIVE;
                                break;
                            case SDLK_2:
                                result.config.resolution = LauncherResolution::HD_720P;
                                break;
                            case SDLK_3:
                                result.config.resolution = LauncherResolution::FHD_1080P;
                                break;
                            case SDLK_4:
                                result.config.resolution = LauncherResolution::QHD_1440P;
                                break;
                            case SDLK_5:
                                result.config.resolution = LauncherResolution::UHD_4K;
                                break;
                            case SDLK_LEFT:
                            case SDLK_RIGHT: {
                                const int dir = (ev.key.key == SDLK_RIGHT) ? 1 : -1;
                                const int next = (static_cast<int>(result.config.resolution) + dir + 5) % 5;
                                result.config.resolution = static_cast<LauncherResolution>(next);
                                break;
                            }
                            case SDLK_TAB:
                            case SDLK_C:
                                result.config.controls =
                                    (result.config.controls == LauncherControlProfile::PSP_ORIGINAL)
                                        ? LauncherControlProfile::MODERN_KBM_GAMEPAD
                                        : LauncherControlProfile::PSP_ORIGINAL;
                                break;
                            case SDLK_H:
                                result.config.hud_status = !result.config.hud_status;
                                break;
                            case SDLK_F11:
                                result.config.fullscreen = !result.config.fullscreen;
                                break;
                            case SDLK_X:
                                result.config.invert_x = !result.config.invert_x;
                                break;
                            case SDLK_Y:
                                result.config.invert_y = !result.config.invert_y;
                                break;
                            case SDLK_A:
                                result.config.aim_assist = !result.config.aim_assist;
                                break;
                            case SDLK_D:
                                result.config.control_direction =
                                    (result.config.control_direction == LauncherControlDirection::NORMAL)
                                        ? LauncherControlDirection::SWAPPED
                                        : LauncherControlDirection::NORMAL;
                                break;
                            case SDLK_MINUS:
                            case SDLK_KP_MINUS:
                            case SDLK_LEFTBRACKET:
                                result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity - kStepMouseSens);
                                break;
                            case SDLK_EQUALS:
                            case SDLK_PLUS:
                            case SDLK_KP_PLUS:
                            case SDLK_RIGHTBRACKET:
                                result.config.mouse_sensitivity = clamp_mouse_sens(result.config.mouse_sensitivity + kStepMouseSens);
                                break;
                            default:
                                break;
                        }
                        break;

                    default:
                        break;
                }
            } while (running && SDL_PollEvent(&ev));
        }

        if (!running) break;

        render_launcher_frame(renderer,
                              text_cache,
                              scale,
                              layout,
                              bg_tex,
                              vignette_tex,
                              logo_tex,
                              iso_ui,
                              result.config,
                              expected_disc_id,
                              cli_res_overridden,
                              mouse_x,
                              mouse_y,
                              bind_ui);
        SDL_RenderPresent(renderer);
    }

    if (result.should_launch) {
        save_launcher_config(result.config);
    }

    if (ui_gamepad) {
        SDL_CloseGamepad(ui_gamepad);
        ui_gamepad = nullptr;
    }

    text_cache.clear();
    if (vignette_tex) SDL_DestroyTexture(vignette_tex);
    if (logo_tex) SDL_DestroyTexture(logo_tex);
    if (bg_tex) SDL_DestroyTexture(bg_tex);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    SDL_Quit();

    return result;
}

} // namespace sfdm_launcher
