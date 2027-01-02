# Syphon Filter: Dark Mirror - PC port (static recompilation)

An unofficial native Windows port of the PSP game *Syphon Filter: Dark Mirror* (USA, `UCUS98641`).
The game's PSP code is translated to C++ ahead of time and runs on a small replacement for the PSP system software, with Vulkan graphics.
It is not an emulator with a game profile, and it is not a remaster: the game looks and plays like the original.

[Türkçe](README.tr.md)

> **Beta.** Every mission opens in our automated test, but the game has not been played from start to finish yet. Keep copies of your saves.

> **You need your own copy of the game.** This project contains no ISO, game data or Sony firmware, and we will not help you find them.

## Features

- Resolutions from the PSP original up to 4K, windowed or full screen
- Modern controls for keyboard and mouse or gamepad, or the original PSP controls
- Aim assist for mouse and gamepad, can be switched off
- Button prompts that follow the device in use: keyboard, Xbox or PlayStation
- Cutscene videos and in-game speech
- `mods` folder for replacing game files without touching the ISO
- Optional Discord status
- Launcher in English and Turkish

## Play

Needs 64-bit Windows 10 or 11 and a graphics card with an up-to-date Vulkan driver.

1. Download the `.zip` from the **Releases** page and extract all of it.
2. Start `sf_dark_mirror.exe`.
3. Press the ISO button and choose your own USA (`UCUS98641`) ISO. It is only read, never changed.
4. Pick resolution and controls, then start the game.

Windows may warn about an unknown publisher, because the file is not signed.

| File or folder | Use |
|---|---|
| `ms0` | Your saves, created on first start. Move it along when you update. |
| `sfdm_launcher.ini` | Your settings. |
| `mods` | Replacement files, see below. |

### Mods

A file in `mods/<name>/` replaces the file with the same path on the disc, for example
`mods/mymod/PSP_GAME/USRDIR/...`. Remove the folder to get the original back. Do not share mods that contain original game files.

## Build from source

The C++ code made from the game is **not** in this repository. You generate it from your own ISO.

Install [MSYS2](https://www.msys2.org) in `C:\msys64`, then in its CLANG64 shell:

```sh
pacman -S --needed mingw-w64-clang-x86_64-{clang,cmake,ninja,sdl3,vulkan-loader,vulkan-headers}
```

In the same shell, in the project folder:

```sh
# 1. Recompiler, runtime and unit tests
cmake --preset win-x64-ninja-release
cmake --build build -j 4
ctest --test-dir build --output-on-failure

# 2. Generate C++ from your ISO (opened read-only)
./build/tools/allegrex-recomp/allegrex_recomp.exe --iso "path/to/game.iso" --target targets/dark-mirror/target.toml --out generated/dark_mirror

# 3. Build the game
cmake --preset win-x64-ninja-release
cmake --build build --target sf_dark_mirror -j 4
./build/targets/dark-mirror/sf_dark_mirror.exe
```

Never commit `generated/`: it is derived from the game.

## Layout

| Path | Contents |
|---|---|
| `tools/allegrex-recomp` | Recompiler: PSP machine code to C++ |
| `runtime/psp-hle` | Kernel, files, sound, video and input in place of the PSP system |
| `runtime/psp-gfx` | Vulkan drawing, button prompts |
| `targets/dark-mirror` | The program and launcher |
| `tests` | Unit tests |

## Reporting bugs

Open an issue and fill in the form: version, mission, what you did, a screenshot. Never attach an ISO or game files.

## Contact

Questions? Discord: `hz.sago_`, or join the [Patriots Çeviri server](https://discord.gg/acQQ8VuuPd) (mostly Turkish). Please report bugs as issues, so that everyone can see them.

## Thanks

Thanks to whitecrow24 (Discord) for testing the port and helping me find its bugs.

## License

Code written for this project is under the [MIT license](LICENSE). `runtime/psp-hle/src/audio_hle.cpp` contains ATRAC3/ATRAC3+ tables under LGPL-2.1-or-later and is distributed under that license. See [THIRD_PARTY.md](THIRD_PARTY.md).

*Syphon Filter* and *PlayStation* are trademarks of Sony Interactive Entertainment. This project is not connected with or endorsed by Sony or Bend Studio.
