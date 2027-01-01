# Third-party code and libraries

| Component | Where | License |
|---|---|---|
| ATRAC3 / ATRAC3+ constant tables, as used in FFmpeg's `atrac3` and `atrac3plus` decoders | `runtime/psp-hle/src/audio_hle.cpp` | LGPL-2.1-or-later, [text](LICENSES/LGPL-2.1.txt) |
| SDL 3 | linked, `SDL3.dll` in releases | zlib |
| LLVM libc++ | linked, DLL in releases | Apache-2.0 with LLVM exception |
| GNU libiconv | DLL in releases | LGPL-2.1-or-later |
| Vulkan loader | part of the graphics driver | Apache-2.0 |

`audio_hle.cpp` as a whole is distributed under LGPL-2.1-or-later. You can change it and rebuild the program by following the README.
Constants in `avc_tables.hpp` are the ones fixed by the ITU-T H.264 standard.

The MIT license covers this project's own code only. It gives no rights to the game, its code, its data or its trademarks.
