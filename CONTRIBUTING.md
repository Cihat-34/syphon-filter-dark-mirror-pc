# Contributing

- Never add game data: no ISO, `generated/` code, textures, videos, sounds, text dumps or save files.
- Keep a change small and say how you tested it. Run `ctest --test-dir build --output-on-failure`.
- Fix the cause for the whole game, not for one place, and follow PSP behaviour. No global workarounds such as turning off depth testing.
- This is a port, not a remaster. Faults of the original game stay as they are.
- No Windows-only or x86-only code in the runtime unless it has a portable fallback. Weak devices matter.
- No unlimited logging in code that runs every frame.
- Do not copy code from projects whose license does not fit. If you use someone's code, add it to `THIRD_PARTY.md`.
