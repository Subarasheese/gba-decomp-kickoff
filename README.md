# gba-decomp-kickoff

Give an AI agent a Game Boy Advance ROM and it starts a **matching decompilation**:
the ROM is split, a build reproduces the original **byte for byte**, functions are
decompiled to C, and every decompiled function is proven by compiling it with the
game's original compiler and comparing the bytes.

This is the GBA sibling of
[dc-decomp-kickoff](https://github.com/consolesplayingconsoles/dc-decomp-kickoff),
adapted for the GBA's ARM7TDMI, Thumb/ARM interworking, 256-byte cartridge header,
and the small set of compilers the GBA decomp community actually used.

## What makes GBA different

| | Dreamcast (dc-decomp-kickoff) | Game Boy Advance (this) |
|---|---|---|
| CPU | Hitachi SH-4 | ARM7TDMI (ARMv4T, ARM + Thumb) |
| Executable | boot file on a GD-ROM | one flat cartridge image, mapped at `0x08000000` |
| Length | found by the loader | found by the header / file size |
| Compilers | Hitachi SHC | `agbcc` (GCC 2.9-arm-000512), `gcc2.96` (Camelot), `agbccpp`, `agbcc-fe8j` |
| Windows tools | SHC (runs under wibo) | usually native; **use wibo only if the chosen compiler is a Windows build** |
| Matching proof | byte or equivalent on an SH-4 simulator | byte-identical C compiled by the original compiler |

The list of GBA compilers and their build recipes is taken from
[decompme/compilers](https://github.com/decompme/compilers): see
[`docs/compilers.md`](docs/compilers.md). A worked end-to-end example is in
[`docs/case-study.md`](docs/case-study.md).

## The steps

| # | Step | What it does |
|---|------|--------------|
| 1 | **Setup and identification** | Fetch `agbcc` + ARM binutils; read the header; identify which GBA compiler built the ROM by matching the ROM against each compiler's `libc.a`/`libgcc.a`. |
| 2 | **Byte-identical baseline** | Split the ROM into a linker-script project that rebuilds the cartridge **byte for byte** from `asm/`. |
| 3 | **Survey and split** | Find candidate functions (BL/BX targets, ARM/Thumb prologues), write `build/functions.tsv`, match `libc.a`/`libgcc.a` members relocation-aware, and merge everything into a complete byte-covering unit map (`config/units.json`). |
| 4 | **Matching C, one function at a time** | Write C, compile it with the identified compiler at the original address, and compare the bytes. A function is done only when the bytes match. The permuter (`scripts/matcher/`) cleans lifter drafts (folds temporaries, rebuilds loops from gotos) and searches meaning-preserving rewrites until the bytes match; `mass.py` runs it over many functions. See [`docs/matching.md`](docs/matching.md). |
| 5 | **Build from C** | `make rom-c` links the complete split, replaces every proven C unit with its compiled bytes, and still produces a byte-identical cartridge; `make rom` is the plain baseline. |
| 6 | **Lift & equivalence verification** | `make lift` runs `lift_all.py`: parallel workers lift every Thumb and ARM function to C (`lift_cfg.py`, `lift_arm.py`, and a Thumb/ARM CPU-state fallback for code ABI C cannot express). Each is verified differentially in Unicorn: returns, RAM, I/O, BIOS calls and call traces. A concolic + Z3 input search must cover every branch outcome; Z3 proves the rest unreachable. Passing cases are saved for later runs. See [`docs/lifting.md`](docs/lifting.md). `scripts/check_signatures.py` verifies cross-TU C parameter arity across lifted files. |
| 7 | **Native PC port (optional)** | `template/port/` + `scripts/gen_port.py` compiles the decompiled/lifted C natively with SDL3 + OpenGL (no CPU emulation), including GBA PPU, DirectSound DMA1/DMA2 audio, 6/14-bit EEPROM saves, XInput/gamepad support, and headless verification. |
| 8 | **Progress** | `make progress` reports verified functions and bytes. |

## Quick start

```sh
git clone https://github.com/consolesplayingconsoles/gba-decomp-kickoff ~/.claude/skills/gba-decomp-kickoff
# then, in a fresh folder with your ROM:
~/.claude/skills/gba-decomp-kickoff/scripts/setup_toolchain.sh ./toolchain
# identify the compiler
./toolchain/venv/bin/python ~/.claude/skills/gba-decomp-kickoff/scripts/identify_compiler.py \
    ./toolchain "Game.gba"
# start a project from the template
cp -r ~/.claude/skills/gba-decomp-kickoff/template/. .
cp "Game.gba" baserom.gba
make setup && make rom-c && make progress
```

The skill version is in [`VERSION`](VERSION); `SKILL.md` is the procedure an
agent follows.

## Compiler choice (the short version)

* **`agbcc`** — GCC 2.9-arm-000512, the default for the GBA decomp scene (Pokémon
  Gen 3, and many third-party games). Native Linux binaries. This is what
  *Bruce Lee: Return of the Legend (USA)* uses.
* **`gcc2.96`** — the Camelot GCC 2.96 build (`arm-elf`). Some games (notably
  Camelot titles) need it. The decomp.me artifact is a 32-bit Linux build; the
  original Camelot release is a **Windows** binary, which is the case where
  **wibo** is required.
* **`agbccpp`** — the C++ variant of `agbcc`.
* **`agbcc-fe8j`** — the Fire Emblem 8 (Japanese) variant of `agbcc`.

Always decide by evidence, not by the publisher: the identification script
compiles nothing and instead matches the ROM's own `memcpy`/`memset` and
`libgcc` routines against each compiler's libraries.

## Third-party material

This toolkit never downloads ROMs, SDKs, or any copyrighted game material. The
ROM is supplied by the user and is excluded by the generated `.gitignore`.
Compiler binaries are fetched from their public upstream releases
(`pret/agbcc`, `decompme/compilers` recipes). The repositories named here are
identified only as the source of the build recipes; no affiliation or
representation is made.
