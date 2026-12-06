# Method: matching C for the GBA

A GBA cartridge is one flat image mapped at `0x08000000`. The header is 256
bytes; the entry instruction at `0x08000000` branches to the C runtime startup
(usually around `0x080000C0`), which copies `.data`, clears `.bss`, and calls the
game's main.

## Units

A **unit** is a function plus the literal pool it owns. On ARMv4T/Thumb, a
literal pool is a run of 32-bit constants placed after the function and loaded
with `ldr rX, [pc, #imm]`. The unit's size is the distance from the function's
first byte to the next unit (or the end of the pool). When a function is
decompiled, the compiler regenerates the pool; the bytes are compared including
the pool, so every pinned address must be correct.

## Complete split

`scripts/split_units.py` merges three sources into `config/units.json`, an
ordered, non-overlapping map that covers every byte of the ROM:

| type | meaning | verified |
|------|---------|----------|
| `func` | decompiled C unit from `config/functions.json` | yes (bytes) |
| `lib` | compiler library member matched relocation-aware | yes (bytes) |
| `blob` | heuristic start whose first bytes look like a prologue | no |
| `data` | gap between starts (literals, tables, padding, unsplit code) | no |

Verified C and library ranges win over heuristic starts. The split asserts
`sum(size) == len(ROM)`; `scripts/build_units.py` emits one `.incbin` slice per
unit, links it at the base address, and requires the result to equal
`baserom.gba`. With `--check-c` it also compiles every `func` unit, overlays the
compiled bytes, and requires the final image to stay byte-identical.

The unit map is a work queue, not a claim. Only `verified: true` ranges have
proven boundaries; `blob` and `data` units are honest placeholders that keep the
build complete while functions are converted.

## Library members

`scripts/map_libraries.py TOOLCHAIN ROM` extracts each `libc.a`/`libgcc.a`
member's `.text`, reads its relocations with `objdump`, and searches the ROM
while ignoring relocated words (a linked `BL` or absolute address differs from
the archive's zero placeholder). It reports address, member, archive, matched
length and score, and `make setup` writes `config/library.json`.

A very short, low-score match (a few bytes) is plausible but not proof: confirm
it by disassembly or by rebuilding it from the archive object before trusting
its name. Matches that overlap a verified C unit are dropped, because the C unit
is stronger evidence.

## Byte matching

`scripts/match_function.py`:

1. Compiles `source.c` with the identified compiler and the entry's flags.
2. Assembles with modern GNU `as` (`-mthumb-interwork`).
3. Generates a linker script that:
   * places `.text` at the function's original address,
   * defines data globals at their original addresses,
   * defines each callee as a Thumb function in its own section at its original
     address (so `BL` resolves without an interworking thunk).
4. Links, extracts `.text`, and compares to `baserom.gba` at the original offset.

If the first mismatch is in a literal-pool word, a global or callee address is
wrong. If it is in the prologue/epilogue, the flags (`-mthumb-interwork`, `-O2`,
signedness) or the parameter types are wrong.

## Thumb vs ARM

Most GBA game code is Thumb; startup, interrupt handlers, and some libraries are
ARM. `agbcc` compiles Thumb by default; `-marm` is not a thing in this driver,
so ARM units are assembled from `.s`. Detect the mode from the bytes: a 32-bit
ARM prologue (`e92d....` = `push {..., lr}`) versus a 16-bit Thumb `push`
(`b5xx`), and from branch targets' low bit (Thumb targets are odd).

## What not to do

* Do not use `.incbin` in a decompiled C unit to "match" bytes.
* Do not accept an equivalent-looking function without the byte check.
* Do not share one global linker script across functions; each unit is linked
  at its own address so `BL` and literal pools are exact.
* Do not assume `-O2`; a few units are `-O1`, `-Os`, or omit interworking.
