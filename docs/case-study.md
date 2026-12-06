# Case study: Bruce Lee — Return of the Legend (USA)

ROM: `Bruce Lee - Return of the Legend (USA).gba`
(8 MiB, header title `BRUCE LEE`, game code `ALEE`, maker `7D`, version 0).

## Compiler

**`agbcc` (GCC 2.9-arm-000512)**. Evidence:

| symbol | ROM address | source | result |
|--------|-------------|--------|--------|
| `memcpy` | `0x080251C4` (94 B) | `agbcc` `libc.a` | exact match |
| `memset` | `0x08025224` (82 B) | `agbcc` `libc.a` | exact match |
| `__udivdi3` | `0x08024D28` (984 B) | `agbcc` `libgcc.a` | exact match |
| `__umodsi3` | `0x08025100` (192 B) | `agbcc` `libgcc.a` | exact match |

`scripts/identify_compiler.py` reports these members without needing relocation
info. Members that contain calls are skipped by the raw search unless their
relocated words happen to match, so `__udivdi3`/`__umodsi3` (which call
`__udivmoddi4`) are not listed; a relocation-masked comparison puts them at
`0x08024D28` (984 B) and `0x08025100` (192 B), both exact.

`gcc2.96` (Camelot) scored **zero** library matches. Compiling the same game
functions with `gcc2.96` vs `agbcc` also diverges:

* `func_0801EFD0` (drain loop): `agbcc -mthumb-interwork -O2` reproduces the ROM
  byte for byte; `gcc2.96 -mthumb -mthumb-interwork -O2` emits a different
  prologue and a different index computation.
* `func_0801F008` (queue push): same result.

**wibo was not used**, because the compiler is native (`agbcc` ships Linux
x86-64 binaries). The conditional rule in the task ("use wibo if the compiler is
Windows-only") did not trigger. `gcc2.96`'s decomp.me artifact is 32-bit Linux;
only the original Camelot Windows build would require wibo.

## Flags

* `libc` (`memcpy`, `memset`): `agbcc -O2` **without** `-mthumb-interwork`
  (epilogue is `pop {pc}`).
* game code: `agbcc -mthumb-interwork -O2` (epilogue is `pop {r1}; bx r1`).
* one tiny leaf, `func_08001544` at `0x08001544`: `agbcc -ffixed-r0 -O2`. Reserving
  `r0` moves the zero into `r1` and the global pointer into `r2`, matching the ROM;
  the default allocation (`r0` zero, `r1` pointer) differs in the first byte.

This mixed-mode layout is consistent with a prebuilt `agbcc` C library linked
into a game whose own units were compiled with interworking.

## Library matches

`tools/map_libraries.py toolchain "Bruce Lee - Return of the Legend (USA).gba"`
found 8 members. `memcpy` and `memset` are superseded by C units and are dropped
from the split, leaving 6 library units:

| member | address | size | score | note |
|--------|---------|------|-------|------|
| `mlock.o` | `0x08000DC4` | 8 | 8 | short; low confidence |
| `errno.o` | `0x0800B3DC` | 12 | 8 | short; low confidence |
| `fscanf.o` | `0x0801EE9C` | 20 | 16 | short wrapper; low confidence |
| `_call_via_rX.o` | `0x08024CEC` | 60 | 60 | exact, no relocations |
| `_udivdi3.o` | `0x08024D28` | 984 | 904 | call relocation masked |
| `_umodsi3.o` | `0x08025100` | 192 | 188 | call relocation masked |
| `memcpy.o` | `0x080251C4` | 96 | 96 | superseded by C |
| `memset.o` | `0x08025224` | 84 | 84 | superseded by C |

The short libc matches sit in the runtime area and are plausible, but their
scores are small; they stay labelled `lib` rather than being treated as proven C.

## Verified functions

| function | address | size | mode / flags | source |
|----------|---------|------|--------------|--------|
| `memcpy` | `0x080251C4` | 94 | Thumb, `-O2` | `src/libc/memcpy.c` |
| `memset` | `0x08025224` | 82 | Thumb, `-O2` | `src/libc/memset.c` |
| `func_08001514` | `0x08001514` | 48 | Thumb, interwork, `-O2` | `src/game/func_08001514.c` |
| `func_08001544` | `0x08001544` | 12 | Thumb, `-ffixed-r0 -O2` | `src/game/func_08001544.c` |
| `func_08001568` | `0x08001568` | 50 | Thumb, interwork, `-O2` | `src/game/func_08001568.c` |
| `func_0801EFD0` | `0x0801EFD0` | 56 (with pool) | Thumb, interwork, `-O2` | `src/game/drain.c` |
| `func_0801F008` | `0x0801F008` | 46 | Thumb, interwork, `-O2` | `src/game/queue.c` |
| `func_08001550` | `0x08001550` | 24 | Thumb, `-O2` | `src/game/func_08001550.c` |
| `func_0800159C` | `0x0800159C` | 34 | Thumb, interwork, `-O2` | `src/game/func_0800159C.c` |
| `func_080015C0` | `0x080015C0` | 12 | Thumb, interwork, `-O2` | `src/game/func_080015C0.c` |
| `func_080015CC` | `0x080015CC` | 6 | Thumb, `-O2` | `src/game/func_080015CC.c` |
| `func_080015D4` | `0x080015D4` | 24 | Thumb, interwork, `-O2` | `src/game/func_080015D4.c` |
| `func_080015EC` | `0x080015EC` | 22 | Thumb, interwork, `-O2` | `src/game/func_080015EC.c` |
| `func_08001604` | `0x08001604` | 16 | Thumb, `-O2` | `src/game/func_08001604.c` |

Sizes exclude inter-function alignment padding. `func_0801F008` is `queue_push`
(`table[count++] = value`, bounds 32) and `func_0801EFD0` drains the same table
(`while (count > 0) f(table[--count]);` then tail-calls a noreturn function),
using globals `count = 0x02000130` and `table = 0x020056F0`. The `0x080015xx`
group is a Q8 fixed-point library (`(dx²+dy²)<<8`, `(u16)sqrt<<8`,
`(s16)((a*b)>>8)`) calling the veneer `0x08000236` and `0x08024838`. The
`0x08001514`/`0x08001544` pair is the key scan (`KEYINPUT` at `0x04000130`,
current/new words at `0x0200015C`/`0x02000160`); `0x08001568` returns
`max(|dx|,|dy|) + min(|dx|,|dy|)/2` with branchless absolute values.

## Complete split

`make units` partitions all 8,388,608 bytes into 21,133 units.

* 163 verified C units (2,978 bytes) out of 1,771 census starts (9.20%).
* 6 library units (1,276 bytes).
* 7,813 candidate code blobs.
* 13,151 data gaps.

`make rom-units` links the split into a byte-identical ROM. `make rom-c` compiles
and overlays all 163 C units and produces the same ROM. The C and library units
account for 4,254 verified bytes.

## ROM notes

* `GAX ENGINE V2.35 Jun 17 2002` is Shin'en's sound engine (a data/string
  signature, not the game compiler).
* The header is standard; entry `0x08000000` -> `0x080000C0`.
* The C runtime startup copies `.data` from `0x087C2520` to `0x02000000`.
