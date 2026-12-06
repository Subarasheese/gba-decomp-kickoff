# GBA compilers (from `decompme/compilers`)

Source: <https://github.com/decompme/compilers>, `values.yaml` entries under
`# GBA`, and `platforms/gba/*/Dockerfile`.

| id | upstream artifact | target | notes |
|----|-------------------|--------|-------|
| `agbcc` | `https://github.com/pret/agbcc/releases/download/release/agbcc.tar.gz` | `arm-elf`, GCC **2.9-arm-000512** | The standard GBA decompiler (Pokémon Gen 3 and many third-party games). Ships `bin/agbcc`, `bin/agbcc_arm`, `bin/old_agbcc` (native Linux x86-64), `lib/libc.a`, `lib/libgcc.a`, `include/`. |
| `agbcc-fe8j` | `https://github.com/laqieer/agbcc/releases/download/fe8j-v1/agbcc.tar.gz` | `arm-elf` | `agbcc` variant for Fire Emblem 8 (Japanese). Same driver shape. |
| `agbccpp` | `https://github.com/notyourav/agbcc/releases/download/cp/agbcc.tar.gz` | `arm-elf` | C++-capable `agbcc` fork. |
| `gcc2.96` | `https://github.com/SBird1337/camelot-gcc/releases/download/2.96/gcc-2.96-20000731-armelf.tar.gz` | `arm-elf`, GCC **2.96** (Camelot build) | Camelot's compiler. The decomp.me artifact is a **32-bit Linux i386** build (needs 32-bit glibc). The original Camelot toolchain is a **Windows** binary and needs **wibo**. |

The Dockerfile template is `common/default`: download the tarball, extract to
`/compilers/gba/<id>`, mark binaries executable, export `/compilers`. There is
no wibo step in the decomp.me image because the archived artifacts happen to be
Linux executables.

## How `agbcc` is driven

`agbcc` is a `cc1`-style compiler, not a full driver:

```sh
agbcc -mthumb-interwork -O2 -o out.s in.c     # -> GNU as syntax, Thumb by default
arm-none-eabi-as -mthumb-interwork -o out.o out.s
arm-none-eabi-ld -T link.ld -o out.elf out.o
```

It does **not** accept `-c` and does not assemble or link.

`agbcc` defaults to Thumb. `-mthumb-interwork` selects the ARMv4T interworking
return sequence (`pop {r1}; bx r1`) instead of `pop {pc}`. The flag must match
the original unit; this is a per-function property.

## Identification evidence

Do not choose a compiler by publisher. Extract each compiler's `libc.a` and
`libgcc.a`, and search the ROM for long exact runs. Compiled C (`memcpy`,
`memset`) differs between GCC 2.9 and 2.96; hand-written `libgcc` (`__udivdi3`,
`__umodsi3`) is shared and identifies the GCC 2.x family.

The script `scripts/identify_compiler.py` does exactly this and prints a score
per compiler plus the matching symbol addresses.

## wibo

[`decompals/wibo`](https://github.com/decompals/wibo) runs simple 32-bit Windows
PE binaries without Wine. Use it only when the selected compiler is a Windows
build:

```sh
wibo /path/to/cc1.exe -mthumb-interwork -O2 -o out.s in.c
```

`scripts/with_wibo.sh <wibo> <cc1.exe> ...` is a thin wrapper. The Linux
`agbcc` and the 32-bit Linux `gcc2.96` artifact do not need it.
