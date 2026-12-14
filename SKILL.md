---
name: gba-decomp-kickoff
description: "Kick off and run a Game Boy Advance matching decompilation from a .gba ROM. Use when someone has a GBA ROM and wants a decomp project: identify the original compiler (agbcc / gcc2.96 / agbccpp / agbcc-fe8j), split the cartridge into a byte-identical build, decompile functions to C, and prove each function by recompiling it to the original bytes."
---

# Kicking off a GBA decompilation

The goal is a matching decomp: the cartridge rebuilds **byte for byte**, and a
function is done only when its C compiles with the game's original compiler to
exactly the original bytes. This works for the common case (the game is one flat
ROM at `0x08000000`). It does not apply to a ROM whose code is loaded and
relocated at runtime from compressed/overlay files; detect that early.

## Step 1 — Setup and identification

1. Ask the user for the `.gba` ROM. Never download one.
2. Install the toolchain (network, ~10 MB):
   ```sh
   scripts/setup_toolchain.sh ./toolchain
   ```
   It fetches `pret/agbcc` (native Linux x86-64) and the Arch
   `arm-none-eabi-binutils` package (modern GNU `as`/`ld`/`objcopy`/`nm`), with no
   root required. A `venv` with `capstone`, `unicorn`, `z3-solver` and
   `pycparser` is optional: the survey, the lifter (step 6) and the permuter
   (step 4) use it.
3. Read the header (title, game code, maker, version) with
   `scripts/identify_compiler.py`.
4. Identify the compiler. The script extracts each compiler's `libc.a`/`libgcc.a`
   members, finds long exact byte runs of them inside the ROM, and scores the
   compilers. `memcpy`/`memset` (C, compiler-specific) plus `__udivdi3`
   (assembly) are strong signals. **Do not guess from the publisher.**
   * If the winner is `gcc2.96` and the only available build is a Windows PE
     binary, run it through **wibo** (`scripts/with_wibo.sh`). The decomp.me
     artifact is a 32-bit Linux build, so wibo is not needed for that one; the
     original Camelot release is Windows.
   * Record the result in `config/compiler.json`.

## Step 2 — Byte-identical baseline

```sh
make setup      # survey, match libraries, build config/units.json
make rom        # assembles asm/rom.s and compares to baserom.gba
make rom-units  # links the complete split and compares to baserom.gba
```

`asm/rom.s` is a single `.incbin` of the ROM. It is the safety net: it always
rebuilds exactly, and it is what un-decompiled bytes come from. `make setup`
also surveys candidates, matches library members, and writes a complete unit map
(`config/units.json`) that covers every byte; `make rom-units` proves the split
by linking its `.incbin` slices.

## Step 3 — Function survey

`make setup` runs `scripts/split_rom.py`, which:

* collects ARM/Thumb branch targets and prologue candidates,
* merges them into a sorted list with sizes,
* writes `build/functions.tsv` (`addr size source name`).

Then `scripts/map_libraries.py TOOLCHAIN ROM` matches `libc.a`/`libgcc.a`
members relocation-aware (ignoring linked `BL`/absolute words) and writes
`config/library.json`. `scripts/split_units.py` merges verified C units, library
matches and heuristic starts into `config/units.json`: every byte is a `func`,
`lib`, `blob` or `data` unit, and `sum(size) == len(ROM)`.

Use the survey to choose the next function; do not trust it as ground truth.
Only `verified: true` units (C or library) have proven boundaries. Short,
low-score library matches are plausible but should be confirmed.

## Step 4 — Matching C

For each function:

1. Put the C in `src/` with a header-prototyped name (`func_0801F008` until a
   better name is known).
2. Add an entry to `config/functions.json`:
   ```json
   {
     "name": "func_0801F008",
     "addr": "0x0801F008",
     "size": 48,
     "source": "src/game/queue.c",
     "flags": ["-mthumb-interwork", "-O2"],
     "symbols": {
       "count": {"addr": "0x02000130"},
       "table": {"addr": "0x020056F0"}
     },
     "callees": {
       "func_08024CEC": "0x08024CEC"
     }
   }
   ```
3. `make check` compiles the source at the original address with the identified
   compiler, links it with the globals and callees pinned to their real
   addresses, and compares the bytes. Iterate until it says `MATCH`.

When the C is right but the bytes are not, let the permuter search the source
shapes agbcc wants (details in `docs/matching.md`):

```sh
make permute ADDR=0x0801F008 SRC=src/game/queue.c          # one function
tools/matcher/permute.py 0801F008 src/game/queue.c --score  # listing + score
make mass LIST=build/todo.txt MASS_ARGS='--time 600'       # many, from lift drafts
```

* It cleans lifter drafts first (folds temporaries, rebuilds loops and
  if/else from gotos), then applies rewrites that keep the function's
  meaning. A match is linked at the original address and compared byte for
  byte, like `make check`.
* `--score` lists the compiled and original instructions side by side; the
  score counts differing opcodes, registers and length.
* A draft still scoring in the hundreds after cleanup is too far from the
  original shape. Rewrite it into natural C (struct fields, real loop
  counters, natural parameter types) and permute that.
* Put a `// SYMBOL name 0xADDR` line in the draft for each global it uses.

Rules that make matches real:

* **Flags matter.** Library code in this ROM is compiled without
  `-mthumb-interwork`; game code uses `-mthumb-interwork`. Which one applies is
  part of the function's entry.
* **`-O2` is the default**, but verify per function.
* **Addresses matter.** Globals must be pinned; a literal-pool word carrying a
  wrong address fails the byte comparison.
* **Don't fake it.** No `.incbin` or inline assembly inside a decompiled C
  function unless the original really is hand-written assembly; if it is,
  matching assembly is the correct deliverable, not C. `tools/asm_unit.py`
  emits such a region (m4a's `m4a_1.s`, BIOS stubs) as one `asm()` block that
  reassembles to the ROM's bytes. A function the lifter or the permuter fails
  on is still compiled C: it stays C.

## Step 5 — Build from C

Replace the function's bytes in the ROM build with the compiled C. Because each
unit is placed at its original address and only replaces the same number of
bytes, `make rom-c` keeps matching: it links the split, compiles every `func`
unit, checks each against the ROM, overlays it, and requires the final image to
be byte-identical. A decompiled function whose compiled size differs cannot be
dropped in; shrink it (step 7 of dc-decomp-kickoff) or leave it as bytes.

## Step 6 — Lift and verify equivalence (optional, whole cartridge)

Byte matching proves one function at a time. To get every function to
behaviorally equivalent C first, for a port or as matching drafts:

```sh
toolchain/venv/bin/pip install 'capstone>=5,<6' 'unicorn>=2.1,<2.2' z3-solver pycparser
make lift LIFT_ARGS='--jobs 8'
make lift LIFT_ARGS='--seed-cases build/lift_all/seed_cases.json --output build/lift_2'
```

* Read `build/lift_all/report.json`: `counts_outermost` is the headline,
  and each function records its coverage, `missing_edges`, and
  `concolic_missing` (why the search could not reach them).
* `verified` means at least four agreeing inputs, every reachable branch
  outcome covered, and every replaced callee verified too. It is
  behavioral equivalence, never a byte match: report it as such.
* For a function the search cannot reach, write a fixture in
  `config/equiv_cases.json` (args, initial memory, mock-table words)
  instead of loosening the verifier.
* Keep a union of every run's `seed_cases.json` and pass it to the next
  run, so coverage never regresses when the search changes.
* Never accept a lift with status `mismatch`. It is a real behavioral
  difference, or a verifier bug to fix.

Details are in `docs/lifting.md`.

## Step 7 — Progress

`make progress` prints:

* verified functions / total functions in `config/functions.json`,
* verified code bytes,
* split coverage (`config/units.json`) and library members,
* the compiler and its evidence line.

## Step 8 — Optional Native PC Port & Verification

Once lifted/decompiled C covers the executable ROM, `template/port/` + `scripts/gen_port.py` can compile the game natively for the host CPU (SDL3 + OpenGL, zero CPU emulation):

1. Configure `"port"` in `config/compiler.json` (`entry`, `irq_table`, `crt0_copies`, `title`).
2. Run `python3 port/tools/gen_port.py` — it generates `port/gen/` and automatically runs `scripts/check_signatures.py` to catch cross-TU ABI mismatches.
3. Build with `cmake -S port -B build/native -G Ninja && ninja -C build/native`.

### Common GBA pitfalls to watch for
* **Stack-argument veneers**: If an ARM function in `relocated_arm_entries` / `rom_arm_entries` takes `stack_args > 0`, its Thumb veneer *must* also be listed in `thumb_stack_args` and `thumb_stack_call_widths` (verified automatically by `check_signatures.py`).
* **Indirect IRQ / VBlank callbacks**: Handlers stored only in RAM function-pointer tables (never called via direct `BL`) won't be discovered by static call-graph crawling — add them to `thumb_extra_entries`.
* **Self-modifying IWRAM ARM code**: Engines like Shin'en GAX copy ARM mixer templates to IWRAM and patch instructions (volume immediates, `add`/`sub` opcodes) at runtime. Static C lifted from ROM bytes cannot reflect runtime instruction patching; intercept those relocated calls in `gba_call()` with a native C implementation that reads the patched immediates/opcodes.

## Hard rules

* Never commit the ROM or anything carrying its bytes (`baserom.gba`,
  `build/`, extracted assets) — the generated `.gitignore` excludes them.
* A function is "done" only on a byte match, never on "looks equivalent".
* Prefer the smallest correct C; recompile after every change.
* When the compiler is a Windows-only binary, wrap *every* invocation in wibo;
  never mix wibo and native runs for the same unit.
