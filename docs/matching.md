# Matching with the permuter

`scripts/matcher/` turns C that does what a function does into C that
compiles to the function's exact bytes. It works on any draft: lifter output
(`make lift`), hand-written C, or C from an agent. A result counts only when
it links at the original address and every byte matches, so the permuter can
never report a match that is not one.

Needs `pycparser` and `capstone` in the toolchain venv (`setup_toolchain.sh`
installs them) and the project's `config/compiler.json`.

## Tools

| Tool | Use |
|------|-----|
| `matcher/permute.py ADDR FILE.c` | Search for a match from one draft. `--score` prints the side-by-side listing and the score of the file as written. `--size N` overrides the size, `--flags` the compiler flags; `--jobs`, `--time`, `--out` control the search. |
| `matcher/mass.py --from LIST` | Run the permuter over many functions, N at a time. Drafts come from `--drafts PATTERN` (`{addr}` is replaced), else `build/swarm/{addr}/draft.c` or `best.c`, else the newest lift report's C. `summary.json` lists, for each match, the `config/functions.json` entry it needs. |
| `asm_unit.py NAME START END OUT.c` | Emit hand-written assembly (m4a's `m4a_1.s`, BIOS stubs) as one file-scope `asm()` block that reassembles to the ROM's bytes. Only for code that cannot be C. |

Make targets: `make permute ADDR=0x08001234 SRC=src/f.c` and
`make mass LIST=build/todo.txt`.

## How a candidate is scored

1. agbcc compiles the candidate with the project's flags, plus
   `-Wuninitialized`.
2. The object's bytes are compared with the ROM, with relocated words
   (call targets and pool addresses) masked on both sides. Differences in
   opcode, register and length add up to the score; 0 means only relocations
   differ.
3. At score 0 the candidate is linked at the function's address with every
   `func_XXXXXXXX` callee and every `// SYMBOL name 0xADDR` symbol pinned. It
   is a match only if the linked bytes equal the ROM's.

The size is the code plus the literal pool after it (`core.full_size`): a
linear Thumb decode that skips the words the code loads, then extends over
pool words that follow the code. Pin a size by hand in
`build/swarm/0xADDR/size` when a function ends in data the decode cannot
see.

## Cleanup before the search

Lifter drafts are register-level C: `r0`..`r7` as locals, flag variables,
gotos. `matcher/normalize.py` first folds them toward source-like C:

* single-use temporaries and flag variables are folded into their uses
  (level 0, then wider levels), and condition chains are simplified;
* with `structured`, `matcher/structure.py` rebuilds loops and if/else
  from the gotos. agbcc's loop optimiser only sees structured loops, so a
  goto loop gets a different register allocation however its statements
  are permuted. The same loop written as `for` or `while` can match.

`permute.py` tries each level with and without structuring and starts from
the best-scoring version.

## Rewrites keep the meaning

Each search step applies random rewrites (`matcher/mutate.py`): swap
operands or statements, introduce or inline temporaries, change types,
casts, loop forms and so on. Every rewrite must keep what the function
computes. A rewrite that changes meaning can never lead to a match; it only
wastes the search. The rules:

* Statements are swapped or values moved only when no store in between can
  change what they read. Stores to distinct struct fields, distinct globals
  or differently sized typed objects do not alias; a call, or anything
  reached through a cast, aliases everything.
* A value moved into or out of a local keeps the local's type: when it does
  not fit, or it promotes differently, it gets a cast.
* A temporary is placed where it is computed on every path to every use.
* A local mirroring memory is replaced by the memory only when the local
  has the memory's type, and every change to it is stored straight back.
* A type change is allowed only when every value written fits the new type.
* A candidate that adds an agbcc "might be used uninitialized" warning is
  rejected.

`tests/test_structure.py` and `tests/test_rewrite_semantics.py` are
differential tests. They generate random programs (gotos for the
structurer; aliased memory, narrow types and calls for the rewrites), run
the original and transformed versions under the host compiler, and compare
results, memory and call traces. `REWRITE_CASES=2000` runs more cases.
`tests/test_permute_synthetic.py` compiles a known function into a
synthetic cartridge and has the permuter recover a match from a lifter-style
goto draft.

## What the permuter cannot do

It finds the source shape agbcc wants near a draft. It cannot invent the
original structure from a draft that is far from it. Register-level drafts
whose score stays in the hundreds after cleanup need a rewrite into natural
C first: struct fields instead of offsets, real loop counters, the natural
types of parameters. Then permute that. Typical patterns that agbcc output
comes from:

* `x % 8` rather than `x & 7` for a signed value; `while (n-- > 0)` with a
  narrow counter;
* globals and tables declared with `// SYMBOL` lines, not cast addresses;
* fields kept as `u32` where the original stored pointers as integers.

Inline assembly is acceptable only for code that cannot be C at all
(hand-written assembly, BIOS calls with register conventions C cannot
express). A function the lifter or the permuter fails on is still C.

## Flags per function

Library code is often built without `-mthumb-interwork` (a libm `powf`, for
example), and its soft-float helpers are then called directly instead of
through veneers. Put the flags in the function's `config/functions.json`
entry; `permute.py` uses them (or `--flags "-O2"`), else the project's
default.
