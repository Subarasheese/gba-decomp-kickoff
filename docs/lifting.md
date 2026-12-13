# Lifting and equivalence verification

Matching C (steps 4–5) proves a function byte for byte, one at a time. The
lifter gets a whole cartridge to **behaviorally equivalent C** quickly. It
translates each function's instructions to C, compiles that C with the
game's compiler, and runs both in Unicorn on many inputs. A function counts
as verified only when the C and the original agree on every input tried
and those inputs exercise every branch outcome that can happen. That is
weaker than a byte match, so the lifted C is never presented as matching.
It is a starting point for matching work and the input for the native port.

## Running it

```sh
toolchain/venv/bin/pip install 'capstone>=5,<6' 'unicorn>=2.1,<2.2' z3-solver
make lift                                   # whole cartridge, parallel
make lift LIFT_ARGS='--only 0x08001234,0x08005678 --output build/lift_try'
make lift LIFT_ARGS='--seed-cases build/lift_all/seed_cases.json --output build/lift_2'
```

The lifter needs Python 3.10+, Capstone 5, Unicorn 2.1, the game's compiler
(as for matching), and a host C compiler (`CC`, default `cc`) for the
CPU-state fallback. `z3-solver` is optional.

`scripts/lift_all.py` is the driver behind `make lift`:

* It finds Thumb candidates (call targets, prologues, pointer tables, gaps
  between decoded routines). It splits them across `--jobs` worker
  processes, each running `batch_equiv.py`.
* It infers stack arguments: a decoded callee that reads a fixed incoming
  slot and a direct caller that writes the matching outgoing slot.
* Verified C units in `config/functions.json` and library members in
  `config/library.json` count as verified callees.
* A worker that dies has the entry it was on reported as `crash`, and the
  rest of its batch runs in a new worker. `--resume build/.lift-XXXX`
  continues a stopped run.
* It writes `build/lift_all/report.json`, the C in `verified/` and
  `drafts/`, and `seed_cases.json`.

`make lift-batch` runs `batch_equiv.py` alone in one process, the older
entry point, with the same verifier.

Project settings it reads from `config/compiler.json`, besides the
compiler and binutils paths:

| key | meaning |
|---|---|
| `lift_scan_end` | upper address of the candidate scan (default: end of ROM). Set it to the end of code to keep data out. |
| `arm_state_entries` | ARM regions (`name`, `start`, `end`, optional `resumes` and `irq`) to lift as whole CPU states, such as the cartridge entry and the IRQ dispatcher. |
| `thumb_stack_call_widths`, `thumb_stack_args` | stack arguments of Thumb routines that cannot be inferred. |
| `thumb_verification_step_budgets` | a larger instruction budget for long-running routines. |
| `thumb_wide_callees`, `thumb_void_callees`, `thumb_noreturn`, `thumb_callee_args`, `thumb_callback_arities`, `thumb_extra_entries`, `thumb_long_branches`, `thumb_uninit_zero`, `thumb_preserve_ip_sites` | lifter overrides, as for `batch_equiv.py`. |
| `startup_copies`, `startup_arm_entries`, `rom_arm_entries`, `thumb_arm_veneers` | ARM code copied to IWRAM at boot, or run from ROM. |

`config/equiv_cases.json` holds fixtures by address: the input
registers and initial memory for routines whose inputs the search cannot
build, such as an interpreter whose script lives behind several pointers.

```json
{"0x08012345": [{"args": ["0x02001000", 0, 0, 0],
                 "memory": {"0x02001000": "0500000000000000ffffffff",
                            "0x0F100000": "ffffffff"}}]}
```

A fixture can set words of the mock table at `0x0F100000`, which replace
callees as the search does (below).

## What "verified" means

* At least four distinct passing inputs.
* Every outcome of every conditional branch that can happen is covered.
  Outcomes ruled out are reported in `infeasible_edges` (register
  analysis) and `proved_infeasible_edges` (Z3, below).
* Return values, RAM, I/O, BIOS calls and the sequence of calls with their
  arguments agree between the original and the compiled C.
* If coverage needed callees replaced by chosen results, those callees must
  be verified too. Otherwise the function is demoted to `partial` with
  `unverified_mocked_callees` (see "Replacing callees").

`report.json` also records each entry's discovery evidence, its coverage
and the first difference found. `counts_outermost` leaves out candidates
that start inside another candidate's span (`nested_in`). Those are
alternate entry points or data that decodes as code.

## Finding inputs

Random and structured inputs come first. These are RAM pointers, routine
constants, small scalars, and values guided by the comparisons, bit tests,
jump tables and faults seen along the original's paths. What they leave
uncovered goes to a **concolic search** (`concolic.py`):

* It replays a case and records each branch condition as an expression over
  the argument registers, the initial bytes of fixture RAM, and the
  read-only `VCOUNT` and `KEYINPUT` registers.
* To reach an uncovered outcome it changes the inputs the condition depends
  on, keeping the earlier conditions where possible.
* For a branch that no run reached, it steers. It takes the runs that
  stopped closest to the branch and flips the branch where each left the
  code that can still reach it.
* A condition that never depends on the inputs is reached by flipping
  conditions decided before it. That includes combinations of two to four
  flips for flags that earlier branches set to 0 or 1.
* Late steps run when the search stalls:
  * Pointer repair aims a wild pointer at a spare RAM block, so what it
    reads becomes an input.
  * Aliasing aims a pointer at memory the run wrote earlier.
  * Callee replacement replaces callees (next section).
* The late steps take turns going first. Steering leads them while it keeps
  gaining coverage, and joins the turns after 64 late cases without a gain,
  so neither can starve the other.
* Finally Z3 (`smt.py`) solves each remaining condition exactly on the runs
  that reached it. It prefers the solution nearest the run's own inputs.

The display moves on as a routine runs: each read of `VCOUNT` sees the next
scanline, wrapping after 228. So a loop that waits for a scanline, as
sound drivers do at init, terminates in the emulator.

Thumb loads and stores at unaligned addresses behave as on the ARM7 (word
rotation, odd halfword rotation, odd signed halfword reads one byte). A
case that faults on unmapped memory, unmodeled I/O, or a DMA or BIOS
transfer outside modeled memory is replayed under a tolerant model. The
compiled C runs under the same model and the accesses are compared.

## Replacing callees

Some outcomes depend only on what a callee returns. The verifier can replace
a direct callee: the call and its arguments are still recorded, its result
registers come from a mock table that the search treats as inputs, and the
registers its summary clobbers get the same junk on both sides. A table word
can instead let the callee run (`MOCK_PASS`) or return zero (`MOCK_AUTO`).

A function that calls through a register, and has no tail calls, replaces
those calls the same way. The replacement returns one result in `r0`,
with `r0`–`r3` and `r12` clobbered, as for any call the C makes through a
function pointer. This reaches script interpreters whose handlers would
otherwise run on unset memory.

Coverage that needs replaced callees holds only if those callees are
equivalent too. The report lists them in `mocked_callees`, and
`mocked_cover` records which outcomes each set of replaced callees reached.
The driver demotes a function unless the cases whose replaced callees are
all verified cover those outcomes, repeating until nothing changes.

## Proving outcomes unreachable

When the tests leave an outcome of a conditional branch uncovered, Z3 checks
whether it is reachable at all (`dead_edges.py`):

* It runs the paths that end at the branch symbolically, backwards from the
  branch for up to 48 instructions. Each path starts from what the
  register analysis knows at its first instruction.
* RAM is one array over canonical addresses, so mirrors share bytes. ROM
  reads come from the image.
* Everything else becomes an unknown value: calls and BIOS services (which
  also make memory unknown), reads of I/O, BIOS, save or video memory, open
  bus, unaligned accesses, and stores that may start a DMA transfer. So a
  pointer from outside the function may address an I/O register, and two
  reads through it may differ.
* An outcome counts as unreachable only when every path to it is. It is
  then listed in `proved_infeasible_edges` and no longer needed for
  verification.

Like the emulator, the proof assumes that no interrupt changes memory while
the function runs. Without `z3-solver` installed the prover proves nothing,
and the lifter works as before.

## The Thumb-state fallback

Some code cannot be written as ABI C: it reads registers it never set,
keeps its return address in a scratch register, shares epilogues with
other functions, or contains inline ARM. For these, `lift_thumb_state.py`
emits C that steps the original registers, flags and memory directly.
`verify_thumb_state.py` compares the state after every instruction against
the ROM, using the host C compiler (`CC`, default `cc`).

When the fallback replaces the ABI lift, the report marks the backend
`thumb-state` and keeps the ABI result in `abi_lift`. If the ABI lift is
kept, the fallback's result is in `state_lift`. ARM regions in
`arm_state_entries` are lifted the same way by `lift_arm_state.py` and
`verify_arm_state.py`. Their IRQ cases cover every intersection of the 14
interrupt bits.

## Saved cases

Each run writes `seed_cases.json`. For each function it holds the passing
cases that first covered each outcome, plus enough cases to verify, up to
48. That covers both the ABI verifier and the Thumb-state fallback. Pass
the file to a later run with `--seed-cases` and those cases are replayed
first, before the search.

They go through the same checks again, so they claim nothing by
themselves. But outcomes a run covered stay covered when a change to the
search takes it down another path.

Merge the files of several runs (a per-address union of cases) rather than
keeping only the latest one: each search change finds some functions and
loses others, and the union keeps them all.

## Tests

```sh
PYTHONPATH=scripts python3 -m unittest discover -s tests       # lifter unit tests
GBA_DECOMP_PROJECT=/path/to/project PYTHONPATH=scripts \
    python3 -m unittest scripts/test_lift_equiv.py              # needs agbcc + binutils
```

Every test assembles its own few instructions. No game data is involved.
