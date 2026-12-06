# Working on gba-decomp-kickoff

* The kickoff is a thin, honest toolkit: identify, split, build, match. It must
  never claim a match it did not verify byte for byte.
* Prefer standard-library Python 3.6+ in `scripts/`. Optional heavy analysis
  (Capstone) must degrade gracefully.
* A new compiler entry comes from `decompme/compilers`; add its upstream URL to
  `docs/compilers.md` and teach `scripts/identify_compiler.py` where its
  `libc.a`/`libgcc.a` live.
* A change to matching is tested on a synthetic ROM: one function assembled from
  known bytes, then matched. Do not commit game data.
* Everything written into a project (`baserom.gba`, `build/`) is git-ignored.
* Keep the template buildable with only the fetched toolchain and Python 3.
