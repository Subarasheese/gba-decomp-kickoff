#!/usr/bin/env python3
"""Compile one decompiled C unit with the original compiler and compare bytes.

Usage:
  match_function.py PROJECT [--function NAME] [--all]

Reads PROJECT/config/compiler.json (tool paths; optional "cpp") and
PROJECT/config/functions.json (units). Every source is preprocessed
first (config "cpp", else clang, else cpp). A unit looks like:

  {
    "name": "queue_push",
    "addr": "0x0801F008",
    "size": 46,
    "source": "src/game/queue.c",
    "flags": ["-mthumb-interwork", "-O2"],
    "symbols": {"count": {"addr": "0x02000130"}},
    "callees": {"func_08024CEC": "0x08024CEC"}
  }

Exit code 0 iff every requested unit matches byte for byte.
"""
import sys, os, json, subprocess, tempfile, shutil


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def preprocessor(root, cfg):
    """The C preprocessor: config "cpp" if set, else clang, else cpp. Include
    paths are the project's include/ and src/."""
    includes = ["-I" + os.path.join(root, d) for d in ("include", "src")
                if os.path.isdir(os.path.join(root, d))]
    if cfg.get("cpp"):
        cpp = cfg["cpp"] if os.path.isabs(cfg["cpp"]) or not os.path.exists(os.path.join(root, cfg["cpp"])) \
            else os.path.join(root, cfg["cpp"])
        return [cpp, "-P", *includes]
    if shutil.which("clang"):
        return ["clang", "--target=arm-none-eabi", "-mcpu=arm7tdmi", "-mthumb", "-std=gnu89",
                "-E", "-P", *includes]
    return ["cpp", "-P", "-undef", "-traditional-cpp", *includes]


def compile_unit(root, cfg, unit, keep=False, source_text=None):
    """Compile and link a C unit at its requested address. Return (bytes, error)."""
    addr = int(unit["addr"], 0)
    src = os.path.join(root, unit["source"])
    if source_text is None and not os.path.exists(src):
        return None, "missing source: " + src

    def tp(p):
        return p if os.path.isabs(p) else os.path.join(root, p)

    agbcc = tp(cfg["compiler"])
    asm = tp(cfg["as"])
    ld = tp(cfg["ld"])
    objcopy = tp(cfg["objcopy"])
    flags = unit.get("flags", ["-O2"])
    tmp = tempfile.mkdtemp(prefix="gbamatch.")
    try:
        if source_text is not None:
            src = os.path.join(tmp, "a.c")
            with open(src, 'w') as f:
                f.write(source_text)
        s = os.path.join(tmp, "a.s")
        o = os.path.join(tmp, "a.o")
        co = os.path.join(tmp, "callees.o")
        elf = os.path.join(tmp, "a.elf")
        binout = os.path.join(tmp, "a.bin")
        lds = os.path.join(tmp, "l.ld")
        # agbcc has no preprocessor of its own (#define, #include, //
        # comments): every source goes through one first.
        i = os.path.join(tmp, "a.i")
        r = run([*preprocessor(root, cfg), "-o", i, src])
        if r.returncode:
            return None, "preprocessor failed:\n" + (r.stderr or r.stdout)
        src = i
        r = run([agbcc, *flags, "-o", s, src])
        if r.returncode or not os.path.exists(s):
            return None, "agbcc failed:\n" + (r.stderr or r.stdout)
        r = run([asm, "-mcpu=arm7tdmi", "-mthumb-interwork", "-o", o, s])
        if r.returncode:
            return None, "assembler failed:\n" + r.stderr
        objs = [o]
        callees = unit.get("callees", {})
        if callees:
            lines = [".syntax unified", ".thumb"]
            for i, (name, a) in enumerate(callees.items()):
                sec = ".callee_%d" % i
                lines += ['.section %s,"ax",%%progbits' % sec, ".thumb_func",
                          ".globl %s" % name, "%s:" % name, "    nop"]
            callee_source = os.path.join(tmp, "callees.s")
            with open(callee_source, 'w') as f:
                f.write("\n".join(lines) + "\n")
            r = run([asm, "-mcpu=arm7tdmi", "-mthumb-interwork", "-o", co, callee_source])
            if r.returncode:
                return None, "callee assembly failed:\n" + r.stderr
            objs.append(co)
        sy = "".join("%s = %s;\n" % (k, v["addr"] if isinstance(v, dict) else v)
                     for k, v in unit.get("symbols", {}).items())
        places = [(addr, ".text : { *(.text) *(.text.*) }")]
        for i, (name, a) in enumerate(callees.items()):
            places.append((int(a, 0), ".callee_%d : { *(.callee_%d) }" % (i, i)))
        places.sort()
        secs = [". = %#x;\n%s" % (a, e) for a, e in places]
        secs.append("/DISCARD/ : { *(.ARM.attributes) *(.comment) }")
        with open(lds, 'w') as f:
            f.write(sy + "SECTIONS {\n  " + "\n  ".join(secs) + "\n}\n")
        r = run([ld, "-T", lds, "-o", elf, *objs])
        if r.returncode:
            return None, "linker failed:\n" + r.stderr
        r = run([objcopy, "-O", "binary", "--only-section=.text", elf, binout])
        if r.returncode:
            return None, "objcopy failed:\n" + r.stderr
        with open(binout, 'rb') as f:
            return f.read(), None
    finally:
        if keep:
            print("kept", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def build_unit_bytes(root, cfg, unit, keep=False):
    """Return (ok, message, built_bytes). ok is True/False/None."""
    rom = os.path.join(root, cfg.get("rom", "baserom.gba"))
    if not os.path.exists(rom):
        return None, "missing ROM: " + rom, None
    with open(rom, 'rb') as f:
        romdata = f.read()
    built, error = compile_unit(root, cfg, unit, keep=keep)
    if error:
        return None, error, None
    off = int(unit["addr"], 0) - int(cfg.get("base", "0x08000000"), 0)
    size = int(unit["size"])
    ref = romdata[off:off + size]
    if len(built) < size or built[:size] != ref:
        first = "n/a"
        for i, (actual, expected) in enumerate(zip(built, ref)):
            if actual != expected:
                first = "%d (0x%02X != 0x%02X)" % (i, actual, expected)
                break
        msg = "size built=%d wanted=%d first_diff=%s" % (len(built), size, first)
        return False, msg, built
    return True, "%d bytes match" % size, built[:size]


def build_unit(root, cfg, unit, keep=False):
    ok, msg, _ = build_unit_bytes(root, cfg, unit, keep=keep)
    return ok, msg


def load(root):
    cfg = json.load(open(os.path.join(root, "config", "compiler.json")))
    fns = json.load(open(os.path.join(root, "config", "functions.json")))
    return cfg, fns.get("functions", [])


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    cfg, funcs = load(root)
    only = None
    if '--function' in sys.argv:
        only = sys.argv[sys.argv.index('--function') + 1]
    if only:
        funcs = [f for f in funcs if f['name'] == only]
        if not funcs:
            print("no such function:", only)
            sys.exit(2)
    ok_all = True
    for u in funcs:
        ok, msg = build_unit(root, cfg, u)
        status = "MATCH" if ok is True else ("DIFF " if ok is False else "ERROR")
        print("%-8s %-16s %s" % (status, u["name"], msg))
        ok_all = ok_all and (ok is True)
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
