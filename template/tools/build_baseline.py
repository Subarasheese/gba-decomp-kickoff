#!/usr/bin/env python3
"""Assemble the baseline ROM and require it to equal baserom.gba.

Usage: build_baseline.py PROJECT

The template's asm/rom.s is `.incbin "baserom.gba"`, so this always matches if
the toolchain works. It is the safety net: un-decompiled bytes come from here.
"""
import sys, os, json, subprocess, tempfile, shutil

def run(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(root, "config", "compiler.json")))
    rom = os.path.join(root, cfg.get("rom", "baserom.gba"))
    base = cfg.get("base", "0x08000000")
    if not os.path.exists(rom):
        print("missing ROM:", rom); sys.exit(1)
    asm = os.path.join(root, "asm", "rom.s")
    if not os.path.exists(asm):
        os.makedirs(os.path.dirname(asm), exist_ok=True)
        open(asm, 'w').write('.section .text\n.incbin "baserom.gba"\n')
    build = os.path.join(root, "build")
    os.makedirs(build, exist_ok=True)
    lds = os.path.join(build, "baseline.ld")
    open(lds, 'w').write("SECTIONS { . = %s; .text : { *(.text) } }\n" % base)
    def tp(p): return p if os.path.isabs(p) else os.path.join(root, p)
    o = os.path.join(build, "rom.o"); elf = os.path.join(build, "rom.elf")
    out = os.path.join(build, "rom.gba")
    r = run([tp(cfg["as"]), "-mthumb-interwork", "-o", o, asm], cwd=root)
    if r.returncode:
        print("assembler failed:\n" + r.stderr); sys.exit(1)
    r = run([tp(cfg["ld"]), "-T", lds, "-o", elf, o])
    if r.returncode:
        print("linker failed:\n" + r.stderr); sys.exit(1)
    r = run([tp(cfg["objcopy"]), "-O", "binary", "--only-section=.text", elf, out])
    if r.returncode:
        print("objcopy failed:\n" + r.stderr); sys.exit(1)
    a = open(rom, 'rb').read(); b = open(out, 'rb').read()
    if a == b:
        print("rom: %d bytes, byte-identical" % len(b)); sys.exit(0)
    print("rom: MISMATCH (built %d, base %d)" % (len(b), len(a)))
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            print("first diff at 0x%X: %02X != %02X" % (i, a[i], b[i])); break
    sys.exit(1)

if __name__ == '__main__':
    main()
