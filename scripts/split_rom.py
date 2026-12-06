#!/usr/bin/env python3
"""Survey a GBA ROM: header, candidate function starts, and sizes.

Usage: split_rom.py ROM [--json config/discovered.json] [--tsv build/functions.tsv]
                        [--hits identify.json]

Heuristics only:
  * Thumb BL / ARM BL targets inside ROM
  * Thumb `push {..., lr}` / ARM `push {..., lr}` prologues
  * library symbols matched by identify_compiler.py (--hits) get their names

A candidate is a start, never a guarantee. Use it to pick work; verify with
match_function.py before calling anything decompiled.
"""
import sys, os, json, struct

BASE = 0x08000000

def sx(v, bits):
    m = 1 << (bits - 1)
    return (v & (m - 1)) - (v & m)

def thumb_targets(d, base):
    out = []
    n = len(d) & ~1
    for off in range(0, n - 3, 2):
        h1 = d[off] | (d[off+1] << 8)
        if 0xF000 <= h1 <= 0xF7FF:
            h2 = d[off+2] | (d[off+3] << 8)
            if 0xF800 <= h2 <= 0xFFFF:  # Thumb-1 BL (ARMv4T)
                s = (h1 >> 10) & 1
                imm10 = h1 & 0x3FF
                imm11 = h2 & 0x7FF
                imm = (s << 22) | (imm10 << 12) | (imm11 << 1)
                out.append(base + off + 4 + sx(imm, 23))
    return out

def arm_targets(d, base):
    out = []
    for off in range(0, len(d) - 7, 4):
        w = struct.unpack_from('<I', d, off)[0]
        if (w >> 24) in (0xEB, 0xFA, 0xFB):
            imm = sx(w & 0xFFFFFF, 24) << 2
            out.append(base + off + 8 + imm)
    return out

def prologues(d, base):
    out = []
    for off in range(0, len(d) - 3, 2):
        h = d[off] | (d[off+1] << 8)
        if (h & 0xFF00) == 0xB500:
            out.append(base + off)
    for off in range(0, len(d) - 7, 4):
        w = struct.unpack_from('<I', d, off)[0]
        if (w & 0xFFFF4000) == 0xE92D4000:
            out.append(base + off)
    return out

def header(d):
    def s(a, n): return d[a:a+n].split(b'\0')[0].decode('latin1', 'replace')
    return {"title": s(0xA0, 12).strip(), "game_code": s(0xAC, 4),
            "maker_code": s(0xB0, 2), "version": d[0xBC], "size": len(d)}

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    rom = sys.argv[1]
    d = open(rom, 'rb').read()
    args = sys.argv[2:]
    jout = args[args.index('--json')+1] if '--json' in args else 'config/discovered.json'
    tout = args[args.index('--tsv')+1] if '--tsv' in args else 'build/functions.tsv'
    hits_file = args[args.index('--hits')+1] if '--hits' in args else None

    starts = set(prologues(d, BASE))
    starts.update(t for t in thumb_targets(d, BASE) if BASE <= t < BASE + len(d))
    starts.update(t for t in arm_targets(d, BASE) if BASE <= t < BASE + len(d))
    starts = sorted(starts)

    names = {}
    if hits_file and os.path.exists(hits_file):
        try:
            h = json.load(open(hits_file))
            for cid, hs in h.get('hits', {}).items():
                for x in hs:
                    names[int(x['addr'], 16)] = os.path.splitext(x['member'])[0].lstrip('_')
        except Exception:
            pass

    funcs = []
    for i, a in enumerate(starts):
        nxt = starts[i+1] if i+1 < len(starts) else BASE + len(d)
        size = min(nxt - a, 0x4000)
        if size <= 0:
            continue
        funcs.append({"addr": "0x%08X" % a, "size": size,
                      "name": names.get(a, "func_%08X" % a),
                      "source": names.get(a, "asm")})

    h = header(d)
    os.makedirs(os.path.dirname(jout) or '.', exist_ok=True)
    os.makedirs(os.path.dirname(tout) or '.', exist_ok=True)
    json.dump({"header": h, "base": "0x%08X" % BASE, "functions": funcs},
              open(jout, 'w'), indent=2)
    with open(tout, 'w') as f:
        f.write("# addr\tsize\tname\n")
        for fn in funcs:
            f.write("%s\t%d\t%s\n" % (fn["addr"], fn["size"], fn["name"]))
    print("%s: %s (%s), %d candidate functions" %
          (os.path.basename(rom), h['title'], h['game_code'], len(funcs)))
    print("wrote", jout, "and", tout)

if __name__ == '__main__':
    main()
