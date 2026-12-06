#!/usr/bin/env python3
"""Identify the GBA compiler that built a ROM.

Extracts every compiler archive's members, turns each .text into raw bytes, and
finds long exact runs inside the ROM. Compiled C (memcpy/memset) is
compiler-specific; libgcc assembly is shared across the GCC 2.x family. The
compiler with the most matched bytes wins.

Usage: identify_compiler.py TOOLCHAIN ROM [--json out.json]
"""
import os, sys, json, struct, subprocess, tempfile, shutil

def header(rom):
    d = open(rom, 'rb').read(0x100)
    def s(a, n): return d[a:a+n].split(b'\0')[0].decode('latin1', 'replace')
    return {
        "title": s(0xA0, 12), "game_code": s(0xAC, 4), "maker_code": s(0xB0, 2),
        "version": d[0xBC], "size": os.path.getsize(rom),
        "entry": struct.unpack('<I', d[0:4])[0],
    }

def find_archives(tc):
    """Return {compiler_id: [archive paths]} for every installed compiler."""
    out = {}
    if not os.path.isdir(tc):
        return out
    for name in sorted(os.listdir(tc)):
        root = os.path.join(tc, name)
        if not os.path.isdir(root):
            continue
        archs = []
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f in ('libc.a', 'libgcc.a'):
                    archs.append(os.path.join(dp, f))
        if archs:
            out[name] = [os.path.abspath(a) for a in archs]
    return out

def tool(tc, name):
    p = os.path.abspath(os.path.join(tc, 'binutils', 'usr', 'bin'))
    q = os.path.join(p, 'arm-none-eabi-' + name)
    if os.path.exists(q):
        return q
    w = shutil.which('arm-none-eabi-' + name)
    return os.path.abspath(w) if w else w

def members(ar, objcopy, archive, tmp):
    try:
        names = subprocess.run([ar, 't', archive], capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        return []
    res = []
    for m in names:
        try:
            subprocess.run([ar, 'x', archive, m], cwd=tmp, capture_output=True, check=True)
        except Exception:
            continue
        obj = os.path.join(tmp, m)
        if not os.path.exists(obj):
            continue
        binout = obj + '.text'
        r = subprocess.run([objcopy, '-O', 'binary', '--only-section=.text', obj, binout],
                           capture_output=True)
        if r.returncode == 0 and os.path.exists(binout):
            data = open(binout, 'rb').read()
            if len(data) >= 16:
                res.append((m, data))
        for f in (obj, binout):
            try: os.unlink(f)
            except OSError: pass
    return res

def score(compilers, romdata, ar, objcopy):
    results = {}
    for cid, archs in compilers.items():
        total, hits = 0, []
        for archive in archs:
            tmp = tempfile.mkdtemp()
            try:
                for member, data in members(ar, objcopy, archive, tmp):
                    # Archive .text can carry 0-3 bytes of alignment padding that
                    # the ROM linker replaced; try the body with padding trimmed.
                    for trim in range(0, min(4, len(data) - 8) + 1):
                        body = data[:len(data) - trim] if trim else data
                        pos = romdata.find(body)
                        if pos >= 0:
                            total += len(body)
                            hits.append({"member": member, "archive": os.path.basename(archive),
                                         "size": len(body), "addr": "0x%08X" % (0x08000000 + pos)})
                            break
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        results[cid] = {"score": total, "hits": hits}
    return results

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    tc, rom = sys.argv[1], sys.argv[2]
    romdata = open(rom, 'rb').read()
    h = header(rom)
    compilers = find_archives(tc)
    ar = tool(tc, 'ar')
    objcopy = tool(tc, 'objcopy')
    if not compilers:
        print("no compiler archives found under", tc); sys.exit(1)
    res = score(compilers, romdata, ar, objcopy)
    print("ROM:", h["title"].strip(), h["game_code"], "size=%d" % h["size"])
    ranking = sorted(res.items(), key=lambda kv: kv[1]["score"], reverse=True)
    for cid, r in ranking:
        print("\n%-12s score=%d bytes  (%d matches)" % (cid, r["score"], len(r["hits"])))
        for hit in r["hits"][:12]:
            print("   %-10s %-10s %5d B  %s" % (hit["member"], hit["archive"], hit["size"], hit["addr"]))
    if ranking and ranking[0][1]["score"] > 0:
        winner = ranking[0][0]
        print("\nCOMPILER:", winner)
        # For a 32-bit Linux gcc2.96 the original Camelot release may be Windows;
        # note it so the caller can decide about wibo.
        if winner.startswith("gcc2.96"):
            print("NOTE: decomp.me's gcc2.96 artifact is 32-bit Linux; the original")
            print("      Camelot release is Windows-only -> use wibo.")
    out = {"header": h, "compilers": {k: v["score"] for k, v in res.items()},
           "ranking": [k for k, _ in ranking], "winner": ranking[0][0] if ranking else None,
           "hits": {k: v["hits"] for k, v in res.items()}}
    if '--json' in sys.argv:
        p = sys.argv[sys.argv.index('--json') + 1]
        open(p, 'w').write(json.dumps(out, indent=2) + '\n')
        print("wrote", p)

if __name__ == '__main__':
    main()
