#!/usr/bin/env python3
"""Map compiler library members into a ROM, relocation-aware.

Usage: map_libraries.py TOOLCHAIN ROM [--json out.json]

For every libc.a/libgcc.a member this extracts .text, reads its relocations with
objdump, and searches the ROM while ignoring relocated words (a linked BL or
absolute address differs from the zero placeholder in the archive). It reports
the matched address, member, archive and matched length.

Only stdlib is used.
"""
import sys, os, json, re, subprocess, tempfile, shutil

def tool(tc, name):
    p = os.path.abspath(os.path.join(tc, 'binutils', 'usr', 'bin'))
    q = os.path.join(p, 'arm-none-eabi-' + name)
    if os.path.exists(q):
        return q
    w = shutil.which('arm-none-eabi-' + name)
    return os.path.abspath(w) if w else w

def archives(tc):
    out = {}
    if not os.path.isdir(tc):
        return out
    for name in sorted(os.listdir(tc)):
        root = os.path.join(tc, name)
        if not os.path.isdir(root):
            continue
        found = []
        for dp, _, fs in os.walk(root):
            for f in fs:
                if f in ('libc.a', 'libgcc.a'):
                    found.append(os.path.abspath(os.path.join(dp, f)))
        if found:
            out[name] = found
    return out

def reloc_width(t):
    if 'ABS16' in t or 'THM_PC8' in t or 'THM_PC11' in t or 'THM_PC12' in t:
        return 2
    return 4

def member_info(ar, objcopy, objdump, archive, member, tmp):
    subprocess.run([ar, 'x', archive, member], cwd=tmp, capture_output=True)
    obj = os.path.join(tmp, member)
    if not os.path.exists(obj):
        return None
    binout = obj + '.bin'
    r = subprocess.run([objcopy, '-O', 'binary', '--only-section=.text', obj, binout],
                       capture_output=True)
    if r.returncode or not os.path.exists(binout):
        return None
    data = open(binout, 'rb').read()
    if len(data) < 8:
        return None
    relocs = []
    r = subprocess.run([objdump, '-r', '-j', '.text', obj], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        m = re.match(r'^\s*([0-9a-fA-F]{8})\s+(\S+)', line)
        if m:
            relocs.append((int(m.group(1), 16), reloc_width(m.group(2))))
    return data, relocs

def anchor_for(data, mask, length=12):
    best = (0, 0)
    i = 0
    while i < len(data):
        if mask[i]:
            i += 1
            continue
        j = i
        while j < len(data) and not mask[j]:
            j += 1
        if j - i > best[0]:
            best = (j - i, i)
        i = j
    n, off = best
    if n < 6:
        return None
    n = min(n, length)
    return data[off:off+n], off

def find_body(rom, data, relocs):
    mask = [False] * len(data)
    for off, w in relocs:
        for i in range(off, min(off + w, len(data))):
            mask[i] = True
    for trim in range(0, min(4, len(data) - 8) + 1):
        body = data[:len(data) - trim] if trim else data
        m = mask[:len(body)]
        a = anchor_for(body, m)
        if not a:
            continue
        anchor, aoff = a
        pos = rom.find(anchor)
        while pos >= 0:
            start = pos - aoff
            if 0 <= start <= len(rom) - len(body):
                ok = True
                for i in range(len(body)):
                    if not m[i] and rom[start + i] != body[i]:
                        ok = False
                        break
                if ok:
                    score = len(body) - sum(m)
                    return start, len(body), score, trim
            pos = rom.find(anchor, pos + 1)
    return None

def main():
    if len(sys.argv) < 3:
        print(__doc__); sys.exit(2)
    tc, rom = sys.argv[1], sys.argv[2]
    out = sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else None
    romdata = open(rom, 'rb').read()
    base = 0x08000000
    ar = tool(tc, 'ar'); objcopy = tool(tc, 'objcopy'); objdump = tool(tc, 'objdump')
    hits = []
    for cid, archs in archives(tc).items():
        for archive in archs:
            try:
                members = subprocess.run([ar, 't', archive], capture_output=True, text=True, check=True).stdout.split()
            except Exception:
                continue
            for member in members:
                tmp = tempfile.mkdtemp()
                try:
                    info = member_info(ar, objcopy, objdump, archive, member, tmp)
                    if not info:
                        continue
                    data, relocs = info
                    r = find_body(romdata, data, relocs)
                    if r:
                        start, size, score, trim = r
                        hits.append({
                            "compiler": cid, "archive": os.path.basename(archive),
                            "member": member, "addr": "0x%08X" % (base + start),
                            "size": size, "trim": trim, "score": score,
                        })
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
    # one hit per ROM address, keep the best score
    best = {}
    for h in hits:
        a = h["addr"]
        if a not in best or h["score"] > best[a]["score"]:
            best[a] = h
    res = sorted(best.values(), key=lambda h: int(h["addr"], 16))
    print("library matches: %d" % len(res))
    for h in res:
        print("  %s %-12s %-24s size=%4d score=%d" %
              (h["addr"], h["archive"], h["member"], h["size"], h["score"]))
    if out:
        json.dump({"base": "0x%08X" % base, "matches": res}, open(out, 'w'), indent=2)
        print("wrote", out)

if __name__ == '__main__':
    main()
