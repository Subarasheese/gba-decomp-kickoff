#!/usr/bin/env python3
"""Build a complete unit map for a ROM.

Usage: split_units.py PROJECT

Merges three sources into one ordered, non-overlapping map that covers every
byte of the ROM:

  * verified C units       config/functions.json   (verified: true)
  * identified library     config/library.json     (relocation-matched)
  * heuristic starts       config/discovered.json  (blob candidates)

Only verified C units and library matches have proven boundaries. Every other
range is a heuristic code blob or a data gap, and is explicitly labelled so.
Writes config/units.json and build/units.tsv.
"""
import sys, os, json, struct

def prologue(rom, off):
    if off + 4 > len(rom):
        return False
    h = rom[off] | (rom[off+1] << 8)
    if (h & 0xFF00) == 0xB500:
        return True
    w = struct.unpack_from('<I', rom, off)[0]
    return (w & 0xFFFF4000) == 0xE92D4000

def main():
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(root, 'config', 'compiler.json')))
    base = int(cfg.get('base', '0x08000000'), 0)
    rom = open(os.path.join(root, cfg.get('rom', 'baserom.gba')), 'rb').read()
    n = len(rom)

    funcs = json.load(open(os.path.join(root, 'config', 'functions.json'))).get('functions', [])
    disc = json.load(open(os.path.join(root, 'config', 'discovered.json'))).get('functions', [])
    libs_path = os.path.join(root, 'config', 'library.json')
    libs = json.load(open(libs_path)).get('matches', []) if os.path.exists(libs_path) else []

    protected = []
    for f in funcs:
        a = int(f['addr'], 0); s = int(f['size'])
        protected.append({'start': a - base, 'end': a - base + s, 'type': 'func',
                          'name': f['name'], 'source': f['source'], 'verified': True,
                          'flags': f.get('flags', ['-O2']),
                          'symbols': f.get('symbols', {}), 'callees': f.get('callees', {})})
    for l in libs:
        a = int(l['addr'], 0); s = int(l['size'])
        protected.append({'start': a - base, 'end': a - base + s, 'type': 'lib',
                          'name': os.path.splitext(l['member'])[0].lstrip('_'),
                          'source': None, 'verified': True, 'member': l['member'],
                          'archive': l['archive'], 'score': l.get('score'),
                          'trim': l.get('trim')})
    protected.sort(key=lambda x: (x['start'], -x['end']))

    # resolve overlaps: C units win, then longer ranges
    keep = []
    for p in protected:
        if keep and p['start'] < keep[-1]['end']:
            if p['type'] == 'func' and keep[-1]['type'] != 'func':
                keep[-1] = p
            elif p['type'] == 'func' and keep[-1]['type'] == 'func':
                pass
            elif p['end'] - p['start'] > keep[-1]['end'] - keep[-1]['start']:
                keep[-1] = p
        else:
            keep.append(p)
    protected = keep

    inside = lambda off: any(p['start'] <= off < p['end'] for p in protected)
    hs = set()
    for f in disc:
        off = int(f['addr'], 0) - base
        if 0 <= off < n:
            hs.add(off)
    known = set()
    for f in funcs:
        for a in f.get('callees', {}).values():
            off = int(a['addr'] if isinstance(a, dict) else a, 0) - base
            if 0 <= off < n:
                hs.add(off)
                known.add(off)
    starts = sorted(hs | {p['start'] for p in protected})
    starts = [s for s in starts if not inside(s) or any(s == p['start'] for p in protected)]

    units = []
    i = 0
    off = 0
    while off < n:
        # next protected or heuristic boundary
        p = next((x for x in protected if x['start'] == off), None)
        if p:
            units.append(p)
            off = p['end']
            continue
        nxt_prot = next((x['start'] for x in protected if x['start'] > off), n)
        nxt_heur = next((s for s in starts if s > off), n)
        end = min(nxt_prot, nxt_heur, n)
        if end <= off:
            end = min(off + 1, n)
        is_func = off in known or prologue(rom, off)
        units.append({'start': off, 'end': end, 'type': 'blob' if is_func else 'data',
                      'name': ('func_%08X' if is_func else 'data_%08X') % (base + off),
                      'source': None, 'verified': False})
        off = end

    out = []
    for u in units:
        a = base + u['start']
        out.append({
            'addr': '0x%08X' % a, 'start': u['start'], 'size': u['end'] - u['start'],
            'end': u['end'], 'type': u['type'], 'name': u['name'],
            'source': u.get('source'), 'verified': u.get('verified', False),
            **({'flags': u['flags'], 'symbols': u['symbols'], 'callees': u['callees']}
               if u['type'] == 'func' else {}),
            **({'member': u.get('member'), 'archive': u.get('archive'),
                'score': u.get('score'), 'trim': u.get('trim')}
               if u['type'] == 'lib' else {}),
        })

    total = sum(u['size'] for u in out)
    assert total == n, (total, n)
    json.dump({'base': cfg.get('base', '0x08000000'), 'rom_size': n, 'units': out},
              open(os.path.join(root, 'config', 'units.json'), 'w'), indent=2)
    os.makedirs(os.path.join(root, 'build'), exist_ok=True)
    with open(os.path.join(root, 'build', 'units.tsv'), 'w') as f:
        f.write('# addr\tstart\tsize\ttype\tverified\tname\n')
        for u in out:
            f.write('%s\t%d\t%d\t%s\t%d\t%s\n' % (u['addr'], u['start'], u['size'],
                    u['type'], 1 if u['verified'] else 0, u['name']))
    from collections import Counter
    c = Counter(u['type'] for u in out)
    v = sum(u['size'] for u in out if u['verified'])
    print('units: %d, bytes: %d (verified %d)' % (len(out), n, v))
    print('types:', dict(c))
    print('wrote config/units.json and build/units.tsv')

if __name__ == '__main__':
    main()
