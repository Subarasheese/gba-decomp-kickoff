#!/usr/bin/env python3
"""Batch-lift simple Thumb units to C and keep only byte-identical matches.

Usage:
  batch_lift.py PROJECT [--max-size N] [--limit N] [--only 0xADDR,...]
                        [--full-flags] [--self-test] [--dry-run]

Reads config/units.json, lifts unverified `blob` units with lift_thumb.py,
compiles each candidate with the original compiler (config/compiler.json) at
its original address, and appends a unit to config/functions.json only when
the bytes match (ignoring trailing zero/nop padding).

Writes build/lift.log, build/lift_failures.tsv, build/lift_matches.json and
src/generated/func_<addr>.c for matches. Run `make units && make check` after.
Requires capstone; run with the toolchain venv (toolchain/venv/bin/python).
"""
import sys, os, json, struct, shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lift_thumb
import match_function as mf
import split_rom

if lift_thumb.Cs is None:
    print('batch_lift requires capstone: pip install capstone', file=sys.stderr)
    sys.exit(2)

FAST = [["-O2"], ["-mthumb-interwork", "-O2"]]
FULL = FAST + [
    ["-O1"], ["-mthumb-interwork", "-O1"],
    ["-Os"], ["-mthumb-interwork", "-Os"],
    ["-ffixed-r0", "-O2"], ["-ffixed-r0", "-mthumb-interwork", "-O2"],
]


def padding(tail):
    if len(tail) % 2:
        return False
    for i in range(0, len(tail), 2):
        if tail[i:i + 2] not in (b'\x00\x00', b'\xc0\x46', b'\x46\xc0'):
            return False
    return True


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(root, 'config', 'compiler.json')))
    base = int(cfg.get('base', '0x08000000'), 0)
    rom = open(os.path.join(root, cfg.get('rom', 'baserom.gba')), 'rb').read()
    units = json.load(open(os.path.join(root, 'config', 'units.json')))['units']
    funcs = json.load(open(os.path.join(root, 'config', 'functions.json')))
    have = set(int(f['addr'], 0) for f in funcs.get('functions', []))

    max_size = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv)
                         if a == '--max-size'), 128))
    limit = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv)
                      if a == '--limit'), 0))
    only = set()
    if '--only' in sys.argv:
        for x in sys.argv[sys.argv.index('--only') + 1].split(','):
            only.add(int(x, 0))
    flagsets = FULL if '--full-flags' in sys.argv else FAST
    dry = '--dry-run' in sys.argv
    self_test = '--self-test' in sys.argv

    libs_path = os.path.join(root, 'config', 'library.json')
    libs = json.load(open(libs_path)).get('matches', []) if os.path.exists(libs_path) else []
    protected = [(int(x['addr'], 0), int(x['addr'], 0) + int(x['size']))
                 for x in funcs.get('functions', []) + libs]

    def inside(a):
        return any(s < a < e for s, e in protected)

    if self_test:
        cands = [u for u in units if u['type'] == 'func' and u.get('source')]
        cands.sort(key=lambda u: int(u['addr'], 0))
    else:
        starts = {}
        for u in units:
            a = int(u['addr'], 0)
            if u['type'] == 'blob' and 2 <= u['size'] <= max_size \
                    and a not in have and not inside(a):
                starts[a] = u
        for a in split_rom.thumb_targets(rom, base):
            if base <= a < base + len(rom) and a not in have and not inside(a):
                starts.setdefault(a, {'addr': '0x%08X' % a, 'size': 0,
                                      'type': 'target',
                                      'name': 'func_%08X' % a})
        cands = list(starts.values())
        if only:
            cands = [u for u in cands if int(u['addr'], 0) in only]
        cands.sort(key=lambda u: (u['size'] or max_size + 1, int(u['addr'], 0)))
    if limit:
        cands = cands[:limit]

    build = os.path.join(root, 'build')
    os.makedirs(build, exist_ok=True)
    cand_dir = os.path.join(build, 'lift')
    os.makedirs(cand_dir, exist_ok=True)
    gen_dir = os.path.join(root, 'src', 'generated')
    os.makedirs(gen_dir, exist_ok=True)

    lifter = lift_thumb.Lifter(rom, base)
    matches = []
    stats = {'candidates': len(cands), 'unsupported': 0, 'diff': 0, 'match': 0}
    log = open(os.path.join(build, 'lift.log'), 'w')
    fail = open(os.path.join(build, 'lift_failures.tsv'), 'w')
    fail.write('# addr\tsize\twhy\n')

    for n, u in enumerate(cands, 1):
        addr = int(u['addr'], 0)
        size = u['size']
        variants = []
        reason = None
        for tl in (True, False):
            try:
                if self_test:
                    r = lifter.lift(addr, size, temp_loads=tl)
                else:
                    r = lifter.lift(addr, None, max_size=max_size, temp_loads=tl)
                variants.append((tl, r))
            except lift_thumb.Unsupported as e:
                reason = e
        if not variants:
            stats['unsupported'] += 1
            fail.write('%s\t%d\tunsupported: %s\n' % (u['addr'], size, reason))
            log.write('%s %-8s unsupported %s\n' % (u['addr'], size, reason))
            continue

        got = None
        last = ''
        for tl, lifted in variants:
            size = lifted['size']
            cpath = os.path.join(cand_dir, 'func_%08X_t%d.c' % (addr, 1 if tl else 0))
            open(cpath, 'w').write(lifted['c'])
            for flags in flagsets:
                unit = {'name': 'func_%08X' % addr, 'addr': u['addr'],
                        'size': size, 'source': cpath, 'flags': flags,
                        'symbols': lifted.get('symbols', {}),
                        'callees': lifted.get('callees', {})}
                ok, msg, built = mf.build_unit_bytes(root, cfg, unit)
                last = msg
                if ok:
                    got = (flags, size, cpath, lifted)
                    break
                if built and len(built) <= size:
                    ref = rom[addr - base:addr - base + size]
                    if built == ref[:len(built)] and padding(ref[len(built):]):
                        got = (flags, len(built), cpath, lifted)
                        break
            if got:
                break

        if got is None:
            stats['diff'] += 1
            fail.write('%s\t%d\tdiff: %s\n' % (u['addr'], variants[0][1]['size'], last))
            log.write('%s %-8s diff %s\n' % (u['addr'], variants[0][1]['size'], last))
            continue

        flags, actual, cpath, lifted = got
        size = actual
        final = os.path.join(gen_dir, 'func_%08X.c' % addr)
        if not dry:
            shutil.copyfile(cpath, final)
            entry = {'name': 'func_%08X' % addr, 'addr': u['addr'],
                     'size': actual, 'source': 'src/generated/func_%08X.c' % addr,
                     'flags': flags, 'symbols': lifted.get('symbols', {}),
                     'callees': lifted.get('callees', {})}
            matches.append(entry)
        stats['match'] += 1
        log.write('%s %-8s MATCH %s size=%d extent=%d\n' %
                  (u['addr'], size, ' '.join(flags), actual, size))
        if n % 25 == 0 or n == len(cands):
            print('  %d/%d: %d match, %d diff, %d unsupported' %
                  (n, len(cands), stats['match'], stats['diff'], stats['unsupported']),
                  flush=True)

    log.close()
    fail.close()
    if not dry and matches:
        known = set(int(f['addr'], 0) for f in funcs.get('functions', []))
        for m in matches:
            if int(m['addr'], 0) not in known:
                funcs.setdefault('functions', []).append(m)
        json.dump(funcs, open(os.path.join(root, 'config', 'functions.json'), 'w'),
                  indent=2)
        json.dump(matches, open(os.path.join(build, 'lift_matches.json'), 'w'), indent=2)
    print('lifted: %d candidates, %d match, %d diff, %d unsupported' %
          (stats['candidates'], stats['match'], stats['diff'], stats['unsupported']))
    if not dry and matches:
        print('next: make units && make check && make rom-c')


if __name__ == '__main__':
    main()
