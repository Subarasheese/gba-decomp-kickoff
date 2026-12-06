#!/usr/bin/env python3
"""Build the ROM from the complete unit map and overlay verified C units.

Usage: build_units.py PROJECT [--check-c]

1. Emits build/units.s with one `.incbin` slice per unit in config/units.json.
2. Assembles and links it at the ROM base, then requires byte-identity with
   baserom.gba (proves the unit map covers every byte, in order).
3. With --check-c, compiles every verified C unit with the original compiler,
   checks each compiled body against the ROM, overlays it into the image, and
   requires the final image to still be byte-identical.

Writes build/rom-units.gba and, with --check-c, build/rom-c.gba.
"""
import sys, os, json, subprocess


def run(cmd, cwd=None):
    return subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    check_c = '--check-c' in sys.argv
    cfg = json.load(open(os.path.join(root, 'config', 'compiler.json')))
    units = json.load(open(os.path.join(root, 'config', 'units.json')))['units']
    rom_path = os.path.join(root, cfg.get('rom', 'baserom.gba'))
    base = int(cfg.get('base', '0x08000000'), 0)
    rom = open(rom_path, 'rb').read()
    build = os.path.join(root, 'build')
    os.makedirs(build, exist_ok=True)

    total = sum(u['size'] for u in units)
    if total != len(rom):
        print('unit map covers %d of %d bytes' % (total, len(rom)))
        sys.exit(1)

    units_s = os.path.join(build, 'units.s')
    with open(units_s, 'w') as f:
        f.write('.section .text\n')
        for u in units:
            f.write('.incbin "baserom.gba", %d, %d\n' % (u['start'], u['size']))
    lds = os.path.join(build, 'units.ld')
    open(lds, 'w').write('SECTIONS { . = %s; .text : { *(.text) } }\n' % cfg.get('base', '0x08000000'))

    def tp(p):
        return p if os.path.isabs(p) else os.path.join(root, p)

    o = os.path.join(build, 'units.o')
    elf = os.path.join(build, 'units.elf')
    out = os.path.join(build, 'rom-units.gba')
    r = run([tp(cfg['as']), '-mthumb-interwork', '-o', o, units_s], cwd=root)
    if r.returncode:
        print('assembler failed:\n' + r.stderr)
        sys.exit(1)
    r = run([tp(cfg['ld']), '-T', lds, '-o', elf, o])
    if r.returncode:
        print('linker failed:\n' + r.stderr)
        sys.exit(1)
    r = run([tp(cfg['objcopy']), '-O', 'binary', '--only-section=.text', elf, out])
    if r.returncode:
        print('objcopy failed:\n' + r.stderr)
        sys.exit(1)
    image = open(out, 'rb').read()
    if image != rom:
        print('units build MISMATCH (%d vs %d bytes)' % (len(image), len(rom)))
        sys.exit(1)
    print('units build: %d units, %d bytes, byte-identical' % (len(units), len(image)))

    if not check_c:
        return

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import match_function as mf
    funcs = [u for u in units if u['type'] == 'func' and u.get('source')]
    image = bytearray(image)
    nbytes = 0
    for u in funcs:
        ok, msg, built = mf.build_unit_bytes(root, cfg, u)
        if not ok:
            print('C unit FAILED:', u['name'], msg)
            sys.exit(1)
        off = u['start']
        image[off:off + u['size']] = built
        nbytes += u['size']
    cpath = os.path.join(build, 'rom-c.gba')
    open(cpath, 'wb').write(image)
    if bytes(image) != rom:
        print('C build MISMATCH')
        sys.exit(1)
    print('C build: %d C units, %d bytes, byte-identical' % (len(funcs), nbytes))


if __name__ == '__main__':
    main()
