#!/usr/bin/env python3
"""Count validated function starts in a GBA ROM.

Usage: census.py PROJECT [--json config/census.json]

Candidates come from Thumb/ARM `push {..., lr}` prologues and BL targets.
A candidate is counted only if it disassembles as ARMv4T and reaches a return
(`bx lr`, `pop {..., pc}`, `mov pc, lr`, or `ldm ... pc`) within a short window.
This is a census of function-like entry points, not proof that every byte is a
function; verified C and library starts are always included.

Requires capstone. Writes config/census.json; progress.py reads it if present.
"""
import sys, os, json, struct
try:
    from capstone import Cs, CS_ARCH_ARM, CS_MODE_ARM, CS_MODE_THUMB
except ImportError:
    Cs = None
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_rom


def thumb_valid(md, rom, base, addr, limit=2048):
    off = addr - base
    if off < 0 or off >= len(rom):
        return False
    prev = None
    for insn in md.disasm(rom[off:off + limit], addr):
        if insn.size == 4 and insn.mnemonic not in ('bl', 'blx'):
            return False
        if insn.mnemonic == 'bx' and insn.op_str == 'lr':
            return True
        if insn.mnemonic == 'pop' and 'pc' in insn.op_str:
            return True
        if insn.mnemonic == 'bx' and prev == 'pop':
            return True
        if insn.mnemonic == 'mov' and insn.op_str == 'pc, lr':
            return True
        prev = insn.mnemonic
    return False


def arm_valid(md, rom, base, addr, limit=2048):
    off = addr - base
    if off < 0 or off >= len(rom):
        return False
    for insn in md.disasm(rom[off:off + limit], addr):
        if insn.mnemonic == 'bx' and insn.op_str == 'lr':
            return True
        if insn.mnemonic == 'mov' and insn.op_str == 'pc, lr':
            return True
        if insn.mnemonic == 'pop' and 'pc' in insn.op_str:
            return True
        if insn.mnemonic == 'ldm' and 'pc' in insn.op_str:
            return True
    return False


def main():
    if Cs is None:
        print('census requires capstone: pip install capstone', file=sys.stderr)
        sys.exit(2)
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(root, 'config', 'compiler.json')))
    base = int(cfg.get('base', '0x08000000'), 0)
    rom = open(os.path.join(root, cfg.get('rom', 'baserom.gba')), 'rb').read()
    n = len(rom)
    out = os.path.join(root, 'config', 'census.json')
    if '--json' in sys.argv:
        out = os.path.join(root, sys.argv[sys.argv.index('--json') + 1])

    mt = Cs(CS_ARCH_ARM, CS_MODE_THUMB); mt.detail = True
    ma = Cs(CS_ARCH_ARM, CS_MODE_ARM); ma.detail = True

    thumb_pro = set()
    for off in range(0, n - 3, 2):
        h = rom[off] | (rom[off + 1] << 8)
        if (h & 0xFF00) == 0xB500:
            thumb_pro.add(base + off)
    arm_pro = set()
    for off in range(0, n - 7, 4):
        w = struct.unpack_from('<I', rom, off)[0]
        if (w & 0xFFFF4000) == 0xE92D4000:
            arm_pro.add(base + off)
    thumb_bl = set(t for t in split_rom.thumb_targets(rom, base)
                   if base <= t < base + n)
    arm_bl = set(t for t in split_rom.arm_targets(rom, base)
                 if base <= t < base + n)

    thumb = set(a for a in (thumb_pro | thumb_bl) if thumb_valid(mt, rom, base, a))
    arm = set(a for a in (arm_pro | arm_bl) if arm_valid(ma, rom, base, a))

    funcs = json.load(open(os.path.join(root, 'config', 'functions.json'))).get('functions', [])
    libs_path = os.path.join(root, 'config', 'library.json')
    libs = json.load(open(libs_path)).get('matches', []) if os.path.exists(libs_path) else []
    protected = [(int(x['addr'], 0), int(x['addr'], 0) + int(x['size'])) for x in funcs + libs]

    def inside(a):
        return any(s < a < e for s, e in protected)

    verified = set(int(x['addr'], 0) for x in funcs)
    all_starts = set(a for a in (thumb | arm | verified) if not inside(a))
    data = {
        'base': '0x%08X' % base,
        'total': len(all_starts),
        'thumb': len([a for a in all_starts if a in thumb]),
        'arm': len([a for a in all_starts if a in arm and a not in thumb]),
        'verified': len(verified),
        'library': len(libs),
        'candidates': {
            'thumb_prologues': len(thumb_pro),
            'thumb_bl_targets': len(thumb_bl),
            'arm_prologues': len(arm_pro),
            'arm_bl_targets': len(arm_bl),
        },
    }
    json.dump(data, open(out, 'w'), indent=2)
    print('census: %d validated function starts (%d thumb, %d arm), '
          '%d verified C' % (data['total'], data['thumb'], data['arm'],
                             data['verified']))
    print('wrote', out)


if __name__ == '__main__':
    main()
