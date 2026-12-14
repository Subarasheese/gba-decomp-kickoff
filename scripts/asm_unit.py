#!/usr/bin/env python3
"""Emit a region of hand-written Thumb/ARM code as a file-scope asm() block.

usage: asm_unit.py NAME START END OUT.c [--entries ADDR,...] [--far-jumps]

Only for code that cannot be represented as C (hand-written assembly such as
the m4a driver's m4a_1.s or BIOS stubs).  Compiled C belongs in C, even when
the lifter fails on it.

Code is found by walking control flow from START and every --entries address
(each gets a global Thumb label).  Literal-pool words and gcc switch tables
become .4byte data; `adr rX, #k; bx rX` switches to ARM, whose code is walked
in ARM mode.  A bl to an address in the region is a call to that entry; with
--far-jumps a bl to an address that is not an entry is agbcc's long branch
(no fall-through).  A bl out of the region calls func_XXXXXXXX.  Bytes no
walk reaches are kept as .2byte.  The block reassembles to the ROM's bytes;
add an entry for it to config/functions.json (the callees printed at the end
are its "callees") and check it with `make check`.

Run it from the project folder (or set GBA_DECOMP_PROJECT).  Needs Capstone.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matcher.core import find_root  # noqa: E402

ROOT = find_root()
BASE = int(str(json.loads((ROOT / 'config/compiler.json').read_text()).get('base', '0x08000000')), 0)
CONDITIONAL = re.compile(r'b(eq|ne|cs|hs|cc|lo|mi|pl|vs|vc|hi|ls|ge|lt|gt|le)')


def disassemble(start, end, mode):
    """{address: (size, mnemonic, operands)} for [start, end); what Capstone
    cannot decode is a 2-byte (Thumb) or 4-byte (ARM) '<unknown>' item."""
    import capstone
    rom_path = ROOT / json.loads((ROOT / 'config/compiler.json').read_text()).get('rom', 'baserom.gba')
    image = rom_path.read_bytes()[start - BASE:end - BASE]
    md = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB if mode == 'thumb' else capstone.CS_MODE_ARM)
    step = 2 if mode == 'thumb' else 4
    insn, offset = {}, 0
    while offset < len(image):
        for item in md.disasm(image[offset:], start + offset):
            text = item.op_str
            if (item.mnemonic in ('b', 'bl') or CONDITIONAL.fullmatch(item.mnemonic)) and text.startswith('#'):
                text = text[1:]
            insn[item.address] = (item.size, item.mnemonic, text)
            offset = item.address + item.size - start
        if offset < len(image):
            insn[start + offset] = (step, '<unknown>', '')
            offset += step
    return insn


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('name')
    parser.add_argument('start', type=lambda v: int(v, 0))
    parser.add_argument('end', type=lambda v: int(v, 0))
    parser.add_argument('out')
    parser.add_argument('--entries', default='', help='comma-separated Thumb entry addresses in the region')
    parser.add_argument('--far-jumps', action='store_true',
                        help='treat bl to a non-entry address in the region as a long branch')
    parser.add_argument('--comment', default='', help='text for the header comment')
    args = parser.parse_args()
    start, end, name = args.start, args.end, args.name
    rom = (ROOT / json.loads((ROOT / 'config/compiler.json').read_text()).get('rom', 'baserom.gba')).read_bytes()
    h16 = lambda a: int.from_bytes(rom[a - BASE:a - BASE + 2], 'little')
    w32 = lambda a: int.from_bytes(rom[a - BASE:a - BASE + 4], 'little')
    entries = {start} | {int(e, 0) for e in args.entries.split(',') if e}
    thumb = disassemble(start, end, 'thumb')
    arm = {}
    mode_of = {}                  # halfword -> 'thumb' / 'arm' for code
    data = set()                  # halfwords of literals and tables
    targets = set(entries)
    callees = {}
    work = [(e, 'thumb') for e in sorted(entries)]
    while work:
        a, mode = work.pop()
        table = thumb if mode == 'thumb' else arm
        while start <= a < end and a not in mode_of and a in table and a not in data:
            size, op, text = table[a]
            for h in range(a, a + size, 2):
                mode_of[h] = mode
            nxt = a + size
            m = re.search(r'\[pc, #(-?0x[0-9a-f]+|-?\d+)\]', text)
            if op.startswith('ldr') and m:
                lit = (((a + 4) & ~3) if mode == 'thumb' else a + 8) + int(m.group(1), 0)
                data.update((lit, lit + 2))
            if mode == 'thumb' and op == 'adr' and nxt in table and table[nxt][1] == 'bx':
                k = int(text.split('#')[1].split()[0], 0)
                t = ((a + 4) & ~3) + k
                if t not in arm:
                    arm.update(disassemble(t, min(end, t + 0x400) & ~3, 'arm'))
                work.append((t, 'arm'))
                targets.add(t)
                for h in range(nxt, nxt + 2, 2):
                    mode_of[h] = 'thumb'
                break
            if op == 'bl':
                t = int(text.split()[0], 16)
                if start <= t < end:
                    targets.add(t)
                    if args.far_jumps and t not in entries:
                        work.append((t, mode))
                        break
                    entries.add(t)
                    work.append((t, mode))
                else:
                    callees[t] = 'func_%08X' % t
            elif op == 'b' or CONDITIONAL.fullmatch(op):
                t = int(text.split()[0], 16)
                targets.add(t)
                work.append((t, mode))
                if op == 'b':
                    break
            elif mode == 'thumb' and op == 'mov' and text.startswith('pc,'):
                cmp = next((int(table[x][2].split('#')[1], 0) for x in range(a - 2, a - 40, -2)
                            if x in table and table[x][1] == 'cmp' and '#' in table[x][2]), None)
                tbl = (nxt + 3) & ~3
                for k in range((cmp + 1) if cmp is not None else 0):
                    t = w32(tbl + 4 * k)
                    data.update((tbl + 4 * k, tbl + 4 * k + 2))
                    targets.add(t)
                    work.append((t, mode))
                break
            elif op in ('bx', 'blx') or (op == 'pop' and 'pc' in text) or \
                    (mode == 'arm' and op.startswith('ldm') and 'pc' in text):
                break
            a = nxt

    def label(t):
        return ('func_%08X' % t) if t in entries and t != start else ('L_%08X' % t)

    lines = []
    a, current = start, 'thumb'
    while a < end:
        here = mode_of.get(a) if a not in data else None
        if a in targets or (a in data and a % 4 == 0):
            if a in entries and a != start:
                lines += ['\t.thumb_func', '\t.global func_%08X' % a]
            if a != start:
                lines.append(label(a) + ':')
        if here:
            if here != current:
                lines.append('\t.%s' % ('arm' if here == 'arm' else 'thumb'))
                current = here
            table = thumb if here == 'thumb' else arm
            size, op, text = table[a]
            if op.startswith('<'):
                # Not decoded by the disassembler (e.g. ARM umull): keep the encoding.
                lines.append('\t.4byte 0x%08X' % w32(a) if size == 4 else '\t.2byte 0x%04X' % h16(a))
            elif op in ('bl', 'b') or CONDITIONAL.fullmatch(op) or (here == 'arm' and re.fullmatch(r'b\w*', op)
                                                                     and text.startswith('0x')):
                t = int(text.split()[0], 16)
                lines.append('\t%s %s' % (op, callees.get(t) or label(t)))
            elif op == 'adr' and here == 'thumb':
                k = int(text.split('#')[1].split()[0], 0)
                lines.append('\tadr %s, %s' % (text.split(',')[0], label(((a + 4) & ~3) + k)))
            else:
                base = ((a + 4) & ~3) if here == 'thumb' else a + 8
                out = re.sub(r'\[pc, #(-?0x[0-9a-f]+|-?\d+)\]',
                             lambda m: label(base + int(m.group(1), 0)), text)
                lines.append(('\t%s %s' % (op, out)).rstrip())
            a += size
        elif a in data and a % 4 == 0 and a + 2 in data:
            lines.append('\t.4byte 0x%08X' % w32(a))
            a += 4
        else:
            lines.append('\t.2byte 0x%04X' % h16(a))
            a += 2
    body = '\n'.join(lines)
    for ref in sorted(set(re.findall(r'\bL_([0-9A-F]{8})\b', body))):
        if 'L_%s:' % ref not in body:
            sys.exit('no label for 0x%s (literal or target not at an item boundary)' % ref)
    if current != 'thumb':
        lines.append('\t.thumb')
    asm = ['\t.text', '\t.align 2, 0', '\t.syntax unified', '\t.thumb', '\t.thumb_func', '\t.global ' + name,
           '\t.type %s, %%function' % name, name + ':'] + lines + ['\t.size %s, .-%s' % (name, name),
                                                                    '\t.syntax divided']
    comment = args.comment or 'hand-written assembly; cannot be represented as C.'
    c = ['/* %s: %s' % (name, comment), ' * Generated from the ROM by asm_unit.py. */', '', 'asm(']
    c += ['    "%s\\n"' % line.replace('\\', '\\\\').replace('"', '\\"')
          for line in '\n'.join(asm).split('\n')]
    c += [');', '']
    Path(args.out).write_text('\n'.join(c))
    unreached = sum(1 for line in lines if line.startswith('\t.2byte'))
    print(json.dumps({'thumb_callees': {v: '0x%08X' % k for k, v in sorted(callees.items())},
                      'unreached_halfwords': unreached, 'entries': ['0x%08X' % e for e in sorted(entries)]}))


if __name__ == '__main__':
    main()
