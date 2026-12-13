#!/usr/bin/env python3
"""Lift a simple Thumb function to a C candidate.

Usage: lift_thumb.py PROJECT ADDRESS [SIZE]

Supports straight-line Thumb code (no branches or calls) built from argument
registers r0-r3, constants, integer arithmetic, and simple memory accesses. The
generated C is only a candidate: scripts/batch_lift.py compiles it with the
original compiler and keeps it only if the bytes match.

Requires capstone (`pip install capstone`); the batch tool degrades gracefully
when it is missing.
"""
import sys, struct
try:
    from capstone import Cs, CS_ARCH_ARM, CS_MODE_THUMB
except ImportError:
    Cs = None


class Unsupported(Exception):
    pass


def is_armv4t_thumb(insn):
    # ARM7TDMI Thumb formats (ARM DDI 0029G, figure 1-6).
    # Capstone's Thumb mode also decodes instructions from later cores.
    if insn.size == 4:
        high, low = struct.unpack('<HH', insn.bytes)
        return insn.mnemonic == 'bl' and high & 0xF800 == 0xF000 and low & 0xF800 == 0xF800
    if insn.size != 2:
        return False
    word = int.from_bytes(insn.bytes, 'little')
    if word & 0xFF00 == 0x4700:
        return word & 0xFF87 == 0x4700
    if word & 0xF000 == 0xB000:
        return word & 0xFF00 == 0xB000 or word & 0xF600 == 0xB400
    return word < 0xE800 and word & 0xFF00 != 0xDE00


LOADS = {
    'ldr': ('unsigned int', False),
    'ldrh': ('unsigned short', False),
    'ldrb': ('unsigned char', False),
    'ldrsb': ('signed char', True),
    'ldrsh': ('short', True),
}
STORES = {
    'str': 'unsigned int',
    'strh': 'unsigned short',
    'strb': 'unsigned char',
}
ARITH = ('adds', 'subs', 'add', 'sub', 'ands', 'orrs', 'eors', 'bics',
         'lsls', 'lsrs', 'asrs', 'lsl', 'lsr', 'asr')


class Lifter:
    def __init__(self, rom, base):
        if Cs is None:
            raise Unsupported('capstone is not installed')
        self.rom = rom
        self.base = base
        self.md = Cs(CS_ARCH_ARM, CS_MODE_THUMB)
        self.md.detail = True

    def _val(self, regs, name):
        if name in regs and regs[name] is not None:
            return regs[name]
        raise Unsupported('read of unset ' + name)

    def _lit_addr(self, insn, disp):
        return ((insn.address + 4) & ~3) + disp

    def _lit(self, insn, disp, size):
        addr = self._lit_addr(insn, disp)
        off = addr - self.base
        if off < 0 or off + size > len(self.rom):
            raise Unsupported('literal outside ROM')
        if size == 4:
            return struct.unpack_from('<I', self.rom, off)[0]
        if size == 2:
            return struct.unpack_from('<H', self.rom, off)[0]
        return self.rom[off]

    def _const(self, s):
        try:
            return int(s, 0)
        except (TypeError, ValueError):
            return None

    def lift(self, addr, size=None, max_size=128, temp_loads=True):
        off = addr - self.base
        limit = size if size is not None else max_size
        code = self.rom[off:off + limit]
        regs = {'r0': 'a', 'r1': 'b', 'r2': 'c', 'r3': 'd'}
        decls = []
        stmts = []
        symbols = {}
        callees = {}
        prev = None
        count = 0
        body = 0
        terminated = False
        extent = 0

        def temp(expr, signed=False):
            if not temp_loads:
                return expr
            name = 't%d' % len(decls)
            decls.append('%s %s;' % ('int' if signed else 'unsigned int', name))
            stmts.append('%s = %s;' % (name, expr))
            return name

        typesize = {'unsigned int': 4, 'unsigned short': 2,
                    'unsigned char': 1, 'signed char': 1, 'short': 2}

        def lvalue_at(base, disp, ctype, index=None, scale=1):
            cv = self._const(base)
            size = typesize[ctype]
            if index is not None and scale and scale != 1:
                index = '(%s * %d)' % (index, scale)
            if cv is not None and (0x02000000 <= cv <= 0x0DFFFFFF):
                name = 'g%d_%08X' % (size * 8, cv)
                symbols[name] = {'addr': '0x%08X' % cv, 'type': ctype}
                if index is None and disp % size == 0:
                    return '%s[%d]' % (name, disp // size)
                base = name
            ptr = base
            if index is not None:
                ptr = '(%s + %s)' % (ptr, index)
            if disp:
                ptr = '(%s + %d)' % (ptr, disp)
            return '*(%s *)%s' % (ctype, ptr)

        def lvalue(mem, ctype):
            basename = self.md.reg_name(mem.base) if mem.base else ''
            if basename in ('pc', 'sp'):
                raise Unsupported(basename)
            base = self._val(regs, basename)
            index = None
            if mem.index:
                index = self._val(regs, self.md.reg_name(mem.index))
            return lvalue_at(base, mem.disp, ctype, index, mem.scale or 1)

        for insn in self.md.disasm(code, addr):
            if not is_armv4t_thumb(insn):
                raise Unsupported(f'invalid ARMv4T Thumb encoding at 0x{insn.address:08X}')
            count += 1
            extent = insn.address + insn.size - addr
            m = insn.mnemonic
            ops = insn.operands
            rn = insn.reg_name

            if m == 'bx':
                if ops and rn(ops[0].reg) == 'lr':
                    terminated = True
                    break
                if ops and rn(ops[0].reg) == 'r1' and prev == 'pop':
                    terminated = True
                    break
                raise Unsupported('bx ' + (rn(ops[0].reg) if ops else '?'))
            if m == 'pop':
                if any(o.type == 1 and rn(o.reg) == 'pc' for o in ops):
                    terminated = True
                    break
                prev = 'pop'
                continue
            if m == 'push':
                prev = 'push'
                continue
            if m in ('nop',) or (m in ('movs', 'mov') and len(ops) == 2 and
                                 ops[0].type == 1 and ops[1].type == 1 and
                                 rn(ops[0].reg) == rn(ops[1].reg)):
                prev = m
                continue

            # PC-relative literal loads: keep the loaded word as a constant.
            if m in LOADS and len(ops) == 2 and ops[1].type == 3 \
                    and rn(ops[1].mem.base) == 'pc':
                ctype, signed = LOADS[m]
                size_b = {'unsigned int': 4, 'unsigned short': 2,
                          'unsigned char': 1, 'signed char': 1,
                          'short': 2}[ctype]
                value = self._lit(insn, ops[1].mem.disp, size_b)
                if signed and size_b == 1 and value >= 0x80:
                    value -= 0x100
                elif signed and size_b == 2 and value >= 0x8000:
                    value -= 0x10000
                regs[rn(ops[0].reg)] = str(value)
                prev = m
                continue

            # Register-based loads: materialize into a temp so later stores
            # cannot change the value being returned.
            if m in LOADS and len(ops) == 2 and ops[1].type == 3:
                ctype, signed = LOADS[m]
                expr = lvalue(ops[1].mem, ctype)
                regs[rn(ops[0].reg)] = temp(expr, signed)
                body += 1
                prev = m
                continue

            if m in STORES and len(ops) == 2 and ops[1].type == 3:
                stmts.append('%s = %s;' %
                             (lvalue(ops[1].mem, STORES[m]),
                              self._val(regs, rn(ops[0].reg))))
                body += 1
                prev = m
                continue

            if m in ('movs', 'mov'):
                d = rn(ops[0].reg)
                if ops[1].type == 2:
                    regs[d] = str(ops[1].imm)
                elif ops[1].type == 1:
                    regs[d] = self._val(regs, rn(ops[1].reg))
                else:
                    raise Unsupported(m)
                body += 1
                prev = m
                continue

            if m == 'muls':
                d = rn(ops[0].reg)
                left = self._val(regs, rn(ops[2].reg))
                right = self._val(regs, rn(ops[1].reg))
                regs[d] = '(%s * %s)' % (left, right)
                body += 1
                prev = m
                continue

            if m in ARITH:
                d = rn(ops[0].reg)
                if len(ops) == 3:
                    if ops[1].type == 1 and rn(ops[1].reg) == 'pc':
                        s = str(((insn.address + 4) & ~3) + ops[2].imm)
                    elif ops[1].type == 1:
                        s = self._val(regs, rn(ops[1].reg))
                    else:
                        s = str(ops[1].imm)
                    t = (self._val(regs, rn(ops[2].reg)) if ops[2].type == 1
                         else str(ops[2].imm))
                elif len(ops) == 2:
                    s = self._val(regs, d)
                    t = (self._val(regs, rn(ops[1].reg)) if ops[1].type == 1
                         else str(ops[1].imm))
                else:
                    raise Unsupported(m)

                cs, ct = self._const(s), self._const(t)
                if cs is not None and ct is not None:
                    if m in ('adds', 'add'):
                        regs[d] = str(cs + ct); body += 1; prev = m; continue
                    if m in ('subs', 'sub'):
                        regs[d] = str(cs - ct); body += 1; prev = m; continue
                    if m == 'ands':
                        regs[d] = str(cs & ct); body += 1; prev = m; continue
                    if m == 'orrs':
                        regs[d] = str(cs | ct); body += 1; prev = m; continue
                    if m == 'eors':
                        regs[d] = str(cs ^ ct); body += 1; prev = m; continue
                if m in ('adds', 'add'):
                    regs[d] = s if ct == 0 else '(%s + %s)' % (s, t)
                elif m in ('subs', 'sub'):
                    regs[d] = s if ct == 0 else '(%s - %s)' % (s, t)
                elif m == 'ands':
                    regs[d] = '(%s & %s)' % (s, t)
                elif m == 'orrs':
                    regs[d] = '(%s | %s)' % (s, t)
                elif m == 'eors':
                    regs[d] = '(%s ^ %s)' % (s, t)
                elif m == 'bics':
                    regs[d] = '(%s & ~%s)' % (s, t)
                elif m in ('lsls', 'lsl'):
                    regs[d] = '(%s << %s)' % (s, t)
                elif m in ('lsrs', 'lsr'):
                    regs[d] = '(int)((unsigned int)(%s) >> %s)' % (s, t)
                elif m in ('asrs', 'asr'):
                    regs[d] = '(%s >> %s)' % (s, t)
                body += 1
                prev = m
                continue

            if m in ('mvns', 'mvn'):
                regs[rn(ops[0].reg)] = '(~%s)' % self._val(regs, rn(ops[1].reg))
                body += 1
                prev = m
                continue
            if m in ('negs', 'neg'):
                regs[rn(ops[0].reg)] = '(-%s)' % self._val(regs, rn(ops[1].reg))
                body += 1
                prev = m
                continue
            if m in ('ldm', 'ldmia', 'ldmfd', 'stm', 'stmia', 'stmfd'):
                if not ops:
                    raise Unsupported(m)
                base_reg = rn(ops[0].reg)
                if base_reg == 'sp':
                    raise Unsupported('sp')
                base = self._val(regs, base_reg)
                listed = [rn(o.reg) for o in ops[1:]]
                if 'pc' in listed or 'sp' in listed:
                    raise Unsupported(m + ' pc/sp')
                if base_reg in listed:
                    raise Unsupported(m + ' base in list')
                writeback = '!' in insn.op_str
                if m.startswith('ldm'):
                    for i, r in enumerate(listed):
                        regs[r] = temp(lvalue_at(base, i * 4, 'unsigned int'))
                else:
                    for i, r in enumerate(listed):
                        stmts.append('%s = %s;' %
                                     (lvalue_at(base, i * 4, 'unsigned int'),
                                      self._val(regs, r)))
                if writeback:
                    regs[base_reg] = temp('(%s + %d)' % (base, 4 * len(listed)))
                body += 1
                prev = m
                continue
            if m == 'bl':
                if not ops or ops[0].type != 2:
                    raise Unsupported('bl register')
                target = ops[0].imm
                if not (self.base <= target < self.base + len(self.rom)):
                    raise Unsupported('bl outside ROM')
                name = 'func_%08X' % target
                callees[name] = '0x%08X' % target
                args = ', '.join(self._val(regs, r) for r in
                                 ('r0', 'r1', 'r2', 'r3'))
                call = '%s(%s)' % (name, args)
                regs['r0'] = temp(call) if temp_loads else call
                body += 1
                prev = m
                continue
            if m == 'adr':
                d = rn(ops[0].reg)
                if ops[1].type == 2:
                    regs[d] = str(ops[1].imm)
                else:
                    regs[d] = str(((insn.address + 4) & ~3) + ops[1].imm)
                body += 1
                prev = m
                continue

            raise Unsupported(m)

        if count == 0:
            raise Unsupported('no instructions')
        if not terminated:
            raise Unsupported('no terminator within unit')
        if body == 0:
            raise Unsupported('prologue/epilogue only')
        if 'r0' not in regs or regs['r0'] is None:
            raise Unsupported('r0 unset at return')
        lines = []
        for name, info in symbols.items():
            lines.append('extern %s %s[];' % (info.get('type', 'unsigned char'), name))
        for name in callees:
            lines.append('extern int %s();' % name)
        lines.append('int func(int a, int b, int c, int d)')
        lines.append('{')
        for d in decls:
            lines.append('    ' + d)
        for s in stmts:
            lines.append('    ' + s)
        lines.append('    return %s;' % regs['r0'])
        lines.append('}')
        return {'c': '\n'.join(lines) + '\n', 'size': extent,
                'symbols': symbols, 'callees': callees}


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    import json, os
    root = os.path.abspath(sys.argv[1])
    cfg = json.load(open(os.path.join(root, 'config', 'compiler.json')))
    base = int(cfg.get('base', '0x08000000'), 0)
    rom = open(os.path.join(root, cfg.get('rom', 'baserom.gba')), 'rb').read()
    addr = int(sys.argv[2], 0)
    size = int(sys.argv[3], 0) if len(sys.argv) > 3 else None
    try:
        print(Lifter(rom, base).lift(addr, size)['c'], end='')
    except Unsupported as e:
        print('unsupported:', e, file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
