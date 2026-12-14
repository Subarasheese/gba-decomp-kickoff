"""Prove Thumb branch outcomes unreachable with Z3.

The register analysis in lift_cfg cannot follow values through memory, so
it keeps outcomes that a reload of the same byte, or a store to another
address, rules out. This module checks one outcome at a time: it executes
the paths that end at the branch symbolically, with memory as an array,
starting where the register analysis still knows the possible values, and
asks Z3 whether the outcome can be taken. Paths whose suffix is already
impossible are dropped; satisfiable ones grow backwards, up to a bound.
An outcome is proved unreachable only when every path to it is.

Everything the model does not follow exactly becomes an unknown value:
calls and BIOS services (which also make memory unknown), reads of I/O,
BIOS, save and video memory and open bus, unaligned accesses, and stores
that may start a DMA transfer. RAM mirrors share one array. So a proof
holds for every behaviour of those. It does assume, like the verifier's
emulator, that no interrupt changes memory while the function runs.
"""
from capstone import arm_const

import time

try:
    import z3
except ImportError:  # the proofs are optional
    z3 = None

# Paths grow backwards up to this many instructions.
MAX_PATH = 160
# Satisfiability checks, and seconds, for one outcome before it gives up.
MAX_CHECKS = 400
MAX_SECONDS = 60
# Milliseconds for one check.
CHECK_TIMEOUT = 2000

ROM_START, ROM_END = 0x08000000, 0x0E000000

REG_INDEX = {getattr(arm_const, 'ARM_REG_R%d' % n): n for n in range(13)}
REG_INDEX.update({arm_const.ARM_REG_SP: 13, arm_const.ARM_REG_LR: 14, arm_const.ARM_REG_PC: 15})
CLOBBERED = (0, 1, 2, 3, 12, 14)

CONDITIONS = {
    'beq': lambda f: f['z'], 'bne': lambda f: z3.Not(f['z']),
    'bhs': lambda f: f['c'], 'bcs': lambda f: f['c'],
    'blo': lambda f: z3.Not(f['c']), 'bcc': lambda f: z3.Not(f['c']),
    'bmi': lambda f: f['n'], 'bpl': lambda f: z3.Not(f['n']),
    'bvs': lambda f: f['v'], 'bvc': lambda f: z3.Not(f['v']),
    'bhi': lambda f: z3.And(f['c'], z3.Not(f['z'])),
    'bls': lambda f: z3.Or(z3.Not(f['c']), f['z']),
    'bge': lambda f: f['n'] == f['v'], 'blt': lambda f: f['n'] != f['v'],
    'bgt': lambda f: z3.And(z3.Not(f['z']), f['n'] == f['v']),
    'ble': lambda f: z3.Or(f['z'], f['n'] != f['v']),
}


# A symbolic ROM address whose values span at most this many bytes reads
# the image itself (a table lookup) instead of an unknown.
MAX_TABLE = 4096
# The one-query proofs of an outcome, and of the outcomes that enter its
# block up to this many blocks back, share this many seconds.
ENTRY_DEPTH = 4
CHEAP_SECONDS = 10


def bounds(expr):
    """Unsigned (low, high) of a 32-bit or narrower Z3 term, or None when
    the simple interval rules below do not bound it."""
    width = expr.size()
    top = (1 << width) - 1
    if z3.is_bv_value(expr):
        value = expr.as_long()
        return value, value
    kind = expr.decl().kind() if z3.is_app(expr) else None
    children = expr.children() if z3.is_app(expr) else []
    if z3.is_const(expr):
        return 0, top
    if kind == z3.Z3_OP_ZERO_EXT:
        return bounds(children[0])
    if kind == z3.Z3_OP_EXTRACT:
        high_bit, low_bit = expr.params()
        inner = bounds(children[0])
        if inner is not None and low_bit == 0 and inner[1] <= top:
            return inner
        return 0, top
    if kind == z3.Z3_OP_CONCAT:
        low, high, shift = 0, 0, 0
        for child in reversed(children):
            part = bounds(child)
            if part is None:
                return None
            # The parts fill disjoint bit fields.
            low, high = low + (part[0] << shift), high + (part[1] << shift)
            shift += child.size()
        return (low, high) if high <= top else None
    if kind == z3.Z3_OP_BADD:
        low = high = 0
        for child in children:
            part = bounds(child)
            if part is None:
                return None
            low, high = low + part[0], high + part[1]
        return (low, high) if high <= top else None
    if kind in (z3.Z3_OP_BSHL, z3.Z3_OP_BMUL, z3.Z3_OP_BLSHR, z3.Z3_OP_BAND) and len(children) == 2:
        left, right = bounds(children[0]), bounds(children[1])
        if left is None or right is None:
            if kind == z3.Z3_OP_BAND:
                known = left if left is not None else right
                return (0, known[1]) if known is not None else None
            return None
        if kind == z3.Z3_OP_BAND:
            return 0, min(left[1], right[1])
        if kind == z3.Z3_OP_BLSHR:
            if right[0] != right[1]:
                return 0, left[1]
            return left[0] >> right[0], left[1] >> right[0]
        if right[0] != right[1] and left[0] != left[1]:
            return None
        if kind == z3.Z3_OP_BSHL:
            if right[0] != right[1]:
                return None
            low, high = left[0] << right[0], left[1] << right[0]
        else:
            low, high = left[0] * right[0], left[1] * right[1]
        return (low, high) if high <= top else None
    if kind == z3.Z3_OP_ITE:
        a, b = bounds(children[1]), bounds(children[2])
        if a is None or b is None:
            return None
        return min(a[0], b[0]), max(a[1], b[1])
    # Any other term: whatever its width allows.
    return 0, top


class Unmodelled(Exception):
    """An instruction the symbolic execution does not cover."""


def bv(value):
    return z3.BitVecVal(value & 0xFFFFFFFF, 32)


def bit(value, index):
    """Bit index of value, for a constant or symbolic index."""
    if isinstance(index, int):
        return z3.Extract(index, index, value) == 1
    return z3.Extract(0, 0, z3.LShR(value, index)) == 1


class Path:
    """Symbolic execution of one path of instructions."""

    def __init__(self, rom, base):
        self.rom, self.base = rom, base
        self.fresh = 0
        self.regs = [self.symbol('r%d' % n) for n in range(16)]
        self.flags = {name: z3.Bool(self.name(name)) for name in 'nzcv'}
        self.mem = z3.Array(self.name('mem'), z3.BitVecSort(32), z3.BitVecSort(8))
        self.rom_array = z3.Array(self.name('rom'), z3.BitVecSort(32), z3.BitVecSort(8))
        self.constraints = []
        # When set, RAM reads are new unknowns: a coarser model that keeps
        # queries small where memory does not decide the outcome.
        self.forget_ram = False

    def name(self, prefix):
        self.fresh += 1
        return '%s_%d' % (prefix, self.fresh)

    def symbol(self, prefix='u'):
        return z3.BitVec(self.name(prefix), 32)

    # -- memory ------------------------------------------------------
    # RAM is one array over canonical addresses, so mirrors share bytes.
    # ROM reads come from the image at known addresses and from a second,
    # never written array otherwise, so the same address reads the same.
    # I/O, BIOS, save memory, video memory and open bus are volatile here:
    # each read is a new unknown.
    def rom_word(self, address, width):
        offset = address - self.base
        if 0 <= offset and offset + width <= len(self.rom):
            return int.from_bytes(self.rom[offset:offset + width], 'little')
        return None

    def unknown(self, width):
        if width == 4:
            return self.symbol('ld')
        return z3.ZeroExt(32 - 8 * width, z3.BitVec(self.name('ld'), 8 * width))

    @staticmethod
    def region(address):
        return z3.Extract(31, 24, address)

    @staticmethod
    def canonical(address):
        top = z3.Extract(31, 24, address)
        return z3.If(top == 2, bv(0x02000000) | (address & 0x3FFFF), bv(0x03000000) | (address & 0x7FFF))

    def read(self, array, address, width):
        parts = [z3.Select(array, address + offset) for offset in reversed(range(width))]
        value = parts[0] if width == 1 else z3.Concat(*parts)
        return z3.ZeroExt(32 - 8 * width, value) if width < 4 else value

    def load(self, address, width, signed):
        address = z3.simplify(address)
        aligned = address & (width - 1) == 0
        top = self.region(address)
        ram = z3.Or(top == 2, top == 3)
        rom = z3.And(z3.UGE(top, 8), z3.ULE(top, 13))
        if z3.is_bv_value(address):
            value = address.as_long()
            if ROM_START <= value < ROM_END and value % width == 0:
                known = self.rom_word(value, width)
                if known is not None:
                    return self.extend(bv(known), width, signed)
        table = self.rom_table(address, width)
        if table is not None:
            # A lookup in a small ROM table reads the image's bytes.
            return self.extend(z3.If(aligned, table, self.unknown(width)), width, signed)
        ram_value = (self.unknown(width) if self.forget_ram
                     else self.read(self.mem, self.canonical(address), width))
        rom_value = self.read(self.rom_array, address & 0x01FFFFFF, width)
        value = z3.If(z3.And(aligned, ram), ram_value,
                      z3.If(z3.And(aligned, rom), rom_value, self.unknown(width)))
        return self.extend(z3.simplify(value), width, signed)

    def rom_table(self, address, width):
        """The value address reads, as a choice among the image's values,
        when every value address can take lies in a span of at most
        MAX_TABLE bytes of the image; None otherwise."""
        span = bounds(address)
        if span is None:
            return None
        low, high = span
        if high - low > MAX_TABLE or low < ROM_START or high >= ROM_END:
            return None
        if low - self.base < 0 or high + width - self.base > len(self.rom):
            return None
        places = {}
        for at in range(low, high + 1):
            if at % width == 0:
                offset = at - self.base
                places.setdefault(int.from_bytes(self.rom[offset:offset + width], 'little'), []).append(at)
        if not places:
            return self.unknown(width)
        choices = sorted(places.items(), key=lambda item: -len(item[1]))
        value = bv(choices[0][0])
        for known, ats in choices[1:]:
            value = z3.If(z3.Or([address == bv(at) for at in ats]), bv(known), value)
        return value

    @staticmethod
    def extend(value, width, signed):
        if signed and width < 4:
            return z3.SignExt(32 - 8 * width, z3.Extract(8 * width - 1, 0, value))
        return value

    def store(self, address, value, width):
        address = z3.simplify(address)
        aligned = address & (width - 1) == 0
        top = self.region(address)
        ram = z3.Or(top == 2, top == 3)
        place = self.canonical(address)
        written = self.mem
        for offset in range(width):
            written = z3.Store(written, place + offset, z3.Extract(8 * offset + 7, 8 * offset, value))
        # An I/O store can start a DMA transfer into RAM, and the model does
        # not place unaligned RAM stores: memory becomes unknown. Stores to
        # other regions never change RAM.
        unknown = z3.Or(top == 4, z3.And(ram, z3.Not(aligned)))
        fresh = z3.Array(self.name('mem'), z3.BitVecSort(32), z3.BitVecSort(8))
        merged = z3.If(z3.And(ram, aligned), written, z3.If(unknown, fresh, self.mem))
        self.mem = z3.simplify(merged)

    # -- operands ----------------------------------------------------
    def reg(self, insn, op_reg, pc):
        index = REG_INDEX.get(op_reg)
        if index is None:
            raise Unmodelled('register %s' % insn.reg_name(op_reg))
        if index == 15:
            return bv(pc + 4)
        return self.regs[index]

    def set(self, insn, op_reg, value):
        index = REG_INDEX.get(op_reg)
        if index is None or index == 15:
            raise Unmodelled('write to %s' % insn.reg_name(op_reg))
        self.regs[index] = value

    def value(self, insn, op, pc):
        if op.type == arm_const.ARM_OP_IMM:
            return bv(op.imm)
        if op.type == arm_const.ARM_OP_REG:
            if op.shift.type:
                raise Unmodelled('shifted operand')
            return self.reg(insn, op.reg, pc)
        raise Unmodelled('operand type %d' % op.type)

    def address(self, insn, op, pc):
        mem = op.mem
        if mem.base == arm_const.ARM_REG_PC:
            base = bv((pc + 4) & ~3)
        else:
            base = self.reg(insn, mem.base, pc)
        if mem.index:
            return base + self.reg(insn, mem.index, pc)
        return base + bv(mem.disp)

    # -- flags -------------------------------------------------------
    def logic_flags(self, result):
        self.flags['n'] = bit(result, 31)
        self.flags['z'] = result == 0

    def add_flags(self, a, b, carry_in):
        wide = z3.ZeroExt(1, a) + z3.ZeroExt(1, b) + z3.ZeroExt(32, carry_in)
        result = z3.Extract(31, 0, wide)
        self.logic_flags(result)
        self.flags['c'] = z3.Extract(32, 32, wide) == 1
        self.flags['v'] = z3.And(bit(a, 31) == bit(b, 31), bit(result, 31) != bit(a, 31))
        return result

    def add(self, a, b, carry_in=None):
        return self.add_flags(a, b, z3.BitVecVal(0, 1) if carry_in is None else carry_in)

    def sub(self, a, b, borrow_free=None):
        carry = z3.BitVecVal(1, 1) if borrow_free is None else borrow_free
        return self.add_flags(a, ~b, carry)

    def carry_bit(self):
        return z3.If(self.flags['c'], z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))

    def shift(self, kind, value, amount, immediate):
        """A Thumb shift, setting C as the ARM7 does."""
        carry = self.flags['c']
        if immediate:
            amount = amount.as_long() if z3.is_bv_value(amount) else amount
            if kind == 'lsl':
                if amount == 0:
                    return value, carry
                return value << amount, bit(value, 32 - amount)
            amount = amount or 32
            if kind == 'lsr':
                if amount == 32:
                    return bv(0), bit(value, 31)
                return z3.LShR(value, amount), bit(value, amount - 1)
            if kind == 'asr':
                if amount == 32:
                    return value >> 31, bit(value, 31)
                return value >> amount, bit(value, amount - 1)
            raise Unmodelled('shift ' + kind)
        s = amount & 0xFF
        zero = bv(0)
        if kind == 'lsl':
            return (z3.If(s == 0, value, z3.If(z3.ULT(s, 32), value << s, zero)),
                    z3.If(s == 0, carry, z3.If(z3.ULE(s, 32), bit(value, 32 - s), False)))
        if kind == 'lsr':
            return (z3.If(s == 0, value, z3.If(z3.ULT(s, 32), z3.LShR(value, s), zero)),
                    z3.If(s == 0, carry, z3.If(z3.ULE(s, 32), bit(value, s - 1), False)))
        if kind == 'asr':
            return (z3.If(s == 0, value, z3.If(z3.ULT(s, 32), value >> s, value >> 31)),
                    z3.If(s == 0, carry, z3.If(z3.ULT(s, 32), bit(value, s - 1), bit(value, 31))))
        if kind == 'ror':
            r = s & 31
            return (z3.If(r == 0, value, z3.RotateRight(value, r)),
                    z3.If(s == 0, carry, z3.If(r == 0, bit(value, 31), bit(value, r - 1))))
        raise Unmodelled('shift ' + kind)

    def havoc_call(self):
        for index in CLOBBERED:
            self.regs[index] = self.symbol('ret')
        for name in 'nzcv':
            self.flags[name] = z3.Bool(self.name(name))
        self.mem = z3.Array(self.name('mem'), z3.BitVecSort(32), z3.BitVecSort(8))

    # -- instructions ------------------------------------------------
    def execute(self, insn, pc, following):
        """Execute insn at pc, continuing at following (None at the end)."""
        m = insn.mnemonic
        ops = insn.operands
        if m in CONDITIONS:
            target = ops[0].imm
            if following is not None and target != pc + insn.size:
                held = CONDITIONS[m](self.flags)
                self.constraints.append(held if following == target else z3.Not(held))
            return
        if m in ('b', 'nop'):
            return
        if m in ('bl', 'blx', 'svc', 'swi'):
            self.havoc_call()
            return
        if m == 'bx' or (m in ('mov', 'add') and ops[0].type == arm_const.ARM_OP_REG
                         and ops[0].reg == arm_const.ARM_REG_PC):
            # A jump through a register: the path names where it went.
            return
        if m in ('ldr', 'ldrb', 'ldrh', 'ldrsb', 'ldrsh'):
            width = {'ldr': 4, 'ldrb': 1, 'ldrh': 2, 'ldrsb': 1, 'ldrsh': 2}[m]
            self.set(insn, ops[0].reg, self.load(self.address(insn, ops[1], pc), width, m.startswith('ldrs')))
            return
        if m in ('str', 'strb', 'strh'):
            width = {'str': 4, 'strb': 1, 'strh': 2}[m]
            self.store(self.address(insn, ops[1], pc), self.reg(insn, ops[0].reg, pc), width)
            return
        if m == 'push':
            sp = self.regs[13] - 4 * len(ops)
            for index, op in enumerate(ops):
                self.store(sp + 4 * index, self.reg(insn, op.reg, pc), 4)
            self.regs[13] = sp
            return
        if m == 'pop':
            sp = self.regs[13]
            for index, op in enumerate(ops):
                if op.reg == arm_const.ARM_REG_PC:
                    continue
                self.set(insn, op.reg, self.load(sp + 4 * index, 4, False))
            self.regs[13] = sp + 4 * len(ops)
            return
        if m in ('ldm', 'stm', 'ldmia', 'stmia'):
            base_reg = ops[0].reg
            base = self.reg(insn, base_reg, pc)
            regs = [op.reg for op in ops[1:]]
            for index, reg in enumerate(regs):
                if m.startswith('ldm'):
                    self.set(insn, reg, self.load(base + 4 * index, 4, False))
                else:
                    self.store(base + 4 * index, self.reg(insn, reg, pc), 4)
            if base_reg not in regs or m.startswith('stm'):
                self.set(insn, base_reg, base + 4 * len(regs))
            return
        if m == 'adr':
            self.set(insn, ops[0].reg, bv(((pc + 4) & ~3) + ops[1].imm))
            return
        if m in ('add', 'sub', 'mov') and all(op.type != arm_const.ARM_OP_MEM for op in ops):
            # Forms without flags: high registers, sp and pc arithmetic.
            if m == 'mov':
                self.set(insn, ops[0].reg, self.value(insn, ops[1], pc))
                return
            if len(ops) == 2:
                left, right = self.reg(insn, ops[0].reg, pc), self.value(insn, ops[1], pc)
            else:
                left, right = self.value(insn, ops[1], pc), self.value(insn, ops[2], pc)
            if ops[1].type == arm_const.ARM_OP_REG and ops[1].reg == arm_const.ARM_REG_PC and len(ops) == 3:
                left = bv((pc + 4) & ~3)
            self.set(insn, ops[0].reg, left + right if m == 'add' else left - right)
            return
        if m in ('movs', 'mvns'):
            value = self.value(insn, ops[1], pc)
            result = ~value if m == 'mvns' else value
            self.set(insn, ops[0].reg, result)
            self.logic_flags(result)
            return
        if m in ('adds', 'subs', 'adcs', 'sbcs', 'rsbs', 'negs'):
            if m in ('rsbs', 'negs'):
                result = self.sub(bv(0), self.value(insn, ops[1], pc))
                self.set(insn, ops[0].reg, result)
                return
            if len(ops) == 2:
                left, right = self.reg(insn, ops[0].reg, pc), self.value(insn, ops[1], pc)
            else:
                left, right = self.value(insn, ops[1], pc), self.value(insn, ops[2], pc)
            if m == 'adds':
                result = self.add(left, right)
            elif m == 'subs':
                result = self.sub(left, right)
            elif m == 'adcs':
                result = self.add(left, right, self.carry_bit())
            else:
                result = self.sub(left, right, self.carry_bit())
            self.set(insn, ops[0].reg, result)
            return
        if m in ('cmp', 'cmn', 'tst'):
            left, right = self.value(insn, ops[0], pc), self.value(insn, ops[1], pc)
            if m == 'cmp':
                self.sub(left, right)
            elif m == 'cmn':
                self.add(left, right)
            else:
                self.logic_flags(left & right)
            return
        if m in ('ands', 'orrs', 'eors', 'bics', 'muls'):
            if len(ops) == 2:
                left, right = self.reg(insn, ops[0].reg, pc), self.value(insn, ops[1], pc)
            else:
                left, right = self.value(insn, ops[1], pc), self.value(insn, ops[2], pc)
            result = {'ands': lambda: left & right, 'orrs': lambda: left | right,
                      'eors': lambda: left ^ right, 'bics': lambda: left & ~right,
                      'muls': lambda: left * right}[m]()
            self.set(insn, ops[0].reg, result)
            self.logic_flags(result)
            if m == 'muls':
                # The ARM7 leaves C meaningless after a multiply.
                self.flags['c'] = z3.Bool(self.name('c'))
            return
        if m in ('lsls', 'lsrs', 'asrs', 'rors'):
            kind = m[:3]
            if len(ops) == 3:
                if ops[2].type != arm_const.ARM_OP_IMM:
                    raise Unmodelled('three-register shift')
                value, amount, immediate = self.reg(insn, ops[1].reg, pc), bv(ops[2].imm), True
            else:
                value, amount, immediate = self.reg(insn, ops[0].reg, pc), self.value(insn, ops[1], pc), False
                if ops[1].type == arm_const.ARM_OP_IMM:
                    raise Unmodelled('two-operand immediate shift')
            result, carry = self.shift(kind, value, amount, immediate)
            self.set(insn, ops[0].reg, result)
            self.logic_flags(result)
            self.flags['c'] = carry
            return
        raise Unmodelled(m)


def facts(path, states, start, registers_known):
    """What the register analysis knows at start, as a Z3 condition.

    states maps addresses to that analysis's states on entry; an address it
    never reached has none, and no path starts there.
    """
    if states is None:
        return z3.BoolVal(True)
    found = states.get(start)
    if not found:
        return z3.BoolVal(False)
    options = []
    for state in found:
        flags, registers = state[0], state[1]
        parts = []
        if flags != (1 << 16) - 1:
            allowed = []
            for combo in range(16):
                if flags >> combo & 1:
                    allowed.append(z3.And(path.flags['n'] == bool(combo & 8),
                                          path.flags['z'] == bool(combo & 4),
                                          path.flags['c'] == bool(combo & 2),
                                          path.flags['v'] == bool(combo & 1)))
            parts.append(z3.Or(allowed) if allowed else z3.BoolVal(False))
        for reg, value in registers.items():
            index = REG_INDEX.get(reg)
            if index is None or index == 15:
                continue
            symbol = path.regs[index]
            condition = registers_known(symbol, value)
            if condition is not None:
                parts.append(condition)
        options.append(z3.And(parts) if parts else z3.BoolVal(True))
    return z3.Or(options)


def value_condition(symbol, value):
    """A Z3 condition for a register value from the lift_cfg analysis."""
    if isinstance(value, frozenset):
        if not value or not all(isinstance(v, int) for v in value):
            return None
        return z3.Or([symbol == bv(v) for v in sorted(value)])
    if isinstance(value, range):
        if value.step != 1 or not len(value):
            return None
        lo, hi = value.start, value.stop - 1
        if lo < 0 or hi > 0xFFFFFFFF:
            if -0x80000000 <= lo and hi <= 0x7FFFFFFF:
                return z3.And(symbol >= lo, symbol <= hi)
            return None
        return z3.And(z3.UGE(symbol, lo), z3.ULE(symbol, hi))
    if isinstance(value, tuple) and len(value) == 2 and all(isinstance(v, int) for v in value):
        ones, zeros = value
        return z3.And(symbol & bv(ones) == bv(ones), symbol & bv(zeros) == 0)
    return None


def satisfiable(rom, base, graph, states, sequence, taken):
    """Whether the path sequence (addresses, ending at the branch) can end
    with the branch going to taken."""
    path = Path(rom, base)
    sp = path.regs[13]
    start = [facts(path, states, sequence[0], value_condition),
             sp & 3 == 0, z3.UGE(sp, 0x03000100), z3.ULE(sp, 0x03008000)]
    try:
        for index, pc in enumerate(sequence):
            following = sequence[index + 1] if index + 1 < len(sequence) else taken
            path.execute(graph[pc].insn, pc, following)
    except Unmodelled:
        return True
    solver = z3.Solver()
    solver.set('timeout', CHECK_TIMEOUT)
    solver.add(*start, *path.constraints)
    return solver.check() != z3.unsat


def block_of(graph, predecessors, pc):
    """Addresses of the straight-line run that ends at pc: back through
    instructions with one predecessor, which itself has one successor."""
    run = [pc]
    while True:
        earlier = predecessors.get(run[0], ())
        if len(earlier) != 1 or earlier[0] in run or len(graph[earlier[0]].successors) != 1:
            return run
        run.insert(0, earlier[0])


def dominators(graph, entry):
    """Immediate dominators of the reachable addresses (Cooper, Harvey and
    Kennedy's iteration over reverse postorder)."""
    order, seen, stack = [], {entry}, [(entry, iter(graph[entry].successors))]
    while stack:
        node, successors = stack[-1]
        for successor in successors:
            if successor in graph and successor not in seen:
                seen.add(successor)
                stack.append((successor, iter(graph[successor].successors)))
                break
        else:
            stack.pop()
            order.append(node)
    order.reverse()
    rank = {node: index for index, node in enumerate(order)}
    predecessors = {node: [] for node in order}
    for node in order:
        for successor in graph[node].successors:
            if successor in predecessors:
                predecessors[successor].append(node)
    idom = {entry: entry}
    changed = True
    while changed:
        changed = False
        for node in order[1:]:
            new = None
            for before in predecessors[node]:
                if before not in idom:
                    continue
                if new is None:
                    new = before
                    continue
                a, b = before, new
                while a != b:
                    while rank[a] > rank[b]:
                        a = idom[a]
                    while rank[b] > rank[a]:
                        b = idom[b]
                new = a
            if new is not None and idom.get(node) != new:
                idom[node] = new
                changed = True
    return idom


def dominates(idom, first, node):
    while True:
        if node == first:
            return True
        parent = idom.get(node)
        if parent is None or parent == node:
            return False
        node = parent


def written_registers(insn):
    written = {REG_INDEX[reg] for reg in insn.regs_access()[1] if reg in REG_INDEX}
    if insn.mnemonic in ('bl', 'blx', 'svc', 'swi'):
        written |= set(CLOBBERED)
    return written


def last_writer(graph, predecessors, idom, node, reg):
    """The write of reg that every path to node passes last, if one does:
    a write that dominates node, with no other write of reg on any path
    from it to node."""
    site = idom.get(node)
    while site is not None:
        if reg in written_registers(graph[site].insn):
            break
        if idom.get(site) == site:
            return None
        site = idom.get(site)
    if site is None:
        return None
    # Everything that runs between site and node without passing site again.
    between, stack = set(), [node]
    while stack:
        at = stack.pop()
        for before in predecessors.get(at, ()):
            if before != site and before not in between:
                between.add(before)
                stack.append(before)
    if any(reg in written_registers(graph[at].insn) for at in between):
        return None
    return site


def fresh_state(path):
    """Forget everything: registers, flags and memory become new unknowns."""
    path.regs = [path.symbol('r%d' % n) for n in range(16)]
    path.flags = {name: z3.Bool(path.name(name)) for name in 'nzcv'}
    path.mem = z3.Array(path.name('mem'), z3.BitVecSort(32), z3.BitVecSort(8))
    sp = path.regs[13]
    return [sp & 3 == 0, z3.UGE(sp, 0x03000100), z3.ULE(sp, 0x03008000)]


def prove_by_definitions(edge, *, rom, base, graph, states, entry, predecessors):
    """Prove an outcome from the branch's own block and the single
    definitions of the registers it reads.

    A register written at one place only, which dominates the branch's
    block, holds there what that write produced. That write's block is
    executed from what the register analysis knows at its start; all other
    registers and memory stay unknown in between, so the proof holds for
    every path, however long, between the two.
    """
    pc, target = edge
    if any(getattr(step, 'arm_step', None) is not None for step in graph.values()):
        return False
    block = block_of(graph, predecessors, pc)

    def run(path, addresses, end_target):
        for index, at in enumerate(addresses):
            following = addresses[index + 1] if index + 1 < len(addresses) else end_target
            path.execute(graph[at].insn, at, following)

    try:
        probe = Path(rom, base)
        start = list(probe.regs)
        run(probe, block, target)
        used = set()
        for constraint in probe.constraints:
            names = {str(c) for c in z3_constants(constraint)}
            used |= {n for n in range(15) if str(start[n]) in names}
        if not used:
            return False
        idom = dominators(graph, entry)
        definitions = {}
        for reg in used:
            site = last_writer(graph, predecessors, idom, block[0], reg)
            if site is not None and site not in block:
                definitions[reg] = site
        if not definitions:
            return False
        path = Path(rom, base)
        path.forget_ram = True
        constraints = []
        values = {}
        for reg, site in definitions.items():
            run_to = block_of(graph, predecessors, site)
            constraints += fresh_state(path)
            constraints.append(facts(path, states, run_to[0], value_condition))
            run(path, run_to, None)
            values[reg] = path.regs[reg]
        constraints += fresh_state(path)
        constraints.append(facts(path, states, block[0], value_condition))
        for reg, value in values.items():
            path.regs[reg] = value
        run(path, block, target)
    except Unmodelled:
        return False
    solver = z3.Solver()
    solver.set('timeout', CHECK_TIMEOUT)
    solver.add(*constraints, *path.constraints)
    return solver.check() == z3.unsat


def z3_constants(expr):
    """The uninterpreted constants in expr."""
    found, stack, seen = set(), [expr], set()
    while stack:
        node = stack.pop()
        key = node.get_id()
        if key in seen:
            continue
        seen.add(key)
        if z3.is_const(node) and node.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            found.add(node)
        elif z3.is_app(node):
            stack.extend(node.children())
    return found


def prove_cheaply(edge, graph, predecessors, entry, prove, deadline, depth=0, active=None):
    """Prove edge = (pc, target) with prove (one bounded query), or because
    its block is entered only through outcomes proved the same way."""
    if time.monotonic() > deadline:
        return False
    if prove(edge):
        return True
    active = set() if active is None else active
    first = block_of(graph, predecessors, edge[0])[0]
    entries = predecessors.get(first, ())
    if first == entry or not entries or depth >= ENTRY_DEPTH or edge in active:
        return False
    active.add(edge)
    try:
        return all(len(set(graph[before].successors)) > 1
                   and graph[before].insn.mnemonic in CONDITIONS
                   and prove_cheaply((before, first), graph, predecessors, entry, prove,
                                     deadline, depth + 1, active)
                   for before in entries)
    finally:
        active.discard(edge)


def prove_dead(edge, *, rom, base, graph, states, entry, excluded=frozenset()):
    """True if the branch outcome edge = (pc, target) is unreachable.

    Paths that use an edge in excluded are not followed. That proves
    something only about a whole set: if every outcome in a set S is proved
    with excluded=S, none of them is ever taken, because the run up to the
    first one taken would be a path that avoids S. verify_lift checks the
    set it asks about that way, dropping outcomes until all of it holds.
    """
    pc, target = edge
    if z3 is None or isinstance(target, bool) or pc not in graph:
        return False
    insn = graph[pc].insn
    if insn.mnemonic not in CONDITIONS or insn.operands[0].imm == pc + insn.size:
        return False
    if target not in graph[pc].successors:
        return False
    predecessors = {}
    for at, step in graph.items():
        for successor in step.successors:
            predecessors.setdefault(successor, []).append(at)

    # First the proofs that take one query each: from the single
    # definitions of what the branch reads, and for a block that only
    # outcomes proved that way enter. They have their own short budget, so
    # the path search below keeps all of its own.
    def by_definitions(one):
        return prove_by_definitions(one, rom=rom, base=base, graph=graph, states=states,
                                    entry=entry, predecessors=predecessors)
    if prove_cheaply(edge, graph, predecessors, entry, by_definitions,
                     time.monotonic() + CHEAP_SECONDS):
        return True
    checks = 0
    deadline = time.monotonic() + MAX_SECONDS
    pending = [(pc,)]
    while pending:
        sequence = pending.pop()
        checks += 1
        if checks > MAX_CHECKS or time.monotonic() > deadline:
            return False
        if not satisfiable(rom, base, graph, states, sequence, target):
            continue
        first = sequence[0]
        earlier = predecessors.get(first, ())
        if first == entry or not earlier or len(sequence) >= MAX_PATH:
            return False
        pending.extend((before, *sequence) for before in earlier
                       if (before, first) not in excluded)
    return True
