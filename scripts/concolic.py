"""Branch-directed inputs from concrete executions with symbolic shadows.

A tracer follows one concrete Thumb run of the original routine. Next to the
machine state it keeps expressions over the inputs: the argument registers and
the initial bytes of fixture RAM. Each expression also carries the value it
had in the run, and every expression is checked against the machine after its
instruction, so an instruction the tracer models wrongly or not at all only
makes values concrete.

To take a branch the other way, a search changes the inputs that the branch
condition depends on until the condition flips while the earlier conditions
on the same inputs still hold. The result is only a proposed input: the
verifier runs it and compares the original with the compiled C as usual.
"""

from collections import deque
import struct
from itertools import combinations
import os
import random

try:
    import smt
except ImportError:
    import smt

DEBUG = os.environ.get('CONCOLIC_DEBUG')


def log(*items):
    if DEBUG:
        with open(DEBUG, 'a') as handle:
            print(*items, file=handle)


MASK = 0xFFFFFFFF
SIGN = 0x80000000


# Deeper expressions, such as values carried around long loops, stay concrete.
MAX_DEPTH = 300


class Node:
    __slots__ = ('op', 'a', 'b', 'val', 'sup', 'depth')

    def __init__(self, op, a, b, val, sup):
        self.op, self.a, self.b, self.val, self.sup = op, a, b, val & MASK, sup
        children = a if op == 'bytes' else (a, b)
        self.depth = 1 + max((child.depth for child in children if isinstance(child, Node)),
                             default=0)


def bounded(node):
    return node.val if isinstance(node, Node) and node.depth > MAX_DEPTH else node


def value(x):
    return x.val if isinstance(x, Node) else x


def support(*items):
    sup = frozenset()
    for item in items:
        if isinstance(item, Node):
            sup = sup | item.sup
    return sup


def leaf(key, val):
    return Node('leaf', key, None, val, frozenset((key,)))


def ror(v, n):
    n &= 31
    return ((v >> n) | (v << (32 - n))) & MASK if n else v


def signed(v, bits=32):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


OPS = {
    'add': lambda a, b: (a + b) & MASK,
    'sub': lambda a, b: (a - b) & MASK,
    'and': lambda a, b: a & b,
    'or': lambda a, b: a | b,
    'xor': lambda a, b: a ^ b,
    'mul': lambda a, b: (a * b) & MASK,
    'bic': lambda a, b: a & ~b & MASK,
    'shl': lambda a, b: (a << (b & 0xFF)) & MASK if (b & 0xFF) < 32 else 0,
    'lshr': lambda a, b: a >> (b & 0xFF) if (b & 0xFF) < 32 else 0,
    'ashr': lambda a, b: (signed(a) >> min(b & 0xFF, 31)) & MASK,
    'ror': lambda a, b: ror(a, b & 0xFF),
    'not': lambda a, b: ~a & MASK,
    'sext': lambda a, b: signed(a, b) & MASK,
    'zext': lambda a, b: a & ((1 << b) - 1),
}


def op(name, a, b=0):
    """Build a node, folding operations on concrete values."""
    result = OPS[name](value(a), value(b))
    if not isinstance(a, Node) and not isinstance(b, Node):
        return result
    return bounded(Node(name, a, b, result, support(a, b)))


def evaluate(node, env, rom, memo):
    if not isinstance(node, Node):
        return node
    key = id(node)
    if key in memo:
        return memo[key]
    if not (node.sup & env.keys()):
        result = node.val
    elif node.op == 'leaf':
        result = env.get(node.a, node.val)
    elif node.op == 'bytes':
        result = 0
        for index, part in enumerate(node.a):
            result |= (evaluate(part, env, rom, memo) & 0xFF) << (8 * index)
    elif node.op == 'rload':
        address = evaluate(node.a, env, rom, memo)
        width, is_signed = node.b
        start = address - rom[0]
        if address % width == 0 and 0 <= start <= len(rom[1]) - width:
            result = int.from_bytes(rom[1][start:start + width], 'little')
            if is_signed:
                result = signed(result, width * 8) & MASK
        else:
            result = node.val
    else:
        result = OPS[node.op](evaluate(node.a, env, rom, memo), evaluate(node.b, env, rom, memo))
    memo[key] = result
    return result


class Flags:
    """The operation that set N, Z, C and V."""
    __slots__ = ('kind', 'a', 'b', 'res', 'carry', 'overflow', 'sup')

    def __init__(self, kind, a, b, res, carry=0, overflow=0):
        self.kind, self.a, self.b, self.res = kind, a, b, res
        self.carry, self.overflow = carry, overflow
        self.sup = support(a, b, res)

    def nzcv(self, env, rom, memo):
        a = evaluate(self.a, env, rom, memo)
        b = evaluate(self.b, env, rom, memo)
        res = evaluate(self.res, env, rom, memo)
        n, z = res >> 31, int(res == 0)
        if self.kind == 'add':
            c = int(a + b + self.carry > MASK)
            v = int(not (a ^ b) & SIGN and bool((a ^ res) & SIGN))
        elif self.kind == 'sub':
            c = int(a + (~b & MASK) + self.carry > MASK)
            v = int(bool((a ^ b) & SIGN) and bool((a ^ res) & SIGN))
        else:
            c, v = self.carry, self.overflow
        return n, z, c, v


def holds(cond, n, z, c, v):
    return (z, not z, c, not c, n, not n, v, not v,
            c and not z, not c or z, n == v, n != v,
            not z and n == v, z or n != v, True)[cond]


def distance(cond, flags, env, rom, memo):
    """How far the flags are from satisfying cond; zero when it holds."""
    n, z, c, v = flags.nzcv(env, rom, memo)
    if holds(cond, n, z, c, v):
        return 0
    res = evaluate(flags.res, env, rom, memo)
    if cond in (4, 5):
        s = signed(res)
        return s + 1 if cond == 4 else -s
    if flags.kind == 'sub' and flags.carry == 1:
        a = evaluate(flags.a, env, rom, memo)
        b = evaluate(flags.b, env, rom, memo)
        sa, sb = signed(a), signed(b)
        return {0: min((a - b) & MASK, (b - a) & MASK), 1: 1,
                2: b - a, 3: a - b + 1, 8: b - a + 1, 9: a - b,
                10: sb - sa, 11: sa - sb + 1, 12: sb - sa + 1, 13: sa - sb}.get(cond, 1)
    if cond == 0:
        if flags.kind == 'logic':
            return bin(res).count('1')
        return min(res, (1 << 32) - res)
    return 1


class Record(tuple):
    """A condition evaluated in the run: (key, cond, flags, held).

    A computed jump is (key, 'jump', target expression, target taken).
    """


class Tracer:
    def __init__(self, emulator, args, fixture):
        self.emu = emulator
        self.fixture = fixture
        self.regs = [leaf(('r', i), args[i]) for i in range(4)] + [None] * 12
        self.flags = None
        self.shadow = {}
        self.pending = None
        self.records = []
        self.loads = {}
        self.failed = None
        self.initial = {}
        self.positions = {}
        self.mock_results = ()
        self.passed_results = ()
        # Results of the callees a verifier may replace, in call order.
        self.call_results = []
        # Mock table words whose callee ran: they change only as whole words.
        self.words = set()
        self.wild = []
        # RAM bytes the routine used before the latest replaced call, by
        # that call's number: read again, they are what the callee stored.
        self.replaced = 0
        self.stale = {}
        # Writes and loads through input pointers, for aliasing proposals.
        self.writes = []
        self.pointer_loads = []
        self.rom = (emulator.base, emulator.rom)

    def indirect_call(self, pc, index, target):
        """Record the target expression of a call through a register."""
        node = None if self.failed else self.regs[index]
        if isinstance(node, Node) and node.val == target:
            self.records.append(Record((('jump', pc), 'jump', node, target & ~1)))

    # -- registers and memory -------------------------------------------
    def reg(self, index, actual):
        node = self.regs[index]
        return node if node is not None else actual[index]

    def read(self, address, width, address_node=None):
        if address_node is not None and isinstance(address_node, Node):
            start = address - self.rom[0]
            if 0 <= start <= len(self.rom[1]) - width:
                return bounded(Node('rload', address_node, (width, False),
                                    int.from_bytes(self.rom[1][start:start + width], 'little'),
                                    address_node.sup))
        register = address & ~1
        if register in INPUT_REGISTERS and address + width <= register + 2:
            return self.read_register(register, address, width)
        parts = []
        symbolic = False
        try:
            data = bytes(self.emu.uc.mem_read(address, width))
        except Exception:
            return None
        for index in range(width):
            byte = address + index
            if byte in self.stale:
                call = self.stale.pop(byte)
                key = ('ms', call, byte)
                part = op('zext', leaf(key, data[index]), 8)
                self.shadow[byte] = part
                self.initial[key] = data[index]
            elif byte in self.shadow:
                part = self.shadow[byte]
                if part is None:
                    part = data[index]
            elif self.fixture(byte, 1):
                part = leaf(byte, data[index])
                self.shadow[byte] = part
                self.initial[byte] = data[index]
                self.loads[address] = max(self.loads.get(address, 0), width)
            else:
                part = data[index]
            symbolic |= isinstance(part, Node)
            parts.append(part)
        if not symbolic:
            return int.from_bytes(data, 'little')
        if width == 1:
            return parts[0]
        return bounded(Node('bytes', tuple(parts), None, int.from_bytes(data, 'little'),
                            support(*parts)))

    def read_register(self, register, address, width):
        """A read-only hardware register that a case sets, such as VCOUNT."""
        word = getattr(self.emu, 'simple_mmio', {}).get(register)
        if word is None:
            return None
        parts = []
        for byte in range(address, address + width):
            value = (word >> (8 * (byte - register))) & 0xFF
            if byte not in self.shadow:
                self.shadow[byte] = leaf(byte, value)
                self.initial[byte] = value
            part = self.shadow[byte]
            parts.append(value if part is None else part)
        self.loads[register] = 2
        if width == 1:
            return parts[0]
        value = (word >> (8 * (address - register))) & 0xFFFF
        return bounded(Node('bytes', tuple(parts), None, value, support(*parts)))

    def written(self, address, size):
        """A store that the tracer did not model makes those bytes concrete."""
        if len(self.writes) < ALIAS_WRITES and self.fixture(address, size):
            self.writes.append((len(self.records), address))
        for byte in range(address, address + size):
            self.shadow[byte] = None
            self.stale.pop(byte, None)

    def replaced_call(self):
        """A replaced callee returned: what it may have stored in the RAM
        used so far becomes an input, on the next read of each byte."""
        call, self.replaced = self.replaced, self.replaced + 1
        if call >= MOCK_STORE_SLOTS:
            return
        for byte in self.shadow:
            if self.fixture(byte, 1) and not MOCK_STORES - 0x800 <= byte < MOCK_STORES + 0x800:
                self.stale[byte] = call

    # -- instruction stepping -------------------------------------------
    def step(self, uc, pc, size, cpsr_reg, reg_ids):
        if self.failed:
            return
        try:
            self.step_unchecked(uc, pc, size, cpsr_reg, reg_ids)
        except Exception as error:  # noqa: BLE001 - tracing must never stop the run
            # The run itself stays valid; its records only end here.
            self.failed = repr(error)
            self.pending = None

    def step_unchecked(self, uc, pc, size, cpsr_reg, reg_ids):
        actual = uc.reg_read_batch(reg_ids)
        cpsr = uc.reg_read(cpsr_reg)
        self.finish(actual, cpsr)
        if not cpsr & 0x20 or size != 2:
            # ARM code or a BL pair: keep only what the next check confirms.
            self.pending = (None, actual, cpsr, {}, None, ())
            return
        self.positions.setdefault(pc, len(self.records))
        word = int.from_bytes(uc.mem_read(pc, 2), 'little')
        try:
            outputs, flags, stores = self.semantics(word, pc, actual, cpsr)
        except Exception:
            outputs, flags, stores = {}, None, ()
        self.pending = (pc, actual, cpsr, outputs, flags, stores)

    def finish(self, actual, cpsr):
        if self.pending is None:
            return
        pc, before, cpsr_before, outputs, flags, stores = self.pending
        self.pending = None
        for address, width, node in stores:
            if getattr(self.emu, 'arm7_alignment', False):
                # The ARM7 stores to the aligned address.
                address -= address % width
            if not isinstance(node, Node):
                continue
            for index in range(width):
                part = op('zext', op('lshr', node, 8 * index), 8)
                self.shadow[address + index] = part
                self.stale.pop(address + index, None)
        for index in range(16):
            if index in outputs:
                node = outputs[index]
                self.regs[index] = node if isinstance(node, Node) and node.val == actual[index] else None
            elif actual[index] != before[index]:
                self.regs[index] = None
        if outputs.get('flags', False):
            if flags is not None:
                expected = flags.nzcv({}, self.rom, {})
                observed = tuple((cpsr >> bit) & 1 for bit in (31, 30, 29, 28))
                self.flags = flags if expected == observed and flags.sup else None
            else:
                self.flags = None
        elif (cpsr ^ cpsr_before) >> 28:
            self.flags = None
        results, self.mock_results = self.mock_results, ()
        for index, address in enumerate(results):
            node = self.read(address, 4)
            if isinstance(node, Node) and node.val == actual[index]:
                self.regs[index] = node
        passed, self.passed_results = self.passed_results, ()
        for index, address in enumerate(passed):
            # The word stands for the result the callee returned, so a
            # solution that keeps it keeps the callee running.
            if not self.fixture(address, 4):
                continue
            parts = []
            for offset in range(4):
                value = (actual[index] >> (8 * offset)) & 0xFF
                self.shadow[address + offset] = leaf(address + offset, value)
                self.initial[address + offset] = value
                parts.append(self.shadow[address + offset])
            self.loads[address] = 4
            self.words.add(address)
            self.regs[index] = bounded(Node('bytes', tuple(parts), None, actual[index],
                                            support(*parts)))

    def call_returned(self, values):
        """A callee that a verifier may replace returned these words."""
        self.call_results.extend(values)

    def passed_call(self, addresses):
        """A callee ran instead of taking its result from these mock table
        words, which can still replace what it returned."""
        self.passed_results = tuple(addresses)

    def mocked_call(self, addresses):
        """A replaced callee returned the mock table words at these addresses."""
        self.mock_results = tuple(addresses)

    def condition(self, key, cond, cpsr):
        if self.flags is None:
            return
        held = holds(cond, *((cpsr >> bit) & 1 for bit in (31, 30, 29, 28)))
        self.records.append(Record((key, cond, self.flags, bool(held))))

    def semantics(self, word, pc, actual, cpsr):
        r = lambda i: self.reg(i, actual)
        carry = (cpsr >> 29) & 1
        out, flags, stores = {}, None, []
        top5 = word >> 11
        if top5 < 3:  # shift by immediate
            rd, rm, imm = word & 7, (word >> 3) & 7, (word >> 6) & 31
            kind = ('shl', 'lshr', 'ashr')[top5]
            amount = imm if imm or kind == 'shl' else 32
            source = r(rm)
            if kind == 'shl':
                res = op('shl', source, amount)
            elif amount == 32:
                res = op('ashr', source, 31) if kind == 'ashr' else 0
                if kind == 'lshr':
                    res = 0
            else:
                res = op(kind, source, amount)
            out[rd] = res
            c = carry
            if amount:
                v = value(source)
                c = (v >> (32 - amount)) & 1 if kind == 'shl' else (v >> (amount - 1)) & 1
            flags = Flags('logic', 0, 0, res, c, (cpsr >> 28) & 1)
            out['flags'] = True
        elif top5 == 3:  # add/sub register or imm3
            rd, rn, operand = word & 7, (word >> 3) & 7, (word >> 6) & 7
            b = operand if word & 0x400 else r(operand)
            a = r(rn)
            if word & 0x200:
                res = op('sub', a, b)
                flags = Flags('sub', a, b, res, 1)
            else:
                res = op('add', a, b)
                flags = Flags('add', a, b, res, 0)
            out[rd] = res
            out['flags'] = True
        elif top5 < 8:  # mov/cmp/add/sub imm8
            rd, imm = (word >> 8) & 7, word & 0xFF
            kind = top5 - 4
            a = r(rd)
            if kind == 0:
                out[rd] = imm
                flags = Flags('logic', 0, 0, imm, carry, (cpsr >> 28) & 1)
            elif kind == 1:
                flags = Flags('sub', a, imm, op('sub', a, imm), 1)
            elif kind == 2:
                out[rd] = res = op('add', a, imm)
                flags = Flags('add', a, imm, res, 0)
            else:
                out[rd] = res = op('sub', a, imm)
                flags = Flags('sub', a, imm, res, 1)
            out['flags'] = True
        elif word >> 10 == 0x10:  # ALU
            rd, rm, code = word & 7, (word >> 3) & 7, (word >> 6) & 15
            a, b = r(rd), r(rm)
            overflow = (cpsr >> 28) & 1
            out['flags'] = True
            if code in (0, 1, 12, 14, 15, 8, 13):
                name = {0: 'and', 1: 'xor', 12: 'or', 14: 'bic', 8: 'and', 13: 'mul'}.get(code)
                res = op('not', b) if code == 15 else op(name, a, b)
                if code != 8:
                    out[rd] = res
                flags = Flags('logic', 0, 0, res, carry, overflow)
            elif code in (2, 3, 4, 7):
                amount = value(b) & 0xFF
                name = {2: 'shl', 3: 'lshr', 4: 'ashr', 7: 'ror'}[code]
                res = op(name, a, op('zext', b, 8))
                out[rd] = res
                c = carry
                av = value(a)
                if amount:
                    if code == 2:
                        c = (av >> (32 - amount)) & 1 if amount <= 32 else 0
                    elif code == 3:
                        c = (av >> (amount - 1)) & 1 if amount <= 32 else 0
                    elif code == 4:
                        c = (av >> min(amount - 1, 31)) & 1
                    else:
                        c = (av >> ((amount - 1) & 31)) & 1
                flags = Flags('logic', 0, 0, res, c, overflow)
            elif code == 5:  # adc
                res = op('add', op('add', a, b), carry)
                out[rd] = res
                flags = Flags('add', a, b, res, carry)
            elif code == 6:  # sbc
                res = op('sub', op('sub', a, b), 1 - carry)
                out[rd] = res
                flags = Flags('sub', a, b, res, carry)
            elif code == 9:  # neg
                res = op('sub', 0, b)
                out[rd] = res
                flags = Flags('sub', 0, b, res, 1)
            elif code == 10:
                flags = Flags('sub', a, b, op('sub', a, b), 1)
            elif code == 11:
                flags = Flags('add', a, b, op('add', a, b), 0)
        elif word >> 10 == 0x11:  # high registers and bx
            code = (word >> 8) & 3
            rd = (word & 7) | ((word >> 4) & 8)
            rm = (word >> 3) & 15
            source = (pc + 4) if rm == 15 else r(rm)
            if code == 0:
                if rd != 15:
                    out[rd] = op('add', r(rd), source)
            elif code == 1:
                a = (pc + 4) if rd == 15 else r(rd)
                flags = Flags('sub', a, source, op('sub', a, source), 1)
                out['flags'] = True
            elif code == 2 and rd != 15:
                out[rd] = source
            elif (code == 2 or (code == 3 and rm != 14)) and isinstance(source, Node):
                # A computed jump, such as a switch dispatch.
                self.records.append(Record((('jump', pc), 'jump', source, source.val & ~1)))
        elif top5 == 9:  # ldr pc-relative
            rd = (word >> 8) & 7
            address = ((pc + 4) & ~3) + (word & 0xFF) * 4
            out[rd] = self.read(address, 4)
        elif word >> 12 == 5:  # register offset
            rd, rn, rm = word & 7, (word >> 3) & 7, (word >> 6) & 7
            code = (word >> 9) & 7
            base = op('add', r(rn), r(rm))
            address = value(base)
            width = (4, 2, 1, 1, 4, 2, 1, 2)[code]
            if code < 3:
                self.pointer(base, address, width)
                stores.append((address, width, r(rd)))
            else:
                out[rd] = self.load(address, width, code in (3, 7), base)
        elif word >> 13 == 3 or word >> 12 == 8:  # immediate offset
            rd, rn, imm = word & 7, (word >> 3) & 7, (word >> 6) & 31
            if word >> 12 == 8:
                width = 2
            else:
                width = 1 if word & 0x1000 else 4
            base = op('add', r(rn), imm * width)
            address = value(base)
            if word & 0x800:
                out[rd] = self.load(address, width, False, base)
            else:
                self.pointer(base, address, width)
                stores.append((address, width, r(rd)))
        elif word >> 12 == 9:  # sp-relative
            rd = (word >> 8) & 7
            address = (actual[13] + (word & 0xFF) * 4) & MASK
            if word & 0x800:
                out[rd] = self.load(address, 4, False, None)
            else:
                stores.append((address, 4, r(rd)))
        elif word >> 12 == 0xB and (word >> 9) & 3 == 2:  # push/pop
            registers = [i for i in range(8) if word >> i & 1]
            extra = word >> 8 & 1
            if word & 0x800:
                address = actual[13]
                for i in registers:
                    out[i] = self.load(address, 4, False, None)
                    address += 4
            else:
                count = len(registers) + extra
                address = actual[13] - 4 * count
                for i in registers:
                    stores.append((address, 4, r(i)))
                    address += 4
        elif word >> 12 == 0xC:  # ldmia/stmia
            rn = (word >> 8) & 7
            registers = [i for i in range(8) if word >> i & 1]
            address = actual[rn]
            if getattr(self.emu, 'arm7_alignment', False):
                address -= address % 4
            for i in registers:
                if word & 0x800:
                    out[i] = self.load(address, 4, False, None)
                else:
                    stores.append((address, 4, r(i)))
                address += 4
        elif word >> 12 == 0xD and (word >> 8) & 15 < 14:
            self.condition(pc, (word >> 8) & 15, cpsr)
        if pc in self.emu.predicates:
            self.condition(('predicate', pc), self.emu.predicates[pc], cpsr)
        return out, flags, stores

    def pointer(self, base, address, width):
        """Note an access through an input-derived pointer that leaves the
        RAM a case can set: what it reads there is not an input."""
        if (isinstance(base, Node) and (address % width or not self.fixture(address, width))
                and not 0 <= address - self.rom[0] <= len(self.rom[1]) - width):
            self.wild.append((len(self.records), base, width))

    def load(self, address, width, is_signed, base):
        delta = address % width
        if delta and getattr(self.emu, 'arm7_alignment', False):
            # The ARM7 loads from the aligned address: a word rotates, an
            # odd signed halfword is one signed byte, and an odd halfword
            # rotates its low byte into the top byte.
            if width == 2 and is_signed:
                return self.load(address, 1, True, base)
            loaded = self.load(address - delta, width, False, base)
            return None if loaded is None else op('ror', loaded, 8 * delta)
        self.pointer(base, address, width)
        if isinstance(base, Node) and len(self.pointer_loads) < ALIAS_LOADS:
            self.pointer_loads.append((len(self.records), base, address, width))
        loaded = self.read(address, width, base)
        if loaded is None:
            return None
        if isinstance(loaded, Node) and loaded.op == 'rload':
            if is_signed:
                return Node('rload', loaded.a, (width, True),
                            signed(loaded.val, width * 8), loaded.sup)
            return loaded
        if is_signed:
            return op('sext', loaded, width * 8)
        return loaded


# -- solving ---------------------------------------------------------------

SEARCH_EVALUATIONS = 3000
RANDOM_TRIES = 512
SEEDS_PER_BRANCH = 4
EXPLORE_CONDITIONS = 16
# Conditions flipped together when a branch tests a value that earlier
# branches chose, such as a flag set to 0 or 1 on each side of a comparison.
COMBINE_CONDITIONS = 4
# Seeds and proposals that flipping conditions together may use per branch,
# so it does not displace the other search steps.
COMBINE_SEEDS = 4
COMBINE_PROPOSALS = 48
EXPLORE_PROPOSALS = 6
# Read-only hardware registers a case sets: VCOUNT and KEYINPUT.
INPUT_REGISTERS = frozenset((0x04000006, 0x04000130))
# Proposals from older conditions not yet flipped for the branch.
EXPLORE_DEEPER = 2
BUDGET_PER_EDGE = 32
BUDGET_LIMIT = 512
LOOP_SEEDS = 32
LOOP_EXITS = (0, 7, 63, 255)
LATER_EXITS = 12
LATE_BUDGET = 256
LATE_MODES = ('pointers', 'alias', 'mock')
# Late-phase cases without a coverage gain after which steering stops leading.
STEER_STALL = 64
# Z3 runs only after the search has ended, so that it adds cases without
# changing the ones the search tries. Cases and Z3 calls it may use per search:
EXACT_CASES = 32
EXACT_SOLVES = 64
EXACT_PER_OUTCOME = 2
# Extra mock copies, outside the budget, per search.
MOCK_EXTRA = 32
LATE_LIMIT = 512
POINTER_CHAIN = 6
# A replaced callee can also store chosen bytes, which the caller then reads
# again. The mock table holds those stores from MOCK_STORES on, one entry per
# byte: the replaced call's number plus one (zero ends the list), the byte,
# two zero bytes and the address. They apply at once on both sides, as the
# callee's writes would.
MOCK_STORES = 0x0F100800
MOCK_STORE_SLOTS = 64
STORE_ENTRY = struct.Struct('<BBHI')
ALIAS_WRITES = 512
ALIAS_LOADS = 512
ALIAS_SITES = 3
ALIAS_TARGETS = 4
FRONTIER = 64
CALL_SEEDS = 16
CALL_FAULTS = ('indirect call target outside supported code',
               'Fetch from non-executable memory (UC_ERR_FETCH_PROT)',
               'Invalid memory fetch (UC_ERR_FETCH_UNMAPPED)',
               'external call left ROM and startup code')


def table_entry(rom, node, want, reach=512):
    """The nearest ROM word next to a table load that holds want."""
    if not isinstance(node, Node) or node.op != 'rload' or node.b[0] != 4:
        return None
    base, data = rom
    concrete = node.a.val
    for step in range(reach):
        for address in (concrete + 4 * step, concrete - 4 * step):
            start = address - base
            if 0 <= start <= len(data) - 4 and (
                    int.from_bytes(data[start:start + 4], 'little') & ~1) == want:
                return address
    return None


TABLE_TARGETS = 6


def other_table_targets(rom, node, taken, reach=16, skip=()):
    """Distinct code addresses in the ROM table next to a computed target,
    nearest first, leaving out those in skip."""
    if not isinstance(node, Node) or node.op != 'rload' or node.b[0] != 4:
        return []
    base, data = rom
    targets = []
    for step in range(1, reach):
        for address in (node.a.val + 4 * step, node.a.val - 4 * step):
            start = address - base
            if not 0 <= start <= len(data) - 4:
                continue
            word = int.from_bytes(data[start:start + 4], 'little')
            target = word & ~1
            if (word & 1 and base <= target < base + len(data) and target != taken
                    and target not in targets and target not in skip):
                targets.append(target)
        if len(targets) >= TABLE_TARGETS:
            break
    return targets[:TABLE_TARGETS]


class Problem:
    def __init__(self, records, index, want, args, rom, relaxed=False):
        self.rom = rom
        target = records[index]
        self.target = (target[1], target[2], want)
        self.goal = table_entry(rom, target[2], want) if target[1] == 'jump' else None
        sup = target[2].sup
        self.prefix = [] if relaxed else [(cond, flags, held)
                                          for _, cond, flags, held in records[:index]
                                          if flags.sup & sup]
        self.sup = sup
        self.index = index
        self.evaluations = 0

    def distance(self, cond, item, want, env, memo, goal=None):
        if cond == 'equal':
            return abs(signed(evaluate(item, env, self.rom, memo) - want))
        if cond == 'jump':
            if evaluate(item, env, self.rom, memo) & ~1 == want:
                return 0
            if goal is not None:
                return abs(signed(evaluate(item.a, env, self.rom, memo) - goal)) or 1
            return 1
        return abs(distance(cond if want else cond ^ 1, item, env, self.rom, memo))

    def score(self, env):
        self.evaluations += 1
        memo = {}
        broken = 0
        for cond, flags, held in self.prefix:
            if flags.sup & env.keys():
                broken += self.distance(cond, flags, held, env, memo)
        cond, flags, want = self.target
        return broken, self.distance(cond, flags, want, env, memo, self.goal)


class JointProblem(Problem):
    """Several conditions that must all take the wanted outcomes."""

    def __init__(self, records, wanted, rom, keep):
        self.rom = rom
        self.goal = None
        index, want = wanted[-1]
        record = records[index]
        self.target = (record[1], record[2], want)
        self.sup = frozenset().union(*(records[i][2].sup for i, _ in wanted))
        chosen = {i for i, _ in wanted}
        self.flipped = [(records[i][1], records[i][2], w) for i, w in wanted[:-1]]
        self.flag_items = [records[i][2] for i, _ in wanted]
        self.prefix = []
        if keep:
            self.prefix += [(cond, flags, held) for i, (_, cond, flags, held)
                            in enumerate(records[:index])
                            if i not in chosen and flags.sup & self.sup]
        self.index = index
        self.evaluations = 0

    def score(self, env):
        # The flipped conditions must change even when the inputs they read
        # are untouched, so they count in every evaluation.
        broken, distance = super().score(env)
        memo = {}
        for cond, flags, want in self.flipped:
            distance += self.distance(cond, flags, want, env, memo)
        return broken, distance


def solve_joint(tracer, wanted, args, callbacks=()):
    """Inputs that give several conditions the wanted outcomes together,
    keeping the other conditions decided before them if possible."""
    for keep in (True, False):
        problem = JointProblem(tracer.records, wanted, tracer.rom, keep)
        env = solve(problem, tracer, tracer.base, callbacks)
        if env:
            return env
    return None


def units(problem, tracer):
    """Inputs the search may change: argument registers and loaded RAM spans."""
    result = []
    for key in sorted((k for k in problem.sup if isinstance(k, tuple)), key=str):
        result.append((key, 4))
    for address, width in sorted(tracer.loads.items()):
        keys = set(range(address, address + width))
        if keys & problem.sup:
            result.append((address, width))
    return result


def unit_value(env, base, unit):
    key, width = unit
    if isinstance(key, tuple):
        return env.get(key, base[key])
    return sum(env.get(key + i, base.get(key + i, 0)) << (8 * i) for i in range(width))


def assign(env, unit, number):
    key, width = unit
    number &= (1 << (8 * width)) - 1
    if isinstance(key, tuple):
        env[key] = number
    else:
        for i in range(width):
            env[key + i] = (number >> (8 * i)) & 0xFF


def constants(node, found, limit=64):
    stack = [node]
    seen = set()
    while stack and len(found) < limit:
        item = stack.pop()
        if isinstance(item, Node):
            if id(item) in seen:
                continue
            seen.add(id(item))
            if item.op == 'bytes':
                stack.extend(item.a)
            elif item.op != 'leaf':
                stack.extend((item.a, item.b if item.op != 'rload' else None))
        elif isinstance(item, int):
            found.add(item & MASK)
    return found


def rotations(node, found):
    """Collect the constant amounts of the rotations in an expression."""
    stack = [node]
    seen = set()
    while stack:
        item = stack.pop()
        if not isinstance(item, Node) or id(item) in seen:
            continue
        seen.add(id(item))
        if item.op == 'bytes':
            stack.extend(item.a)
        elif item.op not in ('leaf', 'rload'):
            if item.op == 'ror' and isinstance(item.b, int) and item.b & 31:
                found.add(item.b & 31)
            stack.extend((item.a, item.b))
    return found


def unit_of(node):
    """The input unit a node reads unchanged, if it is one."""
    if not isinstance(node, Node):
        return None
    if node.op == 'leaf':
        return (node.a, 4) if isinstance(node.a, tuple) else (node.a, 1)
    if node.op == 'bytes' and all(isinstance(part, Node) and part.op == 'leaf'
                                  and part.a == node.a[0].a + index
                                  for index, part in enumerate(node.a)):
        return node.a[0].a, len(node.a)
    return None


def equalities(problem):
    """Units that earlier conditions require to be equal move together."""
    groups = {}
    for cond, flags, held in problem.prefix:
        if (not isinstance(flags, Flags) or flags.kind != 'sub' or flags.carry != 1
                or (cond, held) not in ((0, True), (1, False))):
            continue
        left, right = unit_of(flags.a), unit_of(flags.b)
        if left is None or right is None or left == right or left[1] != right[1]:
            continue
        group = groups.get(left, {left}) | groups.get(right, {right})
        for unit in group:
            groups[unit] = group
    return {unit: tuple(group - {unit}) for unit, group in groups.items()}


def solve(problem, tracer, base, callbacks=()):
    """Search for an input assignment that satisfies the problem."""
    candidates = units(problem, tracer)
    if not candidates:
        return None
    env = {}
    best = problem.score(env)
    if best == (0, 0):
        return env
    cond, flags, _ = problem.target
    interesting = {0, 1, 2, MASK, SIGN, SIGN - 1, 0xFF, 0x80, 0x7F, 0xFFFF, 0x8000, 0x7FFF}
    flag_items = getattr(problem, 'flag_items', (flags,))
    for each in flag_items:
        for item in (each.a, each.b, each.res) if isinstance(each, Flags) else (each,):
            constants(item, interesting)
    if cond == 'equal':
        interesting.add(problem.target[2])
    for number in list(interesting):
        interesting.update(((number + 1) & MASK, (number - 1) & MASK, ~number & MASK))
    # An unaligned load rotates its input: rotate the constants back.
    amounts = set()
    for each in flag_items:
        for item in (each.a, each.b, each.res) if isinstance(each, Flags) else (each,):
            rotations(item, amounts)
    for amount in amounts:
        interesting.update(ror(number, 32 - amount) for number in list(interesting))

    links = equalities(problem)

    def attempt(unit, number):
        nonlocal best
        trial = dict(env)
        assign(trial, unit, number)
        for other in links.get(unit, ()):
            assign(trial, other, number)
        score = problem.score(trial)
        if score < best:
            best = score
            env.clear()
            env.update(trial)
            return True
        return False

    # Known-safe function addresses come first: a word that must become
    # nonzero is often a callback pointer the routine then calls.
    preferred = tuple(callbacks) + tuple(sorted(interesting))
    for unit in candidates:
        for number in preferred if unit[1] == 4 else sorted(interesting):
            if problem.evaluations >= SEARCH_EVALUATIONS:
                break
            attempt(unit, number)
            if best == (0, 0):
                return env
    # A condition can need several inputs to change together, such as
    # clearing a bit in each operand of an OR.
    if len(candidates) > 1:
        def attempt_all(numbers):
            nonlocal best
            trial = dict(env)
            for unit, number in zip(candidates, numbers):
                assign(trial, unit, number)
            score = problem.score(trial)
            if score < best:
                best = score
                env.clear()
                env.update(trial)

        for number in sorted(interesting):
            if problem.evaluations >= SEARCH_EVALUATIONS:
                break
            attempt_all([number] * len(candidates))
            if best == (0, 0):
                return env
    improved = True
    while improved and problem.evaluations < SEARCH_EVALUATIONS:
        improved = False
        for unit in candidates:
            bits = 8 * unit[1]
            current = unit_value(env, base, unit)
            for direction in (1, -1):
                step = direction
                while problem.evaluations < SEARCH_EVALUATIONS and attempt(unit, current + step):
                    improved = True
                    current += step
                    step *= 2
                if best == (0, 0):
                    return env
            for bit in range(bits):
                if problem.evaluations >= SEARCH_EVALUATIONS:
                    break
                if attempt(unit, unit_value(env, base, unit) ^ (1 << bit)):
                    improved = True
                    if best == (0, 0):
                        return env
    # Local moves stall on scrambled inputs, such as a random number seed.
    # Sample values at random, keeping any that bring the outcome closer.
    rng = random.Random(len(candidates) * 0x9E3779B1 + problem.index)
    tries = 0
    while tries < RANDOM_TRIES and problem.evaluations < SEARCH_EVALUATIONS:
        tries += 1
        if len(candidates) > 1 and tries & 1:
            attempt_all([rng.getrandbits(8 * unit[1]) for unit in candidates])
        else:
            unit = candidates[rng.randrange(len(candidates))]
            attempt(unit, rng.getrandbits(8 * unit[1]))
        if best == (0, 0):
            return env
    return env if best == (0, 0) else None


def solve_record_exactly(tracer, index, want, args):
    """Z3's inputs for one flipped condition, keeping the earlier ones if
    possible."""
    for relaxed in (False, True):
        problem = Problem(tracer.records, index, want, args, tracer.rom, relaxed)
        env = solve_exactly(problem, tracer.base)
        if env or not problem.prefix:
            return env
    return None


def solve_exactly(problem, base):
    """Ask Z3 when the search finds nothing. Its answer must pass the same
    check as a search result, and inputs it changed without need go back."""
    env = smt.solve(problem, base)
    if env is None or problem.score(env) != (0, 0):
        if env is not None:
            log('  smt answer rejected')
        return None
    for key in sorted(env, key=str):
        trial = dict(env)
        del trial[key]
        if problem.score(trial) == (0, 0):
            env = trial
    log('  smt solved', len(env))
    return env


STRETCH_FACTORS = (8, 64)
STRETCH_DELTA = 8


def stretched(env, tracer):
    """Scale a small change to one input, such as a loop count, by larger factors.

    Flipping a loop's exit adds one iteration. Code after many iterations is
    reached by repeating the same change several times at once.
    """
    base = tracer.base
    changed = []
    for unit in [(key, 4) for key in base if isinstance(key, tuple)] + sorted(tracer.loads.items()):
        old, new = unit_value({}, base, unit), unit_value(env, base, unit)
        if old != new:
            changed.append((unit, old, new))
    if len(changed) != 1:
        return []
    unit, old, new = changed[0]
    bits = 8 * unit[1]
    delta = signed((new - old) & ((1 << bits) - 1), bits)
    if not 0 < abs(delta) <= STRETCH_DELTA:
        return []
    results = []
    for factor in STRETCH_FACTORS:
        trial = dict(env)
        assign(trial, unit, old + delta * factor)
        results.append(trial)
    return results


def solve_record(tracer, index, want, args, callbacks=()):
    """Keep the earlier conditions if possible, else only flip this one."""
    for relaxed in (False, True):
        problem = Problem(tracer.records, index, want, args, tracer.rom, relaxed)
        env = solve(problem, tracer, tracer.base, callbacks)
        if env or not problem.prefix:
            return env
    return None


def solve_pointer(tracer, position, node, want, args, callbacks=()):
    """Inputs that make an address expression equal want, keeping the
    conditions decided before it if possible."""
    records = list(tracer.records[:position]) + [Record((('pointer',), 'equal', node, None))]
    for relaxed in (False, True):
        problem = Problem(records, position, want, args, tracer.rom, relaxed)
        env = solve(problem, tracer, tracer.base, callbacks)
        if env or not problem.prefix:
            return env
    return None


# The key of the base values that lists whole-word inputs.
WORDS = 'words'


def case_from(env, args, fill, memory, base, merge):
    new_args = tuple(env.get(('r', i), arg) if i < 4 else arg for i, arg in enumerate(args))
    stores = {(key[1], key[2]): number & 0xFF for key, number in env.items()
              if isinstance(key, tuple) and key[0] == 'ms' and number != base.get(key)}
    if stores:
        memory = with_stores(memory, stores, merge)
    changes = {key: number for key, number in env.items()
               if not isinstance(key, tuple) and number != base.get(key)}
    # A mock table word that stood for a callee's result changes as a whole.
    for word in base.get(WORDS, ()):
        if any(word + offset in changes for offset in range(4)):
            changes.update((byte, env.get(byte, base.get(byte, 0)))
                           for byte in range(word, word + 4))
    changes = sorted(changes.items())
    # A case sets a hardware register as one whole halfword.
    registers = sorted({key & ~1 for key, _ in changes if key & ~1 in INPUT_REGISTERS})
    changes = [(key, number) for key, number in changes if key & ~1 not in INPUT_REGISTERS]
    spans = [(register, bytes(env.get(byte, base.get(byte, 0))
                              for byte in (register, register + 1)))
             for register in registers]
    for address, number in changes:
        if spans and spans[-1][0] + len(spans[-1][1]) == address:
            spans[-1] = (spans[-1][0], spans[-1][1] + bytes((number,)))
        else:
            spans.append((address, bytes((number,))))
    return new_args, fill, merge(memory, spans)


def stores_in(memory):
    """The replaced callees' stores a case sets, by call and address."""
    table = bytearray(MOCK_STORE_SLOTS * STORE_ENTRY.size)
    for address, data in memory:
        start = max(address, MOCK_STORES)
        end = min(address + len(data), MOCK_STORES + len(table))
        if start < end:
            table[start - MOCK_STORES:end - MOCK_STORES] = data[start - address:end - address]
    stores = {}
    for slot in range(MOCK_STORE_SLOTS):
        call, value, _, target = STORE_ENTRY.unpack_from(table, slot * STORE_ENTRY.size)
        if not call:
            break
        stores[(call - 1, target)] = value
    return stores


def with_stores(memory, stores, merge):
    combined = {**stores_in(memory), **stores}
    entries = sorted(combined.items())[:MOCK_STORE_SLOTS]
    data = b''.join(STORE_ENTRY.pack(call + 1, value, 0, target)
                    for (call, target), value in entries)
    return merge(memory, [(MOCK_STORES, data)])


def overlay(memory, replacements):
    """Merge byte spans into a fixture, keeping the spans disjoint."""
    result = list(memory)
    for address, data in replacements:
        end = address + len(data)
        trimmed = []
        for start, previous in result:
            stop = start + len(previous)
            if stop <= address or end <= start:
                trimmed.append((start, previous))
                continue
            if start < address:
                trimmed.append((start, previous[:address - start]))
            if end < stop:
                trimmed.append((end, previous[end - start:]))
        result = trimmed + [(address, data)]
    return tuple(result)


class ConcolicSearch:
    """Propose inputs that take uncovered branch outcomes."""

    def __init__(self, emulator, run, instructions, fixture, merge=overlay, *, budget=96,
                 traces=40, callbacks=(), mock=None, mock_auto=bytes(4), pointers=(),
                 successors=None):
        self.emulator = emulator
        self.callbacks = callbacks
        # A memory span that makes a case replace direct callees by results
        # read from the case, or None when the function has no such callees.
        self.mock = mock
        # Proposals that do not count against the budget.
        self.free = set()
        self.mock_extra = 0
        self.exact_cases = self.exact_solves = 0
        self.exact_pending = []
        self.exact_tries = {}
        # The mock table word that replaces a callee with a zero result.
        self.mock_auto = mock_auto
        # Addresses of spare RAM blocks for pointers that lead outside RAM.
        self.pointers = pointers
        self.pointed = 0
        self.mocked = 0
        self.mocking = False
        self.late_turn = 0
        self.late_best = None
        self.late_progress = 0
        self.combined = {}
        self.fixture = fixture
        self.run = run
        self.branches, self.jumps = {}, set()
        self.table_tried = {}
        self.explored = {}
        self.faulted = {}
        # Predecessors in the lifted control flow, for steering runs toward
        # branches they never reached.
        self.predecessors = {}
        for pc, targets in (successors or {}).items():
            for successor in targets:
                self.predecessors.setdefault(int(successor), set()).add(int(pc))
        self.reaching = {}
        for pc in instructions:
            start = pc - emulator.base
            if 0 <= start <= len(emulator.rom) - 2:
                word = int.from_bytes(emulator.rom[start:start + 2], 'little')
                if word >> 12 == 0xD and (word >> 8) & 15 < 14:
                    offset = word & 0xFF
                    offset -= (offset & 0x80) << 1
                    self.branches[pc] = pc + 4 + 2 * offset
                elif word >> 10 == 0x11 and ((word >> 8) & 3 == 2 and word & 0x87 == 0x87
                                              or (word >> 8) & 3 == 3 and (word >> 3) & 15 != 14):
                    self.jumps.add(pc)
        self.merge = merge
        self.budget = budget
        self.limit = BUDGET_LIMIT
        self.traces = traces
        self.observed = {}
        self.traced = {}
        self.tried = set()
        # Cases proposed by exploring for an outcome, explored in turn when
        # they still miss it: a breadth-first search over condition flips.
        self.frontier = {}
        self.pending = []
        self.generated = 0
        self.missing = None
        self.long = []
        self.failed = None
        self.loop_fixes = 0
        self.generated_cases = set()
        self.bad_calls = []
        self.call_fixes = 0
        self.repairs = []
        self.repaired = 0
        self.later_exits = []
        self.exits_tried = 0
        self.completed = 0

    def observe(self, case, edges, lazy, error=None):
        if error is None:
            self.completed += 1
        if error in CALL_FAULTS and self.callbacks:
            # A repaired case that faults at a later call is repaired again first.
            if case in self.generated_cases and self.call_fixes < 4 * CALL_SEEDS:
                self.call_fixes += 1
                self.bad_calls.insert(0, (case, lazy))
            elif self.call_fixes < CALL_SEEDS:
                self.call_fixes += 1
                self.bad_calls.append((case, lazy))
        if error == 'instruction budget exhausted' and self.loop_fixes < LOOP_SEEDS:
            # Generated cases go first: they usually left an earlier loop.
            self.loop_fixes += 1
            if case in self.generated_cases:
                self.long.insert(0, (case, lazy))
            else:
                self.long.append((case, lazy))
        for edge in edges:
            if error is not None:
                # A faulting run that reached an outcome is a seed for
                # repairing the run, if nothing else covers the outcome.
                self.faulted.setdefault(edge, deque(maxlen=SEEDS_PER_BRANCH)).append((case, lazy))
            first, recent, valid = self.observed.setdefault(
                edge[0], ([], deque(maxlen=SEEDS_PER_BRANCH), deque(maxlen=SEEDS_PER_BRANCH)))
            if error is None:
                valid.append((case, lazy, edge))
            (first if len(first) < SEEDS_PER_BRANCH else recent).append((case, lazy, edge))

    def rejected(self, case, lazy):
        """A case whose run completed but that could not be compared.

        Its outcomes do not count as covered, so it is no better a seed than
        a run that faulted: it loses its place among the completed cases.
        """
        self.completed -= 1
        for first, recent, valid in self.observed.values():
            kept = [item for item in valid if item[:2] != (case, lazy)]
            if len(kept) != len(valid):
                valid.clear()
                valid.extend(kept)

    def seeds(self, pc, target):
        """Recent cases that completed come first, then other recent and early cases."""
        first, recent, valid = self.observed.get(pc, ((), (), ()))
        seeds = []
        for case, lazy, edge in (*reversed(valid), *reversed(recent), *first):
            if edge != (pc, target) and (case, lazy) not in seeds:
                seeds.append((case, lazy))
        return seeds

    def diagnose(self, missing):
        """Why each uncovered outcome stayed uncovered."""
        reasons = {}
        for pc, target in missing:
            outcome = self.wanted_outcome(pc, target)
            if pc not in self.observed:
                reason = 'branch not reached'
            elif outcome is None:
                reason = 'not a conditional branch'
            elif not any(record[0] == outcome[0] for case, _ in self.seeds(pc, target)
                         if self.traced.get(case) is not None
                         for record in self.traced[case].records):
                reason = 'condition not symbolic'
                if DEBUG:
                    log('unsymbolic', hex(pc), repr(self.seeds(pc, target)[:1]))
            else:
                reason = 'no input found'
            reasons[reason] = reasons.get(reason, 0) + 1
        return reasons

    def wanted_outcome(self, pc, target):
        """The condition key and outcome that reach target from pc."""
        if isinstance(target, bool):
            return ('predicate', pc), target
        if pc in self.jumps:
            return ('jump', pc), target
        taken = self.branches.get(pc)
        if taken is None:
            return None
        return pc, target == taken

    def next_case(self, missing):
        if self.failed:
            return None
        try:
            return self.next_case_unchecked(missing)
        except (RecursionError, ValueError, KeyError, IndexError, TypeError) as error:
            # Proposals only add coverage, so a failure here only ends the search.
            log('concolic search failed', repr(error))
            self.failed = repr(error)
            return None

    def next_case_unchecked(self, missing):
        if self.missing is not None and len(missing) < self.missing:
            # Coverage progress earns more cases.
            self.budget = max(self.budget, min(
                self.budget + BUDGET_PER_EDGE * (self.missing - len(missing)), self.limit))
        self.missing = len(missing)
        # Repaired calls fix inputs rather than search, outside the budget.
        # They come first only while calls keep most runs from finishing:
        # otherwise the repaired runs would displace better seeds.
        if self.completed < SEEDS_PER_BRANCH:
            case = self.next_repair()
            if case is not None:
                return case
        while self.generated < self.budget:
            if not self.pending and not self.plan(missing):
                break
            case = self.pending.pop(0)
            if case in self.free:
                self.free.discard(case)
            else:
                self.generated += 1
            self.generated_cases.add(case)
            return case
        # Leaving loops after later iterations has its own small allowance.
        if self.later_exits and self.exits_tried < LATER_EXITS:
            self.exits_tried += 1
            case = self.later_exits.pop(0)
            self.generated_cases.add(case)
            return case
        case = self.next_repair()
        if case is None and (self.mock is not None or self.pointers) and not self.mocking:
            # Repairing pointers and replacing callees come last, with their
            # own allowance, so that they do not displace the plain search and
            # coverage depends on callees only where nothing else reached it.
            self.mocking = True
            self.budget = max(self.budget, self.generated) + LATE_BUDGET
            # Progress in the late phase earns cases up to its own limit.
            self.limit = self.budget + LATE_LIMIT - LATE_BUDGET
            self.pending.clear()
            return self.next_case_unchecked(missing)
        if case is None:
            case = self.next_exact(missing)
        return case

    def next_exact(self, missing):
        """Cases from Z3 for outcomes the search left uncovered, in rounds
        while they keep coming, within their own allowance."""
        if not smt.available() or self.exact_cases >= EXACT_CASES:
            return None
        if not self.exact_pending:
            self.exact_pending = self.exact_proposals(missing)
        if not self.exact_pending:
            return None
        self.exact_cases += 1
        case = self.exact_pending.pop(0)
        self.generated_cases.add(case)
        return case

    def exact_proposals(self, missing):
        """One Z3 case for each uncovered outcome, at most EXACT_PER_OUTCOME
        times. At a branch no run reached, Z3 flips the branch where a run
        left the code that can still reach it, as the direct step does."""
        proposals = []
        steered = set()
        for pc, target in sorted(missing, key=str):
            if self.exact_tries.get((pc, target), 0) >= EXACT_PER_OUTCOME:
                continue
            outcome = self.wanted_outcome(pc, target)
            if outcome is None:
                continue
            if pc in self.observed:
                key, want = outcome
                flips = [(case, lazy, key, want)
                         for case, lazy in self.seeds(pc, target)[:SEEDS_PER_BRANCH]]
            elif pc in steered or not self.predecessors:
                continue
            else:
                steered.add(pc)
                flips = self.exact_steering(pc)
            for case, lazy, key, want in flips:
                if self.exact_solves >= EXACT_SOLVES:
                    return proposals
                tracer = self.trace(case, lazy)
                if tracer is None:
                    continue
                index = next((i for i, record in enumerate(tracer.records)
                              if record[0] == key and record[3] != want), None)
                if index is None:
                    continue
                self.exact_solves += 1
                env = solve_record_exactly(tracer, index, want, case[0])
                if not env:
                    continue
                proposal = case_from(env, *case, tracer.base, self.merge)
                if ('exact', proposal) not in self.tried and proposal != case:
                    self.tried.add(('exact', proposal))
                    self.exact_tries[(pc, target)] = self.exact_tries.get((pc, target), 0) + 1
                    log('exact', hex(pc), hex(target) if isinstance(target, int) else target)
                    proposals.append(proposal)
                    break
        return proposals

    def exact_steering(self, pc):
        """For runs nearest an unreached pc, the condition and outcome of the
        branch where each left the code that can reach pc."""
        reach = self.distances(pc)
        nearest = sorted((reach[at], at) for at in self.observed if at in reach and at != pc)
        seeds = []
        for _, at in nearest:
            first, recent, valid = self.observed[at]
            for case, lazy, _ in (*reversed(valid), *reversed(recent), *first):
                if (case, lazy) not in seeds:
                    seeds.append((case, lazy))
            if len(seeds) >= SEEDS_PER_BRANCH:
                break
        flips = []
        for case, lazy in seeds[:SEEDS_PER_BRANCH]:
            tracer = self.trace(case, lazy)
            if tracer is None or pc in tracer.positions:
                continue
            for record in tracer.records:
                at = record[0]
                if record[1] == 'jump' or at not in self.branches or at not in reach:
                    continue
                taken = self.branches[at] if record[3] else at + 2
                other = at + 2 if record[3] else self.branches[at]
                if taken in reach or other not in reach:
                    continue
                flips.append((case, lazy, at, not record[3]))
                break
        return flips

    def next_repair(self):
        if not self.repairs and not self.repair_calls():
            return None
        case = self.repairs.pop(0)
        self.repaired += 1
        self.generated_cases.add(case)
        return case

    def plan(self, missing):
        while self.long:
            # A run that never finished: leave its busiest loop at once.
            case, lazy = self.long.pop(0)
            tracer = self.trace(case, lazy)
            if tracer is None or not tracer.records:
                continue
            counts = {}
            for record in tracer.records:
                if record[1] != 'jump':
                    counts[record[0]] = counts.get(record[0], 0) + 1
            if not counts:
                continue
            key = max(counts, key=counts.get)
            # Leave after the first iteration, and after several later ones
            # to reach code that only runs once a counter has grown.
            occurrences = [i for i, record in enumerate(tracer.records) if record[0] == key]
            proposals = []
            for nth in LOOP_EXITS:
                if nth >= len(occurrences):
                    break
                index = occurrences[nth]
                env = solve_record(tracer, index, not tracer.records[index][3], case[0], self.callbacks)
                log('loop', key, counts[key], nth, bool(env))
                if env:
                    proposal = case_from(env, *case, tracer.base, self.merge)
                    if proposal != case and proposal not in proposals:
                        proposals.append(proposal)
            if proposals:
                # Leaving after later iterations waits until the search is
                # done, so it does not displace other proposals.
                self.pending.append(proposals[0])
                self.later_exits.extend(proposals[1:])
                return True
        # Flips come first, then exploring from observed cases and the first
        # few exploration proposals for every outcome, then the remaining
        # exploration proposals.
        # The late modes take turns leading, so a mode that keeps finding
        # proposals cannot use up the late allowance before the others run.
        # Steering toward unreached branches leads while the late phase keeps
        # gaining coverage; once it has gone STEER_STALL cases without a gain,
        # it takes turns with them too, since its own runs keep giving it new
        # cases and going always first it would keep the others from running.
        late = LATE_MODES
        if self.mocking:
            if self.late_best is None or len(missing) < self.late_best:
                self.late_best, self.late_progress = len(missing), self.generated
            stalled = self.generated - self.late_progress >= STEER_STALL
            turns = ('direct', *LATE_MODES) if stalled else LATE_MODES
            turn = self.late_turn % len(turns)
            late = turns[turn:] + turns[:turn]
            self.late_turn += 1
        if 'direct' not in late:
            late = ('direct', *late)
        # Flipping conditions together comes after the other late steps, so
        # it only spends cases that they would leave unused.
        for mode in ('flip', *late, 'combine', 'explore', 'frontier'):
            for pc, target in sorted(missing, key=str):
                outcome = self.wanted_outcome(pc, target)
                if outcome is None:
                    continue
                key, want = outcome
                if mode == 'mock':
                    if self.mock_seeds(pc, target):
                        return True
                    continue
                if mode == 'combine':
                    if self.combine_seeds(pc, key):
                        return True
                    continue
                if mode == 'direct':
                    if self.direct_seeds(pc):
                        return True
                    continue
                if mode == 'pointers':
                    if self.point_seeds(pc, target):
                        return True
                    continue
                if mode == 'alias':
                    if self.alias_seeds(pc, target):
                        return True
                    continue
                frontier = list(self.frontier.get((pc, target), ()))
                if mode == 'frontier':
                    seeds = frontier
                else:
                    seeds = self.seeds(pc, target)[:2 * SEEDS_PER_BRANCH]
                    if mode == 'explore':
                        seeds += [seed for seed in frontier[:SEEDS_PER_BRANCH] if seed not in seeds]
                explore = mode != 'flip'
                for case, lazy in seeds:
                    if (case, key, want, explore) in self.tried:
                        continue
                    self.tried.add((case, key, want, explore))
                    tracer = self.trace(case, lazy)
                    if tracer is None:
                        continue
                    if explore:
                        proposals = self.explore(tracer, case, pc)
                        frontier = self.frontier.setdefault((pc, target), deque(maxlen=FRONTIER))
                        frontier.extend((proposal, lazy) for proposal in proposals)
                    else:
                        proposals = self.propose(tracer, case, key, want)
                    log('edge', hex(pc), target if isinstance(target, bool) else hex(target),
                        mode, 'proposals', len(proposals))
                    if proposals:
                        self.pending.extend(proposals)
                        return True
        return False

    def distances(self, pc):
        """Instructions that can reach pc, by their distance from it."""
        found = self.reaching.get(pc)
        if found is None:
            found = {pc: 0}
            queue = deque((pc,))
            while queue:
                current = queue.popleft()
                for previous in self.predecessors.get(current, ()):
                    if previous not in found:
                        found[previous] = found[current] + 1
                        queue.append(previous)
            self.reaching[pc] = found
        return found

    def direct_seeds(self, pc):
        """Steer runs that never reached pc back toward it.

        A run that ends up where pc cannot be reached left that region at
        one branch. Flipping that branch, keeping the earlier conditions,
        continues along a path that can still lead to pc. Runs that stopped
        closest to pc come first.
        """
        if not self.predecessors:
            return False
        reach = self.distances(pc)
        nearest = sorted((reach[at], at) for at in self.observed if at in reach and at != pc)
        proposals, seeds = [], []
        for _, at in nearest:
            first, recent, valid = self.observed[at]
            for case, lazy, _ in (*reversed(valid), *reversed(recent), *first):
                if (case, lazy) not in seeds:
                    seeds.append((case, lazy))
            if len(seeds) >= 2 * SEEDS_PER_BRANCH:
                break
        for case, lazy in seeds[:2 * SEEDS_PER_BRANCH]:
            if ('direct', pc, case) in self.tried:
                continue
            self.tried.add(('direct', pc, case))
            tracer = self.trace(case, lazy)
            if tracer is None or pc in tracer.positions:
                continue
            for index, record in enumerate(tracer.records):
                at = record[0]
                if record[1] == 'jump' or at not in self.branches or at not in reach:
                    continue
                taken = self.branches[at] if record[3] else at + 2
                other = at + 2 if record[3] else self.branches[at]
                if taken in reach or other not in reach:
                    continue
                env = solve_record(tracer, index, not record[3], case[0], self.callbacks)
                if env:
                    proposal = case_from(env, *case, tracer.base, self.merge)
                    if proposal != case and proposal not in proposals:
                        proposals.append(proposal)
                break
        log('direct', hex(pc), len(proposals))
        self.pending.extend(proposals)
        return bool(proposals)

    def point_seeds(self, pc, target):
        """Aim input-derived pointers that lead outside RAM at spare blocks.

        A value read outside RAM is not an input, so a branch on it cannot be
        steered. Each repair exposes the next pointer of a chain, so the
        repaired case is traced and repaired again.
        """
        if not self.pointers or not self.mocking:
            return False
        proposals = []
        reached = list(reversed(self.faulted.get((pc, target), ())))
        for start, lazy in (reached + self.seeds(pc, target))[:2 * SEEDS_PER_BRANCH]:
            if ('pointers', start) in self.tried:
                continue
            self.tried.add(('pointers', start))
            # Repair the first wild pointer of each run, and separately the
            # last one: the pointer a branch reads through is often the
            # latest, and repairing earlier ones can change the path first.
            for pick in (0, -1):
                case = start
                for depth in range(POINTER_CHAIN):
                    tracer = self.trace(case, lazy)
                    if tracer is None or not tracer.wild:
                        break
                    position, node, width = tracer.wild[pick]
                    block = self.pointers[(self.pointed + depth) % len(self.pointers)]
                    env = solve_pointer(tracer, position, node, block, case[0], self.callbacks)
                    if not env:
                        break
                    repaired = case_from(env, *case, tracer.base, self.merge)
                    if repaired == case or repaired in proposals:
                        break
                    proposals.append(repaired)
                    case = repaired
                self.pointed += POINTER_CHAIN
        log('pointers', hex(pc), len(proposals))
        self.pending.extend(proposals)
        return bool(proposals)

    def alias_seeds(self, pc, target):
        """Aim pointers read before a branch at addresses the run wrote.

        A field read again after a call keeps its value unless something
        wrote it, so an outcome that needs it changed needs the pointer to
        alias a write made in between.
        """
        if not self.mocking:
            return False
        proposals = []
        for case, lazy in self.seeds(pc, target)[:1]:
            if ('alias', case) in self.tried:
                continue
            self.tried.add(('alias', case))
            tracer = self.trace(case, lazy)
            if tracer is None:
                continue
            position = tracer.positions.get(pc, len(tracer.records))
            loads = [load for load in tracer.pointer_loads if load[0] <= position][-ALIAS_SITES:]
            for at, node, address, width in reversed(loads):
                written = []
                for when, spot in tracer.writes:
                    aligned = spot - spot % width
                    if when <= at and aligned != address and aligned not in written:
                        written.append(aligned)
                for spot in written[-ALIAS_TARGETS:]:
                    env = solve_pointer(tracer, at, node, spot, case[0], self.callbacks)
                    if env:
                        proposal = case_from(env, *case, tracer.base, self.merge)
                        if proposal != case and proposal not in proposals:
                            proposals.append(proposal)
        log('alias', hex(pc), len(proposals))
        self.pending.extend(proposals)
        return bool(proposals)

    def mock_seeds(self, pc, target):
        """Copy cases that reach a branch with callee results as inputs.

        Flips on the copies can then choose what the callees return.
        """
        if self.mock is None or not self.mocking:
            return False
        address, data = self.mock
        proposals = []
        for case, lazy in self.seeds(pc, target)[:SEEDS_PER_BRANCH]:
            args, fill, memory = case
            if any(start <= address < start + len(part) for start, part in memory):
                continue
            # The main copy replaces the callees with zero results; it runs
            # last, so its trace is flipped first. Two extra copies, outside
            # the budget, let every callee run, so that flips replace only the
            # callees whose results they change, and replace the callees with
            # what they returned in the seed, which keeps the seed's path.
            copy = lambda table: (args, fill, self.merge(memory, [(address, table + data[len(table):])]))
            main = copy(self.mock_auto * (len(data) // 4))
            if ('mock', main) in self.tried:
                continue
            if self.mock_extra < MOCK_EXTRA:
                tracer = self.trace(case, lazy)
                results = tracer.call_results[:len(data) // 4] if tracer is not None else ()
                for extra in (copy(b''.join(word.to_bytes(4, 'little') for word in results)),
                              copy(b'')):
                    if ('mock', extra) not in self.tried and extra != main:
                        self.tried.add(('mock', extra))
                        self.free.add(extra)
                        self.mock_extra += 1
                        proposals.append(extra)
            self.tried.add(('mock', main))
            proposals.append(main)
        log('mock', hex(pc), len(proposals))
        self.mocked += len(proposals)
        self.pending.extend(proposals)
        return bool(proposals)

    def combine_seeds(self, pc, key):
        """Flip several recent conditions at once before a branch whose own
        condition never depends on the inputs."""
        if not self.mocking:
            return False
        proposals = []
        used = self.combined.setdefault(pc, [0, 0])
        for case, lazy in self.seeds(pc, None)[:SEEDS_PER_BRANCH]:
            if used[0] >= COMBINE_SEEDS or used[1] >= COMBINE_PROPOSALS:
                break
            if ('combine', case) in self.tried:
                continue
            tracer = self.trace(case, lazy)
            if tracer is None or any(record[0] == key for record in tracer.records):
                continue
            self.tried.add(('combine', case))
            used[0] += 1
            position = tracer.positions.get(pc, len(tracer.records))
            recent, keys = [], set()
            for index in range(position - 1, -1, -1):
                record = tracer.records[index]
                if record[0] in keys or record[1] == 'jump':
                    continue
                keys.add(record[0])
                recent.append(index)
                if len(recent) >= COMBINE_CONDITIONS:
                    break
            recent.reverse()
            args, fill, memory = case
            for size in range(len(recent), 1, -1):
                for chosen in combinations(recent, size):
                    attempt = ('combine', case, chosen)
                    if attempt in self.tried:
                        continue
                    self.tried.add(attempt)
                    wanted = [(i, not tracer.records[i][3]) for i in chosen]
                    env = solve_joint(tracer, wanted, args, self.callbacks)
                    if env:
                        proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
                        if (proposal != case and proposal not in proposals
                                and used[1] < COMBINE_PROPOSALS):
                            proposals.append(proposal)
                            used[1] += 1
        log('combine', hex(pc), len(proposals))
        self.pending.extend(proposals)
        return bool(proposals)

    def repair_calls(self):
        while self.bad_calls:
            # A computed call or jump left supported code: when its target is
            # an unchanged input word, try known-safe functions there instead.
            case, lazy = self.bad_calls.pop(0)
            tracer = self.trace(case, lazy)
            if tracer is None:
                continue
            jumps = [record for record in tracer.records if record[1] == 'jump']
            unit = unit_of(jumps[-1][2]) if jumps else None
            log('call fix', unit, len(jumps))
            if unit is None or unit[1] != 4:
                continue
            proposals = []
            for callback in self.callbacks:
                env = {}
                assign(env, unit, callback)
                proposal = case_from(env, *case, tracer.base, self.merge)
                if proposal != case and proposal not in proposals:
                    proposals.append(proposal)
            if proposals:
                self.repairs.extend(proposals)
                return True
        return False

    def explore(self, tracer, case, pc):
        """Flip conditions decided before pc, to reach it along other paths."""
        args, fill, memory = case
        position = tracer.positions.get(pc, len(tracer.records))
        proposals, keys, stretches = [], set(), []
        flipped = self.explored.setdefault(pc, set())
        index = position
        while index > 0:
            index -= 1
            record = tracer.records[index]
            if record[0] in keys:
                continue
            keys.add(record[0])
            flipped.add(record[0])
            if record[1] == 'jump':
                # A call through a table: try the table's other entries, since
                # what the called routine returns can decide later conditions.
                # Each exploration offers entries not offered before, so
                # repeated ones reach the whole table.
                tried = self.table_tried.setdefault(record[0], set())
                for target in other_table_targets(tracer.rom, record[2], record[3], skip=tried):
                    tried.add(target)
                    env = solve_record(tracer, index, target, args, self.callbacks)
                    if env:
                        proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
                        if proposal != case and proposal not in proposals:
                            proposals.append(proposal)
                continue
            env = solve_record(tracer, index, not record[3], args, self.callbacks)
            if env:
                proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
                if proposal != case and proposal not in proposals:
                    proposals.append(proposal)
                    stretches.extend(stretched(env, tracer))
            if len(keys) >= EXPLORE_CONDITIONS or len(proposals) >= EXPLORE_PROPOSALS:
                break
        # Older conditions that no exploration of this branch flipped yet,
        # so that repeated explorations reach further back.
        deeper = 0
        while index > 0 and deeper < EXPLORE_DEEPER:
            index -= 1
            record = tracer.records[index]
            if record[0] in keys or record[0] in flipped or record[1] == 'jump':
                continue
            keys.add(record[0])
            flipped.add(record[0])
            env = solve_record(tracer, index, not record[3], args, self.callbacks)
            if env:
                proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
                if proposal != case and proposal not in proposals:
                    proposals.append(proposal)
                    deeper += 1
        for env in stretches:
            proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
            if proposal != case and proposal not in proposals:
                proposals.append(proposal)
        return proposals

    def trace(self, case, lazy):
        if case in self.traced:
            return self.traced[case]
        if len(self.traced) >= max(self.traces, 2 * self.budget):
            return None
        args, fill, memory = case
        tracer = Tracer(self.emulator, args, self.fixture)
        self.emulator.tracer = tracer
        try:
            self.run(case, lazy)
        finally:
            self.emulator.tracer = None
        tracer.base = self.base_values(tracer, args)
        self.traced[case] = tracer
        return tracer

    @staticmethod
    def base_values(tracer, args):
        base = {('r', i): args[i] for i in range(4)}
        base.update(tracer.initial)
        base[WORDS] = tuple(sorted(tracer.words))
        return base

    def propose(self, tracer, case, key, want):
        args, fill, memory = case
        indices = [i for i, record in enumerate(tracer.records)
                   if record[0] == key and record[3] != want]
        proposals = []
        log('  records', len(tracer.records), 'at key', len(indices),
            'flips', sum(1 for record in tracer.records if record[0] == key))
        for index in indices[:3]:
            env = solve_record(tracer, index, want, args, self.callbacks)
            if env:
                proposal = case_from(env, args, fill, memory, tracer.base, self.merge)
                if proposal != case and proposal not in proposals:
                    proposals.append(proposal)
        return proposals
