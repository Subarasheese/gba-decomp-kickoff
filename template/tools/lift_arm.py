"""Lift reachable ARMv4T instructions from the startup image."""
from collections import deque
from dataclasses import dataclass, field
import struct

from lift_cfg import ARGS, CONDITIONS, ControlFlowLifter
from lift_thumb import Unsupported
from verify_lift import condition_holds


CONDITION_NAMES = ('eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc',
                   'hi', 'ls', 'ge', 'lt', 'gt', 'le')
OPCODES = ('and', 'eor', 'sub', 'rsb', 'add', 'adc', 'sbc', 'rsc',
           'tst', 'teq', 'cmp', 'cmn', 'orr', 'mov', 'bic', 'mvn')
LOGICAL = {'and': '&', 'eor': '^', 'tst': '&', 'teq': '^', 'orr': '|', 'bic': '& ~'}
FLAGS = 'vczn'
FRAME, EMPTY_FRAME, LINK = 'saved-frame', 'empty-frame', 'return-link'
LOCALS, EMPTY_LOCALS = 'frame-locals', 'no-frame-locals'
WORD_MASK = 0xFFFFFFFF


def rotated_immediate(word):
    value, rotate = word & 255, ((word >> 8) & 15) * 2
    return ((value >> rotate) | (value << (32 - rotate))) & WORD_MASK


def predicate(condition):
    return CONDITIONS[CONDITION_NAMES[condition]]


def decode_veneer(rom, base, address, target):
    """Recover register constants from a Thumb-to-ARM startup veneer."""
    values, pcs, saved = {}, [], []
    for pc in range(address, address + 16, 2):
        if pc & 1 or not base <= pc <= base + len(rom) - 2:
            break
        halfword = struct.unpack_from('<H', rom, pc - base)[0]
        pcs.append(pc)
        if halfword & 0xFF00 == 0xB400:  # PUSH {low regs}
            mask = halfword & 255
            if not mask or mask & (mask - 1):
                break
            reg = mask.bit_length() - 1
            if reg >= 4:
                break
            saved.append((reg, values.get(reg)))
        elif halfword & 0xFF00 == 0xBC00:  # POP {low regs}
            mask = halfword & 255
            if not saved or not mask or mask & (mask - 1):
                break
            reg = mask.bit_length() - 1
            pushed, old = saved.pop()
            if reg != pushed:
                break
            if old is None:
                values.pop(reg, None)
            else:
                values[reg] = old
        elif halfword & 0xF800 == 0x2000:  # MOVS Rd, #imm
            dest = (halfword >> 8) & 7
            if dest >= 4:
                break
            values[dest] = halfword & 255
        elif halfword & 0xFF00 == 0x4600:  # MOV high register
            source = (halfword >> 3) & 15
            dest = (halfword & 7) | ((halfword >> 4) & 8)
            if source not in values or dest not in (0, 1, 2, 3, 12):
                break
            values[dest] = values[source]
        elif halfword & 0xF800 == 0x4800:  # LDR Rd, [PC, #imm]
            literal = ((pc + 4) & ~3) + (halfword & 255) * 4
            dest = (halfword >> 8) & 7
            if dest >= 4 or not base <= literal <= base + len(rom) - 4:
                break
            values[dest] = struct.unpack_from('<I', rom, literal - base)[0]
        elif halfword & 0xFF87 == 0x4700 and not saved and values.get((halfword >> 3) & 15) == target:
            return {'r%d' % reg: value for reg, value in values.items()}, pcs
        else:
            break
    raise Unsupported('unsupported ARM entry veneer at %#x' % address)


@dataclass
class Instruction:
    condition: int
    successors: tuple
    lines: list = field(default_factory=list)
    reads: set = field(default_factory=set)
    writes: set = field(default_factory=set)
    kills: set = field(default_factory=set)
    bit_op: tuple = ()


class ArmLifter:
    def __init__(self, image, base, entry, max_size, returns_r1, wide_callees, entry_values, stack_args,
                 indirect_tail):
        self.image, self.base, self.entry = image, base, entry
        self.end = min(entry + max_size, base + len(image))
        self.returns_r1 = returns_r1
        self.wide_callees = wide_callees
        self.entry_values = entry_values
        self.stack_args = stack_args
        self.indirect_tail = indirect_tail
        self.returns_void = False
        self.registers = set(entry_values)
        self.constants = set()
        self.calls = {}
        self.tail_sites = {}
        self.spin_sites = {}
        self.branches = {}
        self.literal_reads = {}
        self.frame = ()
        self.local_size = 0
        self.uses_mul64 = False
        self.extra_instructions = set()

    def word(self, address):
        if address % 4 or not self.base <= address <= self.base + len(self.image) - 4:
            raise Unsupported('ARM word outside startup image at %#x' % address)
        return struct.unpack_from('<I', self.image, address - self.base)[0]

    def reg(self, number):
        if number in (13, 15):
            raise Unsupported('unsupported ARM SP or PC operand')
        name = 'r%d' % number
        self.registers.add(name)
        return name

    def operand(self, word, immediate, reads):
        if immediate:
            value = rotated_immediate(word)
            self.constants.add(value)
            return '0x%Xu' % value, '%du' % (value >> 31) if word & 0xF00 else None
        src = self.reg(word & 15)
        reads.add(src)
        shift = ('lsl', 'lsr', 'asr', 'ror')[(word >> 5) & 3]
        if word & 16:
            if word & 128:
                raise Unsupported('unsupported ARM register-shift encoding')
            amount_reg = self.reg((word >> 8) & 15)
            reads.add(amount_reg)
            return ControlFlowLifter.shift(shift, src, '(%s & 255u)' % amount_reg, None)
        amount = (word >> 7) & 31
        if shift == 'ror' and not amount:
            reads.add('c')
            return '((c << 31) | (%s >> 1))' % src, '%s & 1u' % src
        if amount == 0 and shift != 'lsl':
            amount = 32
        return ControlFlowLifter.shift(shift, src, '%du' % amount, amount)

    def data_processing(self, pc, word, step):
        immediate = bool(word & (1 << 25))
        set_flags = bool(word & (1 << 20))
        opcode = OPCODES[(word >> 21) & 15]
        test = opcode in ('tst', 'teq', 'cmp', 'cmn')
        unary = opcode in ('mov', 'mvn')
        if ((test and (not set_flags or word & 0xF000))
                or (unary and word & 0xF0000)):
            raise Unsupported('unsupported ARM instruction at %#x' % pc)
        if not unary and (word >> 16) & 15 == 13:
            if not immediate or set_flags or opcode not in ('add', 'sub'):
                raise Unsupported('unsupported ARM stack pointer arithmetic')
            self.stack_arithmetic(step, opcode, (word >> 12) & 15, rotated_immediate(word))
            return
        if not unary and (word >> 16) & 15 == 15 and immediate and not set_flags and opcode in ('add', 'sub'):
            dest = self.reg((word >> 12) & 15)
            imm = rotated_immediate(word)
            target = (pc + 8 + (imm if opcode == 'add' else -imm)) & 0xFFFFFFFF
            step.writes.add(dest)
            step.lines.append('%s = 0x%Xu;' % (dest, target))
            return
        reads, writes, lines = step.reads, step.writes, step.lines
        rhs, shift_carry = self.operand(word, immediate, reads)
        if not unary:
            lhs = self.reg((word >> 16) & 15)
            reads.add(lhs)
        if not test:
            dest = self.reg((word >> 12) & 15)
            writes.add(dest)

        if opcode in LOGICAL or unary:
            expr = ('%s%s' % ('~' if opcode == 'mvn' else '', rhs) if unary else
                    '(%s %s %s)' % (lhs, LOGICAL[opcode], rhs))
            lines.append('result = %s;' % expr)
            if set_flags and shift_carry is not None:
                if not immediate and word & 16:
                    reads.add('c')
                writes.add('c')
                lines.append('c = %s;' % shift_carry)
            if not set_flags and (immediate or not word & 16 and not
                                  (word & 0xFE0 == 0x60)):
                step.bit_op = (opcode, None if unary else lhs, dest,
                               int(rhs[:-1], 16) if immediate else None, word)
        else:
            if opcode in ('rsb', 'rsc'):
                lhs, rhs = rhs, lhs
            lines.extend(('a = %s;' % lhs, 'b = %s;' % rhs))
            add = opcode in ('add', 'adc', 'cmn')
            carry = opcode in ('adc', 'sbc', 'rsc')
            if carry:
                reads.add('c')
            op = '+' if add else '-'
            extra = (' %s %s' % (op, 'c' if add else '(1u - c)')) if carry else ''
            lines.append('result = a %s b%s;' % (op, extra))
            if set_flags:
                writes.update(('c', 'v'))
                if add:
                    co = 'result < a || (c && result == a)' if carry else 'result < a'
                    vo = '(~(a ^ b) & (a ^ result)) >> 31'
                else:
                    co = 'a > b || (c && a == b)' if carry else 'a >= b'
                    vo = '((a ^ b) & (a ^ result)) >> 31'
                lines.extend(('c = %s;' % co, 'v = %s;' % vo))
        if set_flags:
            writes.update(('n', 'z'))
            lines.extend(('n = result >> 31;', 'z = result == 0u;'))
        if not test:
            lines.append('%s = result;' % dest)

    def stack_arithmetic(self, step, opcode, register, offset):
        if register != 13:
            if opcode != 'add' or offset >= self.local_size:
                raise Unsupported('ARM address outside local stack')
            dest = self.reg(register)
            step.reads.add(LOCALS)
            step.writes.add(dest)
            step.lines.append('%s = (unsigned int)frame + %du;' % (dest, offset))
        elif opcode == 'sub':
            if step.condition != 14 or self.local_size or not 0 < offset <= 0x400 or offset % 4:
                raise Unsupported('unsupported ARM local stack allocation')
            self.local_size = offset
            step.reads.add(EMPTY_LOCALS)
            if self.frame:
                step.reads.add(FRAME)
            step.kills.add(EMPTY_LOCALS)
            step.writes.add(LOCALS)
        else:
            if not offset or offset != self.local_size:
                raise Unsupported('unbalanced ARM local stack release')
            step.reads.add(LOCALS)
            step.kills.update('stack-byte-%d' % i for i in range(offset))
            step.kills.add(LOCALS)
            step.writes.add(EMPTY_LOCALS)

    def multiply(self, word, step):
        dest, addend, rhs, lhs = ((word >> shift) & 15 for shift in (16, 12, 8, 0))
        accumulate = bool(word & 0x200000)
        set_flags = bool(word & 0x100000)
        if dest == lhs or (not accumulate and addend != 0):
            raise Unsupported('unsupported ARM multiply encoding')
        result, a, b = self.reg(dest), self.reg(lhs), self.reg(rhs)
        step.reads.update((a, b))
        step.writes.add(result)
        expr = '%s * %s' % (a, b)
        if accumulate:
            extra = self.reg(addend)
            step.reads.add(extra)
            expr += ' + %s' % extra
        step.lines.append('%s = %s;' % (result, expr))
        if set_flags:
            step.writes.update(('n', 'z'))
            step.kills.add('c')
            step.lines.extend(['n = %s >> 31;' % result, 'z = %s == 0u;' % result])

    def long_multiply(self, word, step):
        rdhi, rdlo, rhs, lhs = ((word >> shift) & 15 for shift in (16, 12, 8, 0))
        signed = bool(word & (1 << 22))
        accumulate = bool(word & (1 << 21))
        set_flags = bool(word & (1 << 20))
        if rdhi == rdlo or rdhi == lhs or rdlo == lhs:
            raise Unsupported('unsupported ARM long multiply encoding')
        hi, lo, a, b = self.reg(rdhi), self.reg(rdlo), self.reg(lhs), self.reg(rhs)
        step.reads.update((a, b))
        if accumulate:
            step.reads.update((hi, lo))
        step.writes.update((hi, lo))
        self.uses_mul64 = True
        step.lines.extend([
            'm_a0 = %s & 0xFFFFu; m_a1 = %s >> 16;' % (a, a),
            'm_b0 = %s & 0xFFFFu; m_b1 = %s >> 16;' % (b, b),
            'm_p0 = m_a0 * m_b0; m_p1 = m_a0 * m_b1; m_p2 = m_a1 * m_b0; m_p3 = m_a1 * m_b1;',
            'm_mid = (m_p0 >> 16) + (m_p1 & 0xFFFFu) + (m_p2 & 0xFFFFu);',
            'm_lo = (m_p0 & 0xFFFFu) | (m_mid << 16);',
            'm_hi = m_p3 + (m_p1 >> 16) + (m_p2 >> 16) + (m_mid >> 16);',
        ])
        if signed:
            step.lines.append('if (%s >> 31) m_hi -= %s;' % (a, b))
            step.lines.append('if (%s >> 31) m_hi -= %s;' % (b, a))
        if accumulate:
            step.lines.extend([
                'm_lo += %s;' % lo,
                'm_hi += %s + (m_lo < %s);' % (hi, lo),
            ])
        step.lines.extend(['%s = m_lo;' % lo, '%s = m_hi;' % hi])
        if set_flags:
            step.writes.update(('n', 'z'))
            step.kills.update(('c', 'v'))
            step.lines.extend(['n = %s >> 31;' % hi, 'z = (%s | %s) == 0u;' % (hi, lo)])

    def relative_switch(self, pc, word, step):
        tmp_num, idx_num = (word >> 12) & 15, word & 15
        tmp, idx = self.reg(tmp_num), self.reg(idx_num)
        table_base = pc + 8
        add_base = pc + 12
        entries = []
        table_pc = table_base
        min_target = self.end
        while table_pc < min_target:
            off = self.word(table_pc)
            if off & 0x80000000:
                break
            target = (add_base + off) & 0xFFFFFFFF
            if target % 4 or not (table_pc + 4 <= target < self.end):
                break
            entries.append((off, target))
            if target < min_target:
                min_target = target
            table_pc += 4
        if not entries:
            raise Unsupported('unsupported ARM PC-relative switch table')
        step.reads.add(idx)
        step.writes.add(tmp)
        step.lines.append('%s = *(volatile unsigned int *)(0x%Xu + (%s << 2));' % (tmp, table_base, idx))
        for off, target in entries[:-1]:
            step.lines.append('if (%s == 0x%Xu) goto L_%08X;' % (tmp, off, target))
        step.lines.append('goto L_%08X;' % entries[-1][1])
        step.successors = tuple(dict.fromkeys(target for _, target in entries))
        self.extra_instructions.add(pc + 4)

    def memory(self, pc, word, step):
        register_offset = bool(word & (1 << 25))
        before, up, byte, update, load = (bool(word & (1 << bit)) for bit in range(24, 19, -1))
        base_number, data_number = (word >> 16) & 15, (word >> 12) & 15
        if base_number == 15:
            if not (load and before and not update and not byte):
                raise Unsupported('unsupported ARM PC-relative memory operand')
            if register_offset:
                if word & 16:
                    raise Unsupported('unsupported ARM memory addressing mode')
                off_expr = self.operand(word, False, step.reads)[0]
                dest = self.reg(data_number)
                step.writes.add(dest)
                op = '+' if up else '-'
                step.lines.append('%s = *(volatile unsigned int *)(0x%Xu %s %s);' % (dest, pc + 8, op, off_expr))
                return
            offset = word & 4095
            literal = pc + 8 + (offset if up else -offset)
            value = self.word(literal)
            self.literal_reads[pc] = literal
            dest = self.reg(data_number)
            self.constants.add(value)
            step.writes.add(dest)
            step.lines.append('%s = 0x%Xu;' % (dest, value))
            return
        if register_offset and word & 16:
            raise Unsupported('unsupported ARM memory addressing mode')
        offset = self.operand(word, False, step.reads)[0] if register_offset else word & 4095
        self.transfer(word, step, 'unsigned char' if byte else 'unsigned int', offset)

    def halfword_memory(self, word, step):
        kind, immediate = (word >> 5) & 3, bool(word & (1 << 22))
        load = bool(word & (1 << 20))
        if not kind or (not load and kind != 1) or (not immediate and word & 0xF00):
            raise Unsupported('unsupported ARM halfword or signed transfer')
        if immediate:
            offset = ((word >> 4) & 0xF0) | (word & 15)
        else:
            offset = self.reg(word & 15)
            step.reads.add(offset)
        self.transfer(word, step, ('unsigned short', 'signed char', 'signed short')[kind - 1], offset)

    def transfer(self, word, step, ctype, offset):
        before, up, update, load = (bool(word & (1 << bit)) for bit in (24, 23, 21, 20))
        base_number, data_number = (word >> 16) & 15, (word >> 12) & 15
        if not before and update:
            raise Unsupported('unsupported ARM unprivileged memory transfer')
        if (update or not before) and base_number == data_number:
            raise Unsupported('ARM memory writeback aliases transfer register')
        if base_number == 13:
            self.stack_transfer(step, ctype, offset, before, up, update, load, data_number)
            return
        if isinstance(offset, int):
            offset = '%du' % offset
        base, dest = self.reg(base_number), self.reg(data_number)
        step.reads.add(base)
        adjusted = '(%s %s %s)' % (base, '+' if up else '-', offset)
        if update or not before:
            step.lines.append('address_tmp = %s;' % adjusted)
            adjusted = 'address_tmp'
        address = adjusted if before else base
        memory = '*(volatile %s *)%s' % (ctype, address)
        if load:
            step.writes.add(dest)
            step.lines.append('%s = %s;' % (dest, memory))
        else:
            step.reads.add(dest)
            step.lines.append('%s = %s;' % (memory, dest))
        if update or not before:
            step.writes.add(base)
            step.lines.append('%s = %s;' % (base, adjusted))

    def stack_transfer(self, step, ctype, offset, before, up, update, load, register):
        width = 1 if ctype.endswith('char') else 2 if ctype.endswith('short') else 4
        if not isinstance(offset, int) or not before or not up or update or offset % width:
            raise Unsupported('unsupported ARM local stack transfer')
        reg = self.reg(register)
        if self.frame:
            step.reads.add(FRAME)
        step.reads.add(LOCALS if self.local_size else EMPTY_LOCALS)
        if offset + width > self.local_size:
            arg_offset = offset - self.local_size - 4 * len(self.frame)
            if load and width == 4 and 0 <= arg_offset < 4 * self.stack_args:
                step.writes.add(reg)
                step.lines.append('%s = arg%d;' % (reg, 5 + arg_offset // 4))
                return
            raise Unsupported('unsupported ARM local stack transfer')
        slots = {'stack-byte-%d' % i for i in range(offset, offset + width)}
        memory = '*(volatile %s *)((unsigned int)frame + %du)' % (ctype, offset)
        if load:
            step.reads.update(slots)
            step.writes.add(reg)
            step.lines.append('%s = %s;' % (reg, memory))
        else:
            step.reads.add(reg)
            step.writes.update(slots)
            step.lines.append('%s = %s;' % (memory, reg))

    def block_memory(self, word, step, registers):
        before, up, special, update, load = (bool(word & (1 << bit)) for bit in range(24, 19, -1))
        base_number = (word >> 16) & 15
        if special or not registers or (update and base_number in registers):
            raise Unsupported('unsupported ARM block transfer')
        base = self.reg(base_number)
        step.reads.add(base)
        step.lines.append('address_tmp = %s;' % base)
        start = 4 * (int(before) if up else -(len(registers) - 1 + int(before)))
        for index, register in enumerate(registers):
            reg = self.reg(register)
            delta = start + 4 * index
            address = '(address_tmp %s %du)' % ('+' if delta >= 0 else '-', abs(delta))
            memory = '*(volatile unsigned int *)%s' % address
            if load:
                step.writes.add(reg)
                step.lines.append('%s = %s;' % (reg, memory))
            else:
                step.reads.add(reg)
                step.lines.append('%s = %s;' % (memory, reg))
        if update:
            step.writes.add(base)
            step.lines.append('%s = address_tmp %s %du;' % (base, '+' if up else '-', 4 * len(registers)))

    def frame_access(self, pc, word, step, registers):
        mode = (word >> 16) & 0xFFF
        if (mode == 0x92D and pc == self.entry and step.condition == 14
                and registers and all(r <= 11 or r == 14 for r in registers)):
            self.frame = registers
            step.writes.add(FRAME)
            step.kills.add(EMPTY_FRAME)
            step.reads.update('r%d' % r for r in registers if r < 4)
            step.lines.extend('saved_r%d = r%d;' % (r, r) for r in registers if r < 4)
            return
        if mode == 0x89D and self.local_size and registers:
            for index, reg in enumerate(registers):
                self.stack_transfer(step, 'unsigned int', 4 * index, True, True, False, True, reg)
            return
        if not self.frame or not registers or (mode, registers) not in (
                (0x8BD, self.frame), (0x89D, self.frame[:len(registers)])):
            raise Unsupported('unsupported ARM register-list transfer')
        step.reads.add(FRAME)
        step.reads.add(EMPTY_LOCALS)
        if mode == 0x8BD:
            step.kills.add(FRAME)
            step.writes.add(EMPTY_FRAME)
        for r in registers:
            if r < 4:
                step.writes.add('r%d' % r)
                step.lines.append('r%d = saved_r%d;' % (r, r))
            elif r == 14:
                step.writes.add(LINK)
                step.kills.add('r14')
            else:
                step.kills.add('r%d' % r)

    def decode(self, pc):
        word = self.word(pc)
        condition = word >> 28
        step = Instruction(condition, (pc + 4,))
        if condition == 15:
            raise Unsupported('invalid ARM condition')
        if word & 0x0FFFFFFF == 0x012FFF1E:  # BX LR, including conditional returns
            step.reads.update((LINK, EMPTY_FRAME, EMPTY_LOCALS, 'r0'))
            if self.returns_r1:
                step.reads.add('r1')
            ret = '((unsigned long long)r1 << 32) | r0' if self.returns_r1 else 'r0'
            step.lines.append('return %s;' % ret)
            step.successors = ()
        elif word == 0xE1A0000E and pc + 4 < self.base + len(self.image) and self.word(pc + 4) == 0xE12FFF10:
            # MOV R0, LR followed by BX R0: void interworking return.
            step.reads.add(LINK)
        elif word == 0xE12FFF10 and pc - 4 >= self.entry and self.word(pc - 4) == 0xE1A0000E:
            self.returns_void = True
            step.reads.update((LINK, EMPTY_FRAME, EMPTY_LOCALS))
            step.lines.append('return;')
            step.successors = ()
        elif word & 0x0FFFFFF0 == 0x012FFF10:
            if not self.indirect_tail or condition != 14 or (word & 15) >= 13:
                raise Unsupported('unknown ARM indirect jump ABI')
            reg = word & 15
            target = self.reg(reg)
            self.tail_sites[pc] = reg
            step.reads.update(ARGS | {target, LINK, EMPTY_FRAME, EMPTY_LOCALS})
            step.lines.append('return ((unsigned int (*)(unsigned int, unsigned int, unsigned int, '
                              'unsigned int))%s)(r0, r1, r2, r3);' % target)
            step.successors = ()
        elif word & 0x0E000000 == 0x0A000000:
            offset = (word & 0xFFFFFF) << 2
            target = pc + 8 + (offset - 0x04000000 if offset & 0x02000000 else offset)
            if word & (1 << 24):
                if target not in self.wide_callees or condition != 14:
                    raise Unsupported('unknown ARM call ABI')
                self.calls[pc] = target
                step.reads.update(self.wide_callees[target])
                step.writes.update(('r0', 'r1'))
                step.kills.update((LINK, 'r2', 'r3', 'r12', 'r14', *FLAGS))
                name = 'func_%08X' % target
                step.lines.extend(('call_result = %s(%s);' % (name, ', '.join(self.wide_callees[target])),
                                   'r0 = (unsigned int)call_result;',
                                   'r1 = (unsigned int)(call_result >> 32);'))
            else:
                step.successors = (target,)
                if target == pc:
                    self.spin_sites[pc] = condition
                    step.lines.append('for (;;) {}')
                else:
                    step.lines.append('goto L_%08X;' % target)
                if condition < 14:
                    self.branches[pc] = (target, pc + 4)
        elif word & 0x0E000000 == 0x08000000:
            registers = tuple(r for r in range(16) if word & (1 << r))
            if (word >> 16) & 15 == 13:
                self.frame_access(pc, word, step, registers)
            else:
                self.block_memory(word, step, registers)
        elif (word & 0xFFFF0FF0 == 0xE79F0100 and pc + 4 <= self.end - 4
              and self.word(pc + 4) == (0xE08FF000 | ((word >> 12) & 15))):
            self.relative_switch(pc, word, step)
        elif word & 0x0C000000 == 0x04000000:
            self.memory(pc, word, step)
        elif word & 0x0FC000F0 == 0x00000090:
            self.multiply(word, step)
        elif word & 0x0F8000F0 == 0x00800090:
            self.long_multiply(word, step)
        elif word & 0x0E000090 == 0x00000090:
            self.halfword_memory(word, step)
        elif not word & 0x0C000000:
            self.data_processing(pc, word, step)
        else:
            raise Unsupported('unsupported ARM instruction')
        if 'r14' in step.writes:
            step.kills.add(LINK)
        return step

    def discover(self):
        graph = {}
        pending = [self.entry]
        while pending:
            pc = pending.pop()
            if pc in graph:
                continue
            if not self.entry <= pc <= self.end - 4 or pc % 4:
                raise Unsupported('ARM control flow outside function bound at %#x' % pc)
            try:
                step = self.decode(pc)
            except Unsupported as exc:
                raise Unsupported('%s at %#x' % (exc, pc)) from exc
            graph[pc] = step
            pending.extend(step.successors)
            if step.condition < 14:
                pending.append(pc + 4)
        return graph

    def fixed_mov_flags(self, graph):
        if not self.entry_values:
            return {}
        shifts = {}
        for pc in graph:
            word = self.word(pc)
            if word & 0x0FFF0070 == 0x01B00000:  # MOVS Rd, Rm, LSL #imm
                shifts[pc] = 'r%d' % ((word >> 12) & 15), 'r%d' % (word & 15), (word >> 7) & 31
        # A self shift of a veneer value remains invariant if its result is
        # still the same value. Any other write or clobber invalidates it.
        stable = dict(self.entry_values)
        for pc, step in graph.items():
            for reg in step.kills | step.writes:
                if reg not in stable:
                    continue
                dest, source, amount = shifts.get(pc, (None, None, 0))
                if (reg in step.kills or dest != reg or source != reg
                        or (stable[reg] << amount) & 0xFFFFFFFF != stable[reg]):
                    del stable[reg]
        result = {}
        for pc, (_, source, amount) in shifts.items():
            if source in stable and {'n', 'z'} <= graph[pc].writes:
                value = stable[source]
                shifted = (value << amount) & 0xFFFFFFFF
                mask, flags = 12, ((shifted >> 31) << 3) | (int(shifted == 0) << 2)
                if amount:
                    mask |= 2
                    flags |= ((value >> (32 - amount)) & 1) << 1
                result[pc] = mask, flags
        return result

    def demanded_reads(self, step, after):
        if not step.bit_op:
            return {reg: WORD_MASK for reg in step.reads}
        opcode, lhs, dest, constant, word = step.bit_op
        needed = after.get(dest, 0)
        if lhs:
            mask = needed
            if constant is not None:
                if opcode == 'and':
                    mask &= constant
                elif opcode in ('bic', 'orr'):
                    mask &= ~constant
            inputs = {lhs: mask}
        else:
            inputs = {}
        if constant is None:
            src = 'r%d' % (word & 15)
            kind, amount = (word >> 5) & 3, (word >> 7) & 31
            if kind == 0:
                mask = needed >> amount
            elif kind in (1, 2):
                amount = amount or 32
                mask = (needed << amount) & WORD_MASK
                if kind == 2 and needed >> (32 - amount):
                    mask |= 1 << 31
            else:
                mask = ((needed << amount) | (needed >> (32 - amount))) & WORD_MASK
            inputs[src] = inputs.get(src, 0) | mask
        return {reg: mask for reg, mask in inputs.items() if mask}

    def live_reads(self, graph):
        # Pure mask and shift operations can consume dead bits of an incoming
        # register. Treat every other read as observable and merge demands
        # across all paths before allowing an undefined value in such an op.
        live = {pc: {} for pc in graph}
        reads = {}
        changed = True
        while changed:
            changed = False
            for pc in sorted(graph, reverse=True):
                step = graph[pc]
                after = {}
                for target in step.successors:
                    for reg, mask in live[target].items():
                        after[reg] = after.get(reg, 0) | mask
                reads[pc] = self.demanded_reads(step, after)
                before = {reg: mask for reg, mask in after.items()
                          if reg not in step.writes and reg not in step.kills}
                for reg, mask in reads[pc].items():
                    before[reg] = before.get(reg, 0) | mask
                if step.condition < 14:
                    for reg, mask in live[pc + 4].items():
                        before[reg] = before.get(reg, 0) | mask
                if before != live[pc]:
                    live[pc] = before
                    changed = True
        inputs = (live[self.entry].keys() & ARGS) - self.entry_values.keys()
        return reads, tuple(sorted(inputs))

    def check_definitions(self, graph, reads):
        # Partition by NZCV so complementary predicates can establish definitions.
        defined_at_entry = ARGS | {LINK, EMPTY_FRAME, EMPTY_LOCALS} | self.entry_values.keys()
        known = {self.entry: {f: (defined_at_entry, None) for f in range(16)}}
        pending = deque((self.entry, f) for f in range(16))
        fixed_flags = self.fixed_mov_flags(graph)
        dead_inputs = set()
        outcomes = {pc: set() for pc, step in graph.items() if step.condition < 14}
        compares = {}
        for pc in graph:
            word = self.word(pc)
            if word & 0x0FF0F000 == 0x03500000:  # CMP Rn, #imm
                compares[pc] = ('r%d' % ((word >> 16) & 15), rotated_immediate(word))
        while pending:
            pc, flags = pending.popleft()
            step = graph[pc]
            defined, previous_compare = known[pc][flags]
            condition = step.condition
            if condition < 14 and (set(predicate(condition)) & set(FLAGS)) - defined:
                raise Unsupported('undefined ARM predicate flags at %#x' % pc)
            executed = condition == 14 or condition_holds(condition, flags << 28)
            if condition < 14:
                outcomes[pc].add(executed)
            if executed:
                missing = step.reads - defined
                if missing & reads[pc].keys():
                    names = ', '.join(sorted(missing & reads[pc].keys()))
                    raise Unsupported('undefined ARM %s at %#x' % (names, pc))
                dead_inputs.update(missing - ARGS)
                after = (defined - step.kills) | step.writes
                successors = step.successors
                flag_mask = sum(1 << bit for bit, flag in enumerate(FLAGS)
                                if flag in step.writes or flag in step.kills)
                fixed_mask, fixed_value = fixed_flags.get(pc, (0, 0))
                compare = compares.get(pc)
                if compare is not None and compare == previous_compare:
                    # Repeating the comparison with the same register value
                    # preserves all four arithmetic flags.
                    flag_mask = 0
                elif not flag_mask and previous_compare and previous_compare[0] not in step.writes | step.kills:
                    compare = previous_compare
            else:
                after, successors, flag_mask = defined, (pc + 4,), 0
                fixed_mask, fixed_value = 0, 0
                compare = previous_compare
            for target in successors:
                # The first instruction may save the incoming return address once.
                if target == self.entry and self.frame:
                    raise Unsupported('branch into ARM frame prologue')
                states = known.setdefault(target, {})
                for new_flags in range(16):
                    if (new_flags ^ flags) & ~flag_mask or new_flags & fixed_mask != fixed_value:
                        continue
                    old = states.get(new_flags)
                    merged = ((after, compare) if old is None else
                              (after & old[0], compare if compare == old[1] else None))
                    if merged != old:
                        states[new_flags] = merged
                        pending.append((target, new_flags))
        return outcomes, dead_inputs

    def lift(self):
        graph = self.discover()
        if not any(not step.successors for step in graph.values()):
            raise Unsupported('no ARM return within function bound')
        reads, entry_args = self.live_reads(graph)
        outcomes, dead_inputs = self.check_definitions(graph, reads)
        targets = {target for pc, step in graph.items() for target in step.successors
                   if target != pc + 4 or step.lines and step.lines[-1].startswith('goto ')}
        callees = {'func_%08X' % addr: hex(addr) for addr in self.calls.values()}
        body, predicates = [], {}
        for pc, step in sorted(graph.items()):
            if pc in targets:
                body.append('L_%08X: ;' % pc)
            if step.condition < 14:
                if pc not in self.branches:
                    predicates[pc] = step.condition
                body.append('if (%s) {' % predicate(step.condition))
                body.extend('    ' + line for line in step.lines)
                body.append('}')
            else:
                body.extend(step.lines)
        locals_ = (sorted(self.registers - ARGS) + ['a', 'b', 'result', 'n', 'z', 'c', 'v', 'address_tmp']
                   + ['saved_r%d' % r for r in self.frame if r < 4])
        ctype = 'void' if self.returns_void else ('unsigned long long' if self.returns_r1 else 'unsigned int')
        declarations = ['extern unsigned long long func_%08X(%s);' % (
            addr, ', '.join('unsigned int' for _ in self.wide_callees[addr]))
                        for addr in sorted(set(self.calls.values()))]
        arguments = ['unsigned int r%d' % r for r in range(4)]
        arguments.extend('unsigned int arg%d' % i for i in range(5, 5 + self.stack_args))
        header = [*declarations, '%s func(%s)' % (ctype, ', '.join(arguments)), '{',
                  *('    unsigned int %s%s;' % (name, ' = 0u' if name in dead_inputs else '')
                    for name in locals_),
                  *(['    unsigned long long call_result;'] if self.calls else []),
                  *(['    unsigned int m_a0, m_a1, m_b0, m_b1, m_p0, m_p1, m_p2, m_p3, m_mid, m_lo, m_hi;']
                    if self.uses_mul64 else [])]
        local_frame = None
        verification_header = header
        if self.local_size:
            local_frame = (4 * len(self.frame) + self.local_size, self.local_size)
            header.append('    volatile unsigned int frame[%d];' % (self.local_size // 4))
            verification_header = ['extern void lift_verify_frame(unsigned int);', *header,
                                   '    lift_verify_frame((unsigned int)frame);']
        footer = [*('    %s = 0x%Xu;' % item for item in sorted(self.entry_values.items())),
                  *('    ' + line for line in body), '}', '']
        return {'c': '\n'.join(header + footer), 'verification_c': '\n'.join(verification_header + footer),
                'size': max(graph) + 4 - self.entry, 'symbols': {},
                'callees': callees, 'instructions': sorted(set(graph) | self.extra_instructions), 'returns_value': not self.returns_void,
                'returns_r1': self.returns_r1, 'local_frame': local_frame, 'constants': self.constants,
                'stack_args': self.stack_args, 'entry_args': entry_args,
                'tail_sites': self.tail_sites, 'spin_sites': self.spin_sites,
                'call_sites': self.calls, 'call_args': {a: self.wide_callees[a] for a in self.calls.values()},
                'branches': self.branches, 'thumb': False, 'predicates': predicates,
                'branch_outcomes': {pc: tuple(target for taken, target in zip((True, False), targets)
                                              if taken in outcomes[pc])
                                    for pc, targets in self.branches.items()},
                'predicate_outcomes': {pc: outcomes[pc] for pc in predicates},
                'literal_reads': self.literal_reads}


def lift_arm(image, base, entry, max_size, returns_r1=False, wide_callees=None,
             entry_veneer=None, rom=None, rom_base=None, stack_args=0, indirect_tail=False):
    if entry % 4 or not base <= entry < base + len(image):
        raise Unsupported('invalid ARM entry')
    if not 0 <= stack_args <= 16:
        raise Unsupported('invalid ARM stack argument count')
    if indirect_tail and (returns_r1 or stack_args):
        raise Unsupported('unsupported ARM indirect tail call ABI')
    values, prefix = ({}, []) if entry_veneer is None else decode_veneer(
        rom, rom_base, entry_veneer, entry)
    lifted = ArmLifter(image, base, entry, max_size, returns_r1, wide_callees or {}, values,
                      stack_args, indirect_tail).lift()
    if prefix:
        lifted.update(original_entry=entry_veneer, thumb=True, entry_prefix=prefix)
    return lifted
