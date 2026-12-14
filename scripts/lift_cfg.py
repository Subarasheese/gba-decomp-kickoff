#!/usr/bin/env python3
"""Lift reachable ARMv4T Thumb instructions into register-based C."""
import argparse
from collections import defaultdict, deque
from functools import lru_cache, partial
import json
import operator
import os
import struct

from capstone import arm_const

from dead_edges import prove_dead
from lift_thumb import Lifter, Unsupported, LOADS, STORES, is_armv4t_thumb


class UndefinedInputs(Unsupported):
    def __init__(self, pc, missing, state):
        super().__init__('undefined %s at %#x' % (', '.join(sorted(missing)), pc))
        self.pc, self.missing, self.state = pc, set(missing), set(state)
from verify_lift import (DispatchLoad, MaskedLoad, ObservedLoad, PairedLoad,
                          apply_comparison_operations, comparison_inputs, condition_holds)


ARGS = {'r0', 'r1', 'r2', 'r3'}
CALL_CLOBBERS = {'r1', 'r2', 'r3', 'r12'}
SAVED_REGS = {'r4', 'r5', 'r6', 'r7', 'r8', 'r9', 'r10', 'r11'}
# Registers a call may change: r0-r3, r12 and lr.
CALL_CLOBBERED_IDS = frozenset((arm_const.ARM_REG_R0, arm_const.ARM_REG_R1, arm_const.ARM_REG_R2,
                                arm_const.ARM_REG_R3, arm_const.ARM_REG_R12, arm_const.ARM_REG_LR))
REGS = {'r%d' % n for n in range(13)}
REG_ALIASES = {'sb': 'r9', 'sl': 'r10', 'fp': 'r11', 'ip': 'r12'}
FLAGS = {'n', 'z', 'c', 'v'}
CONDITIONS = {
    'eq': 'z', 'ne': '!z', 'hs': 'c', 'cs': 'c', 'lo': '!c', 'cc': '!c',
    'mi': 'n', 'pl': '!n', 'vs': 'v', 'vc': '!v', 'hi': 'c && !z',
    'ls': '!c || z', 'ge': 'n == v', 'lt': 'n != v',
    'gt': '!z && n == v', 'le': 'z || n != v',
}
THUMB_CONDITIONS = ('eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc',
                    'hi', 'ls', 'ge', 'lt', 'gt', 'le')
CONDITION_FLAGS = {
    'b' + name: sum(1 << flags for flags in range(16) if condition_holds(cond, flags << 28))
    for cond, name in enumerate(THUMB_CONDITIONS)
}
CONDITION_FLAGS.update(bcs=CONDITION_FLAGS['bhs'], bcc=CONDITION_FLAGS['blo'])
ALL_FLAG_STATES = (1 << 16) - 1
MAX_REGISTER_VALUES = 64
FLAG_NEUTRAL_THUMB = LOADS.keys() | STORES.keys() | {
    'add', 'adr', 'b', 'ldm', 'ldmia', 'mov', 'nop', 'pop', 'push', 'stm', 'stmia', 'sub',
}
FLAG_PRESERVE_CV_THUMB = {'ands', 'eors', 'movs', 'orrs', 'tst'}
THUMB_SHIFTS = {'asrs', 'lsls', 'lsrs'}
FLAG_RESULT_THUMB = FLAG_PRESERVE_CV_THUMB | THUMB_SHIFTS | {'adds', 'subs'}
WORD_MASK = 0xFFFFFFFF
BIT_OPERATIONS = {'orrs', 'ands', 'bics', 'eors', 'lsls', 'lsrs'}
SIGN_BIT = 0x80000000


# Joins may bound disjoint register values by their hull for a target's first
# visits. Later visits keep only exact joins, so loops still converge.
HULL_VISITS = 4
# Separate states kept per address before joining (path sensitivity).
PATH_STATES = 32


class KnownBits(tuple):
    """Bits of an unbounded register value known to be one or zero."""
    __slots__ = ()

    def __new__(cls, ones, zeros):
        return super().__new__(cls, (ones & WORD_MASK, zeros & WORD_MASK & ~ones))

    @property
    def ones(self):
        return self[0]

    @property
    def zeros(self):
        return self[1]


def known_bits(value):
    """The known bits of a register's possible values, or None."""
    if isinstance(value, KnownBits):
        return value
    if isinstance(value, frozenset) and value:
        ones, zeros = WORD_MASK, WORD_MASK
        for item in value:
            ones &= item
            zeros &= ~item
        return KnownBits(ones, zeros)
    if isinstance(value, range) and value:
        high = (value.stop - 1).bit_length()
        return KnownBits(0, WORD_MASK & ~((1 << high) - 1))
    return None


def bits_value(ones, zeros):
    """A register value from known bits: exact, partly known or unknown."""
    bits = KnownBits(ones, zeros)
    if bits.ones | bits.zeros == WORD_MASK:
        return frozenset((bits.ones,))
    return bits if bits.ones or bits.zeros else None


def value_hull(*values):
    """The smallest unit-step range holding every value of each set or range."""
    lows, highs = [], []
    for item in values:
        lows.append(item[0] if isinstance(item, range) else min(item))
        highs.append(item[-1] if isinstance(item, range) else max(item))
    return range(min(lows), max(highs) + 1)


def swapped_compare_flags(states):
    """NZCV states of CMP b, a given the possible states of CMP a, b."""
    result = 0
    for state in range(16):
        if not states >> state & 1:
            continue
        n, z, c, v = state >> 3 & 1, state >> 2 & 1, state >> 1 & 1, state & 1
        if z:
            result |= 1 << 0b0110
            continue
        # a != b: b >= a unsigned iff a < b, and b < a signed iff a > b.
        less = n == v
        for n2 in (0, 1):
            for v2 in (0, 1):
                if (n2 != v2) == less:
                    result |= 1 << (n2 << 3 | (1 - c) << 1 | v2)
    return result


def arithmetic_shift_right(value, amount):
    signed = value - (WORD_MASK + 1) if value & SIGN_BIT else value
    return signed >> min(amount, 31)


CONSTANT_THUMB_OPERATIONS = {
    'add': operator.add, 'adds': operator.add,
    'sub': operator.sub, 'subs': operator.sub,
    'ands': operator.and_, 'orrs': operator.or_, 'eors': operator.xor,
    'asrs': arithmetic_shift_right, 'lsls': operator.lshift, 'lsrs': operator.rshift,
}
BINOPS = {
    'add': '+', 'sub': '-', 'and': '&', 'orr': '|', 'eor': '^',
    'bic': '& ~', 'mul': '*',
}
WIDTH = {'unsigned char': 1, 'signed char': 1, 'unsigned short': 2, 'short': 2,
         'unsigned int': 4}
STACK_ARG_TYPES = {1: 'unsigned char', 2: 'unsigned short', 4: 'unsigned int'}
BIOS_DIV = '''static unsigned int bios_div(int num, int den)
{
    register int r0 __asm__("r0") = num;
    register int r1 __asm__("r1") = den;
    __asm__ volatile ("swi 6" : "+r" (r0), "+r" (r1) :: "r3");
    return (unsigned int)r0;
}
'''

BIOS_ARCTAN2 = '''static unsigned int bios_arctan2(int x, int y)
{
    register int r0 __asm__("r0") = x;
    register int r1 __asm__("r1") = y;
    __asm__ volatile ("swi 10" : "+r" (r0), "+r" (r1) :: "r3");
    return (unsigned int)r0;
}
'''

BIOS_SQRT = '''static unsigned int bios_sqrt(unsigned int value)
{
    unsigned int root = 0;
    unsigned int bit;
    for (bit = 0x8000u; bit; bit >>= 1) {
        unsigned int trial = root | bit;
        if (trial * trial <= value)
            root = trial;
    }
    return root;
}
'''

BIOS_CPU_SET = '''static unsigned int bios_cpu_set(unsigned int src, unsigned int dst,
                                unsigned int control, unsigned int fast)
{
    unsigned int count = control & 0x1FFFFFu;
    unsigned int fill = control & 0x01000000u;
    unsigned int i;
    unsigned int value = 0;
    if (!count || !(src & 0x0E000000u) || !((src + count * 4u) & 0x0E000000u))
        return src;
    if (fast) {
        volatile unsigned int *from = (volatile unsigned int *)(src & ~3u);
        volatile unsigned int *to = (volatile unsigned int *)(dst & ~3u);
        unsigned int words[8];
        unsigned int block;
        count = (count + 7u) & ~7u;
        if (fill) {
            unsigned int shift = (src & 3u) * 8u;
            value = *from;
            if (shift)
                value = (value >> shift) | (value << (32u - shift));
        }
        for (block = 0; block < count; block += 8) {
            if (!fill) {
                for (i = 0; i < 8; ++i)
                    words[i] = from[block + i];
            }
            for (i = 0; i < 8; ++i)
                to[block + i] = fill ? value : words[i];
        }
        return fill ? src : src + count * 4u;
    }
    if (control & 0x04000000u) {
        volatile unsigned int *from = (volatile unsigned int *)(src & ~3u);
        volatile unsigned int *to = (volatile unsigned int *)(dst & ~3u);
        if (fill)
            value = *from;
        for (i = 0; i < count; ++i)
            to[i] = fill ? value : from[i];
        return src + (fill ? 4u : count * 4u);
    }
    {
        volatile unsigned short *from = (volatile unsigned short *)src;
        volatile unsigned short *to = (volatile unsigned short *)dst;
        if (fill)
            value = *from;
        for (i = 0; i < count; ++i)
            to[i] = fill ? value : from[i];
    }
    return src;
}
'''

BIOS_SOFT_RESET = '''static void bios_soft_reset(void)
{
    __asm__ volatile ("swi 0" ::: "r0", "r1", "r2", "r3");
}
'''

BIOS_STOP = '''static void bios_stop(void)
{
    __asm__ volatile ("swi 3" ::: "r0", "r1", "r2", "r3");
}
'''

BIOS_VBLANK_WAIT = '''static void bios_vblank_wait(void)
{
    __asm__ volatile ("swi 5" ::: "r0", "r1", "r2", "r3");
}
'''

BIOS_SOUND_BIAS = '''static void bios_sound_bias(unsigned int level)
{
    register unsigned int r0 __asm__("r0") = level;
    __asm__ volatile ("swi 0x19" : "+r" (r0) :: "r1", "r2", "r3");
}
'''

BIOS_BG_AFFINE = '''static void bios_bg_affine_set(unsigned int src, unsigned int dst, unsigned int count)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    register unsigned int r2 __asm__("r2") = count;
    __asm__ volatile ("swi 0xe" : "+r" (r0), "+r" (r1), "+r" (r2) :: "r3");
}
'''

BIOS_UNCOMP = {
    0x11: '''static void bios_lz77_wram(unsigned int src, unsigned int dst)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    __asm__ volatile ("swi 0x11" : "+r" (r0), "+r" (r1) :: "r2", "r3");
}
''',
    0x12: '''static void bios_lz77_vram(unsigned int src, unsigned int dst)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    __asm__ volatile ("swi 0x12" : "+r" (r0), "+r" (r1) :: "r2", "r3");
}
''',
    0x13: '''static void bios_huff_uncomp(unsigned int src, unsigned int dst)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    __asm__ volatile ("swi 0x13" : "+r" (r0), "+r" (r1) :: "r2", "r3");
}
''',
    0x14: '''static void bios_rl_wram(unsigned int src, unsigned int dst)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    __asm__ volatile ("swi 0x14" : "+r" (r0), "+r" (r1) :: "r2", "r3");
}
''',
    0x15: '''static void bios_rl_vram(unsigned int src, unsigned int dst)
{
    register unsigned int r0 __asm__("r0") = src;
    register unsigned int r1 __asm__("r1") = dst;
    __asm__ volatile ("swi 0x15" : "+r" (r0), "+r" (r1) :: "r2", "r3");
}
''',
}

BIOS_UNCOMP_NAMES = {
    0x11: 'bios_lz77_wram',
    0x12: 'bios_lz77_vram',
    0x13: 'bios_huff_uncomp',
    0x14: 'bios_rl_wram',
    0x15: 'bios_rl_vram',
}


class ArmInsn:
    """Minimal Capstone-like wrapper for an inline ARM instruction inside Thumb."""
    def __init__(self, address, size=4):
        self.address = address
        self.size = size
        self.mnemonic = 'arm'
        self.operands = ()
        self.op_str = ''

    def regs_access(self):
        return (), ()

    def reg_name(self, reg):
        return ''


class Step:
    def __init__(self, insn, successors):
        self.insn = insn
        self.successors = successors
        self.long_branch = False
        self.arm_step = None
        self.arm_sp_load = None
        self.inline_arm_enter = False
        self.redzone = None
        self.lines = []
        self.reads = set()
        self.writes = set()
        self.flag_lines = {}
        self.flag_preserves = set()
        self.before_flags = []
        self.kills = set()
        self.copies = {}
        self.call_target = None
        self.call_args = ()
        self.stack_argument_reads = {}
        self.wide_call = False
        self.call_clobbers = None
        self.required_args = None
        self.dispatch = None
        self.dispatch_indices = None
        self.indirect_register = None
        self.link_setup = None


class ControlFlowLifter(Lifter):
    branch_states = None

    def __init__(self, rom, base, wide_callees=None, indirect_thunks=None, max_size=1024,
                 stack_args=None, stack_call_widths=None, void_callees=(), callback_arities=None,
                 infer_thunk_arity=False, noreturn_funcs=(), uninit_zero=None, preserve_ip_sites=(),
                 long_branches=None):
        super().__init__(rom, base)
        # The whole image, for proofs that read data tables past the code
        # the lifter decodes; callers that have it set this.
        self.image = rom
        self.wide_callees = wide_callees or {}
        self.indirect_thunks = indirect_thunks or {}
        self.max_size = max_size
        self.stack_args = stack_args or {}
        self.stack_call_widths = stack_call_widths or {}
        self.void_callees = set(void_callees)
        self.callback_arities = callback_arities or {}
        self.infer_thunk_arity = infer_thunk_arity
        self.noreturn_funcs = set(noreturn_funcs)
        self.uninit_zero = {a: set(regs) for a, regs in (uninit_zero or {}).items()}
        self.preserve_ip_sites = set(preserve_ip_sites)
        self.long_branches = {a: set(targets) for a, targets in (long_branches or {}).items()}
        self.inferred_long_branches = {}
        self.tail_cache = {}
        self.partial_graph = None
        if any(type(count) is not int or not 0 <= count < 4
               for count in self.callback_arities.values()):
            raise ValueError('callback arities must be between zero and three')
        for target, widths in self.stack_call_widths.items():
            if len(widths) != self.stack_args.get(target) or any(w not in (1, 2, 4) for w in widths):
                raise ValueError('invalid outgoing stack argument ABI at %#x' % target)
        self.call_summaries = {}
        self.active_summaries = set()
        self.return_summaries = {}
        # Indirect call arities inferred from the argument registers that are
        # defined at each call site, for sites without a configured arity.
        self.site_arities = {}
        # Callees whose arguments come from instruction-level liveness because
        # they do not lift to ABI C, such as hand-written assembly helpers.
        self.raw_summaries = set()
        self.saved_summaries = {}

    def is_long_branch(self, entry, pc, target):
        """True when the `bl` at `pc` in the function at `entry` is a jump.

        GCC emits `bl` as a far jump inside a function too large for `b`, and
        only in a function that saved lr.  Configured long branches come first.
        Otherwise all of these must hold: the function's first instruction
        pushes lr, the target is out of `b` range (2 KB), and the target is a
        shared tail of the caller's frame rather than a function, because on
        its own it releases more stack than it reserves.  `decode` adds the
        other kind: a far `bl` to an instruction the function already reaches
        by ordinary control flow, such as a jump back to the top of a loop."""
        if target in self.long_branches.get(entry, ()) or target in self.inferred_long_branches.get(entry, ()):
            return True
        if not entry < target < entry + self.max_size or abs(target - (pc + 4)) < 2048:
            return False
        if not self.saves_lr(entry) or not self.unbalanced_tail(target):
            return False
        self.inferred_long_branches.setdefault(entry, set()).add(target)
        return True

    def saves_lr(self, entry):
        offset = entry - self.base
        if not 0 <= offset <= len(self.rom) - 2:
            return False
        word = int.from_bytes(self.rom[offset:offset + 2], 'little')
        return word & 0xFF00 == 0xB500

    def unbalanced_tail(self, target, limit=512):
        """True when code at `target`, followed as a function, returns with a
        stack pointer above its entry value: it pops a frame it never pushed.
        A real callee always restores the stack pointer it was called with."""
        if target in self.tail_cache:
            return self.tail_cache[target]
        self.tail_cache[target] = False
        result = False
        pending = [(target, 0)]
        seen = set()
        end = min(target + limit, self.base + len(self.rom))
        while pending and len(seen) < 256:
            pc, depth = pending.pop()
            if (pc, depth) in seen or not self.base <= pc < end - 1:
                continue
            seen.add((pc, depth))
            off = pc - self.base
            insn = next(self.md.disasm(self.rom[off:off + 4], pc, 1), None)
            if insn is None or not is_armv4t_thumb(insn):
                result = False
                break
            m, ops = insn.mnemonic, insn.operands
            next_pc = pc + insn.size
            registers = [insn.reg_name(o.reg) for o in ops if o.type == 1]
            if m == 'push':
                depth -= 4 * len(ops)
            elif m == 'pop':
                depth += 4 * len(ops)
            elif m in ('add', 'sub') and len(ops) == 2 and registers[:1] == ['sp'] and ops[1].type == 2:
                depth += ops[1].imm if m == 'add' else -ops[1].imm
            elif registers[:1] == ['sp']:
                result = False
                break
            if m == 'pop' and 'pc' in registers or m == 'bx' or (m == 'mov' and registers[:1] == ['pc']):
                if depth > 0:
                    result = True
                    continue
                result = False
                break
            if m == 'b':
                pending.append((ops[0].imm, depth))
            elif m.startswith('b') and m[1:] in CONDITIONS:
                pending.extend(((ops[0].imm, depth), (next_pc, depth)))
            elif m == 'svc':
                result = False
                break
            else:
                pending.append((next_pc, depth))
        self.tail_cache[target] = result
        return result

    def thunk_register(self, target):
        """Return N when `target` is a private `bx rN` call thunk."""
        if target in self.indirect_thunks:
            return self.indirect_thunks[target]
        offset = target - self.base
        if target & 1 or not 0 <= offset <= len(self.rom) - 2:
            return None
        word = int.from_bytes(self.rom[offset:offset + 2], 'little')
        register = (word >> 3) & 15
        if word & 0xFF87 != 0x4700 or register > 12:
            return None
        return register

    def decode(self, addr, limit, *, shared_tails=False):
        while True:
            try:
                return self.decode_once(addr, limit, shared_tails=shared_tails)
            except Unsupported:
                pools = self.pools_after_far_calls(addr, limit, self.partial_graph)
                if not pools:
                    raise
                self.inferred_long_branches.setdefault(addr, set()).update(pools)

    def pools_after_far_calls(self, addr, limit, graph):
        """Targets of far `bl`s that a failed decode followed into a literal
        pool.  GCC places a pool only after an unconditional jump, so a far
        `bl` followed by pool padding (halfword 0, `lsls r0, r0, #0`, which
        no compiler emits as code) or by a word this function loads as a
        literal is a jump."""
        if not graph or not self.saves_lr(addr):
            return set()
        literals = set()
        for pc, step in graph.items():
            insn = step.insn
            if insn.mnemonic == 'ldr' and insn.size == 2 and insn.bytes[1] & 0xF8 == 0x48:
                literals.add(((pc + 4) & ~3) + insn.bytes[0] * 4)
        found = set()
        for pc, step in graph.items():
            if step.insn.mnemonic != 'bl' or step.long_branch or step.indirect_register is not None:
                continue
            target, after = step.insn.operands[0].imm, pc + 4
            if not addr < target < addr + limit or abs(target - after) < 2048:
                continue
            offset = after - self.base
            if (self.rom[offset:offset + 2] == b'\0\0' and after % 4 == 2) or after in literals:
                found.add(target)
        return found - self.inferred_long_branches.get(addr, set())

    def decode_once(self, addr, limit, *, shared_tails=False):
        end = min(addr + limit, self.base + len(self.rom))
        if addr < self.base or addr & 1:
            raise Unsupported('invalid Thumb address')
        # Thumb routines may branch to a nearby epilogue owned by another entry.
        start = max(self.base, addr - 2048) if shared_tails else addr
        pending = [addr]
        graph = self.partial_graph = {}
        occupied = set()
        tables = set()
        dispatches = []
        indirect_calls = {}
        while pending:
            pc = pending.pop()
            if pc in graph:
                continue
            if pc < start or pc + 2 > end or pc & 1 or pc in occupied:
                raise Unsupported('control flow outside function or into instruction')
            off = pc - self.base
            insn = next(self.md.disasm(self.rom[off:off + min(4, end - pc)], pc, 1), None)
            if insn is None or not is_armv4t_thumb(insn):
                raise Unsupported(f'invalid ARMv4T Thumb encoding at 0x{pc:08X}')
            words = set(range(pc, pc + insn.size, 2))
            if occupied & words:
                raise Unsupported('overlapping instructions')
            occupied.update(words)
            m, ops = insn.mnemonic, insn.operands
            next_pc = pc + insn.size
            dispatch = dispatch_indices = None
            if m == 'b':
                successors = (ops[0].imm,)
            elif m == 'svc' and ops[0].imm == 0:
                successors = ()
            elif m.startswith('b') and m[1:] in CONDITIONS:
                successors = (ops[0].imm, next_pc)
            elif m == 'bx':
                register = self.indirect_call(start, pc)
                if register is not None:
                    indirect_calls[pc] = register
                    successors = (next_pc,)
                else:
                    arm_start = self.inline_arm_entry(start, end, pc)
                    if arm_start is not None:
                        successors = (arm_start,)
                        step_obj = Step(insn, successors)
                        step_obj.inline_arm_enter = True
                        graph[pc] = step_obj
                        resumes = self.decode_inline_arm(start, end, arm_start, graph, occupied)
                        pending.extend(resumes)
                        continue
                    successors = ()
            elif m == 'pop' and any(insn.reg_name(o.reg) == 'pc' for o in ops):
                successors = ()
            elif m == 'bl' and self.is_long_branch(addr, pc, ops[0].imm):
                successors = (ops[0].imm,)
            elif m == 'bl' and ops[0].imm in self.noreturn_funcs:
                successors = ()
            elif m == 'mov' and insn.op_str == 'pc, lr':
                successors = ()
            elif m == 'mov' and insn.reg_name(ops[0].reg) == 'pc':
                register, targets, table, chain = self.jump_table(addr, end, pc, start=start)
                successors = tuple(dict.fromkeys(targets))
                dispatch_indices = chain[0], targets
                tables.update(table)
                dispatches.extend(zip(chain[1:], chain))
                dispatch = register
            else:
                successors = (next_pc,)
            graph[pc] = Step(insn, successors)
            graph[pc].dispatch = dispatch
            graph[pc].dispatch_indices = dispatch_indices
            if m == 'bl':
                if self.is_long_branch(addr, pc, ops[0].imm):
                    graph[pc].long_branch = True
                else:
                    graph[pc].indirect_register = self.thunk_register(ops[0].imm)
            pending.extend(successors)
        if occupied & tables:
            raise Unsupported('jump table overlaps reachable code')
        if self.saves_lr(addr):
            inside = {target for pc, step in graph.items() if step.insn.mnemonic == 'bl'
                      and not step.long_branch and step.indirect_register is None
                      for target in (step.insn.operands[0].imm,)
                      if target in graph and target != addr and abs(target - (pc + 4)) >= 2048}
            if inside:
                self.inferred_long_branches.setdefault(addr, set()).update(inside)
                return self.decode(addr, limit, shared_tails=shared_tails)
        inline_enters = [pc for pc, step in graph.items() if step.inline_arm_enter]
        if dispatches or indirect_calls or inline_enters:
            predecessors = {pc: set() for pc in graph}
            for pc, step in graph.items():
                for target in step.successors:
                    predecessors[target].add(pc)
            if any(pc == addr or predecessors.get(pc) != {prev} for pc, prev in dispatches):
                raise Unsupported('jump table has entry past its bounds check')
            if any(pc == addr or predecessors.get(pc) != {pc - 2} for pc in inline_enters):
                raise Unsupported('inline ARM branch has entry past its address setup')
            for pc, register in indirect_calls.items():
                if any(site == addr or predecessors.get(site) != {site - 2}
                       for site in (pc - 4, pc - 2, pc)):
                    raise Unsupported('indirect call has entry past its link setup')
                graph[pc - 6].link_setup = 'load_pc'
                graph[pc - 2].link_setup = 'set_lr'
                graph[pc].indirect_register = register
        if not any(not step.successors for step in graph.values()) and addr not in self.noreturn_funcs:
            raise Unsupported('no return')
        return graph, occupied, tables

    def inline_arm_entry(self, entry, end, pc):
        if pc - 2 < entry:
            return None
        adr_hw, bx_hw = struct.unpack_from('<2H', self.rom, pc - 2 - self.base)
        if adr_hw & 0xF800 != 0xA000:
            return None
        dest = (adr_hw >> 8) & 7
        if bx_hw & 0xFF87 != 0x4700 or ((bx_hw >> 3) & 15) != dest:
            return None
        arm_start = (((pc - 2) + 4) & ~3) + (adr_hw & 255) * 4
        if arm_start % 4 or arm_start not in (pc + 2, pc + 4) or arm_start + 4 > end:
            return None
        return arm_start

    def decode_inline_arm(self, entry, end, arm_start, graph, occupied):
        from lift_arm import ArmLifter, predicate as arm_predicate, rotated_immediate
        arm = ArmLifter(self.rom, self.base, arm_start, end - arm_start, False, {}, {}, 0, False)
        pending = [arm_start]
        resumes = []
        while pending:
            pc = pending.pop()
            if pc in graph:
                continue
            if pc < arm_start or pc + 4 > end or pc % 4:
                raise Unsupported('inline ARM control flow outside function bound')
            word = arm.word(pc)
            # Check ARM->Thumb return: add rM, pc, #imm; add rM, rM, #1; bx rM
            if (word & 0xFFFF0000 == 0xE28F0000 and pc + 12 <= end):
                rm = (word >> 12) & 15
                w1, w2 = arm.word(pc + 4), arm.word(pc + 8)
                if w1 == (0xE2800001 | (rm << 16) | (rm << 12)) and w2 == (0xE12FFF10 | rm):
                    thumb_resume = (pc + 8 + rotated_immediate(word)) & 0xFFFFFFFF
                    words = set(range(pc, pc + 12, 2))
                    if occupied & words:
                        raise Unsupported('overlapping inline ARM instructions')
                    occupied.update(words)
                    step0 = Step(ArmInsn(pc, 4), (pc + 4,))
                    step0.arm_step = (14, ['r%d = 0x%Xu;' % (rm, thumb_resume | 1)],
                                      set(), {'r%d' % rm}, set())
                    step1 = Step(ArmInsn(pc + 4, 4), (pc + 8,))
                    step1.arm_step = (14, [], set(), set(), set())
                    step2 = Step(ArmInsn(pc + 8, 4), (thumb_resume,))
                    step2.arm_step = (14, [], set(), set(), set())
                    graph[pc] = step0
                    graph[pc + 4] = step1
                    graph[pc + 8] = step2
                    resumes.append(thumb_resume)
                    continue
            words = set(range(pc, pc + 4, 2))
            if occupied & words:
                raise Unsupported('overlapping inline ARM instructions')
            occupied.update(words)
            # Handle ARM stack loads: ldr Rd, [sp, #imm12]
            if word & 0x0FFF0000 == 0x059D0000:
                cond = word >> 28
                rd = (word >> 12) & 15
                off = word & 0xFFF
                if cond == 15 or rd in (13, 15) or off % 4:
                    raise Unsupported('unsupported inline ARM stack load')
                step = Step(ArmInsn(pc, 4), (pc + 4,))
                step.arm_sp_load = (cond, 'r%d' % rd, off)
                step.arm_step = (cond, [], set(), {'r%d' % rd}, set())
                graph[pc] = step
                pending.append(pc + 4)
                continue
            astep = arm.decode(pc)
            if astep.condition < 14:
                if astep.successors and astep.successors != (pc + 4,):
                    succs = (astep.successors[0], pc + 4)
                else:
                    succs = (pc + 4,)
                reads = set(astep.reads) | (set(arm_predicate(astep.condition)) & FLAGS)
            else:
                succs = astep.successors
                reads = set(astep.reads)
            step = Step(ArmInsn(pc, 4), succs)
            step.arm_step = (astep.condition, list(astep.lines), reads, set(astep.writes), set(astep.kills))
            graph[pc] = step
            pending.extend(succs)
        return resumes

    def indirect_call(self, entry, pc):
        # ARMv4T Thumb has no BLX. GCC sets LR to the odd fallthrough address.
        if pc - 6 < entry:
            return None
        load, add, link, branch = struct.unpack_from('<4H', self.rom, pc - 6 - self.base)
        scratch = load & 7
        target = (branch >> 3) & 15
        if (load == 0x4678 | scratch and add == 0x3005 | (scratch << 8)
                and link == 0x4686 | (scratch << 3) and branch & 0xFF87 == 0x4700
                and target <= 12 and target != scratch):
            return target
        return None

    def jump_table(self, entry, end, pc, *, start):
        # GCC Thumb switch: compare index, range-check, load a word from a
        # ROM address table, and move that address into PC in Thumb state.
        interposed = None
        if pc - 2 >= start:
            preceding = next(self.md.disasm(self.rom[pc - 2 - self.base:pc - self.base], pc - 2), None)
            if preceding is not None and preceding.mnemonic == 'ldrh':
                interposed = preceding
        tail_size = 2 if interposed is not None else 0
        window = pc - 12 - tail_size
        if window < start:
            raise Unsupported('unrecognized jump table')

        def decode_window(address):
            code = list(self.md.disasm(self.rom[address - self.base:pc - self.base + 2], address))
            if not code or code[-1].address != pc:
                return []
            if interposed is not None:
                if len(code) < 2 or code[-2].address != interposed.address:
                    return []
                del code[-2]
            return code

        code = decode_window(window)
        if len(code) != 7:
            # Handle 4-byte internal long-branch `bl` fallback: cmp; bls; bl; lsls; ldr; adds; ldr; mov
            extended = window - 4
            if extended >= start:
                code = decode_window(extended)
            if len(code) != 8 or code[-6].mnemonic != 'bl' or not self.is_long_branch(entry, code[-6].address, code[-6].operands[0].imm):
                raise Unsupported('unrecognized jump table')
        scale, literal, add, load, jump = code[-5:]
        if [i.mnemonic for i in (scale, literal, add, load, jump)] != ['lsls', 'ldr', 'adds', 'ldr', 'mov']:
            raise Unsupported('unrecognized jump table')
        guard = code[-6]
        cmp = code[-7]
        if guard.mnemonic == 'bl' and len(code) == 8:
            fallback, guard, cmp = guard, cmp, code[-8]
            if guard.mnemonic != 'bls' or guard.operands[0].imm != scale.address:
                raise Unsupported('unbounded jump table')
        elif guard.mnemonic == 'b' and window - 2 >= start:
            fallback, guard = guard, cmp
            if guard.mnemonic != 'bls' or guard.operands[0].imm != scale.address:
                raise Unsupported('unbounded jump table')
            if fallback.operands[0].imm == scale.address:
                raise Unsupported('unbounded jump table')
            cmp = next(self.md.disasm(self.rom[window - self.base - 2:window - self.base], window - 2), None)
        elif guard.mnemonic != 'bhi' or guard.operands[0].imm == scale.address:
            raise Unsupported('unbounded jump table')
        if (cmp is None or cmp.mnemonic != 'cmp' or cmp.operands[1].type != 2 or
                not 0 <= cmp.operands[1].imm < 128 or len(scale.operands) != 3 or
                scale.operands[1].reg != cmp.operands[0].reg or scale.operands[2].imm != 2):
            raise Unsupported('unbounded jump table')
        dst = scale.operands[0].reg
        table_op = literal.operands[1].mem
        load_op = load.operands[1].mem
        table_reg = literal.operands[0].reg
        ptr_reg = add.operands[0].reg if len(add.operands) == 3 else None
        if (literal.reg_name(table_op.base) != 'pc' or table_reg == dst or
                ptr_reg not in (dst, table_reg) or
                {op.reg for op in add.operands[1:]} != {dst, table_reg} or
                load.operands[0].reg != ptr_reg or load_op.base != ptr_reg or load_op.index or load_op.disp or
                jump.operands[1].reg != ptr_reg or
                (interposed is not None and interposed.operands[0].reg == ptr_reg)):
            raise Unsupported('unrecognized jump table')
        table_start = self._lit(literal, table_op.disp, 4)
        count = cmp.operands[1].imm + 1
        table_end = table_start + count * 4
        if not (start <= table_start < table_end <= end and table_start % 4 == 0):
            raise Unsupported('jump table outside function')
        targets = struct.unpack_from('<%dI' % count, self.rom, table_start - self.base)
        if any(target & 1 for target in targets):
            raise Unsupported('odd jump table target')
        chain = [i.address for i in (cmp, guard, scale, literal, add, load)]
        if interposed is not None:
            chain.append(interposed.address)
        chain.append(jump.address)
        return jump.reg_name(ptr_reg), targets, range(table_start, table_end, 2), chain

    def lift(self, addr, size=None, max_size=None, volatile=True):
        if size is None:
            size = self.max_size if max_size is None else max_size
        graph, occupied, tables = self.decode(addr, size)
        literals = set()
        callees = {}
        frames = self.frames(graph, addr)
        stack_args = self.stack_args.get(addr)
        if stack_args is None:
            stack_args = self.incoming_argument_count(graph, frames)
        incoming = self.incoming_loads(graph, frames, addr, stack_args)
        local_frame = self.addressed_frame(graph, frames, incoming)
        for pc, step in graph.items():
            self.lower(step, frames[pc], volatile, literals, callees, local_frame, incoming)
        if literals & occupied:
            raise Unsupported('literal overlaps reachable code')
        live_flags = self.track_flags(graph)
        self.prune_copies(graph)
        self.prune_dead_masks(graph, live_flags)
        self.narrow_site_arities(graph, addr, self.uninit_zero.get(addr, ()))
        needed_flags = (set().union(*(step.reads & FLAGS for step in graph.values()))
                        | set().union(*(step.writes & FLAGS for step in graph.values()
                                        if step.arm_step is not None)))
        locals_used = set().union(*(step.reads | step.writes for step in graph.values()))
        stack = sorted({name for name in locals_used if name.startswith('slot_')})
        regs = sorted((locals_used & REGS) - ARGS, key=lambda r: int(r[1:]))
        has_inline_arm = any(step.arm_step is not None for step in graph.values())
        arm_writes_r11 = any('r11' in step.writes for step in graph.values() if step.arm_step is not None)
        labels = {target for step in graph.values() for i, target in enumerate(step.successors)
                  if (step.dispatch or len(step.successors) == 2 and i == 0 or
                      target != step.insn.address + step.insn.size)}
        outgoing = {}
        lines = []
        for name, address in sorted(callees.items()):
            target = int(address, 0)
            widths = self.stack_call_widths.get(target, ())
            if widths:
                outgoing[target] = widths
            result = ('unsigned long long' if target in self.wide_callees else
                      'void' if target in self.void_callees else 'unsigned int')
            lines.append('extern %s %s(%s);' % (result, name,
                         ', '.join(['unsigned int'] * (4 + len(widths)))))
        indirect_sites = {pc: step.indirect_register for pc, step in graph.items()
                          if step.indirect_register is not None}
        for arity in sorted({len(graph[pc].call_args) for pc in indirect_sites}):
            params = ', '.join(['unsigned int'] * arity) or 'void'
            lines.append('typedef unsigned int (*%s)(%s);' % (self.callback_type(arity), params))
        bios_services = {step.insn.operands[0].imm for step in graph.values()
                         if step.insn.mnemonic == 'svc'}
        if 0 in bios_services:
            lines.append('static void bios_soft_reset(void);')
        if 3 in bios_services:
            lines.append('static void bios_stop(void);')
        if 5 in bios_services:
            lines.append('static void bios_vblank_wait(void);')
        if 6 in bios_services:
            lines.append('static unsigned int bios_div(int, int);')
        if 8 in bios_services:
            lines.append('static unsigned int bios_sqrt(unsigned int);')
        if 0xA in bios_services:
            lines.append('static unsigned int bios_arctan2(int, int);')
        if bios_services & {0xB, 0xC}:
            lines.append('static unsigned int bios_cpu_set(unsigned int, unsigned int, unsigned int, unsigned int);')
        if 0xE in bios_services:
            lines.append('static void bios_bg_affine_set(unsigned int, unsigned int, unsigned int);')
        for service in sorted(bios_services & BIOS_UNCOMP_NAMES.keys()):
            lines.append('static void %s(unsigned int, unsigned int);' % BIOS_UNCOMP_NAMES[service])
        if 0x19 in bios_services:
            lines.append('static void bios_sound_bias(unsigned int);')
        return_kinds = {False if ((step.insn.mnemonic == 'svc' and step.insn.operands[0].imm == 0)
                                  or (step.insn.mnemonic == 'bl' and step.insn.operands[0].imm in self.noreturn_funcs))
                        else frames[pc][2] != 'r0'
                        for pc, step in graph.items() if not step.successors}
        if not return_kinds and addr in self.noreturn_funcs:
            returns_value = False
        elif len(return_kinds) > 1 and any(step.insn.mnemonic == 'bl' and step.insn.operands[0].imm in self.noreturn_funcs
                                           for step in graph.values() if not step.successors):
            returns_value = True
        elif len(return_kinds) != 1:
            raise Unsupported('inconsistent return convention')
        else:
            returns_value = return_kinds.pop()
        lines.extend([('%s func(unsigned int r0, unsigned int r1,' %
                       ('unsigned int' if returns_value else 'void')),
                      '                  unsigned int r2, unsigned int r3' + ''.join(
                          ', unsigned int arg%d' % (5 + i) for i in range(stack_args)) + ')', '{'])
        for name in regs + sorted(needed_flags):
            if name in self.uninit_zero.get(addr, ()):
                lines.append('    unsigned int %s = 0u;' % name)
            else:
                lines.append('    unsigned int %s;' % name)
        if any(step.before_flags for step in graph.values()):
            lines.append('    unsigned int carry_in;')
        if any(step.wide_call for step in graph.values()):
            lines.append('    unsigned long long call_result;')
        if any(frames[pc][3] is not None for pc in graph):
            lines.append('    unsigned int sp_tmp;')
        if has_inline_arm:
            lines.append('    unsigned int a, b, result, address_tmp;')
        for name in stack:
            lines.append('    unsigned int %s;' % name)
        if local_frame:
            _, size = local_frame
            lines.append('    volatile unsigned int frame[%d];' % (size // 4))
        body_start = len(lines)
        ordered = sorted(graph)
        for i, pc in enumerate(ordered):
            step = graph[pc]
            if pc in labels:
                lines.append('L_%08X:' % pc)
            after = set().union(*(live_flags[target] for target in step.successors))
            body = step.before_flags + [stmt for flag, stmt in step.flag_lines.items() if flag in after]
            body.extend(step.lines)
            if len(step.successors) == 1 and not step.dispatch:
                target = step.successors[0]
                if i + 1 == len(ordered) or target != ordered[i + 1]:
                    body.append('goto L_%08X;' % target)
            if pc in labels and not body:
                body.append(';')
            lines.extend('    ' + stmt for stmt in body)
        lines.append('}')
        if 0 in bios_services:
            lines.extend(['', *BIOS_SOFT_RESET.splitlines()])
        if 3 in bios_services:
            lines.extend(['', *BIOS_STOP.splitlines()])
        if 5 in bios_services:
            lines.extend(['', *BIOS_VBLANK_WAIT.splitlines()])
        if 6 in bios_services:
            lines.extend(['', *BIOS_DIV.splitlines()])
        if 8 in bios_services:
            lines.extend(['', *BIOS_SQRT.splitlines()])
        if 0xA in bios_services:
            lines.extend(['', *BIOS_ARCTAN2.splitlines()])
        if bios_services & {0xB, 0xC}:
            lines.extend(['', *BIOS_CPU_SET.splitlines()])
        if 0xE in bios_services:
            lines.extend(['', *BIOS_BG_AFFINE.splitlines()])
        for service in sorted(bios_services & BIOS_UNCOMP.keys()):
            lines.extend(['', *BIOS_UNCOMP[service].splitlines()])
        if 0x19 in bios_services:
            lines.extend(['', *BIOS_SOUND_BIAS.splitlines()])
        if any(step.call_target in graph for step in graph.values()):
            raise Unsupported('recursive or internal call')
        last = max(occupied | literals | tables) + 2
        c = '\n'.join(lines) + '\n'
        verification_c = c
        if local_frame:
            support = ['extern void lift_verify_frame(unsigned int);']
            if outgoing:
                support.append('extern unsigned int lift_verify_stack_arg(unsigned int, unsigned int);')
            verification_c = '\n'.join([*support,
                                        *lines[:body_start],
                                        '    lift_verify_frame((unsigned int)frame);',
                                        *lines[body_start:]]) + '\n'
            reads = {expression: hook for step in graph.values()
                     for expression, hook in step.stack_argument_reads.items()}
            for expression, hook in reads.items():
                verification_c = verification_c.replace(expression, hook)
        branches = {pc: step.successors for pc, step in graph.items()
                    if len(set(step.successors)) > 1}
        argument_inputs = {}
        outcomes = self.branch_outcomes(addr, graph, branches)
        # Outcomes the register analysis keeps can still be proved
        # unreachable through memory; the verifier asks only for those its
        # tests did not reach.
        prover = (partial(prove_dead, rom=self.image, base=self.base, graph=graph,
                                    states=self.branch_states, entry=addr)
                  if self.branch_states is not None else None)
        return {'c': c, 'verification_c': verification_c, 'size': last - addr,
                'symbols': {}, 'callees': callees, 'instructions': sorted(graph),
                'returns_value': returns_value, 'local_frame': local_frame, 'stack_args': stack_args,
                'call_stack_widths': outgoing, 'clobbers_r11': arm_writes_r11,
                'constants': {op.imm for step in graph.values() for op in step.insn.operands
                              if op.type == 2 and step.insn.mnemonic in ('cmp', 'movs', 'subs')},
                'compare_loads': self.compare_loads(addr, graph, branches, argument_inputs=argument_inputs),
                'argument_inputs': argument_inputs,
                'call_sites': {pc: step.call_target for pc, step in graph.items()
                               if step.call_target is not None},
                'indirect_sites': {pc: (reg, graph[pc].insn.size) for pc, reg in indirect_sites.items()},
                'callback_arities': {pc: arity for pc in indirect_sites
                                     for arity in (self.callback_arity(graph[pc]),)
                                     if pc in self.callback_arities or arity < 4},
                # Compare only the registers a callee reads; forwarded
                # registers it ignores may hold leftovers from earlier calls.
                'call_args': {step.call_target: (step.call_args if step.required_args is None
                                                 else tuple(sorted(step.required_args)))
                              for step in graph.values() if step.call_target is not None},
                'call_effects': self.call_effects(graph),
                # Callees whose register summaries are approximate.
                'approximate_callees': sorted({step.call_target for step in graph.values()
                                               if step.call_target in self.raw_summaries}),
                'saved_input_callees': self.saved_input_callees(graph),
                'successors': {pc: tuple(step.successors) for pc, step in graph.items()},
                'branches': branches, 'branch_outcomes': outcomes, 'prove_dead': prover}

    def call_effects(self, graph):
        """How each direct callee changes the registers, for callees a verifier
        may replace with a chosen result.

        Excluded are callees that never return. Callees with approximate
        summaries are included: replacing one only drops what it reads, and
        coverage that needed it holds only once it is verified itself. A
        callee's stack arguments are still read and recorded with the call,
        since the caller owns that stack space.
        """
        effects = {}
        for step in graph.values():
            target = step.call_target
            if (target is None or step.call_clobbers is None or target in self.noreturn_funcs):
                continue
            results = 2 if step.wide_call else 0 if target in self.void_callees else 1
            effects[target] = (results, tuple(sorted(step.call_clobbers)))
        return effects

    def saved_input_callees(self, graph):
        """Direct callees that read a callee-saved register before writing
        it, with those registers. Such a callee sees whatever its caller
        left there, which C does not express."""
        found = {}
        for step in graph.values():
            target = step.call_target
            if target is not None and target not in found:
                found[target] = self.saved_inputs(target)
        return {target: regs for target, regs in found.items() if regs}

    def saved_inputs(self, target, active=None):
        """Callee-saved registers (r4-r11) live at a function's entry, from
        its decoded instructions and those of its direct callees. Saving one
        with push is not a use of its value."""
        if target in self.saved_summaries:
            return self.saved_summaries[target]
        active = set() if active is None else active
        if target in active or len(active) >= 24:
            return ()
        active.add(target)
        try:
            graph, _, _ = self.decode(target, self.max_size)
        except Unsupported:
            graph = None
        result = ()
        if graph is not None and not any(
                step.arm_step is not None or step.inline_arm_enter or step.insn.mnemonic == 'arm'
                for step in graph.values()):
            uses, kills, copies = {}, {}, {}
            for pc, step in graph.items():
                insn = step.insn
                ops = insn.operands
                if (insn.mnemonic in ('mov', 'movs', 'adds', 'add') and len(ops) in (2, 3)
                        and all(op.type == arm_const.ARM_OP_REG for op in ops[:2])
                        and (len(ops) == 2 or ops[2].type == arm_const.ARM_OP_IMM and ops[2].imm == 0)):
                    # A copy, such as one that saves a high register before
                    # a push, uses its source only if its result is used.
                    name = lambda reg: REG_ALIASES.get(insn.reg_name(reg), insn.reg_name(reg))
                    copies[pc] = (name(ops[0].reg), name(ops[1].reg))
                if insn.mnemonic == 'bl' and step.indirect_register is None and not step.long_branch:
                    uses[pc] = set(self.saved_inputs(insn.operands[0].imm, active))
                    kills[pc] = set()
                elif insn.mnemonic in ('bl', 'svc'):
                    uses[pc], kills[pc] = set(), set()
                elif insn.mnemonic == 'push':
                    uses[pc], kills[pc] = set(), set()
                else:
                    read, written = insn.regs_access()
                    names = lambda regs: {REG_ALIASES.get(insn.reg_name(r), insn.reg_name(r))
                                          for r in regs}
                    uses[pc], kills[pc] = names(read), names(written)
            live = {pc: set() for pc in graph}
            changed = True
            while changed:
                changed = False
                for pc in sorted(graph, reverse=True):
                    after = set().union(*(live[succ] for succ in graph[pc].successors
                                          if succ in live))
                    if pc in copies:
                        dest, source = copies[pc]
                        before = (after - {dest}) | ({source} if dest in after else set())
                    else:
                        before = uses[pc] | (after - kills[pc])
                    if before != live[pc]:
                        live[pc] = before
                        changed = True
            result = tuple(sorted(live[target] & SAVED_REGS))
        active.discard(target)
        if not active:
            self.saved_summaries[target] = result
        return result

    def compare_loads(self, entry, graph, branches, *, argument_inputs=None):
        """Find initial values that can drive conditional branches."""
        if not branches:
            return {}
        predecessors = {pc: [] for pc in graph}
        for pc, step in graph.items():
            for target in step.successors:
                predecessors[target].append(pc)

        def predecessor(pc):
            if pc == entry or len(predecessors[pc]) != 1:
                return None
            prev = predecessors[pc][0]
            step = graph[prev]
            if step.arm_step is not None or step.insn.size != 2:
                return None
            if prev + step.insn.size == pc and step.successors == (pc,):
                return step.insn
            return None

        @lru_cache(maxsize=4096)
        def reaching_write(pc, register, depth):
            # A shared source remains usable when every incoming path preserves it.
            if pc == entry:
                return None, 0
            if not depth or not predecessors[pc]:
                return None
            origin, distance = None, 0
            for previous in predecessors[pc]:
                step = graph[previous]
                insn = step.insn
                if step.arm_step is not None or insn.size != 2:
                    return None
                if (insn.mnemonic not in CONDITION_FLAGS and insn.mnemonic != 'b'
                        and step.successors != (previous + insn.size,)):
                    return None
                if register in insn.regs_access()[1]:
                    source_pc, length = previous, 1
                else:
                    prior = reaching_write(previous, register, depth - 1)
                    if prior is None:
                        return None
                    source_pc, length = prior[0], prior[1] + 1
                if distance and source_pc != origin:
                    return None
                origin, distance = source_pc, max(distance, length)
            return origin, distance

        @lru_cache(maxsize=512)
        def stored_source(load_pc, width):
            # Track simple base-plus-offset addresses in the local instruction
            # sequence. Stop at the most recent store that could alias the load.
            path = []
            pc = load_pc
            for _ in range(24):
                insn = predecessor(pc)
                if insn is None:
                    break
                path.append(insn)
                pc = insn.address
            registers = {}

            def value(register):
                return registers.get(register, (register, 0))

            def address(insn):
                mem = insn.operands[1].mem
                base, offset = value(mem.base)
                if mem.index:
                    index, delta = value(mem.index)
                    if base is not None and index is not None:
                        return None
                    if index is not None:
                        base = index
                    offset += delta
                return base, (offset + mem.disp) & WORD_MASK

            stores = []
            for insn in reversed(path):
                mnemonic, ops = insn.mnemonic, insn.operands
                if mnemonic in STORES:
                    stores.append((insn, address(insn), WIDTH[STORES[mnemonic]]))
                elif mnemonic in ('push', 'stm', 'stmia'):
                    stores.clear()
                result = None
                if mnemonic in ('mov', 'movs'):
                    if ops[1].type == 2:
                        result = None, ops[1].imm & WORD_MASK
                    elif insn.reg_name(ops[1].reg) != 'pc':
                        result = value(ops[1].reg)
                elif (mnemonic in ('add', 'adds', 'sub', 'subs') and ops[-1].type == 2
                      and insn.reg_name(ops[-2].reg) != 'pc'):
                    base, offset = value(ops[-2].reg)
                    delta = ops[-1].imm if mnemonic in ('add', 'adds') else -ops[-1].imm
                    result = base, (offset + delta) & WORD_MASK
                for register in insn.regs_access()[1]:
                    registers[register] = ((insn.address, register), 0)
                if result is not None:
                    registers[ops[0].reg] = result
            target = address(graph[load_pc].insn)
            if target is None:
                return None
            base, offset = target
            for store, location, size in reversed(stores):
                if location is None or location[0] != base:
                    break
                delta = (location[1] - offset) & WORD_MASK
                if delta == 0 and width == size:
                    return store
                # Include the bytes accessed if either operand is unaligned.
                if delta < width + size - 1 or delta > WORD_MASK - (width + size - 2):
                    break
            return None

        def source(pc, operand, allow_mask=False, *, depth=12, operations=None):
            if operand.type == 2:
                return 'constant', operand.imm & WORD_MASK
            if operand.type != 1:
                return None
            register = operand.reg
            if operations is None:
                operations = []
            while depth >= 0:
                definition = reaching_write(pc, register, depth)
                if definition is None:
                    return None
                pc, consumed = definition
                if pc is None:
                    name = self.md.reg_name(register)
                    if argument_inputs is not None and name in ARGS:
                        return 'argument', (int(name[1]), operations)
                    return None
                depth -= consumed
                insn = graph[pc].insn
                m, ops = insn.mnemonic, insn.operands
                if m in LOADS and ops[0].reg == register:
                    mem = ops[1].mem
                    if insn.reg_name(mem.base) == 'pc':
                        if m == 'ldr':
                            try:
                                literal = self._lit(insn, mem.disp, 4)
                                return 'constant', apply_comparison_operations(literal, operations)
                            except Unsupported:
                                return None
                    else:
                        typ, signed = LOADS[m]
                        width = WIDTH[typ]
                        stored = stored_source(pc, width)
                        if stored is not None:
                            transformed = operations.copy()
                            if width < 4:
                                shift = 32 - width * 8
                                transformed.extend((('asrs' if signed else 'lsrs', shift),
                                                    ('lsls', shift)))
                            origin = source(stored.address, stored.operands[0], depth=depth - 1,
                                            operations=transformed)
                            if origin is not None:
                                return origin
                        return 'load', (pc, width, signed, operations)
                if m in ('mov', 'movs') and ops[0].reg == register:
                    if ops[1].type == 2:
                        return 'constant', apply_comparison_operations(ops[1].imm & WORD_MASK, operations)
                    register = ops[1].reg
                    continue
                if (m in ('adds', 'subs', 'rsbs', 'lsls', 'lsrs', 'asrs')
                        and ops[0].reg == register and ops[-2].type == 1 and ops[-1].type == 2):
                    amount = ops[-1].imm
                    if m in ('adds', 'subs'):
                        if amount:
                            operations.append(('add', amount if m == 'adds' else -amount))
                    elif amount or m == 'rsbs':
                        operations.append((m, amount))
                    register = ops[-2].reg
                    continue
                if (m in ('adds', 'subs') and ops[0].reg == register
                        and ops[-2].type == 1 and ops[-1].type == 1):
                    offset = source(pc, ops[-1], depth=depth)
                    if offset is None or offset[0] != 'constant':
                        return None
                    amount = offset[1]
                    if amount:
                        operations.append(('add', amount if m == 'adds' else -amount))
                    register = ops[-2].reg
                    continue
                if allow_mask and not operations and m == 'ands' and ops[0].reg == register:
                    test = masked_source(pc, ops)
                    if test:
                        return 'bit-test', test
                return None
            return None

        def masked_source(pc, operands):
            if len(operands) != 2:
                return None
            left, right = (source(pc, op) for op in operands)
            if not left or not right or {left[0], right[0]} != {'load', 'constant'}:
                return None
            load_source, constant_source = (left, right) if left[0] == 'load' else (right, left)
            if any(op not in ('lsls', 'lsrs', 'asrs') for op, _ in load_source[1][3]):
                return None
            return load_source[1], constant_source[1]

        def masked_load(source, expected):
            (load, width, signed, operations), mask = source
            if (not mask or expected & ~mask
                    or any(op not in ('lsls', 'lsrs', 'asrs') for op, _ in operations)):
                return None
            raw_mask, raw_expected, reachable = 0, 0, 0
            for index in range(width * 8):
                bit = 1 << index
                # Shifted bits, including copies of the sign bit, all follow
                # a single source bit. Translate the comparison back to RAM.
                loaded = -bit if signed and index == width * 8 - 1 else bit
                projection = apply_comparison_operations(loaded, operations) & mask
                if projection:
                    raw_mask |= bit
                    reachable |= projection
                    if projection & expected:
                        if projection & ~expected:
                            return None
                        raw_expected |= bit
            if raw_mask and not expected & ~reachable:
                return load, MaskedLoad(raw_mask, raw_expected)
            return None

        loads = {}
        for branch in sorted(branches):
            if indices := graph[branch].dispatch_indices:
                compare_pc, targets = indices
                cmp = graph[compare_pc].insn
                known = source(compare_pc, cmp.operands[0])
                if known and known[0] == 'load':
                    pc, width, signed, operations = known[1]
                    selectors = defaultdict(list)
                    for index, target in enumerate(targets):
                        selectors[target].extend(
                            comparison_inputs(index, width, signed, operations, deltas=(0,)))
                    for target, values in selectors.items():
                        if values:
                            spec = DispatchLoad(target, tuple(values))
                            loads.setdefault(pc, []).append((branch, spec, False))
                elif known and known[0] == 'argument':
                    register, operations = known[1]
                    by_target = defaultdict(list)
                    for index, target in enumerate(targets):
                        for value in comparison_inputs(index, 4, False, operations, deltas=(0,)):
                            by_target[target].append(int.from_bytes(value, 'little'))
                    if by_target:
                        argument_inputs[branch] = [(target, register, tuple(values))
                                                   for target, values in by_target.items()]
                continue
            cmp = predecessor(branch)
            if cmp is None:
                continue
            insn = graph[branch].insn
            equality = insn.mnemonic in ('beq', 'bne')
            sign_test = insn.mnemonic in ('bmi', 'bpl')
            if (equality or sign_test) and cmp.mnemonic in ('ands', 'tst'):
                masked = masked_source(cmp.address, cmp.operands)
                if masked and sign_test:
                    masked = masked[0], masked[1] & SIGN_BIT
                test = masked_load(masked, 0) if masked else None
                if test:
                    pc, values = test
                    loads.setdefault(pc, []).append((branch, values, True))
                continue
            if cmp.mnemonic in ('cmp', 'subs'):
                operands = cmp.operands[-2:]
                left, right = (source(cmp.address, op, allow_mask=equality) for op in operands)
            elif (equality or sign_test) and cmp.mnemonic in ('movs', 'adds', 'rsbs', 'lsls', 'lsrs', 'asrs'):
                left = source(branch, cmp.operands[0])
                if left is None:
                    continue
                if sign_test:
                    test = masked_load((left[1], SIGN_BIT), 0) if left[0] == 'load' else None
                    if test:
                        pc, values = test
                        loads.setdefault(pc, []).append((branch, values, True))
                    continue
                right = 'constant', 0
                operands = None
            else:
                continue
            if left and right and {left[0], right[0]} == {'argument', 'constant'}:
                argument_first = left[0] == 'argument'
                argument, peer = (left, right) if argument_first else (right, left)
                condition = CONDITION_FLAGS[insn.mnemonic]
                register, operations = argument[1]
                constant = peer[1]
                by_target = defaultdict(list)
                for data in comparison_inputs(constant, 4, False, operations):
                    value = int.from_bytes(data, 'little')
                    operand = apply_comparison_operations(value, operations)
                    flags = (self._compare_flag(operand, constant) if argument_first
                             else self._compare_flag(constant, operand))
                    target = insn.operands[0].imm if flags & condition else branch + insn.size
                    by_target[target].append(value)
                if by_target:
                    argument_inputs[branch] = [(target, register, tuple(values))
                                               for target, values in by_target.items()]
            # Keep RAM searches able to use the observed register as a peer.
            if left and left[0] == 'argument':
                left = None
            if right and right[0] == 'argument':
                right = None
            if not left or not right:
                if operands is None:
                    continue
                known = left or right
                peer = operands[1 if left else 0]
                if known and known[0] == 'load' and peer.type == 1:
                    name = cmp.reg_name(peer.reg)
                    name = REG_ALIASES.get(name, name)
                    if name.startswith('r') and name[1:].isdigit() and int(name[1:]) <= 12:
                        pc, _, signed, operations = known[1]
                        spec = ObservedLoad(cmp.address, int(name[1:]), signed, tuple(operations))
                        loads.setdefault(pc, []).append((branch, spec, False))
                continue
            if left[0] == right[0]:
                if left[0] == 'load' and left[1][0] != right[1][0]:
                    signed_comparison = graph[branch].insn.mnemonic in ('bge', 'bgt', 'ble', 'blt')
                    for operand, (pc, width, signed, operations) in enumerate((left[1], right[1])):
                        spec = PairedLoad(operand, signed or (width == 4 and signed_comparison),
                                          tuple(operations))
                        loads.setdefault(pc, []).append((branch, spec, False))
                continue
            if 'bit-test' in (left[0], right[0]):
                masked, other = (left, right) if left[0] == 'bit-test' else (right, left)
                test = masked_load(masked[1], other[1]) if other[0] == 'constant' else None
                if test:
                    pc, values = test
                    loads.setdefault(pc, []).append((branch, values, True))
                continue
            (_, (pc, width, signed, operations)), (_, constant) = (
                (left, right) if left[0] == 'load' else (right, left))
            values = comparison_inputs(constant, width, signed, operations)
            if values:
                loads.setdefault(pc, []).append((branch, values, False))
        return loads

    @staticmethod
    def _operand_values(operand, registers):
        if operand.type == 2:
            return frozenset((operand.imm & WORD_MASK,))
        if operand.type == 1:
            value = registers.get(operand.reg)
            return None if isinstance(value, KnownBits) else value
        return None

    @staticmethod
    def _operand_bits(operand, registers):
        if operand.type == 2:
            return KnownBits(operand.imm, ~operand.imm)
        if operand.type == 1:
            return known_bits(registers.get(operand.reg))
        return None

    def _bit_write(self, mnemonic, ops, registers):
        """Known bits of a logical or shift result whose operands are unbounded."""
        left, right = (self._operand_bits(op, registers) for op in ops[-2:])
        left, right = left or KnownBits(0, 0), right or KnownBits(0, 0)
        if mnemonic == 'orrs':
            return bits_value(left.ones | right.ones, left.zeros & right.zeros)
        if mnemonic == 'ands':
            return bits_value(left.ones & right.ones, left.zeros | right.zeros)
        if mnemonic == 'bics':
            return bits_value(left.ones & right.zeros, left.zeros | right.ones)
        if mnemonic == 'eors':
            return bits_value((left.ones & right.zeros) | (left.zeros & right.ones),
                              (left.ones & right.ones) | (left.zeros & right.zeros))
        if mnemonic in ('lsls', 'lsrs') and ops[-1].type == 2:
            amount = ops[-1].imm
            if not 0 <= amount < 32:
                return None
            if mnemonic == 'lsls':
                return bits_value(left.ones << amount, (left.zeros << amount) | ((1 << amount) - 1))
            return bits_value(left.ones >> amount,
                              (left.zeros >> amount) | (WORD_MASK & ~(WORD_MASK >> amount)))
        return None

    def _register_write(self, insn, registers):
        """Identify a single register write and bound its possible values."""
        mnemonic, ops = insn.mnemonic, insn.operands
        if mnemonic in LOADS:
            mem = ops[1].mem
            addresses = registers.get(mem.base)
            if isinstance(addresses, KnownBits):
                addresses = None
            if insn.reg_name(mem.base) == 'pc':
                addresses = ((insn.address + 4) & ~3,)
            indices = registers.get(mem.index) if mem.index else (0,)
            if isinstance(indices, KnownBits):
                indices = None
            typ, signed = LOADS[mnemonic]
            width = WIDTH[typ]
            load_range = range(1 << (width * 8)) if not signed and width < 4 else None
            if (addresses is None or indices is None
                    or isinstance(addresses, range) or isinstance(indices, range)):
                return ops[0].reg, load_range
            values = set()
            for base in addresses:
                for index in indices:
                    address = (base + index + mem.disp) & WORD_MASK
                    offset = address - self.base
                    # RAM, cartridge I/O and mirrored addresses are unknown.
                    if not 0x100 <= offset <= len(self.rom) - width or address % width:
                        return ops[0].reg, load_range
                    value = int.from_bytes(self.rom[offset:offset + width], 'little', signed=signed)
                    values.add(value & WORD_MASK)
            return ops[0].reg, frozenset(values) if len(values) <= MAX_REGISTER_VALUES else None
        if mnemonic in ('mov', 'movs'):
            if ops[1].type == 1 and isinstance(registers.get(ops[1].reg), KnownBits):
                return ops[0].reg, registers[ops[1].reg]
            return ops[0].reg, self._operand_values(ops[1], registers)
        if mnemonic == 'bics':
            return ops[0].reg, self._bit_write(mnemonic, ops, registers)
        if mnemonic not in CONSTANT_THUMB_OPERATIONS:
            return None
        left, right = (self._operand_values(op, registers) for op in ops[-2:])
        if mnemonic in THUMB_SHIFTS and ops[-1].type == 1:
            # Register shift amounts use their low byte. A range of amounts
            # can wrap across that byte, so only normalize enumerated values.
            if not isinstance(right, frozenset):
                return ops[0].reg, None
            right = frozenset(amount & 0xFF for amount in right)
        value = self._arithmetic_values(mnemonic, left, right)
        if mnemonic in BIT_OPERATIONS and (value is None or not isinstance(value, frozenset)
                                           or len(value) > 1):
            # Known bits can pin a result that value sets only bound, such
            # as (x | m) & m for an unknown x.
            bits = self._bit_write(mnemonic, ops, registers)
            if bits is not None and (value is None or isinstance(bits, frozenset)):
                value = bits
        return ops[0].reg, value

    def _arithmetic_values(self, mnemonic, left, right):
        if mnemonic == 'lsrs' and left is None and right is not None:
            left = range(WORD_MASK + 1)
        if mnemonic == 'ands':
            if left is None and right is not None:
                left = range(WORD_MASK + 1)
            elif right is None and left is not None:
                right = range(WORD_MASK + 1)
        if left is None or right is None:
            return None
        operation = CONSTANT_THUMB_OPERATIONS[mnemonic]
        if isinstance(left, range) or isinstance(right, range):
            return self._arithmetic_range(mnemonic, operation, left, right)
        values = frozenset(operation(a, b) & WORD_MASK for a in left for b in right)
        return values if len(values) <= MAX_REGISTER_VALUES else None

    @staticmethod
    def _result_flags(values, prior):
        # Each group of four states shares N and Z. Project the old flags
        # onto C and V, then apply that set to each possible result class.
        cv = (prior | (prior >> 4) | (prior >> 8) | (prior >> 12)) & 0xF
        if values is None:
            return cv * 0x0111
        if isinstance(values, KnownBits):
            zero = not values.ones
            negative = not values.zeros & SIGN_BIT
            positive = not values.ones & SIGN_BIT and bool(~values.zeros & (SIGN_BIT - 1))
            return ((cv if positive else 0) | ((cv << 4) if zero else 0)
                    | ((cv << 8) if negative else 0))
        if isinstance(values, range):
            positive = values.start < SIGN_BIT and values.stop > 1
            negative = values.stop > SIGN_BIT
        else:
            positive = any(0 < value < SIGN_BIT for value in values)
            negative = any(value >= SIGN_BIT for value in values)
        return ((cv if positive else 0) | ((cv << 4) if 0 in values else 0)
                | ((cv << 8) if negative else 0))

    @staticmethod
    def _arithmetic_range(mnemonic, operation, left, right):
        a_min, a_max = (left.start, left.stop - 1) if isinstance(left, range) else (min(left), max(left))
        b_min, b_max = (right.start, right.stop - 1) if isinstance(right, range) else (min(right), max(right))
        if mnemonic in ('add', 'adds'):
            low, high = a_min + b_min, a_max + b_max
        elif mnemonic in ('sub', 'subs'):
            low, high = a_min - b_max, a_max - b_min
        elif mnemonic == 'ands':
            if a_min == a_max or b_min == b_max:
                mask = a_min if a_min == a_max else b_min
                if (1 << mask.bit_count()) <= MAX_REGISTER_VALUES:
                    values = {0}
                    submask = mask
                    while submask:
                        values.add(submask)
                        submask = (submask - 1) & mask
                    return frozenset(value for value in values if value <= min(a_max, b_max))
            low, high = 0, min(a_max, b_max)
        elif mnemonic in THUMB_SHIFTS and b_min == b_max:
            if mnemonic == 'asrs' and a_min >= SIGN_BIT:
                low = operation(a_min, b_min) & WORD_MASK
                high = operation(a_max, b_max) & WORD_MASK
            elif mnemonic == 'asrs' and a_max >= SIGN_BIT:
                return None
            elif b_min >= 32 and mnemonic != 'asrs':
                return frozenset((0,))
            else:
                low, high = operation(a_min, b_min), operation(a_max, b_max)
        else:
            return None
        # A wrapped interval can cross zero. Discard the bound in that case.
        if low < 0 or high > WORD_MASK:
            return None
        values = range(low, high + 1)
        return frozenset(values) if len(values) <= MAX_REGISTER_VALUES else values

    @staticmethod
    def _compare_flag(left, right):
        difference = (left - right) & WORD_MASK
        overflow = ((left ^ right) & (left ^ difference)) >> 31
        nzcv = ((difference >> 31) << 3) | ((difference == 0) << 2)
        return 1 << (nzcv | ((left >= right) << 1) | overflow)

    def _compare_range(self, left, right, allowed=ALL_FLAG_STATES):
        """Partition a load range so CMP flags are constant within each slice."""
        range_on_left = isinstance(left, range)
        domain, other = (left, right) if range_on_left else (right, left)
        if not isinstance(other, frozenset) or len(other) != 1:
            return ALL_FLAG_STATES, domain
        constant, = other
        opposite = (constant + SIGN_BIT + (not range_on_left)) & WORD_MASK
        # The operands and subtraction result can each change sign. Equality
        # and the unsigned borrow can change at the comparison constant.
        cutoffs = sorted({domain.start, domain.stop} | {
            cut for cut in (SIGN_BIT, opposite, constant, constant + 1)
            if domain.start < cut < domain.stop
        })
        flags = 0
        accepted = []
        for start, stop in zip(cutoffs, cutoffs[1:]):
            outcome = (self._compare_flag(start, constant) if range_on_left
                       else self._compare_flag(constant, start))
            if outcome & allowed:
                flags |= outcome
                accepted.append((start, stop))
        if not accepted:
            return 0, domain
        narrowed = range(accepted[0][0], accepted[-1][1])
        return flags, frozenset(narrowed) if len(narrowed) <= MAX_REGISTER_VALUES else narrowed

    def _compare_operands(self, insn, registers):
        operands = insn.operands[-2:]
        values = [self._operand_values(op, registers) for op in operands]
        for index, operand in enumerate(operands):
            other = values[1 - index]
            if (values[index] is None and isinstance(other, frozenset) and len(other) == 1
                    and operand.type == 1 and insn.reg_name(operand.reg) != 'pc'):
                values[index] = range(WORD_MASK + 1)
        return values

    def _compare_flags(self, insn, registers):
        operand, constant = insn.operands[-2:]
        bits = registers.get(operand.reg) if operand.type == 1 else None
        if isinstance(bits, KnownBits) and constant.type == 2 and constant.imm == 0:
            # CMP x, #0 sets C and clears V; N and Z follow the known bits.
            flags = 0
            if not bits.ones:
                flags |= self._compare_flag(0, 0)
            if not bits.ones & SIGN_BIT and ~bits.zeros & (SIGN_BIT - 1):
                flags |= self._compare_flag(1, 0)
            if not bits.zeros & SIGN_BIT:
                flags |= self._compare_flag(SIGN_BIT, 0)
            return flags
        left, right = self._compare_operands(insn, registers)
        if isinstance(left, range) or isinstance(right, range):
            return self._compare_range(left, right)[0]
        if left is not None and right is not None:
            flags = 0
            for a in left:
                for b in right:
                    flags |= self._compare_flag(a, b)
            return flags
        if right == {0}:
            return (1 << 2) | (1 << 6) | (1 << 10)
        return ALL_FLAG_STATES

    @staticmethod
    def _register_copies(insn, reg, copies):
        """Update the pairs of registers guaranteed to hold equal values."""
        mnemonic, operands = insn.mnemonic, insn.operands
        source = None
        if mnemonic in ('mov', 'movs') and operands[1].type == 1:
            source = operands[1].reg
        elif (mnemonic in ('adds', 'subs') and len(operands) == 3
              and operands[1].type == 1 and operands[2].type == 2
              and operands[2].imm == 0):
            source = operands[1].reg
        if source is not None:
            if source == reg:
                return copies
            if any(insn.reg_name(r) in ('pc', 'sp') for r in (reg, source)):
                source = None
        retained = frozenset(pair for pair in copies if reg not in pair)
        if source is None:
            return retained
        peers = {source}
        for a, b in retained:
            if a == source:
                peers.add(b)
            elif b == source:
                peers.add(a)
        return retained | {tuple(sorted((reg, peer))) for peer in peers}

    def _refine_compare(self, insn, flags, registers, copies):
        operands = insn.operands
        left, right = self._compare_operands(insn, registers)
        if isinstance(left, range) or isinstance(right, range):
            _, domain = self._compare_range(left, right, flags)
            operand = operands[0 if isinstance(left, range) else 1]
            if len(domain) == WORD_MASK + 1:
                return registers
            bounds = {operand.reg: domain}
        else:
            if left is None or right is None:
                if flags & CONDITION_FLAGS['bne'] or (left is None and right is None):
                    return registers
                # A zero CMP result means both operands had the same value.
                pairs = ((value, value) for value in (left if left is not None else right))
            else:
                pairs = ((a, b) for a in left for b in right if flags & self._compare_flag(a, b))
            bounds = {operand.reg: frozenset(possible)
                      for operand, possible in zip(operands, zip(*pairs))
                      if operand.type == 1 and insn.reg_name(operand.reg) != 'pc'}
        if not bounds:
            return registers
        updated = {**registers, **bounds}
        for a, b in copies:
            if a in bounds and b not in bounds:
                updated[b] = bounds[a]
            elif b in bounds and a not in bounds:
                updated[a] = bounds[b]
        return updated

    @staticmethod
    def _join_states(prior, state, visits):
        """Join two branch-analysis states at one address."""
        prior_flags, prior_registers, prior_comparison, prior_copies, prior_relations = prior
        flags, incoming, comparison, copies, relations = state
        flags |= prior_flags
        copies &= prior_copies
        relations = {pair: mask | prior_relations[pair]
                     for pair, mask in relations.items() if pair in prior_relations}
        if comparison != prior_comparison:
            comparison = None
        joined = {}
        for reg in prior_registers.keys() & incoming.keys():
            before, after = prior_registers[reg], incoming[reg]
            if isinstance(before, KnownBits) or isinstance(after, KnownBits):
                a, b = known_bits(before), known_bits(after)
                bits = bits_value(a.ones & b.ones, a.zeros & b.zeros)
                if bits is not None:
                    joined[reg] = bits
            elif isinstance(before, range) or isinstance(after, range):
                domain, other = (before, after) if isinstance(before, range) else (after, before)
                lo, hi = (other.start, other.stop - 1) if isinstance(other, range) else (min(other), max(other))
                if lo in domain and hi in domain:
                    joined[reg] = domain
                elif isinstance(other, range) and domain.start in other and domain.stop - 1 in other:
                    joined[reg] = other
                elif visits < HULL_VISITS and domain and other:
                    joined[reg] = value_hull(before, after)
            else:
                values = before | after
                if len(values) <= MAX_REGISTER_VALUES:
                    joined[reg] = values
                elif visits < HULL_VISITS:
                    joined[reg] = value_hull(before, after)
        return (flags, joined, comparison, copies, relations)

    def branch_outcomes(self, entry, graph, branches):
        """Find reachable branch edges using bounded register sets and NZCV states.

        The states on entry to each address stay in branch_states, or None
        when the analysis did not run.
        """
        self.branch_states = None
        if not branches or any(step.arm_step is not None for step in graph.values()):
            return branches

        predecessors = {pc: [] for pc in branches}
        for pc, step in graph.items():
            for target in step.successors:
                if target in predecessors:
                    predecessors[target].append(pc)
        comparisons = {pc: graph[pred[0]].insn for pc, pred in predecessors.items()
                       if pc != entry and len(pred) == 1 and graph[pred[0]].insn.mnemonic == 'cmp'}
        start = (ALL_FLAG_STATES, {}, None, frozenset(), {})
        # Each address keeps up to PATH_STATES separate states, so values set
        # together on one path stay together. Further states join the last.
        possible = {entry: [start]}
        reached = {pc: set() for pc in branches}
        visits = {}
        pending = deque([(entry, start)])
        while pending:
            pc, state = pending.popleft()
            step = graph[pc]
            insn = step.insn
            mnemonic = insn.mnemonic
            flags, registers, comparison, copies, relations = state
            condition = CONDITION_FLAGS.get(mnemonic)
            if condition is not None:
                edge_flags = (flags & condition, flags & ~condition)
            else:
                if mnemonic == 'cmp':
                    operands = tuple((op.type, op.imm if op.type == 2 else op.reg)
                                     for op in insn.operands
                                     if op.type == 2 or (op.type == 1 and insn.reg_name(op.reg) != 'pc'))
                    # Repeating CMP after a branch preserves its known flags
                    # as long as the compared operands have not changed.
                    compared = self._compare_flags(insn, registers)
                    if operands == comparison:
                        flags &= compared
                    elif comparison is not None and len(operands) == 2 and operands == comparison[::-1]:
                        flags = swapped_compare_flags(flags) & compared
                    else:
                        flags = compared
                    if len(operands) == 2:
                        # Earlier branches on the same operands still hold.
                        flags &= relations.get(operands, ALL_FLAG_STATES)
                        flags &= swapped_compare_flags(relations.get(operands[::-1], ALL_FLAG_STATES))
                    comparison = operands if len(operands) == 2 else None
                else:
                    _, written = insn.regs_access()
                    if mnemonic in ('bl', 'blx'):
                        written = set(written) | CALL_CLOBBERED_IDS
                    if relations:
                        unmodeled = (mnemonic not in FLAG_NEUTRAL_THUMB | FLAG_RESULT_THUMB
                                     and mnemonic not in ('bl', 'blx', 'tst', 'cmn')
                                     and mnemonic not in STORES)
                        relations = {} if unmodeled else {
                            pair: mask for pair, mask in relations.items()
                            if not any(kind == 1 and reg in written for kind, reg in pair)}
                    if comparison is not None:
                        if mnemonic not in FLAG_NEUTRAL_THUMB:
                            comparison = None
                        else:
                            if any(kind == 1 and reg in written for kind, reg in comparison):
                                comparison = None
                    write = self._register_write(insn, registers)
                    if mnemonic == 'tst':
                        left, right = (self._operand_values(op, registers) for op in insn.operands)
                        tested = self._arithmetic_values('ands', left, right)
                        if tested is None:
                            tested = self._bit_write('ands', insn.operands, registers)
                        flags = self._result_flags(tested, flags)
                    elif write is not None:
                        reg, value = write
                        copies = self._register_copies(insn, reg, copies)
                        if mnemonic in FLAG_RESULT_THUMB:
                            prior = flags if mnemonic in FLAG_PRESERVE_CV_THUMB else ALL_FLAG_STATES
                            flags = self._result_flags(value, prior)
                            if mnemonic == 'subs':
                                flags &= self._compare_flags(insn, registers)
                        if insn.reg_name(reg) != 'pc' and value != registers.get(reg):
                            registers = registers.copy()
                            if value is None:
                                del registers[reg]
                            else:
                                registers[reg] = value
                    elif mnemonic not in STORES and mnemonic not in ('b', 'nop'):
                        # Calls and other unmodeled writes invalidate known values.
                        # A call keeps the callee-saved registers, as the lifted
                        # C assumes of every callee.
                        if mnemonic in ('bl', 'blx'):
                            registers = {reg: value for reg, value in registers.items()
                                         if reg not in CALL_CLOBBERED_IDS}
                            copies = frozenset(pair for pair in copies
                                               if not set(pair) & CALL_CLOBBERED_IDS)
                        else:
                            registers = {}
                            copies = frozenset()
                        if mnemonic == 'bl' and insn.operands[0].type == 2:
                            returns = self.return_constants(insn.operands[0].imm)
                            if returns is not None:
                                registers = {**registers, arm_const.ARM_REG_R0: returns}
                    if mnemonic not in FLAG_NEUTRAL_THUMB and mnemonic not in FLAG_RESULT_THUMB:
                        flags = ALL_FLAG_STATES
                edge_flags = (flags,) * len(step.successors)
            for target, flags in zip(step.successors, edge_flags):
                if not flags:
                    continue
                if pc in reached:
                    reached[pc].add(target)
                incoming = (self._refine_compare(comparisons[pc], flags, registers, copies)
                            if pc in comparisons else registers)
                joined_comparison = comparison
                joined_copies = copies
                joined_relations = relations
                if comparison is not None and condition is not None:
                    joined_relations = {**relations, comparison: flags}
                incoming_state = (flags, incoming, joined_comparison, joined_copies, joined_relations)
                states = possible.setdefault(target, [])
                if incoming_state in states:
                    continue
                if len(states) < PATH_STATES:
                    states.append(incoming_state)
                    pending.append((target, incoming_state))
                    continue
                merged = self._join_states(states[-1], incoming_state, visits.get(target, 0))
                if merged == states[-1]:
                    continue
                states[-1] = merged
                visits[target] = visits.get(target, 0) + 1
                pending.append((target, merged))
        self.branch_states = possible
        return {pc: tuple(target for target in targets if target in reached[pc])
                for pc, targets in branches.items()}

    def mark_redzone(self, graph):
        preds = {pc: set() for pc in graph}
        for pc, step in graph.items():
            for target in step.successors:
                preds[target].add(pc)
        for pc, step in graph.items():
            if step.arm_step is not None or len(step.successors) != 1:
                continue
            nxt = step.successors[0]
            if preds.get(nxt) != {pc}:
                continue
            nstep = graph[nxt]
            if nstep.arm_step is not None:
                continue
            m, ops = step.insn.mnemonic, step.insn.operands
            nm, nops = nstep.insn.mnemonic, nstep.insn.operands
            if (m == 'push' and nm == 'add' and len(nops) >= 2
                    and nstep.insn.reg_name(nops[0].reg) == 'sp'
                    and nops[-1].type == 2 and nops[-1].imm == 4 * len(ops)):
                regs = tuple(REG_ALIASES.get(step.insn.reg_name(o.reg), step.insn.reg_name(o.reg)) for o in ops)
                if not any(r in ('lr', 'pc', 'sp') for r in regs):
                    step.redzone = ('save', regs)
                    nstep.redzone = ('nop', ())
            elif (m == 'sub' and len(ops) >= 2 and step.insn.reg_name(ops[0].reg) == 'sp'
                  and ops[-1].type == 2 and nm == 'pop' and ops[-1].imm == 4 * len(nops)):
                regs = tuple(REG_ALIASES.get(nstep.insn.reg_name(o.reg), nstep.insn.reg_name(o.reg)) for o in nops)
                if not any(r in ('lr', 'pc', 'sp') for r in regs):
                    step.redzone = ('nop', ())
                    nstep.redzone = ('restore', regs)

    def frames(self, graph, entry):
        # Track stack depth and saved return addresses independently of C locals.
        # A join must agree on its frame layout and on any pending return register.
        self.mark_redzone(graph)
        states = {entry: (0, (), None, None)}
        pending = deque([entry])
        while pending:
            pc = pending.popleft()
            depth, saved, ret, sp_save = states[pc]
            step = graph[pc]
            if step.arm_step is not None or step.redzone is not None or step.inline_arm_enter:
                state = (depth, saved, ret, sp_save)
                for target in step.successors:
                    if target not in states:
                        states[target] = state
                        pending.append(target)
                    elif states[target] != state:
                        raise Unsupported('inconsistent stack at branch join')
                continue
            insn = step.insn
            m, ops = insn.mnemonic, insn.operands
            names = [insn.reg_name(o.reg) if o.type == 1 else '' for o in ops]
            norm = [REG_ALIASES.get(n, n) for n in names]
            if ret is not None and not (m == 'bx' and names == [ret]) and not (m == 'add' and names[:1] == ['sp']):
                raise Unsupported('nonadjacent return register restore')
            if sp_save is not None:
                if m == 'mov' and len(norm) == 2 and norm[0] == 'sp' and norm[1] == sp_save:
                    sp_save = None
                elif m == 'bl' or not step.successors:
                    raise Unsupported('call or return with swapped sp')
            elif m == 'mov' and len(norm) == 2 and norm[1] == 'sp' and norm[0] == 'r9':
                sp_save = 'r9'
            elif m == 'push':
                saved += tuple((depth + 4 * i, reg) for i, reg in enumerate(reversed(names), 1))
                depth += 4 * len(names)
            elif m == 'pop':
                for reg in names:
                    if not saved or saved[-1][0] != depth:
                        raise Unsupported('unpaired pop')
                    _, origin = saved[-1]
                    saved = saved[:-1]
                    depth -= 4
                    if origin == 'lr':
                        ret = reg
            elif m in ('add', 'sub') and names[:1] == ['sp']:
                if len(ops) < 2 or ops[-1].type != 2:
                    raise Unsupported('dynamic stack adjustment')
                depth += ops[-1].imm * (1 if m == 'sub' else -1)
            if depth < 0 or depth > 1024 or (saved and depth < saved[-1][0]):
                raise Unsupported('invalid stack frame')
            if not step.successors:
                if (m == 'svc' and ops[0].imm == 0) or (m == 'bl' and ops[0].imm in self.noreturn_funcs):
                    continue
                if depth or saved:
                    raise Unsupported('unbalanced stack frame')
                if m == 'pop' and ret != 'pc':
                    raise Unsupported('pop pc does not restore lr')
                if m == 'bx' and names != [ret or 'lr']:
                    raise Unsupported('indirect branch')
            state = (depth, saved, ret, sp_save)
            for target in step.successors:
                if target not in states:
                    states[target] = state
                    pending.append(target)
                elif states[target] != state:
                    raise Unsupported('inconsistent stack at branch join')
        return states

    @staticmethod
    def stack_address(insn):
        m, ops = insn.mnemonic, insn.operands
        if len(ops) >= 2 and ops[1].type == 1 and insn.reg_name(ops[1].reg) == 'sp':
            if m == 'mov' and len(ops) == 2:
                return 0, None
            if m == 'add' and len(ops) == 3:
                if ops[2].type == 2:
                    return ops[2].imm, None
                if ops[2].type == 1:
                    return 0, ops[2]
        return None

    @staticmethod
    def incoming_argument_count(graph, frames, limit=8):
        """Count word arguments read directly above the routine's own frame.

        Routines without a configured stack ABI can still load their fifth and
        later arguments from the caller's outgoing area at `[sp, #depth + 4n]`.
        """
        count = 0
        for pc, step in graph.items():
            insn = step.insn
            if insn.mnemonic not in LOADS or len(insn.operands) < 2 or insn.operands[1].type != 3:
                continue
            mem = insn.operands[1].mem
            if insn.reg_name(mem.base) != 'sp' or mem.index:
                continue
            offset = mem.disp - frames[pc][0]
            if offset >= 0:
                count = max(count, offset // 4 + 1)
        return count if count <= limit else 0

    def incoming_loads(self, graph, frames, entry, count):
        if not count:
            return {}
        predecessors = {pc: set() for pc in graph}
        for pc, step in graph.items():
            for target in step.successors:
                predecessors[target].add(pc)
        loads = {}
        for pc, step in graph.items():
            insn = step.insn
            address = self.stack_address(insn)
            load_pc, base, displacement = pc, 'sp', 0
            if address is not None:
                displacement, index = address
                if not 0 <= displacement - frames[pc][0] < count * 4:
                    continue
                # Fold an address when a single straight-line load consumes it
                # and the base register is overwritten before any other read.
                if index is not None:
                    raise Unsupported('escaped incoming stack argument address')
                base = insn.reg_name(insn.operands[0].reg)
                cur = pc
                load_pc = None
                while True:
                    nxt = cur + graph[cur].insn.size
                    if graph[cur].successors != (nxt,) or nxt == entry or predecessors[nxt] != {cur}:
                        raise Unsupported('escaped incoming stack argument address')
                    cand = graph[nxt].insn
                    r_ids, w_ids = cand.regs_access()
                    r_names = {REG_ALIASES.get(cand.reg_name(r), cand.reg_name(r)) for r in r_ids}
                    w_names = {REG_ALIASES.get(cand.reg_name(r), cand.reg_name(r)) for r in w_ids}
                    if cand.mnemonic in LOADS and cand.reg_name(cand.operands[1].mem.base) == base and not cand.operands[1].mem.index:
                        load_pc = nxt
                        insn = cand
                        # Verify base is overwritten (by this load or a straight-line instruction before any read).
                        if base not in w_names:
                            probe = load_pc
                            while True:
                                pnxt = probe + graph[probe].insn.size
                                if graph[probe].successors != (pnxt,) or pnxt == entry or predecessors[pnxt] != {probe}:
                                    raise Unsupported('escaped incoming stack argument address')
                                pinsn = graph[pnxt].insn
                                pr, pw = pinsn.regs_access()
                                if base in {REG_ALIASES.get(pinsn.reg_name(r), pinsn.reg_name(r)) for r in pr}:
                                    raise Unsupported('escaped incoming stack argument address')
                                if base in {REG_ALIASES.get(pinsn.reg_name(r), pinsn.reg_name(r)) for r in pw}:
                                    break
                                probe = pnxt
                        break
                    if base in r_names or base in w_names or cand.mnemonic == 'bl':
                        raise Unsupported('escaped incoming stack argument address')
                    cur = nxt
            if insn.mnemonic not in LOADS:
                continue
            mem = insn.operands[1].mem
            if insn.reg_name(mem.base) != base:
                if address is not None:
                    raise Unsupported('escaped incoming stack argument address')
                continue
            offset = displacement + mem.disp - frames[pc][0]
            if 0 <= offset < count * 4 and not mem.index:
                ctype, _ = LOADS[insn.mnemonic]
                width = WIDTH[ctype]
                arg, byte = divmod(offset, 4)
                if not byte % width and byte + width <= 4:
                    expression = 'arg%d' % (arg + 5)
                    if byte:
                        expression = '(%s >> %du)' % (expression, byte * 8)
                    loads[load_pc] = '(%s)%s' % (ctype, expression)
                    if address is not None:
                        loads[pc] = None
                    continue
            if address is not None:
                raise Unsupported('unsupported incoming stack argument load')
        return loads

    def addressed_frame(self, graph, frames, incoming):
        if not any((pc not in incoming and frames[pc][3] is None and self.stack_address(step.insn) is not None
                    and not (step.insn.mnemonic == 'mov' and REG_ALIASES.get(step.insn.reg_name(step.insn.operands[0].reg), '') == 'r9'))
                   or (step.insn.mnemonic == 'bl' and step.insn.operands[0].imm in self.stack_call_widths)
                   for pc, step in graph.items()):
            return None
        allocations = [(frames[pc][0], step.insn.operands[-1].imm) for pc, step in graph.items()
                       if step.insn.mnemonic == 'sub'
                       and step.insn.reg_name(step.insn.operands[0].reg) == 'sp']
        if len(allocations) != 1 or not allocations[0][1]:
            raise Unsupported('addressed stack needs one fixed local allocation')
        saved_depth, size = allocations[0]
        return saved_depth + size, size

    @staticmethod
    def track_flags(graph):
        live = {pc: set() for pc in graph}
        changed = True
        while changed:
            changed = False
            for pc in sorted(graph, reverse=True):
                step = graph[pc]
                after = set().union(*(live[target] for target in step.successors))
                before = ((step.reads & FLAGS) | (after - step.writes - step.kills)
                          | (after & step.flag_preserves))
                if before != live[pc]:
                    live[pc] = before
                    changed = True
        for step in graph.values():
            after = set().union(*(live[target] for target in step.successors))
            step.reads.update(after & step.flag_preserves)
        return live

    @staticmethod
    def prune_copies(graph):
        # GCC uses low registers to move opaque callee-saved values to and
        # from the stack. ABI preservation is handled by the C compiler.
        live = {pc: set() for pc in graph}
        changed = True
        while changed:
            changed = False
            for pc in sorted(graph, reverse=True):
                step = graph[pc]
                after = set().union(*(live[target] for target in step.successors))
                before = step.reads | (after - step.writes - step.kills - step.copies.keys())
                before.update(src for dst, src in step.copies.items() if dst in after)
                if before != live[pc]:
                    live[pc] = before
                    changed = True
        for step in graph.values():
            after = set().union(*(live[target] for target in step.successors))
            for dst, src in step.copies.items():
                if dst in after:
                    step.reads.add(src)
                    step.writes.add(dst)
                    step.lines.append('%s = %s;' % (dst, src))

    def return_constants(self, target):
        """The constants a Thumb callee can return in r0, or None if any path is unknown.

        Only moves of immediates and their negation define r0. Calls and other
        writes leave it unknown until the next such move. Every exit must return
        through the saved link register with r0 defined.
        """
        if target in self.return_summaries:
            return self.return_summaries[target]
        self.return_summaries[target] = None
        try:
            graph, _, _ = self.decode(target, self.max_size)
        except Unsupported:
            return None
        r0, pc_reg, lr = arm_const.ARM_REG_R0, arm_const.ARM_REG_PC, arm_const.ARM_REG_LR
        # Each state is the set of r0 constants, or None while r0 is unknown.
        states = {target: None}
        pending = deque([target])
        returned = set()
        while pending:
            pc = pending.popleft()
            step = graph[pc]
            insn = step.insn
            values = states[pc]
            if step.arm_step is not None:
                return None
            ops = insn.operands
            _, written = insn.regs_access()
            if insn.mnemonic in ('movs', 'mov') and len(ops) == 2 and ops[0].reg == r0 and ops[1].type == 2:
                values = frozenset({ops[1].imm & WORD_MASK})
            elif (insn.mnemonic in ('rsbs', 'negs') and values is not None and ops and ops[0].reg == r0
                  and all(op.type == 2 and op.imm == 0 or op.type == 1 and op.reg == r0 for op in ops[1:])):
                values = frozenset(-value & WORD_MASK for value in values)
            elif insn.mnemonic in ('bl', 'blx', 'svc') or r0 in written:
                values = None
            if not step.successors:
                previous = graph.get(pc - 2)
                regular = (insn.mnemonic == 'pop' and any(op.reg == pc_reg for op in ops)
                           or insn.mnemonic == 'bx' and (ops[0].reg == lr
                               or previous is not None and previous.insn.mnemonic == 'pop'
                               and any(op.reg == ops[0].reg for op in previous.insn.operands)))
                if not regular or values is None or step.dispatch:
                    return None
                returned |= values
                continue
            for succ in step.successors:
                if succ not in graph:
                    return None
                if succ in states:
                    prior = states[succ]
                    merged = None if prior is None or values is None else prior | values
                    if merged == prior:
                        continue
                    if merged is not None and len(merged) > MAX_REGISTER_VALUES:
                        merged = None
                    states[succ] = merged
                else:
                    states[succ] = values
                pending.append(succ)
        result = frozenset(returned) if returned else None
        self.return_summaries[target] = result
        return result

    def callee_summary(self, target):
        unknown = (tuple(sorted(ARGS)), CALL_CLOBBERS)
        if target in self.call_summaries:
            return self.call_summaries[target]
        if target in self.active_summaries or len(self.active_summaries) >= 24:
            self._summary_truncated = True
            return unknown
        self.active_summaries.add(target)
        outer_truncated = getattr(self, '_summary_truncated', False)
        self._summary_truncated = False
        try:
            graph, occupied, _ = self.decode(target, self.max_size)
            frames = self.frames(graph, target)
            incoming = self.incoming_loads(graph, frames, target, self.stack_args.get(target, 0))
            local_frame = self.addressed_frame(graph, frames, incoming)
            literals, callees = set(), {}
            for pc, step in graph.items():
                self.lower(step, frames[pc], True, literals, callees, local_frame, incoming,
                           summarize=True)
            if literals & occupied:
                raise Unsupported('literal overlaps reachable code')
            # Include physical writes hidden by C stack/return lowering, such
            # as the low register that receives a saved return address.
            clobbers = set()
            for step in graph.values():
                physical_writes = (step.insn.reg_name(reg) for reg in step.insn.regs_access()[1])
                clobbers.update(step.writes | step.kills)
                clobbers.update(REG_ALIASES.get(reg, reg) for reg in physical_writes)
            live_flags = self.track_flags(graph)
            self.prune_copies(graph)
            self.prune_dead_masks(graph, live_flags)
            self.narrow_site_arities(graph, target)
            used = set()
            at = {target: set()}
            pending = deque([target])
            while pending:
                pc = pending.popleft()
                step = graph[pc]
                incoming = at[pc]
                used.update((step.reads & ARGS) - incoming)
                after = incoming | (step.writes & ARGS) | (step.kills & ARGS)
                for succ in step.successors:
                    merged = at.get(succ, after) & after
                    if succ not in at or merged != at[succ]:
                        at[succ] = merged
                        pending.append(succ)
            summary = (tuple(sorted(used)), clobbers & CALL_CLOBBERS)
        except Unsupported:
            summary = unknown
            raw = self.raw_inputs(target)
            if raw is not None:
                summary = (raw, CALL_CLOBBERS)
                self.raw_summaries.add(target)
        finally:
            truncated = self._summary_truncated
            self._summary_truncated = outer_truncated or truncated
            self.active_summaries.remove(target)
        if not truncated:
            self.call_summaries[target] = summary
        return summary

    def raw_inputs(self, target):
        """Argument registers live at entry, from the decoded instructions.

        This is for callees that do not lift to ABI C. A call to a callee
        that lifts with an ABI summary defines the call-clobbered registers;
        a call to another raw callee defines none, because such helpers can
        return values in any register. BIOS calls read r0-r3.
        """
        try:
            graph, _, _ = self.decode(target, self.max_size)
        except Unsupported:
            return None
        # Inline ARM is decoded as opaque steps without register accesses.
        if any(step.arm_step is not None or step.inline_arm_enter or step.insn.mnemonic == 'arm'
               for step in graph.values()):
            return None
        uses, kills = {}, {}
        for pc, step in graph.items():
            insn = step.insn
            if insn.mnemonic == 'bl' and step.indirect_register is None and not step.long_branch:
                callee = insn.operands[0].imm
                inputs, _ = self.callee_summary(callee)
                uses[pc] = set(inputs)
                kills[pc] = set() if callee in self.raw_summaries else CALL_CLOBBERS | {'r0'}
            elif insn.mnemonic == 'bl' and step.indirect_register is not None:
                uses[pc] = set(ARGS) | {'r%d' % step.indirect_register}
                kills[pc] = CALL_CLOBBERS | {'r0'}
            elif insn.mnemonic == 'svc':
                uses[pc], kills[pc] = set(ARGS), set()
            else:
                read, written = insn.regs_access()
                names = lambda regs: {REG_ALIASES.get(insn.reg_name(r), insn.reg_name(r)) for r in regs}
                uses[pc], kills[pc] = names(read), names(written)
        live = {pc: set() for pc in graph}
        changed = True
        while changed:
            changed = False
            for pc in sorted(graph, reverse=True):
                after = set().union(*(live[succ] for succ in graph[pc].successors if succ in live))
                before = uses[pc] | (after - kills[pc])
                if before != live[pc]:
                    live[pc] = before
                    changed = True
        return tuple(sorted(live[target] & ARGS))

    def callback_inputs(self, target):
        if (not target & 1 or target - 1 in self.stack_args
                or target - 1 in self.wide_callees or target - 1 in self.void_callees):
            return tuple(sorted(ARGS))
        return self.callee_summary(target - 1)[0]

    def callback_arity(self, step):
        pc = step.insn.address
        if pc in self.callback_arities:
            return self.callback_arities[pc]
        if pc in self.site_arities:
            return self.site_arities[pc]
        if self.infer_thunk_arity and step.indirect_register < 4 and step.insn.mnemonic == 'bl':
            return step.indirect_register
        return 4

    @staticmethod
    def callback_type(arity):
        return 'Callback' if arity == 4 else 'Callback%d' % arity

    def prune_dead_masks(self, graph, live_flags):
        # GCC initializes narrow bitfields in an uninitialized register with
        # `ldr rM, =mask; ands rD, rM; orrs rD, rV`. When none of the bits
        # kept by `mask` can ever be read downstream, the `ands` is dead.
        preds = {pc: [] for pc in graph}
        for pc, step in graph.items():
            for succ in step.successors:
                preds[succ].append(pc)
        const_masks = {}
        for pc, step in graph.items():
            insn = step.insn
            if insn.mnemonic == 'ands' and len(insn.operands) == 2 and len(preds[pc]) == 1:
                rm = insn.reg_name(insn.operands[1].reg)
                prev = graph[preds[pc][0]].insn
                if prev.mnemonic == 'ldr' and prev.reg_name(prev.operands[0].reg) == rm and prev.reg_name(prev.operands[1].mem.base) == 'pc':
                    lit = self._lit_addr(prev, prev.operands[1].mem.disp)
                    const_masks[pc] = int.from_bytes(self.rom[lit - self.base:lit - self.base + 4], 'little')
                elif prev.mnemonic == 'movs' and prev.reg_name(prev.operands[0].reg) == rm and prev.operands[1].type == 2:
                    const_masks[pc] = prev.operands[1].imm
                elif prev.mnemonic == 'rsbs' and prev.reg_name(prev.operands[0].reg) == rm and prev.reg_name(prev.operands[1].reg) == rm and len(preds[prev.address]) == 1:
                    prev2 = graph[preds[prev.address][0]].insn
                    if prev2.mnemonic == 'movs' and prev2.reg_name(prev2.operands[0].reg) == rm and prev2.operands[1].type == 2:
                        const_masks[pc] = (-prev2.operands[1].imm) & 0xFFFFFFFF
        for pc, mask in const_masks.items():
            step = graph[pc]
            insn = step.insn
            if any(live_flags[t] for t in step.successors):
                continue
            rd = insn.reg_name(insn.operands[0].reg)
            rm = insn.reg_name(insn.operands[1].reg)
            live_bits = {p: 0 for p in graph}
            changed = True
            while changed:
                changed = False
                for p in sorted(graph, reverse=True):
                    if p == pc:
                        continue
                    s = graph[p]
                    after = 0
                    for t in s.successors:
                        after |= live_bits[t]
                    if rd in s.reads:
                        si = s.insn
                        if si.mnemonic == 'lsls' and len(si.operands) == 3 and si.operands[2].type == 2 and si.reg_name(si.operands[1].reg) == rd:
                            need = 0xFFFFFFFF >> si.operands[2].imm
                            before = need | (0 if si.reg_name(si.operands[0].reg) == rd else after)
                        elif si.mnemonic == 'orrs' and len(si.operands) == 2 and si.reg_name(si.operands[0].reg) == rd and si.reg_name(si.operands[1].reg) != rd:
                            before = after
                        elif si.mnemonic == 'ands' and p in const_masks and si.reg_name(si.operands[0].reg) == rd and si.reg_name(si.operands[1].reg) != rd:
                            before = after & const_masks[p]
                        elif si.mnemonic == 'strh' and si.reg_name(si.operands[0].reg) == rd and si.reg_name(si.operands[1].mem.base) != rd:
                            before = after | 0x0000FFFF
                        elif si.mnemonic == 'strb' and si.reg_name(si.operands[0].reg) == rd and si.reg_name(si.operands[1].mem.base) != rd:
                            before = after | 0x000000FF
                        else:
                            before = 0xFFFFFFFF
                    elif rd in s.writes or rd in s.kills:
                        before = 0
                    else:
                        before = after
                    if before != live_bits[p]:
                        live_bits[p] = before
                        changed = True
            after_mask = 0
            for t in step.successors:
                after_mask |= live_bits[t]
            if (after_mask & mask) == 0:
                step.reads.discard(rd)
                step.reads.discard(rm)
                step.writes = {rd}
                step.flag_lines.clear()
                step.lines = ['%s = 0u;' % rd]

    def narrow_site_arities(self, graph, entry, extra_defined=()):
        """Limit unconfigured indirect calls to the defined argument prefix.

        A callback reached through `_call_via_rN` or a private `bx rN` thunk has
        no static target. Registers left undefined by an earlier call cannot
        carry an argument the caller computed, so the call passes only the
        leading argument registers defined on every path. The verifier aborts
        if the actual target reads a register beyond that arity.
        """
        changed = False
        while True:
            try:
                self.check_inputs(graph, entry, extra_defined)
                return changed
            except UndefinedInputs as error:
                step = graph[error.pc]
                required = step.required_args
                if (required is not None and error.missing <= set(step.call_args)
                        and not error.missing & required):
                    name, arguments = step.call_text
                    narrowed = [('0u' if 'r%d' % i in error.missing else value) if i < 4 else value
                                for i, value in enumerate(arguments)]
                    old, new = ('%s(%s)' % (name, ', '.join(args)) for args in (arguments, narrowed))
                    step.lines = [line.replace(old, new) for line in step.lines]
                    step.call_text = (name, narrowed)
                    step.call_args = tuple(r for r in step.call_args if r not in error.missing)
                    step.reads -= error.missing
                    changed = True
                    continue
                if (step.indirect_register is None or step.insn.mnemonic != 'bl'
                        or error.pc in self.callback_arities
                        or not error.missing <= set(step.call_args)
                        or 'r%d' % step.indirect_register in error.missing):
                    raise
                arity = 0
                while arity < len(step.call_args) and step.call_args[arity] in error.state:
                    arity += 1
                self.site_arities[error.pc] = arity
                step.call_args = step.call_args[:arity]
                step.reads -= error.missing
                target = 'r%d' % step.indirect_register
                arguments = ', '.join(step.call_args)
                call = 'r0 = ((%s)%s)(%s);' % (self.callback_type(arity), target, arguments)
                step.lines = [call if line.startswith('r0 = ((Callback') else line
                              for line in step.lines]
                changed = True

    @staticmethod
    def check_inputs(graph, entry, extra_defined=()):
        # Definite assignment across all incoming paths (including loop edges).
        at = {entry: ARGS.copy() | set(extra_defined)}
        pending = deque([entry])
        while pending:
            pc = pending.popleft()
            step = graph[pc]
            state = at[pc]
            missing = step.reads - state
            if missing:
                raise UndefinedInputs(pc, missing, state)
            after = (state - step.kills) | step.writes
            for target in step.successors:
                incoming = at.get(target, after)
                merged = incoming & after
                if target not in at or merged != incoming:
                    at[target] = merged
                    pending.append(target)

    def lower(self, step, frame, volatile, literals, callees, local_frame, incoming, summarize=False):
        insn = step.insn
        m, ops = insn.mnemonic, insn.operands
        depth, saved, ret, sp_save = frame

        def reg(op):
            name = insn.reg_name(op.reg) if op.type == 1 else ''
            name = REG_ALIASES.get(name, name)
            if name not in REGS:
                raise Unsupported('unsupported register in ' + m)
            return name

        def read(name):
            step.reads.add(name)
            return name

        def value(op):
            if op.type == 2:
                return '0x%Xu' % (op.imm & 0xFFFFFFFF)
            return read(reg(op))

        def assign(name, expr):
            step.writes.add(name)
            step.lines.append('%s = %s;' % (name, expr))

        def flags(exprs):
            for name, expr in exprs.items():
                step.writes.add(name)
                step.flag_lines[name] = '%s = %s;' % (name, expr)

        def nz(expr):
            flags({'n': '((%s) >> 31)' % expr, 'z': '((%s) == 0)' % expr})

        def arithmetic_flags(op, a, b, result, with_carry=False):
            nz(result)
            if with_carry:
                carry = ('%s < %s || (carry_in && %s == %s)' % (result, a, result, a) if op == '+'
                         else '%s > %s || (carry_in && %s == %s)' % (a, b, a, b))
            else:
                carry = '%s < %s' % (result, a) if op == '+' else '%s >= %s' % (a, b)
            overflow = ('(~(%s ^ %s) & (%s ^ %s)) >> 31' if op == '+'
                        else '((%s ^ %s) & (%s ^ %s)) >> 31')
            flags({'c': carry, 'v': overflow % (a, b, a, result)})

        def frame_word(disp):
            frame_depth, size = local_frame
            index = frame_depth - depth + disp
            if (depth < frame_depth or not 0 <= index < size or index % 4
                    or any(depth - disp == off for off, _ in saved)):
                raise Unsupported('address outside fixed local allocation')
            return 'frame[%d]' % (index // 4)

        def memref(mem, ctype):
            base = insn.reg_name(mem.base)
            if base == 'sp':
                offset = depth - mem.disp
                if (mem.index or WIDTH[ctype] != 4 or offset <= 0 or offset > depth
                        or offset % 4 or any(offset == off for off, _ in saved)):
                    raise Unsupported('aliased or out-of-frame stack access')
                if local_frame:
                    return frame_word(mem.disp)
                return 'slot_%d' % offset
            if base not in REGS:
                raise Unsupported('unsupported memory base')
            ptr = read(base)
            if mem.index:
                index = insn.reg_name(mem.index)
                if index not in REGS or mem.scale != 1:
                    raise Unsupported('unsupported memory index')
                ptr += ' + ' + read(index)
            if mem.disp:
                ptr += ' + %du' % mem.disp
            return '*(%s%s *)(%s)' % ('volatile ' if volatile else '', ctype, ptr)

        if m == 'b' or m == 'nop' or step.long_branch or step.inline_arm_enter:
            return
        if step.redzone is not None:
            kind, regs = step.redzone
            if kind == 'save':
                for i, r in enumerate(regs):
                    step.copies['slot_rz%d' % i] = r
            elif kind == 'restore':
                for i, r in enumerate(regs):
                    step.copies[r] = 'slot_rz%d' % i
            return
        if step.arm_step is not None:
            from lift_arm import predicate as arm_predicate
            cond, alines, areads, awrites, akills = step.arm_step
            if step.arm_sp_load is not None:
                cond, rd, off = step.arm_sp_load
                if off >= depth:
                    arg_idx = (off - depth) // 4
                    expr = 'arg%d' % (5 + arg_idx)
                    alines = ['%s = %s;' % (rd, expr)]
                else:
                    slot = 'slot_%d' % (depth - off)
                    areads = {slot}
                    alines = ['%s = %s;' % (rd, slot)]
            step.reads.update(areads)
            step.writes.update(awrites)
            step.kills.update(akills)
            if cond < 14:
                step.lines.append('if (%s) {' % arm_predicate(cond))
                step.lines.extend('    ' + line for line in alines)
                step.lines.append('}')
            else:
                if alines and len(step.successors) == 1 and alines[-1].startswith('goto '):
                    alines = alines[:-1]
                step.lines.extend(alines)
            return
        if sp_save is None and m == 'mov' and len(ops) == 2 and ops[1].type == 1 and insn.reg_name(ops[1].reg) == 'sp' and REG_ALIASES.get(insn.reg_name(ops[0].reg), '') == 'r9':
            return
        if sp_save is not None:
            if m == 'mov' and len(ops) == 2 and ops[0].type == 1 and insn.reg_name(ops[0].reg) == 'sp':
                if REG_ALIASES.get(insn.reg_name(ops[1].reg), '') == sp_save:
                    return
                step.lines.append('sp_tmp = %s;' % read(reg(ops[1])))
                return
            if m == 'mov' and len(ops) == 2 and ops[1].type == 1 and insn.reg_name(ops[1].reg) == 'sp':
                assign(reg(ops[0]), 'sp_tmp')
                return
            if m == 'pop':
                q = 'volatile ' if volatile else ''
                for i, op in enumerate(ops):
                    assign(reg(op), '*(%sunsigned int *)(sp_tmp + %du)' % (q, 4 * i))
                step.lines.append('sp_tmp += %du;' % (4 * len(ops)))
                return
            if m == 'push':
                q = 'volatile ' if volatile else ''
                step.lines.append('sp_tmp -= %du;' % (4 * len(ops)))
                for i, op in enumerate(ops):
                    step.lines.append('*(%sunsigned int *)(sp_tmp + %du) = %s;' % (q, 4 * i, read(reg(op))))
                return
        if insn.address in incoming:
            expr = incoming[insn.address]
            if expr is not None:
                assign(reg(ops[0]), '(unsigned int)%s' % expr)
            return
        if step.link_setup == 'load_pc':
            assign(reg(ops[0]), '0x%Xu' % (insn.address + 4))
            return
        if step.link_setup == 'set_lr':
            return
        if step.indirect_register is not None:
            if not any(name == 'lr' for _, name in saved):
                raise Unsupported('indirect call before saving lr')
            target = read('r%d' % step.indirect_register)
            arity = self.callback_arity(step)
            step.call_args = tuple(sorted(ARGS))[:arity]
            arguments = ', '.join(read(r) for r in step.call_args)
            assign('r0', '((%s)%s)(%s)' % (self.callback_type(arity), target, arguments))
            clobbers = CALL_CLOBBERS - {'r12'} if insn.address in self.preserve_ip_sites else CALL_CLOBBERS
            step.kills.update(clobbers | FLAGS)
            return
        if step.dispatch:
            register = read(step.dispatch)
            for target in step.successors[:-1]:
                step.lines.append('if (%s == 0x%Xu) goto L_%08X;' % (register, target, target))
            step.lines.append('goto L_%08X;' % step.successors[-1])
            return
        if m.startswith('b') and m[1:] in CONDITIONS:
            predicate = CONDITIONS[m[1:]]
            step.reads.update(ch for ch in predicate if ch in FLAGS)
            yes, _ = step.successors
            step.lines.append('if (%s) goto L_%08X;' % (predicate, yes))
            return
        if m in ('push', 'pop'):
            for i, op in enumerate(ops):
                name = insn.reg_name(op.reg)
                if name in ('lr', 'pc') or (m == 'pop' and saved[-1-i][1] == 'lr'):
                    continue
                if m == 'push':
                    slot = 'slot_%d' % (depth + 4 * (len(ops) - i))
                    step.copies[slot] = name
                else:
                    slot = 'slot_%d' % (depth - 4 * i)
                    step.copies[name] = slot
            if not step.successors:
                if 'r0' in step.copies:
                    assign('r0', read(step.copies.pop('r0')))
                else:
                    read('r0')
                step.lines.append('return r0;')
            return
        if not step.successors and m != 'bl':
            if m == 'svc' and ops[0].imm == 0:
                step.lines.append('bios_soft_reset();')
                step.lines.append('return;')
                return
            step.lines.append('return;' if ret == 'r0' else 'return %s;' % read('r0'))
            return
        if m in ('add', 'sub') and insn.reg_name(ops[0].reg) == 'sp':
            if m == 'sub':
                step.kills.update('slot_%d' % i for i in range(depth + 4, depth + ops[-1].imm + 1, 4))
            return
        stack_address = self.stack_address(insn)
        if stack_address is not None:
            disp, index = stack_address
            expr = '(unsigned int)&%s' % frame_word(disp)
            if index is not None:
                expr += ' + ' + value(index)
            assign(reg(ops[0]), expr)
            return
        if m == 'svc':
            service = ops[0].imm
            if service == 0:
                step.lines.append('bios_soft_reset();')
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            elif service == 3:
                step.lines.append('bios_stop();')
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            elif service == 5:
                step.lines.append('bios_vblank_wait();')
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            elif service == 6:
                # Div returns the quotient in r0, the remainder in r1 and the
                # absolute quotient in r3; r3 holds the numerator meanwhile.
                assign('r3', read('r0'))
                assign('r0', 'bios_div((int)r3, (int)%s)' % read('r1'))
                assign('r1', 'r3 - r0 * r1')
                assign('r3', '((int)r0 < 0 ? 0u - r0 : r0)')
            elif service == 0xA:
                assign('r0', 'bios_arctan2((int)%s, (int)%s)' % (read('r0'), read('r1')))
                step.kills.update(('r1', 'r3'))
            elif service == 8:
                assign('r0', 'bios_sqrt(%s)' % read('r0'))
                assign('r1', 'r0')
                assign('r3', 'r0')
            elif service in (0xB, 0xC):
                args = ', '.join(read(r) for r in ('r0', 'r1', 'r2'))
                assign('r0', 'bios_cpu_set(%s, %du)' % (args, service == 0xC))
                step.kills.update(('r1', 'r3'))
            elif service == 0xE:
                args = ', '.join(read(r) for r in ('r0', 'r1', 'r2'))
                step.lines.append('bios_bg_affine_set(%s);' % args)
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            elif service in BIOS_UNCOMP_NAMES:
                args = ', '.join(read(r) for r in ('r0', 'r1'))
                step.lines.append('%s(%s);' % (BIOS_UNCOMP_NAMES[service], args))
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            elif service == 0x19:
                step.lines.append('bios_sound_bias(%s);' % read('r0'))
                assign('r0', '0u')
                step.kills.update(('r1', 'r2', 'r3'))
            else:
                raise Unsupported('unsupported BIOS service %02Xh' % service)
            return
        if m == 'bl':
            target = ops[0].imm
            if not self.base <= target < self.base + len(self.rom):
                raise Unsupported('call outside ROM')
            widths = self.stack_call_widths.get(target, ())
            if self.stack_args.get(target) and (not widths or not local_frame):
                raise Unsupported('call passes stack arguments')
            if not any(name == 'lr' for _, name in saved):
                raise Unsupported('call before saving lr')
            name = 'func_%08X' % target
            step.call_target = target
            callees[name] = '0x%08X' % target
            step.wide_call = target in self.wide_callees
            if step.wide_call:
                step.call_args = self.wide_callees[target]
                clobbers = CALL_CLOBBERS - {'r1'}
            else:
                step.call_args, clobbers = self.callee_summary(target)
                if not summarize:
                    # The original call leaves unused argument registers as
                    # they are, so forward every one the caller defines. This
                    # also covers approximate summaries of hand-written code.
                    step.required_args = set(step.call_args)
                    step.call_args = tuple(sorted(ARGS))
            step.call_clobbers = clobbers
            arguments = [read(r) if r in step.call_args else '0u' for r in sorted(ARGS)]
            step.call_text = (name, arguments)
            for index, width in enumerate(widths):
                slot = frame_word(4 * index)
                expression = '*(volatile %s *)&%s' % (STACK_ARG_TYPES[width], slot)
                step.stack_argument_reads[expression] = (
                    'lift_verify_stack_arg((unsigned int)&%s, %du)' % (slot, width))
                arguments.append(expression)
            call = '%s(%s)' % (name, ', '.join(arguments))
            if step.wide_call:
                step.lines.append('call_result = %s;' % call)
                assign('r0', '(unsigned int)call_result')
                assign('r1', '(unsigned int)(call_result >> 32)')
            elif target in self.void_callees:
                step.lines.append(call + ';')
                if target in self.noreturn_funcs:
                    step.lines.append('return 0u;' if any(s.insn.mnemonic != 'bl' and not s.successors for s in ()) else 'for (;;) {}')
                step.kills.add('r0')
            else:
                assign('r0', call)
            step.kills.update(clobbers | FLAGS)
            return
        if m in LOADS:
            ctype, signed = LOADS[m]
            d = reg(ops[0])
            mem = ops[1].mem
            if insn.reg_name(mem.base) == 'pc':
                width = WIDTH[ctype]
                literal = self._lit_addr(insn, mem.disp)
                literals.update(range(literal, literal + width, 2))
                raw = self._lit(insn, mem.disp, width)
                expr = '0x%Xu' % raw
            else:
                expr = memref(mem, ctype)
                if expr.startswith('slot_'):
                    read(expr)
            assign(d, '(unsigned int)(int)(%s)%s' % (ctype, expr) if signed else expr)
            return
        if m in STORES:
            dest = memref(ops[1].mem, STORES[m])
            assign(dest, value(ops[0]))
            if not dest.startswith('slot_'):
                step.writes.remove(dest)
            return
        if m in ('ldm', 'ldmia', 'stm', 'stmia'):
            base = read(reg(ops[0]))
            names = [reg(op) for op in ops[1:]]
            load = m.startswith('ldm')
            if not load and base in names and base != names[0]:
                raise Unsupported('store multiple with non-leading base in list')
            load_base = load and base in names
            address = 'transfer_base' if load_base else base
            indent = '    ' if load_base else ''
            if load_base:
                # Thumb LDM suppresses writeback when the list contains the base.
                # All reads still use the original address, in register order.
                step.lines.extend(['{', '    unsigned int transfer_base = %s;' % base])
            for i, name in enumerate(names):
                ptr = '*(%sunsigned int *)(%s + %du)' % ('volatile ' if volatile else '', address, i * 4)
                if load:
                    step.writes.add(name)
                    step.lines.append('%s%s = %s;' % (indent, name, ptr))
                else:
                    step.lines.append('%s = %s;' % (ptr, read(name)))
            if load_base:
                step.lines.append('}')
            elif '!' in insn.op_str:
                assign(base, '%s + %du' % (base, len(names) * 4))
            return
        if m == 'adr':
            # Thumb ADR encodes an unsigned displacement from aligned PC + 4.
            word = struct.unpack_from('<H', self.rom, insn.address - self.base)[0]
            assign(reg(ops[0]), '0x%Xu' % (((insn.address + 4) & ~3) + 4 * (word & 255)))
            return
        if m in ('cmp', 'cmn', 'tst'):
            a, b = map(value, ops)
            if m == 'tst':
                nz('%s & %s' % (a, b))
            else:
                op = '-' if m == 'cmp' else '+'
                arithmetic_flags(op, a, b, '(%s %s %s)' % (a, op, b))
            return

        # Thumb MUL is spelled "muls d, s, d" by recent Capstone releases.
        name = m[:-1] if m.endswith('s') else m
        if name not in BINOPS.keys() | {'mov', 'mvn', 'neg', 'rsb', 'lsl', 'lsr', 'asr', 'ror', 'adc', 'sbc'}:
            raise Unsupported(m)
        d = reg(ops[0])
        if name in ('mov', 'mvn'):
            if m == 'mov' and ops[1].type == 1:
                step.copies[d] = reg(ops[1])
                return
            result = ('~' if name == 'mvn' else '') + value(ops[1])
            if m.endswith('s'):
                nz(result)
        elif name in ('neg', 'rsb'):
            b = value(ops[1])
            if name == 'rsb' and (len(ops) != 3 or ops[-1].type != 2 or ops[-1].imm != 0):
                raise Unsupported(m)
            result = '(0u - %s)' % b
            arithmetic_flags('-', '0u', b, result)
        else:
            a = value(ops[-2])
            b = value(ops[-1])
            if name in BINOPS:
                op = BINOPS[name]
                result = '(%s %s %s)' % (a, op, b)
                if m.endswith('s'):
                    if op in ('+', '-'):
                        arithmetic_flags(op, a, b, result)
                    else:
                        nz(result)
                    if name == 'mul':
                        step.kills.add('c')
            elif name in ('adc', 'sbc'):
                read('c')
                op = '+' if name == 'adc' else '-'
                # The result and the new flags use the same incoming carry.
                step.before_flags.append('carry_in = c;')
                carry = 'carry_in' if op == '+' else '(1u - carry_in)'
                result = '(%s %s %s %s %s)' % (a, op, b, op, carry)
                arithmetic_flags(op, a, b, result, with_carry=True)
            else:
                if ops[-1].type == 2:
                    amount = ops[-1].imm
                    if not 0 <= amount <= 32:
                        raise Unsupported('shift immediate')
                    b = '%du' % amount
                else:
                    amount = None
                    b = '(%s & 255u)' % b
                result, carry = self.shift(name, a, b, amount)
                nz(result)
                if carry is not None:
                    if amount is None:
                        step.flag_preserves.add('c')
                    flags({'c': carry})
        assign(d, result)

    @staticmethod
    def shift(name, a, b, amount):
        signed = name == 'asr'
        op = '<<' if name == 'lsl' else '>>'
        if name == 'ror':
            masked = '(%s & 31u)' % b
            result = '((%s >> %s) | (%s << ((0u - %s) & 31u)))' % (a, masked, a, masked)
            return result, '%s ? (%s >> 31) : c' % (b, result)
        shifted = '((unsigned int)((int)%s >> %s))' % (a, b) if signed else '(%s %s %s)' % (a, op, b)
        fill = '(0u - (%s >> 31))' % a if signed else '0u'
        if amount == 0:
            return shifted, None
        if amount is not None:
            index = (32 - amount) if name == 'lsl' else (amount - 1)
            carry = '((%s >> %du) & 1u)' % (a, index)
            return (fill if amount == 32 else shifted), carry
        if name == 'lsl':
            carry = '%s <= 32u ? ((%s >> (32u - %s)) & 1u) : 0u' % (b, a, b)
        else:
            large = '(%s >> 31)' % a if signed else '0u'
            carry = '%s <= 32u ? ((%s >> (%s - 1u)) & 1u) : %s' % (b, a, b, large)
        return '(%s < 32u ? %s : %s)' % (b, shifted, fill), '%s ? (%s) : c' % (b, carry)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('address', type=lambda value: int(value, 0))
    parser.add_argument('size', nargs='?', type=lambda value: int(value, 0))
    args = parser.parse_args()
    with open(os.path.join(args.project, 'config', 'compiler.json')) as f:
        cfg = json.load(f)
    with open(os.path.join(args.project, cfg.get('rom', 'baserom.gba')), 'rb') as f:
        rom = f.read()
    try:
        result = ControlFlowLifter(rom, int(cfg.get('base', '0x08000000'), 0)).lift(
            args.address, args.size)
    except Unsupported as exc:
        parser.exit(1, 'unsupported: %s\n' % exc)
    print(result['c'], end='')


if __name__ == '__main__':
    main()
