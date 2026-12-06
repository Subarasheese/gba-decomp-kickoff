#!/usr/bin/env python3
"""Lift reachable ARMv4T Thumb instructions into register-based C."""
import argparse
from collections import deque
import json
import os
import struct

from lift_thumb import Lifter, Unsupported, LOADS, STORES


ARGS = {'r0', 'r1', 'r2', 'r3'}
CALL_CLOBBERS = {'r1', 'r2', 'r3', 'r12'}
REGS = {'r%d' % n for n in range(13)}
REG_ALIASES = {'sb': 'r9', 'sl': 'r10', 'fp': 'r11', 'ip': 'r12'}
FLAGS = {'n', 'z', 'c', 'v'}
CONDITIONS = {
    'eq': 'z', 'ne': '!z', 'hs': 'c', 'cs': 'c', 'lo': '!c', 'cc': '!c',
    'mi': 'n', 'pl': '!n', 'vs': 'v', 'vc': '!v', 'hi': 'c && !z',
    'ls': '!c || z', 'ge': 'n == v', 'lt': 'n != v',
    'gt': '!z && n == v', 'le': 'z || n != v',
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
        self.dispatch = None
        self.indirect_register = None
        self.link_setup = None


class ControlFlowLifter(Lifter):
    def __init__(self, rom, base, wide_callees=None, indirect_thunks=None, max_size=1024,
                 stack_args=None, stack_call_widths=None, void_callees=(), callback_arities=None,
                 infer_thunk_arity=False, noreturn_funcs=(), uninit_zero=None, preserve_ip_sites=(),
                 long_branches=None):
        super().__init__(rom, base)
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
        if any(type(count) is not int or not 0 <= count < 4
               for count in self.callback_arities.values()):
            raise ValueError('callback arities must be between zero and three')
        for target, widths in self.stack_call_widths.items():
            if len(widths) != self.stack_args.get(target) or any(w not in (1, 2, 4) for w in widths):
                raise ValueError('invalid outgoing stack argument ABI at %#x' % target)
        self.call_summaries = {}
        self.active_summaries = set()

    def decode(self, addr, limit):
        end = min(addr + limit, self.base + len(self.rom))
        if addr < self.base or addr & 1:
            raise Unsupported('invalid Thumb address')
        pending = [addr]
        graph = {}
        occupied = set()
        tables = set()
        dispatches = []
        indirect_calls = {}
        while pending:
            pc = pending.pop()
            if pc in graph:
                continue
            if pc < addr or pc + 2 > end or pc & 1 or pc in occupied:
                raise Unsupported('control flow outside function or into instruction')
            off = pc - self.base
            insn = next(self.md.disasm(self.rom[off:off + min(4, end - pc)], pc, 1), None)
            if insn is None or (insn.size != 2 and insn.mnemonic != 'bl'):
                raise Unsupported('invalid ARMv4T Thumb instruction')
            words = set(range(pc, pc + insn.size, 2))
            if occupied & words:
                raise Unsupported('overlapping instructions')
            occupied.update(words)
            m, ops = insn.mnemonic, insn.operands
            next_pc = pc + insn.size
            dispatch = None
            if m == 'b':
                successors = (ops[0].imm,)
            elif m == 'svc' and ops[0].imm == 0:
                successors = ()
            elif m.startswith('b') and m[1:] in CONDITIONS:
                successors = (ops[0].imm, next_pc)
            elif m == 'bx':
                register = self.indirect_call(addr, pc)
                if register is not None:
                    indirect_calls[pc] = register
                    successors = (next_pc,)
                else:
                    arm_start = self.inline_arm_entry(addr, end, pc)
                    if arm_start is not None:
                        successors = (arm_start,)
                        step_obj = Step(insn, successors)
                        step_obj.inline_arm_enter = True
                        graph[pc] = step_obj
                        resumes = self.decode_inline_arm(addr, end, arm_start, graph, occupied)
                        pending.extend(resumes)
                        continue
                    successors = ()
            elif m == 'pop' and any(insn.reg_name(o.reg) == 'pc' for o in ops):
                successors = ()
            elif m == 'bl' and ops[0].imm in self.long_branches.get(addr, ()):
                successors = (ops[0].imm,)
            elif m == 'bl' and ops[0].imm in self.noreturn_funcs:
                successors = ()
            elif m == 'mov' and insn.op_str == 'pc, lr':
                successors = ()
            elif m == 'mov' and insn.reg_name(ops[0].reg) == 'pc':
                register, successors, table, chain = self.jump_table(addr, end, pc)
                tables.update(table)
                dispatches.extend(zip(chain[1:], chain))
                dispatch = register
            else:
                successors = (next_pc,)
            graph[pc] = Step(insn, successors)
            graph[pc].dispatch = dispatch
            if m == 'bl':
                if ops[0].imm in self.long_branches.get(addr, ()):
                    graph[pc].long_branch = True
                else:
                    graph[pc].indirect_register = self.indirect_thunks.get(ops[0].imm)
            pending.extend(successors)
        if occupied & tables:
            raise Unsupported('jump table overlaps reachable code')
        if dispatches or indirect_calls:
            predecessors = {pc: set() for pc in graph}
            for pc, step in graph.items():
                for target in step.successors:
                    predecessors[target].add(pc)
            if any(predecessors.get(pc) != {prev} for pc, prev in dispatches):
                raise Unsupported('jump table has entry past its bounds check')
            for pc, register in indirect_calls.items():
                if any(predecessors.get(site) != {site - 2} for site in (pc - 4, pc - 2, pc)):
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

    def jump_table(self, entry, end, pc):
        # GCC Thumb switch: compare index, range-check, load a word from a
        # ROM address table, and move that address into PC in Thumb state.
        start = pc - 12
        if start < entry:
            raise Unsupported('unrecognized jump table')
        code = list(self.md.disasm(self.rom[start - self.base:pc - self.base + 2], start))
        if len(code) != 7:
            # Handle 4-byte internal long-branch `bl` fallback: cmp; bls; bl; lsls; ldr; adds; ldr; mov
            if pc - 16 >= entry:
                code = list(self.md.disasm(self.rom[pc - 16 - self.base:pc - self.base + 2], pc - 16))
            if len(code) != 8 or code[-6].mnemonic != 'bl' or code[-6].operands[0].imm not in self.long_branches.get(entry, ()):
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
        elif guard.mnemonic == 'b' and start - 2 >= entry:
            fallback, guard = guard, cmp
            if guard.mnemonic != 'bls' or guard.operands[0].imm != scale.address:
                raise Unsupported('unbounded jump table')
            if fallback.operands[0].imm == scale.address:
                raise Unsupported('unbounded jump table')
            cmp = next(self.md.disasm(self.rom[start - self.base - 2:start - self.base], start - 2), None)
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
                jump.operands[1].reg != ptr_reg):
            raise Unsupported('unrecognized jump table')
        table_start = self._lit(literal, table_op.disp, 4)
        count = cmp.operands[1].imm + 1
        table_end = table_start + count * 4
        if not (entry <= table_start < table_end <= end and table_start % 4 == 0):
            raise Unsupported('jump table outside function')
        targets = tuple(dict.fromkeys(struct.unpack_from('<%dI' % count, self.rom, table_start - self.base)))
        if any(target & 1 for target in targets):
            raise Unsupported('odd jump table target')
        chain = [i.address for i in (cmp, guard, scale, literal, add, load, jump)]
        return jump.reg_name(dst), targets, range(table_start, table_end, 2), chain

    def lift(self, addr, size=None, max_size=None, volatile=True):
        if size is None:
            size = self.max_size if max_size is None else max_size
        graph, occupied, tables = self.decode(addr, size)
        literals = set()
        callees = {}
        frames = self.frames(graph, addr)
        stack_args = self.stack_args.get(addr, 0)
        incoming = self.incoming_loads(graph, frames, addr, stack_args)
        local_frame = self.addressed_frame(graph, frames, incoming)
        for pc, step in graph.items():
            self.lower(step, frames[pc], volatile, literals, callees, local_frame, incoming)
        if literals & occupied:
            raise Unsupported('literal overlaps reachable code')
        live_flags = self.track_flags(graph)
        self.prune_copies(graph)
        self.prune_dead_masks(graph, live_flags)
        self.check_inputs(graph, addr, self.uninit_zero.get(addr, ()))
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
        return {'c': c, 'verification_c': verification_c, 'size': last - addr,
                'symbols': {}, 'callees': callees, 'instructions': sorted(graph),
                'returns_value': returns_value, 'local_frame': local_frame, 'stack_args': stack_args,
                'call_stack_widths': outgoing, 'clobbers_r11': arm_writes_r11,
                'constants': {op.imm for step in graph.values() for op in step.insn.operands
                              if op.type == 2 and step.insn.mnemonic in ('cmp', 'movs', 'subs')},
                'call_sites': {pc: step.call_target for pc, step in graph.items()
                               if step.call_target is not None},
                'indirect_sites': {pc: (reg, graph[pc].insn.size) for pc, reg in indirect_sites.items()},
                'callback_arities': {pc: arity for pc in indirect_sites
                                     for arity in (self.callback_arity(graph[pc]),)
                                     if pc in self.callback_arities or arity < 4},
                'call_args': {step.call_target: step.call_args for step in graph.values()
                              if step.call_target is not None},
                'branches': {pc: step.successors for pc, step in graph.items()
                             if len(set(step.successors)) > 1}}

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
            self.check_inputs(graph, target)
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
        finally:
            truncated = self._summary_truncated
            self._summary_truncated = outer_truncated or truncated
            self.active_summaries.remove(target)
        if not truncated:
            self.call_summaries[target] = summary
        return summary

    def callback_inputs(self, target):
        if (not target & 1 or target - 1 in self.stack_args
                or target - 1 in self.wide_callees or target - 1 in self.void_callees):
            return tuple(sorted(ARGS))
        return self.callee_summary(target - 1)[0]

    def callback_arity(self, step):
        pc = step.insn.address
        if pc in self.callback_arities:
            return self.callback_arities[pc]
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
                raise Unsupported('undefined %s at %#x' % (', '.join(sorted(missing)), pc))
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
                assign('r0', 'bios_div((int)%s, (int)%s)' % (read('r0'), read('r1')))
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
            arguments = [read(r) if r in step.call_args else '0u' for r in sorted(ARGS)]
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
            if base in names:
                raise Unsupported('multiple transfer with base in list')
            for i, name in enumerate(names):
                ptr = '*(%sunsigned int *)(%s + %du)' % ('volatile ' if volatile else '', base, i * 4)
                if m.startswith('ldm'):
                    assign(name, ptr)
                else:
                    step.lines.append('%s = %s;' % (ptr, read(name)))
            if '!' in insn.op_str:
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
