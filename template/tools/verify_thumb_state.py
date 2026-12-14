"""Differentially check Thumb C against original architectural state."""

from collections import Counter, deque
import ctypes as ct
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory

import unicorn as uc
from unicorn import arm_const

from lift_thumb import Unsupported
from concolic import ConcolicSearch
from verify_lift import (SEED_CASES, Emulator, STACK, STACK_BOTTOM, STACK_LIMIT, STOP,
                                   TOLERATED_FAULTS, fixture_in_ram,
                                   POINTER_BLOCKS)
from lift_inputs import InputSearch, stack_argument_cases
from lift_thumb_state import lift_thumb_state
from verify_arm_state import Bus, CPSR, READ, REGS, State, WRITE


STATE_REGS = (*REGS, CPSR)
# Faults when the original leaves the function for code the model lacks,
# such as a routine the game copies to IWRAM at boot.
LEFT_FUNCTION_FAULTS = ('Fetch from non-executable memory (UC_ERR_FETCH_PROT)',
                        'Invalid memory fetch (UC_ERR_FETCH_UNMAPPED)',
                        'original jumped outside lifted instructions')
CALLER_STACK_WORDS = 32
STACK_REPLAY_WORD = 0xA56C39D2


class ThumbStateEmulator(Emulator):
    def __init__(self, *args):
        super().__init__(*args)
        self.bus = Bus(None, READ(self.read), WRITE(self.write))
        # Each instruction's effects are compared, including the final
        # stack pointer and registers.
        self.require_abi = False
        # The state C reports unaligned accesses instead of performing them.
        self.arm7_alignment = False

    def access(self, kind, address, width, value=None):
        if self.transactions:
            expected = self.transactions.popleft()
            if expected[:3] == (kind, address, width) and (value is None or expected[3] == value):
                return expected[3]
        else:
            expected = None
        if self.difference is None:
            self.difference = {'original_access': expected,
                               'compiled_access': (kind, address, width, value)}
        return 0

    def read(self, context, address, width):
        return self.access('read', address, width)

    def write(self, context, address, width, value):
        self.access('write', address, width, value)

    def finish_instruction(self, emu, outcome=0):
        if self.pending is None or self.difference is not None or self.reason:
            return
        pc, state, _ = self.pending
        self.pending = None
        actual = self.function(ct.byref(state), ct.byref(self.bus))
        if self.difference is None:
            if actual != outcome:
                self.difference = {'original_outcome': outcome, 'compiled_outcome': actual}
            elif self.transactions:
                self.difference = {'original_access': self.transactions[0], 'compiled_access': None}
            else:
                expected = emu.reg_read_batch(STATE_REGS)
                for index, (original, compiled) in enumerate(zip(expected, (*state.r, state.cpsr))):
                    if original != compiled:
                        self.difference = {'register': f'r{index}' if index < 16 else 'cpsr',
                                           'original_value': f'0x{original:08X}',
                                           'compiled_value': f'0x{compiled:08X}'}
                        break
        if self.difference is not None:
            self.difference['location'] = f'0x{pc:08X}'
        else:
            self.visited.add(pc)

    def code_hook(self, emu, pc, size, user_data):
        if self.pending is not None:
            previous_pc, _, split = self.pending
            if split and pc == previous_pc + 2 and size == 2:
                # Unicorn can expose each half of a page-crossing Thumb BL.
                return
        self.finish_instruction(emu)
        local = pc in self.instructions and (not self.links or pc == self.links[-1][0])
        super().code_hook(emu, pc, size, user_data)
        if local and not self.reason and not self.spun and self.difference is None:
            state = State()
            *registers, state.cpsr = emu.reg_read_batch(STATE_REGS)
            state.r[:] = registers
            split = size == 2 and self.instructions[pc].insn.size == 4
            self.pending = pc, state, split
            self.transactions.clear()

    def interrupt_hook(self, emu, interrupt, user_data):
        if interrupt == 2:
            self.finish_instruction(emu, outcome=2)
        super().interrupt_hook(emu, interrupt, user_data)

    def dma_stack_span(self, address):
        # The synthetic stack stands in for the CPU stack in GBA work RAM.
        if STACK_BOTTOM <= address < STACK:
            return address, STACK
        return None

    def dma_stack_write_allowed(self, start, end):
        sp = self.uc.reg_read(REGS[13])
        return STACK_BOTTOM <= sp <= start < end <= STACK

    def mem_hook(self, emu, access, addr, size, value, user_data):
        read = access == uc.UC_MEM_READ
        if addr % size:
            # The state C reports unaligned accesses instead of performing them.
            self.abort_access('unaligned memory access', addr)
            return
        if STACK_BOTTOM <= addr < STACK_LIMIT and addr % size == 0:
            if addr < STACK:
                addresses = set(range(addr, addr + size))
                if read and addr < emu.reg_read(REGS[13]):
                    self.abort('read below the live stack')
                elif read and addresses - self.stack_written:
                    # A word load can include untouched byte lanes in a local
                    # aggregate. Replay those machine inputs with distinct
                    # contents and compare each load and register result.
                    if (size == 4 and self.pending is not None and not self.links
                            and addresses & self.stack_written):
                        self.read_stack_seed = True
                    else:
                        self.abort('read of unwritten stack')
                elif not read:
                    self.stack_written.update(addresses)
            elif not read or addr + size > self.stack_args_end:
                if self.probe_stack and read and addr + size <= STACK + 4 * CALLER_STACK_WORDS:
                    self.required_stack_words = max(self.required_stack_words,
                                                    (addr + size - STACK + 3) // 4)
                self.abort('access outside incoming stack arguments')
        else:
            super().mem_hook(emu, access, addr, size, value, user_data)
        if self.pending is not None and not self.reason:
            if read:
                try:
                    value = int.from_bytes(emu.mem_read(addr, size), 'little')
                except uc.UcError:
                    # Let Unicorn report the fault at the original access.
                    return
            self.transactions.append(('read' if read else 'write', addr, size,
                                      value & ((1 << (size * 8)) - 1)))

    def run_case(self, entry, args, fill, memory, contract, graph, steps, stack_words,
                 stack_word=0, lazy=False):
        self.pending = self.difference = None
        self.transactions, self.visited = deque(), set()
        self.required_stack_words = stack_words
        self.read_stack_seed = False
        _, error, edges = self.run(entry, args, fill, memory, False, contract, graph, {},
                                   steps, stack_word=stack_word, lazy=lazy)
        if (error in LEFT_FUNCTION_FAULTS and self.difference is None
                and self.left_function(graph)):
            # Every instruction was checked as it ran, and the last one left
            # the function: what the code jumped to is not part of it. The
            # run counts only if that last state also matches; otherwise it
            # stays a skipped fault, since after a failed fetch the machine
            # may describe the target differently.
            self.finish_instruction(self.uc)
            if self.difference is None:
                error = None
            else:
                self.difference = None
        return error, edges

    def left_function(self, graph):
        """Whether the run ended just after an exit of the function itself."""
        last = self.pending[0] if self.pending is not None else self.previous
        step = graph.get(last)
        return (step is not None and not step.successors and not self.links
                and self.uc.reg_read(arm_const.UC_ARM_REG_PC) not in graph)

    def verify(self, entry, contract, graph, function, cases, steps, replay, seeds_in=()):
        self.function = function
        wanted = {(pc, target) for pc, targets in contract['branch_outcomes'].items()
                  for target in targets}
        impossible = {(pc, target) for pc, targets in contract['branches'].items()
                      for target in targets if (pc, target) not in wanted}
        reachable, todo = set(), [entry]
        while todo:
            pc = todo.pop()
            if pc in reachable:
                continue
            reachable.add(pc)
            todo.extend(contract['branch_outcomes'].get(pc, graph[pc].successors))
        result = {'tested': 0, 'skipped': 0, 'edges_hit': 0, 'edges_total': len(wanted),
                  'instructions_hit': 0, 'instructions_reachable': len(reachable)}
        covered, visited, valid = set(), set(), set()
        errors = Counter()
        stack_words = contract['stack_args']
        self.probe_stack = replay is None
        pending_cases = deque(cases)
        search = InputSearch(cases, contract['constants'], contract['compare_loads'],
                             argument_inputs=contract['argument_inputs'])
        replayed = False

        def replay_case(case, lazy):
            args, fill, memory = case
            words = max(stack_words, len(args) - 4)
            args += (0,) * (4 + words - len(args))
            self.run_case(entry, args, fill, memory, contract, graph, steps, words,
                          lazy=lazy)

        concolic = ConcolicSearch(self, replay_case, graph, fixture_in_ram,
                                  callbacks=self.safe_callbacks(), pointers=POINTER_BLOCKS)
        tolerated = 0
        tolerant_errors = Counter()
        seeded_cases = set()
        # The cases that first covered each outcome, for the next run.
        seeds, seeded = [], set()
        # Cases an earlier run kept come once the search is done, so they
        # only add to what it covers and do not change what it tries.
        kept = deque(seeds_in)
        kept_replays = 0
        while True:
            if pending_cases:
                case = pending_cases.popleft()
            elif len(valid) < 4 or covered != wanted or reachable - visited:
                case = search.next_case(wanted - covered, bool(valid))
                if case is None and covered != wanted:
                    case = concolic.next_case(wanted - covered)
                if case is None and kept:
                    case = kept.popleft()
                    kept_replays += 1
            else:
                case = None
            if case is None:
                break
            args, fill, memory = case
            words = stack_words
            if len(args) > 4 + stack_words:
                # A kept case that needed caller stack words gets them, alone.
                words = len(args) - 4
            args += (0,) * (4 + words - len(args))
            stack_word = 0
            error, edges = self.run_case(entry, args, fill, memory, contract, graph, steps,
                                         words)
            if self.read_stack_seed and not (error or self.difference or edges & impossible):
                initial_edges, initial_visits = edges, self.visited
                stack_word = STACK_REPLAY_WORD
                error, edges = self.run_case(entry, args, fill, memory, contract, graph, steps,
                                             words, stack_word)
                if not (error or self.difference or edges & impossible):
                    edges &= initial_edges
                    self.visited &= initial_visits
            if self.difference is not None or edges & impossible:
                result.update(status='mismatch', reason='architectural state differs',
                              input=[f'0x{x:08X}' for x in args], fill=fill,
                              memory={f'0x{addr:08X}': data.hex() for addr, data in memory})
                if self.difference is not None:
                    result.update(self.difference)
                else:
                    result.update(reason='unexpected control-flow outcome',
                                  outcome=[f'0x{x:08X}' for x in min(edges & impossible)])
                if error:
                    result['original_execution_error'] = error
                if stack_word:
                    result['stack_word'] = f'0x{stack_word:08X}'
                break
            if len(valid) < 4 or covered != wanted or reachable - visited:
                search.observe(self, case, edges & wanted, error)
            tolerated_case = False
            if error in TOLERATED_FAULTS and self.required_stack_words <= words:
                retry_error, retry_edges = self.run_case(entry, args, fill, memory, contract,
                                                         graph, steps, words, lazy=True)
                if self.difference is not None:
                    result.update(status='mismatch', reason='architectural state differs',
                                  input=[f'0x{x:08X}' for x in args], fill=fill,
                                  memory={f'0x{addr:08X}': data.hex() for addr, data in memory},
                                  tolerant_memory=True, **self.difference)
                    break
                if not (retry_error or retry_edges & impossible or self.read_stack_seed
                        or self.required_stack_words > words):
                    error, edges = None, retry_edges
                    tolerated += 1
                    tolerated_case = True
                elif retry_error:
                    tolerant_errors[retry_error] += 1
            concolic.observe(case, edges, error is None and tolerated_case, error)
            if error:
                if self.required_stack_words > words:
                    stack_words = contract['stack_args'] = self.required_stack_words
                    pending_cases.appendleft(case)
                    generated = stack_argument_cases(stack_words, contract['constants'])
                    pending_cases.extend(generated)
                    # A shared epilogue pops its return address from the
                    # highest caller word: return there to the verifier.
                    pending_cases.extend((args[:-1] + (STOP | 1,), fill, memory)
                                         for args, fill, memory in generated)
                    continue
                errors[error] += 1
                continue
            # Earlier cases implicitly had zero in any stack words added later.
            last = next((i for i in range(len(args) - 1, 3, -1) if args[i]), 3)
            valid_case = (args[:last + 1], fill, memory)
            valid.add(valid_case)
            if stack_word:
                seeded_cases.add(valid_case)
            replayed |= case == replay
            # A case that covers a new outcome is kept even past SEED_CASES.
            if edges & wanted - seeded or len(seeds) < min(4, SEED_CASES):
                seeds.append(valid_case)
                seeded.update(edges & wanted)
            covered.update(edges & wanted)
            search.record_success(edges)
            visited.update(self.visited)
        if 'status' not in result:
            if len(valid) >= 4 and covered == wanted and reachable <= visited:
                result['status'] = 'verified'
            else:
                result['status'] = 'partial' if valid else 'unexercised'
        result.update(tested=len(valid), skipped=sum(errors.values()), edges_hit=len(covered),
                      instructions_hit=len(visited))
        if tolerated:
            result['tolerant_memory_cases'] = tolerated
        if tolerant_errors:
            result['tolerant_memory_errors'] = dict(tolerant_errors)
        if errors:
            result['original_error'] = errors.most_common(1)[0][0]
            result['original_errors'] = dict(errors)
        if search.generated:
            result['guided_cases'] = search.generated
        if search.compare_generated:
            result['compare_guided_cases'] = search.compare_generated
        if search.alternate_compare_generated:
            result['alternate_comparison_cases'] = search.alternate_compare_generated
        if search.bit_test_generated:
            result['bit_test_cases'] = search.bit_test_generated
        if search.dispatch_generated:
            result['dispatch_guided_cases'] = search.dispatch_generated
        if search.argument_generated:
            result['argument_guided_cases'] = search.argument_generated
        if search.mixed_generated:
            result['mixed_comparison_cases'] = search.mixed_generated
        if search.fault_generated:
            result['fault_guided_cases'] = search.fault_generated
        if search.fault_site_generated:
            result['fault_site_cases'] = search.fault_site_generated
        if search.retry_generated:
            result['ram_seed_retry_cases'] = search.retry_generated
        if concolic.failed:
            result['concolic_error'] = concolic.failed
        if concolic.generated:
            result['concolic_cases'] = concolic.generated
        if concolic.repaired:
            result['call_repair_cases'] = concolic.repaired
        if wanted - covered:
            result['concolic_missing'] = concolic.diagnose(wanted - covered)
        if replay is not None:
            result['replayed_abi_mismatch'] = replayed
        if seeded_cases:
            result['stack_seed_replays'] = len(seeded_cases)
        if kept_replays:
            result['kept_case_replays'] = kept_replays
        result['caller_stack_words'] = stack_words
        if seeds:
            result['seed_cases'] = [
                {'args': [f'0x{value:08X}' for value in args], 'fill': fill,
                 'memory': {f'0x{address:08X}': data.hex() for address, data in memory}}
                for args, fill, memory in seeds]
        if wanted - covered:
            result['missing_edges'] = [[f'0x{pc:08X}', f'0x{target:08X}']
                                       for pc, target in sorted(wanted - covered)]
        if reachable - visited:
            result['instructions_missing'] = [f'0x{pc:08X}' for pc in sorted(reachable - visited)]
        return result


def verification_contract(lifter, entry, graph):
    calls = {pc: step.insn.operands[0].imm for pc, step in graph.items()
             if step.insn.mnemonic == 'bl' and not step.long_branch
             and step.insn.operands[0].imm not in graph}
    branches = {pc: step.successors for pc, step in graph.items()
                if len(set(step.successors)) > 1}
    argument_inputs = {}
    return {
        'call_sites': calls,
        'call_args': dict.fromkeys(calls.values(), ()),
        'indirect_sites': {pc: (step.indirect_register, 2) for pc, step in graph.items()
                           if step.indirect_register is not None and step.insn.size == 2},
        'branches': branches,
        'branch_outcomes': lifter.branch_outcomes(entry, graph, branches),
        'compare_loads': lifter.compare_loads(entry, graph, branches, argument_inputs=argument_inputs),
        'argument_inputs': argument_inputs,
        'local_frame': None,
        'returns_value': True,
        'stack_args': lifter.stack_args.get(entry, 0),
        'constants': {op.imm for step in graph.values() for op in step.insn.operands
                      if op.type == 2 and step.insn.mnemonic in ('cmp', 'movs', 'subs')},
    }


class ThumbStateFallback:
    def __init__(self):
        self.emulator = None

    def __call__(self, lifter, entry, bound, copies, custom, sample_inputs, samples, steps,
                 output, prior, seeds=()):
        try:
            graph, occupied, tables, source = lift_thumb_state(lifter, entry, bound)
        except Unsupported as exc:
            return None, {'status': 'unsupported', 'reason': str(exc)}
        contract = verification_contract(lifter, entry, graph)
        name = f'func_{entry:08X}'
        with TemporaryDirectory(dir=output) as work:
            candidate = Path(work) / f'{name}.c'
            library = candidate.with_suffix('.so')
            candidate.write_text(source)
            command = shlex.split(os.environ.get('CC', 'cc'))
            try:
                process = subprocess.run([*command, '-std=c99', '-O2', '-fPIC', '-shared',
                                          str(candidate), '-o', str(library)],
                                         capture_output=True, text=True)
                if process.returncode:
                    return None, {'status': 'compile-error', 'reason': process.stderr.strip()}
                function = getattr(ct.CDLL(str(library)), name)
            except OSError as exc:
                return None, {'status': 'compile-error', 'reason': str(exc)}
            function.argtypes = (ct.POINTER(State), ct.POINTER(Bus))
            function.restype = ct.c_int
        if self.emulator is None:
            self.emulator = ThumbStateEmulator(lifter.rom, lifter.base, copies, lifter.callback_inputs)
        # The ABI lift may infer stack arguments the configuration lacks.
        count = contract['stack_args'] = max(contract['stack_args'], prior.get('stack_args', 0))
        cases = custom + [(args + (0,) * count, fill, mem)
                          for args, fill, mem in sample_inputs(contract['constants'], samples, bool(copies))]
        cases += stack_argument_cases(count, contract['constants'])
        replay = None
        if prior['status'] == 'mismatch' and 'memory' in prior:
            fill = prior['fill']
            replay = (tuple(int(value, 16) for value in prior['input']),
                      tuple(fill) if isinstance(fill, list) else fill,
                      tuple((int(addr, 16), bytes.fromhex(data))
                            for addr, data in prior['memory'].items()))
            cases.insert(0, replay)
        result = self.emulator.verify(entry, contract, graph, function, cases, steps, replay,
                                      seeds)
        result.update(backend='thumb-state', size=max(occupied | tables) + 2 - entry,
                      instructions=len(graph), stack_args=count,
                      callees={f'func_{pc:08X}': f'0x{pc:08X}'
                               for pc in sorted(set(contract['call_sites'].values()))})
        start = min(occupied | tables)
        if start < entry:
            result['implementation_start'] = f'0x{start:08X}'
        return source, result
