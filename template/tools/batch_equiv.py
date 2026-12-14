#!/usr/bin/env python3
"""Generate and behavior-check C for ROM function candidates."""
import argparse
from bisect import bisect_left
from collections import Counter
import json
import os
import struct

from census import thumb_valid
from lift_arm import lift_arm
from lift_cfg import CALL_CLOBBERS, ControlFlowLifter, Unsupported
from match_function import compile_unit
from split_rom import thumb_targets
from verify_lift import (CODE, FIXTURE_MEMORY_ERROR, FILL_WORDS, INDIRECT_STUBS, Emulator,
                          find_safe_callbacks, fixture_in_memory, in_mock_table, indirect_inputs,
                          inputs, uc, verification_callees)


def address(value):
    return int(value, 0) if isinstance(value, str) else value


def load_json(path):
    with open(path) as f:
        return json.load(f)


def intervals_match(ranges, start, end):
    i = bisect_left(ranges, (end,))
    return i > 0 and ranges[i - 1][1] > start


def find_table_targets(rom, base):
    """Find Thumb function pointers stored in vtables and pointer arrays."""
    end = base + len(rom)
    vtable_targets = set()
    ptr_table_targets = set()
    # GCC 2.9 vtables: runs of >= 4 8-byte (delta, thumb_ptr) entries.
    # Pointer arrays (e.g. __CTOR_LIST__): runs of >= 4 consecutive thumb_ptrs.
    words = struct.unpack_from('<%dI' % (len(rom) // 4), rom, 0)
    n = len(words)
    def is_thumb_ptr(w):
        return base + 0x200 <= w < end and (w & 1) == 1
    i = 0
    while i + 7 < n:
        if all(is_thumb_ptr(words[i + 2 * k + 1]) and (words[i + 2 * k] <= 0x1000 or words[i + 2 * k] >= 0xFFFFF000)
               for k in range(4)):
            while i + 1 < n and is_thumb_ptr(words[i + 1]) and (words[i] <= 0x1000 or words[i] >= 0xFFFFF000):
                vtable_targets.add(words[i + 1] - 1)
                i += 2
        elif all(is_thumb_ptr(words[i + k]) for k in range(4)):
            while i < n and is_thumb_ptr(words[i]):
                ptr_table_targets.add(words[i] - 1)
                i += 1
        else:
            i += 1
    return vtable_targets, ptr_table_targets


def can_decode_thumb(lifter, addr, *, check_frame=False):
    try:
        graph, _, _ = lifter.decode(addr, lifter.max_size)
        if check_frame:
            lifter.frames(graph, addr)
        return True
    except Unsupported:
        return False


def find_thumb_literals(lifter, entry, graph, occupied, end, *, corroborated=False):
    literals = {}
    for pc, step in sorted(graph.items()):
        insn = step.insn
        if step.arm_step is not None or insn.mnemonic != 'ldr':
            continue
        mem = insn.operands[1].mem
        if insn.reg_name(mem.base) != 'pc':
            continue
        literal = lifter._lit_addr(insn, mem.disp)
        if (lifter.base <= literal <= lifter.base + len(lifter.rom) - 4
                and literal not in occupied and literal + 2 not in occupied):
            literals.setdefault(literal, (entry, pc))
    if not corroborated:
        # With weaker entry evidence, only use the contiguous pool after the body.
        trailing = {}
        literal = (end + 3) & ~3
        while literal in literals:
            trailing[literal] = literals[literal]
            literal += 4
        literals = trailing
    if literals:
        try:
            lifter.frames(graph, entry)
        except Unsupported:
            return {}
    return {halfword: evidence for literal, evidence in literals.items()
            for halfword in (literal, literal + 2)}


def falls_through(rom, base, pc):
    """Whether the Thumb halfword at pc can continue to pc + 2."""
    off = pc - base
    if not 0 <= off < len(rom) - 1:
        return False
    h = rom[off] | rom[off + 1] << 8
    if 0xE000 <= h < 0xE800:                      # b
        return False
    if (h & 0xFF80) == 0x4700:                    # bx
        return False
    if (h & 0xFF00) == 0xBD00:                    # pop {.., pc}
        return False
    if (h & 0xFF87) == 0x4687:                    # mov pc, rX
        return False
    if 0xF000 <= h < 0xF800:                      # first half of bl
        return True
    return True


def bl_sources(rom, base):
    """Map each Thumb bl target to the addresses of the bl encodings naming it."""
    sources = {}
    for off in range(0, (len(rom) & ~1) - 3, 2):
        h1 = rom[off] | rom[off + 1] << 8
        h2 = rom[off + 2] | rom[off + 3] << 8
        if 0xF000 <= h1 <= 0xF7FF and 0xF800 <= h2:
            imm = ((h1 & 0x7FF) << 12) | ((h2 & 0x7FF) << 1)
            imm -= (1 << 23) if imm & (1 << 22) else 0
            sources.setdefault(base + off + 4 + imm, []).append(base + off)
    return sources


def find_candidates(lifter, protected, *, literal_exclusions=None):
    rom, base = lifter.rom, lifter.base
    prologues = {base + off for off in range(0, len(rom) - 1, 2) if rom[off + 1] == 0xB5}
    targets = set(thumb_targets(rom, base))
    vtables, ptr_tables = find_table_targets(rom, base)
    candidates = {}
    for a in sorted(prologues | targets | vtables | ptr_tables):
        if not (base <= a < base + len(rom)) or intervals_match(protected, a, a + 2):
            continue
        # A far `bl` inside a large function can target that function's own
        # shared epilogue.  Such a target is not a function: on its own it
        # pops a frame it never pushed.
        if a in targets and not (a in prologues or a in vtables or a in ptr_tables) \
                and lifter.unbalanced_tail(a):
            continue
        linear = thumb_valid(lifter.md, rom, base, a)
        supported_target = a in vtables or a in ptr_tables or (a in prologues and a in targets)
        # A linear walk can hit embedded data skipped by a real function.
        # Require a valid frame when the only entry evidence is a prologue.
        if (linear or (supported_target and can_decode_thumb(lifter, a))
            or (a in prologues and can_decode_thumb(lifter, a, check_frame=True))):
            candidates[a] = [kind for kind, found in (
                ('push-lr', prologues), ('bl-target', targets),
                ('vtable', vtables), ('ptr-table', ptr_tables)) if a in found]
    # Scan remaining gaps inside the code region for unlisted leaf/helper Thumb functions.
    code_end = max((e for _, e in protected), default=base)
    if candidates:
        code_end = max(code_end, max(a for a in candidates if a < base + 0x40000))
    covered = list(protected)
    literal_halfwords = {}
    decoded = {}
    for a in sorted(candidates):
        if a >= code_end:
            break
        try:
            g, occ, tabs = lifter.decode(a, lifter.max_size)
            occupied = occ | tabs
            end = max(occupied) + 2
            covered.append((a, end))
            decoded[a] = occ
            literals = find_thumb_literals(lifter, a, g, occupied, end,
                                           corroborated=a in prologues and a in targets)
            for halfword, evidence in literals.items():
                literal_halfwords.setdefault(halfword, evidence)
        except Unsupported:
            pass
    # Code another function reaches by a far `bl` jump is part of that
    # function, not an entry of its own, unless other evidence says so.
    jumped_into = {t for ts in lifter.inferred_long_branches.values() for t in ts}
    for a in sorted(jumped_into & candidates.keys()):
        if candidates[a] == ['bl-target']:
            del candidates[a]
    # A prologue-shaped halfword is only a guess.  Drop it when it is a word
    # of a literal pool a decoded function loads (b5dd 0806 is the pointer
    # 0x0806B5DD), or when it sits inside an earlier candidate's decoded code
    # that falls through into it (2 bytes into `sub sp, #16; push {..}`).
    guesses = [a for a in sorted(candidates) if candidates[a] == ['push-lr']]
    for a in guesses:
        if a in literal_halfwords:
            del candidates[a]

    sources = bl_sources(rom, base)

    def drop_inner_guesses():
        # A bl target named only by literal-pool words (f000 ffff is the
        # word 0xFFFFF000) is not a call target.
        for a in [a for a in candidates if candidates[a] == ['bl-target']]:
            pcs = sources.get(a, ())
            if pcs and all(pc in literal_halfwords and pc + 2 in literal_halfwords for pc in pcs):
                del candidates[a]
        owner = {}
        for a, occ in decoded.items():
            if a in candidates:
                for halfword in occ:
                    owner[halfword] = min(owner.get(halfword, a), a)
        for a in guesses:
            if a in candidates and owner.get(a, a) < a and owner.get(a - 2, a) < a \
                    and a - 2 not in literal_halfwords and falls_through(rom, base, a - 2):
                del candidates[a]

    drop_inner_guesses()
    covered.sort()
    merged_cov = []
    for s, e in covered:
        if merged_cov and s <= merged_cov[-1][1]:
            merged_cov[-1] = (merged_cov[-1][0], max(merged_cov[-1][1], e))
        else:
            merged_cov.append((s, e))
    cur = base + 0x180
    for s, e in merged_cov + [(code_end, code_end)]:
        if e <= cur:
            continue
        gap_end = min(s, code_end)
        a = cur
        skips = 0
        while a < gap_end:
            while a < gap_end and rom[a - base:a - base + 2] in (b'\x00\x00', b'\xc0\x46'):
                a += 2
            if a >= gap_end or a in candidates or intervals_match(protected, a, a + 2):
                break
            try:
                g, occ, tabs = lifter.decode(a, min(lifter.max_size, gap_end - a + 64))
                occupied = occ | tabs
                end = max(occupied) + 2
                size = end - a
                if size <= 0:
                    break
                if a in literal_halfwords:
                    if literal_exclusions is not None:
                        literal_exclusions[a] = literal_halfwords[a]
                    a += 2
                    continue
                candidates[a] = ['gap-scan']
                decoded[a] = occ
                for halfword, evidence in find_thumb_literals(lifter, a, g, occupied, end).items():
                    literal_halfwords.setdefault(halfword, evidence)
                a += size
                skips = 0
            except Unsupported:
                skips += 1
                if skips > 8:
                    break
                a += 2
        cur = max(cur, e)
        if cur >= code_end:
            break
    # The gap scan can find the real entry 2 bytes before such a guess.
    drop_inner_guesses()
    return candidates


def fixture_cases(path):
    if not path:
        return {}
    fixtures = {}
    for a, cases in load_json(path).items():
        fixtures[address(a)] = []
        for case in cases:
            args = tuple(address(n) for n in case['args'])
            fill = case.get('fill', 0)
            if len(args) < 4 or any(not 0 <= n <= 0xFFFFFFFF for n in args):
                raise ValueError('each case requires at least four unsigned 32-bit arguments')
            if fill not in FILL_WORDS:
                raise ValueError('fixture fill must be one of ' + ', '.join(map(str, FILL_WORDS)))
            memory = tuple((address(k), bytes.fromhex(v)) for k, v in case.get('memory', {}).items())
            if any(not fixture_in_memory(a, len(data)) for a, data in memory):
                raise ValueError(FIXTURE_MEMORY_ERROR)
            fixtures[address(a)].append((args, fill, memory))
    return fixtures


def seed_cases(path):
    """Passing cases an earlier run kept, by address.

    The lift may have changed since, so cases that no longer fit the fixture
    rules are left out rather than rejected.
    """
    if not path:
        return {}
    seeds = {}
    for a, cases in load_json(path).items():
        kept = seeds.setdefault(address(a), [])
        for case in cases:
            args = tuple(address(n) for n in case['args'])
            fill = case.get('fill', 0)
            if isinstance(fill, list):
                # A RAM pattern, such as ('word', 4), that the search chose.
                fill = tuple(fill)
                usable_fill = (len(fill) == 2 and fill[0] in ('byte', 'word')
                               and isinstance(fill[1], int))
            else:
                usable_fill = fill in FILL_WORDS
            memory = tuple((address(k), bytes.fromhex(v)) for k, v in case.get('memory', {}).items())
            if (len(args) >= 4 and all(0 <= n <= 0xFFFFFFFF for n in args) and usable_fill
                    and all(fixture_in_memory(a, len(data)) for a, data in memory)):
                kept.append((args, fill, memory))
    return seeds


def main(argv=None, *, discovered=None, emulator=Emulator, sample_inputs=inputs,
         thumb_state_fallback=None, accept_byte_match=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('project')
    parser.add_argument('--only', help='comma-separated addresses, including already matched functions')
    parser.add_argument('--max-size', type=int, default=16384)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--samples', type=int, default=192, help='automatic input cases per function')
    parser.add_argument('--steps', type=int, default=8000, help='instruction budget per execution')
    parser.add_argument('--cases-json', help='extra input vectors and initial memory by address')
    parser.add_argument('--seed-cases', help='passing cases an earlier run kept, by address')
    parser.add_argument('--output-dir', default='build/lift_equiv',
                        help='directory for generated C and the report, relative to the project')
    parser.add_argument('--emit-only', action='store_true', help='emit C without executing it')
    parser.add_argument('--byte-match', action='store_true', help='also test original compiler bytes')
    args = parser.parse_args(argv)
    if min(args.max_size, args.samples, args.steps) < 1 or (args.limit is not None and args.limit < 0):
        parser.error('limits must be positive')
    if uc is None and not args.emit_only:
        parser.error('behavior checking requires Unicorn 2.1 (pip install unicorn); use --emit-only for C drafts')
    root = os.path.abspath(args.project)
    config = os.path.join(root, 'config')
    cfg = load_json(os.path.join(config, 'compiler.json'))
    base = int(cfg.get('base', '0x08000000'), 0)
    with open(os.path.join(root, cfg.get('rom', 'baserom.gba')), 'rb') as f:
        rom = f.read()
    functions = load_json(os.path.join(config, 'functions.json')).get('functions', [])
    library_path = os.path.join(config, 'library.json')
    libraries = load_json(library_path).get('matches', []) if os.path.exists(library_path) else []
    indirect_thunks = {}
    indirect_registers = {}
    for unit in libraries:
        if unit.get('member') == '_call_via_rX.o':
            start = address(unit['addr'])
            for reg, name in enumerate(INDIRECT_STUBS):
                pc = start + 4 * reg
                opcodes = (0x4700 | (reg << 3)).to_bytes(2, 'little') + b'\xc0\x46'
                if rom[pc - base:pc - base + 4] == opcodes:
                    indirect_thunks[name] = hex(pc)
                    indirect_registers[pc] = reg
    protected = sorted((address(u['addr']), address(u['addr']) + u['size']) for u in functions + libraries)
    # Normalize overlapping ranges for the binary search.
    merged = []
    for start, end in protected:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    try:
        wide_callees = {address(a): tuple(regs) for a, regs in cfg.get('thumb_wide_callees', {}).items()}
        thumb_stack_args = {address(a): count for a, count in cfg.get('thumb_stack_args', {}).items()}
        stack_call_widths = {address(a): tuple(widths)
                             for a, widths in cfg.get('thumb_stack_call_widths', {}).items()}
        step_budgets = {address(a): budget for a, budget
                        in cfg.get('thumb_verification_step_budgets', {}).items()}
        if any(type(budget) is not int or budget < 1 for budget in step_budgets.values()):
            raise ValueError('Thumb verification step budgets must be positive integers')
        callback_arities = {address(a): count
                            for a, count in cfg.get('thumb_callback_arities', {}).items()}
        lifter = ControlFlowLifter(rom, base, wide_callees, indirect_registers,
                                  max_size=args.max_size, stack_args=thumb_stack_args,
                                  stack_call_widths=stack_call_widths,
                                  void_callees=map(address, cfg.get('thumb_void_callees', [])),
                                  callback_arities=callback_arities,
                                  infer_thunk_arity=True,
                                  noreturn_funcs=map(address, cfg.get('thumb_noreturn', [])),
                                  uninit_zero={address(a): regs for a, regs in cfg.get('thumb_uninit_zero', {}).items()},
                                  preserve_ip_sites=map(address, cfg.get('thumb_preserve_ip_sites', [])),
                                  long_branches={address(a): [address(t) for t in ts]
                                                 for a, ts in cfg.get('thumb_long_branches', {}).items()})
        for addr, regs in cfg.get('thumb_callee_args', {}).items():
            lifter.call_summaries[address(addr)] = (tuple(regs), CALL_CLOBBERS)
        fixtures = fixture_cases(args.cases_json)
        seeds = seed_cases(args.seed_cases)
        default_cases = os.path.join(config, 'equiv_cases.json')
        if os.path.isfile(default_cases):
            for addr, cases in fixture_cases(default_cases).items():
                fixtures.setdefault(addr, []).extend(cases)
        copies = [(address(copy['source']), address(copy['destination']), address(copy['size']),
                   copy.get('executable', False)) for copy in cfg.get('startup_copies', [])]
        arm_entries = {address(a): options for a, options in cfg.get('startup_arm_entries', {}).items()}
        rom_arm_entries = {address(a): options for a, options in cfg.get('rom_arm_entries', {}).items()}
        thumb_extra_entries = [address(a) for a in cfg.get('thumb_extra_entries', [])]
        veneers = {address(a): address(target) for a, target in cfg.get('thumb_arm_veneers', {}).items()}
        if set(veneers.values()) - arm_entries.keys():
            raise ValueError('Thumb veneer target is not a configured ARM entry')
        for addr, cases in fixtures.items():
            argument_count = 4 + thumb_stack_args.get(addr, 0) + arm_entries.get(
                veneers.get(addr, addr), {}).get('stack_args', 0)
            if any(len(values) != argument_count for values, _, _ in cases):
                raise ValueError('fixtures at %#x require %d arguments' % (addr, argument_count))
        arm_wide_callees = {a: ('r0', 'r1') for a, options in arm_entries.items()
                            if options.get('returns_r1') and 'entry_veneer' not in options}
        arm_images = {destination: rom[source - base:source - base + size]
                      for source, destination, size, executable in copies if executable}
        arm_starts = {addr: dest for addr in arm_entries for dest, image in arm_images.items()
                      if addr % 4 == 0 and dest <= addr < dest + len(image)}
        if arm_starts.keys() != arm_entries.keys():
            raise ValueError('startup ARM entry is outside executable startup copies or unaligned')
        veneer_lifts = {}
        for entry, target in veneers.items():
            dest, options = arm_starts[target], arm_entries[target]
            try:
                lift = lift_arm(arm_images[dest], dest, target, args.max_size, wide_callees=arm_wide_callees,
                                returns_r1=options.get('returns_r1', False), entry_veneer=entry, rom=rom,
                                rom_base=base, stack_args=options.get('stack_args', 0),
                                indirect_tail=options.get('indirect_tail', False))
            except Unsupported as exc:
                veneer_lifts[entry] = exc
            else:
                veneer_lifts[entry] = lift
                if not lift['stack_args']:
                    lifter.call_summaries[entry] = (lift['entry_args'], CALL_CLOBBERS)
        runner = None if args.emit_only else emulator(rom, base, copies, lifter.callback_inputs)
        safe_callbacks = find_safe_callbacks(rom, base)
        if runner and any(runner.overlaps_executable(a, len(data)) for cases in fixtures.values()
                          for _, _, memory in cases for a, data in memory):
            raise ValueError('fixture overwrites executable startup copy')
    except (Unsupported, ValueError) as exc:
        parser.error(str(exc))
    if args.only:
        candidates = dict.fromkeys(sorted({address(a) for a in args.only.split(',')}), ['requested'])
    else:
        candidates = find_candidates(lifter, merged) if discovered is None else discovered
        candidates.update((a, ['startup-arm']) for a in arm_entries)
        candidates.update((a, ['rom-arm']) for a in rom_arm_entries)
        for addr in veneers:
            candidates.setdefault(addr, []).append('startup-veneer')
        for addr in thumb_stack_args:
            candidates.setdefault(addr, []).append('stack-arguments')
        for addr in thumb_extra_entries:
            candidates.setdefault(addr, []).append('extra-entry')
        for addr in lifter.long_branches:
            candidates.setdefault(addr, []).append('long-branch')
    entries = list(candidates)[:args.limit]
    output = os.path.join(root, args.output_dir)
    os.makedirs(output, exist_ok=True)
    results = []
    counts = Counter()
    reachable_calls = {address(target) for unit in functions for target in unit.get('callees', {}).values()}
    # The progress log lets a caller resume past an entry that crashes the
    # emulator process: each entry is logged when it starts and when it ends.
    progress = open(os.path.join(output, 'progress.jsonl'), 'w')
    for n, addr in enumerate(entries, 1):
        progress.write(json.dumps({'start': '0x%08X' % addr}) + '\n')
        progress.flush()
        name = 'func_%08X' % addr
        arm_mode = addr in arm_entries or addr in rom_arm_entries
        veneer = addr in veneers
        steps = args.steps if arm_mode or veneer else max(args.steps, step_budgets.get(addr, 0))
        record = {'name': name, 'address': '0x%08X' % addr,
                  'mode': 'arm' if arm_mode else 'thumb'}
        results.append(record)
        bound = args.max_size
        if not args.only and not (arm_mode or veneer):
            i = bisect_left(merged, (addr,))
            if i < len(merged):
                bound = min(bound, merged[i][0] - addr)
        try:
            if veneer:
                lift = veneer_lifts[addr]
                if isinstance(lift, Unsupported):
                    raise lift
            elif addr in rom_arm_entries:
                options = rom_arm_entries[addr]
                lift = lift_arm(rom, base, addr, bound, wide_callees=arm_wide_callees,
                                returns_r1=options.get('returns_r1', False),
                                rom=rom, rom_base=base,
                                stack_args=options.get('stack_args', 0),
                                indirect_tail=options.get('indirect_tail', False))
            elif arm_mode:
                dest = arm_starts[addr]
                options = arm_entries[addr]
                entry_veneer = address(options['entry_veneer']) if 'entry_veneer' in options else None
                lift = lift_arm(arm_images[dest], dest, addr, bound, wide_callees=arm_wide_callees,
                                returns_r1=options.get('returns_r1', False),
                                entry_veneer=entry_veneer, rom=rom, rom_base=base,
                                stack_args=options.get('stack_args', 0),
                                indirect_tail=options.get('indirect_tail', False))
            else:
                lift = lifter.lift(addr, max_size=bound)
        except Unsupported as exc:
            record.update(status='unsupported', reason=str(exc))
        else:
            cpath = os.path.join(output, name + '.c')
            source = lift['c'].replace(' func(', ' %s(' % name, 1)
            with open(cpath, 'w') as f:
                f.write(source)
            record.update(status='draft', size=lift['size'], source=name + '.c',
                          instructions=len(lift['instructions']), callees=lift['callees'],
                          call_args={'0x%08X' % target: regs for target, regs in lift['call_args'].items()},
                          returns_value=lift['returns_value'])
            if lift['local_frame']:
                depth, size = lift['local_frame']
                record['local_frame'] = {'depth': depth, 'size': size}
            if 'original_entry' in lift:
                record['original_entry'] = '0x%08X' % lift['original_entry']
            if veneer:
                record.update(implementation='0x%08X' % veneers[addr], implementation_size=lift['size'],
                              size=2 * len(lift['entry_prefix']))
            stack_args = lift.get('stack_args', 0)
            if stack_args:
                record['stack_args'] = stack_args
            if lift.get('indirect_sites'):
                record['indirect_sites'] = {'0x%08X' % pc: 'r%d' % reg
                                            for pc, (reg, _) in lift['indirect_sites'].items()}
            if lift.get('callback_arities'):
                record['callback_arities'] = {'0x%08X' % pc: count
                                              for pc, count in lift['callback_arities'].items()}
            if lift.get('tail_sites'):
                record['tail_sites'] = {'0x%08X' % pc: 'r%d' % reg for pc, reg in lift['tail_sites'].items()}
            unit = {'source': cpath, 'flags': ['-mthumb-interwork', '-O2'],
                    'addr': '0x%08X' % CODE,
                    'callees': verification_callees(lift)}
            if runner:
                checking_source = (lift['verification_c'].replace(' func(', ' %s(' % name, 1)
                                   if lift['local_frame'] else None)
                compiled, error = compile_unit(root, cfg, unit, source_text=checking_source)
                if error:
                    record.update(status='compile-error', reason=error.strip())
                else:
                    custom = fixtures.get(addr, []) + (fixtures.get(veneers[addr], []) if veneer else [])
                    extra = ([(values + (0,) * stack_args, fill, memory)
                              for values, fill, memory in indirect_inputs(safe_callbacks, lift['constants'])]
                             if lift.get('indirect_sites') else [])
                    # Cases an earlier run kept come first, so what it
                    # covered is checked again before the search starts.
                    argument_count = 4 + stack_args
                    kept = [case for case in seeds.get(addr, ()) if len(case[0]) == argument_count]
                    cases = kept + custom + extra + [
                        (values + (0,) * stack_args, fill, memory)
                        for values, fill, memory in sample_inputs(lift['constants'], args.samples, bool(copies))]
                    record.update(runner.verify(addr, lift, compiled, cases, steps))
                    if record['status'] == 'verified':
                        reachable_calls.update(address(target) for target in lift['callees'].values())
            check_exact = (accept_byte_match and runner
                           and record['status'] not in ('verified', 'mismatch'))
            if (args.byte_match or check_exact) and not (arm_mode or veneer):
                linked = dict(lift['callees'])
                if lift.get('indirect_sites'):
                    linked.update(indirect_thunks)
                unit.update(addr=record['address'], callees=linked)
                built, _ = compile_unit(root, cfg, unit)
                ref = rom[addr - base:addr - base + lift['size']]
                record['byte_match'] = bool(built and built[:len(ref)] == ref
                                            and built[len(ref):] in (b'', b'\0\0', b'\xC0\x46'))
                if check_exact and record['byte_match']:
                    record.update(status='verified', verification='byte-match')
                    # Matching bytes need no assumption about callees.
                    record.pop('mocked_callees', None)
                    reachable_calls.update(address(target) for target in lift['callees'].values())
        if (runner and thumb_state_fallback and not (arm_mode or veneer)
                and record['status'] != 'verified'):
            # Cases an earlier run kept are replayed here too, except those
            # that replace callees, which the state verifier does not model.
            state_seeds = [case for case in seeds.get(addr, ())
                           if not any(in_mock_table(a, len(data)) for a, data in case[2])]
            source, state_result = thumb_state_fallback(
                lifter, addr, bound, copies, fixtures.get(addr, []), sample_inputs,
                args.samples, steps, output, record, seeds=state_seeds)
            usable_state = (
                state_result['status'] == 'verified'
                or (state_result['status'] == 'partial'
                    and record['status'] not in ('partial', 'inconclusive'))
                or (state_result['status'] == 'unexercised' and 'source' not in record)
            )
            # Over an ABI lift that differs from the ROM, a state lift that is
            # not verified still replaces it: it makes no claim of equivalence.
            # A verified state lift must pass the input that showed the ABI
            # difference.
            if (source is not None and usable_state
                    and (record['status'] != 'mismatch' or state_result.get('replayed_abi_mismatch')
                         or state_result['status'] in ('partial', 'unexercised'))):
                with open(os.path.join(output, name + '.c'), 'w') as f:
                    f.write(source)
                record.pop('source', None)
                results[-1] = record = {
                    'name': name, 'address': record['address'], 'mode': 'thumb',
                    'source': name + '.c', 'abi_lift': record, **state_result,
                }
                if record['status'] == 'verified':
                    reachable_calls.update(address(target) for target in record['callees'].values())
            else:
                record['state_lift'] = state_result
        if steps != args.steps:
            record['verification_steps'] = steps
        counts[record['status']] += 1
        progress.write(json.dumps({'done': record}) + '\n')
        progress.flush()
        if n % 100 == 0:
            print('%d/%d processed, %d verified' % (n, len(entries), counts['verified']),
                  flush=True)
    progress.close()
    for addr, record in zip(entries, results):
        record['discovery'] = candidates[addr] + (['recognized-caller'] if addr in reachable_calls else [])
    report = {'counts': dict(sorted(counts.items())),
              'counts_by_mode': {mode: dict(Counter(record['status'] for record in results
                                                   if record['mode'] == mode))
                                 for mode in ('thumb', 'arm')},
              'verified_with_recognized_caller': sum(record['status'] == 'verified' and
                                                     'recognized-caller' in record['discovery']
                                                     for record in results),
              'functions': results}
    report_path = os.path.join(output, 'report.json')
    with open(report_path + '.tmp', 'w') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    os.replace(report_path + '.tmp', report_path)
    print('%d candidates, %s' % (len(results), ', '.join('%d %s' % (v, k) for k, v in sorted(counts.items()))))
    print(report_path)


if __name__ == '__main__':
    main()
