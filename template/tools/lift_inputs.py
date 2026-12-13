"""Additional deterministic inputs for the local differential check."""

from collections import defaultdict, deque
from itertools import cycle, islice
from random import Random

from verify_lift import (EWRAM, IWRAM, MASK, DispatchLoad, MaskedLoad, ObservedLoad, PairedLoad,
                                   apply_comparison_operations, comparison_inputs)


GUIDED_CASES = 96
GUIDED_SEEDS = 8
GUIDED_READS = 8
FAULT_CASES = 32
FAULT_SITE_CASES = 32
FAULT_SITE_SEEDS = 48
FAULT_SITE_READS = 24
COMPARE_CASES = 48
ALTERNATE_COMPARE_CASES = 32
BIT_TEST_CASES = 48
DISPATCH_CASES = 32
ARGUMENT_CASES = 48
POINTER_TARGET = EWRAM + 0x18000
MAX_POINTER_OFFSET = 0x1000


def extend_inputs(baseline, extra_count):
    def inputs(constants, samples, startup=False):
        original = list(baseline(constants, samples, startup))
        yield from original
        seen = set(original)
        yield from islice(unique_inputs(structured_inputs(constants), seen), extra_count)

    return inputs


def exercise_inputs(emulator):
    class GuidedEmulator(emulator):
        def verify(self, entry, lifted, candidate, cases, steps):
            cases = cases + stack_argument_cases(lifted.get("stack_args", 0), lifted["constants"])
            search = InputSearch(cases, lifted["constants"], lifted.get("compare_loads", {}),
                                 argument_inputs=lifted.get("argument_inputs"))
            return super().verify(entry, lifted, candidate, cases, steps, search=search)

    return GuidedEmulator


class InputSearch:
    """Vary initial RAM and arguments from executions that reach different paths."""

    def __init__(self, cases, constants, compare_loads, *, argument_inputs=None, mix_bit_tests=False):
        self.seen = set(cases)
        immediates = sorted(value for value in constants if 2 < value <= 0xFFFF)
        self.values = tuple(dict.fromkeys(
            (*immediates[:8], 0, 1, 2, 4, 8, 15, 16, 32, 64, 128, 255, 256, -1)
        ))
        self.frontier = {}
        self.observed = set()
        self.pending = deque()
        self.remaining = GUIDED_CASES
        self.generated = 0
        self.initial_ram_seeds = None
        self.retrying_ram_seeds = False
        self.retry_generated = 0
        self.repairs = {}
        self.fault_pending = None
        self.fault_generated = 0
        self.fault_sites = {}
        self.fault_site_pending = deque()
        self.fault_site_generated = 0
        self.comparisons = defaultdict(deque)
        self.compare_generated = 0
        self.comparison_branches = {branch for specs in compare_loads.values()
                                    for branch, spec, _ in specs
                                    if not isinstance(spec, DispatchLoad)}
        self.alternate_comparisons = defaultdict(deque)
        self.comparison_inputs_seen = defaultdict(set)
        self.alternate_compare_generated = 0
        self.alternate_observations = 0
        self.bit_tests = defaultdict(deque)
        self.bit_test_generated = 0
        self.dispatches = defaultdict(deque)
        self.dispatch_generated = 0
        self.argument_inputs = argument_inputs or {}
        self.arguments = defaultdict(deque)
        self.argument_generated = 0
        self.mix_bit_tests = mix_bit_tests
        self.baseline_missing = None
        self.mixed_has_valid = False
        self.mixed = None
        self.using_mixed = False
        self.mixed_generated = 0
        if not mix_bit_tests and any(bit_test for reads in compare_loads.values()
                                     for _, _, bit_test in reads):
            self.mixed = InputSearch(cases, constants, compare_loads,
                                     argument_inputs=argument_inputs, mix_bit_tests=True)

    def observe(self, emulator, case, edges, error):
        if self.using_mixed:
            self.mixed.observe(emulator, case, edges, error)
            return
        if self.mixed is not None and self.baseline_missing is None:
            self.mixed.observe(emulator, case, edges, error)
        path = frozenset(edges)
        fault = emulator.input_fault_address
        fault_key = (path, emulator.input_fault_pc, error,
                     None if fault is None else (fault >> 24, fault & 3))
        new_fault = (not self.retrying_ram_seeds and FAULT_SITE_CASES and error and fault is not None
                     and fault_key not in self.fault_sites
                     and len(self.fault_sites) < FAULT_SITE_SEEDS)
        key = (path, emulator.previous if error else None, error)
        new_path = key not in self.observed and len(self.observed) < 64
        alternate = (not new_path and not error and not self.mix_bit_tests
                     and self.alternate_observations < GUIDED_CASES
                     and any(pc in self.comparison_branches for pc, _ in path))
        if not new_path and not new_fault and not alternate:
            return
        reads, compared, words = initial_reads(emulator.trace, emulator.overlaps_executable,
                                               emulator.compare_reads, emulator.compare_rom_reads,
                                               emulator.compare_values)
        if alternate:
            self.alternate_observations += 1
        if not error and not self.mix_bit_tests:
            for branch, address, values, bit_test in compared:
                if isinstance(values, DispatchLoad) or not any(pc == branch for pc, _ in path):
                    continue
                variants = self.comparison_inputs_seen[branch]
                signature = address, values, bit_test
                if len(variants) < GUIDED_SEEDS and signature not in variants:
                    variants.add(signature)
                    if alternate:
                        self.alternate_comparisons[branch, False].append((case, address, values))
        if new_fault:
            occupied = set(case[0])
            occupied.update(start for start, _ in case[2])
            occupied.update(int.from_bytes(data, 'little') for _, data in case[2] if len(data) == 4)
            target = next((addr for addr in range(POINTER_TARGET + 0x2000,
                                                EWRAM + 0x38000, 0x2000)
                           if all(abs(value - addr) >= MAX_POINTER_OFFSET for value in occupied)),
                          POINTER_TARGET)
            proposals = pointer_repairs(emulator, case, words, target=target, exact_first=True)
            self.fault_sites[fault_key] = proposals
            if self.fault_site_generated:
                self.fault_site_pending.extendleft(reversed(proposals))
        if not new_path:
            return
        self.observed.add(key)
        if reads:
            self.frontier[key] = (case, reads)
        for branch in sorted({pc for pc, _ in path} & self.argument_inputs.keys()):
            for target, register, values in self.argument_inputs[branch]:
                pending = self.arguments[(branch, target), bool(error)]
                if len(pending) < GUIDED_SEEDS:
                    pending.append((case, register, values))
        for branch, address, values, bit_test in compared:
            if not any(pc == branch for pc, _ in path):
                continue
            if isinstance(values, DispatchLoad):
                pending = self.dispatches[(branch, values.target), bool(error)]
                values = values.values
            else:
                separate_bit_test = bit_test and not self.mix_bit_tests
                if self.retrying_ram_seeds and not separate_bit_test:
                    continue
                proposals = self.bit_tests if separate_bit_test else self.comparisons
                pending = proposals[branch, bool(error)]
            if len(pending) < GUIDED_SEEDS:
                pending.append((case, address, values))
        if self.retrying_ram_seeds:
            return
        if error and (repairs := pointer_repairs(emulator, case, reads)):
            if self.fault_pending is None:
                self.repairs[key] = repairs
            else:
                self.fault_pending.extend(repairs)

    def next_case(self, missing, has_valid):
        if self.mixed is not None and self.baseline_missing is None:
            self.baseline_missing = set(missing)
            self.mixed_has_valid = has_valid
        if not self.using_mixed:
            proposal = (self.next_guided_case(missing, has_valid) or self.next_dispatch(missing)
                        or self.next_argument(missing) or self.next_alternate_comparison(missing))
            if proposal is not None:
                return proposal
            if self.mixed is None:
                return None
            # Starting from the baseline observations lets bit-test mutations
            # seed RAM and pointer repairs before those budgets are spent.
            # Keep coverage local to this search so it can retry branches hit
            # by the first search when they lead to new RAM or pointer seeds.
            self.using_mixed = True
        proposal = self.mixed.next_guided_case(self.baseline_missing, self.mixed_has_valid)
        if proposal is None:
            proposal = (self.mixed.next_dispatch(self.baseline_missing)
                        or self.mixed.next_argument(self.baseline_missing))
        if proposal is not None:
            self.mixed_generated += 1
        return proposal

    def record_success(self, edges):
        if self.using_mixed:
            self.baseline_missing.difference_update(edges)
            self.mixed_has_valid = True

    def next_guided_case(self, missing, has_valid):
        if self.retrying_ram_seeds:
            proposal = self.next_ram_case(missing, has_valid)
            return proposal if proposal is not None else self.next_bit_test(missing)
        if self.compare_generated < COMPARE_CASES:
            proposal = self.next_comparison(missing, self.comparisons)
            if proposal is not None:
                self.compare_generated += 1
                if self.compare_generated == 1 and self.frontier:
                    self.initial_ram_seeds = self.frontier.copy(), self.observed.copy()
                return proposal
        proposal = self.next_ram_case(missing, has_valid)
        if proposal is not None:
            return proposal
        proposal = self.next_pointer_case(missing)
        if proposal is not None:
            return proposal
        proposal = self.next_fault_site_case(missing)
        if proposal is not None:
            return proposal
        if self.initial_ram_seeds is None:
            return self.next_bit_test(missing)
        # Comparison inputs can displace the original RAM seeds within the
        # search budget. Search again from those seeds, skipping tried cases.
        self.retrying_ram_seeds = True
        self.frontier, self.observed = self.initial_ram_seeds
        self.initial_ram_seeds = None
        self.pending.clear()
        self.remaining = GUIDED_CASES
        return self.next_guided_case(missing, has_valid)

    def next_ram_case(self, missing, has_valid):
        while self.remaining and (self.pending or self.frontier):
            generated = self.retry_generated if self.retrying_ram_seeds else self.generated
            if self.frontier and (not self.pending or generated % 32 == 0):
                self.add_seeds(missing, has_valid)
            while self.pending:
                stream = self.pending.popleft()
                case = next(stream, None)
                if case is None:
                    continue
                self.pending.append(stream)
                if case not in self.seen:
                    self.seen.add(case)
                    self.remaining -= 1
                    if self.retrying_ram_seeds:
                        self.retry_generated += 1
                    else:
                        self.generated += 1
                    return case
        return None

    def next_bit_test(self, missing):
        if self.bit_test_generated >= BIT_TEST_CASES or not self.bit_tests:
            return None
        proposal = self.next_comparison(missing, self.bit_tests)
        if proposal is not None:
            self.bit_test_generated += 1
        return proposal

    def next_dispatch(self, missing):
        if self.dispatch_generated >= DISPATCH_CASES or not self.dispatches:
            return None
        proposal = self.next_proposal(sorted(missing), self.dispatches)
        if proposal is not None:
            self.dispatch_generated += 1
        return proposal

    def next_comparison(self, missing, proposals):
        return self.next_proposal(sorted({pc for pc, _ in missing}), proposals)

    def next_alternate_comparison(self, missing):
        if self.alternate_compare_generated >= ALTERNATE_COMPARE_CASES or not self.alternate_comparisons:
            return None
        proposal = self.next_comparison(missing, self.alternate_comparisons)
        if proposal is not None:
            self.alternate_compare_generated += 1
        return proposal

    def next_argument(self, missing):
        if self.argument_generated >= ARGUMENT_CASES or not self.arguments:
            return None
        proposal = self.next_proposal(sorted(missing), self.arguments, argument=True)
        if proposal is not None:
            self.argument_generated += 1
        return proposal

    def next_proposal(self, goals, proposals, *, argument=False):
        for failed in (False, True):
            for goal in goals:
                pending = proposals.get((goal, failed))
                while pending:
                    (args, fill, memory), location, values = pending.popleft()
                    value, *rest = values
                    if rest:
                        pending.appendleft(((args, fill, memory), location, rest))
                    if argument:
                        case = args[:location] + (value,) + args[location + 1:], fill, memory
                    else:
                        case = args, fill, overlay(memory, [(location, value)])
                    if case not in self.seen:
                        self.seen.add(case)
                        return case
        return None

    def next_pointer_case(self, missing):
        if self.fault_pending is None:
            ranked = sorted(self.repairs, key=lambda key: -len(key[0] & missing))
            self.fault_pending = deque(case for key in ranked for case in self.repairs[key])
            self.repairs.clear()
            self.remaining = 0
        while self.fault_pending and self.fault_generated < FAULT_CASES:
            case = self.fault_pending.popleft()
            if case not in self.seen:
                self.seen.add(case)
                self.fault_generated += 1
                return case
        return None

    def next_fault_site_case(self, missing):
        if not FAULT_SITE_CASES:
            return None
        if not self.fault_site_generated:
            ranked = sorted(self.fault_sites, key=lambda key: (-len(key[0] & missing),
                                                               -len(key[0])))
            self.fault_site_pending.extend(case for key in ranked for case in self.fault_sites[key])
        while self.fault_site_pending and self.fault_site_generated < FAULT_SITE_CASES:
            case = self.fault_site_pending.popleft()
            if case not in self.seen:
                self.seen.add(case)
                self.fault_site_generated += 1
                return case
        return None

    def add_seeds(self, missing, has_valid):
        active = {pc for pc, _ in missing}
        ranked = sorted(self.frontier, key=lambda key: (
            bool(key[2]) if has_valid else not bool(key[2]),
            -sum(pc in active for pc, _ in key[0]),
            -len(key[0]),
        ))
        seeds = ranked[:GUIDED_SEEDS]
        alternate = next((key for key in ranked if bool(key[2]) == has_valid), None)
        if alternate is not None and alternate not in seeds:
            seeds[-1] = alternate
        for key in reversed(seeds):
            case, reads = self.frontier.pop(key)
            self.pending.appendleft(self.mutations(case, reads, key[2] is not None))

    def mutations(self, case, reads, failed):
        args, fill, memory = case
        if failed:
            words = [(addr, POINTER_TARGET.to_bytes(4, "little"))
                     for addr, width in reads if width == 4]
            if words:
                yield args, fill, overlay(memory, words)
        for value in (POINTER_TARGET, *self.values):
            for address, size in reads:
                if value == POINTER_TARGET and size != 4:
                    continue
                payload = (value & ((1 << (size * 8)) - 1)).to_bytes(size, "little")
                yield args, fill, overlay(memory, [(address, payload)])


def pointer_repairs(emulator, case, reads, *, target=POINTER_TARGET, exact_first=False):
    """Propose inputs that redirect a faulting access into fixture RAM."""
    fault = emulator.input_fault_address
    if fault is None:
        return ()
    args, fill, memory = case
    initial = [*emulator.ram[fill], *(
        (address, data) for address, data in emulator.startup.items()
        if fill == 'startup' or address in emulator.executable
    ), *memory]
    repairs = []
    for address, width in reads:
        if width != 4:
            continue
        value = initial_word(initial, address)
        offset = (fault - value) & MASK
        if offset < MAX_POINTER_OFFSET or offset > MASK - MAX_POINTER_OFFSET:
            replacement = ((target - offset) & MASK).to_bytes(4, 'little')
            repairs.append((offset, (args, fill, overlay(memory, [(address, replacement)]))))
    for i, value in enumerate(args):
        offset = (fault - value) & MASK
        if offset < MAX_POINTER_OFFSET or offset > MASK - MAX_POINTER_OFFSET:
            replacement = (target - offset) & MASK
            repairs.append((offset, (args[:i] + (replacement,) + args[i + 1:], fill, memory)))
    if exact_first:
        repairs.sort(key=lambda repair: min(repair[0], (1 << 32) - repair[0]))
    return tuple(proposal for _, proposal in repairs)


def initial_word(spans, address):
    word = bytearray(4)
    for start, data in spans:
        low, high = max(start, address), min(start + len(data), address + 4)
        if low < high:
            word[low - address:high - address] = data[low - start:high - start]
    return int.from_bytes(word, 'little')


def initial_reads(trace, executable, compare_reads, compare_rom_reads, compare_values):
    reads, compared, dispatches, observed, written = [], {}, {}, set(), set()
    paired = defaultdict(dict)
    for index, event in enumerate(trace):
        kind = event[0]
        if kind not in ("read", "write", "dma-read", "dma-write", "bios-read", "bios-write"):
            continue
        address, size = event[1:3]
        if not isinstance(address, int) or address >> 24 not in (EWRAM >> 24, IWRAM >> 24):
            continue
        if size not in (1, 2, 4):
            continue
        sites = range(address, address + size)
        if kind.endswith("write"):
            written.update(sites)
            continue
        site = address, size
        comparisons, data = compare_reads.get(index, ((), None))
        if site in observed and not comparisons:
            continue
        mutable = written.isdisjoint(sites) and not executable(address, size)
        if mutable and site not in observed:
            observed.add(site)
            reads.append(site)
        for branch, values, bit_test in comparisons:
            if isinstance(values, PairedLoad):
                if data is not None:
                    paired[branch][values.operand] = address, data, values, mutable
                continue
            if not mutable:
                continue
            if isinstance(values, ObservedLoad):
                observation = compare_values.get(branch)
                if observation is not None and index < observation[0]:
                    variants = comparison_inputs(observation[1], size, values.signed, values.operations)
                    if variants:
                        compared[branch, address, False] = variants
            elif isinstance(values, DispatchLoad):
                dispatches[branch, address, values.target] = values
            elif isinstance(values, MaskedLoad):
                if data is not None:
                    original = int.from_bytes(data, 'little')
                    bit = values.mask & -values.mask
                    match = (original & ~values.mask) | values.expected
                    other = match ^ bit if values.expected else original | bit
                    variants = (match, other, values.expected, values.expected ^ bit)
                    alternatives = tuple(value.to_bytes(size, 'little')
                                         for value in dict.fromkeys(variants) if value != original)
                    compared[branch, address, bit_test] = alternatives
            else:
                compared[branch, address, bit_test] = values
    for (branch, operand), (address, data, spec) in compare_rom_reads.items():
        if branch in paired:
            paired[branch][operand] = address, data, spec, False
    for branch, operands in paired.items():
        if len(operands) != 2:
            continue
        left, right = operands[0], operands[1]
        left_addr, left_data, _, _ = left
        right_addr, right_data, _, _ = right
        if left_addr < right_addr + len(right_data) and right_addr < left_addr + len(left_data):
            continue
        for current, peer in ((left, right), (right, left)):
            address, original, spec, mutable = current
            if not mutable:
                continue
            _, data, peer_spec, _ = peer
            value = int.from_bytes(data, 'little', signed=peer_spec.signed)
            target = apply_comparison_operations(value, peer_spec.operations)
            variants = comparison_inputs(target, len(original), spec.signed, spec.operations)
            alternatives = tuple(candidate for candidate in variants if candidate != original)
            if alternatives:
                compared[branch, address, False] = alternatives
    words = [(address, size) for address, size in reads if size == 4]
    if len(words) > FAULT_SITE_READS:
        words = words[:4] + words[-(FAULT_SITE_READS - 4):]
    if len(reads) > GUIDED_READS:
        half = GUIDED_READS // 2
        reads = reads[:half] + reads[-half:]
    return (tuple(reversed(reads)),
            tuple((branch, address, values, bit_test)
                  for (branch, address, bit_test), values in compared.items())
            + tuple((branch, address, spec, False)
                    for (branch, address, _), spec in dispatches.items()),
            tuple(reversed(words)))


def overlay(memory, replacements):
    """Append initial-memory changes as disjoint, replayable fixture spans."""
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


def stack_argument_cases(count, constants):
    generated = []
    if count:
        values = (1, 2, 4, 8, 5, 9, 16, 32, 64, 128, 255, 0xFFFFFFFF)
        pointers = tuple(0x02012000 + slot * 0x200 for slot in range(count))
        for index, (args, fill, _) in enumerate(islice(structured_inputs(constants), 32)):
            scalars = tuple(values[(index + slot) % len(values)] for slot in range(count))
            generated.append((args + scalars, fill, ()))
            generated.append((args + pointers, fill, ()))
    return generated


def unique_inputs(cases, seen):
    for case in cases:
        if case not in seen:
            seen.add(case)
            yield case


def structured_inputs(constants):
    # Try each mix of pointer and scalar registers, changing scalar values and
    # RAM backgrounds together. Pointer backgrounds make nested loads possible.
    rng = Random(0x44425645)
    masks = list(range(16))
    scalars = (0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64,
               127, 128, 255, 256, 0xFFFFFFFE, 0xFFFFFFFF)
    near_constants = tuple(dict.fromkeys(
        (value + offset) & 0xFFFFFFFF
        for value in sorted(constants) if value <= 0xFFFF
        for offset in (0, -1, 1)
    ))
    pool = scalars + near_constants + tuple(sorted(constants))
    fills = (0, 'pointers', 'pointers-nz', 'word-1', 'halfword-1', 'word-2', 255)
    for round_number in cycle(range(len(fills) * len(scalars))):
        fill = fills[round_number % len(fills)]
        rng.shuffle(masks)
        for mask in masks:
            args = tuple(
                0x02004000 + index * 0x2000 + 4 * rng.randrange(64)
                if mask & (1 << index)
                else (scalars[round_number // len(fills)] if round_number < 4 * len(fills)
                      else rng.choice(pool))
                for index in range(4)
            )
            yield args, fill, ()
