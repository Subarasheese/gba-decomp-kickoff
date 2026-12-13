"""Infer word arguments from fixed Thumb stack frames and direct calls."""

from collections import defaultdict


def incoming_slots(graph, frames):
    slots = set()
    for pc, step in graph.items():
        insn = step.insn
        if step.arm_step is not None or insn.mnemonic != "ldr" or frames[pc][3] is not None:
            continue
        mem = insn.operands[1].mem
        if insn.reg_name(mem.base) != "sp" or mem.index:
            continue
        offset = mem.disp - frames[pc][0]
        if 0 <= offset < 64 and offset % 4 == 0:
            slots.add(offset)
    return slots


def outgoing_slots(graph, frames, predecessors, pc, entry):
    """Find stores in the same frame on the straight-line path to a call."""
    depth, saved, _, swapped = frames[pc]
    if swapped:
        return set()
    allocation = depth - (saved[-1][0] if saved else 0)
    slots = set()
    while pc != entry and len(predecessors[pc]) == 1:
        previous, = predecessors[pc]
        step = graph[previous]
        insn = step.insn
        if (previous + insn.size != pc or step.successors != (pc,)
                or frames[previous] != frames[pc] or step.arm_step is not None
                or step.inline_arm_enter or step.redzone is not None
                or insn.mnemonic in ("bl", "bx", "svc")):
            break
        if insn.mnemonic == "str":
            mem = insn.operands[1].mem
            if insn.reg_name(mem.base) == "sp" and not mem.index and 0 <= mem.disp < allocation:
                slots.add(mem.disp)
        pc = previous
    return slots


def infer_stack_arguments(lifter, candidates, configured, unsupported):
    # Exclude entries found only by scanning gaps. A decoded call must support
    # each conclusion independently of the load patterns in its target.
    possible = {}
    for entry, signals in candidates.items():
        if signals == ["gap-scan"] or entry in configured:
            continue
        try:
            graph, _, _ = lifter.decode(entry, lifter.max_size)
            frames = lifter.frames(graph, entry)
        except unsupported:
            continue
        slots = incoming_slots(graph, frames)
        if slots:
            possible[entry] = set(range(0, max(slots) + 4, 4))
    evidence = defaultdict(list)
    for entry, signals in candidates.items():
        if signals == ["gap-scan"]:
            continue
        try:
            graph, _, _ = lifter.decode(entry, lifter.max_size)
            calls = {
                pc: step.insn.operands[0].imm for pc, step in graph.items()
                if step.insn.mnemonic == "bl" and step.insn.operands[0].imm in possible
            }
            if not calls:
                continue
            frames = lifter.frames(graph, entry)
        except unsupported:
            continue
        predecessors = {pc: set() for pc in graph}
        for pc, step in graph.items():
            for target in step.successors:
                predecessors[target].add(pc)
        for pc, target in calls.items():
            if possible[target] <= outgoing_slots(graph, frames, predecessors, pc, entry):
                evidence[target].append(pc)
    return {
        entry: {"widths": [4] * len(possible[entry]),
                "call_sites": [f"0x{pc:08X}" for pc in sorted(set(sites))]}
        for entry, sites in sorted(evidence.items())
    }
