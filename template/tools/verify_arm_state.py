"""Compare compiled ARM-state lifts with the original instructions in Unicorn."""

from collections import Counter
import ctypes as ct
import json
import random
import shlex
import struct
import subprocess

import unicorn as uc
from unicorn import arm_const

from lift_arm_state import UnsupportedArm, lift_arm_state


BANK_MODES = (0x1F, 0x12, 0x13)
REGS = tuple(getattr(arm_const, f"UC_ARM_REG_R{i}") for i in range(13)) + (
    arm_const.UC_ARM_REG_SP, arm_const.UC_ARM_REG_LR, arm_const.UC_ARM_REG_PC,
)
CPSR = arm_const.UC_ARM_REG_CPSR
READ = ct.CFUNCTYPE(ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.c_uint)
WRITE = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_uint32, ct.c_uint, ct.c_uint32)


class State(ct.Structure):
    _fields_ = [("r", ct.c_uint32 * 16), ("cpsr", ct.c_uint32),
                ("banks", (ct.c_uint32 * 2) * len(BANK_MODES))]


class Bus(ct.Structure):
    _fields_ = [("context", ct.c_void_p), ("read", READ), ("write", WRITE)]


def fixture_inputs(entry, resumes, irq):
    rng = random.Random(entry)
    for pc in (entry, *resumes):
        for mask in range(1 << 14) if irq else range(16):
            regs = [rng.getrandbits(32) for _ in REGS]
            regs[15] = pc
            mode = BANK_MODES[1 if irq else mask % len(BANK_MODES)]
            flags = rng.getrandbits(4) << 28 | rng.getrandbits(2) << 6
            initial = State()
            initial.r[:] = regs
            initial.cpsr = flags | mode
            for i, bank in enumerate(initial.banks):
                bank[:] = regs[13:15] if BANK_MODES[i] == mode else (
                    rng.getrandbits(32), rng.getrandbits(32),
                )
            # Keep the intersection fixed, while varying the two registers
            # independently and alternating the callback's instruction set.
            enable = mask | (rng.getrandbits(16) & ~mask)
            pending = mask | (rng.getrandbits(16) & ~enable)
            table = [0x03001000 + 4 * i + ((mask.bit_count() + i) & 1) for i in range(13)]
            patches = {0x04000200: struct.pack("<HH", enable, pending),
                       0x03001F10: struct.pack("<13I", *table),
                       0x03007FFC: struct.pack("<I", rng.getrandbits(32))}
            yield initial, patches, enable & pending


class Original:
    def __init__(self, rom, base, graph):
        self.graph = graph
        self.edges = set()
        self.visited = set()
        emu = uc.Uc(uc.UC_ARCH_ARM, uc.UC_MODE_ARM)
        emu.ctl_set_cpu_model(arm_const.UC_CPU_ARM_TI925T)
        emu.mem_map(base, (len(rom) + 4095) & ~4095)
        emu.mem_write(base, rom)
        emu.mem_map(0x03000000, 0x8000)
        emu.mem_map(0x04000000, 0x1000)
        emu.hook_add(uc.UC_HOOK_CODE, self.on_code)
        emu.hook_add(uc.UC_HOOK_MEM_READ | uc.UC_HOOK_MEM_WRITE, self.on_memory)
        self.emu = emu

    def on_code(self, emu, pc, size, data):
        if pc not in self.graph or self.transferred():
            emu.emu_stop()
            return
        self.visited.add(pc)
        if self.previous is not None:
            self.edges.add((self.previous, pc))
        self.previous = pc

    def transferred(self):
        return self.previous is not None and self.graph[self.previous].transfers

    def on_memory(self, emu, access, address, width, value, data):
        if access == uc.UC_MEM_READ:
            value = int.from_bytes(emu.mem_read(address, width), "little")
        self.trace.append((access, address, width, value))

    def run(self, initial, patches, budget):
        emu = self.emu
        for address, contents in patches.items():
            emu.mem_write(address, contents)
        for mode, bank in zip(BANK_MODES, initial.banks):
            emu.reg_write_batch(((CPSR, mode), (REGS[13], bank[0]), (REGS[14], bank[1])))
        emu.reg_write(CPSR, initial.cpsr)
        emu.reg_write_batch(tuple(zip(REGS[:15], initial.r)))
        self.trace = []
        self.previous = None
        emu.emu_start(initial.r[15], 0, count=budget)
        regs = tuple(emu.reg_read_batch(REGS))
        cpsr = emu.reg_read(CPSR)
        banks = []
        for mode in BANK_MODES:
            emu.reg_write(CPSR, mode)
            banks.append(tuple(emu.reg_read_batch(REGS[13:15])))
        transferred = bool(self.transferred() or cpsr & 32 or regs[15] not in self.graph)
        if self.previous is not None and not transferred:
            self.edges.add((self.previous, regs[15]))
        return (int(transferred), regs, cpsr, tuple(banks), self.trace)


class Compiled:
    def __init__(self, library, entry, rom, base):
        self.function = getattr(ct.CDLL(str(library)), f"func_{entry:08X}")
        self.function.argtypes = [ct.POINTER(State), ct.POINTER(Bus), ct.c_uint]
        self.function.restype = ct.c_int
        self.rom = rom
        self.base = base
        self.bus = Bus(None, READ(self.read), WRITE(self.write))

    def read(self, context, address, width):
        if self.base <= address <= self.base + len(self.rom) - width:
            offset = address - self.base
            value = int.from_bytes(self.rom[offset:offset + width], "little")
        else:
            value = sum(self.memory.get(address + byte, 0) << (8 * byte) for byte in range(width))
        self.trace.append((uc.UC_MEM_READ, address, width, value))
        return value

    def write(self, context, address, width, value):
        self.trace.append((uc.UC_MEM_WRITE, address, width, value))
        for byte in range(width):
            self.memory[address + byte] = value >> (8 * byte) & 255

    def run(self, initial, patches, budget):
        state = State.from_buffer_copy(initial)
        self.trace = []
        self.memory = {address + i: byte for address, contents in patches.items()
                       for i, byte in enumerate(contents)}
        outcome = self.function(ct.byref(state), ct.byref(self.bus), budget)
        banks = [tuple(bank) for bank in state.banks]
        banks[BANK_MODES.index(state.cpsr & 31)] = tuple(state.r[13:15])
        return (outcome, tuple(state.r), state.cpsr, tuple(banks), self.trace)


def verify_entry(output, rom, base, region, ranges, resumes, steps, cc):
    entry = region.start
    row = {"address": f"0x{entry:08X}", "name": f"func_{entry:08X}", "mode": "arm",
           "discovery": ["rom-arm"],
           "size": region.size, "callees": {}, "verification_contract": "arm-cpu-state"}
    try:
        graph, source = lift_arm_state(rom, base, entry, ranges, resumes)
    except UnsupportedArm as error:
        return dict(row, status="unsupported", reason=str(error))
    path = output / f"func_{entry:08X}.c"
    path.write_text(source)
    library = path.with_suffix(".so")
    row.update(source=path.name, instructions=len(graph))
    result = subprocess.run([*shlex.split(cc), "-std=c99", "-O2", "-Wall", "-Wextra", "-Werror",
                             "-shared", "-fPIC", str(path), "-o", str(library)],
                            capture_output=True, text=True, check=False)
    if result.returncode:
        return dict(row, status="compile-error", reason=result.stderr)
    original = Original(rom, base, graph)
    compiled = Compiled(library, entry, rom, base)
    branches = {(pc, target) for pc, insn in graph.items() if len(insn.successors) == 2
                for target in insn.successors}
    irq = getattr(region, "irq", region.name == "irq_dispatch")
    budget = min(steps, 64)
    outcomes = Counter()
    tested = 0
    difference = None
    details = None
    for initial, patches, mask in fixture_inputs(entry, resumes, irq):
        try:
            expected = original.run(initial, patches, budget)
        except uc.UcError as error:
            return dict(row, status="unexercised", reason=str(error), tested=tested)
        actual = compiled.run(initial, patches, budget)
        if expected != actual:
            difference = {"entry": initial.r[15], "cpsr": initial.cpsr,
                          "irq_intersection": mask, "original": expected, "compiled": actual}
            break
        intended = int(not (irq and mask & 0x2000))
        if expected[0] != intended:
            details = "instruction budget prevented an expected transfer"
        outcomes[("transfer-arm", "transfer-thumb")[bool(expected[2] & 32)]
                 if expected[0] else "budget-exhausted"] += 1
        tested += 1
    row.update(tested=tested, outcomes=dict(outcomes), edges_hit=len(branches & original.edges),
               edges_total=len(branches), instructions_hit=len(original.visited))
    if difference:
        return dict(row, status="mismatch", difference=difference)
    if branches - original.edges or graph.keys() - original.visited or details is not None:
        return dict(row, status="partial", reason=details or "uncovered ARM instructions or edges")
    return dict(row, status="verified")


def verify_arm_entries(output, rom, base, selected, regions, steps, cc):
    output.mkdir()
    ranges = tuple((region.start, region.end) for region in regions.values())
    rows = []
    for entry in sorted(selected):
        region = selected[entry]
        # A startup BX can install an ARM return address inside the same
        # region; such resume points are listed with the region.
        resumes = tuple(getattr(region, "resumes", ()))
        rows.append(verify_entry(output, rom, base, region, ranges, resumes, steps, cc))
    (output / "report.json").write_text(json.dumps({"functions": rows}, indent=2) + "\n")
