"""Differential execution of ARM and Thumb routines using Unicorn."""
import itertools
from collections import Counter
from math import isqrt
import random
import struct
import time
from typing import NamedTuple

try:
    from concolic import MOCK_STORE_SLOTS, MOCK_STORES, STORE_ENTRY, ConcolicSearch
except ImportError:
    from concolic import MOCK_STORE_SLOTS, MOCK_STORES, STORE_ENTRY, ConcolicSearch

try:
    import unicorn as uc
    from unicorn import arm_const as arm
except ImportError:
    uc = None


class PairedLoad(NamedTuple):
    operand: int
    signed: bool
    operations: tuple[tuple[str, int], ...] = ()


class DispatchLoad(NamedTuple):
    target: int
    values: tuple[bytes, ...]


class ObservedLoad(NamedTuple):
    comparison: int
    peer_register: int
    signed: bool
    operations: tuple[tuple[str, int], ...]


class MaskedLoad(NamedTuple):
    mask: int
    expected: int = 0


CODE = 0x01000000
STOP = CODE + 0x10000
STUBS = CODE + 0x20000
FRAME_STUB = STUBS + 0x1000
INDIRECT_STUBS = {f'_call_via_{name}': FRAME_STUB + 4 + 2 * reg
                  for reg, name in enumerate([*(f'r{i}' for i in range(10)), 'sl', 'fp', 'ip'])}
INDIRECT_REGISTERS = {addr: reg for reg, addr in enumerate(INDIRECT_STUBS.values())}
STACK_ARG_STUB = max(INDIRECT_REGISTERS) + 2
EWRAM, EWRAM_SIZE = 0x02000000, 0x40000
IWRAM, IWRAM_SIZE = 0x03000000, 0x8000
MMIO = 0x04000000
DISPSTAT = MMIO + 0x04
DISPLAY_STATUS_FLAGS = 0x0007
DISPLAY_DMA_RANGES = ((MMIO + 0x08, MMIO + 0x4C), (MMIO + 0x50, MMIO + 0x56))
DMA3_SOURCE = MMIO + 0xD4
DMA3_DESTINATION = MMIO + 0xD8
DMA3_COUNT = MMIO + 0xDC
DMA3_CONTROL = MMIO + 0xDE
IRQ_ENABLE = MMIO + 0x200
IRQ_PENDING = MMIO + 0x202
IRQ_MASK = 0x3FFF
IRQ_MASTER = MMIO + 0x208
KEY_INPUT = MMIO + 0x130
KEY_MASK = 0x03FF
IRQ_ACCESSES = {(IRQ_ENABLE, 2), (IRQ_ENABLE, 4), (IRQ_PENDING, 2)}
SIMPLE_MMIO_MASKS = {
    MMIO + 0x00: 0xFFFF,   # DISPCNT
    DISPSTAT: 0xFF38,
    MMIO + 0x06: 0x00FF,   # VCOUNT (read-only)
    MMIO + 0x08: 0xFFFF,   # BG0CNT
    MMIO + 0x0A: 0xFFFF,   # BG1CNT
    MMIO + 0x0C: 0xFFFF,   # BG2CNT
    MMIO + 0x0E: 0xFFFF,   # BG3CNT
    **{MMIO + off: 0xFFFF for off in range(0x10, 0x50, 2)},  # BGxOFS, BG2/3 affine, WIN*, MOSAIC
    MMIO + 0x50: 0x3FFF,   # BLDCNT
    MMIO + 0x52: 0x1F1F,   # BLDALPHA
    MMIO + 0x54: 0x001F,   # BLDY
    **{MMIO + off: 0xFFFF for off in range(0x60, 0xA8, 2)},  # Sound registers + FIFO_A/B
    **{MMIO + off: 0xFFFF for off in range(0xB0, 0xD4, 2)},  # DMA0..DMA2 (disable-only)
    **{MMIO + off: 0xFFFF for off in range(0x100, 0x110, 2)},  # TM0..TM3
    KEY_INPUT: KEY_MASK,
    MMIO + 0x132: 0xC3FF,  # KEYCNT
    MMIO + 0x204: 0x5FFF,  # WAITCNT
    IRQ_MASTER: 1,
    IRQ_MASTER + 2: 0,     # upper halfword of 32-bit IME
}
VCOUNT = MMIO + 0x06
# Scanlines per frame, the period of VCOUNT.
SCANLINES = 228
READ_ONLY_MMIO = {KEY_INPUT, VCOUNT}
DMA_LOW_CONTROLS = {MMIO + 0xBA, MMIO + 0xC6, MMIO + 0xD2}
DISPLAY_RAM = {
    0x05000000: 0x400,    # Palette RAM
    0x06000000: 0x18000,  # VRAM
    0x07000000: 0x400,    # OAM
}
RAM_REGIONS = {EWRAM: EWRAM_SIZE, IWRAM: IWRAM_SIZE, **DISPLAY_RAM}
# Give the test stack its own mapping and leave its surrounding addresses unmapped.
STACK = 0x0F008000
STACK_BOTTOM = STACK - 0x2000
STACK_LIMIT = STACK + 0x1000
# Results for callees the verifier replaces, one word per register result in
# call order. A case enables this by supplying memory here.
MOCK_TABLE = 0x0F100000
# Cartridge EEPROM, which save drivers reach by DMA3 one bit per unit.
EEPROM = 0x0D000000
EEPROM_END = 0x0E000000
MOCK_SIZE = 0x1000
MOCK_JUNK = 0xC10B0000
# Mock table words a case supplies, so the input search can choose the
# results of that many replaced calls.
MOCK_WORDS = 16
# A mock table word that lets its callee run instead of replacing it.
MOCK_PASS = 0xC10BFA55
# A mock table word that replaces its callee with a zero result, unless the
# callee's register summary is approximate: such a callee runs.
MOCK_AUTO = 0xC10BA070
# Spare work RAM blocks the input search aims stray pointers at.
# A replaced call through a register returns one word in r0 and, as AAPCS
# allows, leaves junk in the other scratch registers.
INDIRECT_EFFECTS = (1, ('r0', 'r1', 'r2', 'r3', 'r12'))
POINTER_BLOCKS = tuple(0x02020000 + 0x400 * index for index in range(32))
FIXTURE_MEMORY_ERROR = 'fixture memory must be in modeled GBA RAM or MMIO'
MASK = 0xFFFFFFFF
BUDGET_EXHAUSTED = 'instruction budget exhausted'
LONG_RUN_CASES = 16
# Passing cases a function needs, with every wanted edge covered, to verify.
MIN_VALID = 4
# Passing cases a run keeps for the next run to replay first.
SEED_CASES = 48
UNWRITTEN_FRAME = 'read of unwritten local frame'
# Two fills for local frame bytes that a run reads before writing them. A
# case counts only if the original gives the same result with either.
FRAME_FILLS = (0x00, 0xA5)
LONG_RUN_FACTOR = 8
# Seconds the unreachability proofs of one function may take in total.
PROOF_SECONDS = 900
BIOS_TRANSFER_BUDGET = 0x10000
# Unmapped pages a tolerant replay may create on demand. Faulting cases rerun
# with every access in these ranges backed by the fill pattern, and the trace
# comparison then covers each of those accesses.
LAZY_RANGES = ((0x00000000, 0x01000000), (EWRAM + EWRAM_SIZE, IWRAM),
               (IWRAM + IWRAM_SIZE, MMIO), (0x10000000, 0x100000000 - 0x1000))
# Unicorn crashes on accesses to a page mapped at the top of the address
# space, so the tolerant model leaves that page unmapped.
LAZY_PAGE = 0x1000
TOLERANT_MODEL_ERRORS = ('tolerant replay page limit', 'Invalid memory mapping (UC_ERR_MAP)')
LAZY_PAGE_LIMIT = 256
TOLERATED_FAULTS = ('Invalid memory read (UC_ERR_READ_UNMAPPED)',
                    'Invalid memory write (UC_ERR_WRITE_UNMAPPED)',
                    'unaligned memory access', 'access to unmodeled MMIO',
                    'DMA3 transfer outside supported memory',
                    'DMA3 transfer requires a prior DMA data latch',
                    'BIOS transfer outside modeled memory', 'unaligned BIOS halfword transfer')
FILL_WORDS = {0: 0, 1: 0x01010101, 255: MASK, 'pointers': EWRAM + 0x8000,
              'pointers-nz': EWRAM + 0x8104,
              'halfword-1': 0x00010001, 'word-1': 1, 'word-2': 2, 'startup': 0}

if uc is not None:
    ARG_REGS = (arm.UC_ARM_REG_R0, arm.UC_ARM_REG_R1, arm.UC_ARM_REG_R2, arm.UC_ARM_REG_R3)
    SAVED_REGS = (arm.UC_ARM_REG_R4, arm.UC_ARM_REG_R5, arm.UC_ARM_REG_R6,
                  arm.UC_ARM_REG_R7, arm.UC_ARM_REG_R8, arm.UC_ARM_REG_R9,
                  arm.UC_ARM_REG_R10, arm.UC_ARM_REG_R11)
    GENERAL_REGS = ARG_REGS + SAVED_REGS + (arm.UC_ARM_REG_R12,)
    TRACE_REGS = GENERAL_REGS + (arm.UC_ARM_REG_SP, arm.UC_ARM_REG_LR, arm.UC_ARM_REG_PC)


def apply_comparison_operations(value, operations):
    """Apply transformations collected while tracing backward from a comparison."""
    value &= MASK
    for operation, amount in reversed(operations):
        if operation == 'add':
            value += amount
        elif operation == 'rsbs':
            value = amount - value
        elif operation == 'lsls':
            value <<= amount
        else:
            if operation == 'asrs' and value & 0x80000000:
                value -= 0x100000000
            value >>= amount
        value &= MASK
    return value


def comparison_inputs(target, width, signed, operations, *, deltas=None):
    """Try to produce initial values for the requested comparison outcomes."""
    if deltas is None:
        deltas = (0, -1, 1)
        # Track the known low bits of the result. A left shift can make
        # target +/- 1 impossible while leaving a wider boundary reachable.
        low_bits, residue = 0, 0
        for operation, amount in reversed(operations):
            if operation == 'add':
                residue += amount
            elif operation == 'rsbs':
                residue = amount - residue
            elif operation == 'lsls':
                low_bits = min(32, low_bits + amount)
                residue <<= amount
            else:
                low_bits = max(0, low_bits - amount)
                residue >>= amount
            residue &= (1 << low_bits) - 1
        if low_bits:
            stride = 1 << low_bits
            below = (target - residue) % stride or stride
            above = (residue - target) % stride or stride
            deltas = (*deltas, -below, above)
    mask = (1 << (width * 8)) - 1
    variants = []
    for delta in deltas:
        value = (target + delta) & MASK
        raw = value
        for operation, amount in operations:
            if operation == 'add':
                raw -= amount
            elif operation == 'rsbs':
                raw = amount - raw
            elif operation == 'lsls':
                raw >>= amount
            elif operation == 'asrs' and amount == 32:
                raw &= 0x80000000
            else:
                raw <<= amount
            raw &= MASK
        # Shifts can discard bits. Confirm the representative after width and sign extension.
        data = (raw & mask).to_bytes(width, 'little')
        loaded = int.from_bytes(data, 'little', signed=signed)
        if value == apply_comparison_operations(loaded, operations):
            variants.append(data)
    return tuple(dict.fromkeys(variants))


def stub_addresses(callees):
    return {name: STUBS + 2 * i for i, name in enumerate(sorted(callees))}


def verification_callees(lifted):
    addresses = stub_addresses(lifted['callees'])
    if lifted['local_frame']:
        addresses['lift_verify_frame'] = FRAME_STUB
    if lifted.get('call_stack_widths'):
        addresses['lift_verify_stack_arg'] = STACK_ARG_STUB
    if lifted.get('indirect_sites') or lifted.get('tail_sites'):
        addresses.update(INDIRECT_STUBS)
    return {name: hex(address) for name, address in addresses.items()}


def called_before_difference(expected, observed, callees):
    """Whether a call to one of callees precedes the first difference of
    two traces. Those callees read a callee-saved register before writing
    it: they see the caller's register allocation, which C leaves open."""
    if not callees:
        return False
    for expected_event, observed_event in zip(expected, observed):
        if expected_event != observed_event:
            return False
        if expected_event[0] == 'call' and expected_event[1] in callees:
            return True
    # No event differs before one trace ends: a fault, a return value or a
    # missing tail is the difference, and no such call came before it.
    return False


def unaligned_classes_differ(expected, observed):
    """Whether two traces first differ at unaligned accesses of different
    instruction classes, such as a signed halfword load against a halfword
    load and a sign extension. Their hardware results differ by design."""
    for left, right in zip(expected, observed):
        if left != right:
            return left[0] == right[0] == 'unaligned'
    return False


def outside_tolerant_model(expected, observed):
    """Whether two traces first differ where a tolerant replay is not faithful.

    Hardware gives unaligned accesses of different instruction classes
    different results, and stack addresses outside the registered frame depend
    on each side's own stack layout.
    """
    for left, right in zip(expected, observed):
        if left == right:
            continue
        if left[0] == right[0] == 'unaligned':
            return True
        if left[0] == right[0] and len(left) == len(right) and all(
                a == b or (isinstance(a, int) and isinstance(b, int)
                           and STACK_BOTTOM <= a < STACK_LIMIT and STACK_BOTTOM <= b < STACK_LIMIT)
                for a, b in zip(left, right)):
            return True
        return False
    return False


def fixture_in_ram(address, size):
    region = address & 0xFF000000
    return (region in RAM_REGIONS and
            region <= address < address + size <= region + RAM_REGIONS[region])


def in_mock_table(address, size):
    return MOCK_TABLE <= address < address + size <= MOCK_TABLE + MOCK_SIZE


def fixture_with_mocks(address, size):
    return fixture_in_ram(address, size) or in_mock_table(address, size)


def fixture_in_memory(address, size):
    return (fixture_in_ram(address, size) or in_mock_table(address, size)
            or (address, size) in IRQ_ACCESSES or
            (size == 2 and address in SIMPLE_MMIO_MASKS))


def bios_arctan2(x, y):
    # The hardware boundary sweep covers signed 16-bit components:
    # https://retrointernals.github.io/gba-bios-reference/swi_0A_arctan2/
    if not (-0x8000 <= x <= 0x7FFF and -0x8000 <= y <= 0x7FFF):
        raise ValueError('BIOS ArcTan2 input outside modeled range')
    if y == 0:
        return (0x8000 if x < 0 else 0), y
    if x == 0:
        return (0xC000 if y < 0 else 0x4000), y

    # The BIOS divides in the dominant axis and gives the diagonal to Y
    # in the lower half-plane. Division truncates toward zero.
    if abs(x) > abs(y) or (y > 0 and abs(x) == abs(y)):
        numerator, denominator = y, x
        offset, direction = (0x8000 if x < 0 else 0), 1
    else:
        numerator, denominator = x, y
        offset, direction = (0xC000 if y < 0 else 0x4000), -1
    ratio = (abs(numerator) << 14) // abs(denominator)
    if (numerator < 0) != (denominator < 0):
        ratio = -ratio

    # Q14 Horner evaluation. With |ratio| <= 0x4000, the intermediate
    # products fit in signed 32 bits. r1 returns the negative square.
    negative_square = -((ratio * ratio) >> 14)
    polynomial = 0xA9
    for coefficient in (0x390, 0x91C, 0xFB6, 0x16AA, 0x2081, 0x3651, 0xA2F9):
        polynomial = ((polynomial * negative_square) >> 14) + coefficient
    angle = (polynomial * ratio) >> 16
    return (offset + direction * angle) & 0xFFFF, negative_square


def condition_holds(condition, cpsr):
    n, z, c, v = (bool(cpsr & (1 << bit)) for bit in (31, 30, 29, 28))
    return (z, not z, c, not c, n, not n, v, not v, c and not z, not c or z,
            n == v, n != v, not z and n == v, z or n != v)[condition]


def format_word(value):
    return '0x%08X' % value if isinstance(value, int) else repr(value)


def find_safe_callbacks(rom, base):
    """Find trivial 0-argument Thumb functions in ROM for indirect-call testing."""
    targets = []
    for pattern in (b'\x00\x20\x70\x47', b'\x01\x20\x70\x47'):
        for off in range(0, len(rom) - len(pattern) + 1, 2):
            if rom[off:off + len(pattern)] == pattern:
                targets.append((base + off) | 1)
                break
    if not targets:
        for off in range(0, len(rom) - 1, 2):
            if rom[off:off + 2] == b'\x70\x47':
                targets.append((base + off) | 1)
                break
    return tuple(targets)


def indirect_inputs(callbacks, constants):
    """Yield vtable-backed and direct-callback cases for functions with indirect calls."""
    if not callbacks:
        return
    pointers = (EWRAM + 0x1000, EWRAM + 0x2000, EWRAM + 0x3000, EWRAM + 0x4000)
    pointers_b = (EWRAM + 0x1400, EWRAM + 0x2400, EWRAM + 0x3400, EWRAM + 0x4400)
    pointers_c = (EWRAM + 0x1800, EWRAM + 0x2800, EWRAM + 0x3800, EWRAM + 0x4800)
    for target in callbacks:
        vtable = struct.pack('<iI', 0, target) * 48
        direct = struct.pack('<I', target) * 64
        for fill, addr in (('pointers', EWRAM + 0x8000), ('pointers-nz', EWRAM + 0x8104)):
            mem = ((addr, vtable),)
            for args in (pointers, pointers_b, pointers_c,
                         (pointers[0], 0, 0, 0), (pointers[0], 1, 0, 0),
                         (pointers[0], pointers[1], 0, 0)):
                yield args, fill, mem
        # Zero-filled C++ object template with valid vptr (+0x00, +0x1C), child ptr (+0x38), and global singleton.
        vt_addr = EWRAM + 0x8000
        obj = bytearray(0x60)
        struct.pack_into('<I', obj, 0x00, vt_addr)
        struct.pack_into('<I', obj, 0x1C, vt_addr)
        for off in (0x38, 0x3C, 0x40, 0x44):
            struct.pack_into('<I', obj, off, pointers[0])
        cpp_mem = (
            (vt_addr, vtable),
            (pointers[0], bytes(obj)),
            (EWRAM + 0x4, struct.pack('<I', pointers[1])),
        )
        for args in ((pointers[0], 0, 0, 0), (pointers[0], 1, 0, 0),
                     (pointers[0], 2, 0, 0), (pointers[0], 3, 0, 0), pointers):
            yield args, 0, cpp_mem
        for args in (pointers, pointers_b, (pointers[0], target, 0, 0), (target, pointers[0], 0, 0)):
            yield args, 'pointers', ((EWRAM + 0x8000, direct),)


def inputs(constants, samples, startup=False):
    """Yield deterministic input vectors and RAM backgrounds."""
    rng = random.Random(0x474241)
    zero = (0, 0, 0, 0)
    pointers = (EWRAM + 0x1000, EWRAM + 0x2000, EWRAM + 0x3000, EWRAM + 0x4000)
    pointers_b = (EWRAM + 0x1400, EWRAM + 0x2400, EWRAM + 0x3400, EWRAM + 0x4400)
    pointers_c = (EWRAM + 0x1800, EWRAM + 0x2800, EWRAM + 0x3800, EWRAM + 0x4800)
    values = dict.fromkeys([0, 1, MASK, 0x80000000, 0x7FFFFFFF, 2, 31, 32, 255, 256] + [
        (n + d) & MASK for n in sorted(constants) if n <= 0x10000 for d in (0, -1, 1)])
    cases = [(zero, 0), (pointers, 0), (pointers, 1), (pointers, 255),
             (pointers_b, 0), (pointers_c, 0)]
    iwram = tuple(IWRAM + (0x2000 if startup else 0) + i * 0x100 for i in range(1, 5))
    for fill in ('pointers', 'pointers-nz'):
        for args in (zero, pointers, pointers_b, pointers_c, iwram, (pointers[0],) * 4,
                     (iwram[0],) * 4, (pointers[0], 1, 0, 0), (pointers[0], 0, 1, 0),
                     (pointers[0], 0, 0, 0), (1, 0, 0, 0)):
            cases.append((args, fill))
    for value in [n for n in sorted(constants) if n <= 0x10000][:8]:
        for fill in ('pointers', 'pointers-nz'):
            cases.append(((pointers[0], value, 0, 0), fill))
            cases.append(((pointers[0], pointers[1], value, 0), fill))
        if 2 < value <= 255:
            cases.append((pointers, ('word', value)))
            cases.append((pointers, ('byte', value)))
            cases.append((zero, ('word', value)))
            cases.append((zero, ('byte', value)))
        elif value > 255:
            cases.append((pointers, ('word', value)))
            cases.append((zero, ('word', value)))
    cases.extend((args, fill) for args in (iwram, (pointers[0],) * 4, (iwram[0],) * 4)
                 for fill in (0, 1))
    cases.extend((args, fill) for fill in ('halfword-1', 'word-1', 'word-2')
                 for args in (pointers, iwram, zero, (pointers[0],) * 4))
    pool = tuple(values)
    cases.extend((tuple(rng.choice(pool) for _ in range(4)), i % 2) for i in range(4))
    cases.extend((tuple(rng.getrandbits(32) for _ in range(4)), i % 2) for i in range(4))
    for value in values:
        cases.append(((value,) * 4, 0))
        for i in range(4):
            args = list(pointers)
            args[i] = value
            cases.append((tuple(args), 0))
            if value in constants:
                args = list(zero)
                args[i] = value
                cases.append((tuple(args), 0))
    for i, j in itertools.combinations(range(4), 2):
        args = list(pointers)
        args[i], args[j] = 0, 1
        cases.append((tuple(args), 0))
        args[i], args[j] = 1, 0
        cases.append((tuple(args), 0))
    for i in range(samples):
        cases.append((tuple(rng.choice(pool) for _ in range(4)), i % 2))
        cases.append((tuple(rng.getrandbits(32) for _ in range(4)), i % 2))
    for args, fill in itertools.islice(dict.fromkeys(cases), samples):
        yield args, fill, ()
    if startup:
        for args in (zero, pointers, (pointers[0], 0, 0, 0), (pointers[0], 1, 0, 0)):
            yield args, 'startup', ()


class Emulator:
    indirect_replaceable = False

    def __init__(self, rom, base, startup_copies=(), callback_inputs=None):
        self.callback_inputs = callback_inputs
        self.tracer = None
        self.call_effects, self.mock_targets, self.mocked_callees = {}, set(), set()
        self.mocking, self.mocked = False, 0
        # Thumb loads and stores at unaligned addresses behave as on the ARM7.
        self.arm7_alignment = True
        self.odd_halfword_load = False
        # A byte to fill the local frame with, letting runs read it unwritten.
        self.frame_fill = None
        self.realigned = None
        # ABI checks hold the routine to the calling convention. Verifiers that
        # compare every instruction's effects can accept other code, such as
        # a shared epilogue that restores its caller's registers.
        self.require_abi = True
        self.lazy, self.lazy_pages, self.plain_mmio = False, set(), {}
        self.rom = rom
        self.base = base
        self.end = base + len(rom)
        self.startup = {}
        self.executable = {}
        for source, destination, size, executable in startup_copies:
            region = destination & 0xFF000000
            if (not base <= source < source + size <= self.end
                    or region not in (EWRAM, IWRAM)
                    or not fixture_in_ram(destination, size)
                    or (source | destination | size) % 4
                    or any(destination < addr + len(data) and addr < destination + size
                           for addr, data in self.startup.items())):
                raise ValueError('invalid startup ROM-to-RAM copy')
            self.startup[destination] = rom[source - base:source - base + size]
            if executable:
                self.executable[destination] = destination + size
        self.uc = uc.Uc(uc.UC_ARCH_ARM, uc.UC_MODE_THUMB)
        self.uc.ctl_set_cpu_model(arm.UC_CPU_ARM_TI925T)
        self.uc.mem_map(base, (len(rom) + 0xFFF) & ~0xFFF, uc.UC_PROT_READ | uc.UC_PROT_EXEC)
        self.uc.mem_write(base, rom)
        for address, size in RAM_REGIONS.items():
            permissions = uc.UC_PROT_READ | uc.UC_PROT_WRITE
            if any(address <= start < address + size for start in self.executable):
                permissions |= uc.UC_PROT_EXEC
            self.uc.mem_map(address, (size + 0xFFF) & ~0xFFF, permissions)
        self.uc.mem_map(STACK_BOTTOM, STACK_LIMIT - STACK_BOTTOM, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
        self.uc.mem_map(MOCK_TABLE, MOCK_SIZE, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
        self.uc.mem_map(MMIO, 0x1000, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
        self.uc.mem_map(CODE, 0x30000, uc.UC_PROT_READ | uc.UC_PROT_EXEC)
        self.uc.mem_write(STUBS, b'\xc0\x46' * 2048)
        self.uc.mem_write(FRAME_STUB, b'\x70\x47')  # bx lr
        self.uc.mem_write(STACK_ARG_STUB, b'\x70\x47')
        for addr, reg in INDIRECT_REGISTERS.items():
            self.uc.mem_write(addr, struct.pack('<H', 0x4700 | (reg << 3)))
        self.uc.hook_add(uc.UC_HOOK_CODE, self.code_hook)
        self.uc.hook_add(uc.UC_HOOK_INTR, self.interrupt_hook)
        self.uc.hook_add(uc.UC_HOOK_MEM_READ | uc.UC_HOOK_MEM_WRITE, self.mem_hook)
        self.uc.hook_add(uc.UC_HOOK_MEM_READ_UNMAPPED | uc.UC_HOOK_MEM_WRITE_UNMAPPED,
                         self.unmapped_access)
        self.context = self.uc.context_save()
        self.ram = {
            name: tuple((address, struct.pack('<I', word) * (size // 4))
                        for address, size in RAM_REGIONS.items())
            for name, word in FILL_WORDS.items()
        }

    def install(self, candidate):
        if not 0 < len(candidate) <= STOP - CODE:
            raise ValueError('compiled candidate exceeds emulator code region')
        self.uc.mem_write(CODE, candidate)
        self.uc.ctl_remove_cache(CODE, STOP)
        self.candidate_end = CODE + len(candidate)

    def safe_callbacks(self):
        if not hasattr(self, '_safe_callbacks'):
            self._safe_callbacks = find_safe_callbacks(self.rom, self.base)
        return self._safe_callbacks

    def unmodeled(self, reason, *event):
        """Abort, or in a tolerant replay record the event and skip its effect."""
        if self.lazy:
            self.trace.append(('unmodeled', reason, *event))
        else:
            self.abort(reason)

    def abort(self, reason):
        self.reason = reason
        self.uc.emu_stop()

    def abort_access(self, reason, address):
        self.input_fault_address = address
        self.input_fault_pc = self.uc.reg_read(arm.UC_ARM_REG_PC)
        self.abort(reason)

    def unmapped_access(self, emu, access, addr, size, value, user_data):
        if self.lazy and not self.reason:
            pages = range(addr & ~(LAZY_PAGE - 1), addr + size, LAZY_PAGE)
            if all(any(start <= page < end for start, end in LAZY_RANGES) for page in pages):
                for page in pages:
                    if page in self.lazy_pages:
                        continue
                    if len(self.lazy_pages) >= LAZY_PAGE_LIMIT:
                        self.abort('tolerant replay page limit')
                        return False
                    emu.mem_map(page, LAZY_PAGE, uc.UC_PROT_READ | uc.UC_PROT_WRITE)
                    emu.mem_write(page, self.fill_word.to_bytes(4, 'little') * (LAZY_PAGE // 4))
                    self.lazy_pages.add(page)
                return True
        if not self.reason:
            self.input_fault_address = addr
            self.input_fault_pc = emu.reg_read(arm.UC_ARM_REG_PC)
        return False

    def overlaps_executable(self, address, size):
        return any(address < end and start < address + size
                   for start, end in self.executable.items())

    def interrupt_hook(self, emu, interrupt, user_data):
        pc = emu.reg_read(arm.UC_ARM_REG_PC)
        cpsr = emu.reg_read(arm.UC_ARM_REG_CPSR)
        # Unicorn reports SVC with PC advanced to the next instruction.
        if interrupt == 2 and cpsr & 0x20:
            service, opcode = emu.mem_read(pc - 2, 2)
            if opcode == 0xDF and service == 6:
                num = emu.reg_read(ARG_REGS[0])
                den = emu.reg_read(ARG_REGS[1])
                if num >= 0x80000000: num -= 0x100000000
                if den >= 0x80000000: den -= 0x100000000
                if den == 0 or (num == -0x80000000 and den == -1):
                    self.abort('BIOS division by zero or overflow')
                    return
                quot = int(num / den)
                rem = num - quot * den
                emu.reg_write(ARG_REGS[0], quot & MASK)
                emu.reg_write(ARG_REGS[1], rem & MASK)
                emu.reg_write(ARG_REGS[3], abs(quot) & MASK)
                return
            if opcode == 0xDF and service == 8:
                root = isqrt(emu.reg_read(ARG_REGS[0]))
                for index in (0, 1, 3):
                    emu.reg_write(ARG_REGS[index], root)
                return
            if opcode == 0xDF and service == 0xA:
                x, y = (emu.reg_read(reg) for reg in ARG_REGS[:2])
                x, y = (value if value < 0x80000000 else value - 0x100000000
                        for value in (x, y))
                try:
                    angle, scratch = bios_arctan2(x, y)
                except ValueError as error:
                    self.abort(str(error))
                    return
                emu.reg_write(ARG_REGS[0], angle)
                emu.reg_write(ARG_REGS[1], scratch & MASK)
                emu.reg_write(ARG_REGS[3], 0x170)
                return
            if opcode == 0xDF and service in (0xB, 0xC):
                self.bios_cpu_set(service == 0xC)
                return
            if opcode == 0xDF and service == 0:
                self.trace.append(('bios', 0))
                self.stop_spin()
                return
            if opcode == 0xDF and service in (3, 5):
                self.trace.append(('bios', service))
                for reg in ARG_REGS:
                    emu.reg_write(reg, 0)
                return
            if opcode == 0xDF and service == 0xE:
                self.trace.append(('bios', service, *(self.normalize_word(emu.reg_read(reg)) for reg in ARG_REGS[:3])))
                for reg in ARG_REGS:
                    emu.reg_write(reg, 0)
                return
            if opcode == 0xDF and service in (0x11, 0x12, 0x13, 0x14, 0x15):
                self.trace.append(('bios', service, *(self.normalize_word(emu.reg_read(reg)) for reg in ARG_REGS[:2])))
                for reg in ARG_REGS:
                    emu.reg_write(reg, 0)
                return
            if opcode == 0xDF and service == 0x19:
                self.trace.append(('bios', service, self.normalize_word(emu.reg_read(ARG_REGS[0]))))
                for reg in ARG_REGS:
                    emu.reg_write(reg, 0)
                return
        self.abort('unsupported CPU exception or BIOS service')

    def bios_cpu_set(self, fast):
        src, dst, control = (self.uc.reg_read(reg) for reg in ARG_REGS[:3])
        count = control & 0x1FFFFF
        if not fast:
            # CpuSet returns via r3, which holds the BIOS SWI epilogue address.
            self.uc.reg_write(ARG_REGS[3], 0x170)
        if not (count and src & 0x0E000000 and (src + count * 4) & 0x0E000000):
            return
        fill = bool(control & 0x01000000)
        width = 4 if fast or control & 0x04000000 else 2
        block = 8 if fast else 1
        transfers = (count + block - 1) // block * block
        if width == 2 and (src | dst) & 1:
            self.unmodeled('unaligned BIOS halfword transfer', src, dst, control)
            return
        source = src & -width
        dest = dst & -width
        source_size = width * (1 if fill else transfers)
        dest_size = width * transfers
        source_ok = (fixture_in_ram(source, source_size) or
                     STACK_BOTTOM <= source < source + source_size <= STACK_LIMIT or
                     self.base <= source < source + source_size <= self.end)
        dest_ok = (fixture_in_ram(dest, dest_size) or
                   STACK_BOTTOM <= dest < dest + dest_size <= STACK_LIMIT)
        if not source_ok or not dest_ok:
            self.unmodeled('BIOS transfer outside modeled memory', self.normalize_word(src),
                           self.normalize_word(dst), control)
            return
        if transfers > self.bios_transfer_budget:
            self.abort('BIOS transfer budget exhausted')
            return
        self.bios_transfer_budget -= transfers

        def read(address):
            self.mem_hook(self.uc, uc.UC_MEM_READ, address, width, 0, None)
            return bytes(self.uc.mem_read(address, width))

        words = []
        if fill:
            word = read(source)
            if fast:
                # FastSet fill uses LDR, whose unaligned value rotates on ARM7.
                shift = src % 4
                word = word[shift:] + word[:shift]
            words = [word] * block
        for index in range(0, transfers, block):
            if not fill:
                words = [read(source + (index + j) * width) for j in range(block)]
            if self.reason:
                return
            for j, data in enumerate(words):
                address = dest + (index + j) * width
                self.mem_hook(self.uc, uc.UC_MEM_WRITE, address, width, int.from_bytes(data, 'little'), None)
                if self.reason:
                    return
                self.uc.mem_write(address, data)
        if fast:
            self.uc.reg_write(ARG_REGS[3], int.from_bytes(words[1], 'little'))
        if width == 4:
            advance = (0 if fast else 4) if fill else dest_size
            self.uc.reg_write(ARG_REGS[0], (src + advance) & MASK)
            self.uc.reg_write(ARG_REGS[1], (dst + dest_size) & MASK)

    def code_hook(self, emu, pc, size, user_data):
        if self.realigned is not None:
            self.finish_realigned(emu)
        if (len(self.links) == 1 and pc == self.links[-1][0] and self.awaited
                and self.awaited[-1][0] == pc):
            # A replaceable callee returned. The tracer learns its result
            # before it models the instruction that uses it.
            _, results, address = self.awaited.pop()
            if self.tracer is not None:
                if address is None:
                    self.tracer.call_returned(
                        [emu.reg_read(ARG_REGS[index]) for index in range(max(results, 1))])
                else:
                    self.tracer.passed_call(
                        [address + 4 * index for index in range(max(results, 1))])
        if self.tracer is not None:
            self.tracer.step(emu, pc, size, arm.UC_ARM_REG_CPSR, TRACE_REGS)
        if self.arm7_alignment and size == 2:
            self.realign(emu, pc)
        self.dma_latch, self.next_dma_latch = self.next_dma_latch, None
        if self.links and pc == self.links[-1][0]:
            self.links.pop()
        if pc == STOP:
            if self.links:
                self.abort('external call did not return to its caller')
                return
            self.returned = True
            emu.emu_stop()
            return
        if self.compiled and pc == FRAME_STUB:
            base = emu.reg_read(ARG_REGS[0])
            sp = emu.reg_read(arm.UC_ARM_REG_SP)
            if (self.links or not self.frame_size or self.frame_base is not None or base % 4
                    or not STACK_BOTTOM <= sp <= base < base + self.frame_size <= STACK):
                self.abort('invalid compiled local frame registration')
            else:
                self.frame_base = base
                if self.frame_fill is not None:
                    emu.mem_write(base, bytes((self.frame_fill,)) * self.frame_size)
            return
        if self.compiled and self.call_stack_widths and pc == STACK_ARG_STUB:
            addr, width = (emu.reg_read(reg) for reg in ARG_REGS[:2])
            offset = self.frame_offset(addr)
            if (self.links or width not in (1, 2, 4) or addr % 4 or offset is None
                    or offset + width > self.frame_size):
                self.abort('invalid outgoing stack argument read')
                return
            argument = self.read_stack_argument(addr, width)
            if argument is not None:
                emu.reg_write(ARG_REGS[0], argument)
            return
        if self.compiled and (self.indirect_sites or self.tail_sites) and pc in INDIRECT_REGISTERS:
            self.record_indirect_call(INDIRECT_REGISTERS[pc])
            return
        if self.compiled and pc in self.stubs:
            if self.links:
                self.abort('call from ROM into candidate stub')
                return
            dest = self.stubs[pc]
            if not self.record_call(dest):
                emu.reg_write(arm.UC_ARM_REG_PC, dest | int(not self.overlaps_executable(dest, 1)))
            return
        if self.links:
            if (not self.base <= pc < pc + size <= self.end
                    and not any(start <= pc < pc + size <= end
                                for start, end in self.executable.items())):
                self.abort('external call left ROM and startup code')
            return
        if self.compiled:
            if not CODE <= pc < pc + size <= self.candidate_end:
                self.abort('candidate jumped outside compiled text')
            elif self.spin_sites and size == 2:
                word = int.from_bytes(emu.mem_read(pc, 2), 'little')
                condition = (word >> 8) & 15
                if word == 0xE7FE or (word & 0xF0FF == 0xD0FE and condition < 14
                                     and condition_holds(condition,
                                                         emu.reg_read(arm.UC_ARM_REG_CPSR))):
                    self.stop_spin()
        elif pc in self.instructions:
            if self.previous is not None:
                self.edges.add((self.previous, pc))
            self.previous = pc
            for branch, register in self.compared_registers.get(pc, ()):
                self.compare_values[branch] = len(self.trace), emu.reg_read(GENERAL_REGS[register])
            if pc in self.predicates:
                cpsr = emu.reg_read(arm.UC_ARM_REG_CPSR)
                self.edges.add((pc, condition_holds(self.predicates[pc], cpsr)))
            if pc in self.call_sites:
                self.record_call(self.call_sites[pc], return_pc=pc + 4)
            elif pc in self.tail_sites:
                lr = emu.reg_read(arm.UC_ARM_REG_LR)
                if lr != (STOP | 1) or emu.reg_read(arm.UC_ARM_REG_SP) != STACK:
                    self.abort('invalid ARM tail call frame')
                else:
                    self.record_indirect_call(self.tail_sites[pc])
            elif pc in self.indirect_sites:
                reg, width = self.indirect_sites[pc]
                if width == 2 and emu.reg_read(arm.UC_ARM_REG_LR) != ((pc + width) | 1):
                    self.abort('indirect call did not set Thumb return address')
                    return
                self.record_indirect_call(reg, return_pc=pc + width,
                                          arity=self.callback_arities.get(pc, 4))
            elif pc in self.spin_sites:
                condition = self.spin_sites[pc]
                if condition == 14 or condition_holds(condition, emu.reg_read(arm.UC_ARM_REG_CPSR)):
                    self.edges.add((pc, pc))
                    self.stop_spin()
        else:
            self.abort('original jumped outside lifted instructions')

    def realign(self, emu, pc):
        """Give an unaligned Thumb load or store its ARM7TDMI result.

        The ARM7 accesses the aligned address: a word load rotates the word,
        an odd halfword load rotates the halfword and an odd signed halfword
        load reads one signed byte. Unicorn instead accesses the unaligned
        bytes, so the base register is aligned for this instruction and the
        result corrected before the next one. The memory hooks see the
        aligned access, as on the bus.
        """
        word = int.from_bytes(emu.mem_read(pc, 2), 'little')
        top = word >> 12
        if top == 5:
            kind = ('str', 'strh', 'strb', 'ldrsb', 'ldr', 'ldrh', 'ldrb', 'ldrsh')[(word >> 9) & 7]
            rm, base, rd = (word >> 6) & 7, (word >> 3) & 7, word & 7
            if rm == base:
                return
            address = emu.reg_read(GENERAL_REGS[base]) + emu.reg_read(GENERAL_REGS[rm])
        elif top == 6:
            kind = 'ldr' if word & 0x800 else 'str'
            base, rd = (word >> 3) & 7, word & 7
            address = emu.reg_read(GENERAL_REGS[base]) + ((word >> 6) & 31) * 4
        elif top == 8:
            kind = 'ldrh' if word & 0x800 else 'strh'
            base, rd = (word >> 3) & 7, word & 7
            address = emu.reg_read(GENERAL_REGS[base]) + ((word >> 6) & 31) * 2
        elif top == 0xC and word & 0xFF:
            kind = 'ldm' if word & 0x800 else 'stm'
            base, rd = (word >> 8) & 7, None
            if kind == 'stm' and word >> base & 1:
                return
            address = emu.reg_read(GENERAL_REGS[base])
        else:
            return
        width = 2 if kind in ('strh', 'ldrh', 'ldrsh') else 1 if kind.endswith('b') else 4
        delta = (address & MASK) % width
        if not delta or kind.startswith('st') and rd == base:
            return
        self.trace.append(('unaligned', self.access_class()))
        if kind in ('ldrh', 'ldrsh') and not self.compiled:
            # An odd halfword load gives a value no C halfword access has: a
            # rotated halfword with its top byte set, or one signed byte. The
            # compiler assumes otherwise, so cases whose results differ after
            # one are outside the model.
            self.odd_halfword_load = True
        register = GENERAL_REGS[base]
        emu.reg_write(register, (emu.reg_read(register) - delta) & MASK)
        loaded = rd == base or kind == 'ldm' and word >> base & 1
        self.realigned = (kind, rd, base, delta, not loaded)

    def finish_realigned(self, emu):
        kind, rd, base, delta, restore = self.realigned
        self.realigned = None
        if restore:
            register = GENERAL_REGS[base]
            emu.reg_write(register, (emu.reg_read(register) + delta) & MASK)
        if kind in ('ldr', 'ldrh', 'ldrsh'):
            register = GENERAL_REGS[rd]
            value = emu.reg_read(register)
            if kind == 'ldr':
                value = (value >> 8 * delta | value << 32 - 8 * delta) & MASK
            elif kind == 'ldrh':
                half = value & 0xFFFF
                value = (half >> 8 | half << 24) & MASK
            else:
                byte = (value >> 8) & 0xFF
                value = (byte - ((byte & 0x80) << 1)) & MASK
            emu.reg_write(register, value)

    def stop_spin(self):
        self.spun = True
        self.trace.append(('spin',))
        self.uc.emu_stop()

    def record_indirect_call(self, reg, return_pc=None, arity=4):
        target = self.uc.reg_read(GENERAL_REGS[reg])
        if self.tracer is not None:
            self.tracer.indirect_call(self.uc.reg_read(arm.UC_ARM_REG_PC), reg, target)
        pc = target & ~1
        if self.links or pc in self.instructions or (not target & 1 and pc & 3) or not (
                self.base <= pc < self.end or self.overlaps_executable(pc, 1)):
            self.abort('indirect call target outside supported code')
            return
        registers = ARG_REGS
        if self.callback_arities:
            if self.callback_inputs is None:
                self.abort('missing callback input analysis')
                return
            used = tuple(int(name[1:]) for name in self.callback_inputs(target))
            if any(index >= arity for index in used):
                self.abort('callback target exceeds configured argument count')
                return
            registers = tuple(ARG_REGS[index] for index in used)
        self.record_call(target, return_pc=return_pc, callback_registers=registers)

    def record_call(self, target, return_pc=None, callback_registers=None):
        indirect = callback_registers is not None
        if return_pc is None:
            return_pc = self.uc.reg_read(arm.UC_ARM_REG_LR) & ~1
        sp = self.uc.reg_read(arm.UC_ARM_REG_SP)
        widths = () if indirect else self.call_stack_widths.get(target, ())
        if not self.links:
            # A routine can leave a return address in a register, such as r0
            # after `pop {r0}; bx r0`. Both sides make the same calls, so the
            # call's position identifies it apart from the code layout.
            # Only the Thumb form with bit 0 set: an even word is as likely
            # to be ordinary data that happens to equal the address.
            self.return_marks.setdefault(return_pc | 1, self.calls)
            if not self.compiled:
                self.original_returns.append(return_pc | 1)
            elif self.calls < len(getattr(self, 'original_returns', ())):
                # The C can also carry the original's link word as a
                # constant, as for `mov r2, pc; mov lr, r2; bx r1`. That
                # word marks the same call on the compiled side.
                self.return_marks.setdefault(self.original_returns[self.calls], self.calls)
            self.calls += 1
        self.links.append((return_pc, sp, widths))
        registers = (callback_registers if indirect else
                     (ARG_REGS[int(reg[1:])] for reg in self.call_args[target]))
        args = tuple(self.normalize_word(self.uc.reg_read(reg)) for reg in registers)
        for index, width in enumerate(widths):
            arg = self.read_stack_argument(sp + index * 4, width)
            if arg is None:
                return False
            args += (self.normalize_word(arg) if width == 4 else arg,)
        self.trace.append(('indirect-call' if indirect else 'call', target, args))
        if not indirect and len(self.links) == 1 and target in self.call_effects:
            return self.mock_call(target, return_pc)
        if indirect and len(self.links) == 1 and self.indirect_replaceable and self.mocking:
            # The routine actually called is what the coverage then depends on.
            return self.mock_call(target & ~1, return_pc, INDIRECT_EFFECTS)
        if not indirect and len(self.links) == 1 and target in self.replaceable:
            # What the callee returns, as a starting point for replacing it.
            self.awaited.append((return_pc, self.replaceable[target][0], None))
        elif indirect and len(self.links) == 1 and self.indirect_replaceable:
            self.awaited.append((return_pc, INDIRECT_EFFECTS[0], None))
        return False

    def apply_mock_stores(self):
        """Write the bytes the case lets this replaced call store in RAM.
        The same writes happen on both sides, as a callee's would."""
        call, self.replaced = self.replaced, self.replaced + 1
        if self.tracer is not None:
            self.tracer.replaced_call()
        table = bytes(self.uc.mem_read(MOCK_STORES, MOCK_STORE_SLOTS * STORE_ENTRY.size))
        for slot in range(MOCK_STORE_SLOTS):
            number, value, _, target = STORE_ENTRY.unpack_from(table, slot * STORE_ENTRY.size)
            if not number:
                break
            if number == call + 1 and fixture_in_ram(target, 1):
                self.uc.mem_write(target, bytes((value,)))

    def mock_call(self, target, return_pc, effects=None):
        """Return from a callee at once with results from the mock table.

        A MOCK_PASS word lets the callee run instead, and so does a MOCK_AUTO
        word for a callee with an approximate summary; MOCK_AUTO otherwise
        gives zero results. Either way the tracer treats the words as the
        results, so the input search can still replace them.
        The callee's clobbered registers get the same junk on both sides. Its
        other registers and memory stay as they are, as the lifted C assumes.
        """
        results, clobbers = effects or self.call_effects[target]
        address = MOCK_TABLE + 4 * self.mocked
        if address + 4 * max(results, 1) > MOCK_STORES:
            self.abort('mock table exhausted')
            return False
        word = struct.unpack_from('<I', self.uc.mem_read(address, 4))[0]
        if word == MOCK_PASS or word == MOCK_AUTO and target in self.approximate:
            # The callee runs; its words can still replace its result.
            self.mocked += max(results, 1)
            self.awaited.append((return_pc, results, address))
            return False
        self.links.pop()
        self.mock_targets.add(target)
        self.apply_mock_stores()
        self.uc.reg_write(arm.UC_ARM_REG_LR, return_pc | 1)
        for index, name in enumerate(clobbers):
            self.uc.reg_write(GENERAL_REGS[int(name[1:])], MOCK_JUNK + 0x100 * self.mocked + index)
        values = struct.unpack_from('<%dI' % max(results, 1), self.uc.mem_read(address, 4 * max(results, 1)))
        automatic = word == MOCK_AUTO
        if automatic:
            values = (0,) * len(values)
        for index, value in enumerate(values):
            self.uc.reg_write(ARG_REGS[index], value)
        if self.tracer is not None:
            addresses = [address + 4 * i for i in range(len(values))]
            if automatic:
                # The words stand for the zero results, as for a callee that ran.
                self.tracer.passed_call(addresses)
            else:
                self.tracer.mocked_call(addresses)
        self.mocked += len(values)
        self.uc.reg_write(arm.UC_ARM_REG_PC, return_pc | 1)
        return True

    def read_stack_argument(self, addr, width):
        if (not STACK_BOTTOM <= addr < addr + width <= STACK
                or any(byte not in self.stack_written for byte in range(addr, addr + width))):
            self.abort('read of unwritten outgoing stack argument')
            return None
        return int.from_bytes(self.uc.mem_read(addr, width), 'little')

    def frame_offset(self, addr):
        if self.frame_base is not None and self.frame_base <= addr < self.frame_base + self.frame_size:
            return addr - self.frame_base
        return None

    def callee_stack_offset(self, value):
        """A callee's stack address relative to the stack pointer at the call.

        Callees run the same ROM code on both sides, so their own stack use
        matches relative to that point even where the two frames differ.
        """
        if self.links and STACK_BOTTOM <= value < self.links[0][1]:
            return value - self.links[0][1]
        return None

    def normalize_word(self, value):
        offset = self.frame_offset(value)
        if offset is not None:
            return ('frame', offset)
        offset = self.callee_stack_offset(value)
        if offset is not None:
            return ('callee-stack', offset)
        call = self.return_marks.get(value)
        return ('return-address', call) if call is not None else value

    def dma_stack_span(self, address):
        if self.frame_offset(address) is not None:
            return self.frame_base, self.frame_base + self.frame_size
        if self.callee_stack_offset(address) is not None:
            return self.uc.reg_read(arm.UC_ARM_REG_SP), self.links[0][1]
        return None

    def dma_stack_write_allowed(self, start, end):
        if self.callee_stack_offset(start) is None:
            return False
        return self.uc.reg_read(arm.UC_ARM_REG_SP) <= start < end <= self.links[0][1]

    def dma3_transfer(self):
        control = self.dma3[DMA3_CONTROL]
        source_mode = (control >> 7) & 3
        dest_mode = (control >> 5) & 3
        if control & 0x7A00 or source_mode == 3:
            self.abort('unsupported DMA3 control mode')
            return
        if not {DMA3_SOURCE, DMA3_DESTINATION, DMA3_COUNT} <= self.dma3.keys():
            self.abort('DMA3 transfer used uninitialized registers')
            return
        width = 4 if control & 0x0400 else 2
        count = self.dma3[DMA3_COUNT] or 0x10000
        source = self.dma3[DMA3_SOURCE] & (0x10000000 - width)
        dest = self.dma3[DMA3_DESTINATION] & (0x10000000 - width)
        source_step = (width, -width, 0)[source_mode]
        dest_step = (width, -width, 0, width)[dest_mode]
        source_end = source + source_step * (count - 1)
        dest_end = dest + dest_step * (count - 1)
        lo, hi = min(source, source_end), max(source, source_end) + width
        rom_source = self.base <= lo < hi <= self.end
        latched_source = 0 <= lo < hi <= EWRAM
        stack_source = self.dma_stack_span(lo)
        if stack_source is not None:
            bottom, top = stack_source
            if (self.uc.reg_read(arm.UC_ARM_REG_SP) > bottom
                    or hi > top
                    or any(addr not in self.stack_written for addr in range(lo, hi))):
                self.abort('DMA3 read outside initialized stack')
                return
        dest_lo, dest_hi = min(dest, dest_end), max(dest, dest_end) + width
        stack_dest = self.dma_stack_write_allowed(dest_lo, dest_hi)
        display_dest = any(start <= dest_lo < dest_hi <= end for start, end in DISPLAY_DMA_RANGES)
        # The EEPROM takes bit 0 of each unit written and gives one bit per
        # unit read. Its contents come from the run's RAM fill, so the cases
        # see different saves; the bits each side sends are compared.
        eeprom_source = EEPROM <= lo < hi <= EEPROM_END
        eeprom_dest = EEPROM <= dest_lo < dest_hi <= EEPROM_END
        if ((not (rom_source or latched_source or eeprom_source) and stack_source is None
             and not fixture_in_ram(lo, hi - lo))
                or (rom_source and source_mode != 0)
                or (not (stack_dest or display_dest or eeprom_dest)
                    and not fixture_in_ram(dest_lo, dest_hi - dest_lo))
                or (eeprom_source and eeprom_dest)
                or self.overlaps_executable(dest_lo, dest_hi - dest_lo)):
            self.unmodeled('DMA3 transfer outside supported memory')
            self.dma3[DMA3_CONTROL] = control & ~0x8000
            return
        if latched_source and self.dma_transfer_latch is None:
            self.unmodeled('DMA3 transfer requires a prior DMA data latch')
            self.dma3[DMA3_CONTROL] = control & ~0x8000
            return
        if count > self.dma_budget:
            self.abort('DMA3 transfer budget exhausted')
            return
        self.dma_budget -= count
        if stack_dest:
            self.stack_written.update(range(dest_lo, dest_hi))
        for _ in range(count):
            if latched_source:
                # Sources below EWRAM leave the transfer latch intact. A
                # halfword store selects the latch lane by destination.
                lane = dest & 2 if width == 2 else 0
                data = self.dma_transfer_latch[lane:lane + width]
            elif eeprom_source:
                bit = (self.fill_word >> (self.eeprom_bits % 32)) & 1
                self.eeprom_bits += 1
                data = bit.to_bytes(width, 'little')
                self.trace.append(('eeprom-read', width))
                self.dma_transfer_latch = data * (4 // width)
            else:
                data = bytes(self.uc.mem_read(source, width))
                self.trace.append(('dma-read', self.normalize_word(source), width))
                self.dma_transfer_latch = data * (4 // width)
            if eeprom_dest:
                self.trace.append(('eeprom-write', data[0] & 1))
                source += source_step
                dest += dest_step
                continue
            if display_dest:
                for offset in range(0, width, 2):
                    register = dest + offset
                    halfword = int.from_bytes(data[offset:offset + 2], 'little')
                    self.simple_mmio[register] = halfword & SIMPLE_MMIO_MASKS[register]
            else:
                self.uc.mem_write(dest, data)
            self.trace.append(('dma-write', self.normalize_word(dest), width,
                               int.from_bytes(data, 'little')))
            source += source_step
            dest += dest_step
        # The instruction after an immediate DMA can read the last DMA value.
        self.next_dma_latch = self.dma_transfer_latch[:width] * (4 // width)
        self.dma3[DMA3_CONTROL] = control & ~0x8000

    def dma3_open_bus(self, addr, size):
        pc, cpsr = self.uc.reg_read_batch((arm.UC_ARM_REG_PC, arm.UC_ARM_REG_CPSR))
        if not self.base <= pc < self.end:
            return None
        if self.dma_latch is not None:
            bus = self.dma_latch
        else:
            width = 2 if cpsr & 0x20 else 4
            offset = pc + 2 * width - self.base
            if offset + width > len(self.rom):
                return None
            # ROM's 16-bit bus repeats the prefetched halfword in Thumb state.
            bus = self.rom[offset:offset + width] * (4 // width)
        lane = addr & 3
        return int.from_bytes(bus[lane:lane + size], 'little')

    def dma3_access(self, access, addr, size, value):
        if access == uc.UC_MEM_READ:
            if addr + size <= DMA3_COUNT:
                result = self.dma3_open_bus(addr, size)
            elif size in (1, 2, 4):
                offset = addr - DMA3_COUNT
                control = self.dma3.get(DMA3_CONTROL, 0) << 16
                result = (control >> (8 * offset)) & ((1 << (8 * size)) - 1)
            else:
                result = None
            if result is None:
                self.abort('unsupported DMA3 register read')
                return
            self.uc.mem_write(addr, result.to_bytes(size, 'little'))
            self.trace.append(('mmio-read', addr, size, result))
            return
        word = value & ((1 << (size * 8)) - 1)
        if size == 4 and addr in (DMA3_SOURCE, DMA3_DESTINATION):
            self.trace.append(('mmio-write', addr, size, self.normalize_word(word)))
            self.dma3[addr] = word
            return
        self.trace.append(('mmio-write', addr, size, word))
        if addr == DMA3_COUNT and size in (2, 4):
            self.dma3[DMA3_COUNT] = word & 0xFFFF
            if size == 2:
                return
            word >>= 16
        elif (addr, size) != (DMA3_CONTROL, 2):
            self.abort('unsupported DMA3 register write')
            return
        self.dma3[DMA3_CONTROL] = word & 0xFFE0
        if word & 0x8000:
            self.dma3_transfer()

    def write_simple_mmio(self, address, value):
        if address == DISPSTAT:
            # Raster position is fixed for the duration of an isolated replay.
            status = self.simple_mmio[address] & DISPLAY_STATUS_FLAGS
        else:
            status = 0
        self.simple_mmio[address] = status | (value & SIMPLE_MMIO_MASKS[address])

    def mem_hook(self, emu, access, addr, size, value, user_data):
        if MOCK_TABLE <= addr < MOCK_TABLE + MOCK_SIZE:
            self.abort_access('access to verifier mock table', addr)
            return
        if self.tracer is not None and access == uc.UC_MEM_WRITE:
            self.tracer.written(addr, size)
        if addr % size:
            if not self.lazy:
                self.abort_access('unaligned memory access', addr)
                return
            # ARM7 rotates or realigns unaligned accesses and Unicorn does
            # not. The same instruction class on the same memory gives the
            # same hardware result, so both sides must use the same one.
            self.trace.append(('unaligned', self.access_class()))
        if (access == uc.UC_MEM_READ and not self.links and self.compare_loads
                and self.base <= addr < addr + size <= self.end):
            for branch, operand, _ in self.compare_loads.get(self.previous, ()):
                if isinstance(operand, PairedLoad):
                    start = addr - self.base
                    self.compare_rom_reads[branch, operand.operand] = (
                        addr, self.rom[start:start + size], operand,
                    )
        if access == uc.UC_MEM_WRITE and self.overlaps_executable(addr, size):
            self.abort('write to executable startup copy')
            return
        if (access == uc.UC_MEM_READ and size == 4 and not self.compiled and not self.links
                and self.literal_reads.get(self.previous) == addr
                and self.overlaps_executable(addr, size)):
            return
        if STACK <= addr < STACK_LIMIT:
            if self.links or access != uc.UC_MEM_READ or addr + size > self.stack_args_end:
                self.abort('access outside incoming stack arguments')
            return
        if STACK_BOTTOM <= addr < STACK:
            sp = emu.reg_read(arm.UC_ARM_REG_SP)
            if access == uc.UC_MEM_READ and addr < sp:
                self.abort('read below the live stack')
                return
            if self.links:
                _, caller_sp, widths = self.links[-1]
                if widths and addr < caller_sp + 4 * len(widths) and addr + size > caller_sp:
                    slot, offset = divmod(addr - caller_sp, 4)
                    if access != uc.UC_MEM_READ or slot < 0 or offset + size > widths[slot]:
                        self.abort('callee accessed outside declared stack argument bytes')
                    return
            addresses = set(range(addr, addr + size))
            offset = self.frame_offset(addr)
            if (offset is not None or self.frame_offset(addr + size - 1) is not None) and sp <= self.frame_base:
                if offset is None or offset + size > self.frame_size:
                    self.abort('access crosses local frame boundary')
                elif access == uc.UC_MEM_WRITE:
                    self.stack_written.update(addresses)
                    word = value & ((1 << (size * 8)) - 1)
                    self.trace.append(('frame-write', offset, size,
                                       self.normalize_word(word) if size == 4 else word))
                elif addresses - self.stack_written and self.frame_fill is None:
                    self.abort(UNWRITTEN_FRAME)
                else:
                    self.trace.append(('frame-read', offset, size))
            elif self.links and addr + size > self.links[-1][1]:
                self.abort('callee accessed caller stack')
            elif access == uc.UC_MEM_WRITE:
                self.stack_written.update(addresses)
            elif addresses - self.stack_written:
                self.abort('read of unwritten stack')
            return
        region = addr & 0xFF000000
        if region == MMIO:
            if DMA3_SOURCE <= addr < addr + size <= DMA3_CONTROL + 2:
                self.dma3_access(access, addr, size, value)
            elif (addr, size) in IRQ_ACCESSES:
                self.irq_access(access, addr, size, value)
            elif ((size == 2 and addr in SIMPLE_MMIO_MASKS)
                  or (size == 4 and addr in SIMPLE_MMIO_MASKS and (addr + 2) in SIMPLE_MMIO_MASKS)
                  or (size == 1 and (addr & ~1) in SIMPLE_MMIO_MASKS)):
                if size == 2:
                    if access == uc.UC_MEM_READ:
                        word = self.simple_mmio[addr]
                        self.uc.mem_write(addr, word.to_bytes(2, 'little'))
                        self.trace.append(('mmio-read', addr, 2, word))
                    else:
                        word = value & 0xFFFF
                        if addr in DMA_LOW_CONTROLS and (word & 0x8000) and not self.lazy:
                            self.abort('access to unmodeled MMIO')
                            return
                        if addr not in READ_ONLY_MMIO:
                            self.write_simple_mmio(addr, word)
                        self.trace.append(('mmio-write', addr, 2, word))
                elif size == 4:
                    if access == uc.UC_MEM_READ:
                        word = self.simple_mmio[addr] | (self.simple_mmio[addr + 2] << 16)
                        self.uc.mem_write(addr, word.to_bytes(4, 'little'))
                        self.trace.append(('mmio-read', addr, 4, word))
                    else:
                        lo, hi = value & 0xFFFF, (value >> 16) & 0xFFFF
                        if ((addr in DMA_LOW_CONTROLS and (lo & 0x8000))
                                or ((addr + 2) in DMA_LOW_CONTROLS and (hi & 0x8000))) and not self.lazy:
                            self.abort('access to unmodeled MMIO')
                            return
                        if addr not in READ_ONLY_MMIO:
                            self.write_simple_mmio(addr, lo)
                        if (addr + 2) not in READ_ONLY_MMIO:
                            self.write_simple_mmio(addr + 2, hi)
                        self.trace.append(('mmio-write', addr, 4, value & MASK))
                else:
                    aligned = addr & ~1
                    shift = (addr & 1) * 8
                    if access == uc.UC_MEM_READ:
                        byte = (self.simple_mmio[aligned] >> shift) & 0xFF
                        self.uc.mem_write(addr, bytes((byte,)))
                        self.trace.append(('mmio-read', addr, 1, byte))
                    else:
                        byte = value & 0xFF
                        if (aligned in DMA_LOW_CONTROLS and shift == 8 and (byte & 0x80)
                                and not self.lazy):
                            self.abort('access to unmodeled MMIO')
                            return
                        if aligned not in READ_ONLY_MMIO:
                            cur = self.simple_mmio[aligned] & ~(0xFF << shift)
                            self.write_simple_mmio(aligned, cur | (byte << shift))
                        self.trace.append(('mmio-write', addr, 1, byte))
                if access == uc.UC_MEM_READ and addr <= VCOUNT < addr + size:
                    # The display moves on: each read of VCOUNT sees the next
                    # scanline, so loops that wait for one end. The first
                    # read sees the case's value.
                    self.simple_mmio[VCOUNT] = (self.simple_mmio[VCOUNT] + 1) % SCANLINES
            elif self.lazy:
                self.plain_mmio_access(access, addr, size, value)
            else:
                self.abort('access to unmodeled MMIO')
            return
        if region in DISPLAY_RAM:
            if addr + size > region + DISPLAY_RAM[region]:
                self.abort_access('access outside canonical display RAM', addr)
                return
            if access == uc.UC_MEM_WRITE and size == 1:
                self.abort_access('byte write to display RAM', addr)
                return
        if ((region in RAM_REGIONS and addr + size <= region + RAM_REGIONS[region])
                or (self.lazy and any(start <= addr and addr + size <= end
                                      for start, end in LAZY_RANGES))):
            if access == uc.UC_MEM_WRITE and size == 4 and self.frame_offset(value & MASK) is not None:
                self.abort('local frame pointer escaped to external memory')
                return
            if access == uc.UC_MEM_READ and not self.links and self.previous in self.compare_loads:
                comparisons = self.compare_loads[self.previous]
                data = None
                if any(isinstance(values, (PairedLoad, MaskedLoad)) for _, values, _ in comparisons):
                    data = bytes(emu.mem_read(addr, size))
                self.compare_reads[len(self.trace)] = comparisons, data
            self.trace.append(('write', addr, size, self.normalize_word(value & MASK) if size == 4
                               else value & ((1 << (size * 8)) - 1))
                              if access == uc.UC_MEM_WRITE else ('read', addr, size))
        elif access == uc.UC_MEM_WRITE:
            self.abort_access('write outside modeled RAM', addr)

    def access_class(self):
        pc, cpsr = self.uc.reg_read_batch((arm.UC_ARM_REG_PC, arm.UC_ARM_REG_CPSR))
        if cpsr & 0x20:
            word = int.from_bytes(self.uc.mem_read(pc, 2), 'little')
            if word >> 12 == 5:
                return ('str', 'strh', 'strb', 'ldrsb', 'ldr', 'ldrh', 'ldrb', 'ldrsh')[(word >> 9) & 7]
            if word >> 13 == 3:
                return ('str', 'ldr', 'strb', 'ldrb')[(word >> 11) & 3]
            if word >> 12 == 8:
                return 'ldrh' if word & 0x800 else 'strh'
            if word >> 12 == 9:
                return 'ldr' if word & 0x800 else 'str'
            return 'thumb-%04X' % (word & 0xFE00)
        word = int.from_bytes(self.uc.mem_read(pc, 4), 'little')
        return 'arm-%08X' % (word & 0x0E500FF0 if (word >> 25) & 7 == 0 else word & 0x0C500000)

    def plain_mmio_access(self, access, addr, size, value):
        """A tolerant replay treats other I/O registers as plain storage."""
        if access == uc.UC_MEM_READ:
            data = bytes(self.plain_mmio.get(addr + i, 0) for i in range(size))
            self.uc.mem_write(addr, data)
            self.trace.append(('mmio-read', addr, size, int.from_bytes(data, 'little')))
        else:
            word = value & ((1 << (size * 8)) - 1)
            for i in range(size):
                self.plain_mmio[addr + i] = (word >> (8 * i)) & 0xFF
            self.trace.append(('mmio-write', addr, size, word))

    def irq_access(self, access, addr, size, value):
        if access == uc.UC_MEM_READ:
            if addr == IRQ_PENDING:
                word = self.irq_pending
            else:
                word = self.irq_enable | ((self.irq_pending << 16) if size == 4 else 0)
            self.uc.mem_write(addr, word.to_bytes(size, 'little'))
            self.trace.append(('mmio-read', addr, size, word))
        else:
            word = value & ((1 << (size * 8)) - 1)
            if addr == IRQ_ENABLE:
                self.irq_enable = word & IRQ_MASK
            if addr == IRQ_PENDING or size == 4:
                self.irq_pending &= ~(word >> (16 if size == 4 else 0))
            self.trace.append(('mmio-write', addr, size, word))

    def run(self, entry, args, fill, memory, compiled, lifted, instructions, stubs, steps,
            *, stack_word=0, lazy=False):
        stack_args = lifted.get('stack_args', 0)
        for page in getattr(self, 'lazy_pages', ()):
            self.uc.mem_unmap(page, LAZY_PAGE)
        self.lazy_pages, self.lazy = set(), lazy
        if len(args) != len(ARG_REGS) + stack_args or STACK + 4 * stack_args > STACK_LIMIT:
            raise ValueError('argument vector does not match the lifted ABI')
        emu = self.uc
        emu.context_restore(self.context)
        if fill not in self.ram and isinstance(fill, tuple) and len(fill) == 2:
            kind, value = fill
            word = (value * 0x01010101 if kind == 'byte' else value) & MASK
            pattern = word.to_bytes(4, 'little')
            self.ram[fill] = [(region, pattern * (size // 4)) for region, size in RAM_REGIONS.items()]
        for address, data in self.ram[fill]:
            emu.mem_write(address, data)
        self.fill_word = int.from_bytes(self.ram[fill][0][1][:4], 'little')
        for address, data in self.startup.items():
            if fill == 'startup' or address in self.executable:
                emu.mem_write(address, data)
        emu.mem_write(STACK_BOTTOM, struct.pack('<I', stack_word) * ((STACK - STACK_BOTTOM) // 4))
        self.stack_args_end = STACK + 4 * stack_args
        if stack_args:
            emu.mem_write(STACK, struct.pack('<%dI' % stack_args, *args[len(ARG_REGS):]))
        self.irq_enable = self.irq_pending = 0
        self.plain_mmio = {}
        self.simple_mmio = {addr: (KEY_MASK if addr == KEY_INPUT else 0) for addr in SIMPLE_MMIO_MASKS}
        # Replacing callees is chosen per case, by memory in the mock table.
        self.mocking = any(in_mock_table(address, len(data)) for address, data in memory)
        if self.mocking:
            emu.mem_write(MOCK_TABLE, bytes(MOCK_SIZE))
        self.mocked = 0
        self.replaced = 0
        self.eeprom_bits = 0
        self.mock_targets = set()
        self.awaited = []
        for address, data in memory:
            if not fixture_in_memory(address, len(data)):
                raise ValueError(FIXTURE_MEMORY_ERROR)
            if self.overlaps_executable(address, len(data)):
                raise ValueError('fixture overwrites executable startup copy')
            if (address, len(data)) in IRQ_ACCESSES:
                word = int.from_bytes(data, 'little')
                if address == IRQ_ENABLE:
                    self.irq_enable = word & IRQ_MASK
                if address == IRQ_PENDING or len(data) == 4:
                    self.irq_pending = (word >> (16 if len(data) == 4 else 0)) & IRQ_MASK
            elif address in SIMPLE_MMIO_MASKS:
                mask = SIMPLE_MMIO_MASKS[address]
                if address == DISPSTAT:
                    mask |= DISPLAY_STATUS_FLAGS
                self.simple_mmio[address] = int.from_bytes(data, 'little') & mask
            else:
                emu.mem_write(address, data)
        self.compiled = compiled
        self.instructions = instructions
        self.predicates = lifted.get('predicates', {})
        self.literal_reads = lifted.get('literal_reads', {})
        self.call_sites = lifted['call_sites']
        self.indirect_sites = lifted.get('indirect_sites', {})
        self.callback_arities = lifted.get('callback_arities', {})
        self.tail_sites = lifted.get('tail_sites', {})
        self.spin_sites = lifted.get('spin_sites', {})
        self.call_args = lifted['call_args']
        self.replaceable = lifted.get('call_effects', {})
        self.approximate = set(lifted.get('approximate_callees', ()))
        self.call_effects = self.replaceable if self.mocking else {}
        # Calls through a register can be replaced too, where no ARM tail
        # call shares the compiled side's register thunks.
        self.indirect_replaceable = (bool(lifted.get('indirect_sites'))
                                     and not lifted.get('tail_sites'))
        self.call_stack_widths = lifted.get('call_stack_widths', {})
        self.stubs = stubs
        depth, self.frame_size = lifted['local_frame'] or (0, 0)
        self.frame_base = STACK - depth if self.frame_size and not compiled else None
        if self.frame_base is not None and self.frame_fill is not None:
            emu.mem_write(self.frame_base, bytes((self.frame_fill,)) * self.frame_size)
        self.trace, self.links = [], []
        self.return_marks, self.calls = {}, 0
        if not compiled:
            # The return addresses of the original's calls, in order, for the
            # compiled run of the same case.
            self.original_returns = []
        self.compare_loads = lifted.get('compare_loads', {}) if not compiled else {}
        self.compare_reads = {}
        self.compare_rom_reads = {}
        self.compared_registers = {}
        self.compare_values = {}
        for specs in self.compare_loads.values():
            for branch, spec, _ in specs:
                if isinstance(spec, ObservedLoad):
                    self.compared_registers.setdefault(spec.comparison, []).append(
                        (branch, spec.peer_register))
        self.dma3, self.dma_budget = {}, 0x10000
        self.dma_latch = self.next_dma_latch = self.dma_transfer_latch = None
        self.bios_transfer_budget = BIOS_TRANSFER_BUDGET
        self.stack_written, self.edges = set(), set()
        self.previous = self.reason = None
        self.input_fault_address = self.input_fault_pc = None
        self.returned = self.spun = False
        self.realigned = None
        saved = [0xC6E80000 + i * 0x10101 for i in range(len(SAVED_REGS))]
        emu.reg_write(arm.UC_ARM_REG_CPSR, 0x1F)
        for reg, val in zip(ARG_REGS + SAVED_REGS, [*args[:len(ARG_REGS)], *saved]):
            emu.reg_write(reg, val)
        emu.reg_write(arm.UC_ARM_REG_R12, 0xDADACAFE)
        emu.reg_write(arm.UC_ARM_REG_SP, STACK)
        emu.reg_write(arm.UC_ARM_REG_LR, STOP | 1)
        try:
            emu.emu_start(entry | int(compiled or lifted.get('thumb', True)), 0, count=steps)
        except uc.UcError as error:
            return None, self.reason or str(error), self.edges
        if self.spun:
            return (None, self.trace), None, self.edges
        if self.reason or not self.returned:
            return None, self.reason or BUDGET_EXHAUSTED, self.edges
        checked_saved = SAVED_REGS[:-1] if lifted.get('clobbers_r11') else SAVED_REGS
        if self.require_abi and (emu.reg_read(arm.UC_ARM_REG_SP) != STACK or [
                emu.reg_read(r) for r in checked_saved] != saved[:len(checked_saved)]):
            return None, 'callee did not preserve stack or saved registers', self.edges
        if self.frame_size and self.frame_base is None:
            return None, 'missing compiled local frame registration', self.edges
        value = emu.reg_read(ARG_REGS[0])
        if lifted['returns_value'] and self.frame_offset(value) is not None:
            return None, 'returned a local frame pointer', self.edges
        if lifted.get('returns_r1'):
            value |= emu.reg_read(ARG_REGS[1]) << 32
        else:
            value = self.normalize_word(value)
        return (value, self.trace), None, self.edges

    def verify(self, entry, lifted, candidate, cases, steps, *, search=None):
        self.mocked_callees = set()
        mocked_edges, plain = [], set()
        self.install(candidate)
        entry = lifted.get('original_entry', entry)
        instructions = set(lifted['instructions']) | set(lifted.get('entry_prefix', ()))
        stubs = {addr: int(lifted['callees'][name], 0)
                 for name, addr in stub_addresses(lifted['callees']).items()}
        branches = lifted.get('branch_outcomes', lifted['branches'])
        wanted = {(pc, target) for pc, successors in branches.items() for target in successors}
        outcomes = lifted.get('predicate_outcomes', {pc: (False, True)
                                                     for pc in lifted.get('predicates', {})})
        wanted.update((pc, executed) for pc, possible in outcomes.items() for executed in possible)
        impossible = {(pc, executed) for pc, possible in outcomes.items()
                      for executed in (False, True) if executed not in possible}
        impossible.update((pc, target) for pc, successors in lifted['branches'].items()
                          for target in successors if target not in branches[pc])
        covered, valid = set(), set()
        seeds, seeded_plain, seeded = [], set(), set()
        result = {'tested': 0, 'skipped': 0, 'edges_hit': 0, 'edges_total': len(wanted)}
        if impossible:
            result['infeasible_edges'] = [
                ['0x%08X' % pc, to if isinstance(to, bool) else '0x%08X' % to]
                for pc, to in sorted(impossible)
            ]
        concolic = None
        if search is not None:
            def replay(case, lazy):
                args, fill, memory = case
                self.run(entry, args, fill, memory, False, lifted, instructions, stubs, steps,
                         lazy=lazy)
            mock = ((MOCK_TABLE, struct.pack('<I', MOCK_PASS) * MOCK_WORDS)
                    if lifted.get('call_effects') or lifted.get('indirect_sites')
                    and not lifted.get('tail_sites') else None)
            concolic = ConcolicSearch(self, replay, lifted['instructions'],
                                      fixture_with_mocks if mock else fixture_in_ram,
                                      callbacks=self.safe_callbacks(), mock=mock,
                                      mock_auto=struct.pack('<I', MOCK_AUTO),
                                      pointers=POINTER_BLOCKS,
                                      successors=lifted.get('successors'))
        timeouts = tolerated = long_runs = 0
        errors, tolerant_errors = Counter(), Counter()
        baseline = iter(cases)
        while True:
            case = next(baseline, None)
            if case is None and search is not None and (len(valid) < MIN_VALID or covered != wanted):
                case = search.next_case(wanted - covered, bool(valid))
            if case is None and concolic is not None and covered != wanted:
                case = concolic.next_case(wanted - covered)
            if case is None:
                break
            args, fill, memory = case
            self.odd_halfword_load = False
            original, error, edges = self.run(entry, args, fill, memory, False, lifted,
                                              instructions, stubs, steps)
            if edges & impossible:
                pc, executed = min(edges & impossible)
                result.update(status='mismatch', reason='unexpected control-flow outcome',
                              location='0x%08X' % pc,
                              outcome=executed if isinstance(executed, bool) else '0x%08X' % executed,
                              input=['0x%08X' % n for n in args], fill=fill,
                              memory={'0x%08X' % a: data.hex() for a, data in memory})
                if error:
                    result['original_execution_error'] = error
                break
            frame_fill = None
            if error == UNWRITTEN_FRAME:
                # A read of a local the run never wrote: the case counts if
                # the original's result and effects do not depend on it.
                runs = []
                for byte in FRAME_FILLS:
                    self.frame_fill = byte
                    runs.append(self.run(entry, args, fill, memory, False, lifted,
                                         instructions, stubs, steps))
                self.frame_fill = None
                (first, first_error, first_edges), second = runs
                usable = (not first_error and not second[1]
                          and not (first_edges | second[2]) & impossible)
                if usable and (first, first_edges) != (second[0], second[2]):
                    # The original depends on what the frame held. The C keeps
                    # locals in a frame laid out the same way, so it must
                    # depend on it identically: check the second fill here,
                    # and the first one below.
                    self.frame_fill = FRAME_FILLS[1]
                    compiled, compiled_error, _ = self.run(
                        CODE, args, fill, memory, True, lifted, instructions, stubs, steps * 4)
                    self.frame_fill = None
                    usable = not compiled_error and compiled == second[0]
                if usable:
                    original, error, edges = first, None, first_edges
                    frame_fill = FRAME_FILLS[0]
                elif not first_error:
                    error = 'result depends on unwritten local frame'
            if search is not None and (len(valid) < MIN_VALID or covered != wanted):
                search.observe(self, case, edges & wanted, error)
            lazy = False
            if error in TOLERATED_FAULTS:
                retried, retry_error, retry_edges = self.run(
                    entry, args, fill, memory, False, lifted, instructions, stubs, steps, lazy=True)
                if not retry_error and not retry_edges & impossible:
                    original, error, edges, lazy = retried, None, retry_edges, True
                    tolerated += 1
                elif retry_error:
                    tolerant_errors[retry_error] += 1
                    if retry_error == BUDGET_EXHAUSTED:
                        error, edges, lazy = retry_error, retry_edges, True
            run_steps = steps
            if (error == BUDGET_EXHAUSTED and long_runs < LONG_RUN_CASES
                    and (edges & wanted - covered or len(valid) < MIN_VALID)):
                # A longer budget for a run that reaches uncovered outcomes, or
                # while too few cases have passed to verify.
                long_runs += 1
                run_steps = steps * LONG_RUN_FACTOR
                retried, retry_error, retry_edges = self.run(
                    entry, args, fill, memory, False, lifted, instructions, stubs, run_steps,
                    lazy=lazy)
                if not retry_error and not retry_edges & impossible:
                    original, error, edges = retried, None, retry_edges
                    tolerated += lazy
            if concolic is not None:
                concolic.observe(case, edges, lazy, error)
            if error:
                errors[error] += 1
                continue
            # BIOS transfers run in a hook. Charge the compiled loop for its
            # actual transfer size when retrying with a larger instruction budget.
            bios_units = BIOS_TRANSFER_BUDGET - self.bios_transfer_budget
            self.frame_fill = frame_fill
            actual, error, _ = self.run(CODE, args, fill, memory, True, lifted,
                                        instructions, stubs, run_steps, lazy=lazy)
            if error == BUDGET_EXHAUSTED:
                retry_steps = run_steps * 4 + bios_units * 64
                actual, error, _ = self.run(CODE, args, fill, memory, True, lifted,
                                            instructions, stubs, retry_steps, lazy=lazy)
            self.frame_fill = None
            if error == BUDGET_EXHAUSTED:
                timeouts += 1
                continue
            values_differ = (not error and lifted['returns_value'] and original[0] is not None
                             and actual[0] is not None and original[0] != actual[0])
            if lazy and (error in TOLERANT_MODEL_ERRORS
                         or not error and outside_tolerant_model(original[1], actual[1])):
                errors['tolerant replay outside model'] += 1
                if concolic is not None:
                    concolic.rejected(case, lazy)
                continue
            if not error and unaligned_classes_differ(original[1], actual[1]):
                errors['unaligned access classes differ'] += 1
                continue
            differs = error or values_differ or original[1] != actual[1]
            if self.odd_halfword_load and differs:
                errors['odd halfword load'] += 1
                continue
            # A failed run returns no result, but its trace up to the fault remains.
            observed = actual[1] if actual is not None else self.trace
            if differs and called_before_difference(original[1], observed,
                                                    lifted.get('saved_input_callees', {})):
                errors['callee reads caller-saved registers'] += 1
                continue
            if error or values_differ or original[1] != actual[1]:
                result.update(status='mismatch', input=['0x%08X' % n for n in args],
                              fill=fill, tolerant_memory=lazy,
                              memory={'0x%08X' % a: data.hex() for a, data in memory},
                              reason=error or ('return value differs' if values_differ
                                               else 'memory or calls differ'))
                if values_differ:
                    result.update(original_return=format_word(original[0]),
                                  compiled_return=format_word(actual[0]))
                elif not error:
                    for expected, observed in itertools.zip_longest(original[1], actual[1]):
                        if expected != observed:
                            result.update(original_event=expected, compiled_event=observed)
                            break
                break
            valid.add((args, fill, memory))
            # The cases that first covered each outcome, plainly if any did,
            # and enough to verify, are kept for the next run to replay. A
            # case that covers a new outcome is kept even past SEED_CASES, so
            # replayed cases cannot crowd out the ones the search found.
            reached = edges & wanted
            if (reached - seeded or not self.mock_targets and reached - seeded_plain
                    or len(seeds) < min(MIN_VALID, SEED_CASES)):
                seeds.append((args, fill, memory))
                seeded.update(reached)
                if not self.mock_targets:
                    seeded_plain.update(reached)
            if self.mock_targets:
                mocked_edges.append((edges & wanted, frozenset(self.mock_targets)))
            else:
                plain.update(edges & wanted)
            covered.update(edges & wanted)
            if search is not None:
                search.record_success(edges)
            result.update(tested=len(valid), edges_hit=len(covered))
        prover = lifted.get('prove_dead')
        if 'status' not in result and prover is not None and wanted - covered:
            # Outcomes no test reached may still be proved unreachable. The
            # proofs of one function share a time budget, which a function
            # with hundreds of unreached outcomes would otherwise multiply.
            # Each outcome is proved on the paths that avoid all the
            # outcomes still in the set (see dead_edges.prove_dead); one that
            # fails leaves the set, and the rest are proved again without it.
            deadline = time.monotonic() + PROOF_SECONDS
            dead = {edge for edge in wanted - covered if not isinstance(edge[1], bool)}
            settled = False
            while dead and not settled:
                settled = True
                excluded = frozenset(dead)
                for edge in sorted(excluded, key=str):
                    if time.monotonic() > deadline:
                        result['proof_budget_exhausted'] = True
                        dead = set()
                        break
                    if not prover(edge, excluded=excluded):
                        dead.discard(edge)
                        settled = False
            if dead:
                wanted -= dead
                result['edges_total'] = len(wanted)
                result['proved_infeasible_edges'] = [['0x%08X' % pc, '0x%08X' % to]
                                                     for pc, to in sorted(dead)]
        if 'status' not in result:
            if timeouts:
                result['status'] = 'inconclusive'
            elif len(valid) >= MIN_VALID and covered == wanted:
                result['status'] = 'verified'
            else:
                result['status'] = 'partial' if valid else 'unexercised'
        if seeds:
            result['seed_cases'] = [
                {'args': ['0x%08X' % value for value in args], 'fill': fill,
                 'memory': {'0x%08X' % address: data.hex() for address, data in memory}}
                for args, fill, memory in seeds]
        if timeouts:
            result['candidate_timeouts'] = timeouts
        if tolerated:
            result['tolerant_memory_cases'] = tolerated
        if long_runs:
            result['long_run_cases'] = long_runs
        if tolerant_errors:
            result['tolerant_memory_errors'] = dict(tolerant_errors)
        if errors:
            result.update(skipped=sum(errors.values()), original_error=errors.most_common(1)[0][0],
                          original_errors=dict(errors))
        if search is not None and search.generated:
            result['guided_cases'] = search.generated
        if search is not None and search.compare_generated:
            result['compare_guided_cases'] = search.compare_generated
        if search is not None and search.alternate_compare_generated:
            result['alternate_comparison_cases'] = search.alternate_compare_generated
        if search is not None and search.bit_test_generated:
            result['bit_test_cases'] = search.bit_test_generated
        if search is not None and search.dispatch_generated:
            result['dispatch_guided_cases'] = search.dispatch_generated
        if search is not None and search.argument_generated:
            result['argument_guided_cases'] = search.argument_generated
        if search is not None and search.mixed_generated:
            result['mixed_comparison_cases'] = search.mixed_generated
        if search is not None and search.fault_generated:
            result['fault_guided_cases'] = search.fault_generated
        if search is not None and search.fault_site_generated:
            result['fault_site_cases'] = search.fault_site_generated
        if concolic is not None and concolic.failed:
            result['concolic_error'] = concolic.failed
        if concolic is not None and concolic.generated:
            result['concolic_cases'] = concolic.generated
        if concolic is not None and concolic.repaired:
            result['call_repair_cases'] = concolic.repaired
        # Coverage that needed replaced callees holds only if they are
        # equivalent themselves. Cases without replaced callees need nothing.
        # Each needed case is kept with its callees, so that coverage can
        # later count only the cases whose callees turn out to be verified.
        cover = {}
        for case_edges, targets in mocked_edges:
            if case_edges - plain:
                self.mocked_callees.update(targets)
                cover.setdefault(targets, set()).update(case_edges - plain)
        if self.mocked_callees:
            result['mocked_callees'] = sorted('0x%08X' % target for target in self.mocked_callees)
            result['mocked_cover'] = sorted(
                [sorted('0x%08X>0x%08X' % edge for edge in edges),
                 sorted('0x%08X' % target for target in targets)]
                for targets, edges in cover.items())
        if concolic is not None and wanted - covered:
            result['concolic_missing'] = concolic.diagnose(wanted - covered)
        if search is not None and search.retry_generated:
            result['ram_seed_retry_cases'] = search.retry_generated
        if wanted - covered:
            result['missing_edges'] = [['0x%08X' % pc, to if isinstance(to, bool) else '0x%08X' % to]
                                       for pc, to in sorted(wanted - covered)]
        return result
