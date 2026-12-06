"""Differential execution of ARM and Thumb routines using Unicorn."""
import itertools
from math import isqrt
import random
import struct

try:
    import unicorn as uc
    from unicorn import arm_const as arm
except ImportError:
    uc = None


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
    MMIO + 0x04: 0xFF38,   # DISPSTAT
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
READ_ONLY_MMIO = {KEY_INPUT, MMIO + 0x06}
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
FIXTURE_MEMORY_ERROR = 'fixture memory must be in modeled GBA RAM or MMIO'
MASK = 0xFFFFFFFF
BUDGET_EXHAUSTED = 'instruction budget exhausted'
BIOS_TRANSFER_BUDGET = 0x10000
FILL_WORDS = {0: 0, 1: 0x01010101, 255: MASK, 'pointers': EWRAM + 0x8000,
              'pointers-nz': EWRAM + 0x8104,
              'halfword-1': 0x00010001, 'word-1': 1, 'word-2': 2, 'startup': 0}

if uc is not None:
    ARG_REGS = (arm.UC_ARM_REG_R0, arm.UC_ARM_REG_R1, arm.UC_ARM_REG_R2, arm.UC_ARM_REG_R3)
    SAVED_REGS = (arm.UC_ARM_REG_R4, arm.UC_ARM_REG_R5, arm.UC_ARM_REG_R6,
                  arm.UC_ARM_REG_R7, arm.UC_ARM_REG_R8, arm.UC_ARM_REG_R9,
                  arm.UC_ARM_REG_R10, arm.UC_ARM_REG_R11)
    GENERAL_REGS = ARG_REGS + SAVED_REGS + (arm.UC_ARM_REG_R12,)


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


def fixture_in_ram(address, size):
    region = address & 0xFF000000
    return (region in RAM_REGIONS and
            region <= address < address + size <= region + RAM_REGIONS[region])


def fixture_in_memory(address, size):
    return (fixture_in_ram(address, size) or (address, size) in IRQ_ACCESSES or
            (size == 2 and address in SIMPLE_MMIO_MASKS))


def condition_holds(condition, cpsr):
    n, z, c, v = (bool(cpsr & (1 << bit)) for bit in (31, 30, 29, 28))
    return (z, not z, c, not c, n, not n, v, not v, c and not z, not c or z,
            n == v, n != v, not z and n == v, z or n != v)[condition]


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
    def __init__(self, rom, base, startup_copies=(), callback_inputs=None):
        self.callback_inputs = callback_inputs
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

    def abort(self, reason):
        self.reason = reason
        self.uc.emu_stop()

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
            self.abort('unaligned BIOS halfword transfer')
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
            self.abort('BIOS transfer outside modeled memory')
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
            self.record_call(dest)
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

    def stop_spin(self):
        self.spun = True
        self.trace.append(('spin',))
        self.uc.emu_stop()

    def record_indirect_call(self, reg, return_pc=None, arity=4):
        target = self.uc.reg_read(GENERAL_REGS[reg])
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
        self.links.append((return_pc, sp, widths))
        registers = (callback_registers if indirect else
                     (ARG_REGS[int(reg[1:])] for reg in self.call_args[target]))
        args = tuple(self.normalize_word(self.uc.reg_read(reg)) for reg in registers)
        for index, width in enumerate(widths):
            arg = self.read_stack_argument(sp + index * 4, width)
            if arg is None:
                return
            args += (self.normalize_word(arg) if width == 4 else arg,)
        self.trace.append(('indirect-call' if indirect else 'call', target, args))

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

    def normalize_word(self, value):
        offset = self.frame_offset(value)
        return ('frame', offset) if offset is not None else value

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
        frame_source = self.frame_offset(lo)
        if frame_source is not None:
            if (self.uc.reg_read(arm.UC_ARM_REG_SP) > self.frame_base
                    or hi > self.frame_base + self.frame_size
                    or any(addr not in self.stack_written for addr in range(lo, hi))):
                self.abort('DMA3 read outside initialized local frame')
                return
        dest_lo, dest_hi = min(dest, dest_end), max(dest, dest_end) + width
        if ((not rom_source and frame_source is None and not fixture_in_ram(lo, hi - lo))
                or (rom_source and source_mode != 0)
                or not fixture_in_ram(dest_lo, dest_hi - dest_lo)
                or self.overlaps_executable(dest_lo, dest_hi - dest_lo)):
            self.abort('DMA3 transfer outside supported memory')
            return
        if count > self.dma_budget:
            self.abort('DMA3 transfer budget exhausted')
            return
        self.dma_budget -= count
        for _ in range(count):
            data = bytes(self.uc.mem_read(source, width))
            self.trace.append(('dma-read', self.normalize_word(source), width))
            self.uc.mem_write(dest, data)
            self.trace.append(('dma-write', dest, width, int.from_bytes(data, 'little')))
            source += source_step
            dest += dest_step
        self.dma3[DMA3_CONTROL] = control & ~0x8000

    def dma3_access(self, access, addr, size, value):
        if access == uc.UC_MEM_READ:
            if (addr, size) not in ((DMA3_COUNT, 2), (DMA3_COUNT, 4), (DMA3_CONTROL, 2)):
                self.abort('unsupported DMA3 register read')
                return
            result = self.dma3.get(DMA3_CONTROL, 0)
            result = result if addr == DMA3_CONTROL else (result << 16 if size == 4 else 0)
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

    def mem_hook(self, emu, access, addr, size, value, user_data):
        if addr % size:
            self.abort('unaligned memory access')
            return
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
                elif addresses - self.stack_written:
                    self.abort('read of unwritten local frame')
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
                        if addr in DMA_LOW_CONTROLS and (word & 0x8000):
                            self.abort('access to unmodeled MMIO')
                            return
                        if addr not in READ_ONLY_MMIO:
                            self.simple_mmio[addr] = word & SIMPLE_MMIO_MASKS[addr]
                        self.trace.append(('mmio-write', addr, 2, word))
                elif size == 4:
                    if access == uc.UC_MEM_READ:
                        word = self.simple_mmio[addr] | (self.simple_mmio[addr + 2] << 16)
                        self.uc.mem_write(addr, word.to_bytes(4, 'little'))
                        self.trace.append(('mmio-read', addr, 4, word))
                    else:
                        lo, hi = value & 0xFFFF, (value >> 16) & 0xFFFF
                        if ((addr in DMA_LOW_CONTROLS and (lo & 0x8000))
                                or ((addr + 2) in DMA_LOW_CONTROLS and (hi & 0x8000))):
                            self.abort('access to unmodeled MMIO')
                            return
                        if addr not in READ_ONLY_MMIO:
                            self.simple_mmio[addr] = lo & SIMPLE_MMIO_MASKS[addr]
                        if (addr + 2) not in READ_ONLY_MMIO:
                            self.simple_mmio[addr + 2] = hi & SIMPLE_MMIO_MASKS[addr + 2]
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
                        if aligned in DMA_LOW_CONTROLS and shift == 8 and (byte & 0x80):
                            self.abort('access to unmodeled MMIO')
                            return
                        if aligned not in READ_ONLY_MMIO:
                            cur = self.simple_mmio[aligned] & ~(0xFF << shift)
                            self.simple_mmio[aligned] = (cur | (byte << shift)) & SIMPLE_MMIO_MASKS[aligned]
                        self.trace.append(('mmio-write', addr, 1, byte))
            else:
                self.abort('access to unmodeled MMIO')
            return
        if region in DISPLAY_RAM:
            if addr + size > region + DISPLAY_RAM[region]:
                self.abort('access outside canonical display RAM')
                return
            if access == uc.UC_MEM_WRITE and size == 1:
                self.abort('byte write to display RAM')
                return
        if region in RAM_REGIONS and addr + size <= region + RAM_REGIONS[region]:
            if access == uc.UC_MEM_WRITE and size == 4 and self.frame_offset(value & MASK) is not None:
                self.abort('local frame pointer escaped to external memory')
                return
            self.trace.append(('write', addr, size, value & ((1 << (size * 8)) - 1))
                              if access == uc.UC_MEM_WRITE else ('read', addr, size))
        elif access == uc.UC_MEM_WRITE:
            self.abort('write outside modeled RAM')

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

    def run(self, entry, args, fill, memory, compiled, lifted, instructions, stubs, steps):
        stack_args = lifted.get('stack_args', 0)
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
        for address, data in self.startup.items():
            if fill == 'startup' or address in self.executable:
                emu.mem_write(address, data)
        emu.mem_write(STACK_BOTTOM, bytes(STACK - STACK_BOTTOM))
        self.stack_args_end = STACK + 4 * stack_args
        if stack_args:
            emu.mem_write(STACK, struct.pack('<%dI' % stack_args, *args[len(ARG_REGS):]))
        self.irq_enable = self.irq_pending = 0
        self.simple_mmio = {addr: (KEY_MASK if addr == KEY_INPUT else 0) for addr in SIMPLE_MMIO_MASKS}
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
                self.simple_mmio[address] = int.from_bytes(data, 'little') & SIMPLE_MMIO_MASKS[address]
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
        self.call_stack_widths = lifted.get('call_stack_widths', {})
        self.stubs = stubs
        depth, self.frame_size = lifted['local_frame'] or (0, 0)
        self.frame_base = STACK - depth if self.frame_size and not compiled else None
        self.trace, self.links = [], []
        self.dma3, self.dma_budget = {}, 0x10000
        self.bios_transfer_budget = BIOS_TRANSFER_BUDGET
        self.stack_written, self.edges = set(), set()
        self.previous = self.reason = None
        self.returned = self.spun = False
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
        if emu.reg_read(arm.UC_ARM_REG_SP) != STACK or [emu.reg_read(r) for r in checked_saved] != saved[:len(checked_saved)]:
            return None, 'callee did not preserve stack or saved registers', self.edges
        if self.frame_size and self.frame_base is None:
            return None, 'missing compiled local frame registration', self.edges
        value = emu.reg_read(ARG_REGS[0])
        if lifted['returns_value'] and self.frame_offset(value) is not None:
            return None, 'returned a local frame pointer', self.edges
        if lifted.get('returns_r1'):
            value |= emu.reg_read(ARG_REGS[1]) << 32
        return (value, self.trace), None, self.edges

    def verify(self, entry, lifted, candidate, cases, steps):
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
        result = {'tested': 0, 'skipped': 0, 'edges_hit': 0, 'edges_total': len(wanted)}
        timeouts = 0
        for args, fill, memory in cases:
            original, error, edges = self.run(entry, args, fill, memory, False, lifted,
                                              instructions, stubs, steps)
            if error:
                result['skipped'] += 1
                result.setdefault('original_error', error)
                continue
            if edges & impossible:
                pc, executed = min(edges & impossible)
                result.update(status='mismatch', reason='unexpected control-flow outcome',
                              location='0x%08X' % pc,
                              outcome=executed if isinstance(executed, bool) else '0x%08X' % executed,
                              input=['0x%08X' % n for n in args], fill=fill)
                break
            # BIOS transfers run in a hook. Charge the compiled loop for its
            # actual transfer size when retrying with a larger instruction budget.
            bios_units = BIOS_TRANSFER_BUDGET - self.bios_transfer_budget
            actual, error, _ = self.run(CODE, args, fill, memory, True, lifted,
                                        instructions, stubs, steps)
            if error == BUDGET_EXHAUSTED:
                retry_steps = steps * 4 + bios_units * 64
                actual, error, _ = self.run(CODE, args, fill, memory, True, lifted,
                                            instructions, stubs, retry_steps)
                if error == BUDGET_EXHAUSTED:
                    timeouts += 1
                    continue
            values_differ = (not error and lifted['returns_value'] and original[0] is not None
                             and actual[0] is not None and original[0] != actual[0])
            if error or values_differ or original[1] != actual[1]:
                result.update(status='mismatch', input=['0x%08X' % n for n in args],
                              fill=fill,
                              memory={'0x%08X' % a: data.hex() for a, data in memory},
                              reason=error or ('return value differs' if values_differ
                                               else 'memory or calls differ'))
                if values_differ:
                    result.update(original_return='0x%08X' % original[0],
                                  compiled_return='0x%08X' % actual[0])
                elif not error:
                    for expected, observed in itertools.zip_longest(original[1], actual[1]):
                        if expected != observed:
                            result.update(original_event=expected, compiled_event=observed)
                            break
                break
            valid.add((args, fill, memory))
            covered.update(edges & wanted)
            result.update(tested=len(valid), edges_hit=len(covered))
        else:
            if timeouts:
                result['status'] = 'inconclusive'
            elif len(valid) >= 4 and covered == wanted:
                result['status'] = 'verified'
            else:
                result['status'] = 'partial' if valid else 'unexercised'
        if timeouts:
            result['candidate_timeouts'] = timeouts
        if wanted - covered:
            result['missing_edges'] = [['0x%08X' % pc, to if isinstance(to, bool) else '0x%08X' % to]
                                       for pc, to in sorted(wanted - covered)]
        return result
