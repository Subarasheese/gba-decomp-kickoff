"""Emit Thumb C with explicit architectural registers and stack addresses."""

from lift_cfg import CONDITIONS
from lift_thumb import Unsupported
from lift_arm_state import CPU_STATE, UnsupportedArm, decode as decode_arm


HELPERS = """
enum thumb_outcome {
    THUMB_STEP,
    THUMB_TRANSFER,
    THUMB_SUPERVISOR_CALL,
    THUMB_UNALIGNED
};

static inline void set_nz(struct arm_state *state, uint32_t value)
{
    state->cpsr = (state->cpsr & 0x3FFFFFFFu) | (value & 0x80000000u)
                  | (value == 0 ? 0x40000000u : 0);
}

static inline void set_c(struct arm_state *state, unsigned carry)
{
    state->cpsr = (state->cpsr & ~0x20000000u) | (carry << 29);
}

static inline uint32_t arithmetic(struct arm_state *state, uint32_t a,
                                  uint32_t b, unsigned carry, unsigned subtract)
{
    uint64_t wide = (uint64_t)a + (subtract ? ~b : b) + carry;
    uint32_t value = (uint32_t)wide;
    uint32_t same_sign = subtract ? a ^ b : ~(a ^ b);
    set_nz(state, value);
    set_c(state, (unsigned)(wide >> 32));
    state->cpsr = (state->cpsr & ~0x10000000u)
                  | ((same_sign & (a ^ value) & 0x80000000u) >> 3);
    return value;
}

static inline uint32_t shift(struct arm_state *state, uint32_t value,
                             unsigned amount, unsigned kind)
{
    if (amount != 0) {
        if (kind == 0) {
            set_c(state, amount <= 32 ? (value >> (32 - amount)) & 1u : 0);
            value = amount < 32 ? value << amount : 0;
        } else if (kind == 1) {
            set_c(state, amount <= 32 ? (value >> (amount - 1)) & 1u : 0);
            value = amount < 32 ? value >> amount : 0;
        } else if (kind == 2) {
            unsigned used = amount < 32 ? amount : 32;
            uint32_t sign = 0u - (value >> 31);
            set_c(state, (value >> (used - 1)) & 1u);
            value = used == 32 ? sign : (value >> used) | (sign << (32 - used));
        } else {
            amount &= 31u;
            if (amount != 0)
                value = (value >> amount) | (value << (32 - amount));
            set_c(state, value >> 31);
        }
    }
    set_nz(state, value);
    return value;
}

static inline void exchange(struct arm_state *state, uint32_t target)
{
    state->cpsr = (state->cpsr & ~32u) | ((target & 1u) << 5);
    state->r[15] = target & ((target & 1u) ? ~1u : ~3u);
}
"""


def signed(value, bits):
    sign = 1 << (bits - 1)
    return (value ^ sign) - sign


def reg(index, pc):
    return f"0x{pc + 4:08X}u" if index == 15 else f"r[{index}]"


def alu(code, dest, source):
    carry = "((state->cpsr >> 29) & 1u)"
    binaries = {0: "&", 1: "^", 8: "&", 12: "|", 13: "*", 14: "& ~"}
    if code in binaries:
        value = f"{dest} {binaries[code]} {source}"
    elif code in (2, 3, 4, 7):
        return [f"{dest} = shift(state, {dest}, {source} & 255u, {3 if code == 7 else code - 2});"]
    elif code == 15:
        value = f"~{source}"
    else:
        if code in (5, 6):
            return [f"{dest} = arithmetic(state, {dest}, {source}, {carry}, {int(code == 6)});"]
        if code == 9:
            return [f"{dest} = arithmetic(state, 0, {source}, 1, 1);"]
        return [f"arithmetic(state, {dest}, {source}, {int(code == 10)}, {int(code == 10)});"]
    return [f"value = {value};", "set_nz(state, value);"] + (
        [] if code == 8 else [f"{dest} = value;"]
    )


def memory(address, width, register, load, sign=False):
    lines = [f"address = {address};"]
    if width > 1:
        lines.extend([f"if (address & {width - 1}u)", "    return THUMB_UNALIGNED;"])
    if load:
        expr = f"bus->read(bus->context, address, {width})"
        if sign:
            bit = 1 << (width * 8 - 1)
            expr = f"({expr} ^ {bit}u) - {bit}u"
        lines.append(f"{register} = {expr};")
    else:
        mask = {1: " & 255u", 2: " & 65535u", 4: ""}[width]
        lines.append(f"bus->write(bus->context, address, {width}, {register}{mask});")
    return lines


def multiple(word, pc):
    stack = word & 0xF000 == 0xB000
    load = bool(word & 0x0800)
    base = 13 if stack else (word >> 8) & 7
    regs = [i for i in range(8) if word & (1 << i)]
    if stack and word & 0x100:
        regs.append(15 if load else 14)
    if not regs or (not load and base in regs and base != regs[0]):
        raise Unsupported(f"unpredictable Thumb register list at {pc:#010x}")
    size = len(regs) * 4
    start = f"r[{base}]" + (f" - {size}u" if stack and not load else "")
    lines = [f"address = {start};", "if (address & 3u)", "    return THUMB_UNALIGNED;"]
    for index, register in enumerate(regs):
        addr = f"address + {index * 4}u"
        if load:
            value = f"bus->read(bus->context, {addr}, 4)"
            if register == 15:
                value += " & ~1u"
            lines.append(f"r[{register}] = {value};")
        else:
            lines.append(f"bus->write(bus->context, {addr}, 4, r[{register}]);")
    if not load or base not in regs:
        change = "-" if stack and not load else "+"
        lines.append(f"r[{base}] {change}= {size}u;")
    return lines


def lower(pc, insn):
    word = int.from_bytes(insn.bytes[:2], "little")
    src, dst = f"r[{(word >> 3) & 7}]", f"r[{word & 7}]"
    top = word >> 12
    if insn.size == 4 and insn.mnemonic == "bl" and word & 0xF800 == 0xF000:
        return [f"r[14] = 0x{(pc + 4) | 1:08X}u;",
                f"r[15] = 0x{insn.operands[0].imm:08X}u;"]
    if word & 0xF800 == 0x1800:
        rhs = (f"{(word >> 6) & 7}u" if word & 0x0400 else f"r[{(word >> 6) & 7}]")
        sub = int(bool(word & 0x0200))
        return [f"{dst} = arithmetic(state, {src}, {rhs}, {sub}, {sub});"]
    if word < 0x1800:
        kind = word >> 11
        amount = (word >> 6) & 31 or (32 if kind else 0)
        return [f"{dst} = shift(state, {src}, {amount}u, {kind});"]
    if top in (2, 3):
        dst, value = f"r[{(word >> 8) & 7}]", f"{word & 255}u"
        kind = (word >> 11) & 3
        if kind == 0:
            return [f"{dst} = {value};", f"set_nz(state, {dst});"]
        prefix = "" if kind == 1 else f"{dst} = "
        sub = int(kind != 2)
        return [f"{prefix}arithmetic(state, {dst}, {value}, {sub}, {sub});"]
    if word & 0xFC00 == 0x4000:
        return alu((word >> 6) & 15, dst, src)
    if word & 0xFC00 == 0x4400:
        kind = (word >> 8) & 3
        lhs = (word & 7) | ((word >> 4) & 8)
        dest, source = reg(lhs, pc), reg((word >> 3) & 15, pc)
        if kind == 3 and not word & 0x80:
            return [f"exchange(state, {source});"]
        if kind == 1:
            return [f"arithmetic(state, {dest}, {source}, 1, 1);"]
        if kind in (0, 2):
            value = f"{dest} + {source}" if kind == 0 else source
            return [f"r[{lhs}] = " + (f"({value}) & ~1u;" if lhs == 15 else f"{value};")]
    if word & 0xF800 == 0x4800:
        return memory(f"0x{((pc + 4) & ~3) + (word & 255) * 4:08X}u",
                      4, f"r[{(word >> 8) & 7}]", True)
    if top == 5:
        op = (word >> 9) & 7
        width = (4, 2, 1, 1, 4, 2, 1, 2)[op]
        return memory(f"{src} + r[{(word >> 6) & 7}]", width, dst, op >= 3, op in (3, 7))
    if top in (6, 7, 8):
        width = {6: 4, 7: 1, 8: 2}[top]
        return memory(f"{src} + {((word >> 6) & 31) * width}u", width, dst, bool(word & 0x0800))
    if top == 9:
        return memory(f"r[13] + {(word & 255) * 4}u", 4, f"r[{(word >> 8) & 7}]",
                      bool(word & 0x0800))
    if top == 10:
        base = "r[13]" if word & 0x0800 else f"0x{(pc + 4) & ~3:08X}u"
        return [f"r[{(word >> 8) & 7}] = {base} + {(word & 255) * 4}u;"]
    if word & 0xFF00 == 0xB000:
        op = "-" if word & 0x80 else "+"
        return [f"r[13] {op}= {(word & 127) * 4}u;"]
    if top == 12 or word & 0xF600 == 0xB400:
        return multiple(word, pc)
    if top == 13:
        cond = (word >> 8) & 15
        if cond == 15:
            return ["return THUMB_SUPERVISOR_CALL;"]
        if cond < 14 and insn.mnemonic[1:] in CONDITIONS:
            target = pc + 4 + 2 * signed(word & 255, 8)
            predicate = CONDITIONS[insn.mnemonic[1:]]
            return [f"if ({predicate})", f"    r[15] = 0x{target:08X}u;"]
    if word & 0xF800 == 0xE000:
        return [f"r[15] = 0x{pc + 4 + 2 * signed(word & 2047, 11):08X}u;"]
    raise Unsupported(f"unsupported ARMv4T Thumb instruction {word:#06x} at {pc:#010x}")


def lift_thumb_state(lifter, entry, bound):
    graph, occupied, tables = lifter.decode(entry, bound, shared_tails=True)
    mixed = any(step.arm_step is not None for step in graph.values())
    lines = [CPU_STATE, HELPERS, f"enum thumb_outcome func_{entry:08X}(struct arm_state *state,",
             "                                 const struct arm_bus *bus)", "{",
             "    uint32_t *r = state->r;", "    uint32_t value, address;",
             "    unsigned n = state->cpsr >> 31, z = (state->cpsr >> 30) & 1u;",
             "    unsigned c = (state->cpsr >> 29) & 1u, v = (state->cpsr >> 28) & 1u;",
             "    (void)bus; (void)value; (void)address;",
             "    (void)n; (void)z; (void)c; (void)v;"]
    if mixed:
        lines.extend(["    uint32_t target, shift;", "    (void)target; (void)shift;"])
    else:
        lines.extend(["    if (!(state->cpsr & 32u))", "        return THUMB_TRANSFER;"])
    lines.append("    switch (r[15]) {")
    for pc, step in sorted(graph.items()):
        insn = step.insn
        arm = step.arm_step is not None
        lines.append(f"    case 0x{pc:08X}u:")
        if mixed:
            mode_test = "state->cpsr & 32u" if arm else "!(state->cpsr & 32u)"
            lines.extend([f"        if ({mode_test})", "            return THUMB_TRANSFER;"])
        lines.append(f"        r[15] = 0x{pc + insn.size:08X}u;")
        if arm:
            offset = pc - lifter.base
            word = int.from_bytes(lifter.rom[offset:offset + 4], "little")
            try:
                lowered = decode_arm(pc, word)
            except UnsupportedArm as error:
                raise Unsupported(str(error)) from error
            if lowered.uses_cpsr_write:
                raise Unsupported(f"inline ARM CPSR write at {pc:#010x}")
            body = lowered.body
        else:
            body = lower(pc, insn)
        lines.extend("        " + line for line in body)
        if insn.mnemonic != "svc":
            lines.append("        return THUMB_STEP;")
    lines.extend(["    default:", "        return THUMB_TRANSFER;", "    }", "}", ""])
    return graph, occupied, tables, "\n".join(lines)
