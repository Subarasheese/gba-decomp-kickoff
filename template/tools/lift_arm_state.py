"""Generate C for ARM regions that transfer control with live CPU state."""

from dataclasses import dataclass
import struct


class UnsupportedArm(ValueError):
    pass


# The state holds active registers, and the saved SP/LR for each modeled bank.
# Bank 0 is System, bank 1 IRQ, and bank 2 Supervisor.
CPU_STATE = """#include <stdint.h>

struct arm_state {
    uint32_t r[16];
    uint32_t cpsr;
    uint32_t bank[3][2];
};

struct arm_bus {
    void *context;
    uint32_t (*read)(void *, uint32_t, unsigned);
    void (*write)(void *, uint32_t, unsigned, uint32_t);
};
"""

STATE = CPU_STATE + """
enum arm_outcome {
    ARM_BUDGET_EXHAUSTED,
    ARM_TRANSFER,
    ARM_UNSUPPORTED_STATE
};

static int bank_index(uint32_t cpsr)
{
    switch (cpsr & 31u) {
    case 31: return 0;
    case 18: return 1;
    case 19: return 2;
    default: return -1;
    }
}
"""

WRITE_CPSR = """
static int write_cpsr_fc(struct arm_state *state, uint32_t value)
{
    uint32_t next = (state->cpsr & ~0xF00000DFu) | (value & 0xF00000DFu);
    int current = bank_index(state->cpsr);
    int next_bank = bank_index(next);
    if (next_bank < 0)
        return 0;
    if (current != next_bank) {
        state->bank[current][0] = state->r[13];
        state->bank[current][1] = state->r[14];
        state->r[13] = state->bank[next_bank][0];
        state->r[14] = state->bank[next_bank][1];
    }
    state->cpsr = next;
    return 1;
}
"""


@dataclass
class Instruction:
    body: tuple[str, ...]
    successors: tuple[int, ...]
    uses_cpsr_write: bool = False
    transfers: bool = False


def immediate(word):
    value, shift = word & 255, (word >> 7) & 30
    return ((value >> shift) | (value << (32 - shift))) & 0xFFFFFFFF


def register(index, pc):
    return f"0x{pc + 8:08X}u" if index == 15 else f"state->r[{index}]"


def decode(pc, word):
    next_pc = pc + 4
    cond = word >> 28
    op = word & 0x0FFFFFFF
    if op & 0x0F000000 == 0x0A000000:
        disp = ((op & 0xFFFFFF) ^ 0x800000) - 0x800000
        target = pc + 8 + 4 * disp
        if cond in (0, 1):
            pred = "" if cond == 0 else "!"
            return Instruction((f"if ({pred}(state->cpsr & 0x40000000u))",
                                f"    state->r[15] = 0x{target:08X}u;"), (target, next_pc))
        if cond == 14:
            return Instruction((f"state->r[15] = 0x{target:08X}u;",), (target,))
    if cond != 14:
        raise UnsupportedArm(f"unsupported ARM predicate at 0x{pc:08X}")
    if op & 0x0FFFFFF0 == 0x012FFF10:
        return Instruction((f"target = {register(op & 15, pc)};",
                            "state->cpsr = (state->cpsr & ~32u) | ((target & 1u) << 5);",
                            "state->r[15] = target & ((target & 1u) ? ~1u : ~3u);"),
                           (), transfers=True)
    if op & 0x0FFFFFF0 == 0x0129F000:
        return Instruction((f"if (!write_cpsr_fc(state, {register(op & 15, pc)}))",
                            "    return ARM_UNSUPPORTED_STATE;"), (next_pc,), True)
    if op & 0x0FF000F0 == 0x00800090:
        hi, lo, rhs, lhs = ((op >> shift) & 15 for shift in (16, 12, 8, 0))
        if 15 in (hi, lo, rhs, lhs) or hi == lo or lhs in (hi, lo):
            raise UnsupportedArm(f"unsupported ARM long multiply encoding at 0x{pc:08X}")
        return Instruction(("{",
                            f"    uint64_t product = (uint64_t){register(lhs, pc)} * {register(rhs, pc)};",
                            f"    {register(lo, pc)} = (uint32_t)product;",
                            f"    {register(hi, pc)} = (uint32_t)(product >> 32);",
                            "}"), (next_pc,))
    rd, rn = (op >> 12) & 15, (op >> 16) & 15
    dest, lhs = register(rd, pc), register(rn, pc)
    if rd == 15:
        raise UnsupportedArm(f"unsupported ARM PC destination at 0x{pc:08X}")
    if op & 0x0FF00000 == 0x05900000:
        # ARM7TDMI rotates an aligned word read for an unaligned address.
        return Instruction((f"target = {lhs} + {op & 4095}u;",
                            "shift = (target & 3u) * 8u;",
                            "value = bus->read(bus->context, target & ~3u, 4);",
                            f"{dest} = shift ? (value >> shift) | (value << (32u - shift)) : value;"),
                           (next_pc,))
    if op & 0x0FF00000 == 0x05800000:
        return Instruction((f"bus->write(bus->context, ({lhs} + {op & 4095}u) & ~3u, 4, {dest});",),
                           (next_pc,))
    if op & 0x0FF000F0 == 0x01C000B0:
        offset = ((op >> 4) & 0xF0) | (op & 15)
        return Instruction((f"bus->write(bus->context, ({lhs} + {offset}u) & ~1u, 2, {dest} & 65535u);",),
                           (next_pc,))
    if op & 0x0C000000 == 0:
        code, flags = (op >> 21) & 15, bool(op & 0x00100000)
        carry = "state->cpsr & 0x20000000u"
        if op & 0x02000000:
            rhs = f"0x{immediate(op):X}u"
            if op & 0xF00:
                carry = f"({rhs} >> 31) << 29"
        elif op & 0xFF0 == 0:
            rhs = register(op & 15, pc)
        elif op & 0x70 == 0x20:
            src = register(op & 15, pc)
            amount = (op >> 7) & 31 or 32
            rhs = f"({src} >> {amount})" if amount < 32 else "0u"
            carry = f"(({src} >> {amount - 1}) & 1u) << 29"
        else:
            raise UnsupportedArm(f"unsupported ARM shifter at 0x{pc:08X}")
        if code == 13 and rn == 0 and not flags:
            return Instruction((f"{dest} = {rhs};",), (next_pc,))
        if code == 4 and not flags:
            return Instruction((f"{dest} = {lhs} + {rhs};",), (next_pc,))
        if code == 0:
            body = (f"{dest} = {lhs} & {rhs};",)
            if flags:
                body = (f"value = {lhs} & {rhs};",
                        "state->cpsr = (state->cpsr & 0x1FFFFFFFu) |",
                        f"    ({carry}) | (value & 0x80000000u) |",
                        "    (value == 0u ? 0x40000000u : 0u);",
                        f"{dest} = value;")
            return Instruction(body, (next_pc,))
    raise UnsupportedArm(f"unsupported ARM instruction 0x{word:08X} at 0x{pc:08X}")


def lift_arm_state(rom, base, entry, ranges, resumes=()):
    graph = {}
    pending = [entry, *resumes]
    while pending:
        pc = pending.pop()
        if pc in graph:
            continue
        if pc % 4 or not any(start <= pc < end for start, end in ranges):
            raise UnsupportedArm(f"ARM direct control flow outside known code at 0x{pc:08X}")
        word, = struct.unpack_from("<I", rom, pc - base)
        step = decode(pc, word)
        graph[pc] = step
        pending.extend(step.successors)
    source = [STATE]
    if any(step.uses_cpsr_write for step in graph.values()):
        source.append(WRITE_CPSR)
    source.extend([f"enum arm_outcome func_{entry:08X}(struct arm_state *state,",
                   "                              const struct arm_bus *bus, unsigned budget)",
                   "{", "    uint32_t value, target, shift;",
                   "    if (state->cpsr & 32u)", "        return ARM_TRANSFER;",
                   "    if (bank_index(state->cpsr) < 0)", "        return ARM_UNSUPPORTED_STATE;",
                   "    while (budget--) {", "        switch (state->r[15]) {"])
    for pc, step in sorted(graph.items()):
        source.append(f"        case 0x{pc:08X}u:")
        if step.successors and (len(step.successors) == 2 or step.successors[0] == pc + 4):
            source.append(f"            state->r[15] = 0x{pc + 4:08X}u;")
        source.extend("            " + line for line in step.body)
        if step.transfers:
            source.append("            return ARM_TRANSFER;")
        elif step.successors:
            source.append("            break;")
    source.extend(["        default:", "            return ARM_TRANSFER;", "        }", "    }",
                   "    return ARM_BUDGET_EXHAUSTED;", "}", ""])
    return graph, "\n".join(source)
