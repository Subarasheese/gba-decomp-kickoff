import struct
import unittest

from lift_cfg import ControlFlowLifter


BASE = 0x08000000


def bl(pc, target):
    offset = target - (pc + 4)
    return struct.pack('<2H', 0xF000 | ((offset >> 12) & 0x7FF), 0xF800 | ((offset >> 1) & 0x7FF))


def rom_with(routines):
    """Place Thumb routines at their offsets in a small cartridge image."""
    rom = bytearray(0x400)
    for offset, code in routines.items():
        rom[offset:offset + len(code)] = code
    return bytes(rom)


class AbiInferenceTest(unittest.TestCase):
    def test_private_bx_thunk_is_an_indirect_call(self):
        # push {lr}; bl thunk; pop {r0}; bx r0 -- thunk: bx r3; (padding)
        entry, thunk = 0x100, 0x200
        code = struct.pack('<H', 0xB500) + bl(BASE + entry + 2, BASE + thunk) + struct.pack('<2H', 0xBC01, 0x4700)
        lifter = ControlFlowLifter(rom_with({entry: code, thunk: struct.pack('<2H', 0x4718, 0)}), BASE)
        lifted = lifter.lift(BASE + entry, max_size=0x20)
        self.assertEqual(lifted['indirect_sites'], {BASE + entry + 2: (3, 4)})
        self.assertNotIn('func_%08X' % (BASE + thunk), lifted['callees'])

    def test_unconfigured_callback_passes_defined_argument_prefix(self):
        # push {r4, lr}; movs r4, #0; bl leaf; bl thunk; pop {r4}; pop {r0}; bx r0
        # leaf: movs r0, #5; movs r1, #1; movs r2, #1; movs r3, #1; bx lr -- thunk: bx r4
        entry, leaf, thunk = 0x100, 0x200, 0x210
        code = (struct.pack('<2H', 0xB510, 0x2400) + bl(BASE + entry + 4, BASE + leaf)
                + bl(BASE + entry + 8, BASE + thunk) + struct.pack('<3H', 0xBC10, 0xBC01, 0x4700))
        rom = rom_with({entry: code, leaf: struct.pack('<5H', 0x2005, 0x2101, 0x2201, 0x2301, 0x4770),
                        thunk: struct.pack('<2H', 0x4720, 0)})
        lifted = ControlFlowLifter(rom, BASE).lift(BASE + entry, max_size=0x20)
        self.assertEqual(lifted['callback_arities'], {BASE + entry + 8: 1})
        self.assertIn('((Callback1)r4)(r0)', lifted['c'])

    def test_unliftable_helper_summary_uses_register_liveness(self):
        # mov ip, lr; ldr r0, [r0]; bx ip
        helper = 0x100
        lifter = ControlFlowLifter(rom_with({helper: struct.pack('<3H', 0x46F4, 0x6800, 0x4760)}), BASE)
        inputs, _ = lifter.callee_summary(BASE + helper)
        self.assertEqual(inputs, ('r0',))
        self.assertIn(BASE + helper, lifter.raw_summaries)

    def test_inline_arm_helper_keeps_unknown_summary(self):
        # adr r2, arm; bx r2; arm: umull r2, r3, r0, r1; mov r0, r3; bx lr
        helper = 0x100
        code = struct.pack('<2H3I', 0xA200, 0x4710, 0xE0832190, 0xE1A00003, 0xE12FFF1E)
        lifter = ControlFlowLifter(rom_with({helper: code}), BASE)
        self.assertIsNone(lifter.raw_inputs(BASE + helper))

    def test_reads_above_the_frame_become_stack_arguments(self):
        # push {lr}; ldr r0, [sp, #4]; pop {r1}; bx r1
        entry = 0x100
        lifter = ControlFlowLifter(rom_with({entry: struct.pack('<4H', 0xB500, 0x9801, 0xBC02, 0x4708)}), BASE)
        lifted = lifter.lift(BASE + entry, max_size=8)
        self.assertEqual(lifted['stack_args'], 1)
        self.assertIn('unsigned int arg5', lifted['c'])

    def test_bios_div_defines_remainder_and_absolute_quotient(self):
        # svc 6; adds r0, r1, #0; bx lr
        entry = 0x100
        lifter = ControlFlowLifter(rom_with({entry: struct.pack('<3H', 0xDF06, 0x1C08, 0x4770)}), BASE)
        source = lifter.lift(BASE + entry, max_size=6)['c']
        self.assertIn('r1 = r3 - r0 * r1;', source)
        self.assertIn('r3 = ((int)r0 < 0 ? 0u - r0 : r0);', source)

    def test_bios_arctan2_is_lowered(self):
        # svc 0x0A; bx lr
        entry = 0x100
        lifter = ControlFlowLifter(rom_with({entry: struct.pack('<2H', 0xDF0A, 0x4770)}), BASE)
        source = lifter.lift(BASE + entry, max_size=4)['c']
        self.assertIn('r0 = bios_arctan2((int)r0, (int)r1);', source)
        self.assertIn('__asm__ volatile ("swi 10"', source)


if __name__ == '__main__':
    unittest.main()
