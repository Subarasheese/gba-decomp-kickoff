import struct
import unittest

from batch_equiv import find_candidates
from lift_cfg import ControlFlowLifter

BASE = 0x08000000
ENTRY = BASE + 0x200
FAR = ENTRY + 0x900
UNDEFINED = 0xDE00


def bl(pc, target):
    offset = (target - (pc + 4)) >> 1
    return 0xF000 | (offset >> 11) & 0x7FF, 0xF800 | offset & 0x7FF


def rom_with(code):
    rom = bytearray(0x1000)
    for address, halfwords in code.items():
        struct.pack_into('<%dH' % len(halfwords), rom, address - BASE, *halfwords)
    return bytes(rom)


class LongBranchTest(unittest.TestCase):
    """GCC emits `bl` as a far jump inside a function too large for `b`."""

    def test_far_bl_to_the_shared_epilogue_is_a_jump(self):
        rom = rom_with({
            ENTRY: (0xB510, 0xB082, 0x2800, 0xD003,   # push {r4, lr}; sub sp, #8; cmp r0, #0; beq
                    *bl(ENTRY + 8, FAR), UNDEFINED, UNDEFINED,
                    0x2001, *bl(ENTRY + 0x12, FAR), UNDEFINED),
            # add sp, #8; pop {r4}; pop {r1}; bx r1: pops a frame it never pushed.
            FAR: (0xB002, 0xBC10, 0xBC02, 0x4708),
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        graph, _, _ = lifter.decode(ENTRY, 0x1000)

        for pc in (ENTRY + 8, ENTRY + 0x12):
            self.assertTrue(graph[pc].long_branch)
            self.assertEqual(graph[pc].successors, (FAR,))
        self.assertTrue(lifter.unbalanced_tail(FAR))

    def test_far_call_to_a_function_stays_a_call(self):
        rom = rom_with({
            ENTRY: (0xB510, 0xB082, *bl(ENTRY + 4, FAR), 0xB002, 0xBD10),  # ...; add sp, #8; pop {r4, pc}
            FAR: (0x2001, 0x4770),  # movs r0, #1; bx lr
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        graph, _, _ = lifter.decode(ENTRY, 0x1000)

        self.assertFalse(graph[ENTRY + 4].long_branch)
        self.assertEqual(graph[ENTRY + 4].successors, (ENTRY + 8,))

    def test_far_bl_needs_a_function_that_saved_lr(self):
        rom = rom_with({
            ENTRY: (0xB082, *bl(ENTRY + 2, FAR), 0xB002, 0x4770),  # sub sp, #8; ...; add sp, #8; bx lr
            FAR: (0xB002, 0x4770),
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        graph, _, _ = lifter.decode(ENTRY, 0x1000)

        self.assertFalse(graph[ENTRY + 2].long_branch)

    def test_far_bl_back_into_the_body_is_a_jump(self):
        loop = ENTRY + 2
        rom = rom_with({
            ENTRY: (0xB510, 0x3001, 0x2805, 0xD101, 0xBD10, 0x46C0,  # push; adds; cmp; bne; pop {r4, pc}
                    *bl(ENTRY + 0xC, FAR), UNDEFINED),
            # cmp r0, #9; bne; bl loop; pop {r4}; pop {r1}; bx r1
            FAR: (0x2809, 0xD101, *bl(FAR + 4, loop), 0xBC10, 0xBC02, 0x4708),
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        graph, _, _ = lifter.decode(ENTRY, 0x1000)

        self.assertTrue(graph[ENTRY + 0xC].long_branch)
        self.assertTrue(graph[FAR + 4].long_branch)
        self.assertEqual(graph[FAR + 4].successors, (loop,))

    def test_far_bl_followed_by_pool_padding_is_a_jump(self):
        rom = rom_with({
            # push {r4, lr}; bl FAR; .hword 0 (pool padding); pool words
            ENTRY: (0xB510, *bl(ENTRY + 2, FAR), 0x0000, UNDEFINED, UNDEFINED),
            FAR: (0x2001, 0x4770),
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        graph, _, _ = lifter.decode(ENTRY, 0x1000)

        self.assertTrue(graph[ENTRY + 2].long_branch)
        self.assertNotIn(ENTRY + 6, graph)

    def test_discovery_drops_a_shared_epilogue_reached_only_by_bl(self):
        rom = rom_with({
            ENTRY: (0xB510, 0xB082, 0x2800, 0xD003,
                    *bl(ENTRY + 8, FAR), UNDEFINED, UNDEFINED,
                    0x2001, *bl(ENTRY + 0x12, FAR), UNDEFINED),
            FAR: (0xB002, 0xBC10, 0xBC02, 0x4708),
        })
        lifter = ControlFlowLifter(rom, BASE, max_size=0x1000)

        candidates = find_candidates(lifter, [])

        self.assertIn(ENTRY, candidates)
        self.assertNotIn(FAR, candidates)


if __name__ == '__main__':
    unittest.main()
