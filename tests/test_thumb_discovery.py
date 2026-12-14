import struct
import unittest

from batch_equiv import find_candidates
from lift_cfg import ControlFlowLifter


class ThumbDiscoveryTest(unittest.TestCase):
    def test_gap_scan_skips_literal_pool_loaded_by_previous_leaf(self):
        base = 0x08000000
        entry = base + 0x180
        rom = bytearray(0x19C)
        # ldr r0, [pc, #4]; ldr r1, [pc, #8]; bx lr; nop
        # .word 0x03002C58, 0x03002C60; bx lr
        struct.pack_into('<9H', rom, entry - base, 0x4801, 0x4902, 0x4770, 0x46C0,
                         0x2C58, 0x0300, 0x2C60, 0x0300, 0x4770)
        lifter = ControlFlowLifter(bytes(rom), base)
        exclusions = {}

        candidates = find_candidates(lifter, [(entry + 0x12, entry + 0x1C)],
                                     literal_exclusions=exclusions)

        self.assertEqual(candidates, {entry: ['gap-scan'], entry + 16: ['gap-scan']})
        self.assertEqual(exclusions, {entry + 8: (entry, entry), entry + 10: (entry, entry),
                                      entry + 12: (entry, entry + 2), entry + 14: (entry, entry + 2)})


class PrologueGuessTest(unittest.TestCase):
    base = 0x08000000

    def test_pool_word_shaped_like_push_is_not_a_function(self):
        # f: push {r4, lr}; ldr r0, [pc, #8]; pop {r4}; pop {r1}; bx r1; nop
        #    .word 0x0800B50D  (low half 0xB50D decodes as push {r0, r2, r3, lr})
        entry = self.base + 0x180
        rom = bytearray(0x1A0)
        # followed by h: push {r4, lr}; pop {r4}; pop {r0}; bx r0 (a real function
        # right after the pool, as at 0x0800B50C).
        struct.pack_into('<6HI4H', rom, entry - self.base, 0xB510, 0x4802, 0xBC10, 0xBC02, 0x4708, 0x46C0,
                         0x0800B50D, 0xB510, 0xBC10, 0xBC01, 0x4700)
        lifter = ControlFlowLifter(bytes(rom), self.base)
        candidates = find_candidates(lifter, [])
        self.assertIn(entry, candidates)
        self.assertNotIn(entry + 12, candidates)
        self.assertIn(entry + 16, candidates)

    def test_push_two_bytes_into_a_struct_argument_prologue_is_not_an_entry(self):
        # g (called): sub sp, #12; push {r4, lr}; pop {r4}; pop {r3}; add sp, #12; bx r3
        # caller: push {lr}; bl g; pop {r0}; bx r0
        g = self.base + 0x180
        caller = g + 0x10
        rom = bytearray(0x1A0)
        struct.pack_into('<6H', rom, g - self.base, 0xB083, 0xB510, 0xBC10, 0xBC08, 0xB003, 0x4718)
        offset = (g - (caller + 2 + 4)) >> 1
        bl = (0xF000 | ((offset >> 11) & 0x7FF), 0xF800 | (offset & 0x7FF))
        struct.pack_into('<5H', rom, caller - self.base, 0xB500, *bl, 0xBC01, 0x4700)
        lifter = ControlFlowLifter(bytes(rom), self.base)
        candidates = find_candidates(lifter, [])
        self.assertIn(g, candidates)
        self.assertNotIn(g + 2, candidates)

    def test_push_after_an_uncalled_struct_argument_prologue_is_not_an_entry(self):
        # g (found only by the gap scan, as at 0x080C90E0):
        #    sub sp, #12; push {lr}; str r1, [sp, #4]; pop {r3}; add sp, #12; bx r3
        # h: push {r4, lr}; pop {r4}; pop {r0}; bx r0 (ends the scanned code)
        g = self.base + 0x180
        rom = bytearray(0x1A0)
        struct.pack_into('<10H', rom, g - self.base, 0xB083, 0xB500, 0x9101, 0xBC08, 0xB003, 0x4718,
                         0xB510, 0xBC10, 0xBC01, 0x4700)
        lifter = ControlFlowLifter(bytes(rom), self.base)
        candidates = find_candidates(lifter, [])
        self.assertIn(g, candidates)
        self.assertNotIn(g + 2, candidates)

    def test_bl_encoding_in_a_literal_pool_is_not_a_call(self):
        # f: push {r4, lr}; bl g; ldr r0, [pc, #8]; pop {r4}; pop {r1}; bx r1; nop
        #    .word 0xF801F000  (decodes as bl 0x196, into g)
        # g: movs r0, #0; movs r0, #1; movs r0, #2; bx lr
        f = self.base + 0x180
        rom = bytearray(0x1A0)
        struct.pack_into('<8HI4H', rom, f - self.base, 0xB510, 0xF000, 0xF807, 0x4802, 0xBC10, 0xBC02,
                         0x4708, 0x46C0, 0xF801F000, 0x2000, 0x2001, 0x2002, 0x4770)
        lifter = ControlFlowLifter(bytes(rom), self.base)
        candidates = find_candidates(lifter, [])
        self.assertIn(f + 0x14, candidates)
        self.assertNotIn(f + 0x16, candidates)
