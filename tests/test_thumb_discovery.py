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
