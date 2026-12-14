import struct
import unittest

from verify_lift import DISPSTAT, DMA3_SOURCE, EEPROM, EWRAM, MMIO, Emulator


BASE = 0x08000000
BG_CONTROL = MMIO + 0x08
BLEND_CONTROL = MMIO + 0x50


class Dma3Test(unittest.TestCase):
    def run_display_transfer(self, destination, count, control, source=EWRAM + 0x100):
        # Program DMA3, read the destination as a word, and return it.
        rom = struct.pack('<10HI', 0x4B04, 0x6018, 0x605A, 0x6099, 0x6810, 0x4770,
                          0, 0, 0, 0, DMA3_SOURCE)
        emulator = Emulator(rom, BASE)
        lifted = {'call_sites': {}, 'call_args': {}, 'local_frame': None, 'returns_value': True}
        fixtures = ((source, struct.pack('<2I', 0x12005603, 0x24007804)),) if source else ()
        result, error, _ = emulator.run(
            BASE, (source, control << 16 | count, destination, 0), 0,
            fixtures, False,
            lifted, set(range(BASE, BASE + 12, 2)), {}, 10,
        )
        return result, error, emulator.simple_mmio

    def test_writes_background_control_words(self):
        for count, control in ((2, 0x8400), (4, 0x8000)):
            with self.subTest(control=control):
                result, error, registers = self.run_display_transfer(BG_CONTROL, count, control)
                self.assertIsNone(error)
                self.assertEqual(result[0], 0x12005603)
                self.assertEqual(tuple(registers[BG_CONTROL + offset] for offset in range(0, 8, 2)),
                                 (0x5603, 0x1200, 0x7804, 0x2400))

    def test_applies_blend_register_masks(self):
        result, error, registers = self.run_display_transfer(BLEND_CONTROL, 3, 0x8000)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0x12001603)
        self.assertEqual(registers[BLEND_CONTROL + 4], 4)

    def test_refuses_transfers_extending_past_blend_controls(self):
        result, error, registers = self.run_display_transfer(BLEND_CONTROL, 2, 0x8400)
        self.assertIsNone(result)
        self.assertEqual(error, 'DMA3 transfer outside supported memory')
        self.assertEqual(tuple(registers[BLEND_CONTROL + offset] for offset in range(0, 6, 2)),
                         (0, 0, 0))

    def test_unreadable_source_uses_previous_transfer_latch(self):
        # Copy a word to RAM, then transfer two halfwords from address zero.
        rom = struct.pack('<12H2I', 0x4B05, 0x6018, 0x605A, 0x6099, 0x2000, 0x6018,
                          0x4903, 0x3204, 0x605A, 0x6099, 0x6810, 0x4770,
                          DMA3_SOURCE, 0x80000002)
        emulator = Emulator(rom, BASE)
        contract = {'call_sites': {}, 'call_args': {}, 'local_frame': None, 'returns_value': True}
        source, destination = EWRAM + 0x100, EWRAM + 0x200
        result, error, _ = emulator.run(
            BASE, (source, 0x84000001, destination, 0), 0,
            ((source, struct.pack('<I', 0x1234ABCD)),), False,
            contract, set(range(BASE, BASE + 24, 2)), {}, 20,
        )
        self.assertIsNone(error)
        self.assertEqual(result[0], 0x1234ABCD)

    def test_unreadable_source_without_known_latch_is_rejected(self):
        result, error, _ = self.run_display_transfer(BG_CONTROL, 1, 0x8400, source=0)
        self.assertIsNone(result)
        self.assertEqual(error, 'DMA3 transfer requires a prior DMA data latch')

    def test_display_status_flags_survive_cpu_writes(self):
        for store in (0x7001, 0x8001, 0x6001):  # strb, strh, str r1, [r0]
            with self.subTest(store=store):
                rom = struct.pack('<3H', store, 0x8800, 0x4770)  # ldrh r0, [r0]; bx lr
                emulator = Emulator(rom, BASE)
                contract = {'call_sites': {}, 'call_args': {}, 'local_frame': None,
                            'returns_value': True}
                result, error, _ = emulator.run(
                    BASE, (DISPSTAT, 0x001F, 0, 0), 0, ((DISPSTAT, b'\x01\x00'),),
                    False, contract, set(range(BASE, BASE + 6, 2)), {}, 10,
                )
                self.assertIsNone(error)
                self.assertEqual(result[0], 0x0019)

    def test_eeprom_takes_and_gives_one_bit_per_unit(self):
        # Send three halfwords to the EEPROM, then read two back into RAM.
        # The routine reads its destination back, which faults only after
        # the transfer was accepted.
        result, error, _ = self.run_display_transfer(EEPROM, 3, 0x8000)
        self.assertEqual(error, 'Invalid memory read (UC_ERR_READ_UNMAPPED)')
        rom = struct.pack('<10HI', 0x4B04, 0x6018, 0x605A, 0x6099, 0x6810, 0x4770,
                          0, 0, 0, 0, DMA3_SOURCE)
        emulator = Emulator(rom, BASE)
        lifted = {'call_sites': {}, 'call_args': {}, 'local_frame': None, 'returns_value': True}
        for fill, expected in ((0, 0), (255, 0x00010001)):
            with self.subTest(fill=fill):
                result, error, _ = emulator.run(
                    BASE, (EEPROM, 0x80000002, EWRAM + 0x200, 0), fill, (), False,
                    lifted, set(range(BASE, BASE + 12, 2)), {}, 10)
                self.assertIsNone(error)
                bits = [entry for entry in emulator.trace if entry[0] == 'eeprom-read']
                self.assertEqual(len(bits), 2)
                self.assertEqual(result[0] & 0x00010001, expected & 0x00010001)

