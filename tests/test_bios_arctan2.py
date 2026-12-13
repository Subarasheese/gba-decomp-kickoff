import unittest

from verify_lift import ARG_REGS, MASK, Emulator, bios_arctan2


BASE = 0x08000000


class BiosArcTan2Test(unittest.TestCase):
    def test_axes(self):
        for x, y, angle in ((0, 0, 0), (0x4000, 0, 0), (-0x4000, 0, 0x8000),
                            (0, 0x4000, 0x4000), (0, -0x4000, 0xC000)):
            with self.subTest(x=x, y=y):
                self.assertEqual(bios_arctan2(x, y), (angle, y))

    def test_measured_swi_registers(self):
        # Thumb SVC 0x0A; BX LR. The GBA hardware clobber audit records
        # all four registers for the input vector (0x1000, 0x3000).
        emulator = Emulator(bytes.fromhex('0adf7047'), BASE)
        lifted = {'call_sites': {}, 'call_args': {}, 'local_frame': None,
                  'returns_value': True}
        result, error, _ = emulator.run(
            BASE, (0x1000, 0x3000, 0xCAFEBABE, 0), 0, (), False,
            lifted, {BASE, BASE + 2}, {}, 8,
        )
        self.assertIsNone(error)
        self.assertEqual(result[0], 0x32E5)
        self.assertEqual(tuple(emulator.uc.reg_read(reg) for reg in ARG_REGS),
                         (0x32E5, -0x71C & MASK, 0xCAFEBABE, 0x170))

    def test_out_of_range(self):
        with self.assertRaisesRegex(ValueError, 'outside modeled range'):
            bios_arctan2(0x8000, 0)
