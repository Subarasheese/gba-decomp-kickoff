import unittest

import dead_edges
from lift_cfg import ControlFlowLifter


def lifted(code_hex):
    code = bytes.fromhex(code_hex)
    base = 0x08000000
    entry = base + 0x100
    rom = bytes(0x100) + code
    return entry, ControlFlowLifter(rom, base).lift(entry, len(code))


@unittest.skipIf(dead_edges.z3 is None, 'Z3 is required')
class DeadEdgeTest(unittest.TestCase):
    # ldr r3, =0x02000100; ldrb r0, [r3]; subs r1, r0, #1; movs r2, #15
    # ands r1, r2; strb r1, [r3, #1]; ldrb r2, [r3]; cmp r1, r2; beq one
    # movs r0, #0; bx lr; one: movs r0, #1; bx lr
    STORE_ELSEWHERE = '064b1878411e0f22114059701a78914201d00020704701207047c04600010002'
    # The same with strb r1, [r3]: the reload sees the store.
    STORE_SAME = '064b1878411e0f22114019701a78914201d00020704701207047c04600010002'
    # ldrb r1, [r0]; cmp r1, #1; bhi out; ldrb r2, [r0]; cmp r2, #0; beq out
    # cmp r2, #1; beq one; movs r0, #2; bx lr; one: movs r0, #1; bx lr
    # out: movs r0, #0; bx lr
    RELOAD_ARGUMENT = '0178012908d80278002a05d0012a01d0022070470120704700207047'
    # The same with ldr r0, =0x02000100 first.
    RELOAD_RAM = '07480178012908d80278002a05d0012a01d0022070470120704700207047c04600010002'

    def test_reload_after_store_elsewhere_keeps_its_value(self):
        entry, lift = lifted(self.STORE_ELSEWHERE)
        # The register analysis keeps both outcomes of the beq.
        self.assertEqual(set(lift['branch_outcomes'][entry + 0x10]), {entry + 0x12, entry + 0x16})
        self.assertTrue(lift['prove_dead']((entry + 0x10, entry + 0x16)))
        self.assertFalse(lift['prove_dead']((entry + 0x10, entry + 0x12)))

    def test_reload_sees_store_to_same_address(self):
        entry, lift = lifted(self.STORE_SAME)
        self.assertFalse(lift['prove_dead']((entry + 0x10, entry + 0x16)))
        self.assertTrue(lift['prove_dead']((entry + 0x10, entry + 0x12)))

    def test_reload_through_argument_may_be_volatile(self):
        # The pointer may address an I/O register, which can change between reads.
        entry, lift = lifted(self.RELOAD_ARGUMENT)
        self.assertFalse(lift['prove_dead']((entry + 0x0E, entry + 0x10)))

    def test_reload_of_ram_keeps_its_value(self):
        entry, lift = lifted(self.RELOAD_RAM)
        self.assertTrue(lift['prove_dead']((entry + 0x10, entry + 0x12)))
        self.assertFalse(lift['prove_dead']((entry + 0x10, entry + 0x16)))


if __name__ == '__main__':
    unittest.main()
