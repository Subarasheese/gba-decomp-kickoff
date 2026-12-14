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



def table_program(code_hex, entry_value):
    """code_hex, then 256 halfwords of entry_value: the table it reads."""
    return code_hex + entry_value.to_bytes(2, 'little').hex() * 256


@unittest.skipIf(dead_edges.z3 is None, 'Z3 is required')
class TableLookupTest(unittest.TestCase):
    """Outcomes that a small ROM table rules out, far from the lookup.

    push {r4, lr}; ldr r3, =0x02000100; ldrb r0, [r3]; lsls r0, r0, #1
    ldr r1, =table; ldrh r4, [r1, r0]; movs r2, #0
    loop: ldrb r1, [r3, r2]; cmp r1, #0; beq skip; strb r2, [r3, #1]
    skip: adds r2, #1; cmp r2, #8; bne loop
    lsls r0, r4, #16; asrs r0, r0, #16; cmp r0, #0; bge pos
    movs r0, #1; cmp r0, r2; beq other; movs r0, #2
    other: pop {r4}; pop {r1}; bx r1
    pos: movs r0, #0; pop {r4}; pop {r1}; bx r1
    table: 256 halfwords
    """
    CODE = ('10b50e4b187840000d490c5a0022995c002900d05a700132082af8d120040014002806da01'
            '20904200d0022010bc02bc0847002010bc02bc084700000001000244010008')
    # The same with subs r4, r4, r2 after skip: r4 changes in the loop.
    CHANGED = ('10b50e4b187840000d490c5a0022995c002900d05a70a41a0132082af7d120040014002806da'
               '0120904200d0022010bc02bc0847002010bc02bc08470001000244010008')

    def test_table_without_negative_entries_rules_out_the_branch(self):
        entry, lift = lifted(table_program(self.CODE, 0x0010))
        self.assertTrue(lift['prove_dead']((entry + 0x22, entry + 0x24)))
        self.assertFalse(lift['prove_dead']((entry + 0x22, entry + 0x32)))

    def test_block_entered_only_through_dead_outcomes_is_dead(self):
        entry, lift = lifted(table_program(self.CODE, 0x0010))
        self.assertTrue(lift['prove_dead']((entry + 0x28, entry + 0x2A)))
        self.assertTrue(lift['prove_dead']((entry + 0x28, entry + 0x2C)))

    def test_negative_entry_keeps_the_branch(self):
        entry, lift = lifted(table_program(self.CODE, 0x8010))
        self.assertFalse(lift['prove_dead']((entry + 0x22, entry + 0x24)))
        self.assertFalse(lift['prove_dead']((entry + 0x28, entry + 0x2A)))

    def test_register_changed_on_the_way_keeps_the_branch(self):
        # 0x10 minus the loop counter's sum (0 + 1 + ... + 7) is negative.
        entry, lift = lifted(table_program(self.CHANGED, 0x0010))
        self.assertFalse(lift['prove_dead']((entry + 0x24, entry + 0x26)))


def loop_program(start):
    """push {r4, lr}; movs r4, #start; loop: bl stub; adds r4, #1
    lsls r4, r4, #24; lsrs r4, r4, #24; cmp r4, #4; bls loop
    adds r0, r4, #0; pop {r4}; pop {r1}; bx r1; stub: bx lr"""
    return '10b5%02x2400f009f801342406240e042cf8d9201c10bc02bc08477047' % start


def lifted_loop(start):
    code = bytes.fromhex(loop_program(start))
    base = 0x08000000
    entry = base + 0x100
    return entry, ControlFlowLifter(bytes(0x100) + code, base).lift(entry, 0x1A)


@unittest.skipIf(dead_edges.z3 is None, 'Z3 is required')
class ExcludedEdgeTest(unittest.TestCase):
    """Outcomes proved on the paths that avoid a set of outcomes."""

    def test_back_edge_after_one_pass_is_dead(self):
        entry, lift = lifted_loop(4)
        back = (entry + 0x10, entry + 0x04)
        self.assertTrue(lift['prove_dead'](back, excluded=frozenset([back])))

    def test_live_back_edge_stays(self):
        # From 0 the loop runs until r4 is 5: the back edge is taken.
        entry, lift = lifted_loop(0)
        back = (entry + 0x10, entry + 0x04)
        self.assertFalse(lift['prove_dead'](back, excluded=frozenset([back])))

    def test_exit_is_never_proved_dead(self):
        entry, lift = lifted_loop(4)
        back, out = (entry + 0x10, entry + 0x04), (entry + 0x10, entry + 0x12)
        self.assertFalse(lift['prove_dead'](out, excluded=frozenset([back, out])))


if __name__ == '__main__':
    unittest.main()
