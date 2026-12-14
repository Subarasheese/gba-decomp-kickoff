import struct
import unittest

import smt
from concolic import STEER_STALL, ConcolicSearch
from lift_cfg import ControlFlowLifter
from verify_lift import EWRAM, Emulator, fixture_in_ram, uc


def lifted_routine(code, literals=b''):
    base = 0x08000000
    entry = base + 0x100
    rom = bytes(0x100) + code + literals
    whole = ControlFlowLifter(rom, base).lift(entry, len(code) + len(literals))
    return rom, base, entry, whole


@unittest.skipIf(uc is None, 'Unicorn is required')
class ConcolicSearchTest(unittest.TestCase):
    def search(self, rom, base, entry, whole, case):
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])

        def replay(case, lazy):
            return emulator.run(entry, *case, False, whole, instructions, {}, 256, lazy=lazy)

        concolic = ConcolicSearch(emulator, replay, instructions, fixture_in_ram,
                                  successors=whole['successors'])
        _, error, edges = replay(case, False)
        self.assertIsNone(error)
        concolic.observe(case, edges, False)
        return concolic, replay

    def test_rejected_cases_lose_their_place_among_completed_seeds(self):
        code = struct.pack('<14H', 0x8801, 0x7882, 0x004B, 0x185B, 0x189B, 0x041B,
                           0x0C1B, 0x4903, 0x428B, 0xD001, 0x2000, 0x4770, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code, struct.pack('<I', 0x1234))
        first = ((EWRAM, 0, 0, 0), 0, ())
        concolic, replay = self.search(rom, base, entry, whole, first)
        second = ((EWRAM, 0, 0, 0), 1, ())
        _, error, edges = replay(second, False)
        self.assertIsNone(error)
        concolic.observe(second, edges, False)
        pc, target = entry + 0x12, entry + 0x18
        self.assertEqual(concolic.seeds(pc, target)[0], (second, False))
        # The later case could not be compared, so the earlier one leads.
        concolic.rejected(second, False)
        self.assertEqual(concolic.seeds(pc, target)[0], (first, False))
        self.assertEqual(concolic.completed, 1)

    def test_solves_arithmetic_over_ram_bytes(self):
        # x = ldrh [r0]; y = ldrb [r0, #2]; if ((3 * x + y) & 0xFFFF) == 0x1234 return 1
        code = struct.pack('<14H', 0x8801, 0x7882, 0x004B, 0x185B, 0x189B, 0x041B,
                           0x0C1B, 0x4903, 0x428B, 0xD001, 0x2000, 0x4770, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code, struct.pack('<I', 0x1234))
        concolic, replay = self.search(rom, base, entry, whole, ((EWRAM, 0, 0, 0), 0, ()))
        missing = {(entry + 0x12, entry + 0x18)}
        case = concolic.next_case(missing)
        self.assertIsNotNone(case)
        result, error, edges = replay(case, False)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    def test_flips_conditions_that_choose_a_tested_flag_together(self):
        # a = r0 == 5; b = r1 == 7; return (a & b) != 0, with each flag
        # set by movs on one side of a branch. The final test is a constant
        # in every run, so only flipping both comparisons at once reaches it.
        # movs r2, #0; cmp r0, #5; bne 1f; movs r2, #1; 1: movs r3, #0
        # cmp r1, #7; bne 2f; movs r3, #1; 2: ands r2, r3; cmp r2, #0
        # beq 3f; movs r0, #1; bx lr; 3: movs r0, #0; bx lr
        code = struct.pack('<15H', 0x2200, 0x2805, 0xD100, 0x2201, 0x2300, 0x2907,
                           0xD100, 0x2301, 0x401A, 0x2A00, 0xD001, 0x2001, 0x4770,
                           0x2000, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        concolic, replay = self.search(rom, base, entry, whole, ((0, 0, 0, 0), 0, ()))
        key, _ = concolic.wanted_outcome(entry + 20, entry + 22)
        # Flipping conditions together is a late step.
        self.assertFalse(concolic.combine_seeds(entry + 20, key))
        concolic.mocking = True
        self.assertTrue(concolic.combine_seeds(entry + 20, key))
        results = [replay(case, False) for case in concolic.pending]
        self.assertTrue(any(error is None and result[0] == 1
                            for result, error, _ in results))

    def test_replaced_callees_start_with_the_results_of_the_seed(self):
        # push {lr}; bl callee; cmp r0, #3; bne end; bl callee; cmp r0, #1
        # bne end; movs r0, #9; end: pop {pc}; callee: movs r0, #3; bx lr
        # The callee always returns 3, so only a replacement reaches the last
        # outcome, and only one that still returns 3 from the first call.
        from verify_lift import (MOCK_AUTO, MOCK_PASS, MOCK_TABLE, MOCK_WORDS,
                                            fixture_with_mocks)
        code = struct.pack('<13H', 0xB500, 0xF000, 0xF808, 0x2803, 0xD104, 0xF000,
                           0xF804, 0x2801, 0xD100, 0x2009, 0xBD00, 0x2003, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])

        def replay(case, lazy):
            return emulator.run(entry, *case, False, whole, instructions, {}, 256, lazy=lazy)

        concolic = ConcolicSearch(emulator, replay, instructions, fixture_with_mocks,
                                  successors=whole['successors'],
                                  mock=(MOCK_TABLE, struct.pack('<I', MOCK_PASS) * MOCK_WORDS),
                                  mock_auto=struct.pack('<I', MOCK_AUTO))
        case = ((0, 0, 0, 0), 0, ())
        _, error, edges = replay(case, False)
        self.assertIsNone(error)
        concolic.observe(case, edges, False)
        concolic.mocking = True
        missing = {(entry + 0x10, entry + 0x12)}
        self.assertTrue(concolic.mock_seeds(*next(iter(missing))))
        # The main copy replaces the callees with zero. Extra copies replace
        # them with the results they gave in the seed, or let them run.
        tables = [dict(memory)[MOCK_TABLE][:8] for _, _, memory in concolic.pending]
        self.assertEqual(tables, [struct.pack('<2I', 3, 3),
                                  struct.pack('<2I', MOCK_PASS, MOCK_PASS),
                                  struct.pack('<2I', MOCK_AUTO, MOCK_AUTO)])
        result = None
        for _ in range(4):
            case = concolic.next_case(missing)
            self.assertIsNotNone(case)
            result, error, edges = replay(case, False)
            self.assertIsNone(error)
            concolic.observe(case, edges, False)
            if missing <= edges:
                break
        self.assertEqual(result[0], 9)
        # The second call was replaced; the first still gave 3.
        table = bytearray(8)
        for start, data in case[2]:
            for offset, byte in enumerate(data):
                if 0 <= start + offset - MOCK_TABLE < 8:
                    table[start + offset - MOCK_TABLE] = byte
        self.assertIn(struct.unpack('<2I', table), {(MOCK_PASS, 1), (3, 1)})

    def test_replaced_callee_stores_what_the_caller_reads_again(self):
        # push {r4, lr}; adds r4, r0, #0; ldrb r1, [r4]; cmp r1, #0; bne end
        # bl callee; ldrb r0, [r4]; cmp r0, #9; bne end; movs r0, #1
        # end: pop {r4}; pop {r1}; bx r1; callee: bx lr
        # The byte must be 0 before the call, so only a callee that stores 9
        # there reaches the last outcome.
        from concolic import MOCK_STORES, STORE_ENTRY
        from verify_lift import (MOCK_AUTO, MOCK_PASS, MOCK_TABLE, MOCK_WORDS,
                                            fixture_with_mocks)
        code = struct.pack('<15H', 0xB510, 0x1C04, 0x7821, 0x2900, 0xD105, 0xF000, 0xF807,
                           0x7820, 0x2809, 0xD100, 0x2001, 0xBC10, 0xBC02, 0x4708, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])

        def replay(case, lazy):
            return emulator.run(entry, *case, False, whole, instructions, {}, 256, lazy=lazy)

        # A store entry for the first replaced call writes the byte.
        stored = ((MOCK_TABLE, bytes(4)), (MOCK_STORES, STORE_ENTRY.pack(1, 9, 0, EWRAM)))
        result, error, _ = replay(((EWRAM, 0, 0, 0), 0, stored), False)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        concolic = ConcolicSearch(emulator, replay, instructions, fixture_with_mocks,
                                  successors=whole['successors'],
                                  mock=(MOCK_TABLE, struct.pack('<I', MOCK_PASS) * MOCK_WORDS),
                                  mock_auto=struct.pack('<I', MOCK_AUTO))
        case = ((EWRAM, 0, 0, 0), 0, ())
        _, error, edges = replay(case, False)
        self.assertIsNone(error)
        concolic.observe(case, edges, False)
        concolic.mocking = True
        missing = {(entry + 18, entry + 20)}
        result = None
        for _ in range(64):
            case = concolic.next_case(missing)
            self.assertIsNotNone(case)
            result, error, edges = replay(case, False)
            concolic.observe(case, edges, error)
            if missing <= edges:
                break
        self.assertTrue(missing <= edges)
        self.assertEqual(result[0], 1)

    @unittest.skipUnless(smt.available(), 'Z3 is required')
    def test_z3_covers_a_hash_after_the_search_ends(self):
        # ldr r1, =0x9E3779B1; muls r0, r1; lsrs r0, #16; ldr r2, =0x1234
        # cmp r0, r2; beq one; movs r0, #0; bx lr; one: movs r0, #1; bx lr
        code = struct.pack('<10H', 0x4904, 0x4348, 0x0C00, 0x4A04, 0x4290, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code, struct.pack('<2I', 0x9E3779B1, 0x1234))
        concolic, replay = self.search(rom, base, entry, whole, ((5, 0, 0, 0), 0, ()))
        missing = {(entry + 0x0A, entry + 0x10)}
        for _ in range(1000):
            case = concolic.next_case(missing)
            self.assertIsNotNone(case)
            result, error, edges = replay(case, False)
            concolic.observe(case, edges, error)
            if missing <= edges:
                break
        self.assertEqual(result[0], 1)
        # Only the phase after the search found it.
        self.assertEqual(concolic.exact_cases, 1)

    def test_changes_several_inputs_together(self):
        # ldrh r1, [r0]; ldrh r2, [r0, #2]; orrs r1, r2; movs r2, #1; ands r1, r2
        # cmp r1, #0; beq one; movs r0, #0; bx lr; one: movs r0, #1; bx lr
        code = struct.pack('<11H', 0x8801, 0x8842, 0x4311, 0x2201, 0x4011, 0x2900, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        case = ((EWRAM, 0, 0, 0), 0, ((EWRAM, bytes((1, 0, 1, 0))),))
        concolic, replay = self.search(rom, base, entry, whole, case)
        missing = {(entry + 0x0C, entry + 0x12)}
        found = concolic.next_case(missing)
        self.assertIsNotNone(found)
        result, error, edges = replay(found, False)
        self.assertEqual(result[0], 1)

    def test_solves_rom_table_lookup_by_argument(self):
        # ldr r3, =table; lsls r0, #1; ldrh r0, [r3, r0]; cmp r0, #9; beq one
        # movs r0, #0; bx lr; one: movs r0, #1; bx lr
        code = struct.pack('<10H', 0x4B04, 0x0040, 0x5A18, 0x2809, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770, 0x0000)
        table = 0x08000100 + len(code) + 4
        literals = struct.pack('<I4H', table, 3, 5, 9, 7)
        rom, base, entry, whole = lifted_routine(code, literals)
        concolic, replay = self.search(rom, base, entry, whole, ((0, 0, 0, 0), 0, ()))
        missing = {(entry + 8, entry + 14)}
        case = concolic.next_case(missing)
        self.assertEqual(case[0][0], 2)
        result, error, edges = replay(case, False)
        self.assertEqual(result[0], 1)

    def test_solves_branch_on_odd_halfword_load(self):
        # ldrh r1, [r0]; cmp r1, #0x6c; beq one; movs r0, #0; bx lr; one: movs r0, #1; bx lr
        # with r0 odd, so the ARM7 rotates the aligned halfword right by 8.
        code = struct.pack('<7H', 0x8801, 0x296C, 0xD001, 0x2000, 0x4770, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        case = ((EWRAM + 1, 0, 0, 0), 0, ((EWRAM, bytes(4)),))
        concolic, replay = self.search(rom, base, entry, whole, case)
        missing = {(entry + 4, entry + 10)}
        found = concolic.next_case(missing)
        self.assertIsNotNone(found)
        result, error, edges = replay(found, False)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)

    def test_steers_runs_toward_an_unreached_branch(self):
        # cmp r0, #5; bne out; cmp r1, #7; beq one; movs r0, #0; bx lr
        # one: movs r0, #1; bx lr; out: movs r0, #2; bx lr
        code = struct.pack('<10H', 0x2805, 0xD105, 0x2907, 0xD001, 0x2000, 0x4770,
                           0x2001, 0x4770, 0x2002, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        concolic, replay = self.search(rom, base, entry, whole, ((0, 0, 0, 0), 0, ()))
        missing = {(entry + 6, entry + 12)}
        for _ in range(4):
            case = concolic.next_case(missing)
            self.assertIsNotNone(case)
            result, error, edges = replay(case, False)
            self.assertIsNone(error)
            concolic.observe(case, edges, False)
            if missing <= edges:
                break
        self.assertEqual(result[0], 1)

    def test_steering_leads_the_late_phase_until_it_stalls(self):
        # cmp r0, #5; bne out; cmp r1, #7; beq one; movs r0, #0; bx lr
        # one: movs r0, #1; bx lr; out: movs r0, #2; bx lr
        code = struct.pack('<10H', 0x2805, 0xD105, 0x2907, 0xD001, 0x2000, 0x4770,
                           0x2001, 0x4770, 0x2002, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        concolic, replay = self.search(rom, base, entry, whole, ((0, 0, 0, 0), 0, ()))
        order = []
        for name, mode in (('direct_seeds', 'direct'), ('point_seeds', 'pointers'),
                           ('alias_seeds', 'alias'), ('mock_seeds', 'mock')):
            setattr(concolic, name, lambda *args, mode=mode: order.append(mode) or True)
        concolic.mocking = True
        missing = {(entry + 6, entry + 12)}
        leads = []
        for _ in range(3):
            order.clear()
            concolic.plan(missing)
            leads.append(order[0])
        self.assertEqual(leads, ['direct'] * 3)
        # Cases without a coverage gain make it take turns with the others.
        concolic.generated += STEER_STALL
        leads = []
        for _ in range(4):
            order.clear()
            concolic.plan(missing)
            leads.append(order[0])
        self.assertEqual(sorted(leads), ['alias', 'direct', 'mock', 'pointers'])
        # A gain puts it back in the lead.
        concolic.plan(set())
        order.clear()
        concolic.plan(missing)
        self.assertEqual(order[0], 'direct')

    def test_solves_branch_on_scanline_register(self):
        # ldr r1, =VCOUNT; ldrb r0, [r1]; cmp r0, #0xA0; bhs one
        # movs r0, #0; bx lr; one: movs r0, #1; bx lr
        code = struct.pack('<8H', 0x4904, 0x7808, 0x28A0, 0xD201, 0x2000, 0x4770,
                           0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code, struct.pack('<2I', 0, 0x04000006))
        concolic, replay = self.search(rom, base, entry, whole, ((0, 0, 0, 0), 0, ()))
        missing = {(entry + 6, entry + 12)}
        case = concolic.next_case(missing)
        self.assertIsNotNone(case)
        self.assertEqual(case[2][0][0], 0x04000006)
        self.assertEqual(len(case[2][0][1]), 2)
        result, error, edges = replay(case, False)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)


    def test_scanline_advances_while_a_loop_waits_for_it(self):
        # ldr r1, =VCOUNT; a: ldrb r0, [r1]; cmp r0, #0x9F; beq a
        # b: ldrb r0, [r1]; cmp r0, #0x9F; bne b; movs r0, #1; bx lr
        code = bytes.fromhex('044908789f28fcd008789f28fcd101207047c04606000004')
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        case = ((0, 0, 0, 0), 0, ((0x04000006, bytes((0x9F, 0))),))
        result, error, edges = emulator.run(entry, *case, False, whole, set(whole['instructions']),
                                            {}, 4096)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)


if __name__ == '__main__':
    unittest.main()


class SwappedCompareTest(unittest.TestCase):
    def test_swapped_compare_keeps_known_order(self):
        # cmp r3, r2; bhi out; cmp r2, r3; bhi out; cmp r2, r3; bne out
        # movs r0, #1; out: bx lr
        code = struct.pack('<8H', 0x4293, 0xD804, 0x429A, 0xD802, 0x429A, 0xD100,
                           0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertEqual(whole['branch_outcomes'][entry + 10], (entry + 12,))
        self.assertEqual(set(whole['branch_outcomes'][entry + 6]), {entry + 8, entry + 14})

    def test_branch_facts_survive_other_comparisons_and_joins(self):
        # cmp r3, r2; bhi out; cmp r3, r2; bne join; cmp r1, r0; bhi out
        # join: cmp r2, r3; bhi out; cmp r2, r3; bne out; movs r0, #1; out: bx lr
        code = struct.pack("<12H", 0x4293, 0xD808, 0x4293, 0xD101, 0x4281, 0xD804,
                           0x429A, 0xD802, 0x429A, 0xD100, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertEqual(whole['branch_outcomes'][entry + 18], (entry + 20,))


class ExpressionDepthTest(unittest.TestCase):
    def test_long_chains_become_concrete(self):
        from concolic import MAX_DEPTH, Node, evaluate, leaf, op
        node = leaf(('r', 0), 5)
        for _ in range(5 * MAX_DEPTH):
            node = op('add', node, 1)
        self.assertNotIsInstance(node, Node)
        node = leaf(('r', 0), 5)
        for _ in range(MAX_DEPTH - 1):
            node = op('add', node, 1)
        self.assertEqual(evaluate(node, {('r', 0): 6}, (0, b''), {}), 6 + MAX_DEPTH - 1)


class RangeHullTest(unittest.TestCase):
    def test_disjoint_ranges_join_to_their_hull(self):
        # ldrh r1, [r0]; cmp r2, #0; beq high
        # movs r3, #1; lsls r3, #24; adds r3, r1, r3; b join
        # high: movs r3, #3; lsls r3, #24; adds r3, r1, r3
        # join: cmp r3, #0; beq out; movs r0, #1; out: bx lr
        code = struct.pack('<14H', 0x8801, 0x2A00, 0xD003, 0x2301, 0x061B, 0x18CB, 0xE002,
                           0x2303, 0x061B, 0x18CB, 0x2B00, 0xD000, 0x2001, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertEqual(whole['branch_outcomes'][entry + 0x16], (entry + 0x18,))


class ReturnConstantsTest(unittest.TestCase):
    def test_callee_return_constants_rule_out_caller_branch(self):
        # push {lr}; bl callee; cmp r0, #1; beq out; cmp r0, #0; bne out
        # movs r0, #2; movs r0, #3; out: pop {pc}
        # callee: cmp r0, #0; beq zero; movs r0, #1; bx lr; zero: movs r0, #0; bx lr
        code = struct.pack('<16H', 0xB500, 0xF000, 0xF807, 0x2801, 0xD003, 0x2800, 0xD101,
                           0x2002, 0x2003, 0xBD00, 0x2800, 0xD001, 0x2001, 0x4770, 0x2000, 0x4770)
        rom = bytes(0x100) + code
        lifter = ControlFlowLifter(rom, 0x08000000)
        entry = 0x08000100
        self.assertEqual(lifter.return_constants(entry + 0x14), frozenset({0, 1}))
        whole = lifter.lift(entry, 0x14)
        self.assertEqual(whole['branch_outcomes'][entry + 0x0C], (entry + 0x0E,))

    def test_returned_register_value_is_unknown(self):
        # callee: adds r0, r1, #0; bx lr
        code = struct.pack('<2H', 0x1C08, 0x4770)
        lifter = ControlFlowLifter(bytes(0x100) + code, 0x08000000)
        self.assertIsNone(lifter.return_constants(0x08000100))


class StretchTest(unittest.TestCase):
    def test_small_change_to_one_input_is_scaled(self):
        from types import SimpleNamespace
        from concolic import stretched
        tracer = SimpleNamespace(base={('r', 0): 0, 0x02001000: 3, 0x02001001: 0},
                                 loads={0x02001000: 2})
        envs = stretched({0x02001000: 4, 0x02001001: 0}, tracer)
        self.assertEqual([env[0x02001000] | env[0x02001001] << 8 for env in envs], [11, 67])
        self.assertEqual(stretched({0x02001000: 200}, tracer), [])


@unittest.skipIf(uc is None, 'Unicorn is required')
class CallRepairTest(unittest.TestCase):
    def test_invalid_callback_word_is_replaced_by_safe_function(self):
        # push {lr}; ldr r1, [r0]; bl thunk; pop {pc}; thunk: bx r1
        # safe: movs r0, #0; bx lr
        from verify_lift import find_safe_callbacks
        code = struct.pack('<9H', 0xB500, 0x6801, 0xF000, 0xF802, 0xBD00, 0x0000,
                           0x4708, 0x2000, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])

        def replay(case, lazy):
            return emulator.run(entry, *case, False, whole, instructions, {}, 256, lazy=lazy)

        callbacks = find_safe_callbacks(rom, base)
        concolic = ConcolicSearch(emulator, replay, instructions, fixture_in_ram,
                                  callbacks=callbacks)
        case = ((EWRAM, 0, 0, 0), 0, ())
        _, error, edges = replay(case, False)
        self.assertIsNotNone(error)
        concolic.observe(case, edges, False, error)
        repaired = concolic.next_case({(entry, entry + 2)})
        self.assertIsNotNone(repaired)
        _, error, _ = replay(repaired, False)
        self.assertIsNone(error)


@unittest.skipIf(uc is None, 'Unicorn is required')
class ReturnAddressTraceTest(unittest.TestCase):
    def test_stored_return_address_is_named_by_call(self):
        # push {r4, lr}; adds r4, r0, #0; bl callee; str r0, [r4]; pop {r4, pc}
        # callee: push {lr}; pop {r0}; bx r0
        code = struct.pack('<9H', 0xB510, 0x1C04, 0xF000, 0xF802, 0x6020, 0xBD10,
                           0xB500, 0xBC01, 0x4700)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])
        result, error, _ = emulator.run(entry, (EWRAM, 0, 0, 0), 0, (), False, whole,
                                        instructions, {}, 256)
        self.assertIsNone(error)
        self.assertIn(('write', EWRAM, 4, ('return-address', 0)), result[1])


@unittest.skipIf(uc is None, 'Unicorn is required')
class Arm7AlignmentTest(unittest.TestCase):
    def test_unaligned_loads_rotate_as_on_arm7(self):
        # ldr r0, [r0]; ldrh r1, [r1]; adds r0, r0, r1; bx lr
        code = struct.pack('<4H', 0x6800, 0x8809, 0x1840, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        memory = ((EWRAM, bytes((0x11, 0x22, 0x33, 0x44))),)
        result, error, _ = emulator.run(entry, (EWRAM + 1, EWRAM + 3, 0, 0), 0, memory, False,
                                        whole, set(whole['instructions']), {}, 256)
        self.assertIsNone(error)
        # 0x44332211 rotated by 8, plus 0x4433 rotated by 8.
        self.assertEqual(result[0], (0x11443322 + 0x33000044) & 0xFFFFFFFF)

    def test_odd_halfword_load_is_flagged(self):
        # ldrh r0, [r0]; bx lr
        code = struct.pack('<2H', 0x8800, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        emulator = Emulator(rom, base)
        memory = ((EWRAM, bytes((0x11, 0x22, 0x33, 0x44))),)
        emulator.odd_halfword_load = False
        result, error, _ = emulator.run(entry, (EWRAM + 1, 0, 0, 0), 0, memory, False,
                                        whole, set(whole['instructions']), {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0x11000022)
        self.assertTrue(emulator.odd_halfword_load)


class TableTargetTest(unittest.TestCase):
    def test_skipped_entries_give_way_to_farther_ones(self):
        from concolic import TABLE_TARGETS, Node, leaf, other_table_targets
        base = 0x08000000
        # A table of 12 distinct handler pointers at base + 0x100.
        table = b''.join(((base + 0x1000 + 0x10 * i) | 1).to_bytes(4, 'little')
                         for i in range(12))
        data = (bytes(0x100) + table).ljust(0x1200, b'\0')
        index = leaf(EWRAM, 0)
        node = Node('rload', Node('add', index, base + 0x100, base + 0x100, index.sup),
                    (4, False), base + 0x1001, index.sup)
        rom = (base, data)
        first = other_table_targets(rom, node, base + 0x1000)
        self.assertEqual(len(first), TABLE_TARGETS)
        second = other_table_targets(rom, node, base + 0x1000, skip=set(first))
        self.assertTrue(second)
        self.assertFalse(set(first) & set(second))
        everything = set(first) | set(second)
        while second:
            second = other_table_targets(rom, node, base + 0x1000, skip=everything)
            everything |= set(second)
        self.assertEqual(len(everything), 11)


class SavedInputCalleeTest(unittest.TestCase):
    def test_callee_reading_a_saved_register_is_found(self):
        # push {lr}; bl callee; pop {pc}; nop
        # callee: push {r4, r5, lr}; mov r7, r8; push {r7}; strh r5, [r0];
        #         pop {r7}; mov r8, r7; pop {r4, r5, pc}
        code = struct.pack('<14H', 0xB500, 0xF000, 0xF802, 0xBD00, 0x46C0,
                           0xB530, 0x4647, 0xB480, 0x8005, 0xBC80, 0x46B8, 0xBD30,
                           0x46C0, 0x46C0)
        rom, base, entry, whole = lifted_routine(code)
        self.assertEqual(whole['saved_input_callees'], {entry + 10: ('r5',)})

    def test_call_before_first_difference(self):
        from verify_lift import called_before_difference
        call = ('call', 0x100, (0,))
        self.assertTrue(called_before_difference(
            [call, ('write', 4, 2, 1)], [call, ('write', 4, 2, 2)], {0x100: ('r5',)}))
        self.assertFalse(called_before_difference(
            [('write', 4, 2, 1), call], [('write', 4, 2, 2), call], {0x100: ('r5',)}))
        self.assertFalse(called_before_difference(
            [call, ('write', 4, 2, 1)], [call, ('write', 4, 2, 2)], {}))


@unittest.skipIf(uc is None, 'Unicorn is required')
class MockedCalleeTest(unittest.TestCase):
    def test_mock_table_supplies_callee_result(self):
        from verify_lift import MOCK_TABLE
        # push {lr}; bl callee; pop {pc}; nop; callee: movs r0, #5; bx lr
        code = struct.pack('<7H', 0xB500, 0xF000, 0xF802, 0xBD00, 0x46C0, 0x2005, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertIn(entry + 10, whole['call_effects'])
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])
        result, error, _ = emulator.run(entry, (0, 0, 0, 0), 0, (), False, whole,
                                        instructions, {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 5)
        memory = ((MOCK_TABLE, (7).to_bytes(4, 'little')),)
        result, error, _ = emulator.run(entry, (0, 0, 0, 0), 0, memory, False, whole,
                                        instructions, {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 7)
        self.assertEqual(emulator.mock_targets, {entry + 10})


@unittest.skipIf(uc is None, 'Unicorn is required')
class RawSummaryCalleeTest(unittest.TestCase):
    def test_callee_reading_a_saved_register_can_be_replaced(self):
        # push {r5, lr}; bl callee; pop {r5, pc}; callee: strh r5, [r0]; movs r0, #2; bx lr
        # The callee stores the caller's r5, which C cannot pass on, but a
        # verifier may still replace it with a chosen result.
        code = struct.pack('<7H', 0xB520, 0xF000, 0xF801, 0xBD20, 0x8005, 0x2002, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertIn(entry + 8, whole['call_effects'])


class MockTableWordTest(unittest.TestCase):
    def test_automatic_word_runs_only_approximate_callees(self):
        from verify_lift import MOCK_AUTO, MOCK_PASS, MOCK_TABLE
        # push {r5, lr}; bl raw; bl plain; pop {r5, pc}
        # raw: strh r5, [r0]; movs r0, #2; bx lr; plain: adds r0, #5; bx lr
        code = struct.pack('<11H', 0xB520, 0xF000, 0xF803, 0xF000, 0xF804, 0xBD20,
                           0x8005, 0x2002, 0x4770, 0x3005, 0x4770)
        rom, base, entry, whole = lifted_routine(code)
        self.assertEqual(whole['approximate_callees'], [entry + 12])
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])

        def run(*words):
            memory = ((MOCK_TABLE, struct.pack('<%dI' % len(words), *words)),
                      (EWRAM, bytes(4)))
            result, error, _ = emulator.run(entry, (EWRAM, 0, 0, 0), 0, memory, False, whole,
                                            instructions, {}, 256)
            self.assertIsNone(error)
            return result[0], emulator.mock_targets

        # The raw callee runs and returns 2; the other one returns zero.
        self.assertEqual(run(MOCK_AUTO, MOCK_AUTO), (0, {entry + 18}))
        # Both run: 2 + 5.
        self.assertEqual(run(MOCK_PASS, MOCK_PASS), (7, set()))
        self.assertEqual(run(MOCK_PASS, 9), (9, {entry + 18}))


class MockedStackArgumentCalleeTest(unittest.TestCase):
    def test_callee_with_stack_argument_can_be_mocked(self):
        from verify_lift import MOCK_TABLE
        # push {lr}; sub sp, #4; movs r3, #9; str r3, [sp]; bl callee
        # add sp, #4; pop {pc}; callee: movs r0, #5; bx lr
        code = struct.pack('<10H', 0xB500, 0xB081, 0x2309, 0x9300, 0xF000, 0xF802,
                           0xB001, 0xBD00, 0x2005, 0x4770)
        base = 0x08000000
        entry = base + 0x100
        rom = bytes(0x100) + code
        callee = entry + 16
        whole = ControlFlowLifter(rom, base, stack_args={callee: 1},
                                  stack_call_widths={callee: (4,)}).lift(entry, len(code))
        self.assertIn(callee, whole['call_effects'])
        emulator = Emulator(rom, base)
        memory = ((MOCK_TABLE, (7).to_bytes(4, 'little')),)
        result, error, _ = emulator.run(entry, (0, 0, 0, 0), 0, memory, False, whole,
                                        set(whole['instructions']), {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 7)
        # The stack argument is still part of the recorded call.
        self.assertIn(('call', callee, (9,)), result[1])


@unittest.skipIf(uc is None, 'Unicorn is required')
class MockedIndirectCallTest(unittest.TestCase):
    def test_mock_table_supplies_result_of_a_call_through_a_register(self):
        from verify_lift import MOCK_TABLE
        # push {lr}; bl thunk; pop {r1}; bx r1 -- thunk: bx r3 -- callee: movs r0, #5; bx lr
        base, entry, thunk, callee = 0x08000000, 0x100, 0x200, 0x300
        offset = thunk - (entry + 2 + 4)
        bl = struct.pack('<2H', 0xF000 | ((offset >> 12) & 0x7FF), 0xF800 | ((offset >> 1) & 0x7FF))
        rom = bytearray(0x400)
        rom[entry:entry + 8] = struct.pack('<H', 0xB500) + bl + struct.pack('<2H', 0xBC02, 0x4708)
        rom[thunk:thunk + 4] = struct.pack('<2H', 0x4718, 0)
        rom[callee:callee + 4] = struct.pack('<2H', 0x2005, 0x4770)
        rom = bytes(rom)
        whole = ControlFlowLifter(rom, base).lift(base + entry, max_size=0x20)
        self.assertEqual(whole['indirect_sites'], {base + entry + 2: (3, 4)})
        emulator = Emulator(rom, base)
        instructions = set(whole['instructions'])
        args = (0, 0, 0, base + callee + 1)
        result, error, _ = emulator.run(base + entry, args, 0, (), False, whole,
                                        instructions, {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 5)
        memory = ((MOCK_TABLE, (7).to_bytes(4, 'little')),)
        result, error, _ = emulator.run(base + entry, args, 0, memory, False, whole,
                                        instructions, {}, 256)
        self.assertIsNone(error)
        self.assertEqual(result[0], 7)
        # The routine actually called, without the Thumb bit, is what the
        # coverage then depends on.
        self.assertEqual(emulator.mock_targets, {base + callee})
