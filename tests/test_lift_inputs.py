import struct
import unittest

from lift_cfg import ControlFlowLifter
from verify_lift import EWRAM, Emulator, PairedLoad, comparison_inputs, uc
from lift_inputs import InputSearch, initial_reads


class ComparisonInputsTest(unittest.TestCase):
    def test_comparison_inputs_use_reachable_values_around_shifted_threshold(self):
        operations = (('add', 7), ('lsls', 24))
        self.assertEqual(comparison_inputs(7, 1, False, operations), (b'\0', b'\xff', b'\x01'))
        self.assertEqual(comparison_inputs(8, 1, False, operations), (b'\0', b'\x01'))
        self.assertEqual(comparison_inputs(8, 1, False, operations, deltas=(0,)), ())
        self.assertEqual(comparison_inputs(0, 1, False, (('lsls', 1),)), (b'\0', b'\x01'))

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_comparison_fixture_uses_ram_source_preserved_at_join(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; cmp r1, #0; beq other; movs r3, #1; b join
        # other: movs r3, #2; join: cmp r2, #147; beq equal
        # movs r0, #0; bx lr; equal: movs r0, #1; bx lr
        code = struct.pack('<12H', 0x7802, 0x2900, 0xD001, 0x2301, 0xE000, 0x2302,
                           0x2A93, 0xD001, 0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 32)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 14, entry + 20)}
        fixture = search.next_comparison(missing, search.comparisons)
        self.assertEqual(fixture[2], ((EWRAM, b'\x93'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 32)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

        # A write to r2 on either incoming path invalidates the shared origin.
        overwrite = rom[:0x10A] + struct.pack('<H', 0x2202) + rom[0x10C:]
        changed = ControlFlowLifter(overwrite, base).lift(entry, len(code))
        self.assertNotIn(entry, changed['compare_loads'])

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_comparison_fixture_traces_a_reloaded_byte_to_initial_ram(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrh r2, [r0]; lsrs r2, r2, #8; subs r2, #1; adds r3, r0, #4
        # strb r2, [r3]; strh r1, [r0, #2]; movs r1, #0; ldrsb r2, [r3, r1]
        # cmp r2, #65; beq equal; movs r0, #0; bx lr; equal: movs r0, #1; bx lr
        code = struct.pack('<14H', 0x8802, 0x0A12, 0x3A01, 0x1D03,
                           0x701A, 0x8041, 0x2100, 0x565A, 0x2A41, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 32)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 18, entry + 24)}
        fixture = search.next_comparison(missing, search.comparisons)
        self.assertEqual(fixture[2], ((EWRAM, b'\x00\x42'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 32)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

        # A second store to the byte replaces its original source.
        overwrite = rom[:0x10A] + struct.pack('<H', 0x7101) + rom[0x10C:]
        changed = ControlFlowLifter(overwrite, base).lift(entry, len(code))
        self.assertNotIn(entry, changed['compare_loads'])

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_bit_test_fixture_preserves_an_earlier_branch(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; cmp r2, #128; blo fail; movs r3, #4; tst r2, r3
        # beq fail; movs r0, #1; bx lr; fail: movs r0, #0; bx lr
        code = struct.pack('<10H', 0x7802, 0x2A80, 0xD303, 0x2304, 0x421A,
                           0xD001, 0x2001, 0x4770, 0x2000, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ((EWRAM, b'\x80'),))
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 10, entry + 12)}
        fixture = search.next_bit_test(missing)
        self.assertEqual(fixture[2], ((EWRAM, b'\x84'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_alternate_bit_test_fixture_uses_a_second_ram_location(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; movs r3, #4; tst r2, r3; beq clear
        # movs r0, #1; bx lr; clear: movs r0, #0; bx lr
        code = struct.pack('<8H', 0x7802, 0x2304, 0x421A, 0xD001,
                           0x2001, 0x4770, 0x2000, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        cases = [((address, 0, 0, 0), 0, ((address, data),))
                 for address, data in ((EWRAM, b'\x80'), (EWRAM + 1, b'\x88'))]
        search = InputSearch(cases, whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        for case in cases:
            result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
            self.assertIsNone(error)
            self.assertEqual(result[0], 0)
            search.observe(emulator, case, edges, error)

        missing = {(entry + 6, entry + 8)}
        fixture = search.next_alternate_comparison(missing)
        self.assertEqual(fixture[2], ((EWRAM + 1, b'\x8c'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_bit_test_fixture_matches_a_nonzero_shifted_mask(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; lsls r2, r2, #1; movs r3, #12; ands r2, r3
        # cmp r2, #8; bne fail; movs r0, #1; bx lr; fail: movs r0, #0; bx lr
        code = struct.pack('<10H', 0x7802, 0x0052, 0x230C, 0x401A, 0x2A08,
                           0xD101, 0x2001, 0x4770, 0x2000, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ((EWRAM, b'\x86'),))
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 10, entry + 12)}
        fixture = search.next_bit_test(missing)
        self.assertEqual(fixture[2], ((EWRAM, b'\x84'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_shift_sign_flag_guides_bit_test_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; lsls r2, r2, #26; bmi negative
        # movs r0, #0; bx lr; negative: movs r0, #1; bx lr
        code = struct.pack('<7H', 0x7802, 0x0692, 0xD401, 0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ((EWRAM, b'\x81'),))
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 4, entry + 10)}
        fixture = search.next_bit_test(missing)
        self.assertEqual(fixture[2], ((EWRAM, b'\xa1'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_shifted_argument_guides_uncovered_branch(self):
        base = 0x08000000
        entry = base + 0x100
        # lsrs r2, r0, #8; cmp r2, #84; beq equal
        # movs r0, #0; bx lr; equal: movs r0, #1; bx lr
        code = struct.pack('<7H', 0x0A02, 0x2A54, 0xD001, 0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((84, EWRAM, 7, 9), 0, ((EWRAM, b'\x01'),))
        search = InputSearch([case], whole['constants'], whole['compare_loads'],
                             argument_inputs=whole['argument_inputs'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 4, entry + 10)}
        fixture = search.next_case(missing, True)
        self.assertEqual(fixture, ((84 << 8, EWRAM, 7, 9), *case[1:]))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_negated_threshold_guides_signed_load_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrsh r2, [r0, r1]; movs r3, #48; rsbs r3, r3, #0; cmp r2, r3
        # blt lower; movs r0, #0; bx lr; lower: movs r0, #1; bx lr
        code = struct.pack('<9H', 0x5E42, 0x2330, 0x425B, 0x429A, 0xDB01,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 8, entry + 14)}
        fixtures = [search.next_comparison(missing, search.comparisons) for _ in range(3)]
        fixture = next(case for case in fixtures if case[2] == ((EWRAM, b'\xcf\xff'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_ram_operands_drive_an_uncovered_branch(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; ldrb r3, [r1]; cmp r2, r3 (or subs r2, r2, r3); bhi higher
        # movs r0, #0; bx lr; higher: movs r0, #1; bx lr
        for compare in (0x429A, 0x1AD2):
            with self.subTest(compare=hex(compare)):
                code = struct.pack('<8H', 0x7802, 0x780B, compare, 0xD801,
                                   0x2000, 0x4770, 0x2001, 0x4770)
                rom = bytes(0x100) + code
                whole = ControlFlowLifter(rom, base).lift(entry, len(code))
                emulator = Emulator(rom, base)
                case = ((EWRAM, EWRAM + 1, 0, 0), 0, ())
                search = InputSearch([case], whole['constants'], whole['compare_loads'])
                instructions = set(whole['instructions'])
                result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
                self.assertIsNone(error)
                self.assertEqual(result[0], 0)
                search.observe(emulator, case, edges, error)

                missing = {(entry + 6, entry + 12)}
                fixture = search.next_comparison(missing, search.comparisons)
                self.assertIsNotNone(fixture)
                result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
                self.assertIsNone(error)
                self.assertEqual(result[0], 1)
                self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_alternate_peer_value_guides_comparison_on_the_same_path(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; ldrb r3, [r1]; cmp r2, r3; bhi higher
        # movs r0, #0; bx lr; higher: movs r0, #1; bx lr
        code = struct.pack('<8H', 0x7802, 0x780B, 0x429A, 0xD801,
                           0x2000, 0x4770, 0x2001, 0x4770)
        table = entry + len(code)
        rom = bytes(0x100) + code + b'\xff\x02'
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        cases = [((EWRAM, table + offset, 0, 0), 0, ()) for offset in (0, 1)]
        search = InputSearch(cases, whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        for case in cases:
            result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
            self.assertIsNone(error)
            self.assertEqual(result[0], 0)
            search.observe(emulator, case, edges, error)

        missing = {(entry + 6, entry + 12)}
        fixtures = [search.next_alternate_comparison(missing) for _ in range(3)]
        fixture = next(case for case in fixtures if case and case[2] == ((EWRAM, b'\x03'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    def test_aliases_and_pairs_without_initial_ram_do_not_seed_fixtures(self):
        left = ((1, PairedLoad(0, False), False),), b'\x01'
        right = ((1, PairedLoad(1, False), False),), b'\x01'
        scenarios = [
            ([('read', EWRAM, 1), ('read', EWRAM, 1)], {0: left, 1: right}),
            ([('write', EWRAM, 2, 0x101), ('read', EWRAM, 1), ('read', EWRAM + 1, 1)],
             {1: left, 2: right}),
        ]
        for trace, comparisons in scenarios:
            with self.subTest(trace=trace):
                _, proposals, _ = initial_reads(trace, lambda addr, size: False, comparisons, {}, {})
                self.assertEqual(proposals, ())

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_written_ram_peer_guides_initial_ram_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; strb r3, [r1]; ldrb r3, [r1]; cmp r2, r3; beq equal
        # movs r0, #0; bx lr; equal: movs r0, #1; bx lr
        code = struct.pack('<9H', 0x7802, 0x700B, 0x780B, 0x429A, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, EWRAM + 1, 0, 77), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 8, entry + 14)}
        fixture = next(fixture for _ in range(3)
                       if (fixture := search.next_comparison(missing, search.comparisons))
                       and fixture[2] == ((EWRAM, b'\x4d'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_observed_register_guides_ram_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; muls r1, r3, r1; cmp r2, r1; beq equal
        # movs r0, #0; bx lr; equal: movs r0, #1; bx lr
        code = struct.pack('<8H', 0x7802, 0x4359, 0x428A, 0xD001,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 7, 0, 11), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 6, entry + 12)}
        fixtures = [search.next_comparison(missing, search.comparisons) for _ in range(3)]
        fixture = next(fixture for fixture in fixtures if fixture[2] == ((EWRAM, b'\x4d'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_jump_table_index_guides_ram_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r0, [r0]; cmp r0, #3; bhi default; lsls r0, r0, #2
        # ldr r1, [pc, #16]; adds r0, r0, r1; ldr r0, [r0]; mov pc, r0
        # Return zero for indices 0, 1, 3, one for index 2, and two for default.
        code = struct.pack('<14H5I', 0x7800, 0x2803, 0xD808, 0x0080,
                           0x4904, 0x1840, 0x6800, 0x4687, 0x2000, 0x4770,
                           0x2001, 0x4770, 0x2002, 0x4770,
                           entry + 32, entry + 16, entry + 16, entry + 20, entry + 16)
        rom = bytes(0x100) + code
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, 0, 0, 0), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        self.assertIsNone(search.next_dispatch({(entry + 4, entry + 24)}))
        missing = {(entry + 14, entry + 20)}
        fixture = search.next_dispatch(missing)
        self.assertIsNotNone(fixture)
        self.assertEqual(fixture[2], ((EWRAM, b'\x02'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_rom_operand_guides_ram_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r2, [r0]; ldrb r3, [r1]; cmp r2, r3; bne different
        # movs r0, #0; bx lr; different: movs r0, #1; bx lr
        code = struct.pack('<8H', 0x7802, 0x780B, 0x429A, 0xD101,
                           0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code + b'\x56'
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, entry + len(code), 0, 0), 0, ((EWRAM, b'\x56'),))
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 6, entry + 12)}
        fixture = search.next_comparison(missing, search.comparisons)
        self.assertIsNotNone(fixture)
        self.assertEqual(fixture[2], ((EWRAM, b'\x55'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        self.assertTrue(missing <= edges)

    @unittest.skipIf(uc is None, 'Unicorn is required')
    def test_scaled_rom_byte_and_adjusted_ram_word_guide_fixture(self):
        base = 0x08000000
        entry = base + 0x100
        # ldrb r3, [r1]; lsls r3, r3, #8; ldr r2, [r0]; movs r1, #128
        # lsls r1, r1, #5; adds r2, r2, r1; cmp r2, r3; blt lower
        # movs r0, #0; bx lr; lower: movs r0, #1; bx lr
        code = struct.pack('<12H', 0x780B, 0x021B, 0x6802, 0x2180, 0x0149, 0x1852,
                           0x429A, 0xDB01, 0x2000, 0x4770, 0x2001, 0x4770)
        rom = bytes(0x100) + code + b'\x12'
        whole = ControlFlowLifter(rom, base).lift(entry, len(code))
        emulator = Emulator(rom, base)
        case = ((EWRAM, entry + len(code), 0, 0), 0, ())
        search = InputSearch([case], whole['constants'], whole['compare_loads'])
        instructions = set(whole['instructions'])
        result, error, edges = emulator.run(entry, *case, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 1)
        search.observe(emulator, case, edges, error)

        missing = {(entry + 14, entry + 16)}
        fixture = search.next_comparison(missing, search.comparisons)
        self.assertIsNotNone(fixture)
        self.assertEqual(fixture[2], ((EWRAM, b'\x00\x02\x00\x00'),))
        result, error, edges = emulator.run(entry, *fixture, False, whole, instructions, {}, 16)
        self.assertIsNone(error)
        self.assertEqual(result[0], 0)
        self.assertTrue(missing <= edges)
