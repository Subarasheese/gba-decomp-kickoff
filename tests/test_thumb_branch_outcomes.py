import struct
import unittest

from lift_cfg import CONDITION_FLAGS, ControlFlowLifter


BASE = 0x08000000
ENTRY = BASE + 0x100


class ThumbBranchOutcomesTest(unittest.TestCase):
    def outcomes(self, words, *, pointer=BASE + 0x200):
        rom = bytearray(0x204)
        struct.pack_into(f'<{len(words)}H', rom, 0x100, *words)
        struct.pack_into('<I', rom, 0x120, pointer)
        struct.pack_into('<H', rom, 0x200, 1)
        lifter = ControlFlowLifter(bytes(rom), BASE)
        graph, _, _ = lifter.decode(ENTRY, 2 * len(words))
        branches = {pc: step.successors for pc, step in graph.items()
                    if step.insn.mnemonic in CONDITION_FLAGS}
        return lifter.branch_outcomes(ENTRY, graph, branches)

    def test_rom_selector(self):
        # ldr r3, [pc, #28]; ldrh r3, [r3]; lsls r3, r3, #1
        # cmp r3, #0; beq end; bx lr; end: bx lr
        words = (0x4B07, 0x881B, 0x005B, 0x2B00, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 8], (ENTRY + 10,))

    def test_ram_selector_is_unknown(self):
        words = (0x4B07, 0x881B, 0x005B, 0x2B00, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words, pointer=0x02000000)[ENTRY + 8],
                         (ENTRY + 12, ENTRY + 10))

    def test_unaligned_rom_selector_is_unknown(self):
        words = (0x4B07, 0x881B, 0x005B, 0x2B00, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words, pointer=BASE + 0x201)[ENTRY + 8],
                         (ENTRY + 12, ENTRY + 10))

    def test_register_shift_uses_low_byte(self):
        # Set r1 to 256, then shift r0 by the low byte of r1.
        words = (0x2001, 0x2101, 0x0209, 0x4088, 0x2801, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 14,))

    def test_register_values_join_at_control_flow_merge(self):
        # Two predecessors set r1 to 0 or 1 before comparing it at the join.
        words = (0x2800, 0xD001, 0x2101, 0xE000, 0x2100, 0x2900,
                 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 12], (ENTRY + 16, ENTRY + 14))

    def test_loop_back_edge_reopens_exit(self):
        # r1 is initially zero. The back edge follows an increment of r1.
        words = (0x2100, 0x2900, 0xD102, 0x3101, 0xE7FB, 0x46C0, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 12, ENTRY + 6))

    def test_guarded_loop_preserves_counter_bounds(self):
        # The back edge feeds only r1=1 or r1=2 into the loop header.
        # An increment to 3 follows the fallthrough to the return.
        words = (0x2100, 0x2902, 0xD803, 0x3101, 0x2902, 0xD9FA, 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 4], (ENTRY + 6,))
        self.assertEqual(outcomes[ENTRY + 10], (ENTRY + 2, ENTRY + 12))

    def test_equality_edge_bounds_an_unknown_register(self):
        # Only r0=7 reaches the second comparison, so its bne cannot be taken.
        words = (0x2807, 0xD000, 0x4770, 0x2807, 0xD100, 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 2], (ENTRY + 6, ENTRY + 4))
        self.assertEqual(outcomes[ENTRY + 8], (ENTRY + 10,))

    def test_calls_invalidate_known_registers(self):
        # movs r1, #0; bl callee; cmp r1, #0; beq exit; bx lr; exit: bx lr
        words = (0x2100, 0xF000, 0xF80D, 0x2900, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 8], (ENTRY + 12, ENTRY + 10))

    def test_byte_range_restricts_successive_comparisons(self):
        # A byte reaching the final CMP is neither above one nor equal to one.
        words = (0x7800, 0x2801, 0xD804, 0x2801, 0xD002, 0x2800, 0xD100,
                 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 4], (ENTRY + 16, ENTRY + 6))
        self.assertEqual(outcomes[ENTRY + 12], (ENTRY + 14,))

    def test_repeated_cmp_preserves_excluded_value(self):
        # The first BEQ excludes 1. A repeated CMP followed by BGT
        # excludes 2..255, leaving only 0 for the final test.
        words = (0x7800, 0x2801, 0xD004, 0x2801, 0xDC02, 0x2800, 0xD100,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 12], (ENTRY + 14,))

    def test_write_clears_repeated_cmp_flags(self):
        # The second CMP executes after MOVS sets r0 to 1 on the fallthrough.
        words = (0x7800, 0x2801, 0xD003, 0x2001, 0x2801, 0xD000,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 14,))

    def test_flag_neutral_write_preserves_comparison_of_unchanged_operands(self):
        # ldrb r0, [r0]; cmp r0, #127; beq end; mov r8, r1
        # cmp r0, #127; beq end; bx lr; end: bx lr
        words = (0x7800, 0x287F, 0xD003, 0x4688, 0x287F, 0xD000,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 12,))

    def test_flag_neutral_write_to_compared_register_invalidates_comparison(self):
        # MOV r0, r1 changes the next comparison without changing the flags.
        words = (0x7800, 0x287F, 0xD003, 0x4608, 0x287F, 0xD000,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 14, ENTRY + 12))

    def test_halfword_range_as_right_operand(self):
        # Zero minus an unsigned halfword is either zero or negative.
        words = (0x8800, 0x2100, 0x4281, 0xDC00, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 8,))

    def test_byte_add_keeps_lower_bound(self):
        # ldrb r0, [r0]; adds r0, #1; cmp r0, #0; beq end
        words = (0x7800, 0x3001, 0x2800, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 8,))

    def test_branch_uses_zero_flag_from_add(self):
        # ldrb r0, [r0]; adds r0, #1; beq end
        words = (0x7800, 0x3001, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 6,))

    def test_subtract_flags_use_operands_before_destination_write(self):
        # ldrb r0, [r0]; subs r0, r0, #1; bvs end
        words = (0x7800, 0x1E40, 0xD600, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 6,))

    def test_subtract_with_borrow_sets_unsigned_lower(self):
        # movs r0, #0; subs r0, #1; blo end
        words = (0x2000, 0x3801, 0xD300, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 8,))

    def test_branch_uses_zero_flag_from_move(self):
        # movs r1, #0; bne end
        words = (0x2100, 0xD100, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 2], (ENTRY + 4,))

    def test_test_bit_preserves_carry_and_registers(self):
        # cmp r0, #0; movs r1, #1; tst r0, r1; blo end
        # cmp r1, #1; bne end; bx lr; end: bx lr
        words = (0x2800, 0x2101, 0x4208, 0xD303, 0x2901, 0xD101,
                 0x4770, 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 6], (ENTRY + 8,))
        self.assertEqual(outcomes[ENTRY + 10], (ENTRY + 12,))

    def test_masked_test_cannot_set_negative_flag(self):
        # movs r1, #1; tst r0, r1; bmi end; beq end
        words = (0x2101, 0x4208, 0xD401, 0xD000, 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 4], (ENTRY + 6,))
        self.assertEqual(outcomes[ENTRY + 6], (ENTRY + 10, ENTRY + 8))

    def test_halfword_right_shift_fits_in_byte(self):
        # ldrh r0, [r0]; lsrs r0, r0, #8; cmp r0, #255; bhi end
        words = (0x8800, 0x0A00, 0x28FF, 0xD800, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 8,))

    def test_arithmetic_right_shift_of_halfword_stays_nonnegative(self):
        # ldrh r0, [r0]; asrs r0, r0, #8; bmi end
        words = (0x8800, 0x1200, 0xD400, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 6,))

    def test_arithmetic_right_shift_by_32_extends_sign(self):
        # movs r0, #1; lsls r0, #31; asrs r0, r0, #32; bpl end
        words = (0x2001, 0x07C0, 0x1000, 0xD500, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 8,))

    def test_arithmetic_register_shift_uses_low_byte(self):
        # Set r1 to 256. ASRS leaves the word in r0 unchanged.
        words = (0x2001, 0x2101, 0x0209, 0x4108, 0x2801, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 14,))

    def test_unknown_word_right_shift_fits_in_byte(self):
        # lsrs r0, r0, #24; cmp r0, #255; bhi end
        words = (0x0E00, 0x28FF, 0xD800, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 4], (ENTRY + 6,))

    def test_masked_word_cannot_produce_a_cleared_bit(self):
        # movs r1, #5; ands r0, r1; cmp r0, #2; beq end
        words = (0x2105, 0x4008, 0x2802, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 8,))
        words = (0x2105, 0x4008, 0x2804, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 10, ENTRY + 8))

    def test_unsigned_comparison_bounds_an_unknown_word(self):
        # A 32-bit input reaches the second comparison only if it is <= 7.
        words = (0x2807, 0xD803, 0x2808, 0xD200, 0x4770, 0x4770, 0x4770)
        outcomes = self.outcomes(words)
        self.assertEqual(outcomes[ENTRY + 2], (ENTRY + 12, ENTRY + 4))
        self.assertEqual(outcomes[ENTRY + 6], (ENTRY + 8,))

    def test_comparison_bounds_original_register_after_copy(self):
        # Compare a low-register copy of ip, then read ip again.
        words = (0x4661, 0x291F, 0xD803, 0x4661, 0x2920, 0xD200,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 10], (ENTRY + 12,))

    def test_zero_add_and_subtract_copy_register_bounds(self):
        # adds/subs r1, r0, #0; cmp r1, #31; bhi end
        # cmp r0, #32; bhs end; bx lr; end: bx lr
        for instruction in (0x1C01, 0x1E01):
            with self.subTest(instruction=hex(instruction)):
                words = (instruction, 0x291F, 0xD802, 0x2820, 0xD200, 0x4770, 0x4770)
                self.assertEqual(self.outcomes(words)[ENTRY + 8], (ENTRY + 10,))

    def test_overwritten_copy_does_not_bound_original_register(self):
        # Overwrite r1 before comparing it. The guard now bounds r0.
        words = (0x4661, 0x4601, 0x291F, 0xD803, 0x4661, 0x2920,
                 0xD200, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 12], (ENTRY + 16, ENTRY + 14))

    def test_copy_is_only_retained_if_it_holds_on_both_paths(self):
        # One path copies ip into r1. The other path keeps the input r1.
        words = (0x2800, 0xD000, 0x4661, 0x291F, 0xD803, 0x4661,
                 0x2920, 0xD200, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 14], (ENTRY + 18, ENTRY + 16))

    def test_wrapping_range_preserves_both_outcomes(self):
        # The subtraction can yield either 0 or UINT32_MAX.
        words = (0x7800, 0x3801, 0x2800, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 6], (ENTRY + 10, ENTRY + 8))

    def test_cmp_tracks_signed_overflow(self):
        # Compare INT_MIN against 1. The wrapped result is positive and V=1.
        # movs r0, #1; lsls r0, r0, #31; movs r1, #1; cmp r0, r1; bvs end
        words = (0x2001, 0x07C0, 0x2101, 0x4288, 0xD600, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 8], (ENTRY + 12,))

    def test_masked_value_keeps_bounds_through_wrapping_subtract(self):
        # A RAM word masked to 0..15 minus 16 is always a negative byte.
        # ldr r0, [r1]; movs r2, #15; ands r0, r2; subs r0, #16
        # lsls r0, r0, #24; cmp r0, #0; blt end; bx lr; end: bx lr
        words = (0x6808, 0x220F, 0x4010, 0x3810, 0x0600, 0x2800, 0xDB00, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 12], (ENTRY + 16,))

    def test_known_bits_survive_or_with_unknown_value(self):
        # (x | 0x10000000) & 0x10000000 is never zero for a RAM word x.
        # ldr r0, [r1]; movs r2, #0x80; lsls r2, r2, #21; orrs r0, r2
        # ands r0, r2; cmp r0, #0; beq end; bx lr; end: bx lr
        words = (0x6808, 0x2280, 0x0552, 0x4310, 0x4010, 0x2800, 0xD000, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 12], (ENTRY + 14,))

    def test_known_bits_keep_unknown_bits_open(self):
        # x | 0x10000000 keeps the other bits of x, so x & 1 can be either.
        # ldr r0, [r1]; movs r2, #0x80; lsls r2, r2, #21; orrs r0, r2
        # movs r2, #1; ands r0, r2; cmp r0, #0; beq end; bx lr; end: bx lr
        words = (0x6808, 0x2280, 0x0552, 0x4310, 0x2201, 0x4010, 0x2800, 0xD000,
                 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 14], (ENTRY + 18, ENTRY + 16))

    def test_values_set_together_stay_together_across_a_merge(self):
        # One path sets r1=1, r2=2 and the other r1=2, r2=1, so r1 + r2 is 3.
        # cmp r0, #0; beq b; movs r1, #1; movs r2, #2; b join
        # b: movs r1, #2; movs r2, #1; join: adds r1, r1, r2
        # cmp r1, #3; bne end; bx lr; end: bx lr
        words = (0x2800, 0xD002, 0x2101, 0x2202, 0xE001, 0x2102, 0x2201,
                 0x1889, 0x2903, 0xD100, 0x4770, 0x4770)
        self.assertEqual(self.outcomes(words)[ENTRY + 18], (ENTRY + 20,))
