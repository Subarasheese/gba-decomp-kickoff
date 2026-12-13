import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from lift_cfg import ControlFlowLifter
from verify_lift import DMA3_SOURCE, EWRAM
from lift_thumb_state import lift_thumb_state
from verify_thumb_state import ThumbStateFallback


class ThumbStateStackTest(unittest.TestCase):
    def verify_thumb(self, code, cases):
        base = 0x08000000
        entry = base + 0x100
        lifter = ControlFlowLifter(bytes(0x100) + code, base)
        with TemporaryDirectory() as output:
            _, result = ThumbStateFallback()(
                lifter, entry, len(code), (), cases, lambda *_: (), 0, 32,
                output, {'status': 'unexercised'})
        return result

    def run_stack_load(self, store):
        # sub sp, #4; add r1, sp, #0; store; ldr r0, [sp]; add sp, #4; bx lr
        code = struct.pack('<6H', 0xB081, 0xA900, store, 0x9800, 0xB001, 0x4770)
        cases = [((value, 0, 0, 0), 0, ()) for value in range(4)]
        return self.verify_thumb(code, cases)

    def run_dma_stack_load(self, adjust_destination):
        # Set DMA3 source, stack destination, and 32-bit immediate count of one.
        # Load the resulting word from the allocated stack slot.
        code = struct.pack('<12H2I', 0xB081, 0x4905, 0x6008, 0x4668, adjust_destination,
                           0x6048, 0x4803, 0x6088, 0x9800, 0xB001, 0x4770, 0,
                           DMA3_SOURCE, 0x84000001)
        address = EWRAM + 0x100
        cases = [((address, 0, 0, 0), 0, ((address, struct.pack('<I', value)),))
                 for value in (1, 0x12345678, 0x87654321, 0xFFFFFFFF)]
        return self.verify_thumb(code, cases)

    def test_jump_to_code_outside_the_model_ends_a_run(self):
        # adds r0, #1; ldr r3, =0x03000101; bx r3, into IWRAM code the model lacks.
        code = struct.pack('<4HI', 0x3001, 0x4B01, 0x4718, 0x46C0, 0x03000101)
        cases = [((value, 0, 0, 0), 0, ()) for value in range(4)]
        result = self.verify_thumb(code, cases)
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['tested'], 4)

    def test_partially_written_local_word_is_replayed(self):
        result = self.run_stack_load(0x7008)  # strb r0, [r1]
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['tested'], 4)
        self.assertEqual(result['stack_seed_replays'], 4)

    def test_fully_unwritten_local_word_is_rejected(self):
        result = self.run_stack_load(0x46C0)  # nop
        self.assertEqual(result['status'], 'unexercised', result)
        self.assertEqual(result['original_error'], 'read of unwritten stack')
        self.assertNotIn('stack_seed_replays', result)

    def test_replay_detects_compiled_code_discarding_padding(self):
        def truncate_load(*args):
            graph, occupied, tables, source = lift_thumb_state(*args)
            original = 'r[0] = bus->read(bus->context, address, 4);'
            self.assertIn(original, source)
            return graph, occupied, tables, source.replace(
                original, 'r[0] = bus->read(bus->context, address, 4) & 255u;')

        with patch('verify_thumb_state.lift_thumb_state', side_effect=truncate_load):
            result = self.run_stack_load(0x7008)  # strb r0, [r1]
        self.assertEqual(result['status'], 'mismatch', result)
        self.assertEqual(result['register'], 'r0')
        self.assertEqual(result['stack_word'], '0xA56C39D2')

    def test_dma_can_initialize_a_live_stack_word(self):
        result = self.run_dma_stack_load(0x46C0)  # nop
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['tested'], 4)

    def test_dma_cannot_write_into_incoming_stack(self):
        result = self.run_dma_stack_load(0x3004)  # adds r0, #4
        self.assertEqual(result['status'], 'unexercised', result)
        self.assertEqual(result['original_error'], 'DMA3 transfer outside supported memory')
