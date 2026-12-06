"""Regression cases assembled independently of the game ROM."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest

from lift_arm import lift_arm
from lift_cfg import ControlFlowLifter, Unsupported
from match_function import compile_unit
from verify_lift import CODE, DISPLAY_RAM, EWRAM, IWRAM, Emulator, inputs, verification_callees


PROJECT = Path(os.environ.get('GBA_DECOMP_PROJECT', Path(__file__).resolve().parents[1]))
BASE = 0x08000000


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads((PROJECT / 'config/compiler.json').read_text())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def tool(self, name, *args):
        subprocess.run([PROJECT / self.cfg[name], *args], cwd=self.tmp,
                       check=True, capture_output=True)

    def assemble(self, body):
        (self.tmp / 'original.s').write_text('.syntax unified\n.thumb\n.text\n' + dedent(body))
        self.tool('as', '-mcpu=arm7tdmi', '-o', 'original.o', 'original.s')
        self.tool('ld', '-Ttext=0x08000000', '-e', '0x08000000', '-o', 'original.elf', 'original.o')
        self.tool('objcopy', '-O', 'binary', '--only-section=.text', 'original.elf', 'original.bin')
        return (self.tmp / 'original.bin').read_bytes()

    def compile(self, lift, source=None):
        unit = {'source': 'lift.c', 'addr': hex(CODE), 'flags': ['-mthumb-interwork', '-O2'],
                'callees': verification_callees(lift)}
        result, error = compile_unit(str(PROJECT), self.cfg, unit,
                                     source_text=lift['verification_c'] if source is None else source)
        self.assertIsNone(error, error)
        return result

    def check_asm(self, body, cases=None):
        rom = self.assemble(body)
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = cases if cases is not None else list(inputs(lift['constants'], 128))
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        return lift, runner, cases

    def test_large_callee_uses_only_live_arguments(self):
        rom = self.assemble('''
            push {lr}
            bl .Lscratch
            bl .Llarge
            pop {pc}
        .Lscratch:
            movs r1, #11
            bx lr
        .Llarge:
            b .Llast
            .space 600
        .Llast:
            adds r0, #1
            bx lr
        ''')
        with self.assertRaises(Unsupported):
            ControlFlowLifter(rom, BASE, max_size=512).lift(BASE)
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        self.assertEqual(list(lift['call_args'].values()), [('r0',), ('r0',)])
        result = Emulator(rom, BASE).verify(BASE, lift, self.compile(lift),
                                           list(inputs(set(), 32)), 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_incoming_stack_argument_byte_and_word(self):
        rom = self.assemble('''
            push {r4, lr}
            add r0, sp, #8
            ldrb r0, [r0, #2]
            ldr r4, [sp, #12]
            adds r0, r0, r4
            pop {r4, pc}
        ''')
        lift = ControlFlowLifter(rom, BASE, stack_args={BASE: 2}).lift(BASE)
        cases = [((0, 0, 0, 0, s << 16, 0xFFFFFFFF - s), 0, ()) for s in (0, 1, 127, 255)]
        self.assertEqual(Emulator(rom, BASE).verify(BASE, lift, self.compile(lift), cases, 500)
                         ['status'], 'verified')
        escape = self.assemble('''
            add r0, sp, #0
            bx lr
        ''')
        with self.assertRaisesRegex(Unsupported, 'escaped incoming stack argument'):
            ControlFlowLifter(escape, BASE, stack_args={BASE: 1}).lift(BASE)

    def test_outgoing_stack_byte_reaches_rom_callee(self):
        rom = self.assemble('''
            push {lr}
            sub sp, #4
            mov r2, sp
            strb r1, [r2]
            bl .Lcallee
            add sp, #4
            pop {pc}
        .Lcallee:
            mov r1, sp
            ldrb r1, [r1]
            strb r1, [r0]
            movs r0, r1
            bx lr
        ''')
        target = BASE + 16
        lift = ControlFlowLifter(rom, BASE, stack_args={target: 1},
                                 stack_call_widths={target: (1,)}).lift(BASE)
        cases = [((EWRAM + 0x1000, 0xAA00 | n, 0, 0), 0, ()) for n in (0, 1, 127, 255)]
        runner = Emulator(rom, BASE)
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        changed = lift['verification_c'].replace('lift_verify_stack_arg((unsigned int)&frame[0], 1u)', '0u')
        self.assertEqual(runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
                         ['status'], 'mismatch')

    def test_arm_saved_input_is_live(self):
        rom = self.assemble('''
            .arm
            stmdb sp!, {r1, lr}
            mov r1, #123
            ldmia sp!, {r1, lr}
            add r0, r0, r1
            bx lr
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom))
        self.assertEqual(lift['entry_args'], ('r0', 'r1'))

    def test_bios_sqrt_keeps_flags_and_matches_visible_registers(self):
        values = [0, 1, 2, 15, 16, 17, 0xFFFE0000, 0xFFFE0001, 0xFFFFFFFF]
        cases = [((value, 0x73, r2, 0xAE), 0, ()) for value in values for r2 in (9, 10)]
        lift, runner, _ = self.check_asm('''
            cmp r2, #9
            svc #8
            bne .Lother
            adds r0, r0, r1
        .Lother:
            adds r0, r0, r3
            adds r0, r0, r2
            bx lr
        ''', cases)
        bad = lift['c'].replace('r3 = r0;', 'r3 = 0;')
        result = runner.verify(BASE, lift, self.compile(lift, bad), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_loop_memory_and_negative_comparison(self):
        cases = [((EWRAM + 0x1000, n, 0, 0), 0, ()) for n in range(4)]
        lift, runner, _ = self.check_asm('''
            b .Lcheck
            .word 0xdeadbeef
        .Lloop:
            str r1, [r0]
            subs r1, #1
        .Lcheck:
            cmp r1, #0
            bne .Lloop
            bx lr
        ''', cases)
        self.assertNotIn(BASE + 2, lift['instructions'])
        bad = lift['c'].replace('return r0;', 'return r0 ^ 1u;')
        result = runner.verify(BASE, lift, self.compile(lift, bad), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)
        self.assertEqual(result['reason'], 'return value differs', result)
        nonterminating = lift['c'].replace('return r0;', 'for (;;) { }')
        result = runner.verify(BASE, lift, self.compile(lift, nonterminating), cases, 500)
        self.assertEqual(result['status'], 'inconclusive', result)
        self.assertEqual(result['candidate_timeouts'], len(cases))

    def test_high_register_frame_and_repeated_call(self):
        lift, _, _ = self.check_asm('''
            push {r4, lr}
            mov r4, r8
            push {r4}
            mov r8, r0
            bl .Lhelper
            bl .Lhelper
            add r0, r8
            adds r0, r1
            pop {r4}
            mov r8, r4
            pop {r4}
            pop {r1}
            bx r1
        .Lhelper:
            adds r0, #3
            bx lr
        ''')
        self.assertEqual(list(lift['call_args'].values()), [('r0',)])

    def test_pop_can_restore_return_value(self):
        self.check_asm('''
            push {r1, r2, r7, lr}
            movs r0, #0
            pop {r0, r3, r7, pc}
        ''')

    def test_addressed_frame_passed_to_rom_callee(self):
        lift, runner, cases = self.check_asm('''
            push {r4, lr}
            sub sp, #8
            str r0, [sp, #4]
            mov r4, sp
            str r1, [r4]
            add r0, sp, #4
            bl .Lhelper
            ldr r0, [sp, #4]
            add sp, #8
            pop {r4, pc}
        .Lhelper:
            ldr r1, [r0]
            adds r1, #3
            str r1, [r0]
            bx lr
        ''')
        self.assertEqual(lift['local_frame'], (16, 8))
        self.assertNotIn('lift_verify_frame', lift['c'])
        bad = lift['verification_c'].replace('(unsigned int)&frame[1]', '(unsigned int)&frame[0]')
        result = runner.verify(BASE, lift, self.compile(lift, bad), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_outside_stack_skips_invalid_indices(self):
        rom = self.assemble('''
            push {r4, lr}
            sub sp, #4
            lsls r4, r0, #2
            str r1, [sp]
            bl .Lhelper
            add r4, sp
            ldr r0, [r4]
            add sp, #4
            pop {r4, pc}
        .Lhelper:
            push {lr}
            pop {pc}
        ''')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((index, 0, 0, 0), 0, ()) for index in (0xFFFFFFFF, 0x100)]
        cases.extend(((0, value, 0, 0), 0, ()) for value in range(4))
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['skipped'], 2, result)
        self.assertEqual(result['original_error'], 'read below the live stack', result)

    def test_display_ram_width_and_bounds(self):
        cases = [((address, value, 0, 0), 0, ((address, b'\x01\x00'),))
                 for address in DISPLAY_RAM for value in range(2)]
        lift, runner, _ = self.check_asm('''
            ldrh r2, [r0]
            strh r1, [r0, #2]
            ldr r0, [r0]
            adds r0, r2
            bx lr
        ''', cases)
        outside = [((0x05000400, 0, 0, 0), 0, ())]
        result = runner.verify(BASE, lift, self.compile(lift), outside, 500)
        self.assertEqual(result['status'], 'unexercised', result)
        self.assertEqual(result['original_error'], 'access outside canonical display RAM', result)

        rom = self.assemble('strb r1, [r0]\nbx lr')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'unexercised', result)
        self.assertEqual(result['original_error'], 'byte write to display RAM', result)

    def test_dma3_reads_arm_frame_and_clears_enable(self):
        rom = self.assemble('''
            .arm
            push {r4, lr}
            sub sp, sp, #4
            mul r4, r0, r1
            strh r4, [sp, #2]
            add r0, sp, #2
            ldr r3, =0x040000D4
            str r0, [r3]
            str r2, [r3, #4]
            ldr r4, =0x81000002
            str r4, [r3, #8]
            ldr r0, [r3, #8]
            ldr r1, [r2]
            eor r0, r0, r1
            add sp, sp, #4
            pop {r4, lr}
            bx lr
            .ltorg
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom))
        self.assertEqual(lift['local_frame'], (12, 4))
        runner = Emulator(rom, BASE)
        dest = EWRAM + 0x1000
        cases = [((0x1234, i, dest, 0), 0, ()) for i in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        original, error, _ = runner.run(BASE, *cases[1], False, lift, set(lift['instructions']), {}, 500)
        self.assertIsNone(error)
        self.assertEqual(original, (0x13341234, [
            ('frame-write', 2, 2, 0x1234),
            ('mmio-write', 0x040000D4, 4, ('frame', 2)),
            ('mmio-write', 0x040000D8, 4, dest),
            ('mmio-write', 0x040000DC, 4, 0x81000002),
            ('dma-read', ('frame', 2), 2),
            ('dma-write', dest, 2, 0x1234),
            ('dma-read', ('frame', 2), 2),
            ('dma-write', dest + 2, 2, 0x1234),
            ('mmio-read', 0x040000DC, 4, 0x01000000),
            ('read', dest, 4),
        ]))

    def test_irq_acknowledgment_and_indirect_tail(self):
        rom = self.assemble('''
            .arm
            ldr r3, =0x04000200
            ldr r1, [r3]
            tst r1, #0x20000000
        .Lspin:
            bne .Lspin
            strh r0, [r3, #2]
            ldrh r1, [r3, #2]
            ldr r2, =handler
            bx r2
            .ltorg
        handler:
            mov r0, r1
            bx lr
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom), indirect_tail=True)
        self.assertEqual(lift['entry_args'], ('r0',))
        runner = Emulator(rom, BASE)
        irq = 0x04000200
        cases = [((mask, 0, 0, 0), 0, ((irq, (pending << 16).to_bytes(4, 'little')),))
                 for pending, mask in [(3, 0), (3, 1), (3, 2), (3, 3), (0x2003, 0)]]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        original, error, _ = runner.run(BASE, *cases[1], False, lift, set(lift['instructions']), {}, 500)
        self.assertIsNone(error)
        self.assertEqual(original[0], 2)
        self.assertEqual(original[1][:3], [
            ('mmio-read', irq, 4, 0x30000),
            ('mmio-write', irq + 2, 2, 1),
            ('mmio-read', irq + 2, 2, 2),
        ])
        changed = lift['verification_c'].replace('for (;;) {}', 'return 0u;')
        result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_arm_stack_must_be_initialized(self):
        rom = self.assemble('''
            .arm
            sub sp, sp, #4
            strb r0, [sp]
            ldrh r0, [sp]
            add sp, sp, #4
            bx lr
        ''')
        with self.assertRaisesRegex(Unsupported, 'undefined ARM stack-byte-1'):
            lift_arm(rom, BASE, BASE, len(rom))

    def test_irq_master_and_read_only_keypad(self):
        rom = self.assemble('''
            ldr r2, =0x04000208
            ldrh r1, [r2]
            strh r0, [r2]
            ldrh r0, [r2]
            ldr r2, =0x04000130
            strh r0, [r2]
            ldrh r2, [r2]
            adds r0, r0, r1
            lsls r0, r0, #16
            orrs r0, r2
            bx lr
            .ltorg
        ''')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        ime, key = 0x04000208, 0x04000130
        cases = [((state, 0, 0, 0), 0, ((ime, b'\xff\xff'),
                                       (key, buttons.to_bytes(2, 'little'))))
                 for state, buttons in [(0, 0x3FF), (1, 0), (2, 0x55), (3, 0xFFFE)]]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        initial, error, _ = runner.run(BASE, *cases[3], False, lift, set(lift['instructions']), {}, 500)
        self.assertIsNone(error)
        self.assertEqual(initial, (0x203FE, [
            ('mmio-read', ime, 2, 1),
            ('mmio-write', ime, 2, 3),
            ('mmio-read', ime, 2, 1),
            ('mmio-write', key, 2, 1),
            ('mmio-read', key, 2, 0x3FE),
        ]))

    def test_bios_transfers_preserve_copy_order_and_r2(self):
        src = EWRAM + 0x1000
        memory = ((src, bytes(range(128))),)
        for fast in (False, True):
            with self.subTest(fast=fast):
                rom = self.assemble('''
                    svc #%d
                    eors r0, r2
                    bx lr
                ''' % (0xC if fast else 0xB))
                lift = ControlFlowLifter(rom, BASE).lift(BASE)
                runner = Emulator(rom, BASE)
                cases = [((src, src + 4, control, 0), 0, memory)
                         for control in (0, 1, 9, 0x01000009, 0x04000009, 0x05000009)]
                cases.append(((0x100, src + 4, 8, 0), 0, memory))
                cases.append(((src, src + 0x2000, 1024, 0), 0, memory))
                if fast:
                    cases.append(((src + 1, src + 4, 0x01000001, 0), 0, memory))
                result = runner.verify(BASE, lift, self.compile(lift), cases, 1500)
                self.assertEqual(result['status'], 'verified', result)
                actual, error, _ = runner.run(BASE, *cases[2], False, lift,
                                              set(lift['instructions']), {}, 1500)
                self.assertIsNone(error)
                if fast:
                    self.assertEqual(actual[0], (src + 64) ^ 9)
                    self.assertEqual(actual[1][:8], [('read', src + 4 * i, 4) for i in range(8)])
                    self.assertEqual(actual[1][8], ('write', src + 4, 4, 0x03020100))
                    self.assertEqual(len(actual[1]), 32)
                    actual, error, _ = runner.run(BASE, *cases[-1], False, lift,
                                                  set(lift['instructions']), {}, 1500)
                    self.assertIsNone(error)
                    self.assertEqual(actual[1][1], ('write', src + 4, 4, 0x00030201))
                    changed = lift['verification_c'].replace('(count + 7u) & ~7u', 'count & ~7u')
                    result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 1500)
                    self.assertEqual(result['status'], 'mismatch', result)
                else:
                    self.assertEqual(actual[0], src ^ 9)
                    self.assertEqual(actual[1][:4], [
                        ('read', src, 2), ('write', src + 4, 2, 0x0100),
                        ('read', src + 2, 2), ('write', src + 6, 2, 0x0302),
                    ])
                    self.assertEqual(len(actual[1]), 18)

    def test_arm_stack_argument_and_local_block_load(self):
        rom = self.assemble('''
            .arm
            push {r4, lr}
            sub sp, sp, #8
            ldr r4, [sp, #16]
            str r4, [sp]
            str r0, [sp, #4]
            ldmia sp, {r1, r2}
            add r0, r1, r2
            add sp, sp, #8
            pop {r4, lr}
            bx lr
        ''')
        with self.assertRaisesRegex(Unsupported, 'unsupported ARM local stack transfer'):
            lift_arm(rom, BASE, BASE, len(rom))
        lift = lift_arm(rom, BASE, BASE, len(rom), stack_args=1)
        cases = [((5, 0, 0, 0, n), 0, ()) for n in range(1, 5)]
        runner = Emulator(rom, BASE)
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        actual, error, _ = runner.run(BASE, *cases[0], False, lift, set(lift['instructions']), {}, 500)
        self.assertIsNone(error)
        self.assertEqual(actual[0], 6)

    def test_arm_repeat_compare_respects_register_writes(self):
        for update in ('mov r2, r2', 'sub r0, r0, #1'):
            with self.subTest(update=update):
                rom = self.assemble(f'''
                    .arm
                    cmp r0, #3
                    bls .Lreturn
                    {update}
                    cmp r0, #3
                    bls .Lreturn
                    add r0, r0, #1
                .Lreturn:
                    bx lr
                ''')
                lift = lift_arm(rom, BASE, BASE, len(rom))
                cases = [((n, 0, 0, 0), 0, ()) for n in range(6)]
                result = Emulator(rom, BASE).verify(BASE, lift, self.compile(lift), cases, 500)
                self.assertEqual(result['status'], 'verified', result)
                self.assertEqual(result['edges_total'], 3 if update == 'mov r2, r2' else 4)

    def test_external_call_to_relocated_arm(self):
        rom = self.assemble('''
            push {lr}
            bl .Lveneer
            pop {pc}
            .balign 4
        .Lveneer:
            ldr r3, .Lentry
            bx r3
        .Lentry:
            .word 0x03000000
            .arm
            ldr r1, [r0]
            add r0, r1, #7
            bx lr
            .word 5
        ''')
        source = BASE + len(rom) - 16
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        compiled = self.compile(lift)
        cases = [((EWRAM, n, 0, 0), 'startup', ()) for n in range(4)]
        runner = Emulator(rom, BASE, [(source, IWRAM, 12, True),
                                     (source + 12, EWRAM, 4, False)])
        result = runner.verify(BASE, lift, compiled, cases, 500)
        self.assertEqual(result['status'], 'verified', result)

        bad = lift['c'].replace('return r0;', 'return r0 ^ 1u;')
        result = runner.verify(BASE, lift, self.compile(lift, bad), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

        truncated = Emulator(rom, BASE, [(source, IWRAM, 4, True)])
        result = truncated.verify(BASE, lift, compiled, cases, 500)
        self.assertEqual(result['original_error'], 'external call left ROM and startup code', result)

    def test_relocated_arm_predicates_and_wide_return(self):
        rom = self.assemble('''
            .arm
            cmp r0, #0
            movmi r1, r0, asr #32
            movpl r1, #0
            adc r0, r0, r2, lsl #1
            bx lr
        ''')
        lift = lift_arm(rom, IWRAM, IWRAM, len(rom), returns_r1=True)
        runner = Emulator(rom, BASE, [(BASE, IWRAM, len(rom), True)])
        cases = [((n, 55, 3, 0), 0, ()) for n in (0, 1, 0x80000000, 0xFFFFFFFF)]
        result = runner.verify(IWRAM, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['edges_hit'], 4)
        changed = lift['c'].replace('(unsigned long long)r1', '(unsigned long long)0')
        result = runner.verify(IWRAM, lift, self.compile(lift, changed), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)
        self.assertEqual(result['reason'], 'return value differs', result)

    def test_thumb_call_keeps_both_result_registers(self):
        rom = self.assemble('''
            push {lr}
            bl .Lwide
            adds r0, r1
            pop {pc}
        .Lwide:
            adds r1, r0
            bx lr
        ''')
        caller = ControlFlowLifter(rom, BASE, {BASE + 10: ('r0', 'r1')})
        lift = caller.lift(BASE)
        compiled = self.compile(lift)
        runner = Emulator(rom, BASE)
        cases = [((n, 17, 0, 0), 0, ()) for n in range(4)]
        self.assertEqual(runner.verify(BASE, lift, compiled, cases, 500)['status'], 'verified')
        changed = lift['c'].replace('(unsigned int)(call_result >> 32)', '0u')
        result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_indirect_interworking_call(self):
        for padding in ('', 'nop'):
            with self.subTest(padding=padding):
                rom = self.assemble('''
                    push {lr}
                    %s
                    mov r2, pc
                    adds r2, #5
                    mov lr, r2
                    bx r1
                    adds r0, #3
                    pop {pc}
                    .org 0x20
                    adds r0, r2
                    str r3, [r0, #0]
                    bx lr
                    .org 0x30
                    .arm
                    add r0, r0, r2
                    str r3, [r0]
                    bx lr
                ''' % padding)
                lift = ControlFlowLifter(rom, BASE).lift(BASE)
                runner = Emulator(rom, BASE)
                cases = [((EWRAM - BASE - (11 + 2 * bool(padding)) + 4 * n, target, 0, n), 0, ())
                         for n in range(4) for target in (BASE + 0x21, BASE + 0x30)]
                # The callee uses the original link word carried in r2. Leave
                # the resulting address aligned to keep both callbacks defined.
                compiled = self.compile(lift)
                result = runner.verify(BASE, lift, compiled, cases, 500)
                self.assertEqual(result['status'], 'verified', result)
                self.assertEqual(result['tested'], 8, result)

                changed = lift['c'].replace('r0, r1, r2, r3);', 'r0, r1, r2, r3 ^ 1u);')
                result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
                self.assertEqual(result['status'], 'mismatch', result)
                bad_cases = [((0, EWRAM | 1, 0, 0), 0, ())]
                result = runner.verify(BASE, lift, compiled, bad_cases, 500)
                self.assertEqual(result['original_error'], 'indirect call target outside supported code')

    def test_indirect_call_requires_complete_link_setup(self):
        rom = self.assemble('''
            push {lr}
            cmp r0, #0
            beq .Llink
            mov r2, pc
            adds r2, #5
        .Llink:
            mov lr, r2
            bx r1
            pop {pc}
        ''')
        with self.assertRaisesRegex(Unsupported, 'indirect call has entry past its link setup'):
            ControlFlowLifter(rom, BASE).lift(BASE)

    def test_indirect_call_through_register_thunk(self):
        rom = self.assemble('''
            push {lr}
            bl .Lthunk
            pop {pc}
            .org 0x20
        .Lthunk:
            bx r1
            nop
            .org 0x30
            .arm
            add r0, r0, r3
            bx lr
        ''')
        lift = ControlFlowLifter(rom, BASE, indirect_thunks={BASE + 0x20: 1}).lift(BASE)
        self.assertEqual(lift['indirect_sites'], {BASE + 2: (1, 4)})
        runner = Emulator(rom, BASE)
        cases = [((n, BASE + 0x30, 0, n * 2), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_indirect_thunk_arity_inference_and_callee_summary(self):
        rom = self.assemble('''
            push {lr}
            bl .Lclobber
            bl .Lwrapper
            pop {pc}
            .org 0x10
        .Lclobber:
            bx lr
            .org 0x20
        .Lwrapper:
            push {r4, lr}
            adds r4, r0, #0
            bl .Lclobber
            adds r0, r4, #0
            ldr r1, [r4, #0]
            bl .Lthunk1
            pop {r4, pc}
            .org 0x40
        .Lthunk1:
            bx r1
            nop
            .org 0x50
        .Lmethod1:
            adds r0, #5
            bx lr
            .org 0x60
        .Lmethod2:
            adds r0, r0, r2
            bx lr
        ''')
        lifter = ControlFlowLifter(rom, BASE, indirect_thunks={BASE + 0x40: 1},
                                   infer_thunk_arity=True)
        wrapper = lifter.lift(BASE + 0x20)
        self.assertEqual(wrapper['callback_arities'], {BASE + 0x2C: 1})
        caller = lifter.lift(BASE)
        self.assertEqual(caller['call_args'][BASE + 0x20], ('r0',))
        runner = Emulator(rom, BASE, callback_inputs=lifter.callback_inputs)
        ok_cases = [((EWRAM, 0, n, 0), 0, ((EWRAM, (BASE + 0x51).to_bytes(4, 'little')),))
                    for n in range(4)]
        result = runner.verify(BASE + 0x20, wrapper, self.compile(wrapper), ok_cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        bad_cases = [((EWRAM, 0, n, 0), 0, ((EWRAM, (BASE + 0x61).to_bytes(4, 'little')),))
                     for n in range(4)]
        result = runner.verify(BASE + 0x20, wrapper, self.compile(wrapper), bad_cases, 500)
        self.assertEqual(result['original_error'], 'callback target exceeds configured argument count')

    def test_bios_wait_stop_and_sound_bias(self):
        rom = self.assemble('''
            push {r4, lr}
            adds r4, r0, #0
            svc #5
            adds r0, r4, #0
            svc #0x19
            svc #3
            pop {r4, pc}
        ''')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((n, 0, 0, 0), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        changed = lift['c'].replace('bios_sound_bias(r0);', 'bios_sound_bias(r0 ^ 1u);')
        result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_arm_veneer_preserving_r0_via_stack(self):
        rom = self.assemble('''
            push {r0}
            ldr r0, .Ltarget
            mov ip, r0
            pop {r0}
            bx ip
            nop
        .Ltarget:
            .word 0x03000000
        ''')
        arm_image = self.assemble('''
            .arm
            add r0, r0, r1
            add r0, r0, r2
            add r0, r0, r3
            bx lr
        ''')
        full_rom = rom + arm_image
        lift = lift_arm(arm_image, IWRAM, IWRAM, len(arm_image), entry_veneer=BASE, rom=full_rom, rom_base=BASE)
        runner = Emulator(full_rom, BASE, [(BASE + len(rom), IWRAM, len(arm_image), True)])
        cases = [((n, n + 1, n + 2, n + 3), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_bios_affine_and_uncomp_swis(self):
        rom = self.assemble('''
            push {r4, r5, r6, lr}
            adds r4, r0, #0
            adds r5, r1, #0
            adds r6, r2, #0
            svc #0x11
            adds r0, r4, #0
            adds r1, r5, #0
            adds r2, r6, #0
            svc #0xe
            pop {r4, r5, r6, pc}
        ''')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((EWRAM + 4 * n, EWRAM + 0x100 + 4 * n, n + 1, 0), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        changed = lift['c'].replace('bios_bg_affine_set(r0, r1, r2);', 'bios_bg_affine_set(r0, r1, r2 ^ 1u);')
        result = runner.verify(BASE, lift, self.compile(lift, changed), cases, 500)
        self.assertEqual(result['status'], 'mismatch', result)

    def test_outgoing_stack_arg_without_addressed_local(self):
        rom = self.assemble('''
            push {lr}
            sub sp, #4
            str r0, [sp, #0]
            adds r0, r1, #0
            bl .Lcallee
            add sp, #4
            pop {pc}
            .org 0x20
        .Lcallee:
            ldr r1, [sp, #0]
            adds r0, r0, r1
            bx lr
        ''')
        lifter = ControlFlowLifter(rom, BASE, stack_args={BASE + 0x20: 1},
                                   stack_call_widths={BASE + 0x20: (4,)})
        lift = lifter.lift(BASE)
        self.assertEqual(lift['local_frame'], (8, 4))
        runner = Emulator(rom, BASE)
        cases = [((n, n * 3, 0, 0), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_simple_mmio_and_constant_ram_fill(self):
        self.check_asm('''
            ldr r1, .Ldispstat
            strh r0, [r1]
            ldrh r0, [r1]
            ldr r2, [r3]
            cmp r2, #0xe
            beq .Lhit
            adds r0, #1
            bx lr
        .Lhit:
            adds r0, #2
            bx lr
            .align 2
        .Ldispstat:
            .word 0x04000004
        ''')

    def test_thumb_dead_bit_mask_accepts_dead_bits_and_rejects_live_bits(self):
        body = '''
            push {r4, lr}
            lsls r1, r1, #16
            lsrs r1, r1, #16
            ldr r2, .Lmask
            ands r4, r2
            orrs r4, r1
            lsls r0, r4, #20
            lsrs r0, r0, #20
            pop {r4, pc}
            .align 2
        .Lmask:
            .word 0xffff0000
        '''
        self.check_asm(body)
        live_rom = self.assemble(body.replace('lsls r0, r4, #20\n            lsrs r0, r0, #20', 'adds r0, r4, #0'))
        with self.assertRaisesRegex(Unsupported, 'undefined r4'):
            ControlFlowLifter(live_rom, BASE).lift(BASE)

    def test_deep_call_chain_summary_not_truncated_at_depth_six(self):
        parts = ['push {lr}\nbl .Lclobber\nbl .Lf1\npop {pc}\n.Lclobber:\nbx lr']
        for i in range(1, 9):
            nxt = f'.Lf{i + 1}' if i < 8 else '.Lleaf'
            parts.append(f'.Lf{i}:\npush {{lr}}\nbl {nxt}\npop {{pc}}')
        parts.append('.Lleaf:\nadds r0, #1\nbx lr')
        rom = self.assemble('\n'.join(parts))
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((n, 0, 0, 0), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_epilogue_add_sp_between_pop_lr_and_bx(self):
        self.check_asm('''
            sub sp, #4
            push {r4, lr}
            adds r4, r0, #7
            str r4, [sp, #8]
            ldr r0, [sp, #8]
            pop {r4}
            pop {r3}
            add sp, #4
            bx r3
        ''')

    def test_sp_swap_block_copy_and_noreturn_soft_reset(self):
        rom = self.assemble('''
            push {r4, r5, r6, lr}
            mov r6, sb
            push {r6}
            mov sb, sp
            mov sp, r0
            pop {r3, r4, r5, r6}
            mov r0, sp
            adds r1, #16
            mov sp, r1
            push {r3, r4, r5, r6}
            mov sp, sb
            pop {r3}
            mov sb, r3
            pop {r4, r5, r6, pc}
        ''')
        lift = ControlFlowLifter(rom, BASE).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((EWRAM + 0x100, EWRAM + 0x200, 0, 0), f, ()) for f in (0, 1, 255, 'word-1')]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

        nr_rom = self.assemble('''
            push {lr}
        .Lloop:
            svc #0
            b .Lloop
        ''')
        nr_lift = ControlFlowLifter(nr_rom, BASE, noreturn_funcs={BASE}).lift(BASE)
        nr_runner = Emulator(nr_rom, BASE)
        nr_cases = [((n, 0, 0, 0), 0, ()) for n in range(4)]
        nr_res = nr_runner.verify(BASE, nr_lift, self.compile(nr_lift), nr_cases, 500)
        self.assertEqual(nr_res['status'], 'verified', nr_res)

    def test_arm_block_and_signed_memory(self):
        rom = self.assemble('''
            .arm
            ldmia r0, {r0, r2}
            ldrsh r3, [r0, #2]!
            ldrsb r1, [r0], #1
            strh r3, [r2, #-2]
            stmdb r2!, {r1, r3}
            ldmia r2!, {r0, r1}
            add r0, r0, r1
            bx lr
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom))
        runner = Emulator(rom, BASE)
        pointers = (EWRAM + 16).to_bytes(4, 'little') + (EWRAM + 32).to_bytes(4, 'little')
        cases = [((EWRAM, 0, 0, 0), 0,
                  ((EWRAM, pointers), (EWRAM + 18, bytes((n, 128)))))
                 for n in (0, 3, 127, 255)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_arm_masks_dead_input_register_bits(self):
        body = '''
            .arm
            bic r2, r4, #0xff00
            orr r2, r2, r0, lsl #8
            bic r2, r2, #0xff
            orr r2, r2, r1
            lsl r0, r2, #16
            bx lr
        '''
        rom = self.assemble(body)
        lift = lift_arm(rom, BASE, BASE, len(rom))
        runner = Emulator(rom, BASE)
        cases = [((n, n ^ 0xff, 0, 0), 0, ()) for n in range(4)]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        rom = self.assemble(body.replace('lsl r0, r2, #16', 'mov r0, r2'))
        with self.assertRaisesRegex(Unsupported, 'undefined ARM r4'):
            lift_arm(rom, BASE, BASE, len(rom))

    def test_arm_veneer_proves_predicate_outcomes(self):
        rom = self.assemble('''
            movs r3, #0
            mov r12, r3
            ldr r2, .Lentry
            bx r2
        .Lentry:
            .word 0x03000000
            .arm
            movs r12, r12, lsl #1
            addcs r0, r0, #16
            addcc r0, r0, #7
            bx lr
        ''')
        image = rom[12:]
        lift = lift_arm(image, IWRAM, IWRAM, len(image), entry_veneer=BASE, rom=rom, rom_base=BASE)
        runner = Emulator(rom, BASE, [(BASE + 12, IWRAM, len(image), True)])
        cases = [((n, 0, 0, 0), 0, ()) for n in range(4)]
        result = runner.verify(IWRAM, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)
        self.assertEqual(result['edges_total'], 2)
        self.assertEqual(lift['entry_args'], ('r0',))
        self.assertEqual(lift['predicate_outcomes'], {IWRAM + 4: {False}, IWRAM + 8: {True}})

    def test_adc_sbc_and_register_shift_flags(self):
        self.check_asm('''
            cmp r2, #1
            adcs r0, r1
            bcs .Lcarry
            adds r0, #16
        .Lcarry:
            lsrs r0, r3
            bcs .Lshift_carry
            movs r1, #2
        .Lshift_carry:
            sbcs r0, r1
            bx lr
        ''')

    def test_guarded_switch_table(self):
        body = '''
            cmp r0, #2
            bhi .Ldefault
        .Ldispatch:
            lsls r0, r0, #2
            ldr r1, .Lpointer
            adds r0, r0, r1
            ldr r0, [r0]
            mov pc, r0
        .Lzero:
            movs r0, #10
            bx lr
        .Lone:
            movs r0, #11
            bx lr
        .Ltwo:
            movs r0, #12
            bx lr
        .Ldefault:
            movs r0, #13
            bx lr
            .balign 4
        .Ltable:
            .word .Lzero, .Lone, .Ltwo
        .Lpointer:
            .word .Ltable
        '''
        cases = [((n, 0, 0, 0), 0, ()) for n in range(4)]
        lift, _, _ = self.check_asm(body, cases)
        self.assertEqual(sum(map(len, lift['branches'].values())), 5)
        bypass = 'cmp r1, #0\nbeq .Ldispatch\n' + dedent(body)
        with self.assertRaisesRegex(Unsupported, 'past its bounds check'):
            ControlFlowLifter(self.assemble(bypass), BASE).lift(BASE)

    def test_arm_long_multiply_muls_and_void_return(self):
        rom = self.assemble('''
            .arm
            push {r4, r5}
            umull r4, r5, r0, r1
            muls r2, r4, r2
            addeq r5, r5, #1
            add r0, r5, r2
            pop {r4, r5}
            bx lr
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom))
        runner = Emulator(rom, BASE)
        cases = [((0xFFFFFFFF, 0x80000001, 0, 0), 0, ()),
                 ((0x12345678, 0x9ABCDEF0, 3, 0), 0, ()),
                 ((0, 0xFFFFFFFF, 5, 0), 0, ()),
                 ((0x80000000, 2, 1, 0), 0, ())]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

        void_rom = self.assemble('''
            .arm
            add r2, pc, #8
            ldr r2, [r2]
            str r2, [r0]
            mov r0, lr
            bx r0
            .word 0x12345678
        ''')
        void_lift = lift_arm(void_rom, BASE, BASE, len(void_rom))
        self.assertFalse(void_lift['returns_value'])
        void_runner = Emulator(void_rom, BASE)
        void_res = void_runner.verify(BASE, void_lift, self.compile(void_lift),
                                      [((EWRAM + 4 * i, 0, 0, 0), 0, ()) for i in range(4)], 500)
        self.assertEqual(void_res['status'], 'verified', void_res)

    def test_arm_pc_relative_switch_table(self):
        rom = self.assemble('''
            .arm
            ldr r2, [pc, r0, lsl #2]
            add pc, pc, r2
            .word .Lc0 - (.Lbase)
            .word .Lc1 - (.Lbase)
            .word .Lc2 - (.Lbase)
        .Lbase = . - 8
        .Lc0:
            mov r0, #10
            bx lr
        .Lc1:
            mov r0, #20
            bx lr
        .Lc2:
            mov r0, #30
            bx lr
        ''')
        lift = lift_arm(rom, BASE, BASE, len(rom))
        runner = Emulator(rom, BASE)
        cases = [((n, i, 0, 0), 0, ()) for i, n in enumerate((0, 1, 2, 0))]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)

    def test_thumb_inline_arm_and_redzone_save(self):
        rom = self.assemble('''
            push {r4, lr}
            sub sp, #4
            str r1, [sp]
            push {r0, r1}
            add sp, #8
            adr r3, .Larm
            bx r3
            .balign 4
            .arm
        .Larm:
            ldr r2, [sp]
            ldr r4, [sp, #12]
            add r0, r0, r2
            add r0, r0, r4
            add r3, pc, #4
            add r3, r3, #1
            bx r3
            .thumb
            sub sp, #8
            pop {r1, r2}
            adds r0, r0, r1
            add sp, #4
            pop {r4}
            pop {r1}
            bx r1
        ''')
        lift = ControlFlowLifter(rom, BASE, stack_args={BASE: 1}).lift(BASE)
        runner = Emulator(rom, BASE)
        cases = [((a, b, 0, 0, c), 0, ()) for a, b, c in ((1, 2, 3), (10, 20, 30), (0xFF, 1, 7), (5, 6, 7))]
        result = runner.verify(BASE, lift, self.compile(lift), cases, 500)
        self.assertEqual(result['status'], 'verified', result)


if __name__ == '__main__':
    unittest.main()
