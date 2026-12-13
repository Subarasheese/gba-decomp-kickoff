import unittest

import smt
from concolic import Flags, Problem, Record, leaf, op, solve, solve_exactly


class FakeTracer:
    def __init__(self, records, loads=None):
        self.records = records
        self.loads = loads or {}
        self.rom = (0x08000000, bytes(16))


@unittest.skipUnless(smt.available(), 'Z3 is required')
class ExactSolveTest(unittest.TestCase):
    def test_scrambled_value_is_solved_exactly(self):
        # ((r0 * 0x9E3779B1) >> 16) == 0x1234: a hash the search cannot invert.
        x = leaf(('r', 0), 5)
        h = op('lshr', op('mul', x, 0x9E3779B1), 16)
        flags = Flags('sub', h, 0x1234, op('sub', h, 0x1234), 1)
        tracer = FakeTracer([Record((('b', 1), 0, flags, False))])
        tracer.base = {('r', i): 0 for i in range(4)}
        tracer.base[('r', 0)] = 5
        problem = Problem(tracer.records, 0, True, (5, 0, 0, 0), tracer.rom)
        # The search solver gives up; Z3 inverts the hash.
        self.assertIsNone(solve(problem, tracer, tracer.base))
        env = solve_exactly(problem, tracer.base)
        self.assertIsNotNone(env)
        self.assertEqual(((env[('r', 0)] * 0x9E3779B1) & 0xFFFFFFFF) >> 16, 0x1234)

    def test_earlier_conditions_are_kept(self):
        # A byte b with b < 10 decided earlier, then b * 7 == 42 wanted.
        b = leaf(0x02000000, 3)
        first = Flags('sub', b, 10, op('sub', b, 10), 1)
        product = op('mul', b, 7)
        second = Flags('sub', product, 42, op('sub', product, 42), 1)
        records = [Record((('b', 1), 3, first, True)), Record((('b', 2), 0, second, False))]
        problem = Problem(records, 1, True, (0, 0, 0, 0), (0x08000000, bytes(16)))
        env = smt.solve(problem, {0x02000000: 3})
        self.assertEqual(env, {0x02000000: 6})


    def test_answer_stays_near_the_run(self):
        # A word read from four RAM bytes of 0x01 must become negative: the
        # nearest answer is -1, not an arbitrary one such as 0x80000000.
        parts = tuple(leaf(0x02000000 + i, 1) for i in range(4))
        from concolic import Node, bounded, support
        word = bounded(Node('bytes', parts, None, 0x01010101, support(*parts)))
        flags = Flags('sub', word, 0, op('sub', word, 0), 1)
        records = [Record((('b', 1), 4, flags, False))]
        problem = Problem(records, 0, True, (0, 0, 0, 0), (0x08000000, bytes(16)))
        env = smt.solve(problem, {0x02000000 + i: 1 for i in range(4)})
        value = sum(env.get(0x02000000 + i, 1) << (8 * i) for i in range(4))
        self.assertGreaterEqual(value, 0xFFFFFF00)

if __name__ == '__main__':
    unittest.main()
