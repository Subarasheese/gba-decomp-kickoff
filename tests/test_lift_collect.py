import unittest

from lift_all import require_mocked_callees


class MockedCalleeStatusTest(unittest.TestCase):
    def test_region_callee_counts_as_verified(self):
        # A configured region, such as a hand-written BIOS call wrapper,
        # stays the same code on both sides.
        rows = [{'address': '0x08000100', 'status': 'verified',
                 'mocked_callees': ['0x08115A88']}]
        require_mocked_callees(rows, [{'name': 'bios_cpu_set', 'addr': '0x08115A88',
                                       'size': 4, 'callees': {}}])
        self.assertEqual(rows[0]['status'], 'verified')

    def test_unknown_callee_demotes_its_callers(self):
        rows = [{'address': '0x08000100', 'status': 'verified', 'mocked_callees': ['0x08000200']},
                {'address': '0x08000300', 'status': 'verified', 'mocked_callees': ['0x08000100']}]
        require_mocked_callees(rows)
        self.assertEqual([row['status'] for row in rows], ['partial', 'partial'])

    def test_cases_with_verified_callees_can_cover_alone(self):
        # Both outcomes that needed a replaced callee were also reached with
        # only the verified callee replaced, so the other one is not needed.
        rows = [{'address': '0x08000100', 'status': 'verified',
                 'mocked_callees': ['0x08000200', '0x08000300'],
                 'mocked_cover': [[['0x08000104>0x08000106'], ['0x08000200']],
                                  [['0x08000104>0x08000106', '0x08000108>0x0800010A'],
                                   ['0x08000300']],
                                  [['0x08000108>0x0800010A'], ['0x08000200', '0x08000300']],
                                  [['0x08000108>0x0800010A'], ['0x08000200']]]},
                {'address': '0x08000200', 'status': 'verified'},
                {'address': '0x08000300', 'status': 'partial'}]
        require_mocked_callees(rows)
        self.assertEqual(rows[0]['status'], 'verified')
        # Without the last case one outcome depends on the partial callee.
        del rows[0]['mocked_cover'][-1]
        require_mocked_callees(rows)
        self.assertEqual(rows[0]['status'], 'partial')
        self.assertEqual(rows[0]['unverified_mocked_callees'], ['0x08000300'])
