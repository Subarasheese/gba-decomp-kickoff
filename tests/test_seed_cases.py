import json
import os
import tempfile
import unittest

from batch_equiv import seed_cases


class SeedCasesTest(unittest.TestCase):
    def load(self, data):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'seed_cases.json')
            with open(path, 'w') as f:
                json.dump(data, f)
            return seed_cases(path)

    def test_cases_load_with_their_fill_and_memory(self):
        seeds = self.load({'0x08000100': [
            {'args': ['0x02000000', '0x00000001', '0x00000000', '0x00000000'],
             'fill': 'pointers', 'memory': {'0x02000000': '0102'}},
            {'args': ['0x00000000'] * 4, 'fill': ['word', 4], 'memory': {}}]})
        self.assertEqual(seeds, {0x08000100: [
            ((0x02000000, 1, 0, 0), 'pointers', ((0x02000000, b'\x01\x02'),)),
            ((0, 0, 0, 0), ('word', 4), ())]})

    def test_cases_that_no_longer_fit_are_left_out(self):
        seeds = self.load({'0x08000100': [
            {'args': ['0x00000000'] * 3, 'fill': 0, 'memory': {}},
            {'args': ['0x00000000'] * 4, 'fill': 'unknown', 'memory': {}},
            {'args': ['0x00000000'] * 4, 'fill': ['dword', 4], 'memory': {}},
            {'args': ['0x00000000'] * 4, 'fill': 0, 'memory': {'0x08000000': '00'}}]})
        self.assertEqual(seeds, {0x08000100: []})

    def test_no_path_gives_no_cases(self):
        self.assertEqual(seed_cases(None), {})


if __name__ == '__main__':
    unittest.main()
