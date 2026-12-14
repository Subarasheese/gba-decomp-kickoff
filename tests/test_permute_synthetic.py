"""End-to-end matcher test on a synthetic ROM: a known C function is
compiled with agbcc into an otherwise empty cartridge, and the permuter must
recover a byte match from a lifter-style goto draft of the same function.

Needs the fetched toolchain: set GBA_TC (toolchain/env.sh does) or
GBA_DECOMP_TOOLCHAIN to the folder holding agbcc/ and binutils/."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import capstone  # noqa: F401
    import pycparser  # noqa: F401
except ImportError:
    raise unittest.SkipTest('the matcher needs pycparser and capstone')

from matcher import core
from matcher.permute import run

ADDRESS = 0x08000200

ORIGINAL = '''
unsigned int func_08000200(unsigned char *p, int n)
{
    unsigned int s = 0;
    int i;
    for (i = 0; i < n; i++)
        s += p[i];
    return s;
}
'''

# What the lifter writes for it: registers as locals, gotos, explicit flags.
DRAFT = '''
unsigned int func_08000200(unsigned int r0, unsigned int r1)
{
    unsigned int r2;
    unsigned int r3;
    unsigned int c;
    r2 = 0x0u;
    r3 = 0x0u;
    goto L_cond;
L_body:
    r2 = r2 + *(volatile unsigned char *)(r0 + r3);
    r3 = r3 + 0x1u;
L_cond:
    c = (int)r3 < (int)r1;
    if (c) goto L_body;
    r0 = r2;
    return r0;
}
'''


def toolchain():
    for value in (os.environ.get('GBA_DECOMP_TOOLCHAIN'), os.environ.get('GBA_TC')):
        if value and (Path(value) / 'agbcc/bin/agbcc').is_file():
            return Path(value).resolve()
    return None


@unittest.skipUnless(toolchain(), 'set GBA_TC to the fetched toolchain (agbcc + binutils)')
class SyntheticPermuteTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        tc = toolchain()
        binutils = tc / 'binutils/usr/bin/arm-none-eabi-'
        (self.root / 'config').mkdir()
        (self.root / 'config/compiler.json').write_text(json.dumps({
            'compiler': str(tc / 'agbcc/bin/agbcc'), 'as': str(binutils) + 'as', 'ld': str(binutils) + 'ld',
            'rom': 'baserom.gba', 'base': '0x08000000'}))
        (self.root / 'baserom.gba').write_bytes(bytes(0x400))
        # Build the "original" function into the cartridge.
        project = core.Project.load(self.root)
        source = self.root / 'original.c'
        source.write_text(ORIGINAL)
        text, _ = core.preprocess(project, source)
        function = core.Function(project, ADDRESS, 0x100)
        work = self.root / 'work'
        work.mkdir()
        built = function.compile_linked(text, work)
        while built.endswith(b'\0\0'):
            built = built[:-2]
        self.size = len(built)
        rom = bytearray(project.rom)
        rom[ADDRESS - project.base:ADDRESS - project.base + self.size] = built
        (self.root / 'baserom.gba').write_bytes(bytes(rom))

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_original_source_matches(self):
        project = core.Project.load(self.root)
        source = self.root / 'original.c'
        found, value, _ = run(core.Function(project, ADDRESS, self.size), source, 1, 5,
                              self.root / 'out0', quiet=True)
        self.assertTrue(found)
        self.assertEqual(value, 0)

    def test_permuter_matches_the_lifter_draft(self):
        project = core.Project.load(self.root)
        draft = self.root / 'draft.c'
        draft.write_text(DRAFT)
        found, value, _ = run(core.Function(project, ADDRESS, self.size), draft, 2, 120,
                              self.root / 'out', quiet=True)
        self.assertTrue(found, 'best score %s' % value)
        self.assertTrue((self.root / 'out/match.c').is_file())


if __name__ == '__main__':
    unittest.main()
