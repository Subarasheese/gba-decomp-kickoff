"""Differential tests for matcher/structure.py: random goto programs must do
exactly the same before and after structuring (same result, same trace of
calls), compiled with the host C compiler."""
import random
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

try:
    import capstone  # noqa: F401
    import pycparser  # noqa: F401
except ImportError:
    raise unittest.SkipTest('the matcher needs pycparser and capstone')

from pycparser import c_ast, c_generator

from matcher.permute import function_index, parse
from matcher.structure import structure

HARNESS = r'''
#include <setjmp.h>
#include <stdio.h>
static unsigned trace[600]; static int n; static jmp_buf out;
unsigned t(unsigned k, unsigned v) { if (n >= 500) longjmp(out, 1); trace[n++] = k * 2654435761u ^ v; return v; }
unsigned f_orig(unsigned a, unsigned b, unsigned c);
unsigned f_new(unsigned a, unsigned b, unsigned c);
static int run(unsigned (*f)(unsigned, unsigned, unsigned), unsigned a, unsigned b, unsigned c,
               unsigned *result, unsigned *copy) {
    int i; volatile int stopped = 0;
    n = 0;
    if (setjmp(out)) stopped = 1; else *result = f(a, b, c);
    for (i = 0; i < n; i++) copy[i] = trace[i];
    return stopped ? -n : n;
}
int main(void) {
    unsigned s = 12345, k, r1 = 0, r2 = 0, t1[600], t2[600];
    for (k = 0; k < 300; k++) {
        unsigned a, b, c; int n1, n2, i;
        s = s * 1103515245u + 12345u; a = (s >> 8) % 7;
        s = s * 1103515245u + 12345u; b = (s >> 8) % 7;
        s = s * 1103515245u + 12345u; c = (s >> 8) % 7;
        n1 = run(f_orig, a, b, c, &r1, t1);
        n2 = run(f_new, a, b, c, &r2, t2);
        if (n1 != n2 || (n1 > 0 && r1 != r2)) { printf("DIFF %u %u %u: %d/%d %u/%u\n", a, b, c, n1, n2, r1, r2); return 1; }
        for (i = 0; i < (n1 < 0 ? -n1 : n1); i++)
            if (t1[i] != t2[i]) { printf("TRACE %u %u %u at %d\n", a, b, c, i); return 1; }
    }
    return 0;
}
'''


def program(rng, size):
    """A flat goto body over a, b, c, i (no declarations)."""
    labels = ['L%d' % k for k in range(max(2, size // 3))]
    where = sorted(rng.sample(range(size), len(labels)))
    out = []
    vars_ = ['a', 'b', 'c', 'i']
    for k in range(size):
        roll = rng.random()
        v, w = rng.choice(vars_), rng.choice(vars_)
        if roll < 0.45:
            op = rng.choice(['+', '-', '^', '&', '|'])
            stmt = '%s = t(%d, %s %s %du);' % (v, k, w, op, rng.randrange(1, 5))
        elif roll < 0.55:
            stmt = '%s = t(%d, %s + 1u);' % (v, k, v)
        elif roll < 0.8:
            stmt = 'if (t(%d, %s %s %s)) goto %s;' % (k, v, rng.choice(['<', '>', '==', '!=', '<=']), w,
                                                    rng.choice(labels))
        elif roll < 0.92 and k not in where:
            # Every statement but a bare goto calls t, and no label sits on
            # a bare goto, so every cycle spends the harness's call budget.
            stmt = 'goto %s;' % rng.choice(labels)
        else:
            stmt = 'return t(%d, %s);' % (k, v)
        if k in where:
            stmt = '%s: %s' % (labels[where.index(k)], stmt)
        out.append(stmt)
    out.append('return t(999, a ^ b ^ c ^ i);')
    return '\n'.join(out)


def build(body, name):
    return 'unsigned %s(unsigned a, unsigned b, unsigned c)\n{\nunsigned i = 0u;\n%s\n}\n' % (name, body)


class StructureTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('cc') or shutil.which('clang'), 'needs a host C compiler')
    def test_random_programs_behave_the_same(self):
        cc = shutil.which('cc') or shutil.which('clang')
        rng = random.Random(7)
        loops = 0
        with tempfile.TemporaryDirectory() as work:
            for case in range(250):
                body = program(rng, rng.randrange(6, 22))
                original = build(body, 'f_orig')
                ast = parse('unsigned t(unsigned, unsigned);\n' + build(body, 'f_new'))
                func = ast.ext[function_index(ast, 'f_new')]
                items = func.body.block_items
                func.body.block_items = items[:1] + structure(items[1:])
                new = c_generator.CGenerator().visit(ast)
                loops += any(isinstance(n, (c_ast.For, c_ast.While, c_ast.DoWhile))
                             for n in walk_all(func))
                src = Path(work) / 'case.c'
                src.write_text(HARNESS + 'unsigned t(unsigned, unsigned);\n' + original + new)
                exe = Path(work) / 'case'
                built = subprocess.run([cc, '-O0', '-w', '-o', str(exe), str(src)], capture_output=True, text=True)
                self.assertEqual(built.returncode, 0, built.stderr + '\n' + new)
                ran = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
                self.assertEqual(ran.returncode, 0, 'case %d: %s\n--- original\n%s\n--- structured\n%s'
                                 % (case, ran.stdout, original, new))
        self.assertGreater(loops, 50)   # the cases do exercise loop recovery


def walk_all(node):
    yield node
    for _, child in node.children():
        yield from walk_all(child)


if __name__ == '__main__':
    unittest.main()
