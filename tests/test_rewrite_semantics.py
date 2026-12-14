"""Differential test of the permuter's rewrites: every rewrite must keep the
function's meaning.  Random functions over memory that may alias (two
struct pointers that can be equal, a halfword pointer into a struct) and a
call that changes memory are rewritten at random; the host compiler runs the
original and the rewritten function on the same inputs and the results,
memory and call traces must agree."""
import copy
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest

try:
    import capstone  # noqa: F401
    import pycparser  # noqa: F401
except ImportError:
    raise unittest.SkipTest('the matcher needs pycparser and capstone')

from pycparser import c_generator

from matcher import mutate
from matcher.permute import function_index, parse

HEADER = '''
struct S { unsigned int a; unsigned short b; unsigned char c; unsigned char d; struct S *n; };
extern unsigned int gCount;
extern unsigned short gHalf;
extern void func_08000200(unsigned int);
'''

FIELDS = [('a', 'unsigned int'), ('b', 'unsigned short'), ('c', 'unsigned char'), ('d', 'unsigned char')]
LOCALS = [('t0', 'unsigned int'), ('t1', 'unsigned int'), ('s0', 'unsigned short'),
          ('c0', 'unsigned char'), ('i0', 'int')]


def expression(rng, depth=0, locals_=True):
    leaves = ['x', 'y', 'p->a', 'p->b', 'p->c', 'q->a', 'q->b', 'q->d',
              '*h', 'gCount', 'gHalf', 'p->n->a', str(rng.randrange(0, 9)), '0x%Xu' % rng.randrange(256)]
    if locals_:
        leaves += ['t0', 't1', 's0', 'c0', 'i0']
    if depth > 2 or rng.random() < 0.35:
        return rng.choice(leaves)
    op = rng.choice(['+', '-', '&', '|', '^', '<<', '>>', '*', '<', '==', '!='])
    left, right = expression(rng, depth + 1, locals_), expression(rng, depth + 1, locals_)
    if op in ('<<', '>>'):
        right = str(rng.randrange(0, 8))
    return '(%s %s %s)' % (left, op, right)


def statement(rng, depth=0):
    kind = rng.random()
    if kind < 0.35:
        return '%s = %s;' % (rng.choice(LOCALS[:4])[0], expression(rng))
    if kind < 0.6:
        target = rng.choice(['p->a', 'p->b', 'p->c', 'q->a', 'q->b', 'q->d', '*h', 'gCount', 'gHalf',
                             'p->n->b'])
        op = rng.choice(['=', '=', '|=', '+=', '&='])
        return '%s %s %s;' % (target, op, expression(rng))
    if kind < 0.7:
        return 'func_08000200(%s);' % expression(rng)
    if kind < 0.9 and depth < 2:
        body = ' '.join(statement(rng, depth + 1) for _ in range(rng.randrange(1, 4)))
        other = ''
        if rng.random() < 0.4:
            other = ' else { %s }' % ' '.join(statement(rng, depth + 1) for _ in range(rng.randrange(1, 3)))
        return 'if (%s) { %s }%s' % (expression(rng), body, other)
    if depth < 1:
        body = ' '.join(statement(rng, depth + 1) for _ in range(rng.randrange(1, 3)))
        return 'for (i0 = 0; i0 < %d; i0++) { %s }' % (rng.randrange(1, 4), body)
    return '%s = %s;' % (rng.choice(LOCALS[:4])[0], expression(rng))


def program(rng):
    decls = ' '.join('%s %s = %s;' % (t, n, expression(rng, locals_=False) if rng.random() < 0.5 else '0')
                     for n, t in LOCALS)
    body = ' '.join(statement(rng) for _ in range(rng.randrange(3, 9)))
    result = expression(rng)
    return HEADER + '''
unsigned int func_08000100(struct S *p, struct S *q, unsigned short *h, unsigned int x, unsigned int y)
{
    %s
    %s
    return %s;
}
''' % (decls, body, result)


HARNESS = r'''
#include <stdio.h>
#include <string.h>
struct S { unsigned int a; unsigned short b; unsigned char c; unsigned char d; struct S *n; };
unsigned int gCount; unsigned short gHalf;
static unsigned int trace[256]; static int traced;
void func_08000200(unsigned int v) { if (traced < 256) trace[traced++] = v; gCount += v | 1; }
unsigned int f_orig(struct S *, struct S *, unsigned short *, unsigned int, unsigned int);
unsigned int f_new(struct S *, struct S *, unsigned short *, unsigned int, unsigned int);
typedef unsigned int (*F)(struct S *, struct S *, unsigned short *, unsigned int, unsigned int);
static struct S mem[3]; static unsigned short spare;
static unsigned int run(F f, int setup, unsigned int x, unsigned int y, unsigned char *out, unsigned int *tr, int *nt) {
    struct S *p, *q; unsigned short *h; unsigned int r;
    memset(mem, 0, sizeof mem);
    for (int i = 0; i < 3; i++) { mem[i].a = 0x1234567u * (i + 3); mem[i].b = 0x4321 + i; mem[i].c = 7 * i + 1; mem[i].d = 3 - i; mem[i].n = &mem[(i + 1) %% 3]; }
    spare = 77; gCount = 5; gHalf = 9; traced = 0;
    p = &mem[0]; q = setup & 1 ? &mem[0] : &mem[1];
    h = setup & 2 ? &mem[setup & 1 ? 0 : 1].b : (setup & 4 ? &gHalf : &spare);
    r = f(p, q, h, x, y);
    memcpy(out, mem, sizeof mem);
    memcpy(out + sizeof mem, &gCount, 4); memcpy(out + sizeof mem + 4, &gHalf, 2); memcpy(out + sizeof mem + 6, &spare, 2);
    memcpy(tr, trace, sizeof trace); *nt = traced;
    return r;
}
int main(void) {
    static unsigned char m1[sizeof mem + 8], m2[sizeof mem + 8];
    static unsigned int t1[256], t2[256]; int n1, n2;
    unsigned int xs[] = {0, 1, 3, 0x80, 0xFFFF, 0x12345678u, 0xFFFFFFFFu};
    for (int setup = 0; setup < 8; setup++)
        for (int i = 0; i < 7; i++) {
            unsigned int x = xs[i], y = xs[(i * 3 + setup) %% 7];
            unsigned int r1 = run(f_orig, setup, x, y, m1, t1, &n1);
            unsigned int r2 = run(f_new, setup, x, y, m2, t2, &n2);
            if (r1 != r2 || memcmp(m1, m2, sizeof m1) || n1 != n2 || memcmp(t1, t2, n1 * sizeof *t1)) {
                printf("DIFF setup %%d x %%u y %%u: %%u/%%u\n", setup, x, y, r1, r2);
                return 1;
            }
        }
    return 0;
}
'''


def compiler():
    return shutil.which('cc') or shutil.which('gcc')


@unittest.skipUnless(compiler(), 'no host compiler')
class RewriteSemanticsTest(unittest.TestCase):
    CASES = int(os.environ.get('REWRITE_CASES', '150'))

    def test_rewrites_keep_meaning(self):
        rewrites = [r for r, _ in mutate.REWRITES]
        work = tempfile.mkdtemp()
        failures = []
        try:
            for case in range(self.CASES):
                rng = random.Random(case)
                source = program(rng)
                ast = parse(source)
                mutate.learn_types(ast)
                index = function_index(ast, 'func_08000100')
                original = c_generator.CGenerator().visit(ast.ext[index])
                func = copy.deepcopy(ast.ext[index])
                applied = []
                for _ in range(rng.randrange(1, 6)):
                    rewrite = rng.choice(rewrites)
                    trial = copy.deepcopy(func)
                    try:
                        changed = rewrite(trial, random.Random(rng.random()))
                    except Exception:
                        continue
                    if changed:
                        func = trial
                        applied.append(rewrite.__name__)
                if not applied:
                    continue
                new = c_generator.CGenerator().visit(func)
                text = HEADER + re.sub(r'\bfunc_08000100\b', 'f_orig', original, count=1) + '\n' + \
                    re.sub(r'\bfunc_08000100\b', 'f_new', new, count=1) + '\n'
                path = os.path.join(work, 'case.c')
                with open(path, 'w') as f:
                    f.write(text)
                with open(os.path.join(work, 'main.c'), 'w') as f:
                    f.write(HARNESS.replace('%%', '%'))
                exe = os.path.join(work, 'a.out')
                built = subprocess.run([compiler(), '-O0', '-w', '-fno-strict-aliasing', '-o', exe, path,
                                        os.path.join(work, 'main.c')], capture_output=True, text=True)
                if built.returncode:
                    failures.append('case %d (%s) does not compile:\n%s\n%s' % (
                        case, applied, built.stderr[-1500:], new))
                    continue
                try:
                    ran = subprocess.run([exe], capture_output=True, text=True, timeout=20)
                except subprocess.TimeoutExpired:
                    failures.append('case %d %s: hangs\n--- original\n%s\n--- rewritten\n%s' % (
                        case, applied, original, new))
                    continue
                if ran.returncode:
                    failures.append('case %d %s: %s\n--- original\n%s\n--- rewritten\n%s' % (
                        case, applied, ran.stdout.strip(), original, new))
                if len(failures) >= 3:
                    break
        finally:
            shutil.rmtree(work)
        self.assertEqual(failures, [], '\n\n'.join(failures))


if __name__ == '__main__':
    unittest.main()
