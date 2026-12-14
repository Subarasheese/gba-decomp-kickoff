import copy
import random
import unittest

try:
    import capstone  # noqa: F401
    import pycparser  # noqa: F401
except ImportError:
    raise unittest.SkipTest('the matcher needs pycparser and capstone')

from pycparser import c_generator

from matcher import mutate
from matcher.core import full_size, masked, score
from matcher.permute import function_index, parse

SOURCE = '''
struct Owner { unsigned char pad[4]; unsigned char anim; };
struct Sprite { unsigned int flags; struct Owner *owner; unsigned short frame; };
extern const unsigned short table[];
void func_08000100(struct Sprite *sprite, unsigned short *palette, unsigned char start)
{
    unsigned short *color = &palette[start];
    if (sprite->owner == 0 && sprite->frame != 0)
        sprite->flags |= 4;
    else
        sprite->flags &= ~4;
    sprite->frame = table[sprite->owner->anim];
    *color = *color + sprite->owner->anim;
}
'''


def function(source=SOURCE):
    ast = parse(source)
    mutate.learn_types(ast)
    return ast.ext[function_index(ast, 'func_08000100')]


def text(node):
    return c_generator.CGenerator().visit(node)


class RewriteTest(unittest.TestCase):
    def test_common_temp_loads_a_repeated_pointer_once(self):
        for seed in range(40):
            func = function()
            if not mutate.common_temp(func, random.Random(seed)):
                continue
            body = text(func)
            if 'struct Owner *tmp0' in body:
                self.assertNotIn('sprite->owner', body.split('tmp0 = ', 1)[1].split(';', 1)[1])
                return
        self.fail('no seed loaded sprite->owner into a pointer temporary')

    def test_inline_everywhere_replaces_a_pointer_local_and_folds_deref(self):
        func = function()
        self.assertTrue(mutate.inline_everywhere(func, random.Random(0)))
        body = text(func)
        self.assertNotIn('color', body)
        self.assertIn('palette[start] = palette[start] +', body)

    def test_split_and_nests_the_condition_and_copies_the_else(self):
        func = function()
        self.assertTrue(mutate.split_and(func, random.Random(0)))
        body = text(func)
        self.assertEqual(body.count('sprite->flags &= ~4'), 2)
        self.assertNotIn('&&', body)

    BRANCHES = '''
extern unsigned int gRng;
extern void func_08000200(int);
void func_08000100(short *a, int k)
{
    unsigned int rnd;
    signed char r;
    short *hp;
    int t;
    rnd = (gRng >> 16) & 15;
    if (k) { hp = &a[3]; t = *hp; } else { hp = &a[3]; t = 2; }
    r = rnd;
    r -= t;
    func_08000200(r + *hp);
}
'''

    def test_coalesce_copy_moves_the_narrow_local_to_the_value(self):
        func = function(self.BRANCHES)
        self.assertTrue(mutate.coalesce_copy(func, random.Random(0)))
        body = text(func)
        self.assertIn('r = (gRng >> 16) & 15;', body)
        self.assertNotIn('rnd', body)

    def test_coalesce_copy_takes_a_declared_copy_in_an_inner_block(self):
        source = self.BRANCHES.replace('    signed char r;\n', '').replace(
            '    r = rnd;\n    r -= t;\n    func_08000200(r + *hp);',
            '    {\n        signed char r = rnd;\n        r -= t;\n        func_08000200(r + *hp);\n    }')
        func = function(source)
        self.assertTrue(mutate.coalesce_copy(func, random.Random(0)))
        body = text(func)
        self.assertIn('r = (gRng >> 16) & 15;', body)
        self.assertIn('signed char r;', body)
        self.assertNotIn('rnd', body)
        parse(body)

    def test_coalesce_copy_folds_a_copy_that_also_subtracts(self):
        source = self.BRANCHES.replace('    r = rnd;\n    r -= t;\n', '    r = (signed char)rnd - t;\n')
        func = function(source)
        self.assertTrue(mutate.coalesce_copy(func, random.Random(0)))
        body = text(func)
        self.assertIn('r = (gRng >> 16) & 15;', body)
        self.assertIn('r -= t;', body)
        self.assertNotIn('rnd', body)

    def test_coalesce_copy_leaves_a_right_shift_of_the_copy_alone(self):
        source = self.BRANCHES.replace('    r = rnd;\n    r -= t;\n', '    r = rnd >> 2;\n')
        func = function(source)
        mutate.coalesce_copy(func, random.Random(0))
        self.assertIn('r = rnd >> 2;', text(func))

    def test_inline_everywhere_takes_a_local_set_alike_in_each_branch(self):
        for seed in range(20):
            func = function(self.BRANCHES)
            if mutate.inline_everywhere(func, random.Random(seed)) and 'hp' not in text(func):
                self.assertIn('func_08000200(r + a[3])', text(func))
                return
        self.fail('hp, set to &a[3] in both branches, was never inlined')

    SPARE = '''
struct Slot { unsigned char p[4]; unsigned char body[16]; };
extern struct Slot gSlots[];
extern void func_08000200(unsigned char *, int);
void func_08000100(int k)
{
    unsigned char *src;
    int i;
    for (i = 0; i < 4; i++)
        if (k == i)
            func_08000200(0, i);
        else
            func_08000200((unsigned char *)&gSlots[i] + 4, i);
}
'''

    def test_reuse_unused_local_holds_a_subexpression_in_a_bare_branch(self):
        for seed in range(60):
            func = function(self.SPARE)
            if mutate.reuse_unused_local(func, random.Random(seed)) and \
                    'src = (unsigned char *) (&gSlots[i])' in text(func):
                self.assertIn('func_08000200(src + 4, i)', text(func))
                parse(text(func))
                return
        self.fail('src never took (unsigned char *) &gSlots[i]')

    def test_reassociate_regroups_an_or_chain_for_a_temporary(self):
        func = function('''
struct S { unsigned int f8; };
void func_08000100(struct S *a) { a->f8 = a->f8 | (0x8000 | 0x400); }
''')
        self.assertTrue(mutate.reassociate(func, random.Random(0)))
        self.assertIn('a->f8 = (a->f8 | 0x8000) | 0x400;', text(func))

    def test_shifted_compare_tests_a_short_before_shifting_back(self):
        func = function('''
void func_08000100(int v, short *out)
{
    short lo;
    lo = v;
    if (lo < -125)
        lo = -125;
    *out = lo;
}
''')
        self.assertTrue(mutate.shifted_compare(func, random.Random(0)))
        self.assertIn('if (((int) (lo << 16)) < ((-125) << 16))', text(func))

    def test_abs_ternary_replaces_a_distance_local(self):
        func = function('''
struct S { int x; struct S *o; };
extern void func_08000200(void);
void func_08000100(struct S *p)
{
    int d;
    d = p->x - p->o->x;
    if (d < 0)
        d = p->o->x - p->x;
    if (d <= 0x47ff)
        func_08000200();
}
''')
        self.assertTrue(mutate.abs_ternary(func, random.Random(0)))
        body = text(func)
        self.assertNotIn('d', body.split('{', 1)[1].replace('func_08000200', ''))
        self.assertIn('((p->x - p->o->x) >= 0) ? (p->x - p->o->x) : (p->o->x - p->x)', body)

    def test_result_variable_sets_the_value_and_jumps_to_one_return(self):
        func = function('''
extern int gKeys;
extern void func_08000200(int);
int func_08000100(void)
{
    if (gKeys & 1) {
        func_08000200(0x66);
        goto done;
    }
    if (!(gKeys & 2))
        return 0;
    func_08000200(0x65);
done:
    return 1;
}
''')
        for seed in range(10):
            f = copy.deepcopy(func)
            if mutate.result_variable(f, random.Random(seed)) and 'result = 1;' in text(f):
                body = text(f)
                self.assertIn('result_end:\n  return result;', body)
                self.assertIn('int result;', body)
                parse(body)
                return
        self.fail('no seed rewrote the goto done')

    MIRROR = '''
struct G { int *p; unsigned short fl; };
extern struct G gG;
void func_08000100(void)
{
    struct G *g = &gG;
    unsigned short f = g->fl;
    short one, zero;
    if (!(f & 0x8000)) {
        one = 1;
        zero = 0;
        f |= one;
        g->fl = f;
        if (*g->p == 0) {
            f &= 0xFFFE;
            g->fl = f;
            if (f & 2)
                g->fl = (f | one | zero) & 0xFFFD;
        }
    }
}
'''

    def test_memory_direct_works_on_the_location_a_local_mirrors(self):
        for seed in range(20):
            func = function(self.MIRROR)
            if mutate.memory_direct(func, random.Random(seed)) and 'f' not in text(func).split('one, zero')[0][-40:]:
                body = text(func)
                if 'unsigned short f' in body:
                    continue
                self.assertIn('g->fl |= one;', body)
                self.assertIn('if (g->fl & 2)', body)
                self.assertNotIn('g->fl = f', body)
                parse(body)
                return
        self.fail('f was never replaced by g->fl')

    def test_inline_constants_takes_every_constant_local_and_folds_or_zero(self):
        func = function(self.MIRROR)
        self.assertTrue(mutate.inline_constants(func, random.Random(0)))
        body = text(func)
        self.assertIn('f |= 1;', body)
        self.assertIn('g->fl = (f | 1) & 0xFFFD;', body)
        self.assertNotIn('zero', body)

    def test_split_chain_assign_stores_twice(self):
        func = function('''
struct G { unsigned short fl; };
extern struct G gG;
void func_08000100(void) { if (gG.fl & 2) gG.fl = (gG.fl | 1) & 0xFFFD; }
''')
        self.assertTrue(mutate.split_chain_assign(func, random.Random(0)))
        body = text(func)
        self.assertIn('gG.fl |= 1;', body)
        self.assertIn('gG.fl &= 0xFFFD;', body)

    def test_swap_statements_never_moves_a_read_above_its_assignment(self):
        source = '''
extern int gA, gB;
void func_08000100(int *out)
{
    int x, y, d;
    x = gA;
    y = gB;
    d = x - y;
    *out = d;
}
'''
        for seed in range(40):
            func = function(source)
            mutate.swap_statements(func, random.Random(seed))
            body = text(func)
            self.assertLess(body.index('x = gA'), body.index('d = x - y'))
            self.assertLess(body.index('y = gB'), body.index('d = x - y'))
            self.assertLess(body.index('d = x - y'), body.index('*out = d'))

    def test_declarations_initialised_from_each_other_keep_their_order(self):
        source = '''
extern int gA, gB;
void func_08000100(int *out)
{
    int x = gA;
    int d = x - gB;
    *out = d;
}
'''
        for seed in range(40):
            for rewrite in (mutate.swap_decls, mutate.hoist_decl_init):
                func = function(source)
                rewrite(func, random.Random(seed))
                body = text(func)
                self.assertLess(body.index('x = gA'), body.index('d = x - gB'), rewrite.__name__)

    def test_every_rewrite_keeps_the_source_parseable(self):
        rng = random.Random(1)
        for _ in range(300):
            func = function()
            mutate.mutate(func, rng)
            parse(text(func))



TYPED = '''
typedef unsigned char u8;
typedef unsigned short u16;
struct Obj { u8 count; u16 frame; unsigned int flags; void *data; };
int g(int);
void func_08000100(struct Obj *obj, int base)
{
    int sum;
    u8 i;
    int copy;
    sum = base + obj->frame;
    copy = obj->count;
    for (i = 0; i < 16; i++)
        g(sum + i);
    g((u8)(sum + 1));
    g(copy);
}
'''


class ValuePreservingTest(unittest.TestCase):
    """Rewrites keep what the function does: no truncation, no change of
    signedness, no register keyword unless asked for."""

    def runs(self, rewrite, count=300):
        for seed in range(count):
            func = function(TYPED)
            if rewrite(func, random.Random(seed)):
                yield text(func)

    def test_expression_types(self):
        func = function(TYPED)
        declared = mutate.declared_names(func)
        body = func.body.block_items
        sum_rhs = body[3].rvalue                      # base + obj->frame
        self.assertEqual(mutate.expr_type(sum_rhs, declared), 's32')
        self.assertEqual(mutate.expr_type(sum_rhs.right, declared), 'u16')
        self.assertEqual(mutate.expr_type(body[4].rvalue, declared), 'u8')
        self.assertTrue(mutate.fits('u8', 's16') and mutate.fits('u16', 's32'))
        self.assertFalse(mutate.fits('u16', 'u32'))   # promotes to unsigned instead of int
        self.assertFalse(mutate.fits('s32', 'u16') or mutate.fits('ptr', 's32'))

    def test_change_type_never_truncates_or_retypes_a_stepped_counter(self):
        for body in self.runs(mutate.change_type):
            self.assertIn('int sum;', body)           # holds a 32-bit sum
            self.assertIn('u8 i;', body)              # stepped by i++: wraps differently if widened
            decl = body.split('copy;')[0].rsplit('\n', 1)[1]
            self.assertNotIn('char', decl.replace('unsigned char', ''))  # copy holds 0..255

    def test_new_temporaries_and_casts_hold_the_whole_value(self):
        for rewrite in (mutate.introduce_temp, mutate.common_temp, mutate.add_cast):
            for body in self.runs(rewrite):
                for narrow in ('(unsigned char) (sum', '(short) (sum', '(signed char) (base',
                               'unsigned short tmp0;\n  int sum'):
                    self.assertNotIn(narrow, body)

    def test_remove_cast_keeps_a_narrowing_cast(self):
        for body in self.runs(mutate.remove_cast):
            self.fail('removed the cast in g((u8)(sum + 1))')

    def test_register_is_off_by_default(self):
        self.assertFalse(list(self.runs(mutate.toggle_register, 20)))
        mutate.ALLOW_REGISTER[0] = True
        try:
            self.assertTrue(list(self.runs(mutate.toggle_register, 20)))
        finally:
            mutate.ALLOW_REGISTER[0] = False


class FullSizeTest(unittest.TestCase):
    def test_size_covers_the_trailing_pool_and_skips_inline_pool_words(self):
        import struct
        from types import SimpleNamespace
        base = 0x08000000
        # 0x00 ldr r0, [pc, #4]     -> 0x08 (inline pool, after the branch)
        # 0x02 ldr r1, [pc, #8]     -> 0x0C (trailing pool)
        # 0x04 b 0x0A
        # 0x06 nop
        # 0x08 .word 0x4BFF4BFF     (looks like ldr r3, [pc, #0x3FC])
        # 0x0C .word 0x08001234     (trailing pool, read by the load at 0x02)
        # Code only (0x0C) or code up to the inline pool (0x08): either way
        # the function spans 0x10, and the inline word is not decoded as a load.
        rom = bytearray(0x40)
        struct.pack_into('<4HI', rom, 0, 0x4801, 0x4902, 0xE001, 0x46C0, 0x4BFF4BFF)
        struct.pack_into('<I', rom, 0x0C, 0x08001234)
        project = SimpleNamespace(rom=bytes(rom), base=base)
        self.assertEqual(full_size(project, base, 0x0C), 0x10)
        self.assertEqual(full_size(project, base, 0x08), 0x10)

class ScoreTest(unittest.TestCase):
    def test_masked_linker_fields_do_not_count(self):
        expected = bytes.fromhex('00b5 00f0 00f8 01bc 0047'.replace(' ', ''))
        actual = bytes.fromhex('00b5 ffff ffff 01bc 0047'.replace(' ', ''))
        self.assertEqual(score(actual, set(range(2, 6)), expected, 0x08000000), 0)
        self.assertEqual(masked(actual, {2}), bytes.fromhex('00b500ffffff01bc0047'))

    def test_register_difference_costs_less_than_a_missing_instruction(self):
        expected = bytes.fromhex('0130 0231 7047'.replace(' ', ''))   # adds r0,#1; adds r1,#2; bx lr
        register = bytes.fromhex('0130 0232 7047'.replace(' ', ''))   # adds r2 instead of r1
        missing = bytes.fromhex('0130 7047'.replace(' ', ''))
        self.assertLess(score(register, set(), expected, 0x08000000),
                        score(missing, set(), expected, 0x08000000))


if __name__ == '__main__':
    unittest.main()


class NormalizeTest(unittest.TestCase):
    """matcher/normalize.py on lifter-style drafts."""

    def clean(self, source, call_args=None):
        from matcher import permute
        from matcher.normalize import normalize
        ast = permute.parse(source)
        index = permute.function_index(ast, 'func_08000100')
        normalize(ast, index, call_args)
        return permute.render(ast)

    def test_flag_variables_fold_into_the_branch(self):
        out = self.clean('''
void func_08000100(unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
    unsigned int z;
    unsigned int n;
    unsigned int v;
    z = (((r0 - 0x1u)) == 0);
    if (!z) goto L_end;
    n = (((r1 - 0x5u)) >> 31);
    v = ((r1 ^ 0x5u) & (r1 ^ (r1 - 0x5u))) >> 31;
    if (n != v) goto L_end;
    *(volatile unsigned char *)(r2 + 4u) = r0;
L_end:
    return;
}
''')
        self.assertIn('if (r0 != 0x1u)', out)
        self.assertIn('((int) r1) < ((int) 0x5u)', out)
        self.assertNotIn('volatile', out)
        self.assertNotIn(' z', out)

    def test_memory_reads_do_not_move_past_stores_or_calls(self):
        out = self.clean('''
extern void func_08000200(unsigned int);
void func_08000100(unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
    r1 = *(unsigned char *)(r0 + 1u);
    *(unsigned char *)(r0 + 1u) = 0;
    func_08000200(r1);
    r2 = *(unsigned char *)(r0 + 2u);
    func_08000200(0);
    *(unsigned char *)(r0 + 3u) = r2;
}
''')
        self.assertLess(out.index('r1 = '), out.index('= 0;'))
        self.assertLess(out.index('r2 = '), out.index('func_08000200(0)'))

    def test_calls_keep_only_the_arguments_the_callee_reads(self):
        out = self.clean('''
extern unsigned int func_08000200(unsigned int, unsigned int, unsigned int, unsigned int);
void func_08000100(unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
    func_08000200(r0, r1, r2, r3);
}
''', {'0x08000200': ['r0']})
        self.assertIn('func_08000200(r0);', out)
        self.assertIn('func_08000200(unsigned int);', out)
