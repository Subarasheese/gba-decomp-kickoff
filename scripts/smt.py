"""Solve concolic problems with Z3 when the search solver finds nothing.

The tracer's expressions translate to 32-bit vectors: argument registers are
32-bit variables and RAM bytes 8-bit ones. A loaded ROM word whose address
depends on the inputs becomes a table lookup over the nearby entries. A
solution is only a proposal: the caller checks it with the tracer's own
evaluator, so a translation that is not exact costs a case, not correctness.
"""

try:
    import z3
except ImportError:  # pragma: no cover - the search solver still works
    z3 = None

# Milliseconds Z3 may spend on one problem.
TIMEOUT = 250
# Expression nodes a problem may have before it is left to the search solver.
MAX_NODES = 4000
# Bounds, as powers of two, on how far each input may move from its value in
# the run, tried from the tightest.
CLOSENESS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24)
# ROM entries on each side of the current address a table lookup covers.
TABLE_REACH = 64


class Untranslatable(Exception):
    pass


def available():
    return z3 is not None


class Translator:
    def __init__(self, rom):
        self.rom = rom
        self.vars = {}
        self.memo = {}
        self.nodes = 0

    def var(self, key):
        found = self.vars.get(key)
        if found is None:
            if isinstance(key, tuple):
                found = z3.BitVec('r%d' % key[1] if key[0] == 'r' else str(key), 32)
            else:
                found = z3.BitVec('m%08x' % key, 8)
            self.vars[key] = found
        return found

    def word(self, item):
        """A 32-bit vector for a node or a concrete value."""
        if not hasattr(item, 'op'):
            return z3.BitVecVal(item & 0xFFFFFFFF, 32)
        key = id(item)
        if key in self.memo:
            return self.memo[key]
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise Untranslatable('too large')
        result = self.translate(item)
        self.memo[key] = result
        return result

    def translate(self, node):
        name = node.op
        if name == 'leaf':
            value = self.var(node.a)
            return value if value.size() == 32 else z3.ZeroExt(32 - value.size(), value)
        if name == 'bytes':
            parts = [z3.Extract(7, 0, self.word(part)) for part in node.a]
            return z3.ZeroExt(32 - 8 * len(parts), z3.Concat(*reversed(parts))) \
                if len(parts) < 4 else z3.Concat(*reversed(parts))
        if name == 'rload':
            return self.rom_load(node)
        a = self.word(node.a)
        if name == 'not':
            return ~a
        if name in ('sext', 'zext'):
            bits = node.b
            if not isinstance(bits, int) or not 0 < bits <= 32:
                raise Untranslatable(name)
            low = z3.Extract(bits - 1, 0, a)
            if bits == 32:
                return low
            return (z3.SignExt if name == 'sext' else z3.ZeroExt)(32 - bits, low)
        b = self.word(node.b)
        if name == 'add':
            return a + b
        if name == 'sub':
            return a - b
        if name == 'and':
            return a & b
        if name == 'or':
            return a | b
        if name == 'xor':
            return a ^ b
        if name == 'mul':
            return a * b
        if name == 'bic':
            return a & ~b
        amount = b & 0xFF
        if name == 'shl':
            return z3.If(z3.ULT(amount, 32), a << amount, z3.BitVecVal(0, 32))
        if name == 'lshr':
            return z3.If(z3.ULT(amount, 32), z3.LShR(a, amount), z3.BitVecVal(0, 32))
        if name == 'ashr':
            return a >> z3.If(z3.ULT(amount, 31), amount, z3.BitVecVal(31, 32))
        if name == 'ror':
            return z3.RotateRight(a, amount & 31)
        raise Untranslatable(name)

    def rom_load(self, node):
        """A ROM load at an input-dependent address, as a lookup over the
        aligned entries near the address the run used."""
        width, is_signed = node.b
        base, data = self.rom
        address = self.word(node.a)
        current = node.a.val if hasattr(node.a, 'val') else node.a
        result = z3.BitVecVal(node.val, 32)
        start = current - current % width
        for entry in range(start - TABLE_REACH * width, start + (TABLE_REACH + 1) * width, width):
            offset = entry - base
            if not 0 <= offset <= len(data) - width:
                continue
            number = int.from_bytes(data[offset:offset + width], 'little')
            if is_signed and number >> (8 * width - 1):
                number = (number - (1 << (8 * width))) & 0xFFFFFFFF
            result = z3.If(address == entry, z3.BitVecVal(number, 32), result)
        return result

    def nzcv(self, flags):
        a, b, res = self.word(flags.a), self.word(flags.b), self.word(flags.res)
        n = z3.Extract(31, 31, res) == 1
        z = res == 0
        sign = lambda x: z3.Extract(31, 31, x) == 1
        if flags.kind in ('add', 'sub'):
            other = b if flags.kind == 'add' else ~b
            wide = z3.ZeroExt(1, a) + z3.ZeroExt(1, other) + z3.BitVecVal(flags.carry, 33)
            c = z3.Extract(32, 32, wide) == 1
            if flags.kind == 'add':
                v = z3.And(sign(a) == sign(b), sign(a) != sign(res))
            else:
                v = z3.And(sign(a) != sign(b), sign(a) != sign(res))
        else:
            c, v = z3.BoolVal(bool(flags.carry)), z3.BoolVal(bool(flags.overflow))
        return n, z, c, v

    def tested(self, cond, item):
        """The value a branch condition compares, if it has one."""
        if cond in ('equal', 'jump') or not hasattr(item, 'kind'):
            return None
        if item.kind in ('add', 'sub') and hasattr(item.a, 'op'):
            return self.word(item.a)
        return self.word(item.res) if hasattr(item.res, 'op') else None

    def condition(self, cond, item, want):
        """A constraint that the condition takes the wanted outcome."""
        if cond == 'equal':
            return self.word(item) == (want & 0xFFFFFFFF)
        if cond == 'jump':
            return self.word(item) & ~1 == (want & ~1 & 0xFFFFFFFF)
        n, z, c, v = self.nzcv(item)
        held = (z, z3.Not(z), c, z3.Not(c), n, z3.Not(n), v, z3.Not(v),
                z3.And(c, z3.Not(z)), z3.Or(z3.Not(c), z), n == v, n != v,
                z3.And(z3.Not(z), n == v), z3.Or(z, n != v), z3.BoolVal(True))[cond]
        return held if want else z3.Not(held)


def solve(problem, base):
    """An input assignment that meets every condition of the problem, or None.

    Inputs the conditions do not constrain keep their base values.
    """
    if z3 is None:
        return None
    translator = Translator(problem.rom)
    try:
        constraints = [translator.condition(cond, item, held)
                       for cond, item, held in problem.prefix]
        for cond, item, want in getattr(problem, 'flipped', ()):
            constraints.append(translator.condition(cond, item, want))
        cond, item, want = problem.target
        constraints.append(translator.condition(cond, item, want))
    except (Untranslatable, z3.Z3Exception, TypeError, ValueError):
        return None
    solver = z3.Solver()
    solver.set('timeout', TIMEOUT)
    solver.add(*constraints)
    try:
        if solver.check() != z3.sat:
            return None
        model = solver.model()
        # Prefer the answer nearest the run's own values: an arbitrary one
        # often turns a counter or an index into one far out of range.
        for bits in CLOSENESS:
            solver.push()
            for key, variable in translator.vars.items():
                if key in base and bits < variable.size():
                    distance = variable - base[key] + (1 << bits)
                    solver.add(z3.ULE(distance, 2 << bits))
            if solver.check() == z3.sat:
                model = solver.model()
                break
            solver.pop()
        # Then keep the tested value itself small, as an index or a count is.
        tested = translator.tested(cond, item)
        if tested is not None:
            for bits in CLOSENESS:
                solver.push()
                solver.add(z3.ULE(tested + (1 << bits), 2 << bits))
                if solver.check() == z3.sat:
                    model = solver.model()
                    break
                solver.pop()
    except z3.Z3Exception:
        return None
    env = {}
    for key, variable in translator.vars.items():
        found = model.eval(variable, model_completion=False)
        if z3.is_bv_value(found):
            env[key] = found.as_long()
    # Keep the inputs the solution does not need at their base values.
    for key in list(env):
        if env[key] == base.get(key):
            del env[key]
    return env
