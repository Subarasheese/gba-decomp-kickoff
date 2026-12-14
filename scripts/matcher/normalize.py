"""Deterministic cleanup of lifter drafts before the search.

The lifter's ABI drafts are register-transfer C: every flag the original
code tested is a variable (z = (r3 - 0) == 0; if (!z) goto L;), every
memory access is volatile, copies read like r0 = (r4 + 0), and every call
passes four arguments.  agbcc compiles that into flag materialisation
(movs r1, #0 / movs r1, #1 / cmp r1, #0), extra moves and blocked
combines, far from anything the random rewrites can reach.  normalize()
undoes those idioms once, keeping the meaning:

  * forward substitution: a local assigned and then read once in the same
    basic block, dead afterwards, is folded into its use (memory reads are
    not moved past stores or calls);
  * folding of the flag idioms ((a - b) == 0 -> a == b, the N != V test ->
    a signed <, a < b || a == b -> a <= b) and of identities (x + 0,
    x ^ x, x & 0, ...);
  * removal of dead stores, side-effect-free expression statements and
    unused locals;
  * volatile dropped except on I/O addresses (0x04000000-0x04FFFFFF);
  * call arguments trimmed to the registers the lifter saw each callee
    read (call_args), with the extern prototype to match.
"""
import copy

from pycparser import c_ast

from matcher.mutate import NEGATED, same, walk, put

COMPARE = {'<', '>', '<=', '>=', '==', '!='}


def constant_value(node):
    if not isinstance(node, c_ast.Constant) or node.type not in ('int', 'unsigned int', 'long int',
                                                                   'unsigned long int'):
        return None
    text = node.value.lower().rstrip('ul')
    try:
        return int(text, 0)
    except ValueError:
        return None


def zero():
    return c_ast.Constant('int', '0')


def is_const(node, value):
    return constant_value(node) == value


def signed(node):
    return c_ast.Cast(c_ast.Typename(None, [], None, c_ast.TypeDecl(None, [], None, c_ast.IdentifierType(['int']))),
                      node)


def unsigned_compare_ok(node):
    return True


def fold(node):
    """Return a simplified copy-free replacement for node, or None."""
    if isinstance(node, c_ast.BinaryOp):
        l, r, op = node.left, node.right, node.op
        # The N != V test of cmp a, K:  ((a - K) >> 31) != (((a ^ K) & (a ^ (a - K))) >> 31)
        if op in ('!=', '==') and all(isinstance(x, c_ast.BinaryOp) and x.op == '>>' and is_const(x.right, 31)
                                      for x in (l, r)):
            n, v = l.left, r.left
            if (isinstance(n, c_ast.BinaryOp) and n.op == '-' and isinstance(v, c_ast.BinaryOp) and v.op == '&'
                    and isinstance(v.left, c_ast.BinaryOp) and v.left.op == '^'
                    and isinstance(v.right, c_ast.BinaryOp) and v.right.op == '^'
                    and same(v.left.left, n.left) and same(v.left.right, n.right)
                    and same(v.right.left, n.left) and same(v.right.right, n)):
                return c_ast.BinaryOp('<' if op == '!=' else '>=', signed(n.left), signed(n.right))
        if op in ('+', '-', '|', '^', '<<', '>>') and is_const(r, 0):
            return l
        if op in ('+', '|', '^') and is_const(l, 0):
            return r
        if op in ('^', '-') and same(l, r) and not has_effects(l):
            return zero()
        if op == '&' and (is_const(r, 0) or is_const(l, 0)) and not has_effects(l) and not has_effects(r):
            return zero()
        if op in ('>>', '<<') and is_const(l, 0):
            return zero()
        if op == '*' and is_const(r, 1):
            return l
        # (a - b) == 0  ->  a == b
        if op in ('==', '!=') and is_const(r, 0) and isinstance(l, c_ast.BinaryOp) and l.op == '-':
            return c_ast.BinaryOp(op, l.left, l.right)
        # (a >> 31) != 0  ->  (int)a < 0
        if op in ('==', '!=') and is_const(r, 0) and isinstance(l, c_ast.BinaryOp) and l.op == '>>' \
                and is_const(l.right, 31):
            return c_ast.BinaryOp('<' if op == '!=' else '>=', signed(l.left), zero())
        # a < b || a == b  ->  a <= b ;  a >= b && a != b  ->  a > b
        if op in ('||', '&&') and isinstance(l, c_ast.BinaryOp) and isinstance(r, c_ast.BinaryOp) \
                and l.op in COMPARE and r.op in COMPARE:
            for x, y in ((l, r), (r, l)):
                eq = y.op == ('==' if op == '||' else '!=')
                if not eq:
                    continue
                pairs = [(x.left, x.right, y.left, y.right), (x.left, x.right, y.right, y.left)]
                if any(same(strip(a), strip(c)) and same(strip(b), strip(d)) for a, b, c, d in pairs):
                    table = {'||': {'<': '<=', '>': '>='}, '&&': {'>=': '>', '<=': '<'}}[op]
                    if x.op in table:
                        return c_ast.BinaryOp(table[x.op], x.left, x.right)
    if isinstance(node, c_ast.UnaryOp) and node.op == '!':
        e = node.expr
        if isinstance(e, c_ast.BinaryOp) and e.op in NEGATED:
            return c_ast.BinaryOp(NEGATED[e.op], e.left, e.right)
        if isinstance(e, c_ast.UnaryOp) and e.op == '!' and isinstance(e.expr, c_ast.BinaryOp) \
                and e.expr.op in COMPARE:
            return e.expr
    return None


def strip(node):
    """Drop (int)/(unsigned int) casts for operand comparison."""
    while isinstance(node, c_ast.Cast):
        node = node.expr
    return node


def simplify_all(root):
    changed = True
    while changed:
        changed = False
        for node, parent, slot in walk(root):
            if parent is None:
                continue
            new = fold(node)
            if new is not None:
                put(parent, slot, new)
                changed = True
                break


def has_effects(node):
    return any(isinstance(n, (c_ast.FuncCall, c_ast.Assignment)) or
               isinstance(n, c_ast.UnaryOp) and n.op in ('p++', '++', 'p--', '--')
               for n, _, _ in walk(node))


def reads_memory(node):
    return any(isinstance(n, (c_ast.StructRef, c_ast.ArrayRef, c_ast.FuncCall)) or
               isinstance(n, c_ast.UnaryOp) and n.op == '*' for n, _, _ in walk(node))


def is_io(node):
    return any(constant_value(n) is not None and 0x04000000 <= constant_value(n) < 0x05000000
               for n, _, _ in walk(node))


def ids_read(node, names):
    """Names (from names) the statement reads, with counts."""
    counts = {}
    for n, p, s in walk(node):
        if isinstance(n, c_ast.ID) and n.name in names:
            if isinstance(p, c_ast.Assignment) and s == 'lvalue' and p.op == '=':
                continue
            counts[n.name] = counts.get(n.name, 0) + 1
    return counts


def defined(stmt, names):
    if isinstance(stmt, c_ast.Assignment) and isinstance(stmt.lvalue, c_ast.ID) and stmt.lvalue.name in names:
        return stmt.lvalue.name
    return None


SIMPLE = (c_ast.Assignment, c_ast.FuncCall, c_ast.Goto, c_ast.Return, c_ast.EmptyStatement, c_ast.ID,
          c_ast.Constant, c_ast.Cast, c_ast.BinaryOp, c_ast.UnaryOp)


def flatten(items):
    """[(labels, stmt)] for a flat goto-structured body, or None."""
    out, labels = [], []
    for item in items:
        while isinstance(item, c_ast.Label):
            labels.append(item.name)
            item = item.stmt
        if isinstance(item, c_ast.If) and isinstance(item.iftrue, c_ast.Goto) and item.iffalse is None:
            pass
        elif not isinstance(item, SIMPLE):
            return None
        out.append((labels, item))
        labels = []
    if labels:
        out.append((labels, c_ast.EmptyStatement()))
    return out


def unflatten(flat):
    items = []
    for labels, stmt in flat:
        for name in reversed(labels):
            stmt = c_ast.Label(name, stmt)
        items.append(stmt)
    return items


def liveness(flat, names):
    where = {name: i for i, (labels, _) in enumerate(flat) for name in labels}
    succ = []
    for i, (_, s) in enumerate(flat):
        if isinstance(s, c_ast.Goto):
            succ.append([where[s.name]] if s.name in where else [])
        elif isinstance(s, c_ast.If):
            succ.append([i + 1] + ([where[s.iftrue.name]] if s.iftrue.name in where else []))
        elif isinstance(s, c_ast.Return):
            succ.append([])
        else:
            succ.append([i + 1])
    use = [set(ids_read(s, names)) for _, s in flat]
    kill = [{defined(s, names)} - {None} for _, s in flat]
    live_in = [set() for _ in flat]
    live_out = [set() for _ in flat]
    changed = True
    while changed:
        changed = False
        for i in reversed(range(len(flat))):
            out = set().union(*[live_in[j] for j in succ[i] if j < len(flat)])
            inn = use[i] | (out - kill[i])
            if out != live_out[i] or inn != live_in[i]:
                live_out[i], live_in[i], changed = out, inn, True
    return live_out


def substitute_once(flat, names):
    live_out = liveness(flat, names)
    for i, (_, s) in enumerate(flat):
        x = defined(s, names)
        if x is None or s.op != '=':
            continue
        value = s.rvalue
        if has_effects(value):
            continue
        sources = set(ids_read(value, names))
        if x in sources:
            # x = f(x); x = g(x);  ->  x = g(f(x));  (adjacent statements only)
            if i + 1 < len(flat) and not flat[i + 1][0]:
                t = flat[i + 1][1]
                if defined(t, names) == x and t.op == '=' and ids_read(t, names).get(x, 0) == 1 \
                        and not (reads_memory(value) and reads_memory(t.rvalue)):
                    if isinstance(t.rvalue, c_ast.ID):
                        t.rvalue = copy.deepcopy(value)
                    else:
                        for n, p, slot in walk(t.rvalue):
                            if isinstance(n, c_ast.ID) and n.name == x:
                                put(p, slot, copy.deepcopy(value))
                                break
                    flat[i] = (flat[i][0], c_ast.EmptyStatement())
                    return True
            continue
        memory = reads_memory(value)
        if x not in live_out[i]:
            flat[i] = (flat[i][0], c_ast.EmptyStatement())
            return True
        for j in range(i + 1, len(flat)):
            labels, t = flat[j]
            if labels:
                break
            reads = ids_read(t, names).get(x, 0)
            if reads:
                old_dead = x not in live_out[j] or (defined(t, names) == x and t.op == '=')
                if reads == 1 and old_dead:
                    for n, p, slot in walk(t):
                        if isinstance(n, c_ast.ID) and n.name == x and not (
                                isinstance(p, c_ast.Assignment) and slot == 'lvalue' and p.op == '='):
                            put(p, slot, copy.deepcopy(value))
                            break
                    flat[i] = (flat[i][0], c_ast.EmptyStatement())
                    return True
                break
            if defined(t, names) in sources or defined(t, names) == x:
                break
            # A memory read must not move past a store or any call.
            if memory and (any(isinstance(n, c_ast.FuncCall) for n, _, _ in walk(t)) or
                           isinstance(t, c_ast.Assignment) and not isinstance(t.lvalue, c_ast.ID)):
                break
            if isinstance(t, (c_ast.Goto, c_ast.If, c_ast.Return)):
                break
    return False


def successors(flat):
    where = {name: i for i, (labels, _) in enumerate(flat) for name in labels}
    succ = []
    for i, (_, s) in enumerate(flat):
        if isinstance(s, c_ast.Goto):
            succ.append([where[s.name]] if s.name in where else [])
        elif isinstance(s, c_ast.If):
            succ.append([i + 1] + ([where[s.iftrue.name]] if s.iftrue.name in where else []))
        elif isinstance(s, c_ast.Return):
            succ.append([])
        else:
            succ.append([i + 1])
    return [[j for j in js if j < len(flat)] for js in succ]


def reaching(flat, names):
    """For each statement, {name: set of defining statement indices} on entry
    (-1 stands for the value on function entry)."""
    succ = successors(flat)
    preds = [[] for _ in flat]
    for i, js in enumerate(succ):
        for j in js:
            preds[j].append(i)
    entry = {n: {-1} for n in names}
    into = [None] * len(flat)
    out = [None] * len(flat)
    changed = True
    while changed:
        changed = False
        for i, (_, s) in enumerate(flat):
            sources = [out[p] for p in preds[i] if out[p] is not None] + ([entry] if i == 0 else [])
            inn = {}
            for src in sources:
                for n, d in src.items():
                    inn.setdefault(n, set()).update(d)
            new = dict(inn)
            x = defined(s, names)
            if x is not None:
                new[x] = {i}
            if inn != into[i] or new != out[i]:
                into[i], out[i], changed = inn, new, True
    return [r or {} for r in into]


def stable_value(value, defs_count, level):
    """A constant, a once-defined local, or such a local +- a constant
    (level 1: constants only)."""
    if constant_value(value) is not None:
        return True
    if level < 2:
        return False
    if isinstance(value, c_ast.ID):
        return defs_count.get(value.name, 0) == 1
    return (isinstance(value, c_ast.BinaryOp) and value.op in ('+', '-') and isinstance(value.left, c_ast.ID)
            and defs_count.get(value.left.name, 0) == 1 and constant_value(value.right) is not None)


def propagate_once(flat, names, level):
    """Copy a stable value into every use that only its definition reaches."""
    defs_count = {}
    for _, s in flat:
        x = defined(s, names)
        if x is not None:
            defs_count[x] = defs_count.get(x, 0) + 1
    reach = reaching(flat, names)
    for i, (_, s) in enumerate(flat):
        x = defined(s, names)
        if x is None or s.op != '=' or not stable_value(s.rvalue, defs_count, level):
            continue
        base = s.rvalue.name if isinstance(s.rvalue, c_ast.ID) else (
            s.rvalue.left.name if isinstance(s.rvalue, c_ast.BinaryOp) else None)
        if base == x:
            continue
        done = False
        for j, (_, t) in enumerate(flat):
            if j == i or reach[j].get(x) != {i}:
                continue
            if base is not None and reach[j].get(base) != reach[i].get(base):
                continue
            for n, p, slot in list(walk(t)):
                if isinstance(n, c_ast.ID) and n.name == x and p is not None and not (
                        isinstance(p, c_ast.Assignment) and slot == 'lvalue'):
                    put(p, slot, copy.deepcopy(s.rvalue))
                    done = True
        if done:
            return True
    return False


def strip_volatile(root):
    for node, _, _ in walk(root):
        if isinstance(node, c_ast.Cast) and not is_io(node.expr):
            t = node.to_type.type
            while isinstance(t, (c_ast.PtrDecl, c_ast.TypeDecl)):
                if 'volatile' in getattr(t, 'quals', []):
                    t.quals = [q for q in t.quals if q != 'volatile']
                t = t.type


def trim_calls(ast, func, call_args):
    """call_args: {address: [registers]} as in the lift report."""
    arity = {}
    for address, regs in (call_args or {}).items():
        try:
            arity['func_%08X' % int(address, 16)] = len(regs)
        except (TypeError, ValueError):
            pass
    for node, _, _ in walk(func.body):
        if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID) and node.name.name in arity \
                and node.args is not None and len(node.args.exprs) > arity[node.name.name]:
            node.args.exprs = node.args.exprs[:arity[node.name.name]]
    for ext in ast.ext:
        if isinstance(ext, c_ast.Decl) and isinstance(ext.type, c_ast.FuncDecl) and ext.name in arity:
            params = ext.type.args.params if ext.type.args else []
            n = arity[ext.name]
            if len(params) > n:
                if n == 0:
                    ext.type.args.params = [c_ast.Typename(None, [], None, c_ast.TypeDecl(
                        None, [], None, c_ast.IdentifierType(['void'])))]
                else:
                    ext.type.args.params = params[:n]


def remove_unused(func):
    body = func.body.block_items or []
    used = {n.name for n, p, s in walk(func.body) if isinstance(n, c_ast.ID)}
    func.body.block_items = [d for d in body if not (isinstance(d, c_ast.Decl) and d.init is None
                                                     and d.name not in used)]


LEVELS = (0, 1, 2)


def normalize(ast, index, call_args=None, level=2, structured=False):
    """Clean the function at ast.ext[index] in place.  level 0 substitutes
    single-use values only, 1 also copies constants into every use, 2 also
    copies stable addresses (p + K).  Which suits a function varies (the
    original source may have kept a pointer local), so callers try each.
    With structured, gotos then become loops and if/else (matcher/structure.py).
    Returns True when the body was a flat goto-structured draft."""
    func = ast.ext[index]
    trim_calls(ast, func, call_args)
    simplify_all(func.body)
    items = func.body.block_items or []
    decls = [d for d in items if isinstance(d, c_ast.Decl)]
    rest = [d for d in items if not isinstance(d, c_ast.Decl)]
    flat = flatten(rest)
    if flat is None:
        strip_volatile(func.body)
        return False
    params = func.decl.type.args.params if func.decl.type.args else []
    names = {d.name for d in decls} | {p.name for p in params if getattr(p, 'name', None)}
    for _ in range(2000):
        if not substitute_once(flat, names) and not (level and propagate_once(flat, names, level)):
            break
        for _, s in flat:
            simplify_all(s)
    flat = [(labels, s) for labels, s in flat
            if labels or not (isinstance(s, c_ast.EmptyStatement) or
                              isinstance(s, (c_ast.ID, c_ast.Constant, c_ast.BinaryOp, c_ast.Cast))
                              and not has_effects(s))]
    for _, s in flat:
        simplify_all(s)
    body = unflatten(flat)
    if structured:
        from matcher.structure import structure
        body = structure(body)
    func.body.block_items = decls + body
    strip_volatile(func.body)
    remove_unused(func)
    return True
