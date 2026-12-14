"""Random source rewrites that change how agbcc compiles a function.

Each rewrite is one that has decided real matches: operand order,
temporaries, types, nesting of conditions, statement order, loop forms and
the spelling of an operation.  A rewrite must keep what the function does.
A candidate that compiles to the ROM's bytes is right whatever it says, but
one that computes something else can score closer than any correct program
and hold the search in a corner where no match exists.  So a type is only
given to a value when it holds every value it may get and promotes the same
way in arithmetic (see fits); where the type of an expression is unknown the
rewrite is not made.  `register` is off unless asked for (ALLOW_REGISTER).
"""
import copy
import random

from pycparser import c_ast, c_generator

INT_TYPES = [['unsigned', 'char'], ['signed', 'char'], ['unsigned', 'short'], ['short'],
             ['unsigned', 'int'], ['int'], ['char']]
COMMUTATIVE = {'+', '*', '&', '|', '^', '==', '!='}
FLIPPED = {'<': '>', '>': '<', '<=': '>=', '>=': '<='}
NEGATED = {'<': '>=', '>=': '<', '>': '<=', '<=': '>', '==': '!=', '!=': '=='}
COMPOUND = {'+=': '+', '-=': '-', '*=': '*', '&=': '&', '|=': '|', '^=': '^',
            '<<=': '<<', '>>=': '>>'}


def walk(node, parent=None, slot=None):
    """Yield (node, parent, slot) for every node; slot is the attribute
    name, or (name, index) for a list member."""
    yield node, parent, slot
    for name in node.__slots__:
        if name in ('coord', '__weakref__', 'attributes'):
            continue
        value = getattr(node, name, None)
        if isinstance(value, c_ast.Node):
            yield from walk(value, node, name)
        elif isinstance(value, list):
            for i, item in enumerate(value):
                if isinstance(item, c_ast.Node):
                    yield from walk(item, node, (name, i))


def put(parent, slot, new):
    if isinstance(slot, tuple):
        getattr(parent, slot[0])[slot[1]] = new
    else:
        setattr(parent, slot, new)


def compounds(func):
    return [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.Compound)
            and n.block_items]


def expressions(func):
    kinds = (c_ast.BinaryOp, c_ast.UnaryOp, c_ast.ArrayRef, c_ast.StructRef, c_ast.Cast,
             c_ast.FuncCall, c_ast.ID, c_ast.Constant, c_ast.TernaryOp)
    return [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, kinds)
            and not isinstance(p, (c_ast.Decl, c_ast.Typename)) and s not in ('name', 'field')
            or isinstance(n, c_ast.StructRef) and s == 'name']


def local_decls(func):
    return [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.Decl)
            and isinstance(n.type, c_ast.TypeDecl) and isinstance(n.type.type, c_ast.IdentifierType)]


def all_locals(func):
    """Every variable declared in the function body."""
    return [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.Decl) and n.name
            and isinstance(n.type, (c_ast.TypeDecl, c_ast.PtrDecl))]


def int_typename(names):
    return c_ast.Typename(None, [], None, c_ast.TypeDecl(None, [], None, c_ast.IdentifierType(list(names))))


def new_name(func, stem='tmp'):
    used = {n.name for n, _, _ in walk(func) if isinstance(n, (c_ast.ID, c_ast.Decl))}
    i = 0
    while f'{stem}{i}' in used:
        i += 1
    return f'{stem}{i}'


def decl(name, names, init=None):
    return c_ast.Decl(name, [], None, [], [], c_ast.TypeDecl(name, [], None, c_ast.IdentifierType(list(names))),
                      init, None)


def first_statement_index(block):
    i = 0
    while i < len(block.block_items) and isinstance(block.block_items[i], c_ast.Decl):
        i += 1
    return i


# ---------------------------------------------------------------- rewrites

def swap_commutative(func, rng):
    ops = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.BinaryOp) and n.op in COMMUTATIVE]
    if not ops:
        return False
    op = rng.choice(ops)
    op.left, op.right = op.right, op.left
    return True


def flip_comparison(func, rng):
    ops = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.BinaryOp) and n.op in FLIPPED]
    if not ops:
        return False
    op = rng.choice(ops)
    op.op, op.left, op.right = FLIPPED[op.op], op.right, op.left
    return True


def change_type(func, rng):
    decls = [d for d in local_decls(func) if canonical(d[0].type) in RANGES]
    if not decls:
        return False
    node = rng.choice(decls)[0]
    old = canonical(node.type)
    choices = [t for t in RANGES if t != old and retype_is_safe(func, node.name, old, t)]
    if not choices:
        return False
    node.type.type.names = list(NAMES[rng.choice(choices)])
    return True


def written(statement):
    """Names a simple statement assigns or steps."""
    names = set()
    for node, _, _ in walk(statement):
        if isinstance(node, c_ast.Assignment) and isinstance(node.lvalue, c_ast.ID):
            names.add(node.lvalue.name)
        elif isinstance(node, c_ast.UnaryOp) and node.op in ('p++', '++', 'p--', '--') \
                and isinstance(node.expr, c_ast.ID):
            names.add(node.expr.name)
    return names


def uses(node, name):
    return any(isinstance(n, c_ast.ID) and n.name == name for n, _, _ in walk(node))


def has_effects(node):
    """Calls, assignments or steps anywhere in node."""
    return any(isinstance(n, (c_ast.FuncCall, c_ast.Assignment)) or
               isinstance(n, c_ast.UnaryOp) and n.op in ('p++', '++', 'p--', '--') for n, _, _ in walk(node))


def stores(node):
    """Whether node stores to memory or calls a function."""
    return bool(memory_stores(node))


def independent(a, b, declared=None):
    """Swapping the two statements cannot change what either computes:
    neither writes a name the other mentions, and neither stores to memory
    the other reads or stores (a call counts as storing anywhere)."""
    if any(uses(b, n) for n in written(a)) or any(uses(a, n) for n in written(b)):
        return False
    declared = GLOBALS if declared is None else declared
    sa, sb = memory_stores(a, declared), memory_stores(b, declared)
    if not sa and not sb:
        return True
    ra, rb = memory_reads(a, declared), memory_reads(b, declared)
    return not clobbers(sa, rb + sb, declared) and not clobbers(sb, ra + sa, declared)


def swap_decls(func, rng):
    # Not when the second is initialised from the first.
    def swappable(first, second):
        if second.init is not None and uses(second.init, first.name):
            return False
        if first.init is not None and uses(first.init, second.name):
            return False            # it would name the other declaration
        if first.init is not None and second.init is not None:
            return independent(first.init, second.init)
        return True

    pairs = [(b, i) for b, _, _ in compounds(func) for i in range(len(b.block_items) - 1)
             if isinstance(b.block_items[i], c_ast.Decl) and isinstance(b.block_items[i + 1], c_ast.Decl)
             and swappable(b.block_items[i], b.block_items[i + 1])]
    if not pairs:
        return False
    block, i = rng.choice(pairs)
    items = block.block_items
    items[i], items[i + 1] = items[i + 1], items[i]
    return True


def swap_statements(func, rng):
    simple = (c_ast.Assignment, c_ast.FuncCall, c_ast.UnaryOp)
    pairs = [(b, i) for b, _, _ in compounds(func) for i in range(len(b.block_items) - 1)
             if isinstance(b.block_items[i], simple) and isinstance(b.block_items[i + 1], simple)
             and independent(b.block_items[i], b.block_items[i + 1])]
    if not pairs:
        return False
    block, i = rng.choice(pairs)
    items = block.block_items
    items[i], items[i + 1] = items[i + 1], items[i]
    return True


def unconditional(func):
    """Expressions evaluated whenever their statement runs, with the
    statement's block and index."""
    found = []
    for block, _, _ in compounds(func):
        for index, stmt in enumerate(block.block_items):
            if isinstance(stmt, c_ast.Decl):
                continue
            roots = []
            if isinstance(stmt, c_ast.Assignment):
                roots = [stmt.rvalue]
            elif isinstance(stmt, (c_ast.If, c_ast.Switch)):
                roots = [stmt.cond]
            elif isinstance(stmt, c_ast.Return) and stmt.expr is not None:
                roots = [stmt.expr]
            elif isinstance(stmt, c_ast.FuncCall) and stmt.args:
                roots = list(stmt.args.exprs)
            for root in roots:
                stack = [(root, None, None)]
                while stack:
                    node, parent, slot = stack.pop()
                    found.append((node, parent, slot, root, stmt, block, index))
                    if isinstance(node, c_ast.BinaryOp) and node.op not in ('&&', '||'):
                        stack += [(node.left, node, 'left'), (node.right, node, 'right')]
                    elif isinstance(node, c_ast.BinaryOp):
                        stack.append((node.left, node, 'left'))
                    elif isinstance(node, (c_ast.Cast, c_ast.UnaryOp)) and node.expr is not None \
                            and getattr(node, 'op', '') not in ('sizeof', '&'):
                        stack.append((node.expr, node, 'expr'))
                    elif isinstance(node, c_ast.ArrayRef):
                        stack += [(node.name, node, 'name'), (node.subscript, node, 'subscript')]
                    elif isinstance(node, c_ast.StructRef) and node.type == '->':
                        stack.append((node.name, node, 'name'))
    return found


def introduce_temp(func, rng):
    """Move a subexpression into a new local assigned just before."""
    choices = [c for c in unconditional(func)
               if not isinstance(c[0], (c_ast.Constant, c_ast.ID)) and c[1] is not None]
    if not choices:
        return False
    node, parent, slot, root, stmt, block, index = rng.choice(choices)
    is_pointer = isinstance(parent, (c_ast.StructRef, c_ast.ArrayRef)) and slot == 'name'
    name = new_name(func)
    body = func.body
    if is_pointer:
        # A pointer: keep its type by declaring it from a typeof-free copy.
        typ = pointer_type_of(func, node)
        if typ is None:
            return False
        new_decl = c_ast.Decl(name, [], None, [], [], rename_type(copy.deepcopy(typ), name), None, None)
    else:
        holders = holder_types(expr_type(node, declared_names(func)))
        if not holders:
            return False
        new_decl = decl(name, NAMES[rng.choice(holders)])
    body.block_items.insert(first_statement_index(body), new_decl)
    if block is body:
        index += 1
    block.block_items.insert(index, c_ast.Assignment('=', c_ast.ID(name), node))
    put(parent, slot, c_ast.ID(name))
    return True


def rename_type(typ, name):
    node = typ
    while not isinstance(node, c_ast.TypeDecl):
        node = node.type
    node.declname = name
    return typ


def value_type(value, declared):
    """The full declared type of a pointer-valued expression, when known."""
    if isinstance(value, c_ast.Cast):
        return value.to_type.type
    if isinstance(value, c_ast.UnaryOp) and value.op == '&':
        inner = node_type(value.expr, declared)
        return c_ast.PtrDecl([], copy.deepcopy(inner)) if inner is not None else None
    if isinstance(value, c_ast.BinaryOp) and value.op in ('+', '-'):
        left = value_type(value.left, declared)
        if isinstance(left, c_ast.PtrDecl):
            return left
    typ = node_type(value, declared)
    if isinstance(typ, c_ast.ArrayDecl):
        return c_ast.PtrDecl([], copy.deepcopy(typ.type))
    return typ


def constant_value(node):
    text = node.value.lower().rstrip('ul')
    try:
        return int(text, 0) if not (len(text) > 1 and text[0] == '0' and text[1].isdigit()) else int(text, 8)
    except ValueError:
        return None


def as_local(func, name, value):
    """value as it would read back from local `name` once stored there: the
    value itself when the local holds it unchanged and it promotes the same
    way, else value cast to the local's type; None when the type is unknown."""
    declared = declared_names(func)
    typ = declared.get(name)
    if not isinstance(typ, (c_ast.TypeDecl, c_ast.PtrDecl)):
        return None
    held = canonical(typ)
    if held is None:
        return None
    vt = expr_type(value, declared)
    if held == 'ptr':
        gen = c_generator.CGenerator()
        source = value_type(value, declared)
        if vt == 'ptr' and source is not None and \
                gen.visit(rename_type(copy.deepcopy(source), None)) == gen.visit(rename_type(copy.deepcopy(typ), None)):
            return value
    elif vt is not None and fits(vt, held):
        return value
    elif isinstance(value, c_ast.Constant) and vt is not None and promote(vt) == promote(held):
        number = constant_value(value)
        if number is not None and RANGES[held][0] <= number <= RANGES[held][1]:
            return value
    return c_ast.Cast(c_ast.Typename(None, [], None, rename_type(copy.deepcopy(typ), None)), value)


def pointer_type_of(func, node):
    """The declared type of a pointer expression: a variable or parameter,
    or a struct field reached through one."""
    declared = {n.name: n.type for n, _, _ in walk(func) if isinstance(n, c_ast.Decl) and n.name}
    typ = type_of(node, declared)
    return typ if isinstance(typ, c_ast.PtrDecl) else None


def type_of(node, declared):
    if isinstance(node, c_ast.ID):
        return declared.get(node.name)
    if isinstance(node, c_ast.StructRef):
        base = type_of(node.name, declared)
        if node.type == '->':
            base = base.type if isinstance(base, (c_ast.PtrDecl, c_ast.ArrayDecl)) else None
        struct = struct_of(base)
        for field in (struct.decls or []) if struct is not None else []:
            if field.name == node.field.name:
                return field.type
    return None


def struct_of(typ):
    if isinstance(typ, c_ast.TypeDecl):
        typ = typ.type
    if isinstance(typ, c_ast.IdentifierType) and len(typ.names) == 1:
        typ = TYPEDEFS.get(typ.names[0])
        if isinstance(typ, c_ast.TypeDecl):
            typ = typ.type
    if isinstance(typ, c_ast.Struct):
        return typ if typ.decls is not None else STRUCTS.get(typ.name)
    return None


LEARNED = [None]
STRUCTS = {}
TYPEDEFS = {}


def learn_types(ast):
    """Struct definitions, typedefs, globals and prototypes of the file."""
    STRUCTS.clear()
    TYPEDEFS.clear()
    GLOBALS.clear()
    for node, _, _ in walk(ast):
        if isinstance(node, c_ast.Struct) and node.name and node.decls is not None:
            STRUCTS[node.name] = node
        elif isinstance(node, c_ast.Typedef):
            TYPEDEFS[node.name] = node.type
    for node in ast.ext:
        if isinstance(node, c_ast.Decl) and node.name:
            GLOBALS[node.name] = node.type
        elif isinstance(node, c_ast.FuncDef):
            GLOBALS[node.decl.name] = node.decl.type


GLOBALS = {}
ALLOW_REGISTER = [False]

# ------------------------------------------------------------ value types
# Integer types as agbcc sees them (ARM: plain char is unsigned).
RANGES = {'u8': (0, 0xFF), 's8': (-0x80, 0x7F), 'u16': (0, 0xFFFF), 's16': (-0x8000, 0x7FFF),
          'u32': (0, 0xFFFFFFFF), 's32': (-0x80000000, 0x7FFFFFFF)}
SPELLED = {('unsigned', 'char'): 'u8', ('char',): 'u8', ('signed', 'char'): 's8',
           ('unsigned', 'short'): 'u16', ('short',): 's16', ('signed', 'short'): 's16',
           ('short', 'int'): 's16', ('unsigned', 'short', 'int'): 'u16',
           ('unsigned', 'int'): 'u32', ('unsigned',): 'u32', ('unsigned', 'long'): 'u32',
           ('int',): 's32', ('signed',): 's32', ('signed', 'int'): 's32', ('long',): 's32',
           ('long', 'int'): 's32'}
NAMES = {'u8': ['unsigned', 'char'], 's8': ['signed', 'char'], 'u16': ['unsigned', 'short'],
         's16': ['short'], 'u32': ['unsigned', 'int'], 's32': ['int']}


def canonical(typ, depth=0):
    """'u8' .. 's32' for an integer type, 'ptr' for a pointer or array, else None."""
    if depth > 8 or typ is None:
        return None
    if isinstance(typ, (c_ast.PtrDecl, c_ast.ArrayDecl)):
        return 'ptr'
    if isinstance(typ, c_ast.Typename):
        return canonical(typ.type, depth + 1)
    if isinstance(typ, c_ast.TypeDecl):
        typ = typ.type
    if isinstance(typ, c_ast.IdentifierType):
        names = tuple(n for n in typ.names if n not in ('volatile', 'const'))
        if names in SPELLED:
            return SPELLED[names]
        if len(names) == 1 and names[0] in TYPEDEFS:
            return canonical(TYPEDEFS[names[0]], depth + 1)
    return None


def promote(t):
    return 's32' if t in ('u8', 's8', 'u16', 's16') else t


def fits(value, holder):
    """Whether a value of type `value` keeps its meaning in type `holder`:
    the holder has room for every value and promotes the same way."""
    if value is None or holder is None:
        return False
    if value == 'ptr' or holder == 'ptr':
        return value == holder
    lo, hi = RANGES[value]
    hlo, hhi = RANGES[holder]
    return hlo <= lo and hi <= hhi and promote(value) == promote(holder)


def declared_names(func):
    names = dict(GLOBALS)
    for node, _, _ in walk(func.decl):
        if isinstance(node, c_ast.Decl) and node.name and node is not func.decl:
            names[node.name] = node.type
    for node, _, _ in walk(func.body):
        if isinstance(node, c_ast.Decl) and node.name:
            names[node.name] = node.type
    return names


def constant_type(node):
    if node.type != 'int':
        return 's32' if node.type == 'char' else None
    text = node.value.lower().rstrip('l')
    unsigned = text.endswith('u')
    text = text.rstrip('u').rstrip('l')
    try:
        value = int(text, 0) if not (len(text) > 1 and text[0] == '0' and text[1].isdigit()) else int(text, 8)
    except ValueError:
        return None
    if unsigned or value > 0x7FFFFFFF:
        return 'u32' if value <= 0xFFFFFFFF else None
    return 's32'


def pointee(typ):
    while isinstance(typ, c_ast.TypeDecl) and isinstance(typ.type, c_ast.IdentifierType) \
            and len(typ.type.names) == 1 and typ.type.names[0] in TYPEDEFS:
        typ = TYPEDEFS[typ.type.names[0]]
    return typ.type if isinstance(typ, (c_ast.PtrDecl, c_ast.ArrayDecl)) else None


def node_type(node, declared):
    """The declared type node of an lvalue-like expression, when known."""
    if isinstance(node, c_ast.ID):
        return declared.get(node.name)
    if isinstance(node, c_ast.StructRef):
        base = node_type(node.name, declared)
        if node.type == '->':
            base = pointee(base)
        struct = struct_of(base)
        for field in (struct.decls or []) if struct is not None else []:
            if field.name == node.field.name:
                return field.type
        return None
    if isinstance(node, c_ast.ArrayRef):
        return pointee(node_type(node.name, declared))
    if isinstance(node, c_ast.UnaryOp) and node.op == '*':
        return pointee(node_type(node.expr, declared))
    if isinstance(node, c_ast.Cast):
        return node.to_type.type
    return None


def expr_type(node, declared):
    """The C type of an expression as 'u8' .. 's32' / 'ptr', or None."""
    if isinstance(node, c_ast.Constant):
        return constant_type(node)
    if isinstance(node, (c_ast.ID, c_ast.StructRef, c_ast.ArrayRef)):
        return canonical(node_type(node, declared))
    if isinstance(node, c_ast.Cast):
        return canonical(node.to_type)
    if isinstance(node, c_ast.UnaryOp):
        if node.op == '*':
            return canonical(node_type(node, declared))
        if node.op == '&':
            return 'ptr'
        if node.op == '!':
            return 's32'
        if node.op == 'sizeof':
            return 'u32'
        inner = expr_type(node.expr, declared)
        if node.op in ('p++', 'p--', '++', '--'):
            return inner
        return promote(inner) if inner != 'ptr' else None
    if isinstance(node, c_ast.BinaryOp):
        if node.op in ('<', '>', '<=', '>=', '==', '!=', '&&', '||'):
            return 's32'
        left, right = expr_type(node.left, declared), expr_type(node.right, declared)
        if node.op in ('<<', '>>'):
            return promote(left) if left not in (None, 'ptr') and right not in (None, 'ptr') else None
        if left is None or right is None:
            return None
        if 'ptr' in (left, right):
            if node.op == '-' and left == right == 'ptr':
                return 's32'
            return 'ptr' if node.op in ('+', '-') and left != right else None
        left, right = promote(left), promote(right)
        return 'u32' if 'u32' in (left, right) else 's32'
    if isinstance(node, c_ast.TernaryOp):
        a, b = expr_type(node.iftrue, declared), expr_type(node.iffalse, declared)
        if a is None or b is None:
            return None
        if a == 'ptr' or b == 'ptr':
            return 'ptr' if a == b else None
        a, b = promote(a), promote(b)
        return 'u32' if 'u32' in (a, b) else 's32'
    if isinstance(node, c_ast.Assignment):
        return expr_type(node.lvalue, declared)
    if isinstance(node, c_ast.FuncCall) and isinstance(node.name, c_ast.ID):
        typ = declared.get(node.name.name)
        return canonical(typ.type) if isinstance(typ, c_ast.FuncDecl) else None
    return None


def holder_types(value):
    """Integer types that hold a value of type `value` without changing it."""
    return [t for t in RANGES if fits(value, t)]


def retype_is_safe(func, name, old, new):
    """Whether local `name` may change from type `old` to `new`: every value
    written to it fits both, nothing steps or compounds it, and its address
    is not taken."""
    if not (old in RANGES and new in RANGES and promote(old) == promote(new)):
        return False
    declared = declared_names(func)
    for node, _, _ in walk(func.body):
        if isinstance(node, c_ast.Decl) and node.name == name and node.init is not None:
            value = expr_type(node.init, declared)
            if not (fits_value(value, old) and fits_value(value, new)):
                return False
        elif isinstance(node, c_ast.Assignment) and isinstance(node.lvalue, c_ast.ID) \
                and node.lvalue.name == name:
            if node.op != '=':
                return False
            value = expr_type(node.rvalue, declared)
            if not (fits_value(value, old) and fits_value(value, new)):
                return False
        elif isinstance(node, c_ast.UnaryOp) and node.op in ('p++', 'p--', '++', '--', '&') \
                and isinstance(node.expr, c_ast.ID) and node.expr.name == name:
            return False
    return True


def fits_value(value, holder):
    """Whether storing a value of type `value` in `holder` keeps the value."""
    if value is None or holder is None or 'ptr' in (value, holder):
        return False
    lo, hi = RANGES[value]
    hlo, hhi = RANGES[holder]
    return hlo <= lo and hi <= hhi


def common_temp(func, rng):
    """Load an expression that occurs more than once into a new local
    before its first use, and use the local everywhere."""
    from pycparser import c_generator
    gen = c_generator.CGenerator()
    kinds = (c_ast.StructRef, c_ast.ArrayRef, c_ast.BinaryOp, c_ast.UnaryOp, c_ast.Cast)
    groups = {}
    order = []
    for node, parent, slot in walk(func.body):
        if not isinstance(node, kinds) or parent is None or isinstance(parent, (c_ast.Decl, c_ast.Typename)):
            continue
        if isinstance(parent, c_ast.Assignment) and slot == 'lvalue':
            continue
        if isinstance(node, c_ast.UnaryOp) and node.op in ('p++', '++', 'p--', '--', '&', 'sizeof'):
            continue
        if any(isinstance(n, (c_ast.FuncCall, c_ast.Assignment)) or isinstance(n, c_ast.UnaryOp)
               and n.op in ('p++', '++', 'p--', '--') for n, _, _ in walk(node)):
            continue
        key = gen.visit(node)
        if key not in groups:
            order.append(key)
        groups.setdefault(key, []).append((node, parent, slot))
    keys = [k for k in order if len(groups[k]) > 1]
    if not keys:
        return False
    assigned_all = set()
    for node, _, _ in walk(func.body):
        if isinstance(node, (c_ast.Assignment, c_ast.UnaryOp)):
            assigned_all |= written(node)
    # The occurrences must all have one value: nothing in the expression is
    # ever assigned, and it reads no memory the function could change.
    keys = [k for k in keys if stable_everywhere(func, groups[k][0][0], assigned_all)]
    if not keys:
        return False
    key = rng.choice(keys)
    sites = groups[key]
    first = sites[0][0]
    # The innermost block with a statement holding the first use such that
    # every use is in that statement or a later one of the block: the value
    # is computed on every path to every use.
    holder = None
    ids = {id(node) for node, _, _ in sites}
    for block, _, _ in compounds(func):
        items = block.block_items or []
        for index, stmt in enumerate(items):
            if isinstance(stmt, c_ast.Decl) or not any(n is first for n, _, _ in walk(stmt)):
                continue
            covered = {id(n) for item in items[index:] for n, _, _ in walk(item)}
            if not ids <= covered:
                continue
            if holder is None or any(n is block for n, _, _ in walk(holder[0].block_items[holder[1]])):
                holder = (block, index)
    if holder is None:
        return False
    name = new_name(func)
    typ = pointer_type_of(func, first)
    if typ is not None:
        new_decl = c_ast.Decl(name, [], None, [], [], rename_type(copy.deepcopy(typ), name), None, None)
    else:
        holders = holder_types(expr_type(first, declared_names(func)))
        if not holders:
            return False
        new_decl = decl(name, NAMES[rng.choice(holders)])
    block, index = holder
    body = func.body
    assignment = c_ast.Assignment('=', c_ast.ID(name), copy.deepcopy(first))
    for node, parent, slot in sites:
        put(parent, slot, c_ast.ID(name))
    body.block_items.insert(first_statement_index(body), new_decl)
    if block is body:
        index += 1
    block.block_items.insert(index, assignment)
    return True


def is_zero(node):
    return isinstance(node, c_ast.Constant) and node.type == 'int' and node.value in ('0', '0x0')


def simplify(func):
    """Fold *&x and &*x into x, and x | 0, x ^ 0, x + 0, x - 0 into x,
    which inlining leaves behind."""
    changed = True
    while changed:
        changed = False
        for node, parent, slot in walk(func.body):
            if parent is None:
                continue
            if (isinstance(node, c_ast.UnaryOp) and node.op in ('*', '&') and isinstance(node.expr, c_ast.UnaryOp)
                    and {node.op, node.expr.op} == {'*', '&'}):
                put(parent, slot, node.expr.expr)
                changed = True
                break
            if isinstance(node, c_ast.BinaryOp) and node.op in ('|', '^', '+', '-'):
                if is_zero(node.right):
                    put(parent, slot, node.left)
                    changed = True
                    break
                if is_zero(node.left) and node.op != '-':
                    put(parent, slot, node.right)
                    changed = True
                    break


def address_form(func, rng):
    """&a[i]  <->  a + i"""
    found = [(n, p, s) for n, p, s in walk(func.body) if p is not None and (
        isinstance(n, c_ast.UnaryOp) and n.op == '&' and isinstance(n.expr, c_ast.ArrayRef)
        or isinstance(n, c_ast.BinaryOp) and n.op == '+' and isinstance(n.left, c_ast.ID)
        and pointer_type_of(func, n.left) is not None)]
    if not found:
        return False
    node, parent, slot = rng.choice(found)
    if isinstance(node, c_ast.UnaryOp):
        put(parent, slot, c_ast.BinaryOp('+', node.expr.name, node.expr.subscript))
    else:
        put(parent, slot, c_ast.UnaryOp('&', c_ast.ArrayRef(node.left, node.right)))
    return True


def memory_reads(node, declared=None):
    """The memory locations node reads: dereferences, element and member
    accesses and globals, not counting an access whose address is taken
    (&a[i] reads nothing, &p->q->x reads p->q)."""
    declared = GLOBALS if declared is None else declared
    found = []

    def is_global(name):
        typ = declared.get(name)
        return name in GLOBALS and declared.get(name) is GLOBALS.get(name) \
            and not isinstance(typ, (c_ast.FuncDecl, c_ast.ArrayDecl))

    def visit(n, addressed=False):
        if isinstance(n, c_ast.FuncCall):
            if n.args is not None:
                visit(n.args)
            return
        if isinstance(n, c_ast.UnaryOp) and n.op == '&':
            visit(n.expr, True)
            return
        if isinstance(n, c_ast.UnaryOp) and n.op == '*':
            if not addressed:
                found.append(n)
            visit(n.expr)
            return
        if isinstance(n, c_ast.StructRef):
            if not addressed:
                found.append(n)
            visit(n.name, n.type == '.')
            return
        if isinstance(n, c_ast.ArrayRef):
            if not addressed:
                found.append(n)
            base = n.name
            array = isinstance(base, c_ast.ID) and isinstance(declared.get(base.name), c_ast.ArrayDecl)
            visit(base, array)
            visit(n.subscript)
            return
        if isinstance(n, c_ast.ID):
            if not addressed and is_global(n.name):
                found.append(n)
            return
        if isinstance(n, (c_ast.Typename, c_ast.Decl)) and not isinstance(n, c_ast.Decl):
            return
        for _, child in n.children():
            if isinstance(n, c_ast.Cast) and child is n.to_type:
                continue
            visit(child)

    visit(node)
    return found


def memory_stores(node, declared=None):
    """Locations node stores to, and the string 'call' for each call."""
    declared = GLOBALS if declared is None else declared
    found = []
    for n, _, _ in walk(node):
        if isinstance(n, c_ast.FuncCall):
            found.append('call')
        elif isinstance(n, c_ast.Assignment):
            target = n.lvalue
        elif isinstance(n, c_ast.UnaryOp) and n.op in ('p++', '++', 'p--', '--'):
            target = n.expr
        else:
            continue
        if isinstance(n, c_ast.FuncCall):
            continue
        if isinstance(target, c_ast.ID) and not (target.name in GLOBALS and declared.get(target.name) is GLOBALS.get(target.name)):
            continue
        found.append(target)
    return found


def through_cast(node):
    return any(isinstance(n, c_ast.Cast) for n, _, _ in walk(node))


def root_id(node):
    while isinstance(node, (c_ast.StructRef, c_ast.ArrayRef)) and \
            (not isinstance(node, c_ast.StructRef) or node.type == '.'):
        node = node.name
    return node.name if isinstance(node, c_ast.ID) else None


SIZE_CLASS = {'u8': 1, 's8': 1, 'u16': 2, 's16': 2, 'u32': 4, 's32': 4, 'ptr': 'ptr'}


def may_alias(store, read, declared):
    """Whether a store to `store` can change what reading `read` gives."""
    if isinstance(store, str) or isinstance(read, str):
        return True
    if isinstance(store, c_ast.StructRef) and isinstance(read, c_ast.StructRef):
        if store.field.name != read.field.name:
            return False
    if isinstance(store, c_ast.ID) and isinstance(read, c_ast.ID):
        return store.name == read.name
    if isinstance(store, c_ast.ID) or isinstance(read, c_ast.ID):
        named = store if isinstance(store, c_ast.ID) else read
        other = read if named is store else store
        if root_id(other) is not None and root_id(other) != named.name and root_id(other) in GLOBALS:
            return False                # two different globals
        if root_id(other) == named.name:
            return True
    # Typed accesses of different sizes are different objects; char may
    # alias anything; anything reached through a cast is taken as raw memory.
    if not through_cast(store) and not through_cast(read):
        a = SIZE_CLASS.get(canonical(node_type(store, declared)))
        b = SIZE_CLASS.get(canonical(node_type(read, declared)))
        if a is not None and b is not None and 1 not in (a, b) and a != b:
            return False
    return True


def clobbers(stores, reads, declared):
    return any(may_alias(st, r, declared) for st in stores for r in reads)


def reads_memory(node):
    return bool(memory_reads(node))


def stable_everywhere(func, value, assigned):
    """Whether value means the same wherever in the function it is read:
    no variable in it is ever assigned (parameters included), and nothing
    the function stores to or calls can change memory it reads."""
    for n, _, _ in walk(value):
        if isinstance(n, c_ast.ID) and n.name in assigned:
            return False
    declared = declared_names(func)
    return not clobbers(memory_stores(func.body, declared), memory_reads(value, declared), declared)


def inline_everywhere(func, rng):
    """Replace every read of a local assigned once by a copy of its value."""
    body = func.body
    assigned, reads = {}, {}
    inits = {n.name: n for n in all_locals(func) if n.init is not None}
    for node, parent, slot in walk(body):
        if isinstance(node, c_ast.Assignment) and isinstance(node.lvalue, c_ast.ID):
            assigned.setdefault(node.lvalue.name, []).append((node, parent, slot))
        elif isinstance(node, c_ast.UnaryOp) and node.op in ('p++', '++', 'p--', '--', '&') \
                and isinstance(node.expr, c_ast.ID):
            assigned.setdefault(node.expr.name, []).append((node, parent, slot))
        elif isinstance(node, c_ast.ID) and not (isinstance(parent, c_ast.Assignment) and slot == 'lvalue'):
            reads.setdefault(node.name, []).append((node, parent, slot))
    locals_ = {n.name for n in all_locals(func)}
    # A local set once, or set to the same value everywhere it is set
    # (hp = &a->h in each branch), or only initialised.
    names = [n for n in locals_ if reads.get(n) and
             (assigned.get(n) and n not in inits
              or not assigned.get(n) and n in inits)]
    rng.shuffle(names)
    for name in names:
        if name in inits:
            value, removes = inits[name].init, []
        else:
            sites = assigned[name]
            if any(not isinstance(a, c_ast.Assignment) or a.op != '='
                   or not isinstance(p, c_ast.Compound) or not isinstance(s, tuple)
                   for a, p, s in sites):
                continue
            value = sites[0][0].rvalue
            if any(not same(a.rvalue, value) for a, _, _ in sites[1:]):
                continue
            removes = [(p, a) for a, p, _ in sites]
        if any(isinstance(n, (c_ast.FuncCall, c_ast.Assignment)) for n, _, _ in walk(value)):
            continue
        if not stable_everywhere(func, value, assigned):
            continue
        value = as_local(func, name, value)
        if value is None:
            continue
        for _, parent, slot in reads[name]:
            put(parent, slot, copy.deepcopy(value))
        for block, statement in removes:
            block.block_items.remove(statement)
        for block, _, _ in compounds(func):
            block.block_items = [x for x in block.block_items if not (isinstance(x, c_ast.Decl) and x.name == name)]
        simplify(func)
        return True
    return False


def constant_to_local(func, rng):
    """Hold a constant operand of a comparison or arithmetic in a new local."""
    found = [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.Constant)
             and n.type == 'int' and isinstance(p, c_ast.BinaryOp)]
    if not found:
        return False
    node, parent, slot = rng.choice(found)
    name = new_name(func, 'n')
    body = func.body
    holders = holder_types(constant_type(node))
    if not holders:
        return False
    body.block_items.insert(0, decl(name, NAMES[rng.choice(holders)], copy.deepcopy(node)))
    put(parent, slot, c_ast.ID(name))
    return True


def inline_temp(func, rng):
    """Replace a local assigned once and read once by its value."""
    body = func.body
    assigned, reads = {}, {}
    for node, parent, slot in walk(body):
        if isinstance(node, c_ast.Assignment) and node.op == '=' and isinstance(node.lvalue, c_ast.ID):
            assigned.setdefault(node.lvalue.name, []).append((node, parent, slot))
        elif isinstance(node, c_ast.ID) and not (isinstance(parent, c_ast.Assignment) and slot == 'lvalue'):
            reads.setdefault(node.name, []).append((node, parent, slot))
    locals_ = {n.name for n in all_locals(func)}
    initialised = {n.name for n in all_locals(func) if n.init is not None}
    names = [n for n in locals_ if len(assigned.get(n, ())) == 1 and len(reads.get(n, ())) == 1
             and n not in initialised]
    rng.shuffle(names)
    all_assigned = set()
    for node, _, _ in walk(body):
        all_assigned |= written(node) if isinstance(node, (c_ast.Assignment, c_ast.UnaryOp)) else set()
    for name in names:
        (assignment, a_parent, a_slot), = assigned[name]
        (_, r_parent, r_slot), = reads[name]
        if not isinstance(a_parent, c_ast.Compound) or not isinstance(a_slot, tuple):
            continue
        if not movable(func, a_parent, a_slot[1], assignment.rvalue, r_parent, all_assigned - {name}):
            continue
        value = as_local(func, name, assignment.rvalue)
        if value is None:
            continue
        a_parent.block_items.pop(a_slot[1])
        put(r_parent, r_slot, value)
        for block, _, _ in compounds(func):
            block.block_items = [s for s in block.block_items
                                 if not (isinstance(s, c_ast.Decl) and s.name == name and s.init is None)]
        return True
    return False


def movable(func, block, index, value, read_parent, assigned):
    """Whether value, assigned at block[index], means the same at its one
    read: it has no effects, none of its names is assigned anywhere else,
    and, when it reads memory, the read is in the next statement of the
    block, which stores nothing before it (only into the place it computes)."""
    if has_effects(value):
        return False
    if any(isinstance(n, c_ast.ID) and n.name in assigned for n, _, _ in walk(value)):
        return False
    # The read must come after the assignment, in the same block.
    if not any(n is read_parent for item in block.block_items[index + 1:] for n, _, _ in walk(item)):
        return False
    declared = declared_names(func)
    reads = memory_reads(value, declared)
    if not reads or not clobbers(memory_stores(func.body, declared), reads, declared):
        return True
    items = block.block_items
    if index + 1 >= len(items):
        return False
    following = items[index + 1]
    if not any(n is read_parent for n, _, _ in walk(following)):
        return False
    if isinstance(following, c_ast.Assignment) and following.op == '=':
        return not stores(following.rvalue) and not stores(following.lvalue)
    if isinstance(following, (c_ast.If, c_ast.While, c_ast.DoWhile)):
        return not stores(following.cond) and any(n is read_parent for n, _, _ in walk(following.cond))
    if isinstance(following, c_ast.Return):
        return following.expr is not None and not stores(following.expr)
    return False


def split_and(func, rng):
    """if (a && b) S else E  ->  if (a) { if (b) S else E } else E"""
    ifs = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.If)
           and isinstance(n.cond, c_ast.BinaryOp) and n.cond.op == '&&']
    if not ifs:
        return False
    node = rng.choice(ifs)
    inner = c_ast.If(node.cond.right, node.iftrue, copy.deepcopy(node.iffalse))
    node.cond, node.iftrue = node.cond.left, c_ast.Compound([inner])
    return True


def split_or(func, rng):
    """if (a || b) S else E  ->  if (a) S else if (b) S else E"""
    ifs = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.If)
           and isinstance(n.cond, c_ast.BinaryOp) and n.cond.op == '||']
    if not ifs:
        return False
    node = rng.choice(ifs)
    inner = c_ast.If(node.cond.right, copy.deepcopy(node.iftrue), node.iffalse)
    node.cond, node.iffalse = node.cond.left, inner
    return True


def merge_nested_if(func, rng):
    """if (a) { if (b) S }  ->  if (a && b) S"""
    def lone_if(stmt):
        if isinstance(stmt, c_ast.Compound) and stmt.block_items and len(stmt.block_items) == 1:
            stmt = stmt.block_items[0]
        return stmt if isinstance(stmt, c_ast.If) and stmt.iffalse is None else None
    ifs = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.If) and n.iffalse is None
           and lone_if(n.iftrue)]
    if not ifs:
        return False
    node = rng.choice(ifs)
    inner = lone_if(node.iftrue)
    node.cond, node.iftrue = c_ast.BinaryOp('&&', node.cond, inner.cond), inner.iftrue
    return True


def negate_if(func, rng):
    """if (c) A else B  ->  if (!c) B else A"""
    ifs = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.If) and n.iffalse is not None]
    if not ifs:
        return False
    node = rng.choice(ifs)
    node.cond = negate(node.cond)
    node.iftrue, node.iffalse = node.iffalse, node.iftrue
    return True


def negate(cond):
    if isinstance(cond, c_ast.BinaryOp) and cond.op in NEGATED:
        return c_ast.BinaryOp(NEGATED[cond.op], cond.left, cond.right)
    if isinstance(cond, c_ast.UnaryOp) and cond.op == '!':
        return cond.expr
    return c_ast.UnaryOp('!', cond)


def compound_assign(func, rng):
    """x op= y  <->  x = x op y"""
    found = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.Assignment)
             and (n.op in COMPOUND or n.op == '=' and isinstance(n.rvalue, c_ast.BinaryOp)
                  and n.rvalue.op in COMPOUND.values() and same(n.lvalue, n.rvalue.left))]
    if not found:
        return False
    node = rng.choice(found)
    if node.op in COMPOUND:
        node.rvalue = c_ast.BinaryOp(COMPOUND[node.op], copy.deepcopy(node.lvalue), node.rvalue)
        node.op = '='
    else:
        node.op = next(k for k, v in COMPOUND.items() if v == node.rvalue.op)
        node.rvalue = node.rvalue.right
    return True


def same(a, b):
    from pycparser import c_generator
    gen = c_generator.CGenerator()
    return gen.visit(a) == gen.visit(b)


def increment_form(func, rng):
    """i++  ->  ++i  ->  i += 1  ->  i = i + 1"""
    found = [(n, p, s) for n, p, s in walk(func.body)
             if isinstance(n, c_ast.UnaryOp) and n.op in ('p++', '++', 'p--', '--')
             and isinstance(p, (c_ast.Compound, c_ast.For, c_ast.ExprList))]
    if not found:
        return False
    node, parent, slot = rng.choice(found)
    op = '+' if '+' in node.op else '-'
    form = rng.randrange(3)
    if form == 0:
        node.op = {'p++': '++', '++': 'p++', 'p--': '--', '--': 'p--'}[node.op]
    elif form == 1:
        put(parent, slot, c_ast.Assignment(op + '=', node.expr, c_ast.Constant('int', '1')))
    else:
        put(parent, slot, c_ast.Assignment('=', node.expr,
                                           c_ast.BinaryOp(op, copy.deepcopy(node.expr), c_ast.Constant('int', '1'))))
    return True


def for_to_while(func, rng):
    loops = [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.For)
             and isinstance(p, c_ast.Compound) and not isinstance(n.init, c_ast.DeclList)
             and not any(isinstance(x, c_ast.Continue) for x, _, _ in walk(n.stmt))]
    if not loops:
        return False
    node, parent, slot = rng.choice(loops)
    body = node.stmt if isinstance(node.stmt, c_ast.Compound) else c_ast.Compound([node.stmt])
    body.block_items = list(body.block_items or []) + ([node.next] if node.next else [])
    loop = c_ast.While(node.cond or c_ast.Constant('int', '1'), body)
    index = slot[1]
    parent.block_items[index:index + 1] = ([node.init] if node.init and not isinstance(node.init, c_ast.DeclList) else []) + [loop]
    return True


def while_to_do(func, rng):
    """while (c) S  ->  if (c) do S while (c)"""
    loops = [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.While)]
    if not loops:
        return False
    node, parent, slot = rng.choice(loops)
    put(parent, slot, c_ast.If(node.cond, c_ast.DoWhile(copy.deepcopy(node.cond), node.stmt), None))
    return True


def add_cast(func, rng):
    choices = [c for c in unconditional(func) if c[1] is not None and not isinstance(c[0], c_ast.Cast)]
    if not choices:
        return False
    node, parent, slot = rng.choice(choices)[:3]
    if isinstance(parent, (c_ast.StructRef, c_ast.ArrayRef)) and slot == 'name':
        return False
    if isinstance(parent, c_ast.Assignment) and slot == 'lvalue':
        return False
    holders = holder_types(expr_type(node, declared_names(func)))
    if not holders:
        return False
    put(parent, slot, c_ast.Cast(int_typename(NAMES[rng.choice(holders)]), node))
    return True


def remove_cast(func, rng):
    casts = [(n, p, s) for n, p, s in walk(func.body) if isinstance(n, c_ast.Cast)
             and isinstance(n.to_type.type, c_ast.TypeDecl)]
    if not casts:
        return False
    node, parent, slot = rng.choice(casts)
    # Only a cast that cannot change the value may go.
    if not fits(expr_type(node.expr, declared_names(func)), canonical(node.to_type)):
        return False
    put(parent, slot, node.expr)
    return True


def array_pointer(func, rng):
    """a[i]  <->  *(a + i)"""
    found = [(n, p, s) for n, p, s in walk(func.body)
             if isinstance(n, c_ast.ArrayRef) or isinstance(n, c_ast.UnaryOp) and n.op == '*'
             and isinstance(n.expr, c_ast.BinaryOp) and n.expr.op == '+']
    if not found:
        return False
    node, parent, slot = rng.choice(found)
    if isinstance(node, c_ast.ArrayRef):
        put(parent, slot, c_ast.UnaryOp('*', c_ast.BinaryOp('+', node.name, node.subscript)))
    else:
        put(parent, slot, c_ast.ArrayRef(node.expr.left, node.expr.right))
    return True


def shift_multiply(func, rng):
    """x * 2^n  <->  x << n"""
    found = []
    for n, p, s in walk(func.body):
        if isinstance(n, c_ast.BinaryOp) and isinstance(n.right, c_ast.Constant) and n.right.type == 'int':
            try:
                value = int(n.right.value.rstrip('uUlL'), 0)
            except ValueError:
                continue
            if n.op == '*' and value > 1 and value & (value - 1) == 0 or n.op == '<<' and 0 < value < 31:
                found.append((n, value))
    if not found:
        return False
    node, value = rng.choice(found)
    if node.op == '*':
        node.op, node.right = '<<', c_ast.Constant('int', str(value.bit_length() - 1))
    else:
        node.op, node.right = '*', c_ast.Constant('int', str(1 << value))
    return True


def toggle_register(func, rng):
    if not ALLOW_REGISTER[0]:
        return False
    decls = local_decls(func)
    if not decls:
        return False
    node = rng.choice(decls)[0]
    node.storage = [] if 'register' in node.storage else ['register']
    return True


def hoist_decl_init(func, rng):
    """T x = e;  ->  T x; ... x = e;  (at the first statement)"""
    body = func.body
    # Not when a later declaration is initialised from it: the value would
    # arrive after that read.
    # Nor when it would move past an initialiser it cannot be reordered with.
    found = [i for i, d in enumerate(body.block_items) if isinstance(d, c_ast.Decl) and d.init is not None
             and not isinstance(d.init, c_ast.InitList)
             and not any(isinstance(later, c_ast.Decl) and later.init is not None
                         and (uses(later.init, d.name) or not independent(d.init, later.init))
                         for later in body.block_items[i + 1:])]
    if not found:
        return False
    i = rng.choice(found)
    node = body.block_items[i]
    init, node.init = node.init, None
    body.block_items.insert(first_statement_index(body), c_ast.Assignment('=', c_ast.ID(node.name), init))
    return True


def mentions(node, name):
    return any(isinstance(n, c_ast.ID) and n.name == name for n, _, _ in walk(node))


def declared_copies(func, locals_):
    """(x's definition, its block), (the Decl T y = x, its block), x, y for
    each local y declared once, inside a nested block, from a local x that is
    set once by a plain statement and read only there."""
    decls = [n for n in all_locals(func)]
    names = [d.name for d in decls]
    found = []
    for block, _, _ in compounds(func):
        if block is func.body:
            continue
        for copy_ in block.block_items or []:
            if not (isinstance(copy_, c_ast.Decl) and copy_.init is not None
                    and isinstance(copy_.type, c_ast.TypeDecl) and names.count(copy_.name) == 1):
                continue
            source = copy_.init.expr if isinstance(copy_.init, c_ast.Cast) else copy_.init
            if not isinstance(source, c_ast.ID) or source.name not in locals_ \
                    or names.count(source.name) != 1:
                continue
            x, y = source.name, copy_.name
            uses = [(n, p) for n, p, _ in walk(func.body) if isinstance(n, c_ast.ID) and n.name == x]
            if len(uses) != 2:
                continue
            definition = next((p for n, p in uses if p is not copy_), None)
            if not (isinstance(definition, c_ast.Assignment) and definition.op == '='
                    and isinstance(definition.lvalue, c_ast.ID) and definition.lvalue.name == x):
                continue
            def_block = next((b for b, _, _ in compounds(func)
                              if any(item is definition for item in b.block_items or [])), None)
            if def_block is None or mentions(definition.rvalue, y):
                continue
            found.append(((definition, def_block), (copy_, block), x, y))
    return found


def coalesce_copy(func, rng):
    """x = value; ...; y = x;  ->  y = value; ...  (a cast on the copy is
    kept), and x = value; ...; y = (T)x op e;  ->  y = value; ...; y op= e;
    when x is a local read
    only by that copy and y is not used in between (both in one block).
    Where a narrow local takes its value can decide its extensions."""
    found = []
    locals_ = {n.name for n in all_locals(func)}
    declared = declared_names(func)
    for block, _, _ in compounds(func):
        items = block.block_items or []
        for j, copy_ in enumerate(items):
            if not (isinstance(copy_, c_ast.Assignment) and copy_.op == '='
                    and isinstance(copy_.lvalue, c_ast.ID)):
                continue
            source = copy_.rvalue
            rest = None
            # Not >>: the low bits of a narrow y would come from bits the
            # earlier assignment has already dropped.
            if isinstance(source, c_ast.BinaryOp) and source.op in COMPOUND.values() \
                    and source.op != '>>':
                source, rest = source.left, source.right
            if isinstance(source, c_ast.Cast):
                source = source.expr
            if not isinstance(source, c_ast.ID):
                continue
            x, y = source.name, copy_.lvalue.name
            if rest is not None and mentions(rest, y):
                continue
            if x not in locals_ or x == y:
                continue
            for i in range(j - 1, -1, -1):
                item = items[i]
                if isinstance(item, c_ast.Assignment) and item.op == '=' \
                        and isinstance(item.lvalue, c_ast.ID) and item.lvalue.name == x:
                    between = items[i + 1:j]
                    others = [n for n, _, _ in walk(func.body)
                              if isinstance(n, c_ast.ID) and n.name == x]
                    # y = (T)x op e  ->  y = x's value; y op= e  reads y's
                    # conversion of x's value where x (or (T)x) was read.
                    tx, ty = canonical(declared.get(x)), canonical(declared.get(y))
                    left = copy_.rvalue.left if isinstance(copy_.rvalue, c_ast.BinaryOp) else None
                    if isinstance(left, c_ast.Cast):
                        same_type = ty is not None and canonical(left.to_type) == ty
                    else:
                        same_type = fits(tx, ty)
                    if len(others) == 2 and not any(mentions(b, y) for b in between) \
                            and not mentions(item.rvalue, y) and as_local(func, x, item.rvalue) is not None \
                            and (rest is None or same_type):
                        found.append((block, i, j, x, y))
                    break
                if mentions(item, x):
                    break
    found += [(None,) + c for c in declared_copies(func, locals_)]
    if not found:
        return False
    block, i, j, x, y = rng.choice(found)
    if block is None:
        # T y = x; in an inner block: declare y at the top instead and give
        # it x's value where x got it.
        (definition, def_block), (copy_, copy_block) = i, j
        held = as_local(func, x, definition.rvalue)
        if held is None:
            return False
        definition.rvalue = held
        copy_block.block_items.remove(copy_)
        definition.lvalue = c_ast.ID(y)
        if isinstance(copy_.init, c_ast.Cast):
            definition.rvalue = c_ast.Cast(copy_.init.to_type, definition.rvalue)
        copy_.init = None
        func.body.block_items.insert(first_statement_index(func.body), copy_)
        for b, _, _ in compounds(func):
            b.block_items = [d for d in (b.block_items or []) if d is copy_
                             or not (isinstance(d, c_ast.Decl) and d.name == x and d.init is None)]
        return True
    definition, copy_ = block.block_items[i], block.block_items[j]
    definition.rvalue = as_local(func, x, definition.rvalue)
    definition.lvalue = c_ast.ID(y)
    if isinstance(copy_.rvalue, c_ast.BinaryOp):
        # y = (T)x op e  ->  y = value; ... y op= e
        copy_.op = next(k for k, v in COMPOUND.items() if v == copy_.rvalue.op)
        copy_.rvalue = copy_.rvalue.right
    else:
        if isinstance(copy_.rvalue, c_ast.Cast):
            definition.rvalue = c_ast.Cast(copy_.rvalue.to_type, definition.rvalue)
        del block.block_items[j]
    for b, _, _ in compounds(func):
        b.block_items = [d for d in (b.block_items or [])
                         if not (isinstance(d, c_ast.Decl) and d.name == x and d.init is None)]
    return True


def brace_bodies(func):
    """Put every bare if/else/loop body in braces (the same code), so the
    rewrites that work on blocks reach those statements too."""
    for node, _, _ in walk(func.body):
        if isinstance(node, c_ast.If):
            for part in ('iftrue', 'iffalse'):
                body = getattr(node, part)
                if body is not None and not isinstance(body, (c_ast.Compound, c_ast.If)):
                    setattr(node, part, c_ast.Compound([body]))
        elif isinstance(node, (c_ast.For, c_ast.While, c_ast.DoWhile)):
            if node.stmt is not None and not isinstance(node.stmt, c_ast.Compound):
                node.stmt = c_ast.Compound([node.stmt])


def unused_locals(func):
    """Locals declared without an initial value and never mentioned."""
    used = {n.name for n, _, _ in walk(func.body) if isinstance(n, c_ast.ID)}
    return [d for d in all_locals(func) if d.init is None and d.name not in used]


def reuse_unused_local(func, rng):
    """Move a subexpression into a local that is declared but never used,
    assigned just before the statement. Unlike a new temporary this needs no
    new register, yet the value in a variable stops the compiler from folding
    it into what follows (base + 4 kept apart from the base's address)."""
    spare = unused_locals(func)
    if not spare:
        return False
    brace_bodies(func)
    choices = [c for c in unconditional(func)
               if not isinstance(c[0], (c_ast.Constant, c_ast.ID)) and c[1] is not None]
    if not spare or not choices:
        return False
    node, parent, slot, root, stmt, block, index = rng.choice(choices)
    local = rng.choice(spare)
    if not fits(expr_type(node, declared_names(func)), canonical(local.type)):
        return False
    name = local.name
    block.block_items.insert(index, c_ast.Assignment('=', c_ast.ID(name), node))
    put(parent, slot, c_ast.ID(name))
    return True


ASSOCIATIVE = ('|', '&', '^', '+', '*')


def reassociate(func, rng):
    """a op (b op c)  <->  (a op b) op c  for an associative op, so that a
    temporary can take the inner part: the front end folds x | 0x8000 | 0x400
    into one constant, but (x | 0x8000) held in a variable keeps two ORs."""
    found = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.BinaryOp)
             and n.op in ASSOCIATIVE and any(isinstance(side, c_ast.BinaryOp) and side.op == n.op
                                             for side in (n.left, n.right))]
    if not found:
        return False
    node = rng.choice(found)
    sides = [s for s in ('left', 'right') if isinstance(getattr(node, s), c_ast.BinaryOp)
             and getattr(node, s).op == node.op]
    side = rng.choice(sides)
    inner = getattr(node, side)
    if side == 'right':   # a op (b op c) -> (a op b) op c
        node.left, node.right = c_ast.BinaryOp(node.op, node.left, inner.left), inner.right
    else:                 # (a op b) op c -> a op (b op c)
        node.left, node.right = inner.left, c_ast.BinaryOp(node.op, inner.right, node.right)
    return True


SIGNED_NARROW = {('short',): 16, ('signed', 'short'): 16, ('short', 'int'): 16,
                 ('s16',): 16, ('signed', 'char'): 24, ('s8',): 24}


def narrow_bits(func, node):
    """Bits a signed short or char value is shifted by to fill an int, for a
    cast to such a type or a local declared with one; else None."""
    if isinstance(node, c_ast.Cast) and isinstance(node.to_type.type, c_ast.TypeDecl) \
            and isinstance(node.to_type.type.type, c_ast.IdentifierType):
        return SIGNED_NARROW.get(tuple(node.to_type.type.type.names))
    if isinstance(node, c_ast.ID):
        for d in all_locals(func):
            if d.name == node.name and isinstance(d.type, c_ast.TypeDecl) \
                    and isinstance(d.type.type, c_ast.IdentifierType):
                return SIGNED_NARROW.get(tuple(d.type.type.names))
    return None


def shifted_compare(func, rng):
    """(short)x < C  ->  (int)(x << 16) < (C << 16): the same test, done on
    the value still shifted up as it was when it was narrowed."""
    found = []
    for node, _, _ in walk(func.body):
        if not (isinstance(node, c_ast.BinaryOp) and node.op in ('<', '<=', '>', '>=')):
            continue
        for value, constant in (('left', 'right'), ('right', 'left')):
            c = getattr(node, constant)
            if isinstance(c, c_ast.UnaryOp) and c.op == '-':
                c = c.expr
            bits = narrow_bits(func, getattr(node, value))
            if bits and isinstance(c, c_ast.Constant) and c.type == 'int':
                found.append((node, value, constant, bits))
    if not found:
        return False
    node, value, constant, bits = rng.choice(found)
    inner = getattr(node, value)
    if isinstance(inner, c_ast.Cast):
        inner = inner.expr
    int_type = c_ast.Typename(None, [], None, c_ast.TypeDecl(None, [], None, c_ast.IdentifierType(['int'])))
    setattr(node, value, c_ast.Cast(int_type, c_ast.BinaryOp('<<', inner, c_ast.Constant('int', str(bits)))))
    setattr(node, constant, c_ast.BinaryOp('<<', getattr(node, constant), c_ast.Constant('int', str(bits))))
    return True


def abs_ternary(func, rng):
    """d = a - b; if (d < 0) d = b - a; ...d...  ->  ...(a - b >= 0 ? a - b
    : b - a)...  when d is read only later in that block: the ternary keeps
    both a and b live, as an abs() macro does."""
    found = []
    for block, _, _ in compounds(func):
        items = block.block_items or []
        for i in range(len(items) - 1):
            first, second = items[i], items[i + 1]
            if not (isinstance(first, c_ast.Assignment) and first.op == '='
                    and isinstance(first.lvalue, c_ast.ID)
                    and isinstance(first.rvalue, c_ast.BinaryOp) and first.rvalue.op == '-'):
                continue
            d = first.lvalue.name
            if not (isinstance(second, c_ast.If) and second.iffalse is None
                    and isinstance(second.cond, c_ast.BinaryOp) and second.cond.op == '<'
                    and isinstance(second.cond.left, c_ast.ID) and second.cond.left.name == d
                    and isinstance(second.cond.right, c_ast.Constant) and second.cond.right.value == '0'):
                continue
            body = second.iftrue
            if isinstance(body, c_ast.Compound) and len(body.block_items or []) == 1:
                body = body.block_items[0]
            a, b = first.rvalue.left, first.rvalue.right
            if not (isinstance(body, c_ast.Assignment) and body.op == '=' and same(body.lvalue, first.lvalue)
                    and isinstance(body.rvalue, c_ast.BinaryOp) and body.rvalue.op == '-'
                    and same(body.rvalue.left, b) and same(body.rvalue.right, a)):
                continue
            rest = items[i + 2:]
            outside = [n for n, _, _ in walk(func.body) if isinstance(n, c_ast.ID) and n.name == d]
            inside = [n for r in rest for n, _, _ in walk(r) if isinstance(n, c_ast.ID) and n.name == d]
            assigned = any(isinstance(n, c_ast.Assignment) and isinstance(n.lvalue, c_ast.ID)
                           and n.lvalue.name == d for r in rest for n, _, _ in walk(r))
            # d = ..., d < 0, d = ... are the other three
            # a and b must not change before the last use of d.
            using = [k for k, r in enumerate(rest) if mentions(r, d)]
            span = rest[:using[-1]] if using else []
            if using:
                last = rest[using[-1]]
                span = span + [last.cond if isinstance(last, (c_ast.If, c_ast.While)) else last]
            ids = {n.name for n, _, _ in walk(first.rvalue) if isinstance(n, c_ast.ID)}
            declared = declared_names(func)
            if any(ids & written(r) for r in span) or any(
                    clobbers(memory_stores(r, declared), memory_reads(first.rvalue, declared), declared)
                    for r in span):
                continue
            if inside and not assigned and len(outside) == len(inside) + 3:
                found.append((block, i, d, a, b))
    if not found:
        return False
    block, i, d, a, b = rng.choice(found)
    value = c_ast.TernaryOp(
        c_ast.BinaryOp('>=', c_ast.BinaryOp('-', a, b), c_ast.Constant('int', '0')),
        c_ast.BinaryOp('-', copy.deepcopy(a), copy.deepcopy(b)),
        c_ast.BinaryOp('-', copy.deepcopy(b), copy.deepcopy(a)))
    del block.block_items[i:i + 2]
    for r in block.block_items[i:]:
        for n, parent, slot in list(walk(r)):
            if isinstance(n, c_ast.ID) and n.name == d:
                put(parent, slot, copy.deepcopy(value))
    for b2, _, _ in compounds(func):
        b2.block_items = [x for x in (b2.block_items or [])
                          if not (isinstance(x, c_ast.Decl) and x.name == d and x.init is None)]
    return True


RESULT, RESULT_LABEL = 'result', 'result_end'


def result_variable(func, rng):
    """return C;  or  goto L; (L: return C;)  ->  result = C; goto result_end;
    with  result_end: return result;  added at the end once. Blocks that end
    alike but set the value differently are not merged by cross-jumping,
    which runs before registers are allocated."""
    body = func.body
    items = body.block_items or []
    if not items or not isinstance(func.decl.type, c_ast.FuncDecl):
        return False
    rtype = func.decl.type.type
    if not (isinstance(rtype, c_ast.TypeDecl) and isinstance(rtype.type, c_ast.IdentifierType)
            and rtype.type.names != ['void']):
        return False
    labels = {n.name: n.stmt for n, _, _ in walk(body) if isinstance(n, c_ast.Label)}

    def value_of(node):
        if isinstance(node, c_ast.Return) and isinstance(node.expr, c_ast.Constant):
            return node.expr
        if isinstance(node, c_ast.Goto) and node.name != RESULT_LABEL:
            target = labels.get(node.name)
            if isinstance(target, c_ast.Return) and isinstance(target.expr, c_ast.Constant):
                return target.expr
        return None

    found = [(n, p, sl) for n, p, sl in walk(body) if value_of(n) is not None and p is not None
             and not isinstance(p, c_ast.Label)]
    if not found:
        return False
    have = RESULT_LABEL in labels
    if not have and not isinstance(items[-1], (c_ast.Return, c_ast.Goto, c_ast.Label)):
        return False   # control would fall into the new label
    if not have and isinstance(items[-1], c_ast.Label) and not isinstance(items[-1].stmt, c_ast.Return):
        return False
    node, parent, slot = rng.choice(found)
    value = copy.deepcopy(value_of(node))
    put(parent, slot, c_ast.Compound([c_ast.Assignment('=', c_ast.ID(RESULT), value),
                                      c_ast.Goto(RESULT_LABEL)]))
    if not have:
        body.block_items.insert(first_statement_index(body), decl(RESULT, list(rtype.type.names)))
        body.block_items.append(c_ast.Label(RESULT_LABEL, c_ast.Return(c_ast.ID(RESULT))))
    return True


MEMORY = (c_ast.StructRef, c_ast.ArrayRef)


def is_memory(node):
    return isinstance(node, MEMORY) or isinstance(node, c_ast.UnaryOp) and node.op == '*'


def mirrors(func, name, home, first, declared):
    """Whether local `name` always holds what memory `home` holds wherever
    it is read: home's address never changes, nothing else stores to home,
    each later change to the local is stored to home by the very next
    statement, and a store of anything else to home is followed by no read
    of the local (and is not in a loop)."""
    # Loaded by a statement: no other initial value, and every use after
    # that statement in its block.
    if first is not None:
        block, load = first
        if any(d.name == name and d.init is not None for d in all_locals(func)):
            return False
        items = block.block_items or []
        index = next((i for i, item in enumerate(items) if item is load), None)
        if index is None:
            return False
        after = {id(n) for item in items[index:] for n, _, _ in walk(item)}
        if any(isinstance(n, c_ast.ID) and n.name == name and id(n) not in after
               for n, _, _ in walk(func.body)):
            return False
    # The local must hold exactly what the memory holds: the same type.
    local_type = canonical(declared.get(name))
    if local_type is None or local_type != canonical(node_type(home, declared)):
        return False
    assigned = set()
    for n, _, _ in walk(func.body):
        if isinstance(n, (c_ast.Assignment, c_ast.UnaryOp)):
            assigned |= written(n)
    if any(isinstance(n, c_ast.ID) and n.name in assigned for n, _, _ in walk(home)):
        return False
    reads_home = memory_reads(home, declared) or [home]
    order = [n for n, _, _ in walk(func.body)]
    position = {id(n): i for i, n in enumerate(order)}
    loops = [n for n in order if isinstance(n, (c_ast.For, c_ast.While, c_ast.DoWhile))]

    def in_loop(node):
        return any(any(m is node for m, _, _ in walk(loop)) for loop in loops)

    def is_sync(statement):
        return isinstance(statement, c_ast.Assignment) and statement.op == '=' \
            and same(statement.lvalue, home) and isinstance(statement.rvalue, c_ast.ID) \
            and statement.rvalue.name == name

    for n in order:
        if isinstance(n, c_ast.FuncCall):
            return False
        if isinstance(n, c_ast.Assignment) and same(n.lvalue, home):
            if is_sync(n):
                continue
            if in_loop(n):
                return False
            inside = {id(m) for m, _, _ in walk(n)}
            later = [m for m in order[position[id(n)] + 1:] if isinstance(m, c_ast.ID) and m.name == name
                     and id(m) not in inside]
            if later:
                return False
            continue
        target = n.lvalue if isinstance(n, c_ast.Assignment) else \
            n.expr if isinstance(n, c_ast.UnaryOp) and n.op in ('p++', '++', 'p--', '--') else None
        if target is not None and not isinstance(target, c_ast.ID) and clobbers([target], reads_home, declared):
            return False
    for block, _, _ in compounds(func):
        items = block.block_items or []
        for i, item in enumerate(items):
            changes = isinstance(item, c_ast.Assignment) and isinstance(item.lvalue, c_ast.ID) \
                and item.lvalue.name == name or isinstance(item, c_ast.UnaryOp) \
                and item.op in ('p++', '++', 'p--', '--') and isinstance(item.expr, c_ast.ID) \
                and item.expr.name == name
            if not changes or first is not None and item is first[1]:
                continue
            if i + 1 >= len(items) or not is_sync(items[i + 1]):
                return False
    # Changes anywhere else (inside an expression or a bare branch body)
    for n, parent, _ in walk(func.body):
        if isinstance(n, c_ast.Assignment) and isinstance(n.lvalue, c_ast.ID) and n.lvalue.name == name \
                and not isinstance(parent, c_ast.Compound):
            return False
    return True


def memory_direct(func, rng):
    """Drop a local that mirrors a memory location and work on the location:
    f = g->fl; ... f |= 1; g->fl = f; ... if (f & 2)  ->  g->fl |= 1; ...
    if (g->fl & 2).  A decompiler invents such locals from the registers; the
    compiler reloads and merges differently when the source names the memory."""
    body = func.body
    homes = {}
    for d in all_locals(func):
        if d.init is not None and is_memory(d.init) and isinstance(d.type, c_ast.TypeDecl):
            homes[d.name] = (d.init, None)
    for block, _, _ in compounds(func):
        for item in block.block_items or []:
            if isinstance(item, c_ast.Assignment) and item.op == '=' and isinstance(item.lvalue, c_ast.ID) \
                    and is_memory(item.rvalue) and item.lvalue.name not in homes:
                homes[item.lvalue.name] = (item.rvalue, (block, item))
    locals_ = {d.name: d for d in all_locals(func)}
    names = [n for n in homes if n in locals_ and isinstance(locals_[n].type, c_ast.TypeDecl)]
    rng.shuffle(names)
    declared = declared_names(func)
    for name in names:
        home, first = homes[name]
        nodes = list(walk(body))
        if not mirrors(func, name, home, first, declared):
            continue
        if any(isinstance(n, c_ast.UnaryOp) and n.op == '&' and isinstance(n.expr, c_ast.ID)
               and n.expr.name == name for n, _, _ in nodes):
            continue
        if any(isinstance(n, (c_ast.FuncCall, c_ast.Assignment)) or mentions(n, name)
               for n, _, _ in walk(home)):
            continue
        # The first assignment must be the home's, when there is no initialiser.
        firsts = [n for n, _, _ in nodes if isinstance(n, c_ast.Assignment)
                  and isinstance(n.lvalue, c_ast.ID) and n.lvalue.name == name]
        if first is not None and (not firsts or firsts[0] is not first[1]):
            continue
        if first is not None:
            first[0].block_items.remove(first[1])
        for block, _, _ in compounds(func):
            block.block_items = [
                x for x in (block.block_items or [])
                if not (isinstance(x, c_ast.Decl) and x.name == name)
                and not (isinstance(x, c_ast.Assignment) and x.op == '=' and same(x.lvalue, home)
                         and isinstance(x.rvalue, c_ast.ID) and x.rvalue.name == name)]
        for node, parent, slot in list(walk(body)):
            if isinstance(node, c_ast.ID) and node.name == name and parent is not None:
                put(parent, slot, copy.deepcopy(home))
        simplify(func)
        return True
    return False


def inline_constants(func, rng):
    """Replace every local whose only value is a constant by that constant,
    all of them at once (one = 1; zero = 0; ... f | one | zero)."""
    body = func.body
    values = {d.name: [d.init] for d in all_locals(func) if d.init is not None}
    spoiled = set()
    sites = {}
    for node, parent, slot in walk(body):
        if isinstance(node, c_ast.Assignment) and isinstance(node.lvalue, c_ast.ID):
            name = node.lvalue.name
            if node.op != '=' or not isinstance(parent, c_ast.Compound):
                spoiled.add(name)
            values.setdefault(name, []).append(node.rvalue)
            sites.setdefault(name, []).append((parent, node))
        elif isinstance(node, c_ast.UnaryOp) and node.op in ('p++', '++', 'p--', '--', '&') \
                and isinstance(node.expr, c_ast.ID):
            spoiled.add(node.expr.name)
    locals_ = {d.name for d in all_locals(func) if isinstance(d.type, c_ast.TypeDecl)}

    def constant(v):
        return isinstance(v, c_ast.Constant) or isinstance(v, c_ast.UnaryOp) and v.op == '-' \
            and isinstance(v.expr, c_ast.Constant)

    names = [n for n in locals_ if n in values and n not in spoiled
             and all(constant(v) and same(v, values[n][0]) for v in values[n])]
    typed = {name: as_local(func, name, values[name][0]) for name in names}
    names = [name for name in names if typed[name] is not None]
    if not names:
        return False
    for name in names:
        for block, statement in sites.get(name, ()):
            block.block_items.remove(statement)
        for block, _, _ in compounds(func):
            block.block_items = [x for x in (block.block_items or [])
                                 if not (isinstance(x, c_ast.Decl) and x.name == name)]
        value = typed[name]
        for node, parent, slot in list(walk(body)):
            if isinstance(node, c_ast.ID) and node.name == name and parent is not None:
                put(parent, slot, copy.deepcopy(value))
    simplify(func)
    return True


def split_chain_assign(func, rng):
    """L = (L op a) op2 b;  ->  L op= a; L op2= b;  as two statements, each
    storing: gG.fl |= 1; gG.fl &= 0xFFFD; is not gG.fl = (gG.fl | 1) & 0xFFFD."""
    brace_bodies(func)
    found = []
    ops = set(COMPOUND.values())
    for block, _, _ in compounds(func):
        for i, item in enumerate(block.block_items or []):
            if isinstance(item, c_ast.Assignment) and item.op == '=' and is_memory(item.lvalue) \
                    and isinstance(item.rvalue, c_ast.BinaryOp) and item.rvalue.op in ops \
                    and isinstance(item.rvalue.left, c_ast.BinaryOp) and item.rvalue.left.op in ops \
                    and same(item.rvalue.left.left, item.lvalue):
                found.append((block, i))
    if not found:
        return False
    block, i = rng.choice(found)
    item = block.block_items[i]
    outer, inner = item.rvalue, item.rvalue.left
    name = {v: k for k, v in COMPOUND.items()}
    block.block_items[i:i + 1] = [
        c_ast.Assignment(name[inner.op], copy.deepcopy(item.lvalue), inner.right),
        c_ast.Assignment(name[outer.op], copy.deepcopy(item.lvalue), outer.right)]
    return True


REWRITES = [
    (swap_commutative, 6), (flip_comparison, 3), (change_type, 6), (swap_decls, 4),
    (swap_statements, 5), (introduce_temp, 5), (common_temp, 6), (inline_temp, 3), (inline_everywhere, 4), (constant_to_local, 2), (split_and, 3), (split_or, 2),
    (merge_nested_if, 2), (negate_if, 3), (compound_assign, 3), (increment_form, 2),
    (for_to_while, 1), (while_to_do, 1), (add_cast, 3), (remove_cast, 3), (array_pointer, 2), (address_form, 2),
    (shift_multiply, 1), (toggle_register, 2), (hoist_decl_init, 2), (coalesce_copy, 3),
    (reuse_unused_local, 3), (reassociate, 3), (shifted_compare, 1),
    (abs_ternary, 1), (result_variable, 1), (memory_direct, 2), (inline_constants, 2),
    (split_chain_assign, 2),
]


def mutate(func, rng, ast=None, count=None):
    """Apply one to three random rewrites; return their names."""
    if ast is not None and id(ast) != LEARNED[0]:
        learn_types(ast)
        LEARNED[0] = id(ast)
    applied = []
    for _ in range(count or rng.choice((1, 1, 1, 2, 2, 3))):
        for _attempt in range(8):
            rewrite = rng.choices([r for r, _ in REWRITES], [w for _, w in REWRITES])[0]
            if rewrite(func, rng):
                applied.append(rewrite.__name__)
                break
    return applied
