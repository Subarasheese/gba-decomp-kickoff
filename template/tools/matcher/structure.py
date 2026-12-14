"""Recover loops and if/else from a lifter draft's goto-structured body.

agbcc's loop optimiser only sees loops written as loops, and the register
allocator's choices follow from it: the same statements as gotos compile to
other registers however they are permuted (a function that scored 10 as
gotos matched as a for loop with continue and break).  structure() rewrites the flat
body normalize() produces, keeping its meaning exactly:

  * a loop (a label some later statement jumps back to) becomes for (;;),
    its statements rotated into execution order when the code enters it by a
    jump to its test (gcc's layout of while and for);
  * inside it, a jump to the code after the loop is break, a jump to its
    top is continue, and a run of plain statements every back jump goes to
    first becomes the for's step, so that jump is continue too;
  * a leading `if (c) break;` becomes the condition, `if (c) continue;
    break;` at the end becomes `if (!c) break;`, and a body that only ever
    leaves at its end becomes do { } while;
  * a forward `if (c) goto L;` becomes if (!c) { ... } (with else when the
    then-part ends by jumping over the following code).

Jumps that fit none of this stay gotos, which is still valid C.
"""
import copy

from pycparser import c_ast

from matcher.mutate import walk

LOOPS = (c_ast.For, c_ast.While, c_ast.DoWhile)


def negate(cond):
    from matcher.normalize import fold
    inverted = c_ast.UnaryOp('!', copy.deepcopy(cond))
    return fold(inverted) or inverted


def gotos(node, skip_loops=False):
    """(Goto node, parent, slot) under node; with skip_loops, not inside loops."""
    found = []

    def visit(n, parent, slot):
        if isinstance(n, c_ast.Goto):
            found.append((n, parent, slot))
            return
        if skip_loops and isinstance(n, LOOPS + (c_ast.Switch,)):
            return
        for name, child in n.children():
            visit(child, n, name)

    visit(node, None, None)
    return found


def targets(node):
    return [g.name for g, _, _ in gotos(node)]


def labels_of(item):
    names = []
    while isinstance(item, c_ast.Label):
        names.append(item.name)
        item = item.stmt
    return names, item


def wrap(names, stmt):
    for name in reversed(names):
        stmt = c_ast.Label(name, stmt)
    return stmt


def falls_through(stmt):
    _, stmt = labels_of(stmt)
    if isinstance(stmt, (c_ast.Goto, c_ast.Return, c_ast.Break, c_ast.Continue)):
        return False
    if isinstance(stmt, c_ast.Compound):
        items = stmt.block_items or []
        return not items or falls_through(items[-1])
    if isinstance(stmt, c_ast.If) and stmt.iffalse is not None:
        return falls_through(stmt.iftrue) or falls_through(stmt.iffalse)
    if isinstance(stmt, c_ast.For) and stmt.cond is None:
        # for (;;) leaves only by break
        return any(isinstance(n, c_ast.Break) for n in breaks(stmt.stmt))
    return True


def breaks(body):
    """Break statements that belong to the loop whose body this is."""
    found = []

    def visit(n):
        if isinstance(n, c_ast.Break):
            found.append(n)
            return
        if isinstance(n, LOOPS + (c_ast.Switch,)):
            return
        for _, child in n.children():
            visit(child)

    for _, child in body.children():
        visit(child)
    if isinstance(body, c_ast.Break):
        found.append(body)
    return found


def bound_jumps(node):
    """Whether node holds a break or continue not inside a loop or switch of its own."""
    if isinstance(node, (c_ast.Break, c_ast.Continue)):
        return True
    if isinstance(node, LOOPS + (c_ast.Switch,)):
        return False
    return any(bound_jumps(child) for _, child in node.children())


def has_continue(body):
    def visit(n):
        if isinstance(n, c_ast.Continue):
            return True
        if isinstance(n, LOOPS):
            return False
        return any(visit(child) for _, child in n.children())
    return any(visit(child) for _, child in body.children())


def retarget(items, label, make):
    """Replace jumps to label (not inside inner loops) with make()."""
    count = 0
    for index, item in enumerate(items):
        for g, parent, slot in gotos(item, skip_loops=True):
            if g.name != label:
                continue
            if parent is None:             # the statement itself
                items[index] = make()
            else:
                setattr_slot(parent, slot, make())
            count += 1
    return count


def setattr_slot(parent, slot, new):
    if '[' in slot:
        name, index = slot[:-1].split('[')
        getattr(parent, name)[int(index)] = new
    else:
        setattr(parent, slot, new)


def simple(stmt):
    return isinstance(stmt, (c_ast.Assignment, c_ast.UnaryOp, c_ast.FuncCall))


class Structurer:
    def __init__(self, items):
        self.items = list(items)
        self.counter = 0
        self.tried = set()

    def fresh(self):
        self.counter += 1
        return 'L_struct_%d' % self.counter

    def refs(self, label, items=None):
        return sum(t == label for item in (self.items if items is None else items) for t in targets(item))

    # ------------------------------------------------------------ loops
    def find_loops(self, items):
        """[(span, h, e, label)] back jumps, innermost first: label at h,
        last back jump at e.  Each header is tried once."""
        where = {}
        for i, item in enumerate(items):
            for name in labels_of(item)[0]:
                where[name] = i
        found = {}
        for j, item in enumerate(items):
            for t in targets(item):
                h = where.get(t)
                if h is not None and h <= j and t not in self.tried:
                    found[t] = max(found.get(t, j), j)
        return sorted((e - where[t], where[t], e, t) for t, e in found.items())

    def make_loop(self, items):
        for _, h, e, label in self.find_loops(items):
            self.tried.add(label)
            if self.loop_at(items, h, e):
                return True
        return False

    def loop_at(self, items, h, e):
        region = items[h:e + 1]
        # A break or continue in the region belongs to an enclosing loop; a
        # new loop around it would capture it.
        if any(bound_jumps(item) for item in region):
            return False
        inside = set()
        for item in region:
            inside.update(labels_of(item)[0])
        top_label = labels_of(items[h])[0]
        # Where the code enters: the top, or a test reached by `goto T` just before.
        entry = h
        if h > 0:
            _, before = labels_of(items[h - 1])
            if isinstance(before, c_ast.Goto) and before.name in inside:
                entry = next(i for i in range(h, e + 1) if before.name in labels_of(items[i])[0])
        # Any other way in from outside (besides the top) makes this no loop we can write.
        outside = items[:h] + items[e + 1:]
        if entry != h:
            outside = items[:h - 1] + items[e + 1:]
        for item in outside:
            for t in targets(item):
                if t in inside and not (entry == h and t in top_label):
                    return False
        x = region[entry - h:]
        y = region[:entry - h]
        body = [copy.deepcopy(s) for s in x]
        if body and falls_through(body[-1]):
            body.append(c_ast.Break())
        body += [copy.deepcopy(s) for s in y]
        # The code after the loop: jumps to it are break.
        after = items[e + 1] if e + 1 < len(items) else None
        exit_labels = labels_of(after)[0] if after is not None else []
        for name in exit_labels:
            retarget(body, name, c_ast.Break)
        loop = self.tidy_loop(c_ast.For(None, None, None, c_ast.Compound(body)))
        if entry != h:
            # The `goto T` that entered the loop goes; its labels stay, on the loop.
            loop = wrap(labels_of(items[h - 1])[0], loop)
        new = items[:h - (1 if entry != h else 0)] + [loop] + items[e + 1:]
        items[:] = new
        return True

    def tidy_loop(self, loop):
        body = loop.stmt.block_items
        # A step first: plain statements at the end, entered only by jumps
        # from the body (never by falling in), become the for's step and
        # those jumps continue.  Only the run's first statement may carry
        # labels; the others turn into expressions.
        for start in range(len(body) - 1, 0, -1):
            names, _ = labels_of(body[start])
            if not simple(labels_of(body[start])[1]) or any(labels_of(s)[0] for s in body[start + 1:]):
                break
            if not names:
                continue
            # Every jump to it must be one that can become continue: in the
            # body, and not inside an inner loop (there continue means the
            # inner loop).
            refs_in = sum(g.name in names for s in body[:start] for g, _, _ in gotos(s, skip_loops=True))
            refs_anywhere = sum(t in names for s in self.items for t in targets(s))
            refs_deep = sum(t in names for s in body for t in targets(s))
            if refs_in and refs_in == refs_deep and refs_anywhere <= refs_deep \
                    and not falls_through(body[start - 1]):
                step = [labels_of(s)[1] for s in body[start:]]
                del body[start:]
                for name in names:
                    retarget(body, name, c_ast.Continue)
                loop.next = step[0] if len(step) == 1 else c_ast.ExprList(step)
            break
        # Without a step, a jump to the top of for (;;) is continue.  With
        # one it is not (continue would run the step), so it stays a goto.
        if body and loop.next is None:
            for name in labels_of(body[0])[0]:
                retarget(body, name, c_ast.Continue)
        return self.simplify_loop(loop)

    def simplify_loop(self, loop):
        body = loop.stmt.block_items
        changed = True
        while changed and body:
            changed = False
            last = body[-1]
            if isinstance(last, c_ast.Continue):
                body.pop()
                changed = True
                continue
            # if (c) continue; break;  ->  if (!c) break;
            if len(body) >= 2 and isinstance(last, c_ast.Break) and isinstance(body[-2], c_ast.If) \
                    and isinstance(body[-2].iftrue, c_ast.Continue) and body[-2].iffalse is None:
                body[-2:] = [c_ast.If(negate(body[-2].cond), c_ast.Break(), None)]
                changed = True
                continue
        # Leading if (c) break;  ->  condition.
        if loop.cond is None and body and isinstance(body[0], c_ast.If) and \
                isinstance(body[0].iftrue, c_ast.Break) and body[0].iffalse is None:
            loop.cond = negate(body[0].cond)
            del body[0]
        # A trailing if (c) break; with no other way out or continue: do-while.
        if loop.cond is None and loop.next is None and body and isinstance(body[-1], c_ast.If) and \
                isinstance(body[-1].iftrue, c_ast.Break) and body[-1].iffalse is None and \
                len(breaks(loop.stmt)) == 1 and not has_continue(loop.stmt):
            cond = negate(body[-1].cond)
            del body[-1]
            return c_ast.DoWhile(cond, c_ast.Compound(body))
        return loop

    # ------------------------------------------------------------ if/else
    def make_if(self, items):
        where = {}
        for i, item in enumerate(items):
            for name in labels_of(item)[0]:
                where[name] = i
        best = None
        for i, item in enumerate(items):
            names, stmt = labels_of(item)
            if isinstance(stmt, c_ast.If) and isinstance(stmt.iftrue, c_ast.Goto) and stmt.iffalse is None:
                k = where.get(stmt.iftrue.name)
                if k is not None and k > i + 1 and (best is None or k - i < best[1] - best[0]):
                    if self.closed(items, i + 1, k, stmt.iftrue.name):
                        best = (i, k)
        if best is None:
            return False
        i, k = best
        names, stmt = labels_of(items[i])
        label = stmt.iftrue.name
        then = items[i + 1:k]
        orelse = None
        end = k
        last_names, last = labels_of(then[-1])
        if isinstance(last, c_ast.Goto) and not last_names and last.name in where and where[last.name] > k \
                and self.refs(label) == 1 and self.closed(items, k, where[last.name], last.name, entry=label):
            m = where[last.name]
            orelse = items[k:m]
            then = then[:-1]
            end = m
            orelse = [copy.deepcopy(s) for s in orelse]
            first_names, first = labels_of(orelse[0])
            orelse[0] = wrap([n for n in first_names if n != label], first)
        new_if = c_ast.If(negate(stmt.cond), c_ast.Compound([copy.deepcopy(s) for s in then]),
                          c_ast.Compound(orelse) if orelse is not None else None)
        items[i:end] = [wrap(names, new_if)]
        return True

    def closed(self, items, a, b, label, entry=None):
        """No jump from outside items[a:b] lands inside it (its first label
        may be the entry when given)."""
        inside = set()
        for idx in range(a, b):
            inside.update(labels_of(items[idx])[0])
        for idx, item in enumerate(items):
            if a <= idx < b:
                continue
            for t in targets(item):
                if t in inside and t != entry:
                    return False
        return True

    # ------------------------------------------------------------ driver
    def run(self):
        self.structure(self.items)
        drop_dead_labels(self.items)
        return self.items

    def structure(self, items):
        for _ in range(500):
            if not (self.make_loop(items) or self.make_if(items)):
                break
        for item in items:
            for node, _, _ in walk(item):
                if isinstance(node, c_ast.Compound) and node is not item:
                    inner = node.block_items or []
                    if any(isinstance(labels_of(s)[1], (c_ast.Goto, c_ast.If)) for s in inner):
                        self.structure(inner)


def drop_dead_labels(items):
    used = {t for item in items for t in targets(item)}

    def clean(node):
        for name, child in node.children():
            if isinstance(child, c_ast.Label) and child.name not in used:
                setattr_slot(node, name, unlabel(child, used))
            clean(child)

    for idx, item in enumerate(items):
        if isinstance(item, c_ast.Label):
            items[idx] = unlabel(item, used)
        clean(items[idx])


def unlabel(item, used):
    names, stmt = labels_of(item)
    return wrap([n for n in names if n in used], stmt)


def merge_empty(items):
    """L: ; stmt  ->  L: stmt, and bare ; dropped (the same program)."""
    out, pending = [], []
    for item in items:
        names, stmt = labels_of(item)
        if isinstance(stmt, c_ast.EmptyStatement):
            pending += names
            continue
        out.append(wrap(pending + names, stmt))
        pending = []
    if pending:
        out.append(wrap(pending, c_ast.EmptyStatement()))
    return out


def strip_empty(node):
    for child_node, _, _ in walk(node):
        if isinstance(child_node, c_ast.Compound) and child_node.block_items:
            child_node.block_items = merge_empty(child_node.block_items)


def structure(items):
    """Structured statements for a flat goto body (labels as c_ast.Label)."""
    out = Structurer(merge_empty(items)).run()
    holder = c_ast.Compound(out)
    strip_empty(holder)
    return holder.block_items
