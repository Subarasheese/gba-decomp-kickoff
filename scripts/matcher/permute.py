#!/usr/bin/env python3
"""Search source rewrites of a C function until it compiles to the ROM's bytes.

usage: permute.py ADDR SOURCE.c [--size N] [--jobs J] [--time SECONDS] [--out DIR]
       permute.py ADDR SOURCE.c --score        (score once and show both listings)

SOURCE.c defines func_<ADDR> (for example func_080F0D78).  Calls to other
functions are named func_XXXXXXXX and globals can be declared with lines
    // SYMBOL gName 0x03001234
Start from C that already does what the function does and compiles to about
the right size.  Workers rewrite it at random (operand order, temporaries,
types, nesting of conditions, statement order, loop forms), keep what brings
the instructions closer to the ROM's, and stop when one candidate links to
the ROM's exact bytes.  Rewrites keep what the function does (matcher/mutate.py),
and a candidate that agbcc warns may read a variable before setting it, where
the source did not, is refused.  The match is written to DIR/match.c (default: next to
SOURCE.c), the best candidate so far to DIR/best.c.
"""
import argparse
import copy
import json
import math
import multiprocessing
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pycparser import c_ast, c_generator, c_parser  # noqa: E402

from matcher import core  # noqa: E402
from matcher import mutate as rewrites  # noqa: E402
from matcher.mutate import mutate  # noqa: E402
from matcher.normalize import LEVELS, normalize  # noqa: E402

GNU_NOISE = [
    (re.compile(r'__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)'), ''),
    (re.compile(r'\b__inline__\b|\b__inline\b'), 'inline'),
    (re.compile(r'\b__restrict__\b|\b__restrict\b'), ''),
    (re.compile(r'\b__extension__\b'), ''),
]


def parse(text):
    for pattern, replacement in GNU_NOISE:
        text = pattern.sub(replacement, text)
    return c_parser.CParser().parse(text, 'candidate.c')


def function_index(ast, name):
    for i, node in enumerate(ast.ext):
        if isinstance(node, c_ast.FuncDef) and node.decl.name == name:
            return i
    raise SystemExit('the source does not define %s' % name)


def render(ast):
    return c_generator.CGenerator().visit(ast)


def find_row(root, address, field):
    """The function's row from the newest lift report that lists it with field."""
    key = '0x%08X' % address
    for report in sorted(root.glob('build/*/report.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            rows = json.loads(report.read_text()).get('functions', [])
        except (OSError, ValueError):
            continue
        for row in rows:
            if row.get('address', '').upper() == key.upper() and row.get(field):
                return row
    return None


def find_size(root, address, project=None):
    """Bytes the function spans: build/swarm/0xADDR/size when someone has
    pinned it, else the newest lift report's code size extended over the
    function's literal pool (core.full_size)."""
    pinned = Path(root) / ('build/swarm/0x%08X/size' % address)
    if pinned.is_file():
        return int(pinned.read_text().split()[0], 0)
    row = find_row(root, address, 'size')
    if not row:
        return None
    project = project or core.Project.load(root)
    return core.full_size(project, address, row['size'])


def entry_flags(root, address):
    """The flags of the function's config/functions.json entry, if any."""
    path = Path(root) / 'config/functions.json'
    try:
        entries = json.loads(path.read_text()).get('functions', [])
    except (OSError, ValueError):
        return None
    for entry in entries:
        try:
            if int(str(entry.get('addr')), 0) == address:
                return entry.get('flags')
        except ValueError:
            continue
    return None


class Search:
    def __init__(self, function, text, out):
        self.function = function
        self.out = Path(out)
        self.ast = parse(text)
        self.index = function_index(self.ast, function.name)
        # Variables agbcc warns may be read before they are set in the
        # starting source; a candidate may not add to them.
        self.allowed = None

    def candidate(self, func):
        ast = c_ast.FileAST(list(self.ast.ext))
        ast.ext[self.index] = func
        return render(ast)

    def evaluate(self, text, work):
        try:
            actual, masks = self.function.compile_fast(text, work)
        except core.CompileError:
            return None, None
        if self.allowed is not None and not self.function.uninitialized <= self.allowed:
            return None, None
        return core.score(actual, masks, self.function.expected, self.function.address, self.function), actual

    def verify(self, text, work):
        try:
            return self.function.compile_linked(text, work) == self.function.expected
        except core.CompileError:
            return False

    def save_best(self, text, value):
        self.write('best.c', text)
        tmp = self.out / 'best.score.tmp'
        tmp.write_text('%d\n' % value)
        os.replace(tmp, self.out / 'best.score')

    def write(self, name, text):
        header = ''.join('// SYMBOL %s %s\n' % item for item in sorted(self.function.symbols.items()))
        path = self.out / name
        tmp = path.with_suffix('.tmp')
        tmp.write_text(header + text)
        os.replace(tmp, path)
        return path


def worker(search, seed, deadline, best, lock, found):
    rng = random.Random(seed)
    func = search.ast.ext[search.index]
    with tempfile.TemporaryDirectory() as work:
        current_score, _ = search.evaluate(search.candidate(func), work)
        if current_score is None:
            return 0
        current = mine = func
        mine_score = current_score
        tried = since_gain = 0
        while time.time() < deadline and not found.value:
            tried += 1
            candidate = copy.deepcopy(current)
            if not mutate(candidate, rng, search.ast):
                continue
            text = search.candidate(candidate)
            value, _ = search.evaluate(text, work)
            if value is None:
                continue
            # Accept improvements, ties, and now and then a worse candidate,
            # less often the worse it is (simulated annealing).
            temperature = 4.0
            if value <= current_score or rng.random() < math.exp((current_score - value) / temperature):
                current, current_score = candidate, value
            if value < mine_score:
                mine, mine_score, since_gain = candidate, value, 0
                with lock:
                    if value < best.value:
                        best.value = value
                        search.save_best(text, value)
                if value == 0 and search.verify(text, work):
                    with lock:
                        if not found.value:
                            found.value = 1
                            search.write('match.c', text)
                    break
            else:
                since_gain += 1
            if since_gain > 400:
                current, current_score, since_gain = mine, mine_score, 0
    return tried


def read_best_score(out):
    try:
        if (out / 'best.c').is_file():
            return int((out / 'best.score').read_text())
    except (OSError, ValueError):
        pass
    return 1 << 30


def normalized_start(search, work, start_score, quiet):
    """Clean a lifter draft (matcher/normalize.py) and keep it when it scores
    better than the source as given."""
    row = find_row(search.function.project.root, search.function.address, 'call_args') or {}
    original = search.ast
    best_ast, best_score, best_level = original, start_score, None
    for structured in (True, False):
        for level in LEVELS:
            trial = copy.deepcopy(original)
            try:
                normalize(trial, search.index, row.get('call_args'), level, structured)
            except Exception as error:  # a cleanup bug must not stop the search
                if not quiet:
                    print('normalize level %d%s failed: %s' % (level, ' structured' * structured, error),
                          flush=True)
                continue
            search.ast = trial
            value, _ = search.evaluate(search.candidate(trial.ext[search.index]), work)
            if value is not None and value < best_score:
                best_ast, best_score, best_level = trial, value, (level, structured)
    search.ast = best_ast
    if best_level is not None and not quiet:
        print('normalized draft (level %d%s): score %d -> %d' % (
            best_level[0], ', structured' if best_level[1] else '', start_score, best_score), flush=True)
    return best_score


def run(function, source, jobs, seconds, out, quiet=False, clean=True):
    """Search for a match; returns (found, best score, tries)."""
    text, symbols = core.preprocess(function.project, source)
    function.symbols = {**symbols, **function.symbols}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    search = Search(function, text, out)
    with tempfile.TemporaryDirectory() as work:
        start_score, actual = search.evaluate(search.candidate(search.ast.ext[search.index]), work)
        if start_score is None:
            raise SystemExit('the source does not compile')
        search.allowed = function.uninitialized
        if search.allowed and not quiet:
            print('the source may read %s before setting it' % ', '.join(sorted(search.allowed)), flush=True)
        if clean and start_score > 0:
            start_score = normalized_start(search, work, start_score, quiet)
        if start_score == 0 and search.verify(search.candidate(search.ast.ext[search.index]), work):
            search.write('match.c', search.candidate(search.ast.ext[search.index]))
            return True, 0, 0
    if not quiet:
        print('start score %d (%d bytes compiled, %d expected)' % (start_score, len(actual), function.size),
              flush=True)
    ctx = multiprocessing.get_context('fork')
    # best.c only ever improves: a later run starting from a worse draft
    # keeps the candidate an earlier run found until it beats it.
    previous = read_best_score(out)
    best, found, lock = ctx.Value('i', min(start_score, previous)), ctx.Value('i', 0), ctx.Lock()
    if start_score < previous:
        search.save_best(search.candidate(search.ast.ext[search.index]), start_score)
    elif not quiet:
        print('keeping %s (score %d)' % (out / 'best.c', previous), flush=True)
    deadline = time.time() + seconds
    counts = [ctx.Value('l', 0) for _ in range(jobs)]

    def body(seed, count):
        count.value = worker(search, seed, deadline, best, lock, found)

    processes = [ctx.Process(target=body, args=(random.randrange(1 << 30), counts[i]), daemon=True)
                 for i in range(jobs)]
    for process in processes:
        process.start()
    last = None
    while any(process.is_alive() for process in processes):
        time.sleep(1)
        if not quiet and best.value != last:
            last = best.value
            print('%5.0fs best %d' % (seconds - (deadline - time.time()), best.value), flush=True)
    for process in processes:
        process.join()
    tries = sum(count.value for count in counts)
    return bool(found.value), best.value, tries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('address', type=lambda v: int(v, 16))
    parser.add_argument('source')
    parser.add_argument('--size', type=lambda v: int(v, 0))
    parser.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument('--time', type=float, default=300, help='seconds to search (default 300)')
    parser.add_argument('--out', help='directory for best.c and match.c (default: next to SOURCE)')
    parser.add_argument('--score', action='store_true', help='score the source once and show both listings')
    parser.add_argument('--register', action='store_true',
                        help='also try the register keyword on locals (off: it is a style the originals rarely use)')
    parser.add_argument('--flags', help='compiler flags, e.g. "-O2" (default: the function\'s '
                        'config/functions.json entry, else config/compiler.json)')
    parser.add_argument('--no-normalize', action='store_true',
                        help='search from the source as given (default: also try matcher/normalize.py)')
    args = parser.parse_args()
    rewrites.ALLOW_REGISTER[0] = args.register
    project = core.Project.load(Path(args.source).resolve().parent)
    flags = args.flags.split() if args.flags else entry_flags(project.root, args.address)
    if flags:
        project.flags = list(flags)
    size = args.size or find_size(project.root, args.address)
    if not size:
        raise SystemExit('pass --size: no lift report lists 0x%08X' % args.address)
    function = core.Function(project, args.address, size)
    if args.score:
        text, function.symbols = core.preprocess(project, args.source)
        with tempfile.TemporaryDirectory() as work:
            actual, masks = function.compile_fast(text, work)
            value = core.score(actual, masks, function.expected, args.address, function)
            # List the linked bytes, so call targets and pool words show
            # their real values; fall back to the object's bytes.
            try:
                shown = function.compile_linked(text, work)
            except core.CompileError:
                shown = actual
            exact = value == 0 and shown == function.expected
        print(core.side_by_side(shown, function.expected, args.address))
        print('SCORE %d%s (%d bytes compiled, %d expected)' % (
            value, ' MATCH' if exact else '', len(actual), size))
        sys.exit(0 if exact else 1)
    out = Path(args.out) if args.out else Path(args.source).resolve().parent
    found, value, tries = run(function, args.source, args.jobs, args.time, out, clean=not args.no_normalize)
    print('%s after %d candidates; best score %d; %s' % (
        'MATCH' if found else 'no match', tries, value, out / ('match.c' if found else 'best.c')))
    sys.exit(0 if found else 1)


if __name__ == '__main__':
    main()
