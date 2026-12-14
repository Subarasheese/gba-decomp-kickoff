#!/usr/bin/env python3
"""Run the permuter over many functions at once.

usage: mass.py [ADDR ...] [--from FILE] [--drafts PATTERN] [--time SECONDS]
               [--jobs J] [--parallel N] [--out DIR]

Each function needs a draft: C that does what the function does and
compiles to about the right size.  PATTERN locates it, with {addr} replaced
by the address (default: build/swarm/{addr}/draft.c, then
build/swarm/{addr}/best.c, then the newest lift report's C for it, as
`make lift` writes under build/*/drafts or build/*/verified).  Without
addresses, every function with a swarm draft is taken.  N functions run at a time, each with J workers, for up to
SECONDS each.  Results go to DIR/{addr}/ (match.c, best.c, log) and a
summary to DIR/summary.json, listing for each match the entry
(name, addr, size, source, flags, symbols, callees) that
config/functions.json needs; copy match.c into src/ and set "source".
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from matcher import core  # noqa: E402
from matcher.permute import entry_flags, find_size  # noqa: E402

FALLBACKS = ('build/swarm/{addr}/draft.c', 'build/swarm/{addr}/best.c')


def lift_draft(root, address):
    """The C the newest lift report holds for the function, if any."""
    key = '0x%08X' % address
    for report in sorted(root.glob('build/*/report.json'), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            rows = json.loads(report.read_text()).get('functions', [])
        except (OSError, ValueError):
            continue
        for row in rows:
            if row.get('address', '').upper() == key.upper() and row.get('source'):
                path = report.parent / row['source']
                if path.is_file():
                    return path
    return None


def draft_for(root, pattern, address):
    key = '0x%08X' % address
    for candidate in ([pattern] if pattern else []) + list(FALLBACKS):
        path = root / candidate.format(addr=key)
        if path.is_file():
            return path
    return lift_draft(root, address)


def size_for(root, address):
    """Bytes the function spans, literal pool included (permute.find_size)."""
    return find_size(root, address)


def region(address, size, source, flags):
    """The config/functions.json entry for a matched source."""
    text = source.read_text()
    name = 'func_%08X' % address
    callees = {'func_' + h.upper(): '0x' + h.upper()
               for h in sorted(set(core.CALLEE_NAME.findall(text))) if 'func_' + h.upper() != name}
    symbols = {symbol: {'addr': value} for symbol, value in core.SYMBOL_LINE.findall(text)}
    return {'name': name, 'addr': '0x%08X' % address, 'size': size,
            'source': 'src/%s.c' % name, 'flags': list(flags), 'symbols': symbols, 'callees': callees}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('addresses', nargs='*', type=lambda v: int(v, 16))
    parser.add_argument('--from', dest='from_file', help='file with addresses (JSON list or one per line)')
    parser.add_argument('--drafts', help='draft path pattern with {addr}')
    parser.add_argument('--time', type=float, default=300)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--parallel', type=int, default=max(1, (os.cpu_count() or 4) // 8))
    parser.add_argument('--out', default='build/match')
    args = parser.parse_args()
    root = core.find_root()
    addresses = list(args.addresses)
    if args.from_file:
        text = Path(args.from_file).read_text()
        try:
            addresses += [int(str(a), 16) for a in json.loads(text)]
        except ValueError:
            # One address per token, with or without 0x, in the file's order.
            addresses += [int(a, 16) for a in re.findall(r'\b(?:0x)?([0-9A-Fa-f]{8})\b', text)]
        if not addresses:
            raise SystemExit('no addresses in %s' % args.from_file)
    if not addresses:
        addresses = sorted(int(p.parent.name, 16) for pattern in FALLBACKS
                           for p in root.glob(pattern.format(addr='0x*')) if re.fullmatch(r'0x[0-9A-F]{8}', p.parent.name))
    flags = core.Project.load(root).flags
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    work = []
    summary = {}
    for address in dict.fromkeys(addresses):
        key = '0x%08X' % address
        draft, size = draft_for(root, args.drafts, address), size_for(root, address)
        if draft is None or not size:
            summary[key] = {'status': 'no draft' if draft is None else 'no size'}
            continue
        work.append((address, draft, size))
    print('%d functions with drafts, %d skipped' % (len(work), len(summary)), flush=True)
    running = []
    permute = Path(__file__).with_name('permute.py')
    while work or running:
        while work and len(running) < args.parallel:
            address, draft, size = work.pop(0)
            directory = out / ('0x%08X' % address)
            directory.mkdir(exist_ok=True)
            (directory / 'match.c').unlink(missing_ok=True)
            log = open(directory / 'log', 'w')
            process = subprocess.Popen([sys.executable, str(permute), '%08X' % address, str(draft),
                                        '--size', str(size), '--jobs', str(args.jobs), '--time', str(args.time),
                                        '--out', str(directory)], stdout=log, stderr=subprocess.STDOUT,
                                       cwd=root)
            running.append((address, size, directory, process, log))
        time.sleep(2)
        for item in list(running):
            address, size, directory, process, log = item
            if process.poll() is None:
                continue
            running.remove(item)
            log.close()
            key = '0x%08X' % address
            lines = (directory / 'log').read_text().splitlines()
            best = next((int(m.group(1)) for line in reversed(lines)
                         for m in [re.search(r'best score (\d+)', line)] if m), None)
            if (directory / 'match.c').is_file():
                summary[key] = {'status': 'match', 'source': str((directory / 'match.c').relative_to(root)),
                                'entry': region(address, size, directory / 'match.c',
                                                entry_flags(root, address) or flags)}
            else:
                summary[key] = {'status': 'no match' if best is not None else 'error', 'best_score': best,
                                'last': lines[-1] if lines else ''}
            print('%s %s %s' % (key, summary[key]['status'],
                                '' if summary[key]['status'] == 'match' else summary[key].get('best_score')),
                  flush=True)
            (out / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True))
    matched = sum(v['status'] == 'match' for v in summary.values())
    print('%d matched of %d; summary in %s' % (matched, len(summary), out / 'summary.json'))


if __name__ == '__main__':
    main()
