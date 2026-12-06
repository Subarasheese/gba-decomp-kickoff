#!/usr/bin/env python3
"""Generate a native PC build from lifted GBA decomp C sources (no CPU emulation).

Input:  build/lift_equiv/report.json + build/lift_equiv/func_*.c + config/compiler.json
Output: port/gen/*.c, port/gen/port_config.h, port/gen/port_dispatch.c, port/gen/port_stubs.c
"""
import json
import os
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if not os.path.exists(os.path.join(ROOT, 'config', 'compiler.json')):
    ROOT = os.getcwd()
LIFT = os.path.join(ROOT, 'build', 'lift_equiv')
OUT = os.path.join(ROOT, 'port', 'gen')
for cand in (os.path.join(ROOT, 'tools'), os.path.dirname(__file__)):
    if os.path.isdir(cand) and cand not in sys.path:
        sys.path.insert(0, cand)
import lift_cfg
from lift_thumb import Unsupported
import check_signatures

STORE_RE = re.compile(
    r'^(\s*)\*\(volatile (unsigned char|unsigned short|unsigned int) \*\)\((.+)\) = (.+);$'
)
LOAD_PREFIXES = [
    ('*(volatile unsigned char *)(',  'gba_r8((uint32_t)(uintptr_t)('),
    ('*(volatile signed char *)(',    'gba_rs8((uint32_t)(uintptr_t)('),
    ('*(volatile unsigned short *)(', 'gba_r16((uint32_t)(uintptr_t)('),
    ('*(volatile short *)(',          'gba_rs16((uint32_t)(uintptr_t)('),
    ('*(volatile unsigned int *)(',   'gba_r32((uint32_t)(uintptr_t)('),
]
CALLBACK_RE = re.compile(
    r'\(\(unsigned int \(\*\)\([^)]+\)\)\(([^)]+)\)\)\(([^)]*)\)'
)
ARM_TAIL_RE = re.compile(r'call_arm_target\(([^,]+),\s*([^)]+)\)')
FRAME_RE = re.compile(r'^(\s*)unsigned int frame\[(\d+)\];$')
DEF_RE = re.compile(r'^(?:unsigned int|void|int|unsigned long long)\s+(func_[0-9A-Fa-f]+)\(')
EXTERN_RE = re.compile(r'^extern\s+(unsigned int|void|int|unsigned long long)\s+(func_[0-9A-Fa-f]+)\(([^)]*)\);')


def pad_args(arg_str: str) -> str:
    args = [a.strip() for a in arg_str.split(',') if a.strip()]
    while len(args) < 4:
        args.append('0u')
    return ', '.join(args[:4])


def rewrite_loads(line: str) -> str:
    for prefix, repl in LOAD_PREFIXES:
        while True:
            idx = line.find(prefix)
            if idx == -1:
                break
            start = idx + len(prefix)
            depth = 1
            j = start
            while j < len(line) and depth > 0:
                if line[j] == '(':
                    depth += 1
                elif line[j] == ')':
                    depth -= 1
                j += 1
            if depth != 0:
                break
            expr = line[start:j - 1]
            line = line[:idx] + repl + expr + '))' + line[j:]
    return line


def transform(text: str) -> str:
    out = []
    for line in text.splitlines():
        if line.startswith('extern unsigned int bios_') or line.startswith('extern void bios_'):
            continue
        if line.startswith('extern unsigned int call_arm_target'):
            continue
        m = FRAME_RE.match(line)
        if m:
            out.append('%sGBA_FRAME(frame, %s);' % (m.group(1), m.group(2)))
            continue
        m = STORE_RE.match(line)
        if m:
            ind, ty, addr, val = m.groups()
            fn = {'unsigned char': 'gba_w8', 'unsigned short': 'gba_w16', 'unsigned int': 'gba_w32'}[ty]
            cast = {'unsigned char': 'uint8_t', 'unsigned short': 'uint16_t', 'unsigned int': 'uint32_t'}[ty]
            addr = rewrite_loads(addr)
            val = rewrite_loads(val)
            out.append('%s%s((uint32_t)(uintptr_t)(%s), (%s)(%s));' % (ind, fn, addr, cast, val))
            continue
        line = rewrite_loads(line)
        line = CALLBACK_RE.sub(lambda m: 'gba_call(%s, %s)' % (m.group(1), pad_args(m.group(2))), line)
        line = ARM_TAIL_RE.sub(lambda m: 'gba_call(%s, %s)' % (m.group(1), pad_args(m.group(2))), line)
        out.append(line)
    return '#include "port_game.h"\n' + '\n'.join(out) + '\n'


def write_port_config(cfg: dict, out_dir: str):
    port_cfg = cfg.get('port', {})
    entry_addr = int(port_cfg.get('entry', '0x08000180'), 0)
    irq_table = int(port_cfg.get('irq_table', '0x03007FFC'), 0)
    title = port_cfg.get('title', 'GBA Native Port')
    copies = port_cfg.get('crt0_copies', cfg.get('relocated_arm_copies', []))

    lines = [
        '#ifndef PORT_CONFIG_H',
        '#define PORT_CONFIG_H',
        '#include <string.h>',
        '#define GBA_PORT_ENTRY_FN func_%08X' % entry_addr,
        '#define GBA_PORT_IRQ_TABLE_ADDR 0x%08Xu' % irq_table,
        '#define GBA_PORT_TITLE "%s"' % title.replace('"', '\\"'),
        'static inline void gba_port_apply_crt0_copies(void) {',
    ]
    for c in copies:
        rom_off = int(c['rom'], 0)
        if rom_off >= 0x08000000:
            rom_off -= 0x08000000
        dst = int(c['dst'], 0)
        size = int(c['size'], 0)
        if 0x03000000 <= dst < 0x03008000:
            lines.append('    if (g_rom_size >= 0x%Xu) memcpy(g_iwram + 0x%Xu, g_rom + 0x%Xu, 0x%Xu);'
                         % (rom_off + size, dst - 0x03000000, rom_off, size))
        elif 0x02000000 <= dst < 0x02040000:
            lines.append('    if (g_rom_size >= 0x%Xu) memcpy(g_ewram + 0x%Xu, g_rom + 0x%Xu, 0x%Xu);'
                         % (rom_off + size, dst - 0x02000000, rom_off, size))
    lines.append('}')
    lines.append('#endif')
    with open(os.path.join(out_dir, 'port_config.h'), 'w') as fh:
        fh.write('\n'.join(lines) + '\n')


def main():
    cfg_path = os.path.join(ROOT, 'config', 'compiler.json')
    cfg = json.load(open(cfg_path))
    report_path = os.path.join(LIFT, 'report.json')
    report = json.load(open(report_path))['functions'] if os.path.exists(report_path) else []

    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(OUT):
        if name.endswith('.c') or name == 'port_config.h':
            os.remove(os.path.join(OUT, name))

    write_port_config(cfg, OUT)

    defined = {}
    externs = {}
    for f in report:
        if f['status'] not in ('verified', 'partial', 'unexercised') or not f.get('source'):
            continue
        src = os.path.join(LIFT, f['source'])
        if not os.path.exists(src):
            continue
        text = open(src).read()
        name = None
        for line in text.splitlines():
            m = DEF_RE.match(line)
            if m:
                name = m.group(1)
                break
            m = EXTERN_RE.match(line)
            if m:
                externs.setdefault(m.group(2), (m.group(1), m.group(3)))
        if name is None or name in defined:
            continue
        defined[name] = int(name[5:], 16)
        with open(os.path.join(OUT, name + '.c'), 'w') as fh:
            fh.write(transform(text))

    funcs_path = os.path.join(ROOT, 'config', 'functions.json')
    funcs_cfg = json.load(open(funcs_path)).get('functions', []) if os.path.exists(funcs_path) else []
    rom_path = os.path.join(ROOT, cfg.get('rom', 'baserom.gba'))
    base = int(cfg.get('base', '0x08000000'), 0)
    if os.path.exists(rom_path):
        rom = open(rom_path, 'rb').read()
        lifter = lift_cfg.ControlFlowLifter(
            rom, base,
            wide_callees={int(a, 0): tuple(r) for a, r in cfg.get('thumb_wide_callees', {}).items()},
            indirect_thunks={int(a, 0): r for a, r in cfg.get('thumb_indirect_thunks', {}).items()},
            max_size=16384,
            stack_args={int(a, 0): n for a, n in cfg.get('thumb_stack_args', {}).items()},
            stack_call_widths={int(a, 0): tuple(w) for a, w in cfg.get('thumb_stack_call_widths', {}).items()},
            void_callees={int(a, 0) for a in cfg.get('thumb_void_callees', [])},
            infer_thunk_arity=True,
            noreturn_funcs={int(a, 0) for a in cfg.get('thumb_noreturn', [])},
            uninit_zero={int(a, 0): regs for a, regs in cfg.get('thumb_uninit_zero', {}).items()},
            preserve_ip_sites={int(a, 0) for a in cfg.get('thumb_preserve_ip_sites', [])},
            long_branches={int(a, 0): [int(t, 0) for t in ts] for a, ts in cfg.get('thumb_long_branches', {}).items()},
        )
        queue = ([int(f['addr'], 0) for f in funcs_cfg]
                 + [int(a, 0) for a in cfg.get('thumb_extra_entries', [])]
                 + [int(n[5:], 16) for n in externs])
        if 'entry' in cfg.get('port', {}):
            queue.append(int(cfg['port']['entry'], 0))
        seen = set()
        while queue:
            a = queue.pop()
            if a in seen or ('func_%08X' % a) in defined:
                continue
            seen.add(a)
            if not (base <= a < base + len(rom)):
                continue
            try:
                lifted = lifter.lift(a)
            except Unsupported:
                continue
            name = 'func_%08X' % a
            c_text = lifted['c'].replace(' func(', ' %s(' % name, 1)
            for line in c_text.splitlines():
                m = EXTERN_RE.match(line)
                if m:
                    externs.setdefault(m.group(2), (m.group(1), m.group(3)))
                    ca = int(m.group(2)[5:], 16)
                    if ca not in seen:
                        queue.append(ca)
            defined[name] = a
            with open(os.path.join(OUT, name + '.c'), 'w') as fh:
                fh.write(transform(c_text))

    missing = sorted(set(externs) - set(defined))
    with open(os.path.join(OUT, 'port_stubs.c'), 'w') as fh:
        fh.write('#include "port_game.h"\n')
        for name in missing:
            ret, params = externs[name]
            addr = int(name[5:], 16)
            p_list = [p.strip() for p in params.split(',') if p.strip()]
            decls = ', '.join('%s a%d' % (p, i) for i, p in enumerate(p_list))
            pass_a = ', '.join('a%d' % i if i < len(p_list) else '0u' for i in range(4))
            if ret == 'void':
                fh.write('void %s(%s) { (void)gba_missing(0x%08Xu, %s); }\n' % (name, decls, addr, pass_a))
            else:
                fh.write('%s %s(%s) { return (%s)gba_missing(0x%08Xu, %s); }\n' % (ret, name, decls, ret, addr, pass_a))

    entries = sorted((addr, name) for name, addr in defined.items())
    with open(os.path.join(OUT, 'port_dispatch.c'), 'w') as fh:
        fh.write('#include "port_game.h"\n')
        for _, name in entries:
            fh.write('extern void %s(void);\n' % name)
        fh.write('const GbaDispatchEntry g_dispatch_table[] = {\n')
        for addr, name in entries:
            fh.write('    {0x%08Xu, (void (*)(void))%s},\n' % (addr, name))
        fh.write('};\nconst uint32_t g_dispatch_count = %d;\n' % len(entries))

    print('generated %d native functions, %d stubs' % (len(defined), len(missing)))
    rc = check_signatures.check_dir(OUT, cfg_path)
    if rc != 0:
        sys.exit(rc)


if __name__ == '__main__':
    main()
