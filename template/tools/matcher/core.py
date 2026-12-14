"""Compile candidate C for one ROM function and score it against the ROM.

A candidate is scored from its object file, without linking: the bytes the
linker would fill in (call targets and symbol addresses) are masked on both
sides, using the object's relocations.  A candidate that scores 0 is then
linked at the function's address, with every `func_XXXXXXXX` callee and
every `// SYMBOL name 0xADDR` symbol pinned, and its bytes compared exactly.
"""
import difflib
import json
import os
import re
import shutil
import struct
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import capstone

R_ARM_ABS32 = 2
R_ARM_THM_CALL = 10
SYMBOL_LINE = re.compile(r'//\s*SYMBOL\s+(\w+)\s+(0x[0-9A-Fa-f]+)')
CALLEE_NAME = re.compile(r'\bfunc_([0-9A-Fa-f]{8})\b')
UNINITIALIZED = re.compile(r"`(\w+)' might be used uninitialized")


def find_root(start=None):
    """The project root: the nearest directory with config/compiler.json
    above `start`, else above $GBA_DECOMP_PROJECT or the working directory."""
    for origin in (start, os.environ.get('GBA_DECOMP_PROJECT'), Path.cwd()):
        if origin is None:
            continue
        here = Path(origin).resolve()
        for directory in (here, *here.parents):
            if (directory / 'config/compiler.json').is_file():
                return directory
    raise SystemExit('no config/compiler.json found; set GBA_DECOMP_PROJECT')


@dataclass
class Project:
    """Compiler, assembler, linker and ROM of a project.

    Reads config/compiler.json.  Keys it uses, all optional: `compiler`,
    `as`, `ld` and `cpp` (paths relative to the project), `flags`
    (compiler flags, default -O2 -mthumb-interwork), `rom` and `base`.
    """
    root: Path
    compiler: Path
    assembler: Path
    linker: Path
    preprocessor: list
    flags: list
    rom: bytes
    base: int

    @classmethod
    def load(cls, root=None):
        root = find_root(root)
        cfg = json.loads((root / 'config/compiler.json').read_text())

        def tool(key, *defaults):
            for candidate in ((cfg[key],) if key in cfg else ()) + defaults:
                path = root / candidate
                if path.is_file():
                    return path
                found = shutil.which(str(candidate))
                if found:
                    return Path(found)
            raise SystemExit('cannot find the %s (config key %r)' % (key, key))

        binutils = 'toolchain/binutils/usr/bin/arm-none-eabi-'
        compiler = tool('compiler', 'toolchain/agbcc/bin/agbcc')
        assembler = tool('as', binutils + 'as', 'arm-none-eabi-as')
        linker = tool('ld', binutils + 'ld', 'arm-none-eabi-ld')
        if 'cpp' in cfg:
            preprocessor = [str(root / cfg['cpp']) if (root / cfg['cpp']).is_file() else cfg['cpp'], '-P']
        elif shutil.which('clang'):
            preprocessor = ['clang', '--target=arm-none-eabi', '-mcpu=arm7tdmi', '-mthumb',
                            '-std=gnu89', '-E', '-P']
        else:
            preprocessor = ['cpp', '-P', '-undef', '-traditional-cpp']
        include = [f'-I{root / d}' for d in ('include', 'src') if (root / d).is_dir()]
        rom_path = root / cfg.get('rom', 'baserom.gba')
        return cls(root, compiler, assembler, linker, preprocessor + include,
                   list(cfg.get('flags', ['-O2', '-mthumb-interwork'])),
                   rom_path.read_bytes(), int(str(cfg.get('base', '0x08000000')), 0))

    def target(self, address, size):
        return self.rom[address - self.base: address - self.base + size]


def run(*command, cwd=None, stdin=None):
    result = subprocess.run([str(c) for c in command], cwd=cwd, input=stdin,
                            capture_output=True)
    if result.returncode:
        raise CompileError((result.stderr or result.stdout).decode(errors='replace')[-2000:])
    return result.stdout


class CompileError(Exception):
    pass


def preprocess(project, source_path):
    """Preprocessed text of a C file, and the symbols its comments declare."""
    text = Path(source_path).read_text()
    symbols = dict(SYMBOL_LINE.findall(text))
    out = run(*project.preprocessor, source_path)
    return out.decode(), symbols


# ---------------------------------------------------------------- ELF reading

def elf_sections(data):
    if data[:4] != b'\x7fELF' or data[4] != 1:
        raise CompileError('not a 32-bit ELF file')
    shoff, = struct.unpack_from('<I', data, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x2E)
    headers = [struct.unpack_from('<IIIIIIIIII', data, shoff + i * shentsize) for i in range(shnum)]
    names = headers[shstrndx]

    def name(offset):
        start = names[4] + offset
        return data[start:data.index(b'\0', start)].decode()
    return [dict(name=name(h[0]), type=h[1], addr=h[3], offset=h[4], size=h[5],
                 link=h[6], info=h[7], entsize=h[9]) for h in headers]


def elf_symbols(data, sections):
    for section in sections:
        if section['type'] != 2:  # SHT_SYMTAB
            continue
        strings = sections[section['link']]
        for i in range(section['size'] // 16):
            st_name, value, size, info, other, shndx = struct.unpack_from(
                '<IIIBBH', data, section['offset'] + 16 * i)
            start = strings['offset'] + st_name
            yield data[start:data.index(b'\0', start)].decode(), value, size, info, shndx


class Masks(set):
    """Offsets the linker fills in, with the relocations that fill them:
    (offset, type, symbol name, addend word)."""
    relocs = ()


def text_of(data, function):
    """Bytes of `function` in an object or linked ELF, and the offsets in
    them the linker fills in."""
    sections = elf_sections(data)
    text_index = next(i for i, s in enumerate(sections) if s['name'] == '.text')
    text = sections[text_index]
    blob = data[text['offset']:text['offset'] + text['size']]
    symbols = list(elf_symbols(data, sections))
    starts = sorted({value & ~1 for name, value, size, info, shndx in symbols
                     if shndx == text_index and info & 0xF == 2})  # STT_FUNC
    start = next((value & ~1 for name, value, size, info, shndx in symbols
                  if name == function and shndx == text_index), None)
    if start is None:
        raise CompileError('%s is not defined' % function)
    start -= text['addr']
    end = next((s - text['addr'] for s in starts if s - text['addr'] > start), len(blob))
    masks = Masks()
    relocs = []
    for section in sections:
        if section['type'] == 9 and section['info'] == text_index:  # SHT_REL for .text
            for i in range(section['size'] // 8):
                offset, info = struct.unpack_from('<II', data, section['offset'] + 8 * i)
                if info & 0xFF in (R_ARM_ABS32, R_ARM_THM_CALL) and start <= offset < end:
                    masks.update(range(offset - start, offset - start + 4))
                    name = symbols[info >> 8][0] if info >> 8 < len(symbols) else ''
                    addend = struct.unpack_from('<I', blob, offset)[0]
                    relocs.append((offset - start, info & 0xFF, name, addend))
    masks.relocs = relocs
    return blob[start:end], masks


# ---------------------------------------------------------------- compiling

@dataclass
class Function:
    """One ROM function to match: where it is, and its bytes."""
    project: Project
    address: int
    size: int
    symbols: dict = field(default_factory=dict)

    @property
    def name(self):
        return 'func_%08X' % self.address

    @property
    def expected(self):
        return self.project.target(self.address, self.size)

    def assemble(self, c_text, work):
        work = Path(work)
        (work / 'c.i').write_text(c_text)
        # -Wuninitialized only adds warnings; the code is the same.  The
        # names it reports are kept so a search can refuse candidates that
        # read a variable before setting it.
        result = subprocess.run([str(self.project.compiler), *self.project.flags, '-Wuninitialized',
                                 '-o', str(work / 'c.s'), str(work / 'c.i')], capture_output=True)
        if result.returncode:
            raise CompileError((result.stderr or result.stdout).decode(errors='replace')[-2000:])
        self.uninitialized = frozenset(UNINITIALIZED.findall(result.stderr.decode(errors='replace')))
        run(self.project.assembler, '-mcpu=arm7tdmi', '-mthumb-interwork',
            '-o', work / 'c.o', work / 'c.s')
        return work / 'c.o'

    def trim(self, data):
        """Drop the halfword the assembler pads .text with to a word boundary
        (a Thumb nop, mov r8, r8, or zero) when the function ends two bytes
        short of one: it lies past the function, where the ROM has the next
        function."""
        if len(data) == self.size + 2 and self.size % 4 == 2 and data[-2:] in (b'\xc0\x46', b'\0\0'):
            return data[:-2]
        return data

    def compile_fast(self, c_text, work):
        """Bytes of the function from its object file, with the offsets
        the linker fills in."""
        data, masks = text_of(self.assemble(c_text, work).read_bytes(), self.name)
        return self.trim(data), masks

    def address_of(self, name):
        """Where the linker would put a symbol: callees by their name,
        globals by their SYMBOL line; None for anything else."""
        found = CALLEE_NAME.fullmatch(name)
        if found:
            return int(found.group(1), 16) | 1
        if name in self.symbols:
            return int(str(self.symbols[name]), 0)
        return None

    def reloc_errors(self, masks):
        """Relocations that would not reproduce the ROM's word: a call to
        another function, or a literal naming another symbol."""
        expected = self.expected
        errors = 0
        for offset, kind, name, addend in getattr(masks, 'relocs', ()):
            want = self.address_of(name)
            if want is None:
                continue
            if offset + 4 > len(expected):
                errors += 1
                continue
            if kind == R_ARM_THM_CALL:
                high, low = struct.unpack_from('<HH', expected, offset)
                if high & 0xF800 != 0xF000 or low & 0xF800 != 0xF800:
                    errors += 1
                    continue
                displacement = ((high & 0x7FF) << 12 | (low & 0x7FF) << 1)
                displacement -= (1 << 23) if displacement & (1 << 22) else 0
                errors += (self.address + offset + 4 + displacement) != want & ~1
            else:
                errors += struct.unpack_from('<I', expected, offset)[0] != (want + addend) & 0xFFFFFFFF
        return errors

    def compile_linked(self, c_text, work):
        """Bytes of the function linked at its ROM address."""
        work = Path(work)
        obj = self.assemble(c_text, work)
        callees = {'func_' + h.upper(): int(h, 16) for h in set(CALLEE_NAME.findall(c_text))}
        callees.pop(self.name, None)
        sections = [(self.address, '.text : { *(.text) }')]
        objects = [obj]
        if callees:
            lines = ['.syntax unified', '.thumb']
            for i, (name, address) in enumerate(sorted(callees.items())):
                lines += [f'.section .callee_{i},"ax",%progbits', f'.global {name}',
                          '.thumb_func', f'{name}:', '    nop']
                sections.append((address & ~1, f'.callee_{i} : {{ *(.callee_{i}) }}'))
            (work / 'callees.s').write_text('\n'.join(lines) + '\n')
            run(self.project.assembler, '-mcpu=arm7tdmi', '-o', work / 'callees.o', work / 'callees.s')
            objects.append(work / 'callees.o')
        script = ''.join(f'{n} = 0x{int(a, 0):08X};\n' for n, a in self.symbols.items())
        script += 'SECTIONS {\n' + '\n'.join(f'  . = 0x{a:08X}; {s}' for a, s in sorted(sections)) + '\n}\n'
        (work / 'link.ld').write_text(script)
        run(self.project.linker, '-T', work / 'link.ld', '-o', work / 'c.elf', *objects)
        data, _ = text_of((work / 'c.elf').read_bytes(), self.name)
        return self.trim(data)


# ---------------------------------------------------------------- scoring

MD = capstone.Cs(capstone.CS_ARCH_ARM, capstone.CS_MODE_THUMB)


LITERAL_LOAD = re.compile(r'\[pc, #(0x[0-9a-f]+|\d+)\]')


def full_size(project, address, code_size):
    """Bytes a function spans in the ROM: its code (as a lift report gives
    it) and the literal-pool words its own pc-relative loads read, which
    the compiler places after the code.  Comparing only the code makes even
    the exact source score as a miss.  Pools inside the code (after an
    unconditional branch) are skipped, not decoded: their words can look
    like loads."""
    code_end = address + code_size
    literals = set()
    pc = address
    while pc < code_end:
        if pc in literals:
            pc += 4 if pc + 2 in literals else 2
            continue
        offset = pc - project.base
        insn = next(MD.disasm(project.rom[offset:offset + 4], pc, 1), None)
        if insn is None:
            pc += 2
            continue
        found = LITERAL_LOAD.search(insn.op_str) if insn.mnemonic.startswith('ldr') else None
        if found:
            literal = ((pc + 4) & ~3) + int(found.group(1), 0)
            literals.update((literal, literal + 2))
        pc += insn.size
    end = code_end
    for literal in sorted(a for a in literals if a >= code_end and a % 4 == 0):
        if literal <= ((end + 3) & ~3):          # contiguous with the code or the pool so far
            end = max(end, literal + 4)
    return end - address
MD.skipdata = True
W_EQUAL_TEXT = 1     # same instruction shape, different registers or immediates
W_REPLACE = 5        # a different instruction in the same place
W_INDEL = 10         # an instruction one side has and the other lacks


def listing(data, address):
    rows = []
    for insn in MD.disasm(bytes(data), address):
        operands = re.sub(r'\b(r\d+|sb|sl|fp|ip|sp|lr|pc)\b', 'R', insn.op_str)
        operands = re.sub(r'#-?(0x)?[0-9a-f]+', '#', operands)
        rows.append((insn.address, insn.mnemonic + ' ' + operands, insn.mnemonic + ' ' + insn.op_str))
    return rows


def masked(data, masks):
    data = bytearray(data)
    for offset in masks:
        if offset < len(data):
            data[offset] = 0
    return bytes(data)


def score(actual, masks, expected, address, function=None):
    """0 when the bytes agree outside the linker's fields, else a distance
    that counts differing, missing and extra instructions.  With `function`,
    each relocation that would link to another callee or symbol than the
    ROM's counts as a different instruction."""
    wrong = function.reloc_errors(masks) if function is not None else 0
    a, b = masked(actual, masks), masked(expected, masks)
    if a == b:
        return W_REPLACE * wrong
    left, right = listing(b, address), listing(a, address)
    matcher = difflib.SequenceMatcher(None, [r[1] for r in left], [r[1] for r in right], autojunk=False)
    total = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            total += W_EQUAL_TEXT * sum(left[i][2] != right[j][2]
                                        for i, j in zip(range(i1, i2), range(j1, j2)))
        elif tag == 'replace':
            total += W_REPLACE * min(i2 - i1, j2 - j1) + W_INDEL * abs((i2 - i1) - (j2 - j1))
        else:
            total += W_INDEL * max(i2 - i1, j2 - j1)
    return max(total + W_REPLACE * wrong, 1)


def side_by_side(actual, expected, address):
    left, right = listing(expected, address), listing(actual, address)
    matcher = difflib.SequenceMatcher(None, [r[1] for r in left], [r[1] for r in right], autojunk=False)
    lines = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        for k in range(max(i2 - i1, j2 - j1)):
            l = left[i1 + k] if i1 + k < i2 else None
            r = right[j1 + k] if j1 + k < j2 else None
            mark = ' ' if l and r and l[2] == r[2] else '*'
            lines.append('%s %-34s | %s' % (mark, ('%08X %s' % (l[0], l[2])) if l else '',
                                           r[2] if r else ''))
    return '\n'.join(lines)
