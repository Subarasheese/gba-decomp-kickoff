#!/usr/bin/env python3
"""Verify cross-TU C signature consistency across lifted/generated func_*.c files.

Catches silent ABI bugs (such as a 5-arg stack-argument callee being declared
and called with only 4 arguments in a separate translation unit) before they
turn into runtime corruption.
"""
import argparse
import glob
import json
import os
import re
import sys

DEF_RE = re.compile(
    r"^(?:unsigned int|void|int|unsigned long long)\s+(func_[0-9A-Fa-f]+)\(([^)]*)\)\s*\{",
    re.M,
)
EXT_RE = re.compile(
    r"^extern\s+(?:unsigned int|void|int|unsigned long long)\s+(func_[0-9A-Fa-f]+)\(([^)]*)\);",
    re.M,
)


def count_params(param_str: str) -> int:
    items = [a.strip() for a in param_str.split(",") if a.strip() and a.strip() != "void"]
    return len(items)


def check_dir(gen_dir: str, compiler_json: str = None, strict_reg_arity: bool = False) -> int:
    defs = {}
    paths = sorted(glob.glob(os.path.join(gen_dir, "func_*.c")))
    for p in paths:
        text = open(p).read()
        m = DEF_RE.search(text)
        if m:
            defs[m.group(1)] = count_params(m.group(2))

    errors = []
    warnings = []
    for p in paths:
        text = open(p).read()
        fname = os.path.basename(p)
        for m in EXT_RE.finditer(text):
            callee = m.group(1)
            decl_n = count_params(m.group(2))
            if callee not in defs:
                continue
            def_n = defs[callee]
            if decl_n == def_n:
                continue
            if def_n > 4 or decl_n > 4:
                errors.append(
                    f"STACK-ARG MISMATCH in {fname}: extern {callee} has {decl_n} args, "
                    f"definition has {def_n} args (add {callee} to thumb_stack_args / thumb_stack_call_widths)"
                )
            elif strict_reg_arity:
                warnings.append(
                    f"REG-ARG MISMATCH in {fname}: extern {callee} has {decl_n} args, "
                    f"definition has {def_n} args"
                )

    if compiler_json and os.path.exists(compiler_json):
        cfg = json.load(open(compiler_json))
        thumb_sa = {int(k, 0): v for k, v in cfg.get("thumb_stack_args", {}).items()}
        thumb_cw = {int(k, 0): v for k, v in cfg.get("thumb_stack_call_widths", {}).items()}
        for sec in ("relocated_arm_entries", "rom_arm_entries"):
            for addr_s, info in cfg.get(sec, {}).items():
                sa = info.get("stack_args", 0)
                veneer = info.get("entry_veneer")
                if sa > 0 and veneer:
                    va = int(veneer, 0)
                    if thumb_sa.get(va, 0) < sa:
                        errors.append(
                            f"CONFIG MISMATCH: {sec}[{addr_s}] has stack_args={sa} and entry_veneer={veneer}, "
                            f"but {veneer} is missing from thumb_stack_args"
                        )
                    if len(thumb_cw.get(va, [])) < sa:
                        errors.append(
                            f"CONFIG MISMATCH: {sec}[{addr_s}] has stack_args={sa} and entry_veneer={veneer}, "
                            f"but {veneer} is missing from thumb_stack_call_widths"
                        )

    for w in warnings:
        print("WARN:", w)
    for e in errors:
        print("ERROR:", e, file=sys.stderr)

    print(f"Checked {len(defs)} definitions in {gen_dir}: {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gen_dir", help="Directory containing lifted/generated func_*.c files")
    ap.add_argument("--config", help="Optional path to config/compiler.json")
    ap.add_argument("--strict-reg-arity", action="store_true",
                    help="Also warn on <=4-arg register arity differences")
    args = ap.parse_args()
    sys.exit(check_dir(args.gen_dir, args.config, args.strict_reg_arity))


if __name__ == "__main__":
    main()
