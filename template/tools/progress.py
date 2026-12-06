#!/usr/bin/env python3
"""Report split, library, and verified-C progress for a project, and optionally
generate Shields.io badge markdown + an SVG progress bar.

Usage:
  progress.py PROJECT [--svg OUT.svg] [--equiv-pct PCT] [--named N]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_function as mf


def render_progress_svg(equiv_pct: float, match_pct: float,
                        matched_funcs: int, total_funcs: int,
                        matched_bytes: int) -> str:
    bar_w = 420
    eq_w = max(0.0, min(100.0, equiv_pct)) / 100.0 * bar_w
    mt_w = max(0.0, min(100.0, match_pct)) / 100.0 * bar_w
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="560" height="96" viewBox="0 0 560 96" role="img" aria-label="Decompilation progress">
  <rect width="560" height="96" rx="8" fill="#0d1117" stroke="#30363d"/>
  <g font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="12" fill="#e6edf3">
    <text x="16" y="25" font-weight="600">C-Equivalent</text>
    <text x="544" y="25" text-anchor="end" fill="#3fb950" font-weight="600">{equiv_pct:.1f}%</text>
    <rect x="16" y="32" width="{bar_w + 108}" height="10" rx="5" fill="#21262d"/>
    <rect x="16" y="32" width="{eq_w / bar_w * (bar_w + 108):.1f}" height="10" rx="5" fill="#2ea043"/>

    <text x="16" y="64" font-weight="600">Byte-Matched</text>
    <text x="544" y="64" text-anchor="end" fill="#58a6ff" font-weight="600">{match_pct:.2f}% ({matched_funcs}/{total_funcs} funcs, {matched_bytes:,} B)</text>
    <rect x="16" y="71" width="{bar_w + 108}" height="10" rx="5" fill="#21262d"/>
    <rect x="16" y="71" width="{mt_w / bar_w * (bar_w + 108):.1f}" height="10" rx="5" fill="#1f6feb"/>
  </g>
</svg>
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("project", help="Project root directory")
    ap.add_argument("--svg", help="Write SVG progress bar to this path")
    ap.add_argument("--equiv-pct", type=float, default=None,
                    help="C-equivalent executable coverage percentage (0..100)")
    ap.add_argument("--named", type=int, default=None,
                    help="Named symbols count (auto-read from config/symbols.json if omitted)")
    args = ap.parse_args()

    root = os.path.abspath(args.project)
    cfg, funcs = mf.load(root)
    verified = []
    for u in funcs:
        ok, _ = mf.build_unit(root, cfg, u)
        if ok:
            verified.append(u)
    total_bytes = sum(int(u["size"]) for u in funcs)
    vb = sum(int(u["size"]) for u in verified)
    total_functions = len(funcs)
    census_path = os.path.join(root, "config", "census.json")
    if os.path.exists(census_path):
        total_functions = json.load(open(census_path)).get("total", total_functions)

    match_pct = (100.0 * len(verified) / total_functions) if total_functions else 0.0
    equiv_pct = args.equiv_pct if args.equiv_pct is not None else match_pct

    print("compiler: %s" % cfg.get("compiler_id", os.path.basename(cfg["compiler"])))
    if total_functions > len(funcs):
        print("verified C: %d/%d functions (%.2f%%), %d bytes" %
              (len(verified), total_functions, match_pct, vb))
    else:
        print("verified C: %d/%d functions, %d/%d bytes" %
              (len(verified), len(funcs), vb, total_bytes))

    up = os.path.join(root, "config", "units.json")
    if os.path.exists(up):
        u = json.load(open(up))
        units = u["units"]
        rom = int(u["rom_size"])
        v = sum(x["size"] for x in units if x["verified"])
        libs = [x for x in units if x["type"] == "lib"]
        lb = sum(x["size"] for x in libs)
        blobs = [x for x in units if x["type"] == "blob"]
        print("units: %d covering %d/%d bytes (%.2f%% verified)" %
              (len(units), sum(x["size"] for x in units), rom, 100.0 * v / rom))
        print("candidate code units: %d (unverified; not a function count)" % len(blobs))
        print("libraries: %d members, %d bytes" % (len(libs), lb))
        for x in libs:
            print("  LIB   %-20s %6d B  %s" % (x["name"], x["size"], x.get("member")))
    for u in verified:
        print("  MATCH %-16s %6d B  %s" % (u["name"], int(u["size"]), u["source"]))

    if args.svg:
        svg_path = os.path.abspath(args.svg)
        os.makedirs(os.path.dirname(svg_path), exist_ok=True)
        with open(svg_path, "w") as fh:
            fh.write(render_progress_svg(equiv_pct, match_pct, len(verified), total_functions, vb))
        print("wrote SVG progress bar: %s" % svg_path)

    sys.exit(0)


if __name__ == "__main__":
    main()
