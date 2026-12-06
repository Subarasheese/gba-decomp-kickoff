#!/usr/bin/env python3
"""Report split, library and verified-C progress for a project.

Usage: progress.py PROJECT

Runs the byte check for every unit in config/functions.json, then reports unit
coverage and library matches from config/units.json when present.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match_function as mf


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    root = os.path.abspath(sys.argv[1])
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
    print("compiler: %s" % cfg.get("compiler_id", os.path.basename(cfg["compiler"])))
    if total_functions > len(funcs):
        print("verified C: %d/%d functions (%.2f%%), %d bytes" %
              (len(verified), total_functions, 100.0 * len(verified) / total_functions, vb))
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
    sys.exit(0)


if __name__ == '__main__':
    main()
