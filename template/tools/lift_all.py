#!/usr/bin/env python3
"""Lift every function candidate of a kickoff project to C and verify it.

Thumb candidates run in parallel workers through batch_equiv.py, with the
Thumb-state fallback for code the ABI lifter cannot express. ARM regions
listed in config/compiler.json "arm_state_entries" are lifted as whole CPU
states and compared instruction by instruction. The report demotes any
function whose coverage relied on replaced callees that are not verified
themselves, and saves the passing cases for a later run (--seed-cases).
"""

import argparse
from collections import Counter, namedtuple
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import batch_equiv as batch
from lift_abi import infer_stack_arguments
from lift_inputs import exercise_inputs, extend_inputs


HERE = Path(__file__).resolve().parent
_version = HERE.parent / "VERSION"
SOURCE_REVISION = _version.read_text().strip() if _version.is_file() else "unknown"

# Set by lift() from the project's config/compiler.json.
ROOT = BASE = CODE_SCAN_END = None
IDENTITY = {}

ArmRegion = namedtuple("ArmRegion", "name start end size resumes irq")


# libgcc routines that return a 64-bit value in r0:r1, with their argument
# registers. A 64-bit operand occupies a register pair.
WIDE_LIBRARY_RESULTS = {
    "_ashldi3.o": ("r0", "r1", "r2"),
    "_ashrdi3.o": ("r0", "r1", "r2"),
    "_lshrdi3.o": ("r0", "r1", "r2"),
    "_muldi3.o": ("r0", "r1", "r2", "r3"),
    "_negdi2.o": ("r0", "r1"),
}


def executable(command):
    path = shutil.which(str(command))
    if path is None:
        raise ValueError(f"Missing executable {command}")
    return str(Path(path).resolve())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def prepare_batch(workspace, candidates, settings, units, libraries, args):
    config = workspace / "config"
    config.mkdir(parents=True)
    write_json(config / "compiler.json", settings)
    write_json(config / "functions.json", {"functions": units})
    write_json(config / "library.json", {"matches": libraries})
    cases = ROOT / "config" / "equiv_cases.json"
    if cases.is_file():
        shutil.copyfile(cases, config / "equiv_cases.json")
    options = [
        str(workspace), "--output-dir", "results",
        "--samples", str(args.samples), "--steps", str(args.steps),
        "--limit", str(len(candidates)),
    ]
    if args.only:
        options.extend(["--only", ",".join(hex(addr) for addr in candidates)])
    if args.cases_json:
        options.extend(["--cases-json", str(args.cases_json.resolve())])
    if args.seed_cases:
        options.extend(["--seed-cases", str(args.seed_cases.resolve())])
    job = workspace / "job.json"
    write_json(job, {"candidates": candidates, "options": options,
                     "structured_cases": args.structured_cases})
    return job


def run_batch(job):
    from verify_thumb_state import ThumbStateFallback

    data = json.loads(job.read_text())

    # The limit keeps entries appended from the ABI config off this shard
    # while their ABI metadata remains available to every caller.
    candidates = {int(addr): signals for addr, signals in data["candidates"].items()}
    sample_inputs = batch.inputs
    if data["structured_cases"]:
        sample_inputs = extend_inputs(sample_inputs, data["structured_cases"])
    batch.main(data["options"], discovered=candidates,
               emulator=exercise_inputs(batch.Emulator), sample_inputs=sample_inputs,
               thumb_state_fallback=ThumbStateFallback(), accept_byte_match=True)


def run_workers(jobs, retry):
    """Run the batch jobs and return their result folders. When a worker
    dies, its finished entries are kept, the entry it was on is recorded as
    a crash, and the rest of its batch runs in a new job from retry."""
    workers, folders = [], []
    try:
        for job in jobs:
            workers.append(subprocess.Popen([sys.executable, "-u", __file__, "--run-batch", job]))
        for job, worker in zip(jobs, workers):
            folders.append(job.parent / "results")
            if worker.wait() == 0:
                continue
            status = worker.returncode
            candidates = json.loads(job.read_text())["candidates"]
            log = job.parent / "results" / "progress.jsonl"
            done, started = [], None
            for line in log.read_text().splitlines() if log.exists() else ():
                entry = json.loads(line)
                if "start" in entry:
                    started = entry["start"]
                else:
                    done.append(entry["done"])
                    started = None
            if started is None:
                raise ValueError(f"Thumb batch {job.parent.name} exited with status {status}")
            print(f"warning: Thumb batch {job.parent.name} exited with status {status}"
                  f" at {started}; resuming after it", flush=True)
            finished = {row["address"] for row in done} | {started}
            for row in done:
                row["discovery"] = candidates[str(int(row["address"], 0))]
            done.append({"name": "func_%s" % started[2:], "address": started, "mode": "thumb",
                         "status": "crash", "reason": f"verifier process exited with status {status}",
                         "discovery": candidates[str(int(started, 0))]})
            write_json(job.parent / "results" / "report.json", {"functions": done})
            rest = {int(addr): signals for addr, signals in candidates.items()
                    if "0x%08X" % int(addr) not in finished}
            if rest:
                folders.extend(run_workers([retry(job.parent.name, rest)], retry))
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()
    return folders


def resume_batches(work):
    """Result folders of a stopped run's batches, and the candidates they
    did not finish. A batch without a report keeps the entries its progress
    log records as done; the entry it was on when stopped runs again."""
    finished, rest = [], {}
    for job in sorted(work.glob("*/job.json")):
        results = job.parent / "results"
        if (results / "report.json").exists():
            finished.append(results)
            continue
        candidates = json.loads(job.read_text())["candidates"]
        log = results / "progress.jsonl"
        done = []
        for line in log.read_text().splitlines() if log.exists() else ():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                break  # a line cut off when the run stopped
            if "done" in entry:
                record = entry["done"]
                record["discovery"] = candidates[str(int(record["address"], 0))]
                done.append(record)
        results.mkdir(parents=True, exist_ok=True)
        write_json(results / "report.json", {"functions": done})
        finished.append(results)
        addresses = {int(row["address"], 0) for row in done}
        rest.update({int(addr): signals for addr, signals in candidates.items()
                     if int(addr) not in addresses})
    return finished, rest


def discover(rom, units, libraries):
    protected = []
    for unit in sorted(units + libraries, key=lambda row: row["addr"]):
        start = int(unit["addr"], 0)
        end = start + unit["size"]
        if protected and start <= protected[-1][1]:
            protected[-1] = (protected[-1][0], max(end, protected[-1][1]))
        else:
            protected.append((start, end))
    thunks = {}
    for unit in libraries:
        if unit["member"] != "_call_via_rX.o":
            continue
        start = int(unit["addr"], 0)
        for register, _ in enumerate(batch.INDIRECT_STUBS):
            offset = start - BASE + 4 * register
            opcodes = (0x4700 | (register << 3)).to_bytes(2, "little") + b"\xc0\x46"
            if rom[offset:offset + 4] == opcodes:
                thunks[BASE + offset] = register
    prefix = rom[:CODE_SCAN_END - BASE]
    lifter = batch.ControlFlowLifter(prefix, BASE, indirect_thunks=thunks, max_size=16384,
                                     infer_thunk_arity=True)
    # Proofs may read data tables past the scanned code.
    lifter.image = rom
    exclusions = {}
    candidates = batch.find_candidates(lifter, protected, literal_exclusions=exclusions)
    return lifter, candidates, exclusions


def require_mocked_callees(records, libraries=()):
    """Coverage that replaced callees with chosen results holds only if those
    callees are verified too, so demote functions until that is true.
    Matched library members and configured regions count as verified, at
    each of their symbols."""
    status = {row["address"].lower(): row["status"] for row in records}
    for unit in libraries:
        for address in (unit["addr"], *unit.get("symbols", {}).values()):
            status[address.lower()] = "verified"
    changed = True
    while changed:
        changed = False
        for row in records:
            if row["status"] != "verified":
                continue
            unverified = [callee for callee in row.get("mocked_callees", ())
                          if status.get(callee.lower()) != "verified"]
            if unverified and covered_by_verified(row, status):
                continue
            if unverified:
                row.update(status="partial", unverified_mocked_callees=unverified)
                status[row["address"].lower()] = "partial"
                changed = True


def covered_by_verified(row, status):
    """Whether the cases whose replaced callees are all verified still cover
    every outcome that needed a replaced callee."""
    cover = row.get("mocked_cover")
    if not cover:
        return False
    needed, reached = set(), set()
    for edges, callees in cover:
        needed.update(edges)
        if all(status.get(callee.lower()) == "verified" for callee in callees):
            reached.update(edges)
    return needed <= reached


def mark_nested_entries(records):
    """Note each candidate whose entry lies inside another candidate's span."""
    spans = sorted((int(row["address"], 0), int(row["address"], 0) + row.get("size", 0), row)
                   for row in records)
    nested = set()
    reach = None
    for start, end, row in spans:
        if reach is not None and start < reach[0]:
            row["nested_in"] = reach[1]["address"]
            nested.add(row["address"])
        if reach is None or end > reach[0]:
            reach = (end, row)
    return nested


def collect(shards, output, units, entries, inferred_abi, exclusions, args, libraries=()):
    records = []
    for shard in shards:
        for row in json.loads((shard / "report.json").read_text())["functions"]:
            records.append((shard, row))
    # Configured regions stay as matched C or hand-written assembly, the same
    # code on both sides, so they count as verified callees too.
    require_mocked_callees([row for _, row in records], [*libraries, *units])
    for shard, row in records:
        if "source" in row:
            folder = "verified" if row["status"] == "verified" else "drafts"
            source = Path(folder) / row["source"]
            (shard / row["source"]).rename(output / source)
            row["source"] = source.as_posix()
    records = [row for _, row in records]
    # The passing cases each function kept go to their own file, for a
    # later run to replay first with --seed-cases.
    # When the Thumb-state lift replaced the ABI lift, the cases of both are
    # kept: the next run checks the ABI lift first again, and replays them
    # in the state verifier too.
    seeds = {}
    for row in records:
        for part in (row, row.get("abi_lift") or {}, row.get("state_lift") or {}):
            for case in part.pop("seed_cases", ()) if isinstance(part, dict) else ():
                kept = seeds.setdefault(row["address"], [])
                if case not in kept:
                    kept.append(case)
    if args.seed_cases and args.seed_cases.is_file():
        # A partial run keeps the earlier cases of the functions it skipped.
        for address, cases in json.loads(args.seed_cases.read_text()).items():
            seeds.setdefault(address, cases)
    (output / "seed_cases.json").write_text(json.dumps(dict(sorted(seeds.items()))) + "\n")

    records.sort(key=lambda row: row["address"])
    if [int(row["address"], 0) for row in records] != entries:
        raise ValueError("Batch reports do not cover the selected entries exactly once.")
    callers = {target.lower() for unit in units for target in unit["callees"].values()}
    for row in records:
        if row["status"] == "verified":
            callers.update(target.lower() for target in row["callees"].values())
    for row in records:
        evidence = row["discovery"]
        address = int(row["address"], 0)
        if address in inferred_abi:
            row["inferred_stack_arguments"] = inferred_abi[address]
        if row["address"].lower() in callers and "recognized-caller" not in evidence:
            evidence.append("recognized-caller")
    by_mode = {}
    for mode in ("arm", "thumb"):
        by_mode[mode] = dict(sorted(Counter(row["status"] for row in records if row["mode"] == mode).items()))
    counts = dict(sorted(Counter(row["status"] for row in records).items()))
    nested = mark_nested_entries(records)
    write_json(output / "report.json", {
        "rom_sha256": IDENTITY["sha256"],
        "kickoff_revision": SOURCE_REVISION,
        "code_scan_end": f"0x{CODE_SCAN_END:08X}",
        "samples": args.samples,
        "structured_cases": args.structured_cases,
        "steps": args.steps,
        "scope": "selected entries" if args.only else "heuristic candidate scan",
        "excluded_literal_candidates": [
            {"address": f"0x{address:08X}", "referenced_by": f"0x{owner:08X}",
             "load_instruction": f"0x{load:08X}"}
            for address, (owner, load) in sorted(exclusions.items())
        ],
        "counts": counts,
        # Library members match libgcc.a or libc.a, so they are not lifted.
        "library_members": [
            {"member": unit["member"], "addr": unit["addr"], "size": unit["size"],
             "relocations_resolved": bool(unit.get("relocated"))}
            for unit in sorted(libraries, key=lambda unit: unit["addr"])],
        # Candidates that start inside another candidate's code are alternate
        # entries or data that decodes as code. These counts leave them out.
        "counts_outermost": dict(sorted(Counter(
            row["status"] for row in records if row["address"] not in nested).items())),
        "counts_by_mode": by_mode,
        "verified_by_byte_match": sum(row.get("verification") == "byte-match" for row in records),
        "verified_with_recognized_caller": sum(
            row["status"] == "verified" and "recognized-caller" in row["discovery"] for row in records
        ),
        "functions": records,
    })
    return counts


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def lift(args):
    global ROOT, BASE, CODE_SCAN_END
    ROOT = args.project.resolve()
    destination = (args.output or ROOT / "build" / "lift_all").resolve()
    if destination.exists():
        raise ValueError(f"Output already exists: {destination}. Choose another --output.")
    if batch.uc is None:
        raise ValueError("The lifter needs Capstone and Unicorn 2.1.")
    compiler_config = json.loads((ROOT / "config" / "compiler.json").read_text())
    rom_path = project_path(compiler_config.get("rom", "baserom.gba"))
    rom = rom_path.read_bytes()
    BASE = int(compiler_config.get("base", "0x08000000"), 0)
    CODE_SCAN_END = int(compiler_config.get("lift_scan_end", hex(BASE + len(rom))), 0)
    IDENTITY["sha256"] = hashlib.sha256(rom).hexdigest()
    stack_widths = compiler_config.get("thumb_stack_call_widths", {})
    settings = dict(compiler_config)
    settings.update({
        "rom": str(rom_path), "base": f"0x{BASE:08X}",
        **{tool: executable(project_path(compiler_config[tool]))
           for tool in ("compiler", "as", "ld", "objcopy")},
    })
    # Matched C functions are the same code on both sides, so they count as
    # verified callees.
    functions = json.loads((ROOT / "config" / "functions.json").read_text()).get("functions", [])
    units = [{"name": unit["name"], "addr": unit["addr"], "size": unit["size"],
              "callees": unit.get("callees", {})} for unit in functions]
    library_path = ROOT / "config" / "library.json"
    libraries = []
    if library_path.is_file():
        libraries = [unit for unit in json.loads(library_path.read_text()).get("matches", [])
                     if unit.get("verified", True)]
    wide = dict(compiler_config.get("thumb_wide_callees", {}))
    for unit in libraries:
        if unit["member"] in WIDE_LIBRARY_RESULTS:
            wide.setdefault(unit["addr"], list(WIDE_LIBRARY_RESULTS[unit["member"]]))
    if wide:
        settings["thumb_wide_callees"] = wide
    regions = []
    for entry in compiler_config.get("arm_state_entries", []):
        start, end = int(entry["start"], 0), int(entry["end"], 0)
        regions.append(ArmRegion(entry.get("name", f"arm_{start:08X}"), start, end, end - start,
                                 tuple(int(pc, 0) for pc in entry.get("resumes", ())),
                                 bool(entry.get("irq", False))))

    arm_regions = {region.start: region for region in regions}
    arm = arm_regions
    candidates = {}
    inferred_abi = {}
    exclusions = {}
    if args.only:
        addresses = {int(value, 0) for value in args.only.split(",")}
        if any(not BASE <= address < CODE_SCAN_END or address % 2 for address in addresses):
            raise ValueError("Requested address is outside the scan range or unaligned.")
        arm = {entry: region for entry, region in arm_regions.items() if entry in addresses}
        candidates = dict.fromkeys(addresses - arm.keys(), ["requested"])
    if not args.only or candidates:
        discovery_lifter, discovered, literal_exclusions = discover(rom, units, libraries)
        inferred_abi = infer_stack_arguments(discovery_lifter, discovered,
                                             {int(address, 0) for address in stack_widths},
                                             batch.Unsupported)
        for address, evidence in inferred_abi.items():
            stack_widths[f"0x{address:08X}"] = evidence["widths"]
        if not args.only:
            candidates = discovered
            for address in stack_widths:
                candidates.setdefault(int(address, 0), [])
            exclusions = {address: evidence for address, evidence in literal_exclusions.items()
                          if address not in candidates}
        settings.update(thumb_stack_args={address: len(widths) for address, widths in stack_widths.items()},
                        thumb_stack_call_widths=stack_widths)
    entries = sorted(arm.keys() | candidates.keys())
    thumb = sorted(candidates)
    jobs = min(args.jobs, len(thumb))
    if not entries:
        raise ValueError("No candidate entries")
    print(f"Lifting {len(arm):,} ARM entries and {len(thumb):,} Thumb candidates"
          f" ({jobs} Thumb workers)", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # The work folder outlives a stopped run, so --resume can reuse its
    # finished entries. It is removed once the report is written.
    if args.resume:
        work = args.resume.resolve()
        if not (work / "output").is_dir():
            raise ValueError(f"{work} is not a lift work folder")
    else:
        work = Path(tempfile.mkdtemp(prefix=".lift-", dir=destination.parent))
    output = work / "output"
    (output / "verified").mkdir(parents=True, exist_ok=True)
    (output / "drafts").mkdir(exist_ok=True)
    shards = []
    if arm:
        arm_results = work / "arm"
        if not (arm_results / "report.json").exists():
            from verify_arm_state import verify_arm_entries

            shutil.rmtree(arm_results, ignore_errors=True)
            verify_arm_entries(arm_results, rom, BASE, arm, arm_regions, args.steps,
                               os.environ.get("CC", "cc"))
        shards.append(arm_results)
    retries = Counter()

    def retry(name, rest):
        retries[name] += 1
        return prepare_batch(work / f"{name}-r{retries[name]}", rest,
                             settings, units, libraries, args)

    if args.resume:
        finished, rest = resume_batches(work)
        shards.extend(finished)
        remaining = sorted(addr for addr in rest if addr in candidates)
        if set(remaining) != set(rest):
            raise ValueError("The work folder was made for other candidates.")
        print(f"Resuming: {len(remaining):,} Thumb candidates left", flush=True)
        jobs = min(args.jobs, len(remaining))
        prefix = f"resume{len(list(work.glob('resume*-00')))}"
        queue = [prepare_batch(work / f"{prefix}-{i:02d}",
                               {addr: candidates[addr] for addr in remaining[i::jobs]},
                               settings, units, libraries, args)
                 for i in range(jobs)]
    else:
        queue = [prepare_batch(work / f"batch-{i:02d}",
                               {addr: candidates[addr] for addr in thumb[i::jobs]},
                               settings, units, libraries, args)
                 for i in range(jobs)]
    shards.extend(run_workers(queue, retry))
    counts = collect(shards, output, units, entries, inferred_abi, exclusions, args,
                     libraries)
    if destination.exists():
        shutil.rmtree(destination)
    output.rename(destination)
    shutil.rmtree(work)
    print(", ".join(f"{count:,} {status}" for status, count in counts.items()))
    print(destination / "report.json")
    if args.require_complete and counts.get("verified", 0) != len(entries):
        raise ValueError("Some candidates did not pass behavioral verification or match bytes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=Path("."),
                        help="kickoff project folder (default: the current folder)")
    parser.add_argument("--output", type=Path, help="report folder (default: build/lift_all)")
    parser.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--samples", type=int, default=192)
    parser.add_argument("--structured-cases", type=int, default=224,
                        help="maximum extra cases mixing RAM pointers, small scalars, and routine constants")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--only", help="comma-separated ROM addresses")
    parser.add_argument("--cases-json", type=Path, help="extra verifier fixtures by ROM address")
    parser.add_argument("--seed-cases", type=Path,
                        help="seed_cases.json of an earlier run, whose passing cases are replayed first")
    parser.add_argument("--resume", type=Path,
                        help="work folder (build/.lift-*) of a stopped run whose finished entries to keep")
    parser.add_argument("--require-complete", action="store_true",
                        help="require passing behavior checks or matching bytes for every candidate")
    args = parser.parse_args()
    if min(args.jobs, args.samples, args.steps) < 1:
        parser.error("jobs, samples, and steps must be positive")
    if args.structured_cases < 0:
        parser.error("structured cases must be nonnegative")
    try:
        lift(args)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--run-batch":
        run_batch(Path(sys.argv[2]))
    else:
        main()
