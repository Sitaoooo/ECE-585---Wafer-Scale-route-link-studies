#!/usr/bin/env python3
"""Compare the outputs of two npusim run folders (token records, stdout, stderr, core logs, events.json)."""
import argparse
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

ANSI = re.compile(rb"\x1b\[[0-?]*[ -/]*[@-~]")
DROP = (b"Total Real-time Cost", b"Deleted log file")
SHOW = 300


def work_dir(run):
    return run / "work" if (run / "work").is_dir() else run


def find_stream(run, stem):
    names = [f"{stem}.txt", f"{stem}.txt.gz"] + (["out.txt", "out.txt.gz"] if stem == "stdout" else [])
    for n in names:
        if (run / n).is_file():
            return run / n
    return None


def open_any(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def filtered(path):
    with open_any(path) as f:
        for n, raw in enumerate(f, 1):
            line = ANSI.sub(b"", raw.rstrip(b"\n"))
            if any(d in line for d in DROP):
                continue
            yield n, line


def show(line):
    if line is None:
        return "<end of file>"
    n, text = line
    s = text.decode("utf-8", errors="backslashreplace")
    return f"line {n}: {s[:SHOW]}" + (" [...]" if len(s) > SHOW else "")


def compare_filtered(pa, pb):
    kept = 0
    for a, b in itertools.zip_longest(filtered(pa), filtered(pb)):
        if a is None or b is None or a[1] != b[1]:
            return {"same": False, "compared_lines": kept, "a": show(a), "b": show(b)}
        kept += 1
    return {"same": True, "compared_lines": kept}


def compare_bytes(pa, pb):
    da, db = pa.read_bytes(), pb.read_bytes()
    if da == db:
        return {"same": True, "bytes": len(da)}
    la, lb = da.split(b"\n"), db.split(b"\n")
    for i, (x, y) in enumerate(itertools.zip_longest(la, lb), 1):
        if x != y:
            return {"same": False, "bytes_a": len(da), "bytes_b": len(db),
                    "a": show((i, x)) if x is not None else "<end of file>",
                    "b": show((i, y)) if y is not None else "<end of file>"}
    return {"same": False, "bytes_a": len(da), "bytes_b": len(db), "a": "(differs)", "b": "(differs)"}


def check_file(label, pa, pb, mode, required):
    if pa is None and pb is None:
        if required:
            return {"check": label, "same": False, "note": "missing in both folders (required)"}
        return {"check": label, "same": True, "note": "absent in both"}
    if pa is None or pb is None:
        return {"check": label, "same": False, "note": f"only in {'B' if pa is None else 'A'}"}
    r = compare_bytes(pa, pb) if mode == "bytes" else compare_filtered(pa, pb)
    r["check"] = label
    return r


def load_run_json(run):
    p = run / "run.json"
    try:
        return json.loads(p.read_text()) if p.is_file() else None
    except ValueError:
        return None


def compare(run_a, run_b, allow_missing_tokens=False):
    results = []
    wa, wb = work_dir(run_a), work_dir(run_b)

    def opt(p):
        return p if p.is_file() else None
    results.append(check_file("token_records.txt", opt(wa / "token_records.txt"), opt(wb / "token_records.txt"),
                              "bytes", required=not allow_missing_tokens))
    results.append(check_file("stdout", find_stream(run_a, "stdout"), find_stream(run_b, "stdout"),
                              "lines", required=True))
    results.append(check_file("stderr", find_stream(run_a, "stderr"), find_stream(run_b, "stderr"),
                              "lines", required=False))
    names_a = sorted(p.name for p in wa.glob("core_*.log"))
    names_b = sorted(p.name for p in wb.glob("core_*.log"))
    if names_a != names_b:
        only_a, only_b = sorted(set(names_a) - set(names_b)), sorted(set(names_b) - set(names_a))
        results.append({"check": "core_*.log", "same": False,
                        "note": f"different files: only in A {only_a[:5]}, only in B {only_b[:5]}"})
    elif not names_a:
        results.append({"check": "core_*.log", "same": True, "note": "absent in both"})
    else:
        diffs = []
        for n in names_a:
            r = check_file(n, wa / n, wb / n, "lines", required=True)
            if not r["same"]:
                diffs.append(r)
        results.append({"check": "core_*.log", "same": not diffs, "files": len(names_a),
                        "first_difference": diffs[0] if diffs else None, "files_differing": len(diffs)})
    results.append(check_file("events.json", opt(wa / "events.json"), opt(wb / "events.json"), "lines",
                              required=False))
    ja, jb = load_run_json(run_a), load_run_json(run_b)
    if ja is not None and jb is not None:
        ea, eb = ja.get("exit_status"), jb.get("exit_status")
        results.append({"check": "exit status", "same": ea == eb, "a": str(ea), "b": str(eb)})
    else:
        results.append({"check": "exit status", "same": True, "note": "no run.json in one or both folders"})
    return results, ja, jb


def describe(r):
    if r.get("note"):
        return r["note"]
    if r["check"] == "token_records.txt":
        return f"{r['bytes']} bytes" if r["same"] else f"{r['bytes_a']} vs {r['bytes_b']} bytes"
    if r["check"] == "core_*.log":
        return f"{r['files']} files" + ("" if r["same"] else f", {r['files_differing']} differ")
    if r["check"] == "exit status":
        return r["a"] if r["same"] else f"{r['a']} vs {r['b']}"
    if r["same"]:
        return f"{r['compared_lines']} lines compared after the filters"
    return f"differs after {r['compared_lines']} identical filtered lines"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_a", type=Path)
    ap.add_argument("run_b", type=Path)
    ap.add_argument("--allow-missing-tokens", action="store_true",
                    help="accept token_records.txt missing in both folders (runs that did not finish)")
    ap.add_argument("--quiet", action="store_true", help="print only the verdict and the first difference")
    ap.add_argument("--json", type=Path, help="also write the results to this file")
    args = ap.parse_args()
    for run in (args.run_a, args.run_b):
        if not run.is_dir():
            print(f"not a folder: {run}", file=sys.stderr)
            return 2
    results, ja, jb = compare(args.run_a.resolve(), args.run_b.resolve(), args.allow_missing_tokens)
    identical = all(r["same"] for r in results)

    out = []
    if not args.quiet:
        out.append(f"A: {args.run_a.resolve()}")
        out.append(f"B: {args.run_b.resolve()}")
        for tag, j in (("A", ja), ("B", jb)):
            if j:
                out.append(f"   {tag} binary sha256 {j['binary']['sha256'][:16]}..., "
                           f"workload {Path(j['configs']['workload']['path']).name}")
        for r in results:
            out.append(f"{r['check']:18s} {'same' if r['same'] else 'DIFFERENT'}  ({describe(r)})")
    first = True
    for r in results:
        if r["same"]:
            continue
        d = r.get("first_difference") or r
        if "a" in d and r["check"] != "exit status":
            if args.quiet and not first:
                continue
            out.append(f"first difference in {d['check']}:")
            out.append(f"  A {d['a']}")
            out.append(f"  B {d['b']}")
            first = False
    n_diff = sum(not r["same"] for r in results)
    out.append("RESULT: IDENTICAL" if identical else f"RESULT: DIFFERENT ({n_diff} of {len(results)} checks)")
    print("\n".join(out))
    if args.json:
        args.json.write_text(json.dumps({"a": str(args.run_a.resolve()), "b": str(args.run_b.resolve()),
                                         "identical": identical, "checks": results}, indent=1) + "\n")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
