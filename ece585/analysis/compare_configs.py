#!/usr/bin/env python3
"""Compare npusim runs of one workload under different noc settings: tables, figures and a summary.

Needs numpy, pandas and matplotlib."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import numpy as np
import pandas as pd

import metrics as M
import plots
from rundata import COLUMNS, PROJECT, load_run

ORDER = ["base", "dma", "kv", "both"]


def find_suite_runs(suite_dir: Path, workload: str):
    out = []
    for d in sorted(suite_dir.iterdir()):
        if d.is_dir() and d.name.startswith(workload + "_") and (d / "run.json").is_file():
            out.append((d.name[len(workload) + 1:], d))
    return out


def sha256(path: Path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def ms(v):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v / 1e6:,.3f}"


def us(v, nd=2):
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v / 1e3:,.{nd}f}"


def markdown_table(header, rows):
    rule = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(header))) + "|"
    lines = ["| " + " | ".join(header) + " |", rule]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def summary_markdown(runs, summ, checks, title, coll=None):
    s = summ.set_index("config")
    out = [f"# {title}", "", "## Runs", ""]
    out.append(markdown_table(
        ["config", "run", "DMA", "KV", "KV buffer (bytes)", "packet mode", "exit", "requests", "tokens", "end (ms)"],
        [[r.label, r.name, r.dma, r.kv, r.kv_ni_bytes if r.kv else "", r.packet_mode, r.exit_status,
          int(s.loc[r.label, "requests"]), int(s.loc[r.label, "tokens"]), ms(r.end_ns)] for r in runs]))
    msgs = [f"- {lab}: {m}" for lab, ms_ in checks.items() for m in ms_]
    out += ["", "## Checks", ""] + (msgs or ["- none"])
    out += ["", "## Time to first token and time between tokens (ms)", "",
            "TTFT = token 0 - arrival; TBT = token k - token k-1.", ""]
    out.append(markdown_table(
        ["config", "TTFT median", "TTFT mean", "TTFT p95", "TBT median", "TBT mean", "TBT p95", "first gap median",
         "first gap p95"],
        [[c, ms(s.loc[c, "ttft_median_ns"]), ms(s.loc[c, "ttft_mean_ns"]), ms(s.loc[c, "ttft_p95_ns"]),
          ms(s.loc[c, "tbt_median_ns"]), ms(s.loc[c, "tbt_mean_ns"]), ms(s.loc[c, "tbt_p95_ns"]),
          ms(s.loc[c, "first_gap_median_ns"]), ms(s.loc[c, "first_gap_p95_ns"])] for c in s.index]))
    if "base" in s.index and len(s.index) > 1:
        cols = [("ttft", "median"), ("ttft", "mean"), ("ttft", "p95"), ("tbt", "median"), ("tbt", "mean"),
                ("tbt", "p95")]

        def diff(c, m, st):
            b, v = s.loc["base", f"{m}_{st}_ns"], s.loc[c, f"{m}_{st}_ns"]
            return f"{(v - b) / 1e6:+,.3f} ({100 * (v - b) / b:+.2f}%)" if b and not np.isnan(b) else ""
        out += ["", "## Difference from base (ms, and percent of base)", ""]
        out.append(markdown_table(["config"] + [f"{m.upper()} {st}" for m, st in cols],
                                  [[c] + [diff(c, m, st) for m, st in cols] for c in s.index if c != "base"]))
    out += ["", "## Decode admission and KV landing (us)", "",
            "Admission delay = decode admission - max(token 0, last KV part in HBM).", ""]
    out.append(markdown_table(
        ["config", "admission delay median", "mean", "p95", "max", "KV landed after token 0 median", "max"],
        [[c, us(s.loc[c, "admit_delay_median_ns"], 3), us(s.loc[c, "admit_delay_mean_ns"], 3),
          us(s.loc[c, "admit_delay_p95_ns"], 3), us(s.loc[c, "admit_delay_max_ns"], 3),
          us(s.loc[c, "kv_landed_after_token0_median_ns"], 3), us(s.loc[c, "kv_landed_after_token0_max_ns"], 3)]
         for c in s.index]))
    out += ["", "## Transfers (us)", "",
            "Latency = REQUEST sent to last packet received (KV parts: to last byte in HBM).", ""]
    out.append(markdown_table(
        ["config", "prefill activations", "median", "p95", "decode activations", "median", "p95", "KV parts", "median",
         "p95", "ACK wait median", "p95"],
        [[c, int(s.loc[c, "handoff_prefill_n"]), us(s.loc[c, "handoff_prefill_latency_median_ns"]),
          us(s.loc[c, "handoff_prefill_latency_p95_ns"]), int(s.loc[c, "handoff_decode_n"]),
          us(s.loc[c, "handoff_decode_latency_median_ns"]), us(s.loc[c, "handoff_decode_latency_p95_ns"]),
          int(s.loc[c, "kv_n"]), us(s.loc[c, "kv_latency_median_ns"]), us(s.loc[c, "kv_latency_p95_ns"]),
          us(s.loc[c, "ack_wait_median_ns"], 3), us(s.loc[c, "ack_wait_p95_ns"], 3)] for c in s.index]))
    if coll is not None and len(coll):
        out += ["", "## Transfers inside a tensor-parallel group (us)", "",
                "Injected bytes (DATA_COLL): "
                + ", ".join(f"{c} {s.loc[c, 'injected_bytes_collective'] / 1e6:,.3f} MB" for c in s.index
                            if "injected_bytes_collective" in s.columns), ""]
        out.append(markdown_table(
            ["config", "phase", "role", "transfers", "packets (median)", "latency median", "p95", "max", "sum"],
            [[r.config, r.phase, r.role, int(r.n), f"{r.packets_median:g}", us(r.latency_median_ns, 3),
              us(r.latency_p95_ns, 3), us(r.latency_max_ns, 3), us(r.latency_sum_ns, 3)]
             for r in coll.itertuples()]))
    out += ["", "## Network", "",
            "Waiting times (us) are summed over all routers.", ""]
    out.append(markdown_table(
        ["config", "activation MB", "KV MB", "CONFIG MB", "START MB", "max link util", "max delivery util",
         "wait: next full", "core busy", "locked", "output full"],
        [[c] + [f"{s.loc[c, f'injected_bytes_{k}'] / 1e6:,.3f}" for k in ("handoff", "kv", "config", "start")]
         + [f"{100 * s.loc[c, 'max_link_util']:.4f}%", f"{100 * s.loc[c, 'max_eject_util']:.4f}%"]
         + [us(s.loc[c, f"wait_{x}"]) for x in M.CAUSES] for c in s.index]))
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="run folders, each optionally as LABEL=FOLDER")
    ap.add_argument("--out", type=Path, required=True, help="output folder (tables/, figures/, summary.md)")
    ap.add_argument("--suite-dir", type=Path, help="suite output folder; with --workload, take <workload>_<cfg>")
    ap.add_argument("--workload", help="workload name for --suite-dir (W1, W3, W8, W12s, W2late, W100s), or all: "
                                       "every <workload> of the folder, each into OUT/<workload>")
    ap.add_argument("--stats", default="stats", help="counter folder inside each run folder (default stats)")
    ap.add_argument("--title", help="figure and summary title (default: workload, packet mode)")
    ap.add_argument("--util-scale", choices=["log", "linear"], default="log", help="colour scale of the mesh map")
    ap.add_argument("--no-figures", action="store_true", help="write the tables and summary only")
    args = ap.parse_args()

    specs = []
    if args.suite_dir:
        if not args.workload:
            ap.error("--suite-dir needs --workload")
        if args.workload == "all":
            wls = sorted({d.name.rsplit("_", 1)[0] for d in args.suite_dir.iterdir()
                          if d.is_dir() and "_" in d.name and (d / "run.json").is_file()})
            rc = 0
            for wl in wls:
                print(f"==== {wl}")
                rc |= compare(find_suite_runs(args.suite_dir, wl), args.out / wl, args)
            return rc
        specs += find_suite_runs(args.suite_dir, args.workload)
    for r in args.runs:
        lab, _, p = r.partition("=") if "=" in r and not Path(r).exists() else ("", "", r)
        specs.append((lab or None, Path(p)))
    if not specs:
        ap.error("no runs given or found")
    return compare(specs, args.out, args)


def compare(specs, out, args):
    runs = [load_run(p, label=lab, stats=args.stats) for lab, p in specs]
    labels = [r.label for r in runs]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"two runs have the same label: {labels}; give LABEL=FOLDER")
    rank = {lab: i for i, lab in enumerate(ORDER)}
    runs.sort(key=lambda r: (rank.get(r.label, len(ORDER)), r.label))
    order = [r.label for r in runs]
    wl = sorted({r.workload_name for r in runs})
    title = args.title or f"{', '.join(wl)}, {'packet' if all(r.packet_mode for r in runs) else 'mixed/default'} mode"

    T = {k: [] for k in ("per_request", "token_gaps", "transfers", "latency_summary", "collectives", "kv_parts",
                         "link_util", "bytes_by_kind", "queues", "queue_summary", "blocking_by_router",
                         "blocking_by_row", "cores", "summary")}
    checks, info = {}, {}
    for r in runs:
        xf = M.transfer_table(r)
        rq = M.request_table(r, xf)
        gp = M.gap_table(r)
        q = M.queue_table(r)
        lk = M.link_table(r)
        bk = M.bytes_by_kind(r)
        br = M.blocking_by_router(r, q)
        parts = {"per_request": rq, "token_gaps": gp, "transfers": xf, "latency_summary": M.latency_summary(xf),
                 "collectives": M.collective_table(xf), "kv_parts": M.kv_parts(r, xf, rq), "link_util": lk,
                 "bytes_by_kind": bk, "queues": q,
                 "queue_summary": M.queue_summary(r, q), "blocking_by_router": br,
                 "blocking_by_row": M.blocking_by_row(br), "cores": M.core_table(r, q),
                 "summary": pd.DataFrame([M.summary_row(r, rq, gp, xf, lk, bk, br, q)])}
        for k, df in parts.items():
            T[k].append(df.assign(config=r.label)[["config"] + list(df.columns)])
        checks[r.label] = r.problems + M.switch_checks(r)
        info[r.label] = {"grid": r.grid, "n_prefill": r.n_prefill * r.tp, "n_decode": r.n_decode * r.tp}
    for key, label in (("configs.workload.sha256", "workload"), ("binary.sha256", "binary")):
        vals = {}
        for r in runs:
            v = r.info
            for part in key.split("."):
                v = (v or {}).get(part) if isinstance(v, dict) else None
            vals[r.label] = v
        if len(set(vals.values())) > 1:
            for lab in vals:
                checks[lab].append(f"WARNING: the runs differ in their {label} (sha256 {str(vals[lab])[:12]})")

    out = Path(out).resolve()
    (out / "tables").mkdir(parents=True, exist_ok=True)
    tables = {}
    for k, dfs in T.items():
        df = pd.concat(dfs, ignore_index=True)
        p = out / "tables" / f"{k}.csv"
        df.to_csv(p, index=False, float_format="%.6g" if k in ("link_util", "queues") else None)
        tables[k] = df
    runs_df = pd.DataFrame([{"config": r.label, "run": r.name, "path": str(r.path), "workload": r.workload_name,
                             "dma": r.dma, "kv": r.kv, "kv_ni_bytes": r.kv_ni_bytes, "packet_mode": r.packet_mode,
                             "exit_status": r.exit_status, "timed_out": r.info.get("timed_out"),
                             "wall_s": r.info.get("wall_s"), "binary": (r.info.get("binary") or {}).get("path"),
                             "binary_sha256": (r.info.get("binary") or {}).get("sha256"), "end_ns": r.end_ns,
                             "checks": " | ".join(checks[r.label])} for r in runs])
    runs_df.to_csv(out / "tables" / "runs.csv", index=False)

    figs, failed = [], []
    if not args.no_figures:
        (out / "figures").mkdir(exist_ok=True)
        plots.setup_style()
        styles = plots.assign_styles({r.label: (r.dma, r.kv, r.kv_ni_bytes) for r in runs})
        F = out / "figures"
        jobs = [
            ("mesh_link_util", lambda: plots.fig_mesh(tables["link_util"], order, styles, info, F / "mesh_link_util",
                                                      scale=args.util_scale, title=title)),
            ("blocking_by_row", lambda: plots.fig_blocking_rows(tables["blocking_by_row"], order, styles,
                                                                F / "blocking_by_row", title=title)),
            ("transfer_latency", lambda: plots.fig_latency(tables["transfers"], order, styles, F / "transfer_latency",
                                                           title=title)),
            ("request_timeline", lambda: plots.fig_timeline(tables["per_request"], order, styles,
                                                            F / "request_timeline", title=title)),
            ("kv_landing_admission", lambda: plots.fig_kv_admission(tables["per_request"], order, styles,
                                                                    F / "kv_landing_admission", title=title)),
            ("token_times", lambda: plots.fig_token_times(tables["per_request"], tables["token_gaps"], order, styles,
                                                          F / "token_times", title=title)),
            ("bytes_by_kind", lambda: plots.fig_bytes(tables["bytes_by_kind"], order, styles, F / "bytes_by_kind",
                                                      title=title))]
        for name, job in jobs:
            try:
                figs += job() or []
            except Exception as e:
                failed.append(f"{name}: {e!r}")

    md = summary_markdown(runs, tables["summary"], checks, title, tables["collectives"])
    (out / "summary.md").write_text(md)

    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(PROJECT), *a], capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    prov = {"command": sys.argv, "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "python": sys.executable, "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                                   "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
            "project": {"head": git("rev-parse", "HEAD"),
                        "dirty": bool(git("status", "--porcelain", "--", "ece585/analysis"))},
            "runs": [{"config": r.label, "path": str(r.path), "name": r.name, "workload": r.workload_name,
                      "workload_sha256": ((r.info.get("configs") or {}).get("workload") or {}).get("sha256"),
                      "binary_sha256": (r.info.get("binary") or {}).get("sha256"),
                      "counter_files_sha256": {n: sha256(r.path / args.stats / f"{n}.csv") for n in COLUMNS},
                      "token_records_sha256": sha256(r.path / "work" / "token_records.txt"),
                      "checks": checks[r.label]} for r in runs],
            "figures": [str(Path(f).relative_to(out)) for f in figs], "figure_errors": failed}
    (out / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n")
    print(md)
    for f in failed:
        print(f"ERROR figure {f}")
    print(f"tables: {out / 'tables'}; figures: {len(figs)} files in {out / 'figures'}")
    bad = [lab for lab, ms_ in checks.items() if any(m.startswith("ERROR") for m in ms_)]
    if bad or failed:
        print(f"RESULT: ERROR ({', '.join(bad + ['figures'] * bool(failed))})")
        return 1
    print("RESULT: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
