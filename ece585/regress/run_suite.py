#!/usr/bin/env python3
"""Run the npusim simulations of a suite file in parallel, each in its own folder."""
import argparse
import concurrent.futures as cf
import copy
import datetime as dt
import gzip
import hashlib
import itertools
import json
import os
import platform
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HARNESS_VERSION = 1
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_SIM_ROOT = REPO
DEFAULT_WORKLOAD_DIR = HERE / "workloads"
DEFAULT_BINARY = REPO / "build" / "npusim"

APPENDED_FILES = ["token_records.txt", "simulation_result_df_pd.txt", "simulation_result.txt",
                  "simulation_result_gpu.txt"]
CONTROLLED_ENV = ["MALLOC_PERTURB_", "MALLOC_CHECK_", "MALLOC_ARENA_MAX", "MALLOC_TOP_PAD_",
                  "MALLOC_MMAP_THRESHOLD_", "MALLOC_TRIM_THRESHOLD_", "GLIBC_TUNABLES", "LD_PRELOAD"]
RECORDED_ENV = CONTROLLED_ENV + ["LD_LIBRARY_PATH", "SYSTEMC_HOME"]

SPEC_KEYS = {"name", "binary", "workload", "hardware", "mapping", "sim_base", "sim_patch", "args", "env",
             "aslr", "timeout_s", "workload_dir", "sim_root", "axes", "note", "wrapper"}
DEFAULT_SPEC = {
    "binary": str(DEFAULT_BINARY),
    "workload_dir": str(DEFAULT_WORKLOAD_DIR),
    "sim_root": str(DEFAULT_SIM_ROOT),
    "hardware": "hw_0_A64H60.json",
    "mapping": "mapping_default.spec",
    "sim_base": "sim_default_spec.json",
    "sim_patch": {},
    "args": [],
    "wrapper": [],
    "env": {},
    "aslr": True,
    "timeout_s": 1500,
    "axes": {},
}
TOKEN_RE = re.compile(r"^Token (\d+): ([0-9.eE+-]+)\s*$")
REQ_RE = re.compile(r"^Request (\d+):")
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")

print_lock = threading.Lock()
running = {}
running_lock = threading.Lock()


def log(msg):
    with print_lock:
        print(msg, flush=True)


def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_info(repo):
    def g(*a):
        return subprocess.run(["git", "-C", str(repo)] + list(a), capture_output=True, text=True).stdout.strip()
    if not (Path(repo) / ".git").exists():
        return {"path": str(repo), "head": None}
    status = g("status", "--porcelain", "--untracked-files=no")
    return {"path": str(repo), "head": g("rev-parse", "HEAD"), "branch": g("branch", "--show-current"),
            "dirty": status != "", "changed_files": status.splitlines()[:50]}


def deep_merge(base, patch):
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_patches(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge_patches(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_spec(base, layer, where):
    unknown = set(layer) - SPEC_KEYS
    if unknown:
        raise SystemExit(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(SPEC_KEYS)}")
    out = copy.deepcopy(base)
    for k, v in layer.items():
        if k in ("sim_patch", "axes"):
            out[k] = merge_patches(out.get(k, {}), v)
        elif k == "env":
            out[k] = {**out.get(k, {}), **v}
        elif k == "args":
            out[k] = list(out.get(k, [])) + list(v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def expand_suite(suite):
    defaults = merge_spec(DEFAULT_SPEC, suite.get("defaults", {}), "defaults")
    runs = []
    for mi, m in enumerate(suite.get("matrix", [])):
        axes = m.get("axes", {})
        names = list(axes)
        base = merge_spec(defaults, m.get("base", {}), f"matrix[{mi}].base")
        for combo in itertools.product(*[list(axes[a].items()) for a in names]):
            spec = base
            values = {}
            for axis, (vname, layer) in zip(names, combo):
                spec = merge_spec(spec, layer, f"matrix[{mi}].axes.{axis}.{vname}")
                values[axis] = vname
            spec = merge_spec(spec, {"axes": values}, "axes")
            spec["name"] = m["name"].format(**values)
            runs.append(spec)
    for ri, r in enumerate(suite.get("runs", [])):
        spec = merge_spec(defaults, r, f"runs[{ri}]")
        runs.append(spec)
    seen = set()
    for spec in runs:
        name = spec.get("name")
        if not name or not re.fullmatch(r"[A-Za-z0-9_.+-]+", name):
            raise SystemExit(f"bad or missing run name: {name!r}")
        if name in seen:
            raise SystemExit(f"duplicate run name: {name}")
        seen.add(name)
        for key in ("binary", "workload"):
            if not spec.get(key):
                raise SystemExit(f"run {name}: no {key}")
    return runs


def resolve_input(value, folder, suite_dir):
    p = Path(os.path.expandvars(str(value)))
    if "/" not in str(value):
        return (Path(folder) / p).resolve()
    return (p if p.is_absolute() else suite_dir / p).resolve()


def resolve_workload(value, folder, suite_dir):
    v = str(value)
    if "/" not in v and not v.endswith(".json"):
        v = v + ".json"
    return resolve_input(v, folder, suite_dir)


_ldd_cache = {}


def ldd(binary):
    if binary not in _ldd_cache:
        out = subprocess.run(["ldd", binary], capture_output=True, text=True).stdout
        _ldd_cache[binary] = [re.sub(r"\s*\(0x[0-9a-f]+\)", "", l.strip()) for l in out.splitlines() if l.strip()]
    return _ldd_cache[binary]


def host_info():
    cpu = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        va = open("/proc/sys/kernel/randomize_va_space").read().strip()
    except OSError:
        va = None
    return {"hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_step_id": os.environ.get("SLURM_STEP_ID"),
            "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
            "cpu_model": cpu, "kernel": platform.release(), "randomize_va_space": va,
            "python": platform.python_version()}


def aslr_off_works():
    try:
        out = subprocess.run(["setarch", platform.machine(), "-R", "cat", "/proc/self/personality"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        return bool(int(out, 16) & 0x0040000), out
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        return False, str(e)


def parse_tokens(path):
    reqs, cur = {}, None
    for line in open(path, errors="replace"):
        m = REQ_RE.match(line)
        if m:
            cur = int(m.group(1))
            reqs[cur] = []
            continue
        m = TOKEN_RE.match(line)
        if m and cur is not None:
            reqs[cur].append(float(m.group(2)))
    return reqs


def token_summary(work):
    p = work / "token_records.txt"
    if not p.is_file():
        return {"file_present": False}
    reqs = parse_tokens(p)
    counts = [len(t) for t in reqs.values()]
    s = {"file_present": True, "requests": len(reqs), "tokens_total": sum(counts),
         "tokens_per_request_min": min(counts) if counts else 0,
         "tokens_per_request_max": max(counts) if counts else 0,
         "blocks": open(p, errors="replace").read().count("**")}
    for j in (0, 1):
        vals = [t[j] for t in reqs.values() if len(t) > j]
        if vals:
            s[f"token{j}_min_ps"], s[f"token{j}_max_ps"] = min(vals), max(vals)
    if 0 in reqs:
        s["request0_ps"] = reqs[0][:3]
    return s


def file_inventory(folder):
    out = []
    for p in sorted(folder.rglob("*")):
        if p.is_file() and not p.is_symlink():
            out.append({"path": str(p.relative_to(folder)), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return out


def tree_state(folder):
    return {str(p.relative_to(folder)): (p.stat().st_mtime_ns, sha256_file(p))
            for p in sorted(folder.rglob("*")) if p.is_file()}


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            n += chunk.count(b"\n")
    return n


def last_lines(path, k=5):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8192))
            tail = f.read().decode(errors="replace").splitlines()[-k:]
        return [ANSI_RE.sub("", l).rstrip()[:300] for l in tail]
    except OSError:
        return []


def prepare(spec, suite_dir, out_dir, replace):
    name = spec["name"]
    run_dir = out_dir / name
    if run_dir.exists() or run_dir.is_symlink():
        if not replace:
            raise RuntimeError(f"{run_dir} exists (use --force to replace it or --skip-existing)")
        shutil.rmtree(run_dir)
    work = run_dir / "work"
    work.mkdir(parents=True)
    sim_root = Path(spec["sim_root"]).resolve()
    for entry in ("font", "llm"):
        (run_dir / entry).symlink_to(sim_root / entry)
    dram = run_dir / "DRAMSys"
    dram.mkdir()
    for entry in sorted((sim_root / "DRAMSys").iterdir()):
        if entry.name == "configs":
            shutil.copytree(entry, dram / "configs", symlinks=True)
        else:
            (dram / entry.name).symlink_to(entry)
    for f in APPENDED_FILES:
        (work / f).unlink(missing_ok=True)
    for f in work.glob("core_*.log"):
        f.unlink()

    wdir = spec["workload_dir"]
    paths = {"workload": resolve_workload(spec["workload"], wdir, suite_dir),
             "hardware": resolve_input(spec["hardware"], wdir, suite_dir),
             "mapping": resolve_input(spec["mapping"], wdir, suite_dir),
             "sim_base": resolve_input(spec["sim_base"], wdir, suite_dir)}
    for k, p in paths.items():
        if not p.is_file():
            raise RuntimeError(f"run {name}: {k} file {p} not found")
    sim = deep_merge(json.loads(paths["sim_base"].read_text()), spec["sim_patch"])
    sim_path = run_dir / "sim_config.json"
    sim_path.write_text(json.dumps(sim, indent=4) + "\n")
    paths["simulation"] = sim_path

    binary = Path(os.path.expandvars(spec["binary"]))
    binary = (binary if binary.is_absolute() else suite_dir / binary).resolve()
    if not os.access(binary, os.X_OK):
        raise RuntimeError(f"run {name}: binary {binary} is not executable")

    def subst(a):
        return (str(a).replace("{run_dir}", str(run_dir)).replace("{work_dir}", str(work))
                .replace("{name}", name))
    cmd = ["timeout", "-k", "30", str(int(spec["timeout_s"]))]
    if not spec["aslr"]:
        cmd += ["setarch", platform.machine(), "-R"]
    cmd += [subst(a) for a in spec["wrapper"]]
    cmd += [str(binary), "--workload-config", str(paths["workload"]), "--hardware-config", str(paths["hardware"]),
            "--simulation-config", str(sim_path), "--mapping-config", str(paths["mapping"])]
    cmd += [subst(a) for a in spec["args"]]

    env = dict(os.environ)
    for k in CONTROLLED_ENV:
        env.pop(k, None)
    for k, v in spec["env"].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    return run_dir, work, binary, paths, sim, cmd, env


def execute(spec, ctx):
    name = spec["name"]
    replace = ctx["force"] or ctx["skip_existing"]
    run_dir, work, binary, paths, sim, cmd, env = prepare(spec, ctx["suite_dir"], ctx["out_dir"], replace)
    if ctx["dry_run"]:
        log(f"[dry-run] {name}: cd {work} && {shlex.join(cmd)}")
        return {"name": name, "dry_run": True}

    dram_before = tree_state(run_dir / "DRAMSys" / "configs")
    record = {
        "harness_version": HARNESS_VERSION, "name": name, "suite": ctx["suite_name"],
        "suite_file": str(ctx["suite_file"]), "axes": spec.get("axes", {}), "note": spec.get("note"),
        "run_dir": str(run_dir), "work_dir": str(work),
        "binary": {"path": str(binary), "sha256": ctx["bin_sha"](binary), "bytes": binary.stat().st_size,
                   "mtime": dt.datetime.fromtimestamp(binary.stat().st_mtime).astimezone().isoformat(
                       timespec="seconds"),
                   "ldd": ldd(str(binary))},
        "simulator_repo": ctx["sim_git"], "harness_repo": ctx["harness_git"],
        "command": cmd, "command_str": shlex.join(cmd), "cwd": str(work),
        "aslr": bool(spec["aslr"]), "timeout_s": spec["timeout_s"],
        "env_set": spec["env"], "env_recorded": {k: env.get(k) for k in RECORDED_ENV},
        "core_dumps": "disabled (RLIMIT_CORE 0)" if not ctx["allow_core"] else "allowed",
        "configs": {k: {"path": str(p), "sha256": sha256_file(p)} for k, p in paths.items()},
        "sim_patch": spec["sim_patch"],
        "dramsys_configs_source": str(Path(spec["sim_root"]).resolve() / "DRAMSys" / "configs"),
        "host": ctx["host"],
    }

    out_path, err_path = run_dir / "stdout.txt", run_dir / "stderr.txt"
    record["start"] = now_iso()
    t0 = time.monotonic()
    with open(out_path, "wb") as fo, open(err_path, "wb") as fe:
        proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL,
                                start_new_session=True)
        with running_lock:
            running[name] = proc
        def kill_group():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        backstop = threading.Timer(float(spec["timeout_s"]) + 120, kill_group)
        backstop.start()
        try:
            _, status, ru = os.wait4(proc.pid, 0)
        finally:
            backstop.cancel()
            with running_lock:
                running.pop(name, None)
    wall = time.monotonic() - t0
    rc = os.waitstatus_to_exitcode(status)
    proc.returncode = rc
    record["end"] = now_iso()
    record["wall_s"] = round(wall, 3)
    record["returncode"] = rc
    record["signal"] = signal.Signals(-rc).name if rc < 0 else None
    record["exit_status"] = 128 - rc if rc < 0 else rc
    record["timed_out"] = rc in (124, 137) and wall >= float(spec["timeout_s"]) - 1
    record["rusage"] = {"user_s": round(ru.ru_utime, 3), "sys_s": round(ru.ru_stime, 3),
                        "maxrss_mb": round(ru.ru_maxrss / 1024, 1)}

    dram_after = tree_state(run_dir / "DRAMSys" / "configs")
    record["dramsys_configs_written"] = [
        {"path": k, "content_changed": dram_before.get(k, (None, None))[1] != v[1], "sha256": v[1]}
        for k, v in dram_after.items() if dram_before.get(k) != v]
    known = {"work", "DRAMSys", "font", "llm", "sim_config.json", "stdout.txt", "stderr.txt"}
    record["unexpected_run_dir_files"] = sorted(p.name for p in run_dir.iterdir() if p.name not in known)
    record["outputs"] = {
        "stdout": {"bytes": out_path.stat().st_size, "lines": count_lines(out_path),
                   "sha256": sha256_file(out_path), "last_lines": last_lines(out_path)},
        "stderr": {"bytes": err_path.stat().st_size, "lines": count_lines(err_path),
                   "sha256": sha256_file(err_path), "last_lines": last_lines(err_path)},
        "work_files": file_inventory(work),
    }
    record["tokens"] = token_summary(work)
    if ctx["gzip_logs"]:
        for p in (out_path, err_path):
            with open(p, "rb") as fi, gzip.open(str(p) + ".gz", "wb", compresslevel=6) as fz:
                shutil.copyfileobj(fi, fz)
            p.unlink()
            record["outputs"][p.stem]["file"] = p.name + ".gz"
    else:
        record["outputs"]["stdout"]["file"], record["outputs"]["stderr"]["file"] = "stdout.txt", "stderr.txt"
    (run_dir / "run.json").write_text(json.dumps(record, indent=1) + "\n")

    tk = record["tokens"]
    tok = (f"{tk['tokens_total']} tokens" if tk.get("file_present") else "no token_records.txt")
    sig = f" {record['signal']}" if record["signal"] else ""
    to = " TIMEOUT" if record["timed_out"] else ""
    log(f"[{record['end'][11:19]}] {name}: exit {record['exit_status']}{sig}{to}, {wall:.1f} s, "
        f"{record['rusage']['maxrss_mb']:.0f} MB, {tok}")
    return record


def summarize(records, out_dir):
    cols = ["name", "exit_status", "signal", "timed_out", "wall_s", "maxrss_mb", "tokens_total",
            "token0_req0_ps", "token1_req0_ps", "token0_min_ps", "token0_max_ps", "token1_min_ps", "token1_max_ps"]
    lines = ["\t".join(cols)]
    for r in records:
        if r.get("dry_run"):
            continue
        tk = r.get("tokens", {})
        req0 = tk.get("request0_ps", [])
        vals = [r["name"], r["exit_status"], r["signal"] or "", r["timed_out"], r["wall_s"],
                r["rusage"]["maxrss_mb"], tk.get("tokens_total", ""),
                f"{req0[0]:.0f}" if len(req0) > 0 else "", f"{req0[1]:.0f}" if len(req0) > 1 else "",
                *(f"{tk[k]:.0f}" if k in tk else "" for k in
                  ("token0_min_ps", "token0_max_ps", "token1_min_ps", "token1_max_ps"))]
        lines.append("\t".join(str(v) for v in vals))
    (out_dir / "summary.tsv").write_text("\n".join(lines) + "\n")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite", type=Path, help="suite file (JSON)")
    ap.add_argument("--out", type=Path, help="suite folder; each run goes in OUT/<run name> "
                                             "(default: the suite's out_dir)")
    ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")),
                    help="simulations at the same time (default: SLURM_CPUS_PER_TASK or 4)")
    ap.add_argument("--only", help="run only the runs whose name matches this regular expression")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--force", action="store_true", help="delete and redo run folders that exist")
    g.add_argument("--skip-existing", action="store_true", help="skip runs whose folder has a run.json")
    ap.add_argument("--list", action="store_true", help="print the expanded run list and stop")
    ap.add_argument("--dry-run", action="store_true", help="prepare the folders and print the commands only")
    ap.add_argument("--gzip-logs", action="store_true", help="compress stdout and stderr after each run")
    ap.add_argument("--allow-core", action="store_true", help="keep the core-dump limit (default: 0)")
    args = ap.parse_args()

    suite_file = args.suite.resolve()
    suite = json.loads(suite_file.read_text())
    unknown = set(suite) - {"suite", "description", "out_dir", "defaults", "runs", "matrix"}
    if unknown:
        raise SystemExit(f"suite: unknown key(s) {sorted(unknown)}")
    runs = expand_suite(suite)
    if args.only:
        runs = [r for r in runs if re.search(args.only, r["name"])]
    if args.list:
        for r in runs:
            print(r["name"], json.dumps({k: r[k] for k in ("binary", "workload", "aslr", "env", "sim_patch", "args")}))
        print(f"{len(runs)} runs")
        return 0
    out_dir = args.out or (Path(suite["out_dir"]) if suite.get("out_dir") else None)
    if out_dir is None:
        raise SystemExit("no output folder: give --out or out_dir in the suite")
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.skip_existing:
        runs = [r for r in runs if not (out_dir / r["name"] / "run.json").is_file()]
    if not runs:
        print("nothing to run")
        return 0

    if not args.allow_core:
        resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))
    if any(not r["aslr"] for r in runs) and not args.dry_run:
        ok, pers = aslr_off_works()
        if not ok:
            raise SystemExit(f"setarch -R does not disable address randomization here (personality {pers})")
    sim_roots = sorted({str(Path(r["sim_root"]).resolve()) for r in runs})
    bin_cache, bin_lock = {}, threading.Lock()

    def bin_sha(p):
        with bin_lock:
            if p not in bin_cache:
                bin_cache[p] = sha256_file(p)
            return bin_cache[p]
    ctx = {"suite_dir": suite_file.parent, "suite_file": suite_file, "suite_name": suite.get("suite", suite_file.stem),
           "out_dir": out_dir, "force": args.force, "skip_existing": args.skip_existing,
           "dry_run": args.dry_run, "gzip_logs": args.gzip_logs,
           "allow_core": args.allow_core, "host": host_info(),
           "sim_git": git_info(sim_roots[0]) if len(sim_roots) == 1 else [git_info(s) for s in sim_roots],
           "harness_git": git_info(REPO), "bin_sha": bin_sha}
    sim_status_before = {s: git_info(s).get("changed_files") for s in sim_roots}

    log(f"== {ctx['suite_name']}: {len(runs)} runs, {args.jobs} at a time, on {ctx['host']['hostname']} "
        f"(job {ctx['host']['slurm_job_id']}), into {out_dir}")
    started = now_iso()
    records, failures = [], []
    try:
        with cf.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = {pool.submit(execute, r, ctx): r["name"] for r in runs}
            for fut in cf.as_completed(futs):
                try:
                    records.append(fut.result())
                except Exception as e:
                    failures.append((futs[fut], repr(e)))
                    log(f"ERROR {futs[fut]}: {e}")
    except KeyboardInterrupt:
        with running_lock:
            for p in running.values():
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        raise
    order = {r["name"]: i for i, r in enumerate(runs)}
    records.sort(key=lambda r: order.get(r["name"], 0))
    if args.dry_run:
        return 0
    lines = summarize(records, out_dir)
    sim_status_after = {s: git_info(s).get("changed_files") for s in sim_roots}
    suite_record = {"suite": ctx["suite_name"], "suite_file": str(suite_file), "definition": suite,
                    "runs": [r["name"] for r in runs], "started": started, "finished": now_iso(),
                    "jobs": args.jobs, "host": ctx["host"], "harness_repo": ctx["harness_git"],
                    "simulator_repo": ctx["sim_git"], "simulator_status_before": sim_status_before,
                    "simulator_status_after": sim_status_after, "could_not_start": failures}
    (out_dir / f"suite_{ctx['suite_name']}.json").write_text(json.dumps(suite_record, indent=1) + "\n")
    log("\n".join(l.replace("\t", "  ") for l in lines))
    if sim_status_before != sim_status_after:
        log("WARNING: the simulator checkout's git status changed during the suite")
    bad = [r["name"] for r in records if r["exit_status"] != 0] + [n for n, _ in failures]
    log(f"== done: {len(records)} runs finished, {len(bad)} with a nonzero exit status or not started")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
