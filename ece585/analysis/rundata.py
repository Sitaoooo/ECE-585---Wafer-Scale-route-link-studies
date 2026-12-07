from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = {
    "links": ["router", "port", "net", "kind", "messages", "packets", "bytes", "busy_ns"],
    "queues": ["router", "queue", "avg", "max", "final", "next_full_ns", "core_busy_ns", "locked_ns",
               "out_full_ns"],
    "cores": ["core", "ack_wait_ns", "recv_data_ns", "recv_start_ns", "send_data_ns", "dma_busy_ns",
              "kv_hbm_write_ns", "kv_hbm_charged_ns"],
    "transfers": ["id", "kind", "src", "dst", "tag", "req", "packets", "bytes", "req_ns", "ack_ns",
                  "first_sent_ns", "last_sent_ns", "last_recv_ns", "hbm_done_ns"],
    "requests": ["req", "decode_pipe", "prefill_start_ns", "decode_admit_ns"],
}
TEXT_COLUMNS = {"port", "net", "kind", "queue"}
KV_NI_BYTES_DEFAULT = 16384
PROJECT = Path(__file__).resolve().parents[2]


def config_label(dma: bool, kv: bool, kv_ni_bytes: int = KV_NI_BYTES_DEFAULT) -> str:
    label = {(False, False): "base", (True, False): "dma", (False, True): "kv", (True, True): "both"}[(dma, kv)]
    if kv and kv_ni_bytes != KV_NI_BYTES_DEFAULT:
        size = kv_ni_bytes
        label += f"{size >> 20}m" if size % (1 << 20) == 0 else (f"{size >> 10}k" if size % 1024 == 0 else f"{size}b")
    return label


def read_tokens(path: Path) -> pd.DataFrame:
    toks, req = {}, None
    if path.is_file():
        for line in path.read_text().splitlines():
            m = re.match(r"Request (\d+):", line)
            if m:
                req = int(m.group(1))
                toks[req] = []
                continue
            m = re.match(r"Token (\d+): ([0-9.eE+-]+)", line)
            if m and req is not None:
                toks[req].append((int(m.group(1)), float(m.group(2)) / 1000.0))
    rows = [(r, k, t) for r, v in toks.items() for k, t in v]
    return pd.DataFrame(rows, columns=["req", "k", "t_ns"]).sort_values(["req", "k"], ignore_index=True)


def arrival_times(workload: dict, n: int) -> pd.Series:
    arr = workload.get("requests", {}).get("arrival", [])
    if not isinstance(arr, list):
        arr = [arr]
    if not arr:
        return pd.Series(np.nan, index=range(n), dtype=float)
    return pd.Series([float(arr[min(i, len(arr) - 1)]) for i in range(n)], index=range(n), dtype=float)


def cast_roles(workload: dict) -> dict:
    roles = {}
    cores = ((workload.get("chips") or [{}])[0].get("cores") or {})
    for phase in ("prefill", "decode"):
        for d, core in enumerate(cores.get(phase) or []):
            works = (core or {}).get("worklist") or []
            for w, work in enumerate(works):
                for ca in work.get("cast") or []:
                    dest = ca.get("dest")
                    role = ("broadcast" if d == 0 and w == 0 else
                            "gather" if d != 0 and dest == 0 and w == len(works) - 1 else "allreduce")
                    key = (phase, d, dest, ca.get("tag", dest))
                    roles[key] = role if roles.get(key, role) == role else "other"
    return roles


def _read_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError, TypeError):
        return {}


def _config_path(info: dict, key: str, fallback_dir: Path) -> Path | None:
    p = info.get("configs", {}).get(key, {}).get("path")
    if not p:
        return None
    p = Path(p)
    if p.is_file():
        return p
    alt = fallback_dir / p.name
    return alt if alt.is_file() else None


def _read_counter(path: Path, name: str, problems: list) -> pd.DataFrame:
    cols = COLUMNS[name]
    if not path.is_file():
        return pd.DataFrame({c: pd.Series(dtype=object if c in TEXT_COLUMNS else float) for c in cols})
    df = pd.read_csv(path, dtype={c: str for c in TEXT_COLUMNS if c in cols})
    missing = [c for c in cols if c not in df.columns]
    if missing:
        problems.append(f"ERROR: {path.name}: missing columns {missing}")
        for c in missing:
            df[c] = np.nan
    for c in cols:
        if c not in TEXT_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


@dataclass
class Run:
    path: Path
    name: str
    label: str
    info: dict
    sim: dict
    workload: dict
    hardware: dict
    grid: int
    packet_bytes: int
    packet_mode: bool
    dma: bool
    kv: bool
    kv_ni_bytes: int
    n_prefill: int
    n_decode: int
    stages: int
    tokens: pd.DataFrame
    arrivals: pd.Series
    links: pd.DataFrame
    queues: pd.DataFrame
    cores: pd.DataFrame
    transfers: pd.DataFrame
    requests: pd.DataFrame
    has_stats: bool
    end_ns: float
    problems: list = field(default_factory=list)
    tp: int = 1
    cast_roles: dict = field(default_factory=dict)

    def group_of_core(self, core) -> np.ndarray:
        c = np.asarray(core)
        return np.where(c < self.n_prefill * self.tp, "prefill",
                        np.where(c < (self.n_prefill + self.n_decode) * self.tp, "decode", "unused"))

    @property
    def workload_name(self) -> str:
        p = self.info.get("configs", {}).get("workload", {}).get("path")
        return Path(p).stem if p else ""

    @property
    def exit_status(self):
        return self.info.get("exit_status")


def load_run(path, label: str | None = None, stats: str = "stats") -> Run:
    path = Path(path).resolve()
    problems: list[str] = []
    info = _read_json(path / "run.json")
    if not info:
        problems.append("WARNING: no run.json")
    sim = _read_json(path / "sim_config.json")
    if not sim:
        problems.append("WARNING: no sim_config.json (switches taken as the simulator defaults)")
    wl_dir = PROJECT / "ece585" / "regress" / "workloads"
    wl_path = _config_path(info, "workload", wl_dir)
    hw_path = _config_path(info, "hardware", wl_dir) or (wl_dir / "hw_0_A64H60.json")
    map_path = _config_path(info, "mapping", wl_dir)
    if map_path and map_path.read_text().strip():
        problems.append(f"WARNING: {map_path.name} moves cores; the tables and figures assume the default placement")
    workload = _read_json(wl_path) if wl_path else {}
    if not workload:
        problems.append("WARNING: workload config not found: no arrival times; core groups of S42_21 assumed")
    hardware = _read_json(hw_path)
    noc = sim.get("noc", {})
    pds = workload.get("mode") == "sched_pds"
    dma = bool(noc.get("dma_engine", pds))
    kv = bool(noc.get("kv_transfer", pds))
    kv_ni = int(noc.get("kv_ni_bytes", KV_NI_BYTES_DEFAULT))
    model = workload.get("model", {})
    tp = len(((workload.get("chips") or [{}])[0].get("cores") or {}).get("prefill") or [None])
    tokens = read_tokens(path / "work" / "token_records.txt")
    if tokens.empty:
        problems.append("ERROR: no tokens in work/token_records.txt")
    tables = {name: _read_counter(path / stats / f"{name}.csv", name, problems) for name in COLUMNS}
    has_stats = all((path / stats / f"{name}.csv").is_file() for name in COLUMNS)
    if not has_stats:
        problems.append(f"ERROR: counter files missing in {stats}/ (run without --stats-dir, or it did not end)")
    n_req = int(workload.get("requests", {}).get("count", 0)) or (int(tokens.req.max()) + 1 if len(tokens) else 0)
    if label is None:
        label = (info.get("axes") or {}).get("cfg") or config_label(dma, kv, kv_ni)
    if info.get("exit_status") not in (0, None):
        problems.append(f"ERROR: exit status {info.get('exit_status')}"
                        + (" (timed out)" if info.get("timed_out") else ""))
    return Run(
        path=path, name=info.get("name", path.name), label=label, info=info, sim=sim, workload=workload,
        hardware=hardware, grid=int(hardware.get("x", 8)),
        packet_bytes=16 * int(hardware.get("noc", {}).get("noc_payload_per_cycle", 20)),
        packet_mode=noc.get("use_beha_noc", True) is False, dma=dma, kv=kv, kv_ni_bytes=kv_ni,
        n_prefill=int(model.get("prefill_cores", 42)), n_decode=int(model.get("decode_cores", 21)),
        stages=int(model.get("decode_stage", 7)), tokens=tokens, arrivals=arrival_times(workload, n_req),
        has_stats=has_stats, end_ns=float(tokens.t_ns.max()) if len(tokens) else float("nan"),
        problems=problems, tp=tp, cast_roles=cast_roles(workload), **tables)
