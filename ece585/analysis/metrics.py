from __future__ import annotations

import numpy as np
import pandas as pd

from rundata import Run

KV_TAG_BASE = 0x8000
CAUSES = ["next_full_ns", "core_busy_ns", "locked_ns", "out_full_ns"]
CAUSE_TEXT = {
    "next_full_ns": "next router's input full",
    "core_busy_ns": "receiving core busy (its port closed)",
    "locked_ns": "output locked by another transfer",
    "out_full_ns": "output queue full",
}
MESH_PORTS = ["W", "E", "N", "S"]
DIRS = {"W": (-1, 0), "E": (1, 0), "N": (0, 1), "S": (0, -1)}
CHANNEL_PORTS = MESH_PORTS + ["CORE", "HOST", "CORE_IN", "HOST_IN"]
KIND_NAME = {"DATA_ACT": "handoff", "DATA_KV": "kv", "CONFIG": "config", "S_DATA": "start",
             "REQUEST": "request", "ACK": "ack", "DONE": "done", "DATA_COLL": "collective"}
DATA_KINDS = ["DATA_ACT", "DATA_KV", "CONFIG", "S_DATA"]
XFER_CLASSES = ["handoff_prefill", "handoff_decode", "handoff_1pkt", "handoff_other", "kv", "collective",
                "gather"]
ROLES = ["broadcast", "allreduce", "gather", "other"]


def data_kinds(run: Run) -> list:
    return DATA_KINDS + (["DATA_COLL"] if run.tp > 1 else [])


def _by_req(df: pd.DataFrame, col: str, index) -> pd.Series:
    return df.set_index("req")[col].reindex(index) if len(df) else pd.Series(np.nan, index=index)


def transfer_table(run: Run) -> pd.DataFrame:
    x = run.transfers.copy()
    kv = (x["kind"] == "kv").to_numpy()
    coll = (x["kind"] == "collective").to_numpy()
    x.loc[kv & x["req"].isna().to_numpy(), "req"] = x["tag"] - KV_TAG_BASE
    x["src_group"] = run.group_of_core(x["src"].fillna(-1).astype(int))
    x["dst_group"] = run.group_of_core(x["dst"].fillna(-1).astype(int))
    gather = np.zeros(len(x), dtype=bool)
    if run.tp > 1:
        x["role"] = ""
        if coll.any():
            c = x.loc[coll, ["src_group", "src", "dst", "tag"]]
            first = c["src"] // run.tp * run.tp
            x.loc[coll, "role"] = [run.cast_roles.get((g, int(s), int(d), int(t)), "other") for g, s, d, t in
                                   zip(c["src_group"], c["src"] - first, c["dst"] - first, c["tag"] - first)]
        gather = coll & (x["role"] == "gather").to_numpy()
    x["class"] = np.select([kv, gather, coll, x["packets"] <= 1, x["src_group"] == "prefill",
                            x["src_group"] == "decode"],
                           ["kv", "gather", "collective", "handoff_1pkt", "handoff_prefill", "handoff_decode"],
                           "handoff_other")
    x["latency_ns"] = np.where(kv, x["hbm_done_ns"] - x["req_ns"], x["last_recv_ns"] - x["req_ns"])
    x["ack_wait_ns"] = x["ack_ns"] - x["req_ns"]
    x["stream_ns"] = x["last_sent_ns"] - x["first_sent_ns"]
    rel = x["dst"] // run.tp - run.n_prefill
    x["decode_stage"] = np.where(kv, rel % run.stages + 1, np.nan)
    x["decode_pipe"] = np.where(kv, rel // run.stages, np.nan)
    return x


def request_table(run: Run, xfers: pd.DataFrame | None = None) -> pd.DataFrame:
    tok = run.tokens
    rq = run.requests.dropna(subset=["req"]).astype({"req": int})
    reqs = sorted(set(tok["req"]) | set(rq["req"]) | set(run.arrivals.index))
    idx = pd.Index(reqs, name="req")
    df = pd.DataFrame(index=idx)
    df["arrival_ns"] = run.arrivals.reindex(idx)
    df["decode_pipe"] = _by_req(rq, "decode_pipe", idx)
    df["prefill_start_ns"] = _by_req(rq, "prefill_start_ns", idx)
    for k in (0, 1):
        df[f"token{k}_ns"] = _by_req(tok[tok["k"] == k], "t_ns", idx)
    g = tok.groupby("req")["t_ns"]
    df["n_tokens"] = g.size().reindex(idx).fillna(0).astype(int)
    df["last_token_ns"] = g.max().reindex(idx)
    x = transfer_table(run) if xfers is None else xfers
    kv = x[x["class"] == "kv"].dropna(subset=["req"]).astype({"req": int}).groupby("req")
    df["kv_parts"] = kv.size().reindex(idx).fillna(0).astype(int)
    df["kv_parts_landed"] = kv["hbm_done_ns"].count().reindex(idx).fillna(0).astype(int)
    df["kv_bytes"] = kv["bytes"].sum().reindex(idx).fillna(0)
    df["kv_first_landed_ns"] = kv["hbm_done_ns"].min().reindex(idx)
    all_landed = kv["hbm_done_ns"].max().reindex(idx)
    df["kv_all_landed_ns"] = all_landed.where((df["kv_parts"] > 0) & (df["kv_parts_landed"] == df["kv_parts"]))
    df["admit_ns"] = _by_req(rq, "decode_admit_ns", idx)
    if run.kv:
        df["ready_ns"] = np.fmax(df["token0_ns"], df["kv_all_landed_ns"]).where(df["kv_all_landed_ns"].notna())
    else:
        df["ready_ns"] = df["token0_ns"]
    df["ttft_ns"] = df["token0_ns"] - df["arrival_ns"]
    df["prefill_wait_ns"] = df["prefill_start_ns"] - df["arrival_ns"]
    df["prefill_ns"] = df["token0_ns"] - df["prefill_start_ns"]
    df["kv_landed_after_token0_ns"] = df["kv_all_landed_ns"] - df["token0_ns"]
    df["admit_delay_ns"] = df["admit_ns"] - df["ready_ns"]
    df["first_gap_ns"] = df["token1_ns"] - df["token0_ns"]
    df["admit_to_token1_ns"] = df["token1_ns"] - df["admit_ns"]
    df["e2e_ns"] = df["last_token_ns"] - df["arrival_ns"]
    df["tbt_mean_ns"] = (df["last_token_ns"] - df["token0_ns"]) / (df["n_tokens"] - 1).where(df["n_tokens"] > 1)
    return df.reset_index()


def gap_table(run: Run) -> pd.DataFrame:
    t = run.tokens.sort_values(["req", "k"]).copy()
    t["gap_ns"] = t["t_ns"] - t.groupby("req")["t_ns"].shift()
    return t.dropna(subset=["gap_ns"])[["req", "k", "gap_ns"]].reset_index(drop=True)


def kv_parts(run: Run, xfers: pd.DataFrame, reqs: pd.DataFrame) -> pd.DataFrame:
    cols = ["req", "decode_stage", "decode_pipe", "src", "dst", "packets", "bytes", "req_ns", "ack_ns",
            "first_sent_ns", "last_sent_ns", "last_recv_ns", "hbm_done_ns", "latency_ns", "landed_after_token0_ns",
            "landed_before_admit_ns"]
    k = xfers[xfers["class"] == "kv"].dropna(subset=["req"]).astype({"req": int})
    r = reqs.set_index("req")
    k["landed_after_token0_ns"] = k["hbm_done_ns"] - k["req"].map(r["token0_ns"])
    k["landed_before_admit_ns"] = k["req"].map(r["admit_ns"]) - k["hbm_done_ns"]
    return k[cols].sort_values(["req", "decode_stage"])


def _xy(run: Run, router):
    r = np.asarray(router, dtype=int)
    return r % run.grid, r // run.grid


def link_table(run: Run) -> pd.DataFrame:
    L = run.links[run.links["port"].isin(CHANNEL_PORTS)]
    key = ["router", "port", "net"]
    kinds = data_kinds(run)
    out = L.groupby(key, as_index=False)[["messages", "packets", "bytes", "busy_ns"]].sum()
    for val, fmt in (("bytes", "bytes_{}"), ("busy_ns", "busy_{}_ns")):
        if L.empty:
            for k in kinds:
                out[fmt.format(KIND_NAME[k])] = pd.Series(dtype=float)
            continue
        p = L.pivot_table(index=key, columns="kind", values=val, aggfunc="sum", fill_value=0)
        p = p.reindex(columns=kinds, fill_value=0).rename(columns=lambda k: fmt.format(KIND_NAME[k]))
        out = out.merge(p.reset_index(), on=key, how="left")
    out["util"] = out["busy_ns"] / run.end_ns
    out["x"], out["y"] = _xy(run, out["router"])
    to, wrap = [], []
    for r, port, x, y in zip(out["router"], out["port"], out["x"], out["y"]):
        if port in DIRS:
            dx, dy = DIRS[port]
            nx, ny = x + dx, y + dy
            wrap.append(not (0 <= nx < run.grid and 0 <= ny < run.grid))
            to.append((ny % run.grid) * run.grid + nx % run.grid)
        else:
            wrap.append(False)
            to.append(np.nan)
    out["to_router"], out["wrap"] = to, wrap
    out["group"] = run.group_of_core(out["router"].astype(int))
    return out


def bytes_by_kind(run: Run) -> pd.DataFrame:
    L = run.links
    rows = []
    for (net, kind), g in L.groupby(["net", "kind"]):
        inj, hop, dlv = (g[g["port"].isin(ps)] for ps in (["CORE_IN", "HOST_IN"], MESH_PORTS, ["CORE", "HOST"]))
        rows.append({"net": net, "kind": kind, "kind_name": KIND_NAME.get(kind, kind),
                     "injected_messages": inj["messages"].sum(), "injected_packets": inj["packets"].sum(),
                     "injected_bytes": inj["bytes"].sum(), "link_bytes": hop["bytes"].sum(),
                     "link_busy_ns": hop["busy_ns"].sum(), "delivered_bytes": dlv["bytes"].sum(),
                     "host_injected_bytes": g.loc[g["port"] == "HOST_IN", "bytes"].sum()})
    return pd.DataFrame(rows, columns=["net", "kind", "kind_name", "injected_messages", "injected_packets",
                                       "injected_bytes", "link_bytes", "link_busy_ns", "delivered_bytes",
                                       "host_injected_bytes"])


def queue_table(run: Run) -> pd.DataFrame:
    q = run.queues.copy()
    fam = q["queue"].str.extract(r"^(host_cout|host_out|host_in|din|dout|cin|cout)(?:_(\w+))?$")
    q["family"], q["direction"] = fam[0], fam[1]
    q["net"] = np.where(q["family"].isin(["cin", "cout", "host_cout"]), "ctrl", "data")
    q["wait_ns"] = q[CAUSES].sum(axis=1)
    q["x"], q["y"] = _xy(run, q["router"].fillna(0))
    q["group"] = run.group_of_core(q["router"].fillna(0).astype(int))
    return q


def queue_summary(run: Run, q: pd.DataFrame) -> pd.DataFrame:
    g = q.groupby("family")
    return pd.DataFrame({"queues_listed": g.size(), "avg_sum_messages": g["avg"].sum(),
                         "avg_max_messages": g["avg"].max(), "max_messages": g["max"].max(),
                         "wait_ns": g["wait_ns"].sum()}).reset_index()


def blocking_by_router(run: Run, q: pd.DataFrame) -> pd.DataFrame:
    n = run.grid * run.grid
    g = q.groupby("router")
    b = g[CAUSES].sum().reindex(range(n), fill_value=0.0)
    b["total_ns"] = b[CAUSES].sum(axis=1)
    b["queue_avg_sum"] = g["avg"].sum().reindex(range(n), fill_value=0.0)
    b["queue_max"] = g["max"].max().reindex(range(n), fill_value=0)
    b.index.name = "router"
    b = b.reset_index()
    b["x"], b["y"] = _xy(run, b["router"])
    b["group"] = run.group_of_core(b["router"])
    return b


def blocking_by_row(b: pd.DataFrame) -> pd.DataFrame:
    return b.groupby("y", as_index=False)[CAUSES + ["total_ns"]].sum()


def core_table(run: Run, q: pd.DataFrame) -> pd.DataFrame:
    n = run.grid * run.grid
    c = run.cores.set_index("core").reindex(range(n), fill_value=0.0)
    c.index.name = "core"
    c = c.reset_index()
    c["group"] = run.group_of_core(c["core"])
    closed = q[q["queue"] == "dout_CORE"].set_index("router")["core_busy_ns"]
    c["port_closed_ns"] = c["core"].map(closed).fillna(0.0)
    d = run.links[run.links["net"] == "data"]
    for port, name in (("CORE_IN", "injected"), ("CORE", "delivered")):
        s = d[d["port"] == port]
        c[f"{name}_bytes"] = c["core"].map(s.groupby("router")["bytes"].sum()).fillna(0.0)
        c[f"{name}_kv_bytes"] = c["core"].map(s[s["kind"] == "DATA_KV"].groupby("router")["bytes"].sum()).fillna(0.0)
    return c


def describe(values) -> dict:
    v = np.asarray(pd.Series(values, dtype=float).dropna())
    if not len(v):
        return {"n": 0, "median": np.nan, "mean": np.nan, "p95": np.nan, "max": np.nan}
    return {"n": len(v), "median": float(np.median(v)), "mean": float(v.mean()),
            "p95": float(np.percentile(v, 95)), "max": float(v.max())}


def collective_table(xf: pd.DataFrame) -> pd.DataFrame:
    cols = ["phase", "role", "n", "packets_median", "latency_median_ns", "latency_p95_ns", "latency_max_ns",
            "latency_sum_ns"]
    if "role" not in xf.columns:
        return pd.DataFrame(columns=cols)
    c = xf[xf["class"].isin(["collective", "gather"])]
    rows = []
    for ph in ("prefill", "decode", "unused"):
        for role in ROLES:
            g = c[(c["src_group"] == ph) & (c["role"] == role)]
            if not len(g):
                continue
            d = describe(g["latency_ns"])
            rows.append({"phase": ph, "role": role, "n": d["n"], "packets_median": float(g["packets"].median()),
                         "latency_median_ns": d["median"], "latency_p95_ns": d["p95"], "latency_max_ns": d["max"],
                         "latency_sum_ns": float(g["latency_ns"].sum())})
    return pd.DataFrame(rows, columns=cols)


def latency_summary(xf: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cls, g in xf.groupby("class"):
        for col in ("latency_ns", "ack_wait_ns", "stream_ns"):
            rows.append({"class": cls, "metric": col, **describe(g[col])})
    return pd.DataFrame(rows, columns=["class", "metric", "n", "median", "mean", "p95", "max"])


def switch_checks(run: Run) -> list[str]:
    out = []
    if not run.has_stats:
        return out
    dma_busy = run.cores["dma_busy_ns"].fillna(0).sum()
    n_kv = int((run.transfers["kind"] == "kv").sum())
    if run.dma and dma_busy <= 0:
        out.append("ERROR: noc.dma_engine is true but no core has dma_busy_ns > 0 (does the binary know the switch?)")
    if not run.dma and dma_busy > 0:
        out.append("ERROR: noc.dma_engine is false but dma_busy_ns > 0")
    if run.kv and n_kv == 0:
        out.append("ERROR: noc.kv_transfer is true but transfers.csv has no kv row (does the binary know the switch?)")
    if not run.kv and n_kv > 0:
        out.append("ERROR: noc.kv_transfer is false but transfers.csv has kv rows")
    if not run.packet_mode:
        out.append("WARNING: default mode (noc.use_beha_noc true): link busy times are not link occupancy")
    return out


def summary_row(run: Run, rq: pd.DataFrame, gaps: pd.DataFrame, xf: pd.DataFrame, links: pd.DataFrame,
                bk: pd.DataFrame, block: pd.DataFrame, q: pd.DataFrame) -> dict:
    row = {"workload": run.workload_name, "run": run.name, "packet_mode": run.packet_mode, "dma": run.dma,
           "kv": run.kv, "kv_ni_bytes": run.kv_ni_bytes, "requests": int(len(rq)),
           "tokens": int(len(run.tokens)), "end_ns": run.end_ns}
    for name, vals in (("ttft", rq["ttft_ns"]), ("tbt", gaps["gap_ns"]), ("first_gap", rq["first_gap_ns"]),
                       ("later_gaps", gaps.loc[gaps["k"] >= 2, "gap_ns"]), ("admit_delay", rq["admit_delay_ns"]),
                       ("kv_landed_after_token0", rq["kv_landed_after_token0_ns"])):
        d = describe(vals)
        for s in ("median", "mean", "p95", "max"):
            row[f"{name}_{s}_ns"] = d[s]
    for cls in ("handoff_prefill", "handoff_decode", "kv") + (("collective", "gather") if run.tp > 1 else ()):
        d = describe(xf.loc[xf["class"] == cls, "latency_ns"])
        row[f"{cls}_n"] = d["n"]
        row[f"{cls}_latency_median_ns"], row[f"{cls}_latency_p95_ns"] = d["median"], d["p95"]
    d = describe(xf["ack_wait_ns"])
    row["ack_wait_median_ns"], row["ack_wait_p95_ns"], row["ack_wait_max_ns"] = d["median"], d["p95"], d["max"]
    for k in data_kinds(run):
        s = bk.loc[bk["kind"] == k]
        row[f"injected_bytes_{KIND_NAME[k]}"] = float(s["injected_bytes"].sum())
        row[f"link_bytes_{KIND_NAME[k]}"] = float(s["link_bytes"].sum())
    mesh = links[links["port"].isin(MESH_PORTS) & (links["net"] == "data")]
    row["max_link_util"] = float(mesh["util"].max()) if len(mesh) else 0.0
    row["max_eject_util"] = float(links.loc[(links["port"] == "CORE") & (links["net"] == "data"), "util"].max()
                                  if len(links) else 0.0)
    for c in CAUSES:
        row[f"wait_{c}"] = float(block[c].sum())
    row["queue_avg_sum_messages"] = float(q["avg"].sum())
    row["queue_max_messages"] = float(q["max"].max()) if len(q) else 0.0
    row["dma_busy_ns_sum"] = float(run.cores["dma_busy_ns"].fillna(0).sum())
    row["ack_wait_ns_sum"] = float(run.cores["ack_wait_ns"].fillna(0).sum())
    row["kv_hbm_write_ns_sum"] = float(run.cores["kv_hbm_write_ns"].fillna(0).sum())
    row["kv_hbm_charged_ns_sum"] = float(run.cores["kv_hbm_charged_ns"].fillna(0).sum())
    return row
