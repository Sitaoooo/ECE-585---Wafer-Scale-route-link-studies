#!/usr/bin/env python3
"""Write the test workloads, and copies of the configs they use, into the workloads folder."""
import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parents[1]
DEFAULT_OUT = HERE / "workloads"

FIG12 = "llm/test/workload_config/paper/fig12"
SOURCES = {"S42_21": f"{FIG12}/S42_21.json"}
COPIES = [
    ("hw_0_A64H60.json", "llm/test/hardware_config/paper/fig12/0_A64H60.json"),
    ("mapping_default.spec", "llm/test/mapping_config/default_mapping.spec"),
    ("sim_default_spec.json", "llm/test/simulation_config/default_spec.json"),
]

MS = 1_000_000

WORKLOADS = [
    ("W1", "S42_21", {"count": 4, "eof_chance": 1.0},
     "short run: 4 requests, 2 decode steps each", ""),
    ("W3", "S42_21", {"count": 12, "eof_chance": 1.0,
                      "arrival": [1] * 4 + [30 * MS] * 4 + [60 * MS] * 4},
     "three waves of 4 requests; prefill and decode overlap",
     "A 3-entry arrival list would not do this: the simulator gives every request past the list the last entry."),
    ("W8", "S42_21", {"count": 8, "eof_chance": 0.5},
     "requests 6-7 in prefill while 0-5 decode", ""),
    ("W12s", "S42_21", {"count": 12, "eof_chance": 0.5,
                        "arrival": [1] + [5 * MS * i for i in range(1, 12)]},
     "one request every 5 ms, with idle periods", ""),
    ("W2late", "S42_21", {"count": 2, "eof_chance": 1.0, "arrival": [1, 300 * MS]},
     "a request that arrives after the decode group went idle", ""),
    ("W100s", "S42_21", {"eof_chance": 0.03125},
     "all 100 requests of S42_21, 64 decode steps each instead of 378", ""),
    ("W100", "S42_21", None,
     "the full S42_21",
     "Byte copy of S42_21.json."),
]

TP = 4
TP_GROUPS = 7
TP_SCHEME = "llm/test/chores/9_pd_tp.json"
RING_TAG = 2000
TP_WORKLOADS = [
    ("TP1", {"count": 4, "eof_chance": 1.0},
     "W1 on the tensor-parallel layout", ""),
    ("TP3", {"count": 12, "eof_chance": 1.0, "arrival": [1] * 4 + [30 * MS] * 4 + [60 * MS] * 4},
     "W3 on the tensor-parallel layout", ""),
    ("TPgap", {"count": 2, "eof_chance": 1.0, "arrival": [1, 300 * MS]},
     "W2late on the tensor-parallel layout", ""),
    ("TP100s", {"eof_chance": 2 / 36},
     "all 100 requests of S42_21 on the tensor-parallel layout, 36 decode steps each", ""),
]


def tp_div(v):
    return f"{v}/{TP}"


def tp_relabel(indata):
    out, keep = [], ""
    for w in indata.split():
        if w in ("dram_label", "_dram_label"):
            keep = "_" if w[0] == "_" else ""
            continue
        w = {"input_label": "x0", "_input_label": "_x0"}.get(w, w)
        out.append(keep + w if keep and w[0] != "_" else w)
        keep = ""
    return " ".join(out)


def tp_split(src_cores):
    (core,) = src_cores
    (work,) = core["worklist"]
    blocks, cur, prev = [], [], None
    for p in work["prims"]:
        q = copy.deepcopy(p)
        t, row = q["type"], False
        if t == "matmul_forward_pd":
            q["OC"] = tp_div(q["OC"])
        elif t == "Attention_f_pd":
            q["C"], q["NH"] = tp_div(q["C"]), tp_div(q["NH"])
        elif t == "Matmul_f":
            row = prev in ("Attention_f_pd", "Gelu_f")
            if row:
                q["C"] = tp_div(q["C"])
            else:
                q["OC"] = tp_div(q["OC"])
        elif t == "Gelu_f":
            q["N"] = tp_div(q["N"])
        elif t not in ("Layernorm_f", "Residual_f"):
            raise SystemExit(f"tp_split: no split rule for {t}")
        q["sram_address"]["indata"] = tp_relabel(q["sram_address"]["indata"])
        cur.append(q)
        if row:
            blocks.append(cur)
            cur = []
        prev = t
    blocks.append(cur)
    return blocks


def tp_work(recv, prims, cast):
    w = dict(recv)
    w["cast"] = cast
    w["prims"] = prims
    return w


def tp_label_prim(kind, size, label):
    return {"type": kind, "size": size, "sram_address": {"indata": label, "outdata": label}}


def tp_core(d, blocks):
    nxt = (d + 1) % TP
    ring = [{"dest": nxt, "tag": RING_TAG + nxt}]
    rrecv = {"recv_cnt": 1, "recv_tag": RING_TAG + d}
    chunk = tp_div("BTC")
    works = []
    if d == 0:
        works.append(tp_work({"recv_cnt": 1}, [tp_label_prim("parse_input", "BTC", "x0"),
                                               tp_label_prim("parse_output", "BTC", "x0")],
                             [{"dest": e} for e in range(1, TP)]))
        head_recv, head = {"recv_cnt": 0}, []
    else:
        head_recv, head = {"recv_cnt": 1}, [tp_label_prim("parse_input", "BTC", "x0")]
    for r, block in enumerate(blocks):
        prims = head + copy.deepcopy(block)
        if r == len(blocks) - 1:
            if d == 0:
                works.append(tp_work(head_recv, prims, []))
                works.append(tp_work({"recv_cnt": TP - 1}, [tp_label_prim("parse_input", 1, "tp_sync")], []))
            else:
                works.append(tp_work(head_recv, prims + [tp_label_prim("parse_output", 1, "tp_sync")],
                                     [{"dest": 0}]))
            break
        a = f"ar{r + 1}"
        part = block[-1]["sram_address"]["outdata"]
        cut = {"type": "switch_data", "IN": "BTC", "OUT": chunk,
               "sram_address": {"indata": "_" + part, "outdata": f"{a}_1"}}
        merge = {"type": "Merge_matmul", "B": "B", "T": "T", "C": tp_div("C"), "dim": 2, "slice": TP,
                 "sram_address": {"indata": " ".join(f"{a}_{k}" for k in range(1, TP + 1)), "outdata": f"{a}_m"}}

        def fwd(label):
            return [tp_label_prim("parse_input", chunk, label), tp_label_prim("parse_output", chunk, label)]
        if d % 2 == 0:
            works.append(tp_work(head_recv, prims + [cut], ring))
            for k in range(2, TP):
                works.append(tp_work(rrecv, fwd(f"{a}_{k}"), ring))
            works.append(tp_work(rrecv, [tp_label_prim("parse_input", chunk, f"{a}_{TP}"), merge,
                                         tp_label_prim("parse_output", chunk, f"{a}_m")], ring))
            for _ in range(TP - 2):
                works.append(tp_work(rrecv, fwd(f"{a}_g"), ring))
            head_recv, head = rrecv, [tp_label_prim("parse_input", chunk, f"{a}_g")]
        else:
            works.append(tp_work(head_recv, prims + [cut], []))
            for k in range(2, TP + 1):
                works.append(tp_work(rrecv, fwd(f"{a}_{k}"), ring))
            works.append(tp_work({"recv_cnt": 0}, [merge], []))
            for _ in range(TP - 1):
                works.append(tp_work(rrecv, fwd(f"{a}_g"), ring))
            head_recv, head = {"recv_cnt": 0}, []
    return {"id": d, "worklist": works}


def tp_templates(src_cores):
    blocks = tp_split(src_cores)
    return [tp_core(d, blocks) for d in range(TP)]


def tp_vtable(model, T):
    C, P, J = model["heads"] * model["head_size"], model["hidden_size"], model["intermediate_size"]
    R = model["heads"] // model["kv_heads"]
    v = {"B": 1, "T": T, "chunk": 1, "T/2": T // 2, "C": C, "P": P, "J": J, "PJ": P * J, "JP": J * P,
         "CP": C * P, "PC": P * C, "3PC": 3 * P * C, "BTP": T * P, "BTJ": T * J, "NH": model["heads"],
         "DH": model["head_size"], "R": R, "3C": 3 * C, "3C/2": 3 * C // 2, "3CC/2": 3 * C * C // 2, "4C": 4 * C,
         "BTC": T * C, "2BTC": 2 * T * C, "3BTC": 3 * T * C, "4BTC": 4 * T * C, "3C-R": C * (2 + R) // R,
         "CHUNK": model.get("prefill_iters", 4)}
    d = 2
    while d <= TP:
        for k, x in (("T", T), ("NH", model["heads"]), ("P", P), ("J", J), ("BTC", T * C), ("2BTC", 2 * T * C),
                     ("3BTC", 3 * T * C), ("4BTC", 4 * T * C), ("BTP", T * P), ("BTJ", T * J), ("C", C),
                     ("3C", 3 * C), ("4C", 4 * C), ("3CC", 3 * C * C), ("3C-R", C * (2 + R) // R)):
            v[f"{k}/{d}"] = x // d
        d *= 2
    return {k: (x if x else 1) for k, x in v.items()}


def tp_sizes(cores, vt):
    out_size = {"parse_input": lambda p: 0, "switch_data": lambda p: vt[p["OUT"]],
                "parse_output": lambda p: p["size"] if isinstance(p["size"], int) else vt[p["size"]],
                "Residual_f": lambda p: vt[p["N"]]}
    out = []
    for core in cores:
        w, kv, nh, sends = [], 0, 0, []
        for work in core["worklist"]:
            for p in work["prims"]:
                if p["type"] in ("matmul_forward_pd", "Matmul_f"):
                    w.append(vt[p["C"]] * vt[p["OC"]])
                if p["type"] == "matmul_forward_pd":
                    kv += 2 * (vt["B"] * vt[p["OC"]] * vt["T"] // 3)
                if p["type"] == "Attention_f_pd":
                    nh += vt[p["NH"]]
            last = work["prims"][-1]
            for _ in work["cast"]:
                if last["type"] not in out_size:
                    raise SystemExit(f"tp_sizes: cast after {last['type']}")
                sends.append(out_size[last["type"]](last))
        out.append({"weights": w, "kv": kv, "heads": nh, "casts": sends})
    return out


def tp_play(cores):
    n = len(cores)
    jobs = []
    for c in cores:
        seq = []
        for w in c["worklist"]:
            seq.append(("recv", w.get("recv_tag", c["id"]), w["recv_cnt"]))
            seq += [("send", x["dest"], x.get("tag", x["dest"])) for x in w["cast"]]
        jobs.append(seq)
    pc, got, sent = [0] * n, [0] * n, {}
    got[0] = jobs[0][0][2]
    moved = True
    while moved:
        moved = False
        for i in range(n):
            while pc[i] < len(jobs[i]):
                op = jobs[i][pc[i]]
                if op[0] == "recv":
                    if got[i] < op[2]:
                        break
                    got[i] = 0
                    pc[i] += 1
                    moved = True
                    continue
                j, tag = op[1], op[2]
                if pc[j] < len(jobs[j]) and jobs[j][pc[j]][0] == "recv" and jobs[j][pc[j]][1] == tag \
                        and got[j] < jobs[j][pc[j]][2]:
                    got[j] += 1
                    sent[(i, j)] = sent.get((i, j), 0) + 1
                    pc[i] += 1
                    moved = True
                    continue
                break
    stuck = [i for i in range(n) if pc[i] < len(jobs[i])]
    if stuck:
        raise SystemExit(f"tp_play: cores {stuck} stop at {[jobs[i][pc[i]] for i in stuck]}")
    return sent


def tp_check(src, wl):
    model = wl["model"]
    res = {}
    for job, T in (("prefill", src["requests"]["seq_len"]), ("decode", 1)):
        vt = tp_vtable(model, T)
        (one,) = tp_sizes(src["chips"][0]["cores"][job], vt)
        tp = tp_sizes(wl["chips"][0]["cores"][job], vt)
        for d, c in enumerate(tp):
            for key in ("kv", "heads"):
                if c[key] * TP != one[key]:
                    raise SystemExit(f"tp_check {job} core {d}: {key} {c[key]} x {TP} != {one[key]}")
            if [x * TP for x in c["weights"]] != one["weights"]:
                raise SystemExit(f"tp_check {job} core {d}: matmul weights {c['weights']} vs {one['weights']}")
            if 0 in c["casts"]:
                raise SystemExit(f"tp_check {job} core {d}: a cast of 0 bytes (max_packet 0 never ends)")
        sent = tp_play(wl["chips"][0]["cores"][job])
        chunk = vt[tp_div("BTC")]
        res[job] = {
            "tokens": T,
            "matmul_weights_one_core": one["weights"], "matmul_weights_per_tp_core": tp[0]["weights"],
            "kv_bytes_per_request_one_core": one["kv"], "kv_bytes_per_request_per_tp_core": tp[0]["kv"],
            "attention_heads_one_core": one["heads"], "attention_heads_per_tp_core": tp[0]["heads"],
            "activation_bytes": model["heads"] * model["head_size"] * T,
            "stage_input_cast_bytes": tp[0]["casts"][:TP - 1],
            "ring_chunk_bytes": chunk, "ring_sends_per_core": [c["casts"].count(chunk) for c in tp],
            "gather_bytes": [c["casts"][-1] for c in tp[1:]],
            "messages_per_round": {f"{i}->{j}": k for (i, j), k in sorted(sent.items())},
        }
    return res


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def json_diff(a, b, path=""):
    if type(a) is not type(b):
        return [(path, a, b)]
    if isinstance(a, dict):
        out = []
        for k in list(a) + [k for k in b if k not in a]:
            p = f"{path}/{k}"
            if k not in b:
                out.append((p, a[k], "<absent>"))
            elif k not in a:
                out.append((p, "<absent>", b[k]))
            else:
                out += json_diff(a[k], b[k], p)
        return out
    if isinstance(a, list):
        if len(a) != len(b):
            return [(path, a, b)]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += json_diff(x, y, f"{path}[{i}]")
        return out
    return [] if a == b else [(path, a, b)]


def decode_steps(eof):
    return math.ceil(2 / eof)


def arrival_list(req):
    arr, n = req["arrival"], req["count"]
    return [arr[i] if i < len(arr) else arr[-1] for i in range(n)]


def describe_arrivals(req):
    times = arrival_list(req)
    groups = []
    for t in times:
        if groups and groups[-1][0] == t:
            groups[-1][1] += 1
        else:
            groups.append([t, 1])

    def fmt(t):
        return f"{t} ns" if t < 1000 else f"{t / MS:g} ms"
    return ", ".join(f"{c} at {fmt(t)}" for t, c in groups)


def build(repo):
    files, manifest = {}, {"sources": {}, "copies": {}, "workloads": {}}
    src_bytes, src_json = {}, {}
    for name, rel in SOURCES.items():
        data = (repo / rel).read_bytes()
        src_bytes[name], src_json[name] = data, json.loads(data)
        manifest["sources"][name] = {"path": rel, "sha256": sha256_bytes(data)}
    for out_name, rel in COPIES:
        data = (repo / rel).read_bytes()
        files[out_name] = data
        manifest["copies"][out_name] = {"source": rel, "sha256": sha256_bytes(data)}
    ref = src_json["S42_21"]
    for name, src, changes, purpose, notes in WORKLOADS:
        if changes is None:
            data = src_bytes[src]
            wl = src_json[src]
        else:
            wl = copy.deepcopy(src_json[src])
            for k, v in changes.items():
                if k not in wl["requests"]:
                    raise SystemExit(f"{name}: the source has no requests.{k}")
                wl["requests"][k] = v
            data = json.dumps(wl, indent=1).encode()
        files[f"{name}.json"] = data
        req = wl["requests"]
        steps = decode_steps(req["eof_chance"])
        manifest["workloads"][name] = {
            "file": f"{name}.json", "source": src, "sha256": sha256_bytes(data),
            "requests": req["count"], "seq_len": req["seq_len"], "eof_chance": req["eof_chance"],
            "decode_steps_per_request": steps, "tokens_per_request": steps + 1,
            "arrivals": describe_arrivals(req),
            "diff_vs_S42_21": [[p, a, b] for p, a, b in json_diff(ref, wl)],
            "purpose": purpose, "notes": notes,
        }
    scheme = (repo / TP_SCHEME).read_bytes()
    manifest["sources"]["9_pd_tp"] = {"path": TP_SCHEME, "sha256": sha256_bytes(scheme),
                                      "use": "communication scheme of the TP templates; not copied"}
    for name, changes, purpose, notes in TP_WORKLOADS:
        wl = copy.deepcopy(ref)
        for k, v in changes.items():
            wl["requests"][k] = v
        wl["model"]["prefill_cores"] = wl["model"]["decode_cores"] = TP_GROUPS
        cores = wl["chips"][0]["cores"]
        for job in ("prefill", "decode"):
            cores[job] = tp_templates(cores[job])
        check = tp_check(ref, wl)
        if manifest.setdefault("tp_split_check", check) != check:
            raise SystemExit(f"{name}: split checks differ between the tensor-parallel workloads")
        data = json.dumps(wl, indent=1).encode()
        files[f"{name}.json"] = data
        req = wl["requests"]
        steps = decode_steps(req["eof_chance"])
        diffs = [[p, a, b] for p, a, b in json_diff(ref, wl) if not p.startswith("/chips")]
        diffs.append(["/chips[0]/cores", "one core per stage", f"{TP} cores per stage"])
        manifest["workloads"][name] = {
            "file": f"{name}.json", "source": "S42_21", "sha256": sha256_bytes(data),
            "requests": req["count"], "seq_len": req["seq_len"], "eof_chance": req["eof_chance"],
            "decode_steps_per_request": steps, "tokens_per_request": steps + 1,
            "arrivals": describe_arrivals(req), "tp_size": TP,
            "cores": {"prefill": f"0-{TP * TP_GROUPS - 1}", "decode": f"{TP * TP_GROUPS}-{2 * TP * TP_GROUPS - 1}"},
            "diff_vs_S42_21": diffs,
            "purpose": purpose, "notes": notes,
        }
    return files, manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="WaferAI-SIM checkout (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output folder (default: %(default)s)")
    ap.add_argument("--check", action="store_true",
                    help="do not write; exit 1 if the folder differs from what the generator writes")
    args = ap.parse_args()

    repo = args.repo.resolve()
    files, manifest = build(repo)
    manifest["generator"] = "ece585/regress/make_workloads.py"
    files["MANIFEST.json"] = (json.dumps(manifest, indent=1) + "\n").encode()

    out = args.out.resolve()
    if args.check:
        bad = []
        for fname, data in files.items():
            p = out / fname
            if not p.is_file() or p.read_bytes() != data:
                bad.append(fname)
        extra = sorted(p.name for p in out.glob("*") if p.name not in files) if out.is_dir() else []
        for f in bad:
            print(f"DIFFERS or missing: {out / f}")
        for f in extra:
            print(f"not written by the generator: {out / f}")
        print("check:", "OK" if not bad else f"{len(bad)} file(s) differ")
        return 1 if bad else 0

    out.mkdir(parents=True, exist_ok=True)
    for fname, data in files.items():
        (out / fname).write_bytes(data)
    print(f"wrote {len(files)} files to {out}")
    for name, w in manifest["workloads"].items():
        print(f"  {name:5s} {w['requests']:3d} requests, eof {w['eof_chance']}, {w['tokens_per_request']} tokens each, "
              f"arrivals: {w['arrivals']}; sha256 {w['sha256'][:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
