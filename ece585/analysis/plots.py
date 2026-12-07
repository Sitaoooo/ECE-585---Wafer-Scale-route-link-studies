from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, SymmetricalLogLocator

from metrics import CAUSE_TEXT, CAUSES

BLACK, DARK_GRAY, GRAY, LIGHT_GRAY = "black", "dimgray", "gray", "lightgray"
BLUE, ORANGE, GREEN, PURPLE, PINK = "tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:pink"
DASH = (0, (4, 2))
KNOWN_NAMES = {"base": "base (both off)", "dma": "DMA", "kv": "KV", "both": "DMA + KV"}
PHASE = {"wait": LIGHT_GRAY, "prefill": "darkgray", "admit": PINK, "decode": DARK_GRAY}


def setup_style():
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": DARK_GRAY, "axes.labelcolor": BLACK, "xtick.color": DARK_GRAY, "ytick.color": DARK_GRAY,
        "text.color": BLACK, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200,
        "hatch.linewidth": 0.8, "axes.titlelocation": "left", "axes.titleweight": "bold"})


def assign_styles(meta: dict) -> dict:
    styles, used, spare = {}, set(), [PURPLE, PINK, DARK_GRAY]
    for label, (dma, kv, kv_ni) in meta.items():
        color = BLUE if not kv else (ORANGE if kv_ni == 16384 else GREEN)
        if (color, dma) in used:
            color = spare.pop(0) if spare else DARK_GRAY
        used.add((color, dma))
        name = KNOWN_NAMES.get(label)
        if name is None:
            name = label
            if kv and kv_ni != 16384:
                size = f"{kv_ni >> 20} MiB" if kv_ni % (1 << 20) == 0 else f"{kv_ni >> 10} KiB"
                name = f"{'DMA + ' if dma else ''}KV, {size} buffer"
        styles[label] = {"color": color, "ls": DASH if dma else "-", "hatch": "////" if dma else None,
                         "marker": "s" if kv else "o", "filled": not dma, "name": name}
    return styles


def _save(fig, base):
    fig.savefig(f"{base}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{base}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return [f"{base}.png", f"{base}.pdf"]


def _unit(max_ns):
    return ("ms", 1e6) if max_ns >= 1e6 else (("us", 1e3) if max_ns >= 1e3 else ("ns", 1.0))


def _legend_handles(order, styles, kind="line"):
    hs = []
    for lab in order:
        s = styles[lab]
        if kind == "bar":
            hs.append(Patch(facecolor=s["color"], hatch=s["hatch"], edgecolor="white", label=s["name"]))
        elif kind == "both":
            hs.append(Line2D([], [], color=s["color"], ls=s["ls"], lw=1.4, marker=s["marker"], ms=4.5,
                             mec=s["color"], mfc=s["color"] if s["filled"] else "white", label=s["name"]))
        elif kind == "marker":
            hs.append(Line2D([], [], ls="none", marker=s["marker"], ms=5, mec=s["color"],
                             mfc=s["color"] if s["filled"] else "white", label=s["name"]))
        else:
            hs.append(Line2D([], [], color=s["color"], ls=s["ls"], lw=1.6, label=s["name"]))
    return hs


def _ecdf(ax, values, s, floor=None):
    v = np.sort(np.asarray(pd.Series(values, dtype=float).dropna()))
    if not len(v):
        return False
    if floor is not None:
        v = np.maximum(v, floor)
    y = np.arange(1, len(v) + 1) / len(v)
    ax.step(np.r_[v[0], v], np.r_[0.0, y], where="post", color=s["color"], ls=s["ls"], lw=1.5)
    return True


def _no_data(ax, text):
    ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", color=GRAY)
    ax.set_xticks([])
    ax.set_yticks([])


def _fig(*args, **kw):
    return plt.subplots(*args, layout="constrained", **kw)


def _top_legend(fig, handles, title, ncol):
    leg = fig.legend(handles=handles, loc="outside upper center", ncol=ncol, title=title, title_fontsize=7)
    leg.get_title().set_color(GRAY)


def _plain(v, _=None):
    return f"{v:,.6g}"


def _log_ticks(ax, axis="x"):
    a = ax.xaxis if axis == "x" else ax.yaxis
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    wide = lo > 0 and hi / lo > 1e3
    a.set_major_locator(LogLocator(base=10, subs=(1.0,) if wide else (1.0, 2.0, 5.0)))
    a.set_major_formatter(FuncFormatter(_plain))
    a.set_minor_formatter(NullFormatter())


def _pct(v, _=None):
    p = 100.0 * v
    if p <= 0:
        return "0"
    if p >= 0.01:
        return f"{p:g}%"
    e = int(round(math.log10(p)))
    return f"$10^{{{e}}}$%" if abs(p / 10 ** e - 1) < 1e-6 else f"{p:.1e}%"


def _draw_mesh(ax, d, info, norm, cmap):
    G, P, D = info["grid"], info["n_prefill"], info["n_decode"]
    util = {(int(r), p): u for r, p, u in zip(d["router"], d["port"], d["util"])}
    h, off, gap = 0.21, 0.085, 0.04

    def color(u):
        return cmap(norm(u)) if u > 0 else "white"

    def link(a, b, u):
        if u > 0:
            ax.annotate("", xy=b, xytext=a, zorder=4, arrowprops=dict(
                arrowstyle="-|>,head_length=0.32,head_width=0.16", color=cmap(norm(u)), lw=1.7,
                shrinkA=0, shrinkB=0))
        else:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=LIGHT_GRAY, lw=0.5, zorder=1)

    for r in range(G * G):
        x, y = r % G, r // G
        grp = "prefill" if r < P else ("decode" if r < P + D else "unused")
        ax.add_patch(Rectangle((x - 0.47, y - 0.47), 0.94, 0.94, zorder=0, lw=0.6,
                               facecolor={"decode": "whitesmoke"}.get(grp, "white"),
                               edgecolor=LIGHT_GRAY if grp == "unused" else "none", ls=":" if grp == "unused" else "-"))
        ax.add_patch(Rectangle((x - h, y - h), h, 2 * h, facecolor=color(util.get((r, "CORE_IN"), 0)),
                               edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((x, y - h), h, 2 * h, facecolor=color(util.get((r, "CORE"), 0)),
                               edgecolor="none", zorder=2))
        ax.add_patch(Rectangle((x - h, y - h), 2 * h, 2 * h, fill=False, edgecolor=DARK_GRAY, lw=0.5, zorder=3))
        ax.text(x - 0.45, y + 0.46, str(r), fontsize=4.8, color=DARK_GRAY, ha="left", va="top", zorder=3)
        for port, (dx, dy) in (("E", (1, 0)), ("W", (-1, 0)), ("N", (0, 1)), ("S", (0, -1))):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < G and 0 <= ny < G):
                continue
            ox, oy = {"E": (0, -off), "W": (0, off), "N": (off, 0), "S": (-off, 0)}[port]
            a = (x + dx * (h + gap) + ox, y + dy * (h + gap) + oy)
            b = (nx - dx * (h + gap) + ox, ny - dy * (h + gap) + oy)
            link(a, b, util.get((r, port), 0))
        if x == 0:
            link((-0.78, y - off), (-h - gap, y - off), util.get((r, "HOST_IN"), 0))
            link((-h - gap, y + off), (-0.78, y + off), util.get((r, "HOST"), 0))
    ax.add_patch(Rectangle((-0.98, -0.45), 0.18, G - 0.1, facecolor="whitesmoke", edgecolor=LIGHT_GRAY, lw=0.5))
    ax.text(-0.89, -0.5, "host", fontsize=5.5, color=DARK_GRAY, ha="center", va="top")
    ax.set_xlim(-1.02, G - 0.48)
    ax.set_ylim(-0.75, G - 0.48)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_mesh(links, order, styles, info, base, net="data", scale="log", title=None):
    d = links[links["net"] == net]
    pos = d.loc[d["util"] > 0, "util"]
    if pos.empty:
        return []
    vmax = float(pos.max())
    norm = LogNorm(max(float(pos.min()), vmax / 1e4), vmax) if scale == "log" else Normalize(0.0, vmax)
    cmap = ListedColormap(matplotlib.colormaps["Blues"](np.linspace(0.2, 1.0, 256)))
    n = len(order)
    ncols = min(n, 2 if n <= 4 else 3)
    nrows = math.ceil(n / ncols)
    fig, axes = _fig(nrows, ncols, figsize=(3.1 * ncols + 0.9, 3.25 * nrows + 0.55), squeeze=False)
    if title:
        fig.suptitle(title, x=0.0, ha="left", fontsize=7, color=GRAY)
    for ax, lab in zip(axes.flat, order):
        _draw_mesh(ax, d[d["config"] == lab], info[lab], norm, cmap)
        ax.set_title(styles[lab]["name"], loc="center")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.7, aspect=28, pad=0.01)
    cb.set_label(f"utilization, {net} network\n(busy time / run time" + (", log scale)" if scale == "log" else ")"))
    cb.ax.yaxis.set_major_formatter(FuncFormatter(_pct))
    cb.ax.yaxis.set_minor_formatter(NullFormatter())
    i0 = info[order[0]]
    P, D = i0["n_prefill"], i0["n_decode"]
    hs = [Patch(facecolor="white", edgecolor=DARK_GRAY, lw=0.5, label=f"prefill core (0-{P - 1})"),
          Patch(facecolor="whitesmoke", label=f"decode core ({P}-{P + D - 1})"),
          Line2D([], [], color=LIGHT_GRAY, lw=0.8, label="link without traffic")]
    fig.legend(handles=hs, loc="outside lower center", ncol=3,
               title="Router square: left half = core to router, right half = router to core",
               title_fontsize=6.5)
    return _save(fig, base)


def fig_blocking_rows(brow, order, styles, base, title=None):
    rows = sorted(brow["y"].unique())
    unit, scale = _unit(float(brow[CAUSES].to_numpy().max()) if len(brow) else 0.0)
    fig, axes = _fig(2, 2, figsize=(7.0, 4.8), sharex=True)
    n = len(order)
    w = 0.8 / max(n, 1)
    for ax, cause in zip(axes.flat, CAUSES):
        ax.set_title(CAUSE_TEXT[cause])
        if not (brow[cause] > 0).any():
            _no_data(ax, "no waiting recorded")
            continue
        for i, lab in enumerate(order):
            s = styles[lab]
            v = brow[brow["config"] == lab].set_index("y")[cause].reindex(rows, fill_value=0.0) / scale
            ax.bar(np.asarray(rows) - 0.4 + w * (i + 0.5), v, w * 0.9, color=s["color"], hatch=s["hatch"],
                   edgecolor="white", lw=0)
        ax.set_ylabel(f"waiting time ({unit})")
        ax.set_xticks(rows)
        ax.grid(axis="y", color=LIGHT_GRAY, lw=0.6)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xticks(rows)
        ax.set_xlabel("mesh row y (routers 8y to 8y+7)")
    _top_legend(fig, _legend_handles(order, styles, "bar"), title, min(n, 5))
    return _save(fig, base)


def fig_latency(xf, order, styles, base, title=None):
    recv = "REQUEST sent to last packet received"
    panels = [("handoff_prefill", "latency_ns", "Prefill activation transfers (> 1 packet)", recv),
              ("handoff_decode", "latency_ns", "Decode activation transfers (> 1 packet)", recv),
              ("kv", "latency_ns", "KV parts", "REQUEST sent to last byte in HBM"),
              (None, "ack_wait_ns", "ACK wait, every transfer", "REQUEST sent to ACK received")]
    coll = bool(xf["class"].isin(["collective", "gather"]).any())
    if coll:
        panels.insert(3, ("collective", "latency_ns", "Collectives: input broadcasts and all-reduce steps", recv))
        panels.insert(4, ("gather", "latency_ns", "Gathers (end-of-round synchronization)", recv))
    fig, axes = _fig(3 if coll else 2, 2, figsize=(7.0, 7.4 if coll else 5.0))
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    for ax, (cls, col, head, what) in zip(axes.flat, panels):
        ax.set_title(head)
        drawn = False
        for lab in order:
            d = xf[xf["config"] == lab]
            if cls:
                d = d[d["class"] == cls]
            drawn |= _ecdf(ax, d[col] / 1e3, styles[lab], floor=1e-3)
        if not drawn:
            _no_data(ax, "no such transfer in these runs")
            continue
        ax.set_xscale("log")
        _log_ticks(ax)
        ax.set_xlabel(f"{what} (us, log scale)")
        ax.set_ylabel("fraction of transfers")
        ax.set_ylim(0, 1.02)
        ax.grid(color=LIGHT_GRAY, lw=0.6)
    _top_legend(fig, _legend_handles(order, styles), title, min(len(order), 5))
    return _save(fig, base)


def fig_timeline(rq, order, styles, base, title=None):
    reqs = sorted(rq["req"].unique())
    n = len(order)
    fig, axes = _fig(1, n, figsize=(max(4.0, 1.75 * n + 0.9), max(2.4, min(9.0, 1.3 + 0.07 * len(reqs)))),
                     sharey=True, sharex=True, squeeze=False)
    ms = 1e6
    for ax, lab in zip(axes[0], order):
        d = rq[rq["config"] == lab]
        y = d["req"].to_numpy()
        for (a, b), hgt, color in ((("arrival_ns", "prefill_start_ns"), 0.3, PHASE["wait"]),
                                   (("prefill_start_ns", "token0_ns"), 0.75, PHASE["prefill"]),
                                   (("token0_ns", "admit_ns"), 0.75, PHASE["admit"]),
                                   (("admit_ns", "token1_ns"), 0.75, PHASE["decode"])):
            ok = d[a].notna() & d[b].notna()
            ax.barh(y[ok], (d.loc[ok, b] - d.loc[ok, a]) / ms, left=d.loc[ok, a] / ms, height=hgt, color=color, lw=0)
        k = d.dropna(subset=["kv_all_landed_ns"])
        ax.plot(k["kv_all_landed_ns"] / ms, k["req"], ls="none", marker="^", ms=3.2, mfc=BLACK, mec="white", mew=0.4)
        ax.set_title(styles[lab]["name"])
        ax.set_xlabel("simulated time (ms)")
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("request")
    axes[0, 0].invert_yaxis()
    if len(reqs) <= 16:
        axes[0, 0].set_yticks(reqs)
    hs = [Patch(color=PHASE["wait"], label="waiting for prefill"), Patch(color=PHASE["prefill"], label="prefill"),
          Patch(color=PHASE["admit"], label="token 0 to decode admission"),
          Patch(color=PHASE["decode"], label="admission to token 1")]
    if rq["kv_all_landed_ns"].notna().any():
        hs.append(Line2D([], [], ls="none", marker="^", ms=4, mfc=BLACK, mec="white", label="last KV part in HBM"))
    _top_legend(fig, hs, title, 3)
    return _save(fig, base)


def fig_kv_admission(rq, order, styles, base, title=None):
    kvl = [lab for lab in order if (rq.loc[rq["config"] == lab, "kv_parts"] > 0).any()]
    fig, (a1, a2) = _fig(1, 2, figsize=(7.0, 3.4))
    us = 1e3
    a1.set_title("KV landing and admission, per request")
    if kvl:
        lo, hi = 0.0, 1.0
        for lab in kvl:
            s = styles[lab]
            d = rq[rq["config"] == lab]
            x = (d["kv_all_landed_ns"] - d["token0_ns"]) / us
            y = (d["admit_ns"] - d["token0_ns"]) / us
            a1.scatter(x, y, s=20, marker=s["marker"], facecolors=s["color"] if s["filled"] else "white",
                       edgecolors=s["color"], linewidths=1.0, zorder=3)
            lo, hi = min(lo, np.nanmin(x)), max(hi, np.nanmax(x), np.nanmax(y))
        xs = np.r_[-np.logspace(math.log10(max(-lo, 1.0)), 0, 200), np.linspace(-1, 1, 201),
                   np.logspace(0, math.log10(max(hi, 1.0)), 200)]
        a1.plot(xs, np.maximum(xs, 0), color=GRAY, ls=":", lw=1.0, zorder=2)
        for setter, ax_ in ((a1.set_xscale, a1.xaxis), (a1.set_yscale, a1.yaxis)):
            setter("symlog", linthresh=1.0)
            ax_.set_major_locator(SymmetricalLogLocator(base=10, linthresh=1.0))
            ax_.set_major_formatter(FuncFormatter(_plain))
            ax_.set_minor_formatter(NullFormatter())
        a1.set_xlabel("last KV part in HBM - token 0 (us)")
        a1.set_ylabel("decode admission - token 0 (us)")
        a1.grid(color=LIGHT_GRAY, lw=0.6)
    else:
        _no_data(a1, "no KV transfer in these runs")
    a2.set_title("Decode admission delay")
    drawn = False
    for lab in order:
        drawn |= _ecdf(a2, rq.loc[rq["config"] == lab, "admit_delay_ns"] / us, styles[lab], floor=1e-3)
    if drawn:
        a2.set_xscale("log")
        _log_ticks(a2)
        a2.set_xlabel("admission delay (us, log scale)")
        a2.set_ylabel("fraction of requests")
        a2.set_ylim(0, 1.02)
        a2.grid(color=LIGHT_GRAY, lw=0.6)
    else:
        _no_data(a2, "no admitted request")
    _top_legend(fig, _legend_handles(order, styles, "both") + [
        Line2D([], [], color=GRAY, ls=":", label="earliest possible admission (left)")], title, 3)
    return _save(fig, base)


def fig_token_times(rq, gaps, order, styles, base, title=None):
    fig, axes = _fig(1, 3, figsize=(7.0, 2.8), sharey=True)
    ms = 1e6
    for ax, (data, col, head, xl) in zip(axes, [
            (rq, "ttft_ns", "Time to first token", "token 0 - arrival (ms)"),
            (gaps, "gap_ns", "Time between tokens", "token k - token k-1, all k >= 1 (ms)"),
            (rq, "first_gap_ns", "First gap", "token 1 - token 0 (ms)")]):
        for lab in order:
            _ecdf(ax, data.loc[data["config"] == lab, col] / ms, styles[lab])
        ax.set_title(head)
        ax.set_xlabel(xl)
        ax.grid(color=LIGHT_GRAY, lw=0.6)
    axes[0].set_ylabel("cumulative fraction")
    axes[0].set_ylim(0, 1.02)
    _top_legend(fig, _legend_handles(order, styles), title, min(len(order), 5))
    return _save(fig, base)


def fig_bytes(bk, order, styles, base, title=None):
    kinds = [("DATA_ACT", "activation"), ("DATA_KV", "KV"), ("CONFIG", "CONFIG"), ("S_DATA", "START data")]
    if (bk["kind"] == "DATA_COLL").any():
        kinds.insert(1, ("DATA_COLL", "collective"))
    fig, axes = _fig(1, 2, figsize=(7.0, 2.6), sharey=True)
    n = len(order)
    for ax, (col, head) in zip(axes, [("injected_bytes", "Injected into the mesh"),
                                      ("link_bytes", "Carried over router-to-router links")]):
        for i, lab in enumerate(order):
            s = styles[lab]
            d = bk[(bk["config"] == lab) & (bk["net"] == "data")].set_index("kind")[col]
            v = np.array([d.get(k, 0.0) for k, _ in kinds], dtype=float) / 1e6
            y = np.arange(len(kinds)) + (i - (n - 1) / 2) * 0.14
            ok = v > 0
            ax.scatter(v[ok], y[ok], marker=s["marker"], s=22, facecolors=s["color"] if s["filled"] else "white",
                       edgecolors=s["color"], linewidths=1.0, zorder=3)
        ax.set_xscale("log")
        _log_ticks(ax)
        ax.set_title(head)
        ax.set_xlabel("MB (10^6 bytes, log scale)")
        ax.grid(axis="x", color=LIGHT_GRAY, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(range(len(kinds)))
    axes[0].set_yticklabels([k[1] for k in kinds])
    axes[0].set_ylim(len(kinds) - 0.5, -0.5)
    _top_legend(fig, _legend_handles(order, styles, "marker"), title, min(n, 5))
    return _save(fig, base)
