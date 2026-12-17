"""Static figures for the FlexAttention reproduction.

Regenerate (from this folder or any other):
    uv run --isolated --no-project --with matplotlib --with numpy python make_figures.py
Every measured value is read from ../results/*.csv.
"""

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import offset_copy
from orx_figstyle import (BASELINE, MUTED, PALETTE, WIDE, family, figure,
                          figure_grid, panel_labels, save, use_style)

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"

# The paper's stated speedup ranges (the only literal numbers in this script).
PAPER = {
    "causal_fwd": (1.00, 1.22),
    "causal_bwd": (0.86, 1.05),
    "variants": (0.68, 1.43),
    "masked": (5.49, 8.00),
    "decode": (0.93, 1.45),
    "decode_gqa_alibi": (5.37, 5.37),
}

MHA, GQA = 16, 2  # key/value heads
VARIANT = {
    "noop": "none", "causal": "causal", "alibi": "ALiBi",
    "sliding_window": "sliding\nwindow", "prefix_lm": "prefix\nLM",
    "softcap": "softcap", "document_mask": "document\nmask",
}
_blues = family("blue", 3, lightest=0.65)
BACKEND = {
    "math": ("SDPA math", _blues[0]),
    "efficient": ("SDPA mem-efficient", _blues[1]),
    "cudnn": ("SDPA cuDNN", _blues[2]),
    "fav2": ("FlashAttention-2", PALETTE["orange"]),
    "fakv": ("FlashDecoding", PALETTE["green"]),
    "flex": ("FlexAttention", PALETTE["red"]),
}


def read(name):
    with open(RESULTS / name, newline="") as handle:
        return list(csv.DictReader(handle))


MEDIANS = read("medians.csv")
INDEX = {(r["section"], r["attn_type"], int(r["Hkv"]), int(r["N"]), r["backend"]): r
         for r in MEDIANS}


def value(section, attn, hkv, n, backend, column):
    cell = INDEX.get((section, attn, hkv, n, backend), {}).get(column, "")
    return float(cell) if cell else None


def klen(n):
    return f"{n // 1024}k"


def lengths(section, hkv):
    return sorted({int(r["N"]) for r in MEDIANS
                   if r["section"] == section and int(r["Hkv"]) == hkv})


def grouped(ax, groups, backends, lookup, marker):
    """Grouped bars. `groups` is a list of keys; missing values get a marker."""
    width = 0.86 / len(backends)
    for i, backend in enumerate(backends):
        offset = (i - (len(backends) - 1) / 2) * width
        for x, key in enumerate(groups):
            y = lookup(key, backend)
            if y is not None:
                ax.bar(x + offset, y, width, color=BACKEND[backend][1],
                       edgecolor="black", linewidth=0.3)
                continue
            if marker(key, backend) == "OOM":
                ax.annotate("OOM", xy=(x + offset, 0), xytext=(0, 1.5),
                            textcoords="offset points", ha="center", va="bottom",
                            rotation=90, fontsize=5.2)
            else:
                ax.plot(x + offset, 0, marker="x", color="black", markersize=3.6,
                        markeredgewidth=0.8, linestyle="none", clip_on=False,
                        transform=offset_copy(ax.transData, fig=ax.figure,
                                              y=3.5, units="points"))
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.tick_params(axis="x", length=0)


def legend(fig, backends, extra=()):
    handles = [Patch(facecolor=BACKEND[b][1], edgecolor="black", linewidth=0.3,
                     label=BACKEND[b][0]) for b in backends]
    handles += [Line2D([], [], linestyle="none", color="black", marker=m,
                       markersize=4, label=text) for m, text in extra]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles),
               handletextpad=0.5, columnspacing=1.0)


def write(fig, name):
    save(fig, str(HERE / name), formats=("svg", "pdf", "png"))


def oom_marker(attn, backend):
    # SDPA math ran out of memory, except for softcap and document mask, which
    # plain SDPA cannot run (see results/run.log).
    if backend == "math" and attn not in ("softcap", "document_mask"):
        return "OOM"
    return "x"


def panel_title(ax, letter, text):
    ax.annotate(f"({letter}) {text}", xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 3), textcoords="offset points", ha="left",
                va="bottom", fontsize=8, fontweight="bold")


PANELS = [("MHA forward", MHA, "fwd"), ("GQA forward", GQA, "fwd"),
          ("MHA backward", MHA, "bwd"), ("GQA backward", GQA, "bwd")]
FIG7_BACKENDS = ["math", "efficient", "cudnn", "fav2", "flex"]
MISSING_KEY = "× = not supported by that kernel"


def fig7_causal():
    fig, axes = figure_grid(1, 4, width=WIDE, ratio=0.42, sharey=True)
    ns = lengths("fig7_top", MHA)
    for ax, letter, (title, hkv, way) in zip(axes, "abcd", PANELS):
        grouped(
            ax, ns, FIG7_BACKENDS,
            lambda n, b: value("fig7_top", "causal", hkv, n, b, f"{way}_tflops"),
            lambda n, b: oom_marker("causal", b),
        )
        ax.set_xticks(range(len(ns)), [klen(n) for n in ns])
        ax.set_xlabel("Sequence length")
        panel_title(ax, letter, title)
    axes[0].set_ylabel("Speed (TFLOPS)")
    legend(fig, FIG7_BACKENDS)
    fig.text(0.995, 0.995, f"OOM = out of GPU memory;  {MISSING_KEY}",
             ha="right", va="top", fontsize=6.5)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.95))
    write(fig, "fig7_causal_seqlen")


def fig7_variants():
    # 2 x 2 (forward above backward) so that seven groups stay legible.
    fig, axes = figure_grid(2, 2, width=WIDE, ratio=0.66, sharey=True)
    attns = list(VARIANT)
    for ax, letter, (title, hkv, way) in zip(axes.ravel(), "abcd", PANELS):
        grouped(
            ax, attns, FIG7_BACKENDS,
            lambda a, b: value("fig7_bottom", a, hkv, 16384, b, f"{way}_tflops"),
            oom_marker,
        )
        ax.set_xticks(range(len(attns)), [VARIANT[a] for a in attns])
        ax.tick_params(axis="x", labelsize=6.5)
        panel_title(ax, letter, title)
    for ax in axes[:, 0]:
        ax.set_ylabel("Speed (TFLOPS)")
    for ax in axes[1]:
        ax.set_xlabel("Attention variant (16k tokens)")
    legend(fig, FIG7_BACKENDS)
    fig.text(0.995, 0.997, f"OOM = out of GPU memory;  {MISSING_KEY}",
             ha="right", va="top", fontsize=6.5)
    fig.get_layout_engine().set(rect=(0, 0, 1, 0.965))
    write(fig, "fig7_variants_16k")


def fig8():
    fig, axes = figure_grid(1, 4, width=WIDE, ratio=0.43, sharey=True,
                            width_ratios=[4, 5, 4.4, 4.4])
    left = ["math", "fakv", "flex"]
    right = ["math", "efficient", "fakv", "flex"]
    for ax, letter, hkv, name in zip(axes[:2], "ab", (MHA, GQA), ("MHA", "GQA")):
        ns = lengths("fig8_left", hkv)
        grouped(ax, ns, left,
                lambda n, b: value("fig8_left", "noop", hkv, n, b, "mem_bw_tbs"),
                lambda n, b: "x")
        ax.set_xticks(range(len(ns)), [klen(n) for n in ns])
        ax.set_xlabel("Key/value length")
        panel_title(ax, letter, f"{name}, by length")
    attns = ["noop", "causal", "alibi", "softcap"]
    for ax, letter, hkv, name in zip(axes[2:], "cd", (MHA, GQA), ("MHA", "GQA")):
        grouped(ax, attns, right,
                lambda a, b: value("fig8_right", a, hkv, 16384, b, "mem_bw_tbs"),
                lambda a, b: "x")
        ax.set_xticks(range(len(attns)), [VARIANT[a] for a in attns])
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlabel("Variant (16k cache)")
        panel_title(ax, letter, f"{name}, by variant")
    axes[0].set_ylabel("Memory throughput (TB/s)")
    legend(fig, right, extra=[("x", "not supported")])
    write(fig, "fig8_decoding")


def fig12():
    times = defaultdict(list)
    for r in read("paged.csv"):
        key = (r["setting"], r["attn_type"], int(r["page_size"]), int(r["max_seq_len"]))
        times[key].append((float(r["non_paged_ms"]), float(r["paged_ms"])))
    names = {"noop": "none", "causal": "causal", "rel": "relative bias",
             "head_bias": "head bias"}
    colors = dict(zip(names, (PALETTE["blue"], PALETTE["orange"],
                              PALETTE["green"], PALETTE["purple"])))
    mpl.rcParams["hatch.linewidth"] = 0.5
    fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.43, sharey=True,
                            width_ratios=[5, 3])
    sweeps = [("change_max_seq_len", 3, "Max sequence length (tokens)",
               "page size 128"),
              ("change_page_size", 2, "Page size (tokens)",
               "max sequence length 8k")]
    for ax, letter, (setting, position, xlabel, title) in zip(axes, "ab", sweeps):
        xs = sorted({k[position] for k in times if k[0] == setting})
        width = 0.9 / (2 * len(names))
        for i, attn in enumerate(names):
            for x, level in enumerate(xs):
                runs = next(v for k, v in times.items()
                            if k[0] == setting and k[1] == attn and k[position] == level)
                for j in range(2):  # 0 = non-paged, 1 = paged
                    offset = (2 * i + j - (2 * len(names) - 1) / 2) * width
                    ax.bar(x + offset, statistics.median(run[j] for run in runs),
                           width, color="white" if j else colors[attn],
                           edgecolor=colors[attn] if j else "black",
                           hatch="//////" if j else None,
                           linewidth=0.7 if j else 0.3)
        ax.set_xticks(range(len(xs)), [klen(v) if position == 3 else str(v) for v in xs])
        ax.set_xlim(-0.55, len(xs) - 0.45)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(xlabel)
        panel_title(ax, letter, title)
    axes[0].set_ylabel("Latency (ms)")
    handles = [Patch(facecolor=colors[a], edgecolor="black", linewidth=0.3,
                     label=names[a]) for a in names]
    handles += [
        Patch(facecolor=BASELINE, edgecolor="black", linewidth=0.3, label="solid: non-paged"),
        Patch(facecolor="white", edgecolor=BASELINE, hatch="//////", label="hatched: paged"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=6)
    write(fig, "fig12_paged")


def speedups(sections, backend, columns, keep=lambda r: True):
    return [float(r[f"{c}_speedup_flex_over_backend"])
            for r in MEDIANS for c in columns
            if r["section"] in sections and r["backend"] == backend
            and r[f"{c}_speedup_flex_over_backend"] and keep(r)]


def claims():
    decode = ("fig8_left", "fig8_right")

    def gqa_alibi(r):
        return r["attn_type"] == "alibi" and int(r["Hkv"]) == GQA

    rows = [
        ("Causal, forward,\nvs FlashAttention-2", "causal_fwd",
         speedups(("fig7_top",), "fav2", ["fwd"])),
        ("Causal, backward,\nvs FlashAttention-2", "causal_bwd",
         speedups(("fig7_top",), "fav2", ["bwd"])),
        ("7 variants,\nvs FlashAttention-2", "variants",
         speedups(("fig7_bottom",), "fav2", ["fwd", "bwd"])),
        ("ALiBi and prefix LM, vs\nmasked SDPA mem-efficient", "masked",
         speedups(("fig7_bottom",), "efficient", ["fwd", "bwd"],
                  lambda r: r["attn_type"] in ("alibi", "prefix_lm"))),
        ("Decoding,\nvs FlashDecoding", "decode",
         speedups(decode, "fakv", ["fwd"], lambda r: not gqa_alibi(r))),
        ("Decoding, GQA + ALiBi,\nvs FlashDecoding", "decode_gqa_alibi",
         speedups(decode, "fakv", ["fwd"], gqa_alibi)),
    ]
    ours_color = BACKEND["flex"][1]
    fig, ax = figure(width=WIDE, ratio=0.46)
    ax.axvline(1, color="black", linewidth=0.8, linestyle="--", zorder=1)
    for y, (label, key, values) in enumerate(rows):
        lo, hi = min(values), max(values)
        plo, phi = PAPER[key]
        single = lo == hi
        if single:
            ax.plot(plo, y, "D", color=MUTED, markeredgecolor=BASELINE,
                    markersize=11, zorder=2)
            ax.plot(lo, y, "o", color=ours_color, markersize=5, zorder=3)
            text = f"paper {plo:.2f}×   |   ours {lo:.2f}×"
        else:
            ax.plot([plo, phi], [y, y], color=MUTED, linewidth=11,
                    solid_capstyle="butt", zorder=2)
            ax.plot([lo, hi], [y, y], color=ours_color, linewidth=3,
                    marker="|", markersize=9, markeredgewidth=1.4,
                    solid_capstyle="butt", zorder=3)
            text = f"paper {plo:.2f}–{phi:.2f}×   |   ours {lo:.2f}–{hi:.2f}×"
        ax.annotate(text, xy=(1.015, y), xycoords=("axes fraction", "data"),
                    ha="left", va="center", fontsize=7, annotation_clip=False)
        print(f"{key}: ours {lo:.3f}-{hi:.3f} (n={len(values)})")
    ax.set_xscale("log")
    ax.set_xlim(0.6, 10)
    ticks = [0.7, 1, 1.5, 2, 3, 5, 8]
    ax.set_xticks(ticks, [f"{t:g}×" for t in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("FlexAttention speedup over baseline (log scale; right of 1× = FlexAttention faster)")
    fig.legend(handles=[
        Line2D([], [], color=MUTED, linewidth=8, label="paper's stated range"),
        Line2D([], [], color=ours_color, linewidth=3, marker="|", markersize=8,
               label="this reproduction (min to max)"),
    ], loc="outside upper center", ncol=2)
    write(fig, "claims_vs_paper")


def fig11_e2e():
    rows = {(r["model"], r["impl"], int(r["context"])): r for r in read("e2e_medians.csv")}
    models = [("Mistral-7B", "GQA 32/8"), ("CodeLlama-7B", "MHA 32/32")]
    metrics = [("decode_tok_s", "decoding only", "Decoding only (tokens/s)"),
               ("authors_tok_s", "with prefill", "With prefill (tokens/s)")]
    impls = {"sdpa": ("SDPA", BACKEND["cudnn"][1], "o"),
             "flex": ("FlexAttention", BACKEND["flex"][1], "s")}
    contexts = sorted({k[2] for k in rows})
    xs = range(len(contexts))
    fig, axes = figure_grid(2, 2, width=WIDE, ratio=0.66, sharey="row", sharex=True)
    letters = iter("abcd")
    for row, (column, metric, ylabel) in enumerate(metrics):
        for col, (model, heads) in enumerate(models):
            ax = axes[row, col]
            values = {i: [float(rows[model, i, n][column]) for n in contexts] for i in impls}
            # With prefill, a point whose prefill ran uncompiled is not like for like.
            odd = [column == "authors_tok_s" and not int(rows[model, "flex", n]["compile_prefill"])
                   for n in contexts]
            for impl, (_, color, shape) in impls.items():
                y = values[impl]
                hollow = [impl == "flex" and flag for flag in odd]
                for x in range(len(contexts) - 1):
                    ax.plot([x, x + 1], y[x:x + 2], color=color,
                            linestyle=":" if hollow[x] or hollow[x + 1] else "-")
                for x in xs:
                    # The larger SDPA circle stays visible where the two values coincide.
                    ax.plot(x, y[x], shape, color=color, markersize=6 if impl == "sdpa" else 4,
                            markerfacecolor="white" if hollow[x] else color,
                            markeredgewidth=1.1, zorder=3)
            for x, n in enumerate(contexts):
                flex, sdpa = values["flex"][x], values["sdpa"][x]
                if odd[x]:
                    ax.annotate(f"{klen(n)}: prefill not compiled", xy=(x, flex),
                                xytext=(0, -9), textcoords="offset points",
                                ha="center", va="top", fontsize=7)
                    continue
                # Above the higher of the two markers, so it never sits on one.
                ax.annotate(f"{flex / sdpa:.2f}x", xy=(x, max(flex, sdpa)), xytext=(0, 5),
                            textcoords="offset points", ha="center", va="bottom",
                            fontsize=7.5, fontweight="bold", color=BACKEND["flex"][1])
                print(f"fig11 {model} {column} {klen(n)}: {flex / sdpa:.2f}x")
            ax.set_xticks(xs, [klen(n) for n in contexts])
            ax.set_xlim(-0.4, len(contexts) - 0.6)
            ax.set_ylim(0, 1.17 * max(float(r[column]) for r in rows.values()))
            panel_title(ax, next(letters), f"{model} ({heads}), {metric}")
        axes[row, 0].set_ylabel(ylabel)
    for ax in axes[1]:
        ax.set_xlabel("Context length (tokens)")
    fig.legend(handles=[Line2D([], [], color=c, marker=m, markersize=6 if label == "SDPA" else 4, label=label)
                        for label, c, m in impls.values()],
               loc="outside lower center", ncol=2)
    write(fig, "fig11_e2e_gptfast")


def fig11b_new_tokens():
    rows = {(r["impl"], int(r["new_tokens"])): r for r in read("newtokens/e2e_medians.csv")}
    ns = sorted({n for _, n in rows})

    def ratio(n, column):
        return float(rows["flex", n][column]) / float(rows["sdpa", n][column])

    printed = [ratio(n, "authors_tok_s") for n in ns]
    decode = [ratio(n, "decode_tok_s") for n in ns]
    # One reference line stands for all four settings, so they must agree.
    assert len({f"{d:.2f}" for d in decode}) == 1, decode
    loop = float(np.median(decode))

    # The prediction uses only the first run's 16k medians (e2e_medians.csv).
    first = {r["impl"]: r for r in read("e2e_medians.csv")
             if r["model"] == "Mistral-7B" and r["context"] == "16384"}

    def seconds(impl, n):
        return float(first[impl]["prefill_s"]) + (n - 1) / float(first[impl]["decode_tok_s"])

    color = BACKEND["flex"][1]
    fig, ax = figure(width=WIDE, ratio=0.52)
    grid = np.geomspace(ns[0], ns[-1], 300)
    (curve,) = ax.plot(grid, seconds("sdpa", grid) / seconds("flex", grid),
                       color=BASELINE, linewidth=0.9,
                       label="Predicted from the first run's prefill time and decoding speed")
    (points,) = ax.plot(ns, printed, "s", color=color, markersize=5.5, zorder=3,
                        label="Measured: FlexAttention / SDPA")
    for n, y in zip(ns, printed):
        first_point = n == ns[0]  # below the marker there: the curve runs to its right
        ax.annotate(f"{y:.2f}x", xy=(n, y), xytext=(0, -6) if first_point else (6, 1),
                    textcoords="offset points", ha="center" if first_point else "left",
                    va="top" if first_point else "bottom",
                    fontsize=8, fontweight="bold", color=color)
    ax.axhline(2.04, color="black", linewidth=0.9, linestyle="--")
    ax.axhline(loop, color=color, linewidth=0.7)
    for y, x, ha, text in (
            (2.04, 1, "right", "Paper: 2.04x (Llama 3.1-8B, generation length not stated)"),
            (loop, 0, "left", f"Decoding loop alone: {loop:.2f}x")):
        ax.annotate(text, xy=(x, y), xycoords=("axes fraction", "data"), xytext=(4 if x == 0 else 0, 2.5),
                    textcoords="offset points", ha=ha, va="bottom", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlim(ns[0] / 1.15, ns[-1] * 1.3)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_ylim(1.0, 2.2)
    ax.set_xlabel("Generated tokens (log scale)")
    ax.set_ylabel("Printed speedup, FlexAttention / SDPA")
    fig.legend(handles=[points, curve], loc="outside lower center", ncol=2)
    for n, y, d in zip(ns, printed, decode):
        print(f"fig11b n={n}: measured {y:.4f}, predicted "
              f"{seconds('sdpa', n) / seconds('flex', n):.4f}, decode {d:.4f}")
    write(fig, "fig11b_new_tokens")


def main():
    use_style()
    mpl.rcParams["savefig.dpi"] = 300  # PNG copies for slides
    fig7_causal()
    fig7_variants()
    fig8()
    fig12()
    claims()
    fig11_e2e()
    fig11b_new_tokens()


if __name__ == "__main__":
    main()
