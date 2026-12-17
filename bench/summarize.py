"""Turns the measurements into tables and compares them with the paper's stated ranges.

AI-generated (Claude). Standard library only, so it also runs on a laptop:
    python3 bench/summarize.py --results results
A speedup is (baseline time) / (FlexAttention time), each the median of the repeats.
It writes summary.md and medians.csv next to the measurements.
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict

# Ranges quoted from Section 6.2 and 6.4 of the paper (arXiv 2412.05496v1).
PAPER = {
    "causal_fwd_vs_fa2": "1.00x-1.22x",
    "causal_bwd_vs_fa2": "0.86x-1.05x",
    "variants_vs_fa2": "0.68x-1.43x",
    "vs_masked_sdpa": "5.49x-8.00x",
    "vs_masked_sdpa_cudnn": "5.49x-8.00x (the paper gives one range for all masked SDPA kernels)",
    "vs_masked_sdpa_window": "5.49x-8.00x (same range; see README)",
    "decode_vs_fakv": "0.93x-1.45x",
    "decode_gqa_alibi_vs_fakv": "5.37x",
    "paged_overhead_pct": "<1% on average",
}
MASKED_VARIANTS = ("alibi", "sliding_window", "prefix_lm")  # SDPA needs an itemized mask (Table 1)


def finite(x) -> bool:
    return isinstance(x, float) and math.isfinite(x)


def to_float(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float("nan")


def median(values) -> float:
    values = [v for v in values if finite(v)]
    return statistics.median(values) if values else float("nan")


def decoding_bandwidth(row) -> float:
    """Memory throughput (TB/s) of decoding one query token, from the bytes it must read and write.

    score_mod.py v2.8.0 reports a block-mask sparsity of -127 or -64 when the query is a
    single token (see the sparsity column of raw.csv), which inflates the TB/s it prints
    128-fold. This recomputes it with the script's own formula and the real fraction of
    the key/value cache that is read: all of it without a mask, and positions 0..N/2 with
    a causal mask, because the benchmark places the query token at position N/2.
    """
    B, Hq, Hkv, N, D = (int(row[k]) for k in ("B", "Hq", "Hkv", "N", "D"))
    time_us = to_float(row["fwd_us"])
    if not finite(time_us) or time_us <= 0:
        return float("nan")
    bytes_per_value = 2  # bfloat16
    read_fraction = 1.0 if row["attn_type"] == "noop" else (N // 2 + 1) / N
    query_and_output = 2 * B * Hq * D * bytes_per_value
    keys_and_values = 2 * B * Hkv * N * D * bytes_per_value * read_fraction
    return (query_and_output + keys_and_values) / 1e12 / (time_us / 1e6)


def load_kernels(path):
    """{(section, attn_type, Hq, Hkv, N): {backend: {"fwd_us": ..., "mem_bw_tbs": ..., ...}}}"""
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            config = (row["section"], row["attn_type"], int(row["Hq"]), int(row["Hkv"]), int(row["N"]))
            decoding = row["M"] == "1"
            for field in ("fwd_us", "bwd_us", "fwd_tflops", "bwd_tflops", "mem_bw_tbs"):
                value = to_float(row[field])
                if decoding and field == "mem_bw_tbs":
                    value = decoding_bandwidth(row)
                elif decoding and field == "fwd_tflops":
                    value = float("nan")  # derived from the same sparsity; not used for decoding
                samples[config][row["backend"]][field].append(value)
    table = {}
    for config, backends in samples.items():
        table[config] = {}
        for backend, fields in backends.items():
            entry = {name: median(values) for name, values in fields.items()}
            good = [v for v in fields["fwd_us"] if finite(v)]
            entry["repeats"] = len(good)
            entry["fwd_spread_pct"] = (
                (max(good) - min(good)) / statistics.median(good) * 100 if len(good) > 1 else float("nan")
            )
            table[config][backend] = entry
    return table


def speedup(table, config, backend, direction):
    flex = table[config].get("flex", {}).get(f"{direction}_us", float("nan"))
    base = table[config].get(backend, {}).get(f"{direction}_us", float("nan"))
    return base / flex if finite(flex) and finite(base) and flex > 0 else float("nan")


def span(values):
    values = [v for v in values if finite(v)]
    return (min(values), max(values), len(values)) if values else (float("nan"), float("nan"), 0)


def show(x, digits=2, suffix="") -> str:
    return f"{x:.{digits}f}{suffix}" if finite(x) else "n/a"


def config_label(config) -> str:
    _, attn_type, hq, hkv, n = config
    return f"{attn_type}, {round(n / 1024)}k, {'MHA' if hq == hkv else 'GQA'} (Hq={hq}, Hkv={hkv})"


def markdown(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def kernel_tables(table, out):
    sections = sorted({c[0] for c in table})
    for section in sections:
        configs = sorted((c for c in table if c[0] == section), key=lambda c: (c[2] != c[3], c[1], c[4]))
        backends = ["flex"] + sorted({b for c in configs for b in table[c]} - {"flex"})
        decoding = section.startswith("fig8")
        out.append(f"\n### {section}: median over repeats\n")
        if decoding:
            headers = ["config"] + [f"{b} TB/s" for b in backends] + [f"flex / {b}" for b in backends[1:]]
        else:
            headers = (["config"] + [f"{b} fwd TFLOPS" for b in backends] + [f"{b} bwd TFLOPS" for b in backends]
                       + [f"fwd flex / {b}" for b in backends[1:]] + [f"bwd flex / {b}" for b in backends[1:]])
        rows = []
        for config in configs:
            entry = table[config]
            row = [config_label(config)]
            if decoding:
                row += [show(entry.get(b, {}).get("mem_bw_tbs", float("nan")), 3) for b in backends]
                row += [show(speedup(table, config, b, "fwd"), 2, "x") for b in backends[1:]]
            else:
                row += [show(entry.get(b, {}).get("fwd_tflops", float("nan")), 1) for b in backends]
                row += [show(entry.get(b, {}).get("bwd_tflops", float("nan")), 1) for b in backends]
                row += [show(speedup(table, config, b, "fwd"), 2, "x") for b in backends[1:]]
                row += [show(speedup(table, config, b, "bwd"), 2, "x") for b in backends[1:]]
            rows.append(row)
        out.append(markdown(headers, rows))
    spreads = [e["fwd_spread_pct"] for c in table for b, e in table[c].items() if b == "flex"]
    spreads = [s for s in spreads if finite(s)]
    if spreads:
        out.append(f"\nRun-to-run spread of FlexAttention forward time, (max - min) / median over repeats: "
                   f"median {statistics.median(spreads):.1f}%, worst {max(spreads):.1f}%.")


def claims(table, paged_rows):
    """Each paper claim with the range measured here: (key, description, paper, ours, signals)."""
    found = []

    def add(key, description, values, single=False):
        low, high, count = span(values)
        if single:
            ours = show(low, 2, "x") if count else "not measured"
            signals = {key: low} if count else {}
        else:
            ours = f"{show(low, 2, 'x')}-{show(high, 2, 'x')} ({count} configs)" if count else "not measured"
            signals = {f"{key}_min": low, f"{key}_max": high} if count else {}
        found.append((key, description, PAPER[key], ours, signals))

    top = [c for c in table if c[0] == "fig7_top"]
    bottom = [c for c in table if c[0] == "fig7_bottom"]
    decode = [c for c in table if c[0] in ("fig8_left", "fig8_right")]
    add("causal_fwd_vs_fa2", "Causal mask, forward, FlexAttention vs FlashAttention-2 (1k-64k tokens)",
        [speedup(table, c, "fav2", "fwd") for c in top])
    add("causal_bwd_vs_fa2", "Causal mask, backward, FlexAttention vs FlashAttention-2 (1k-64k tokens)",
        [speedup(table, c, "fav2", "bwd") for c in top])
    add("variants_vs_fa2", "Variants FlashAttention-2 supports, forward and backward, 16k tokens",
        [speedup(table, c, "fav2", d) for c in bottom for d in ("fwd", "bwd")])
    dense_masked = [c for c in bottom if c[1] in ("alibi", "prefix_lm")]
    windowed = [c for c in bottom if c[1] == "sliding_window"]
    add("vs_masked_sdpa", "alibi and prefix LM, forward and backward, vs SDPA memory-efficient with an itemized mask",
        [speedup(table, c, "efficient", d) for c in dense_masked for d in ("fwd", "bwd")])
    add("vs_masked_sdpa_cudnn", "alibi and prefix LM, forward and backward, vs SDPA cuDNN with an itemized mask",
        [speedup(table, c, "cudnn", d) for c in dense_masked for d in ("fwd", "bwd")])
    add("vs_masked_sdpa_window", "sliding window (512 of 16k tokens), forward and backward, vs SDPA with an itemized mask",
        [speedup(table, c, b, d) for c in windowed for b in ("efficient", "cudnn") for d in ("fwd", "bwd")])
    outlier = [c for c in decode if c[1] == "alibi" and c[2] != c[3]]
    add("decode_vs_fakv", "Decoding one token, FlexAttention vs FlashDecoding (GQA + alibi excluded)",
        [speedup(table, c, "fakv", "fwd") for c in decode if c not in outlier])
    add("decode_gqa_alibi_vs_fakv", "Decoding one token, GQA + alibi, FlexAttention vs FlashDecoding",
        [speedup(table, c, "fakv", "fwd") for c in outlier], single=True)

    overheads = [to_float(r["overhead_pct"]) for r in paged_rows]
    overheads = [o for o in overheads if finite(o)]
    if overheads:
        mean = statistics.fmean(overheads)
        ours = (f"{mean:+.2f}% mean, {min(overheads):+.2f}% to {max(overheads):+.2f}% "
                f"({len(overheads)} measurements)")
        signals = {"paged_overhead_pct": mean}
    else:
        ours, signals = "not measured", {}
    found.append(("paged_overhead_pct", "Paged attention latency overhead over non-paged FlexAttention",
                  PAPER["paged_overhead_pct"], ours, signals))
    return found


def paged_table(paged_rows, out):
    groups = defaultdict(list)
    for r in paged_rows:
        groups[(r["setting"], r["attn_type"], int(r["page_size"]), int(r["max_seq_len"]))].append(r)
    rows = []
    for (setting, attn_type, page_size, seq_len), items in sorted(groups.items()):
        rows.append([setting, attn_type, page_size, seq_len,
                     show(median([to_float(i["non_paged_ms"]) for i in items]), 4),
                     show(median([to_float(i["paged_ms"]) for i in items]), 4),
                     show(median([to_float(i["overhead_pct"]) for i in items]), 2, "%"), len(items)])
    out.append("\n### fig12_paged: median over repeats (batch 32, 16 heads, head dim 64)\n")
    out.append(markdown(["sweep", "variant", "page size", "max seq len", "non-paged ms", "paged ms",
                         "overhead", "repeats"], rows))


def read_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--dump", action="store_true", help="also print the CSV files, for copying out of a log")
    args = parser.parse_args()

    raw = os.path.join(args.results, "raw.csv")
    if not os.path.exists(raw):
        sys.exit(f"{raw} does not exist: no kernel benchmark finished")
    table = load_kernels(raw)
    paged_rows = read_rows(os.path.join(args.results, "paged.csv"))
    numeric_rows = read_rows(os.path.join(args.results, "numeric.csv"))

    out = ["# FlexAttention reproduction: results\n"]
    env_path = os.path.join(args.results, "env.json")
    if os.path.exists(env_path):
        with open(env_path) as f:
            out.append("Environment: `" + json.dumps(json.load(f)) + "`\n")

    found = claims(table, paged_rows)
    out.append("## Paper's claims next to this reproduction\n")
    out.append(markdown(["claim", "paper", "this reproduction"], [[d, p, o] for _, d, p, o, _ in found]))
    out.append("\n## Measurements")
    kernel_tables(table, out)
    if paged_rows:
        paged_table(paged_rows, out)
    if numeric_rows:
        out.append("\n### fig9_numeric: RMSE against a float64 reference\n")
        out.append(markdown(["variant", "dtype", "implementation", "RMSE"],
                            [[r["attn_type"], r["dtype"], r["implementation"],
                              f"{to_float(r['rmse']):.3e}" if finite(to_float(r["rmse"])) else "n/a"]
                             for r in numeric_rows]))

    failures = [(c, b) for c in table for b, e in table[c].items() if not finite(e["fwd_us"])]
    if failures:
        out.append("\n### Not measured (out of memory, unsupported by that baseline, or failed)\n")
        out.append("\n".join(f"- {config_label(c)} [{c[0]}]: {b}" for c, b in sorted(failures)))

    with open(os.path.join(args.results, "medians.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "attn_type", "Hq", "Hkv", "N", "backend", "repeats", "fwd_us", "bwd_us",
                         "fwd_tflops", "bwd_tflops", "mem_bw_tbs", "fwd_speedup_flex_over_backend",
                         "bwd_speedup_flex_over_backend"])
        for config in sorted(table):
            for backend, entry in sorted(table[config].items()):
                writer.writerow(list(config) + [backend, entry["repeats"]] + [
                    "" if not finite(v) else repr(v) for v in (
                        entry["fwd_us"], entry["bwd_us"], entry["fwd_tflops"], entry["bwd_tflops"],
                        entry["mem_bw_tbs"],
                        speedup(table, config, backend, "fwd") if backend != "flex" else float("nan"),
                        speedup(table, config, backend, "bwd") if backend != "flex" else float("nan"))])

    text = "\n".join(out) + "\n"
    with open(os.path.join(args.results, "summary.md"), "w") as f:
        f.write(text)
    print(text, flush=True)

    signals = {}
    for key, description, paper, ours, sig in found:
        signals.update(sig)
        print("::orx:: " + json.dumps({"row": "claims", "m": {"claim": key, "paper": paper, "ours": ours}}))
    flex_top = [table[c]["flex"]["fwd_tflops"] for c in table if c[0] == "fig7_top" and "flex" in table[c]]
    flex_top = [v for v in flex_top if finite(v)]
    if flex_top:
        signals["flex_causal_fwd_tflops_max"] = max(flex_top)
    if signals:
        print("::orx:: " + json.dumps({"m": {k: round(v, 4) for k, v in signals.items()}}), flush=True)

    if args.dump:
        for name in ("raw.csv", "paged.csv", "numeric.csv", "env.json"):
            path = os.path.join(args.results, name)
            if os.path.exists(path):
                print(f"=====BEGIN {name}=====")
                with open(path) as f:
                    sys.stdout.write(f.read())
                print(f"=====END {name}=====", flush=True)

    if not flex_top:
        sys.exit("FlexAttention produced no forward timing in fig7_top: the reproduction failed")


if __name__ == "__main__":
    main()
