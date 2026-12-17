"""Turns results/e2e.csv into tables: tokens per second of gpt-fast with SDPA and
with FlexAttention, and the speedup, next to the paper's Fig. 11 range.

AI-generated (Claude). Standard library only.
Usage: python e2e/summarize_e2e.py --results results [--dump]
"""

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict

# Paper, Sec. 6.3 and Fig. 11: Llama 3.1-8B on one H100, FlexAttention over SDPA.
PAPER_RANGE = (1.22, 2.04)
PAPER_AT_16K = 2.04


def report(fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def med(values):
    values = [v for v in values if v == v]
    return statistics.median(values) if values else float("nan")


def fmt(value, digits=2, suffix=""):
    return "n/a" if value != value else f"{value:.{digits}f}{suffix}"


def load(path):
    groups = defaultdict(list)
    compile_rows = {}
    order = []  # models in the order they were measured
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["error"] or row["sample"] == "":
                continue
            if row["model"] not in order:
                order.append(row["model"])
            key = (row["model"], row["impl"], int(row["context"]))
            if int(row["sample"]) < 0:
                compile_rows[key] = row
            else:
                groups[key].append(row)
    return groups, compile_rows, order


def number(row, field):
    try:
        return float(row[field])
    except (KeyError, ValueError):
        return float("nan")


def same_prefix(a, b):
    a, b = a.split(), b.split()
    count = 0
    for x, y in zip(a, b):
        if x != y:
            break
        count += 1
    return count, min(len(a), len(b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--dump", action="store_true")
    args = parser.parse_args()

    path = os.path.join(args.results, "e2e.csv")
    if not os.path.exists(path):
        print("no e2e.csv: nothing was measured")
        return
    groups, compile_rows, models = load(path)

    medians = []
    stats = {}
    for (model, impl, context), rows in sorted(groups.items()):
        decode = [number(r, "decode_tok_s") for r in rows]
        entry = {
            "model": model, "heads": rows[0]["heads"], "impl": impl, "context": context,
            "samples": len(rows),
            "decode_tok_s": med(decode), "decode_tok_s_min": min(decode), "decode_tok_s_max": max(decode),
            "total_tok_s": med(number(r, "total_tok_s") for r in rows),
            "authors_tok_s": med(number(r, "authors_tok_s") for r in rows),
            "prefill_s": med(number(r, "prefill_s") for r in rows),
            "compile_s": number(rows[0], "compile_s"),
            "peak_mem_gb": number(rows[0], "peak_mem_gb"),
            "compile_prefill": rows[0]["compile_prefill"],
        }
        medians.append(entry)
        stats[(model, impl, context)] = entry

    with open(os.path.join(args.results, "e2e_medians.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(medians[0].keys()) if medians else ["model"])
        writer.writeheader()
        writer.writerows(medians)

    lines = ["# End-to-end: gpt-fast with SDPA and with FlexAttention", "",
             "Medians of the measured samples of one process per row; the compilation pass is left out.",
             "`decode` is the token-by-token loop only; `total` is gpt-fast's own number "
             "(new tokens divided by the time of prefill plus decoding).", ""]
    speedups = defaultdict(dict)
    for model in models:
        contexts = sorted({c for m, _, c in stats if m == model})
        heads = next(e["heads"] for e in medians if e["model"] == model)
        lines += [f"## {model} ({heads})", "",
                  "| context | SDPA decode tok/s | Flex decode tok/s | decode speedup | SDPA total tok/s | "
                  "Flex total tok/s | total speedup | SDPA prefill s | Flex prefill s | "
                  "peak memory GB (SDPA / Flex) | same first tokens |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for context in contexts:
            sdpa, flex = stats.get((model, "sdpa", context)), stats.get((model, "flex", context))
            if not sdpa or not flex:
                missing = "SDPA" if not sdpa else "FlexAttention"
                lines.append(f"| {context} | {missing} not measured | | | | | | | | | |")
                continue
            decode_speedup = flex["decode_tok_s"] / sdpa["decode_tok_s"]
            total_speedup = flex["authors_tok_s"] / sdpa["authors_tok_s"]
            speedups[model][context] = (decode_speedup, total_speedup)
            a = compile_rows.get((model, "sdpa", context)) or groups[(model, "sdpa", context)][0]
            b = compile_rows.get((model, "flex", context)) or groups[(model, "flex", context)][0]
            same, of = same_prefix(a["first_tokens"], b["first_tokens"])
            note = "" if sdpa["compile_prefill"] == flex["compile_prefill"] == "1" else " (*)"
            lines.append(
                f"| {context} | {fmt(sdpa['decode_tok_s'], 1)} | {fmt(flex['decode_tok_s'], 1)} | "
                f"**{fmt(decode_speedup, 2, 'x')}** | {fmt(sdpa['authors_tok_s'], 1)} | "
                f"{fmt(flex['authors_tok_s'], 1)} | {fmt(total_speedup, 2, 'x')}{note} | "
                f"{fmt(sdpa['prefill_s'], 2)} | {fmt(flex['prefill_s'], 2)} | "
                f"{fmt(sdpa['peak_mem_gb'], 1)} / {fmt(flex['peak_mem_gb'], 1)} | {same} of {of} |")
            report({"row": "e2e_summary", "m": {
                "config": f"{model} {context // 1024}k", "decode_speedup": decode_speedup,
                "total_speedup": total_speedup, "sdpa_decode_tok_s": sdpa["decode_tok_s"],
                "flex_decode_tok_s": flex["decode_tok_s"]}})
        lines.append("")
    if any(" (*) " in line for line in lines):
        lines += ["(*) one of the two ran without `--compile_prefill`, so its prefill time, and with it the "
                  "total, is not like for like; the decode columns are not affected.", ""]

    lines += ["## Next to the paper", "",
              "| | paper (Llama 3.1-8B, Fig. 11) | this run |", "|---|---|---|"]
    signals = {}
    for model in models:
        if not speedups[model]:
            continue
        decode = [d for d, _ in speedups[model].values()]
        total = [t for _, t in speedups[model].values()]
        contexts = sorted(speedups[model])
        span = f"{contexts[0] // 1024}k to {contexts[-1] // 1024}k"
        lines.append(f"| {model}, decoding loop, {span} | {PAPER_RANGE[0]:.2f}x to {PAPER_RANGE[1]:.2f}x | "
                     f"{min(decode):.2f}x to {max(decode):.2f}x |")
        lines.append(f"| {model}, gpt-fast's printed tokens/s, {span} | same | "
                     f"{min(total):.2f}x to {max(total):.2f}x |")
        if 16384 in speedups[model]:
            lines.append(f"| {model}, at 16k context | {PAPER_AT_16K:.2f}x | "
                         f"{speedups[model][16384][0]:.2f}x decoding, {speedups[model][16384][1]:.2f}x printed |")
        report({"row": "claims", "m": {"claim": f"{model}: FlexAttention over SDPA, decoding, {span}",
                                       "paper": f"{PAPER_RANGE[0]:.2f}x to {PAPER_RANGE[1]:.2f}x (Llama 3.1-8B)",
                                       "ours": f"{min(decode):.2f}x to {max(decode):.2f}x"}})
        if model == models[0]:
            signals = {"e2e_speedup_min": min(decode), "e2e_speedup_max": max(decode),
                       "e2e_total_speedup_min": min(total), "e2e_total_speedup_max": max(total)}
            if 16384 in speedups[model]:
                signals["e2e_speedup_16k"] = speedups[model][16384][0]
                signals["e2e_flex_tok_s_16k"] = stats[(model, "flex", 16384)]["decode_tok_s"]
    lines.append("")

    failures = os.path.join(args.results, "e2e_failures.csv")
    if os.path.exists(failures):
        with open(failures, newline="") as f:
            failed = list(csv.DictReader(f))
        if failed:
            lines += ["## Not measured", ""]
            lines += [f"- {r['model']} {r['impl']} at {r['context']}: {r['error']}" for r in failed]
            lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(args.results, "summary_e2e.md"), "w") as f:
        f.write(text)
    print(text, flush=True)
    if signals:
        report({"m": signals})

    if args.dump:
        for name in ("e2e.csv", "e2e_medians.csv", "e2e_failures.csv", "env_e2e.json", "summary_e2e.md"):
            full = os.path.join(args.results, name)
            if os.path.exists(full):
                print(f"=====BEGIN {name}=====")
                with open(full) as f:
                    print(f.read().rstrip("\n"))
                print(f"=====END {name}=====", flush=True)


if __name__ == "__main__":
    main()
