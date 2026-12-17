"""Turns results/e2e.csv into tables: tokens per second of gpt-fast with SDPA and
with FlexAttention, and the speedup, by number of generated tokens.

AI-generated (Claude, adapted by Codex). Standard library only.
Usage: python e2e/summarize_e2e_llama31_newtokens.py --results results/llama31_newtokens [--dump]
"""

import argparse
import csv
import json
import os
import statistics
from collections import defaultdict

# Paper, Sec. 6.3 and Fig. 11: Llama 3.1-8B on one H100, FlexAttention over SDPA.
PAPER_AT_16K = 2.04

# Medians of the earlier run (Llama-3.1-8B, 16k context, 256 new tokens), from
# results/e2e_medians.csv of that run: prefill seconds and decoding tokens/s.
# They give the speedup that was predicted for other numbers of new tokens
# before this sweep ran (run 0f3bd8a4-a2c0-49fb-a44f-fd0dd2526088).
EARLIER = {"sdpa": (1.4293516509999336, 122.280303000455),
           "flex": (0.5609361840001839, 151.1263762632383)}


def predicted(new_tokens):
    """Printed speedup expected if prefill time and decoding speed stay as measured earlier."""
    time = {impl: prefill + (new_tokens - 1) / rate for impl, (prefill, rate) in EARLIER.items()}
    return time["sdpa"] / time["flex"]


def report(fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def med(values):
    values = [v for v in values if v == v]
    return statistics.median(values) if values else float("nan")


def fmt(value, digits=2, suffix=""):
    return "n/a" if value != value else f"{value:.{digits}f}{suffix}"


def number(row, field):
    try:
        return float(row[field])
    except (KeyError, ValueError):
        return float("nan")


def load(path):
    groups = defaultdict(list)
    models = []  # in the order they were measured
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["error"] or row["sample"] == "" or int(row["sample"]) < 0:
                continue
            if row["model"] not in models:
                models.append(row["model"])
            groups[(row["model"], row["impl"], int(row["context"]), int(row["new_tokens"]))].append(row)
    return groups, models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--dump", action="store_true")
    args = parser.parse_args()

    path = os.path.join(args.results, "e2e.csv")
    if not os.path.exists(path):
        print("no e2e.csv: nothing was measured")
        return
    groups, models = load(path)

    medians = []
    stats = {}
    for key, rows in sorted(groups.items()):
        model, impl, context, new_tokens = key
        decode = [number(r, "decode_tok_s") for r in rows]
        entry = {
            "model": model, "heads": rows[0]["heads"], "impl": impl, "context": context,
            "new_tokens": new_tokens, "prompt_len": rows[0]["prompt_len"], "samples": len(rows),
            "decode_tok_s": med(decode), "decode_tok_s_min": min(decode), "decode_tok_s_max": max(decode),
            "total_tok_s": med(number(r, "total_tok_s") for r in rows),
            "authors_tok_s": med(number(r, "authors_tok_s") for r in rows),
            "prefill_s": med(number(r, "prefill_s") for r in rows),
            "compile_s": number(rows[0], "compile_s"),
            "peak_mem_gb": number(rows[0], "peak_mem_gb"),
            "compile_prefill": rows[0]["compile_prefill"],
        }
        medians.append(entry)
        stats[key] = entry

    with open(os.path.join(args.results, "e2e_medians.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(medians[0].keys()) if medians else ["model"],
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(medians)

    lines = ["# End-to-end: printed speedup by number of generated tokens", "",
             "gpt-fast with SDPA and with FlexAttention at a fixed context; the prompt fills the context "
             "up to the generated tokens. Medians of the measured samples of one process per row.",
             "`printed` is gpt-fast's own tokens/s (new tokens divided by the time of prefill plus "
             "decoding); `predicted` is what the earlier run's prefill time and decoding speed "
             "(16k context, 256 new tokens) give for that number of new tokens.", ""]
    printed_all = []
    for model in models:
        settings = sorted({(c, n) for m, _, c, n in stats if m == model})
        heads = next(e["heads"] for e in medians if e["model"] == model)
        lines += [f"## {model} ({heads})", "",
                  "| context | new tokens | SDPA printed tok/s | Flex printed tok/s | printed speedup | "
                  "predicted | SDPA prefill s | Flex prefill s | SDPA decode tok/s | Flex decode tok/s | "
                  "decode speedup |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for context, new_tokens in settings:
            sdpa = stats.get((model, "sdpa", context, new_tokens))
            flex = stats.get((model, "flex", context, new_tokens))
            if not sdpa or not flex:
                missing = "SDPA" if not sdpa else "FlexAttention"
                lines.append(f"| {context} | {new_tokens} | {missing} not measured | | | | | | | | |")
                continue
            printed = flex["authors_tok_s"] / sdpa["authors_tok_s"]
            decode = flex["decode_tok_s"] / sdpa["decode_tok_s"]
            guess = predicted(new_tokens) if (model, context) == ("Llama-3.1-8B", 16384) else float("nan")
            note = "" if sdpa["compile_prefill"] == flex["compile_prefill"] == "1" else " (*)"
            lines.append(
                f"| {context} | {new_tokens} | {fmt(sdpa['authors_tok_s'], 1)} | {fmt(flex['authors_tok_s'], 1)} | "
                f"**{fmt(printed, 2, 'x')}**{note} | {fmt(guess, 2, 'x')} | {fmt(sdpa['prefill_s'], 2)} | "
                f"{fmt(flex['prefill_s'], 2)} | {fmt(sdpa['decode_tok_s'], 1)} | {fmt(flex['decode_tok_s'], 1)} | "
                f"{fmt(decode, 2, 'x')} |")
            printed_all.append((new_tokens, printed))
            row = {"config": f"{model} {context // 1024}k, {new_tokens} new", "new_tokens": new_tokens,
                   "printed_speedup": printed, "decode_speedup": decode}
            if guess == guess:
                row["predicted_speedup"] = guess
            report({"row": "by_new_tokens", "m": row})
            report({"row": "claims", "m": {
                "claim": f"{model} at {context // 1024}k context, {new_tokens} new tokens",
                "paper": f"{PAPER_AT_16K:.2f}x at 16k (Llama 3.1-8B, new tokens not stated)",
                "ours": f"{printed:.2f}x printed, {decode:.2f}x decoding"}})
        lines.append("")
    if any(" (*) " in line for line in lines):
        lines += ["(*) one of the two ran without `--compile_prefill`, so its prefill time, and with it the "
                  "printed number, is not like for like.", ""]

    failures = os.path.join(args.results, "e2e_failures.csv")
    if os.path.exists(failures):
        with open(failures, newline="") as f:
            failed = list(csv.DictReader(f))
        if failed:
            lines += ["## Not measured", ""]
            lines += [f"- {r['model']} {r['impl']} at {r['context']} with {r['new_tokens']} new tokens: "
                      f"{r['error']}" for r in failed]
            lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(args.results, "summary_e2e.md"), "w") as f:
        f.write(text)
    print(text, flush=True)
    if printed_all:
        values = [p for _, p in printed_all]
        report({"m": {"printed_speedup_min": min(values), "printed_speedup_max": max(values),
                      "printed_speedup_fewest_tokens": min(printed_all)[1]}})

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
