"""Runs one section of the suite once and appends one CSV row per (config, backend).

AI-generated (Claude). The measuring itself is the authors' code: this file imports
PyTorch's benchmarks/transformer/score_mod.py (vendored unmodified under
third_party/) and calls its functions. What it adds:

- one row per backend written as soon as a config finishes, so a stopped run keeps
  what it measured and a restarted run skips it;
- a baseline that fails (out of memory, unsupported variant) is recorded as NaN
  instead of ending the sweep, as newer versions of the script do;
- throughput (TFLOPS, TB/s) for every backend, not only FlexAttention.
"""

import argparse
import csv
import functools
import gc
import json
import math
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "third_party", "pytorch_benchmarks"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import score_mod as sm  # noqa: E402  (the authors' benchmark)
import suite  # noqa: E402

FIELDS = [
    "section", "repeat", "attn_type", "B", "Hq", "M", "Hkv", "N", "D", "dtype", "backend",
    "fwd_us", "bwd_us", "sparsity", "fwd_tflops", "bwd_tflops", "mem_bw_tbs", "error",
]
MAX_ATTEMPTS = 2  # a config that took the process down twice is recorded as failed
BWD_FLOP_FACTOR = 2.5  # FlashAttention's benchmark convention: backward = 2.5 x forward FLOPs


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def nan_on_failure(fn):
    """A baseline that raises is reported as NaN; FlexAttention's own numbers are kept."""

    @functools.wraps(fn)
    def call(config, *args, **kwargs):
        backend = args[-1] if args else kwargs.get("backend")
        try:
            return fn(config, *args, **kwargs)
        except Exception as error:  # includes torch.OutOfMemoryError
            reason = f"{type(error).__name__}: {str(error)[:160]}"
        # Outside the except block, so the failed call's tensors are no longer referenced.
        print(f"[SKIP] {backend} on {config.attn_type} {config.shape}: {reason}", flush=True)
        SKIPPED[backend] = reason
        free_memory()
        return sm.ExperimentResults(
            fwd_time=float("nan"),
            bwd_time=float("nan") if config.calculate_bwd_time else None,
        )

    return call


SKIPPED: dict = {}
sm.run_single_backend_sdpa = nan_on_failure(sm.run_single_backend_sdpa)
sm.run_single_backend_FA = nan_on_failure(sm.run_single_backend_FA)


def flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        from flash_attn import flash_attn_func, flash_attn_with_kvcache  # noqa: F401
        return True
    except Exception as error:
        print(f"WARNING: flash_attn is not usable ({type(error).__name__}: {error}); "
              "the fav2 and fakv baselines are left out", flush=True)
        return False


def use_flash_attn_3():
    """Lets the authors' "fav3" code find the prebuilt package.

    Their script imports flash_attn.flash_attn_interface, the module that a source build
    of FlashAttention-3 replaces. The package installs the same module under another name.
    """
    import types

    import flash_attn_3  # noqa: F401  (fails here, at once, if the package does not load)
    import flash_attn_interface as fa3

    varlen = fa3.flash_attn_varlen_func

    def varlen_with_int_lengths(*args, max_seqlen_q, max_seqlen_k, **kwargs):
        # The script passes these two as one-element tensors.
        return varlen(*args, max_seqlen_q=int(max_seqlen_q), max_seqlen_k=int(max_seqlen_k), **kwargs)

    interface = types.ModuleType("flash_attn.flash_attn_interface")
    interface.flash_attn_func = fa3.flash_attn_func
    interface.flash_attn_varlen_func = varlen_with_int_lengths
    package = types.ModuleType("flash_attn")
    package.flash_attn_interface = interface
    sys.modules["flash_attn"] = package
    sys.modules["flash_attn.flash_attn_interface"] = interface
    print(f"flash_attn_3 {flash_attn_3.__version__} with PyTorch {torch.__version__}", flush=True)


def key_of(section, repeat, config) -> str:
    return f"{section}|{repeat}|{config.attn_type}|{','.join(map(str, config.shape))}"


def rows_for(section, repeat, config, results, error=""):
    B, Hq, M, Hkv, N, D = config.shape
    flex = results.get("compiled") if results else None
    sparsity = flex.sparsity if flex is not None and flex.sparsity is not None else float("nan")
    backends = ["flex"] + list(config.backends)
    for backend in backends:
        result = None
        if results:
            result = flex if backend == "flex" else results.get(backend)
        fwd = result.fwd_time if result is not None else float("nan")
        bwd = result.bwd_time if result is not None and result.bwd_time is not None else float("nan")
        fwd_tflops = bwd_tflops = mem_bw = float("nan")
        if result is not None and math.isfinite(fwd) and math.isfinite(sparsity):
            same_work = sm.ExperimentResults(fwd_time=fwd, bwd_time=None, sparsity=sparsity)
            fwd_tflops = sm.calculate_tflops(config, same_work)
            mem_bw = sm.calculate_bandwidth(config, same_work, "fwd")
            if math.isfinite(bwd) and bwd > 0:
                bwd_tflops = BWD_FLOP_FACTOR * fwd_tflops * fwd / bwd
        yield {
            "section": section, "repeat": repeat, "attn_type": config.attn_type,
            "B": B, "Hq": Hq, "M": M, "Hkv": Hkv, "N": N, "D": D, "dtype": suite.DTYPE,
            "backend": backend, "fwd_us": fwd, "bwd_us": bwd, "sparsity": sparsity,
            "fwd_tflops": fwd_tflops, "bwd_tflops": bwd_tflops, "mem_bw_tbs": mem_bw,
            "error": error if backend == "flex" else SKIPPED.get(backend, ""),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--section", required=True, choices=list(suite.SECTIONS))
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--out", required=True, help="CSV to append to")
    args = parser.parse_args()
    spec = suite.SECTIONS[args.section]

    backends = list(spec["backends"])
    if spec["env"] == "fa3":
        use_flash_attn_3()
    elif not flash_attn_available():
        backends = [b for b in backends if b not in ("fav2", "fakv")]

    configs = sm.generate_experiment_configs(
        not spec["decoding"],            # backward is timed for the training sections
        getattr(torch, suite.DTYPE),
        [],                              # batch sizes: derived from the key/value budget
        suite.HEADS,
        spec["seq_lens"],
        [suite.HEAD_DIM],
        spec["mods"],
        spec["decoding"],
        [suite.KV_SIZE_MIB],
        True,
        backends,
    )

    done = set()
    if os.path.exists(args.out):
        with open(args.out, newline="") as f:
            for row in csv.DictReader(f):
                shape = ",".join(row[k] for k in ("B", "Hq", "M", "Hkv", "N", "D"))
                done.add(f"{row['section']}|{row['repeat']}|{row['attn_type']}|{shape}")
    attempts_path = args.out + ".attempts"
    attempts = {}
    if os.path.exists(attempts_path):
        with open(attempts_path) as f:
            for line in f:
                attempts[line.strip()] = attempts.get(line.strip(), 0) + 1

    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as out, open(attempts_path, "a") as attempts_log:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()

        def save(config, results, error=""):
            rows = list(rows_for(args.section, args.repeat, config, results, error))
            writer.writerows(rows)
            out.flush()
            os.fsync(out.fileno())
            print("@@CFG_DONE " + json.dumps({"rows": rows}), flush=True)

        for config in configs:
            key = key_of(args.section, args.repeat, config)
            if key in done:
                print("@@CFG_DONE " + json.dumps({"rows": [], "resumed": key}), flush=True)
                continue
            if attempts.get(key, 0) >= MAX_ATTEMPTS:
                save(config, None, f"process died {MAX_ATTEMPTS} times on this config")
                continue
            attempts_log.write(key + "\n")
            attempts_log.flush()
            os.fsync(attempts_log.fileno())

            print(f"\n=== {args.section} repeat {args.repeat}: {config.attn_type} "
                  f"shape(B,Hq,M,Hkv,N,D)={config.shape} backends={backends}", flush=True)
            SKIPPED.clear()
            try:
                results = sm.run_single_experiment(config, dynamic=False, max_autotune=False)
                save(config, results)
            except Exception as error:
                traceback.print_exc()
                save(config, None, f"{type(error).__name__}: {str(error)[:200]}")
            results = None
            free_memory()


if __name__ == "__main__":
    main()
