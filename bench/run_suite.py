"""Runs the whole reproduction: Fig. 7, Fig. 8, Fig. 12, Fig. 9, then the summary.

AI-generated (Claude). Every measurement runs in its own process and is saved as
soon as it exists, under a state directory outside the run directory, so a run
that is stopped (the machine is a spot instance) continues where it left off.
"""

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import suite  # noqa: E402

PY = sys.executable
WORKER_TRIES = 3


def report(fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def stream(cmd, cwd=None, on_line=None) -> int:
    """Runs cmd, echoing its output line by line; returns its exit code."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        if line.startswith("@@"):
            if on_line:
                on_line(line)
            continue
        sys.stdout.write(line)
        sys.stdout.flush()
        if on_line:
            on_line(line)
    return proc.wait()


def state_dir() -> str:
    """Results are kept per version of the code that produces them."""
    digest = hashlib.sha256()
    for path in ("bench/suite.py", "bench/worker.py", "requirements.txt",
                 "third_party/pytorch_benchmarks/score_mod.py"):
        with open(os.path.join(ROOT, path), "rb") as f:
            digest.update(f.read())
    base = os.environ.get("FLEXREPRO_STATE", os.path.expanduser("~/.cache/flexattn-repro"))
    path = os.path.join(base, "results-" + digest.hexdigest()[:12])
    os.makedirs(path, exist_ok=True)
    return path


def environment(out_path):
    code = r"""
import json, platform, subprocess, sys
import torch
info = {"python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
for name in ("triton", "flash_attn", "numpy"):
    try:
        info[name] = __import__(name).__version__
    except Exception as error:
        info[name] = f"missing ({type(error).__name__})"
try:
    from importlib.metadata import version
    info["attn_gym"] = version("attn-gym")
except Exception as error:
    info["attn_gym"] = f"missing ({type(error).__name__})"
try:
    info["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,power.limit", "--format=csv,noheader"],
        text=True).strip().splitlines()[0]
except Exception as error:
    info["driver"] = f"unknown ({type(error).__name__})"
print(json.dumps(info, indent=2))
"""
    out = subprocess.run([PY, "-c", code], text=True, capture_output=True)
    print(out.stdout, out.stderr, flush=True)
    if out.returncode != 0:
        sys.exit("The environment check failed: PyTorch cannot use the GPU.")
    with open(out_path, "w") as f:
        f.write(out.stdout)


def label(row) -> str:
    n = int(row["N"])
    length = f"{round(n / 1024)}k"
    heads = "MHA" if row["Hq"] == row["Hkv"] else "GQA"
    return f"{row['attn_type']} {length} {heads}"


def run_kernel_section(section, raw_csv):
    total = suite.n_configs(section) * suite.REPEATS
    report({"phase": section, "step": 0, "of": total, "unit": "configs"})
    seen = set()

    def on_line(line, repeat=None):
        if not line.startswith("@@CFG_DONE "):
            return
        payload = json.loads(line[len("@@CFG_DONE "):])
        rows = payload.get("rows") or []
        key = payload.get("resumed")
        if rows:
            first = rows[0]
            shape = ",".join(str(first[k]) for k in ("B", "Hq", "M", "Hkv", "N", "D"))
            key = f"{first['section']}|{first['repeat']}|{first['attn_type']}|{shape}"
            by_backend = {r["backend"]: r for r in rows}
            flex = by_backend["flex"]
            cells = {"config": label(first), "repeat": first["repeat"],
                     "flex_fwd_tflops": flex["fwd_tflops"]}
            for backend, r in by_backend.items():
                if backend != "flex" and r["fwd_us"] == r["fwd_us"] and flex["fwd_us"] == flex["fwd_us"]:
                    cells[f"fwd_speedup_vs_{backend}"] = r["fwd_us"] / flex["fwd_us"]
            cells = {k: v for k, v in cells.items() if not (isinstance(v, float) and v != v)}
            report({"row": section, "m": cells})
        seen.add(key)
        report({"step": len(seen)})

    for repeat in range(suite.REPEATS):
        for attempt in range(WORKER_TRIES):
            code = stream([PY, os.path.join(HERE, "worker.py"), "--section", section,
                           "--repeat", str(repeat), "--out", raw_csv], on_line=on_line)
            if code == 0:
                break
            print(f"worker for {section} repeat {repeat} exited with {code} "
                  f"(attempt {attempt + 1} of {WORKER_TRIES}); continuing from saved rows", flush=True)


def paged_script_dir():
    out = subprocess.run([PY, "-c", "import attn_gym, os; print(os.path.dirname(attn_gym.__file__))"],
                         text=True, capture_output=True)
    return os.path.join(out.stdout.strip(), "paged_attention")


LATENCY = re.compile(r"non_paged_latency: ([\d.eE+-]+) ms, paged_latency: ([\d.eE+-]+) ms")


def run_paged(paged_csv):
    sweeps = [(s, r) for r in range(suite.PAGED_REPEATS) for s in suite.PAGED_SETTINGS]
    report({"phase": "fig12_paged", "step": 0, "of": len(sweeps), "unit": "sweeps"})
    script_dir = paged_script_dir()
    if not os.path.exists(os.path.join(script_dir, "latency.py")):
        print(f"WARNING: {script_dir}/latency.py not found; Fig. 12 is skipped", flush=True)
        return
    fields = ["setting", "repeat", "attn_type", "page_size", "bsz", "max_seq_len",
              "non_paged_ms", "paged_ms", "overhead_pct"]
    done = set()
    if os.path.exists(paged_csv + ".done"):
        with open(paged_csv + ".done") as f:
            done = {line.strip() for line in f}
    new_file = not os.path.exists(paged_csv)
    with open(paged_csv, "a", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for index, (setting, repeat) in enumerate(sweeps, 1):
            tag = f"{setting}|{repeat}"
            if tag not in done:
                context = {}
                rows = []

                def on_line(line):
                    line = line.strip()
                    if line.startswith("attn_type:"):
                        context["attn_type"] = line.split(":", 1)[1].strip()
                    elif line.startswith("page_size:"):
                        context["page_size"] = int(line.split(":", 1)[1])
                    elif line.startswith("bsz:"):
                        match = re.match(r"bsz: (\d+), max_seq_len: (\d+)", line)
                        context["bsz"], context["max_seq_len"] = int(match[1]), int(match[2])
                    else:
                        match = LATENCY.search(line)
                        if match:
                            non_paged, paged = float(match[1]), float(match[2])
                            rows.append(dict(context, setting=setting, repeat=repeat,
                                             non_paged_ms=non_paged, paged_ms=paged,
                                             overhead_pct=(paged / non_paged - 1.0) * 100))

                print(f"\n=== fig12_paged: {setting}, repeat {repeat}", flush=True)
                code = stream([PY, "latency.py", "--setting", setting], cwd=script_dir, on_line=on_line)
                if code == 0 and rows:
                    writer.writerows(rows)
                    out.flush()
                    with open(paged_csv + ".done", "a") as f:
                        f.write(tag + "\n")
                else:
                    print(f"WARNING: paged sweep {tag} failed with exit code {code}; "
                          f"{len(rows)} partial rows dropped", flush=True)
            report({"step": index})


def main():
    state = state_dir()
    print(f"results are kept in {state}", flush=True)
    raw_csv = os.path.join(state, "raw.csv")
    paged_csv = os.path.join(state, "paged.csv")
    numeric_csv = os.path.join(state, "numeric.csv")
    environment(os.path.join(state, "env.json"))

    for section in suite.SECTIONS:
        run_kernel_section(section, raw_csv)

    run_paged(paged_csv)

    report({"phase": "fig9_numeric"})
    if not os.path.exists(numeric_csv):
        code = stream([PY, os.path.join(HERE, "numeric_accuracy.py"), "--out", numeric_csv])
        if code != 0:
            print(f"WARNING: the numeric accuracy check failed with exit code {code}", flush=True)

    report({"phase": "summary"})
    results = os.path.join(ROOT, "results")
    os.makedirs(results, exist_ok=True)
    for name in ("raw.csv", "paged.csv", "numeric.csv", "env.json"):
        if os.path.exists(os.path.join(state, name)):
            shutil.copy(os.path.join(state, name), os.path.join(results, name))
    sys.exit(stream([PY, os.path.join(HERE, "summarize.py"), "--results", results, "--dump"]))


if __name__ == "__main__":
    main()
